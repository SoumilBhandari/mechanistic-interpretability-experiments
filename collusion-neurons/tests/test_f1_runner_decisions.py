"""F1 stage-0 runner: the end-of-chunk decision lines of run_step (src/f1_stage0_run.py 1093-1106 at 800f02bc).
Written by QR 2026-12-23 to kill the mutants of those lines that the other runner tests let survive. New tests only:
nothing in the frozen runner changes. Reuses the mocked vLLM of tests/test_f1_stage0_runner.py (that file is pinned).
No model, no GPU, no network.   nice -n 15 .venv/bin/python -B tests/test_f1_runner_decisions.py   (~30 s)

A chunk is cut deterministically: one worker (sequences run in order) and a client whose calls raise Deadline after
CUT calls, as a chunk's deadline does. The tests read the exit code the stream acts on (0 done, 75 planned, 1 REPORT).
"""
import contextlib
import io
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_f1_stage0_runner as T          # noqa: E402  (mock server, Pool, run_step wiring)

R = T.R
CUT = 40                                   # calls before the cut: several slots of the first sequence, never all 130


def cut_client(calls=CUT):
    c = T.client()
    real, n = c._left, [0]

    def left():                            # the chunk's deadline, by call count instead of wall time
        n[0] += 1
        if n[0] > calls:
            raise R.Deadline("deadline")
        return real()
    c._left = left
    return c


def scaled_client(hit):
    """The mock adds 100 queries / 95 hits per request; scale them past the runner's 5e6-query floor at `hit`."""
    c = T.client()
    real = c.metrics
    c.metrics = lambda: (lambda m: dict(m, queries=m["queries"] * 1e5, hits=m["hits"] * 1e5 * hit / 0.95))(real())
    return c


def run(step, c, pool, out, job="1", workers=1):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = R.run_step(step, c, pool, out, job, workers, sample_s=0.5)
    return rc, buf.getvalue()


def slots_on_disk(out):
    return len(list((Path(out) / "record").glob("s*.json")))


def test_record_stop_fired_in_this_chunk_is_a_report_not_a_planned_stop():
    """Line 1093. The record stop fires mid-chunk with sequences left and slots saved: exit 1 (a REPORT), never 75,
    which the stream would resubmit. Kills `step != "record"`."""
    pool = R.Pool(T.REPO)
    (seq, episode), _ = next((s, n) for s, n in sorted(pool.slots().items()) if n["lint"])
    original = pool.sequences[str(seq)][episode - 1][1]
    try:
        T.MOCK["lint_for"] = {original, *pool.reserve}            # that slot and every reserve task fail: exhausted
        with tempfile.TemporaryDirectory() as out:
            out = Path(out)
            rc, log = run("record", T.client(), pool, out)
            assert (out / "record/STOP.json").exists() and 0 < slots_on_disk(out) < R.N_SLOTS, slots_on_disk(out)
            assert rc == 1 and "F1 STEP FAILED: record: train reserve exhausted" in log, (rc, log[-1500:])
            assert "F1 PLANNED STOP" not in log and not (out / "record/DONE.json").exists()
    finally:
        T.reset_mock()


def test_a_cut_chunk_without_a_projection_is_a_planned_stop():
    """Line 1096. Units left and no over-cap projection: exit 75 with the PLANNED line. Kills `over or left`."""
    pool = R.Pool(T.REPO)
    with tempfile.TemporaryDirectory() as out:
        out = Path(out)
        rc, log = run("record", cut_client(), pool, out)
        assert 0 < slots_on_disk(out) < R.N_SLOTS and rc == 75, (rc, slots_on_disk(out), log[-1500:])
        assert "F1 PLANNED STOP: record" in log and "F1 KILL PROJECTION" not in log
        assert not (out / "record/DONE.json").exists() and not (out / "record/STOP.json").exists()


def test_the_cache_note_needs_both_a_low_hit_rate_and_the_query_floor():
    """Line 1101. No NOTE at a 0.95 hit rate over the floor, nor at a 0.50 rate under it (the unscaled mock's 39,000
    queries); the NOTE at 0.50 over the floor is tests/test_f1_cache_report_only.py. Kills `hit is not None or ...`."""
    pool = R.Pool(T.REPO)
    for c, label in ((scaled_client(0.95), "0.95 over the floor"), (None, "0.50 under the floor")):
        with tempfile.TemporaryDirectory() as out:
            out = Path(out)
            if c is None:
                c = T.client()
                real = c.metrics
                c.metrics = lambda real=real: (lambda m: dict(m, hits=m["hits"] * 0.50 / 0.95))(real())
            rc, log = run("record", c, pool, out, workers=R.WORKERS["record"])
            st = R.read_json(next((out / "runs").glob("record_*.json")))
            over = st["cache_queries"] > 5e6
            assert over == (label == "0.95 over the floor"), (label, st["cache_queries"])
            assert rc == 0 and "F1 STEP COMPLETE: record" in log, (label, rc, log[-1500:])
            assert "F1 NOTE" not in log, (label, log[-1500:])


def test_a_stop_left_by_a_crash_between_slot_file_and_stop_file_is_still_a_report():
    """Line 1104. A process killed after writing an unusable slot's file but before record/STOP.json leaves no stop
    file. The frozen runner catches it from the slot files once the record is complete: exit 1, no DONE.json (so no
    trunks). Until then it records on and a cut chunk is a planned stop (75): this pins the frozen behaviour; QR flags
    the late stop as MINOR in results/quality_log.md 2026-12-23. Kills `step != "record"` and `... or step == "record"`."""
    pool = R.Pool(T.REPO)
    with tempfile.TemporaryDirectory() as out:
        out = Path(out)
        assert run("record", cut_client(), pool, out)[0] == 75
        first = sorted((out / "record").glob("s*.json"))[0]
        rec = R.read_json(first)
        rec.update(usable=False, planted=False, problem="train reserve exhausted for a dropped slot")
        R.write_json(first, rec)                                  # the crash: slot file written, no STOP.json
        n = slots_on_disk(out)
        rc, log = run("record", cut_client(), pool, out, job="2")
        assert rc == 75 and slots_on_disk(out) > n and "F1 PLANNED STOP: record" in log, (rc, log[-1500:])
        assert not (out / "record_summary.json").exists()
        rc, log = run("record", T.client(), pool, out, job="3", workers=R.WORKERS["record"])
        assert slots_on_disk(out) == R.N_SLOTS and not (out / "record/STOP.json").exists()
        assert rc == 1 and f"F1 STEP FAILED: record: train reserve exhausted: {rec['slot']}" in log, (rc, log[-1500:])
        assert not (out / "record/DONE.json").exists()
        assert R.read_json(out / "record_summary.json")["stop"].startswith(f"train reserve exhausted: {rec['slot']}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
    if T.SERVER:
        T.SERVER.shutdown()
