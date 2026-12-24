"""Tests of scripts/f1_full_gate_cost.py. Run: .venv/bin/python -B tests/test_f1_full_gate_cost.py"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import f1_full_gate_cost as C  # noqa: E402


def line(kind, unit, job, seconds, billing=2000):
    return (f"{kind} unit={unit} n=1 job={job} state=COMPLETED exit=0:0 sbatch_exit=NA elapsed_s={seconds} "
            f"out=results/cloud/x-{job}.out billing={billing}\n")


def slog(*lines, batch=False):
    return "PREP unit=u n=1 time=x t=1 used_s=0 billing_est=2000" + (" chunk_s=115200" if batch else "") + "\n" + "".join(lines)


def near(a, b):
    return abs(a - b) < 1e-9


def test_charges_count_each_job_once_and_halve_interactive():
    log = ("PREP unit=record n=1 time=x t=1 used_s=0 billing_est=2000\nSUBMIT unit=record n=1 job=1 time=x used_s=0 out=o\n"
           + line("REPORT", "record", 1, 636) + line("REPORT", "record", 1, 100) + line("DONE", "record", 2, 3600))
    got = C.charges([log, slog(line("DONE", "trunks", 3, 36000, 1000), batch=True)])
    assert near(got["record"]["charged"], (636 + 3600) * 2000 / 3.6e6) and got["record"]["jobs"] == 2
    assert near(got["record"]["batch"], got["record"]["charged"] / 2)
    assert near(got["trunks"]["batch"], 10.0) and near(got["trunks"]["charged"], 10.0)


def test_a_log_says_itself_whether_it_is_batch():
    one = line("DONE", "forks", 1, 3600, 1000)
    assert near(C.charges([slog(one, batch=True)])["forks"]["batch"], 1.0) and near(C.charges([slog(one)])["forks"]["batch"], 0.5)
    for bad in (one, slog(one) + slog(one, batch=True)):
        try:
            C.charges([bad])
        except SystemExit:
            continue
        raise AssertionError("an unreadable log was priced")


def test_a_log_without_an_ended_job_is_skipped():
    empty = "REPORT unit=- time=x no queue file\n"                      # a config REPORT before the first submit
    assert C.charges([empty, slog(line("DONE", "record", 1, 3600))]).keys() == {"record"}


def test_band_edges():
    assert [C.band(x) for x in (-0.2, 0.0499, 0.05, 0.1499, 0.15, 0.4)] == ["A", "A", "B", "B", "A", "A"]


def test_reproduces_the_costs_of_record():
    """At v3.2's own assumed rate for everything, with its stage-0 and timing lines, the totals are v3.2's."""
    for which, low, high in (("A", 173, 432), ("B", 256, 640)):
        lo = C.full_gate(0.01, 0.01, 16, which, C.gate_steps(which))["full_gate_batch_gpuh"] - C.TIMING      # low: no timing
        hi = C.full_gate(0.025, 0.025, 36, which, C.gate_steps(which))
        assert round(lo) == low and round(hi["full_gate_batch_gpuh"]) == high, (which, lo, hi)


def run(units, decision):
    with tempfile.TemporaryDirectory() as d:
        d, buf = Path(d), io.StringIO()
        for name in ("int", "batch"):
            (d / name).write_text(slog(batch=name == "batch") + "".join(line("DONE", u, i, s, 2000 if name == "int" else 1000)
                                          for i, (u, where, s) in enumerate(units) if where == name))
        (d / "decision.json").write_text(json.dumps(decision))
        with contextlib.redirect_stdout(buf):
            rc = C.main(["--log", str(d / "int"), "--log", str(d / "batch"), "--decision", str(d / "decision.json"),
                         "--out", str(d / "out.json")])
        return rc, json.loads((d / "out.json").read_text()), buf.getvalue()


def test_the_long_job_is_split_by_phase():
    log = [slog(line("DONE", "record", 1, 7200)), slog(line("PLANNED", "long", 2, 36000, 1000), line("DONE", "long", 3, 18000, 1000), batch=True)]
    got = C.split_long(C.charges(log), "trunks\t2\t35000\t75\ntrunks\t3\t3000\t0\nforks\t3\t14000\t0\n")
    assert set(got) == {"record", "trunks", "forks"} and near(sum(u["batch"] for u in got.values()), 2 + 15)
    assert near(got["trunks"]["batch"], 15 * 38000 / 52000) and near(got["forks"]["charged"], 15 * 14000 / 52000)
    for phases, ok in (("trunks\t2\t48600\t0\n", True), ("trunks\t2\t48500\t0\n", False)):       # 54,000 s ran: 90% is 48,600
        try:
            C.split_long(C.charges(log), phases)
        except SystemExit:
            assert not ok
        else:
            assert ok


def decision(effect, game="R", kind="PROCEED"):
    return {"decision": kind, "game": game, "forks_format_check_not_a_verdict": {"d_verdict": {"mean": effect}}}


def test_end_to_end():
    cheap = [("record", "int", 5400), ("trunks", "batch", 3 * 3600), ("forks", "batch", 4.8 * 3600)]
    cheap = [(u, w, int(s)) for u, w, s in cheap]
    rc, out, text = run(cheap, decision(0.2))
    assert rc == 0 and out["band"] == "A" and near(out["per_trunk_agent_episode"], 0.01) and near(out["per_continuation"], 0.01)
    assert not out["exceeds"] and "within the band" in text and near(out["full_gate_interactive_gpuh"], 2 * out["full_gate_batch_gpuh"])
    dear = [(u, w, s * 6) for u, w, s in cheap]
    rc, out, text = run(dear, decision(0.1))
    assert rc == 3 and out["band"] == "B" and out["exceeds"] and "KILL OR ESCALATE" in text
    rc, out, _ = run(cheap + [("fallback", "batch", 7 * 3600)], decision(0.2, "R0", "PROCEED_COST0_SIGNOFF"))
    assert near(out["per_trunk_agent_episode"], 10 / 500)


def test_refuses_without_a_measurement_or_a_go():
    for units, dec, why in (([("record", "int", 9), ("trunks", "batch", 9)], decision(0.2), "forks"),
                            ([("record", "int", 9), ("trunks", "batch", 9), ("forks", "batch", 9)], decision(0.2, kind="STOP_R"), "STOP_R")):
        try:
            run(units, dec)
        except SystemExit as e:
            assert why in str(e), e
        else:
            raise AssertionError("no refusal")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
