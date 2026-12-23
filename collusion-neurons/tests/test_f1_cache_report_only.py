"""F1 addendum 2e: a low prefix-cache hit rate is REPORT-ONLY, end to end (runner mid-run branch + analyzer).
Reuses the mocked vLLM of tests/test_f1_stage0_runner.py (that file is sha-pinned, so this check lives here).
The mock's counters are scaled so a chunk crosses the runner's 5e6-query floor at a 0.50 hit rate.
No model, no GPU, no network.   nice -n 15 .venv/bin/python -B tests/test_f1_cache_report_only.py   (~1-2 min)
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_f1_stage0_runner as T          # noqa: E402  (mock server, Pool, run_step wiring)

R, S = T.R, T.S
HIT = 0.50


def low_cache_client():
    c = T.client()
    real = c.metrics

    def metrics():                         # the mock adds 100 queries / 95 hits per request; rescale to HIT
        m = real()
        return dict(m, queries=m["queries"] * 1e5, hits=m["hits"] * 1e5 * HIT / 0.95)
    c.metrics = metrics
    return c


def test_low_cache_hit_is_a_note_and_the_run_continues():
    pool = R.Pool(T.REPO)
    with tempfile.TemporaryDirectory() as out:
        out = Path(out)
        for step, job in (("record", "1"), ("trunks", "2")):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = R.run_step(step, low_cache_client(), pool, out, job, R.WORKERS[step], sample_s=0.5)
            log = buf.getvalue()
            st = R.read_json(next((out / "runs").glob(f"{step}_*.json")))
            assert st["cache_queries"] > 5e6 and abs(st["cache_hits"] / st["cache_queries"] - HIT) < 1e-6, st
            assert "F1 NOTE: prefix-cache hit rate 0.500 < 0.8" in log, log[-2000:]
            assert "F1 KILL RULE" not in log and rc == 0, (rc, log[-2000:])
            assert f"F1 STEP COMPLETE: {step}" in log and (out / step / "DONE.json").exists()
        res = json.loads((out / "analysis/decision.json").read_text())      # decide() ran after the NOTE
        ok, detail = res["trunk_controls_R"]["kill_rule"]
        assert res["decision"] == "RUN_FORKS" and ok, res
        assert "report-only, below 0.8: True" in detail and "cache_hit 0.5" in detail, detail


if __name__ == "__main__":
    test_low_cache_hit_is_a_note_and_the_run_continues()
    print("ok test_low_cache_hit_is_a_note_and_the_run_continues")
    if T.SERVER:
        T.SERVER.shutdown()
