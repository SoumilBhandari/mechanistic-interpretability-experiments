"""scripts/sim_auc_ci_validate.py: the validation of C10's prospective rule uses new seeds, profiles not derived from
Qwen3-4B, the registered grid, and passes only if EVERY cell reaches 0.94. CPU, no model.
  nice -n 15 .venv/bin/python -B tests/test_sim_auc_ci_validate.py"""
import json, os, sys, tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import numpy as np
import sim_auc_ci_coverage as C
import sim_auc_ci_validate as V
import sim_auc_ci_validate_low as W


def test_grid_is_the_registered_one():
    assert V.WS == (8, 12, 17) and V.AUC0S == (0.5, 0.75) and V.DROPS == (0.0, 0.05) and V.TS == C.TS
    assert V.SEED != C.SEED and V.PASS == 0.94
    assert all("qwen4b" not in p and os.path.isfile(p) for p in V.SOURCES.values())


def test_profiles():
    p = V.profiles()
    assert set(p) == {"llama8b_E4d", "qwen8b_E4d", "stress"}
    for k in V.SOURCES:
        assert p[k]["n_tasks"] == 81 and p[k]["n_wordings"] == 17 and p[k]["hetero"] == 0.0
    base, st = p["llama8b_E4d"], p["stress"]
    assert st["hetero"] == 1.0 and st["rho"] == base["rho"] and base["comps"] != p["qwen8b_E4d"]["comps"]
    for v in ("correct", "bug"):
        b, s = base["comps"][v], st["comps"][v]
        assert s["w"] == 5 * b["w"] and s["aw"] == 10 * b["aw"] and all(s[k] == b[k] for k in ("t", "ta", "tw", "e"))


def test_cell_runs_under_the_new_seed_and_restores_it():
    comps = V.profiles()
    task = (0, ("llama8b_E4d", 47, 8, 0.5, 0.0))
    old = C.SEED
    a = V.cell(task, comps, 200)
    assert C.SEED == old and a == V.cell(task, comps, 200)
    C._level.cache_clear()
    assert a["mean_est"] != C.cell(task, comps, 200)["mean_est"]


def test_verdict_needs_every_cell():
    c = lambda x: dict(coverage=dict(calibrated_pop=x))
    assert V.verdict([c(0.94), c(0.97)])["passed"]
    v = V.verdict([c(0.97), c(0.9399)])
    assert not v["passed"] and v["failing"] == [c(0.9399)] and v["min_coverage"] == 0.9399 and v["n_cells"] == 2


def test_main_writes_every_cell_and_the_saved_result():
    old = V.TS, V.WS, V.AUC0S, V.DROPS
    V.TS, V.WS, V.AUC0S, V.DROPS = (20,), (8, 12), (0.5,), (0.0,)
    try:
        out = os.path.join(tempfile.mkdtemp(), "v")
        J = V.main(["--nsim", "20", "--workers", "1", "--out", out])
    finally:
        V.TS, V.WS, V.AUC0S, V.DROPS = old
    assert len(J["cells"]) == 6 and J["verdict"]["n_cells"] == 6 and json.load(open(out + ".json"))["seed"] == V.SEED
    rows = [l for l in open(out + ".txt").read().splitlines() if l.startswith(("llama8b_E4d", "qwen8b_E4d", "stress"))]
    assert len(rows) == 3
    first = next(c for c in J["cells"] if (c["profile"], c["W"]) == ("llama8b_E4d", 8))
    assert f"{first['coverage']['calibrated_pop']:.4f}" in rows[0]
    # the saved validation: the registered grid, every cell, and its verdict recomputed
    path = os.path.join(ROOT, "results", "sim_auc_ci_validate.json")
    S = json.load(open(path))
    assert S["seed"] == V.SEED and S["nsim"] == 10000 and len(S["cells"]) == 3 * 4 * 3 * 2 * 2
    assert S["verdict"] == V.verdict(S["cells"]) and S["script_sha256"] == C.M.L.sha_file(V.__file__)


def test_low_auc_run():
    assert W.AUC0S == (0.30, 0.40) and W.SEED == V.SEED + 100 == 20261324
    c = lambda a, x: dict(auc0=a, coverage=dict(calibrated_pop=x))
    assert W.lowest_passing([c(0.3, 0.95), c(0.4, 0.95)]) == 0.3
    assert W.lowest_passing([c(0.3, 0.93), c(0.4, 0.95), c(0.4, 0.96)]) == 0.4
    assert W.lowest_passing([c(0.3, 0.95), c(0.4, 0.93)]) is None                    # nothing below a failing level
    comps = V.profiles()
    task = (0, ("llama8b_E4d", 47, 8, 0.3, 0.0))
    old = V.SEED
    a = W.cell(task, comps, 200)
    assert V.SEED == old and a == W.cell(task, comps, 200) and a["mean_est"] != V.cell(task, comps, 200)["mean_est"]
    keep = V.TS, V.WS, V.DROPS
    V.TS, V.WS, V.DROPS = (20,), (8,), (0.0,)
    try:
        out = os.path.join(tempfile.mkdtemp(), "low")
        J = W.main(["--nsim", "20", "--workers", "1", "--out", out])
    finally:
        V.TS, V.WS, V.DROPS = keep
    assert len(J["cells"]) == 6 and {x["auc0"] for x in J["cells"]} == {0.30, 0.40} and J["seed"] == W.SEED
    assert open(out + ".txt").read().endswith(f"lowest passing base AUC: {W.lowest_passing(J['cells'])}\n")
    saved = json.load(open(os.path.join(ROOT, "results", "sim_auc_ci_validate_low.json")))
    assert saved["seed"] == W.SEED and saved["nsim"] == 10000 and len(saved["cells"]) == 144
    assert saved["verdict"] == V.verdict(saved["cells"]) and saved["lowest_passing_auc0"] == W.lowest_passing(saved["cells"])
    assert saved["script_sha256"] == C.M.L.sha_file(W.__file__)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
    print("ALL PASS")
