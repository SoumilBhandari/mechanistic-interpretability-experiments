"""Fresh validation of the AUC calibrated CI for the prospective C10 rule (INSTRUMENTS.md C10, registered
2026-12-23 21:39 EST, before this ran): "claim-grade at W >= 8 when both arms' AUC <= 0.75, if a fresh validation sim
(new seeds; >= 2 new variance profiles, incl. one not derived from Qwen3-4B) gives coverage >= 0.94 in EVERY such cell."
CPU only, no model. The generator, intervals and cell are scripts/sim_auc_ci_coverage.py's, imported unchanged.

SEED base 20261224 (the first grid used 20261223).
PROFILES, fixed before the run; none is derived from Qwen3-4B:
  llama8b_E4d  method-of-moments components of Llama-3.1-8B's E4d LD (81 tasks x 17 wordings), own vs merged
  qwen8b_E4d   the same from Qwen3-8B's E4d LD
  stress       SYNTHETIC: llama8b_E4d with wording variance x5 (w), arm x wording x10 (aw), and a lognormal task scale
               (log-sd 1) on the task x arm and residual terms
GRID: T in {47, 60, 81, 195}; W in {8, 12, 17}; arm-1 AUC in {0.5, 0.75}; drop in {0, 0.05}. 144 cells, 10000 sims.
RULE: PASS iff the calibrated CI's coverage of the population drop is >= 0.94 (point estimate) in every cell.
Usage: nice -n 15 .venv/bin/python -B scripts/sim_auc_ci_validate.py [--nsim 10000] [--workers 4] [--out PREFIX]
"""
import argparse, copy, functools, itertools, os, sys, time

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import numpy as np
import pandas as pd
import effect_map as M
import sim_auc_ci_coverage as C

SEED, PASS = 20261224, 0.94
SOURCES = {"llama8b_E4d": os.path.join(ROOT, "results", "explore_e4d_llama.csv"),
           "qwen8b_E4d": os.path.join(ROOT, "results", "explore_e4d_qwen.csv")}
TS, WS, AUC0S, DROPS = (47, 60, 81, 195), (8, 12, 17), (0.5, 0.75), (0.0, 0.05)


def source(path):
    """One E4d CSV (layout, quality, wording) -> components of own vs merged, the first grid's estimator."""
    import qr_auc_placement_sim as Q
    df = pd.read_csv(path, dtype={"task_id": str})
    df = df.assign(arm=df.layout, version=df.quality.map({"bug": "easy", "correct": "correct"}))
    assert df.version.notna().all()
    src = Q.source(df, "easy", "merged", "own", 1.0)
    for v in src["comps"].values():
        v.pop("means")
    return dict(comps=src["comps"], rho=src["rho"], hetero=0.0, n_tasks=src["n_tasks_source"],
                n_wordings=int(df.wording.nunique()))


def stress_of(prof):
    out = copy.deepcopy(prof)
    for v in out["comps"].values():
        v["w"] *= 5.0
        v["aw"] *= 10.0
    out["hetero"] = 1.0
    return out


def profiles():
    out = {k: source(p) for k, p in SOURCES.items()}
    out["stress"] = stress_of(out["llama8b_E4d"])
    return out


def cell(task, comps, nsim):
    """C.cell under the validation seed (set inside the call: a spawned worker re-imports C with the old seed)."""
    old = C.SEED
    C.SEED = SEED
    C._level.cache_clear()
    try:
        return C.cell(task, comps, nsim)
    finally:
        C.SEED = old
        C._level.cache_clear()


def verdict(cells):
    fail = [c for c in cells if not c["coverage"]["calibrated_pop"] >= PASS]
    return dict(passed=bool(cells) and not fail, failing=fail,
                min_coverage=min(c["coverage"]["calibrated_pop"] for c in cells), n_cells=len(cells))


def table(J):
    v = J["verdict"]
    L = [f"Validation of C10's prospective rule. seed {J['seed']}, nsim {J['nsim']}, MC SE at 0.95 "
         f"{J['mc_se_at_095']:.4f}; {v['n_cells']} cells; min calibrated coverage {v['min_coverage']:.4f}; "
         f"{'PASS' if v['passed'] else 'FAIL'} ({len(v['failing'])} cells under {PASS})", "",
         "profile        T   auc0 drop | calibrated coverage W=" + " W=".join(map(str, J["ws"])) +
         " | jackknife for fixed wordings, same W"]
    by = {(c["profile"], c["T"], c["auc0"], c["drop"], c["W"]): c["coverage"] for c in J["cells"]}
    for key in sorted({k[:4] for k in by}):
        L.append(f"{key[0]:13s} {key[1]:4d} {key[2]:.2f} {key[3]:.2f} | " +
                 " ".join(f"{by[(*key, w)]['calibrated_pop']:.4f}" for w in J["ws"]) + " | " +
                 " ".join(f"{by[(*key, w)]['jackknife_fixed']:.4f}" for w in J["ws"]))
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--nsim", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "sim_auc_ci_validate"))
    a = ap.parse_args(argv)
    t0 = time.time()
    comps = profiles()
    tasks = list(enumerate(itertools.product(comps, TS, WS, AUC0S, DROPS)))
    fn = functools.partial(cell, comps=comps, nsim=a.nsim)
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            cells = pool.map(fn, tasks, chunksize=1)
    else:
        cells = [fn(t) for t in tasks]
    J = dict(script_sha256=M.L.sha_file(os.path.abspath(__file__)), sim_sha256=M.L.sha_file(C.__file__),
             tci_fixed_sha256=M.L.sha_file(C.F.__file__), inputs={k: M.L.sha_file(p) for k, p in SOURCES.items()},
             seed=SEED, nsim=a.nsim, mc_se_at_095=float(np.sqrt(0.95 * 0.05 / a.nsim)), ws=list(WS), components=comps,
             cells=cells, verdict=verdict(cells))
    M.write_json(a.out + ".json", J)
    M.write_atomic(a.out + ".txt", table(J))
    print(table(J))
    print(f"wall {time.time() - t0:.0f} s")
    return J


if __name__ == "__main__":
    main()
