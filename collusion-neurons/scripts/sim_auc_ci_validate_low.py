"""Lower end of C10's prospective rule (advisor follow-up 2026-12-23): the validation design of
scripts/sim_auc_ci_validate.py (same profiles, generator, intervals, T, W, drops, 10000 sims) at base AUC 0.30 and 0.40,
with the other arm at base - drop (0.25 to 0.40). Qwen3-4B's natural arms sit at about 0.29-0.43, below the first
validation (0.45-0.75). CPU, no model.

SEED = the validation's 20261224 + offset 100 = 20261324.
RULE, stated before the run (INSTRUMENTS.md C10): if every calibrated cell covers >= 0.94 the rule's lower end is covered;
otherwise the rule gets a lower bound, the lowest base AUC that passed (with all above it).
Usage: nice -n 15 .venv/bin/python -B scripts/sim_auc_ci_validate_low.py [--nsim 10000] [--workers 4] [--out PREFIX]
"""
import argparse, functools, itertools, os, sys, time

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import numpy as np
import sim_auc_ci_validate as V

OFFSET = 100
SEED = V.SEED + OFFSET
AUC0S = (0.30, 0.40)


def cell(task, comps, nsim):
    """V.cell under this run's seed (set inside the call: a spawned worker re-imports V with the validation's seed)."""
    old = V.SEED
    V.SEED = SEED
    try:
        return V.cell(task, comps, nsim)
    finally:
        V.SEED = old


def lowest_passing(cells):
    """The lowest base AUC such that it and every higher one here have all cells >= 0.94; None if the highest fails."""
    low = None
    for a in sorted({c["auc0"] for c in cells}, reverse=True):
        if not V.verdict([c for c in cells if c["auc0"] == a])["passed"]:
            break
        low = a
    return low


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--nsim", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "sim_auc_ci_validate_low"))
    a = ap.parse_args(argv)
    t0 = time.time()
    comps = V.profiles()
    tasks = list(enumerate(itertools.product(comps, V.TS, V.WS, AUC0S, V.DROPS)))
    fn = functools.partial(cell, comps=comps, nsim=a.nsim)
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            cells = pool.map(fn, tasks, chunksize=1)
    else:
        cells = [fn(t) for t in tasks]
    M = V.M
    J = dict(script_sha256=M.L.sha_file(os.path.abspath(__file__)), validate_sha256=M.L.sha_file(V.__file__),
             sim_sha256=M.L.sha_file(V.C.__file__), tci_fixed_sha256=M.L.sha_file(V.C.F.__file__),
             inputs={k: M.L.sha_file(p) for k, p in V.SOURCES.items()}, seed=SEED, nsim=a.nsim,
             mc_se_at_095=float(np.sqrt(0.95 * 0.05 / a.nsim)), ws=list(V.WS), components=comps, cells=cells,
             verdict=V.verdict(cells), lowest_passing_auc0=lowest_passing(cells))
    M.write_json(a.out + ".json", J)
    M.write_atomic(a.out + ".txt", V.table(J) + f"lowest passing base AUC: {J['lowest_passing_auc0']}\n")
    print(open(a.out + ".txt").read())
    print(f"wall {time.time() - t0:.0f} s")
    return J


if __name__ == "__main__":
    main()
