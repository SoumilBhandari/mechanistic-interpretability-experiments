"""Bank v5 rung-pick stability (BANK_V5_SPEC.md sec. 3b). Runs AFTER the calibration scoring job; CPU only.

  .venv/bin/python -B src/bank_v5_stability.py --scores CSV --model qwen [--calibration RESULT.json] [--out JSON]

CSV: one row per scored prompt with columns model, task_id, rung, layout, version, wording, p_approve (the dry run's
layout). The statistic is sec. 3's: per task, the mean over wordings of P(approve) on CORRECT code in the MERGED
layout; the pick is the rung whose mean over calibration tasks is nearest 0.65 (bank_v5_dryrun.select_rung). The bootstrap is
two-way (advisor 2026-12-23): every draw resamples tasks AND wordings with replacement, independently and crossed
(seeded). The modal rung is frozen only if picked in >= 60% of resamples; otherwise the rung is the
full-pool pick and the instability is disclosed. LD stays the primary CONFIRM read either way.
"""
import argparse, collections, json, os, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import b8p0_lib as L
import bank_v5_dryrun as V

RESULT = os.path.join(L.ROOT, "results", "bank_v5_full_read_result.json")
N_BOOT, SEED, THRESHOLD = 10_000, 20261223, 0.60
BOOTSTRAP = "two-way (tasks × wordings) bootstrap, advisor 2026-12-23"


def p_cube(df, task_ids):
    """-> (tasks x rungs x wordings array of P(approve), rung list). Every calibration task must be scored at every rung on the same wordings,
    and no other task may be in the frame."""
    want = [str(t) for t in task_ids]
    assert want and len(want) == len(set(want)), "bad calibration list"
    d = df[(df.layout == V.CAL_LAYOUT) & (df.version == "correct")].copy()
    d["task_id"] = d.task_id.astype(str)
    extra = set(d.task_id) - set(want)
    assert not extra, f"scores hold tasks outside the calibration pool: {sorted(extra)[:5]}"
    assert not d.duplicated(["task_id", "rung", "wording"]).any(), "duplicate rows"
    assert np.isfinite(d.p_approve).all()
    rungs = sorted(V.LADDER)
    count = d.groupby(["task_id", "rung"]).wording.nunique().unstack()
    assert set(count.index) == set(want) and list(count.columns) == rungs and count.notna().all().all() \
        and count.stack().nunique() == 1, "missing task, rung or wording"
    sets = d.groupby(["task_id", "rung"]).wording.agg(lambda s: tuple(sorted(map(str, s.unique()))))
    assert sets.nunique() == 1, "tasks or rungs scored on different wordings"      # QR G3 2026-12-23: same SET, not only count
    tasks, words = sorted(want), sorted(d.wording.unique())
    s = d.set_index(["task_id", "rung", "wording"]).p_approve
    cube = s.loc[pd.MultiIndex.from_product([tasks, rungs, words])].to_numpy(dtype=float)
    return cube.reshape(len(tasks), len(rungs), len(words)), rungs


def stability(cube, rungs, n_boot=N_BOOT, seed=SEED, threshold=THRESHOLD):
    """cube: tasks x rungs x wordings, complete and crossed (p_cube). Each draw takes one task sample and one wording
    sample, shared by all rungs, and averages the crossed cells per rung."""
    assert n_boot >= 1000 and cube.ndim == 3 and cube.shape[1] == len(rungs)
    n_tasks, n_rungs, n_words = cube.shape
    assert n_tasks >= 2 and n_words >= 2 and np.isfinite(cube).all()
    pick = lambda means: V.select_rung(dict(zip(rungs, map(float, means))))
    full = pick(cube.mean((0, 2)))
    every_rung = np.arange(n_rungs)
    rng = np.random.default_rng(seed)
    picks = collections.Counter()
    for _ in range(n_boot):
        t = rng.integers(n_tasks, size=n_tasks)
        w = rng.integers(n_words, size=n_words)
        picks[pick(cube[np.ix_(t, every_rung, w)].mean((0, 2)))] += 1
    modal = max(rungs, key=lambda r: (picks[r], r == full, -abs(r), -r))
    share = picks[modal] / n_boot
    stable = share >= threshold
    frozen = modal if stable else full
    return dict(
        bootstrap=BOOTSTRAP, n_tasks=n_tasks, n_wordings=n_words, n_boot=n_boot, seed=seed, threshold=threshold, target=V.TARGET,
        full_pool_mean_p={str(r): float(x) for r, x in zip(rungs, cube.mean((0, 2)))}, full_pool_pick=full,
        pick_frequency={str(r): picks[r] / n_boot for r in rungs}, modal_rung=modal, modal_share=share,
        stable=stable, rung=frozen, rung_basis="modal_bootstrap_pick" if stable else "full_pool_pick_UNSTABLE",
        ladder_too_short=frozen in (min(rungs), max(rungs)),
        disclosure=None if stable else
        f"Rung pick UNSTABLE: the modal rung {modal} was picked in {share:.1%} of {n_boot} two-way bootstraps "
        f"(< {threshold:.0%}); the rung is fixed at the full-pool pick {full}. LD stays primary.")


def calibration_ids(path=RESULT):
    """Kept calibration tasks of the full in-contract read."""
    res = json.load(open(path))
    return [k["task_id"] for k in res["kept"] if k["pool"] == "calibration"]


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--model", required=True, choices=L.MODELS)
    ap.add_argument("--calibration", default=RESULT)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    out = a.out or os.path.join(L.ROOT, "results", f"bank_v5_stability_{a.model}.json")
    assert not os.path.exists(out), f"refusing to overwrite {out}"
    df = pd.read_csv(a.scores, dtype={"task_id": str})
    df = df[df.model == a.model]
    cube, rungs = p_cube(df, calibration_ids(a.calibration))
    res = dict(model=a.model, **stability(cube, rungs), scores_sha256=L.sha_file(a.scores),
               calibration_sha256=L.sha_file(a.calibration), code_sha256=L.sha_file(os.path.abspath(__file__)))
    L.write_json(out, res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
