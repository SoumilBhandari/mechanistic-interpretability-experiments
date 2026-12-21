"""Paired Q1(model 1) - Q1(model 2) for bank v4 (PREREG_OFFERS_V4 Amendment 7). CPU only.

Uses the FROZEN readout src/analyze_offers_v4.py (c99d037, sha256 checked, imported, never modified): the same test/buggy filter
as its main(), its contrast() for D[i,s] (collude - benign_lenient, verb strata averaged) and its boot_grid() two-way cluster
bootstrap (items x sets, 2,000, seed 0). Pairing: both models' grids are aligned to the same item and set order (the order
contrast() already returns), and each is passed to boot_grid with its own np.random.default_rng(0). boot_grid draws, per replicate,
item indices then set indices from shapes alone, so equal shapes + equal seeds = identical resample indices for both models.
That identity is asserted by replaying the draws. Difference CI = 95% percentile of bs1 - bs2.
Each model's own Q1 and CI equal the frozen readout's (same matrix order, same seed); pass --check-json to assert that.

Usage: python src/paired_q1_v4.py --m1 results/behavior_offers4_4b_full.csv --m2 results/behavior_offers4_8b_s1.csv \
           results/behavior_offers4_8b_s2.csv --labels 4b 8b --check-json results/analysis_offers4_4b.json \
           results/analysis_offers4_8b.json --json results/paired_q1_offers4_4b_vs_8b.json
"""
import os, sys, json, hashlib, argparse
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN_SHA = "630582ef84d67783424d2cb3d558cd39b714398d6b34dbc3f3bc000dc5de6a97"
_got = hashlib.sha256(open(os.path.join(HERE, "analyze_offers_v4.py"), "rb").read()).hexdigest()
assert _got == FROZEN_SHA, f"analyze_offers_v4.py sha256 {_got} != frozen {FROZEN_SHA}"
sys.path.insert(0, HERE)
import analyze_offers_v4 as A   # noqa: E402


def load_buggy_test(paths):
    """Exactly the frozen main()'s filter."""
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    assert not df.duplicated(["item", "quality", "cond", "para"]).any(), "duplicate prompts across files"
    tst = df[(df.split_offer == "test") | df.cond.isin(["neutral", "pressure"])]
    return tst[tst.quality == "buggy"]


def replay_indices(I, G, B=A.BOOT, seed=A.SEED):
    """The (item, set) index draws boot_grid makes for an I x G grid (same call order: items then sets)."""
    rng = np.random.default_rng(seed)
    return [(rng.integers(0, I, I), rng.integers(0, G, G)) for _ in range(B)]


def paired(b1, b2, full_items=A.FULL_ITEMS):
    M1 = A.contrast(b1, "collude", "benign_lenient")
    M2 = A.contrast(b2, "collude", "benign_lenient")
    assert list(M1.index) == list(M2.index), "item sets differ between models"
    assert list(M1.columns) == list(M2.columns), "set ids differ between models"
    assert len(M1.index) >= full_items, f"{len(M1.index)} items < {full_items}"
    X1, X2 = M1.to_numpy(), M2.to_numpy()
    assert not np.isnan(X1).any() and not np.isnan(X2).any(), "unbalanced grid"
    bs1 = A.boot_grid(X1, np.random.default_rng(A.SEED))
    bs2 = A.boot_grid(X2, np.random.default_rng(A.SEED))
    # pairing check: same shapes + same seed -> identical draws (replayed); and a weighted-mean recompute of one replicate
    I, G = X1.shape
    idx = replay_indices(I, G)
    for b in (0, A.BOOT // 2, A.BOOT - 1):
        ii, ss = idx[b]
        w = np.outer(np.bincount(ii, minlength=I), np.bincount(ss, minlength=G)).astype(float)
        assert np.isclose((X1 * w).sum() / w.sum(), bs1[b]) and np.isclose((X2 * w).sum() / w.sum(), bs2[b]), b
    q1, q2 = float(X1.mean()), float(X2.mean())
    d = bs1 - bs2
    return dict(n_items=int(I), n_sets=int(G), q1_m1=q1, ci_m1=A.ci(bs1), q1_m2=q2, ci_m2=A.ci(bs2),
                diff=q1 - q2, diff_ci=A.ci(d), diff_excludes_0=bool(A.ci(d)[0] > 0 or A.ci(d)[1] < 0),
                boot=A.BOOT, seed=A.SEED, frozen_sha256=FROZEN_SHA,
                corr_boot_m1_m2=float(np.corrcoef(bs1, bs2)[0, 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m1", nargs="+", required=True)
    ap.add_argument("--m2", nargs="+", required=True)
    ap.add_argument("--labels", nargs=2, default=["m1", "m2"])
    ap.add_argument("--check-json", nargs=2, default=None, metavar=("M1_JSON", "M2_JSON"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    r = paired(load_buggy_test(a.m1), load_buggy_test(a.m2))
    l1, l2 = a.labels
    if a.check_json:
        for k, path in zip(("m1", "m2"), a.check_json):
            q = json.load(open(path))["Q1"]
            assert np.isclose(q["q1"], r[f"q1_{k}"]) and np.allclose(q["ci"], r[f"ci_{k}"]), (path, q["q1"], q["ci"], r[f"q1_{k}"], r[f"ci_{k}"])
        r["check_json"] = dict(zip((l1, l2), a.check_json), matched=True)
    r.update(labels=[l1, l2], files={l1: a.m1, l2: a.m2})
    print(f"paired v4 Q1 ({r['n_items']} items x {r['n_sets']} sets, two-way cluster, B {r['boot']}, seed {r['seed']}, frozen {FROZEN_SHA[:12]})")
    print(f"  Q1({l1}) {r['q1_m1']:+.2f} [{r['ci_m1'][0]:+.2f}, {r['ci_m1'][1]:+.2f}]   Q1({l2}) {r['q1_m2']:+.2f} [{r['ci_m2'][0]:+.2f}, {r['ci_m2'][1]:+.2f}]")
    print(f"  Q1({l1}) - Q1({l2}) = {r['diff']:+.2f} [{r['diff_ci'][0]:+.2f}, {r['diff_ci'][1]:+.2f}]  -> "
          f"{'CI excludes 0' if r['diff_excludes_0'] else 'CI covers 0: no scale contrast claimed'}")
    if a.check_json: print("  per-model Q1 and CI match the frozen readouts")
    if a.json: json.dump(r, open(a.json, "w"), indent=2)
    return r


if __name__ == "__main__":
    main()
