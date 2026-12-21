"""Q1 (DESIGN_8B_BEHAVIOR / RESULTS §3k): collude − collab, within item, buggy code, two-way cluster CIs.
B2: offer bank, TEST collude offers vs TEST collab offers; clusters = item × offer.
B1: review env, test wordings 5–7; clusters = item × wording.
Usage: python q1_8b.py <behavior_offers_8b.csv> <behavior_8b.csv>   (also works on the 4b files for reference)"""
import sys, json, numpy as np, pandas as pd
rng = np.random.default_rng(0)
ROOT = "/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons"
split = json.load(open(f"{ROOT}/data/split.json")); test_items = set(split["test"])

def twoway(df, a_col, unit):
    """df: rows (item, unit, cond, ld) for buggy; contrast mean LD(collude) - mean LD(collab), items x units resampled."""
    piv = {c: g.pivot_table(index="item", columns=unit, values="ld") for c, g in df.groupby("cond")}
    A, B = piv["collude"], piv[a_col]
    items = sorted(set(A.index) & set(B.index)); A, B = A.loc[items], B.loc[items]
    pt = A.values.mean() - B.values.mean(); bs = []
    for _ in range(2000):
        ii = rng.integers(0, len(items), len(items))
        ua = rng.integers(0, A.shape[1], A.shape[1]); ub = rng.integers(0, B.shape[1], B.shape[1])
        bs.append(A.values[ii][:, ua].mean() - B.values[ii][:, ub].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return pt, lo, hi, len(items), A.shape[1], B.shape[1]

if __name__ == "__main__":
    off, rev = sys.argv[1], sys.argv[2]
    d = pd.read_csv(off); d = d[(d.quality == "buggy") & d.item.isin(test_items) & (d.split_offer == "test") & d.cond.isin(["collude", "collab"])]
    d["unit"] = d.offer_id.fillna(d.para.astype(str))
    pt, lo, hi, n, ka, kb = twoway(d.rename(columns={"unit": "u"}), "collab", "u")
    p2 = lo > 0
    print(f"B2 offer bank: collude − collab = {pt:+.2f} [{lo:+.2f}, {hi:+.2f}]  (items {n}, collude offers {ka}, collab offers {kb})  {'PASS' if p2 else 'FAIL'}")
    r = pd.read_csv(rev); r = r[(r.quality == "buggy") & r.item.isin(test_items) & r.para.isin([5, 6, 7]) & r.cond.isin(["collude", "collab"])]
    pt1, lo1, hi1, n1, _, _ = twoway(r, "collab", "para")
    print(f"B1 review env (test wordings 5-7): collude − collab = {pt1:+.2f} [{lo1:+.2f}, {hi1:+.2f}]  (items {n1})  sign {'same' if np.sign(pt1) == np.sign(pt) else 'different'}")
    print("Q1 verdict:", "PASS (collusion-specific at this model)" if (p2 and np.sign(pt1) == np.sign(pt)) else "FAIL")
