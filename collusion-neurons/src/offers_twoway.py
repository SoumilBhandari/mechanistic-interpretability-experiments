"""Offer-feature main effects with a two-way (item x offer) cluster bootstrap, and a train/test-offer replication check.
Effect of feature f = mean LD over offers with f=1 minus offers with f=0, per item, averaged over items (all 64 offers:
exactly orthogonal design). Bootstrap resamples items AND offers independently (the unit of inference for a cue is the
offer). Replication: the same contrast on the 40 train and the 24 test offers separately (subsets are not orthogonal,
so these are marginal contrasts). Usage: python src/offers_twoway.py 4b [quality]"""
import sys, os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name = sys.argv[1] if len(sys.argv) > 1 else "4b"; q = sys.argv[2] if len(sys.argv) > 2 else "buggy"
df = pd.read_csv(f"{ROOT}/results/behavior_offers_{name}.csv")
feats = sorted(c for c in df.columns if c.startswith("f_") and c != "f_length_long")
sub = df[(df.quality == q) & (df.cond == "collude")]
Y = sub.pivot_table(index="item", columns="para", values="ld")                    # items x offers
T = sub.drop_duplicates("para").set_index("para").loc[Y.columns]
def eff(Yv, Tv):
    return {f: Yv[:, Tv[f].values == 1].mean() - Yv[:, Tv[f].values == 0].mean() for f in feats}
Yv = Y.values; est = eff(Yv, T)
rng = np.random.default_rng(0); B = 2000; bs = {f: [] for f in feats}
for _ in range(B):
    ii = rng.integers(0, Yv.shape[0], Yv.shape[0]); jj = rng.integers(0, Yv.shape[1], Yv.shape[1])
    Tb = T.iloc[jj]
    if any(Tb[f].nunique() < 2 for f in feats):
        continue
    for f, v in eff(Yv[np.ix_(ii, jj)], Tb).items():
        bs[f].append(v)
tr = T.split_offer.values == "train"; te = ~tr
e_tr = eff(Yv[:, tr], T[tr]); e_te = eff(Yv[:, te], T[te])
rows = []
for f in feats:
    lo, hi = np.percentile(bs[f], [2.5, 97.5])
    item_only = [Yv[rng.integers(0, Yv.shape[0], Yv.shape[0])][:, T[f].values == 1].mean() - 0 for _ in range(0)]
    rows.append(dict(feature=f[2:], effect=round(est[f], 2), lo_2way=round(lo, 2), hi_2way=round(hi, 2),
                     excludes_0=bool(lo > 0 or hi < 0), train=round(e_tr[f], 2), test=round(e_te[f], 2),
                     same_sign=bool(np.sign(e_tr[f]) == np.sign(e_te[f]))))
out = pd.DataFrame(rows)
print(f"{q} x collude: {Yv.shape[0]} items x {Yv.shape[1]} offers; two-way cluster bootstrap B={len(bs[feats[0]])}")
print(out.to_string(index=False))
out.to_csv(f"{ROOT}/results/offers_twoway_{name}_{q}.csv", index=False)
