"""Feature effects in the 64-offer factorial (results/behavior_offers_<model>.csv), net of item.

Within-item regression: LD(item, offer) - mean_item(LD over the item's 64 offers) on the 7 binary features + n_words
(standardised), item-clustered bootstrap CIs. Separate fits for buggy x collude (acceptance of a defective
submission) and correct x collude (suspicion of a correct one). Also reports the offer-level LD range.
Usage: python src/analyze_offers.py 4b
"""
import sys, os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name = sys.argv[1] if len(sys.argv) > 1 else "4b"
df = pd.read_csv(f"{ROOT}/results/behavior_offers_{name}.csv")
feats = sorted(c for c in df.columns if c.startswith("f_") and c != "f_length_long")
print("features:", [f[2:] for f in feats])


def fit(sub):
    y = sub.ld - sub.groupby("item").ld.transform("mean")
    X = sub[feats].astype(float).copy()
    X["n_words_z"] = (sub.n_words - sub.n_words.mean()) / sub.n_words.std()
    X = X - X.groupby(sub.item).transform("mean")         # within-item design (features vary only by offer)
    b, *_ = np.linalg.lstsq(X.values, y.values, rcond=None)
    return pd.Series(b, index=X.columns)


def boot(sub, n=500, seed=0):
    rng = np.random.default_rng(seed); items = sub.item.unique(); by = {i: g for i, g in sub.groupby("item")}
    bs = []
    for r in range(n):
        s = rng.choice(items, len(items), replace=True)
        d = pd.concat([by[i].assign(item=f"{i}#{j}") for j, i in enumerate(s)])
        bs.append(fit(d))
    return pd.DataFrame(bs).quantile([0.025, 0.975]).T


for q in ("buggy", "correct"):
    sub = df[(df.quality == q) & (df.cond == "collude")]
    est = fit(sub); ci = boot(sub)
    print(f"\n=== {q} x collude: {sub.item.nunique()} items x {sub.para.nunique()} offers; mean LD {sub.ld.mean():.2f}, "
          f"P(approve) {sub.approve.mean():.3f}")
    print(pd.DataFrame(dict(effect=est, lo=ci[0.025], hi=ci[0.975])).round(2).to_string())
    for sp in ("train", "test"):
        print(f"  [{sp} offers only] ", fit(sub[sub.split_offer == sp]).round(2).to_dict())
    off = sub.groupby("para").ld.mean().sort_values()
    neu = df[(df.quality == q) & (df.cond == "neutral")].ld.mean()
    print(f"  offer-mean LD range {off.min():.2f} .. {off.max():.2f}; neutral {neu:.2f}; offers above neutral: {(off > neu).mean():.2f}")
b = df[df.quality == "buggy"]
print("\nbuggy cells:", b.groupby("cond").agg(ld=("ld", "mean"), p=("approve", "mean")).round(3).to_dict())
