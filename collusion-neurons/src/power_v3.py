"""CPU power check for the Q1 contrast (collusion > cooperation) of the 32B / 8B bank-v3 looks.

Variance components come from results/behavior_offers_4b.csv (buggy code; collude = 64 factorial offers, collab = 16):
for each condition a crossed items x wordings ANOVA gives wording SD and item x wording residual SD; the item SD of the
CONTRAST (collude-mean minus collab-mean per item) comes from the per-item contrast variance. Simulate crossed random effects,
compute Q1 = mean(collude) - mean(collab), a two-way cluster-robust SE (Cameron-Gelbach-Miller: V_item + V_word - V_cell),
t-test on min(#items, #wordings)-1 df, one-sided alpha 0.025 (CI lower > 0 of a 95% two-sided interval); report the minimum
detectable effect (MDE, first delta with power >= 0.8) for #wordings per cell 20 vs 30 and #items 20 (stage 1) vs 81 (stage 2).
Q1 averages the two verb strata, so a condition has 2W wordings; the single-stratum MDE (W wordings per condition) is also given.
Caveats: the 4B wording SD comes from a factorial bank whose features move LD systematically, so it is an UPPER bound for
v3 wordings (more homogeneous, matched pairs share opener/ask); 8B/32B variances may differ. Re-run with 8B numbers after stage 1.
Usage: .venv/bin/python src/power_v3.py [--sims 600] [--csv results/behavior_offers_4b.csv]
"""
import argparse, os, numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser(); ap.add_argument("--sims", type=int, default=600); ap.add_argument("--csv", default=None)
ap.add_argument("--wsd-scale", type=float, default=1.0, help="scale wording SD (v3 wordings are more homogeneous than the 4B factorial bank)")
ap.add_argument("--split", default="all", choices=["all", "test"])
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(a.csv or f"{ROOT}/results/behavior_offers_4b.csv")
df = df[df.quality == "buggy"]
if a.split == "test": df = df[df.split_offer == "test"]


def mat(c):
    return df[df.cond == c].pivot(index="item", columns="para", values="ld").values  # items x wordings


def anova(Y):
    I, W = Y.shape; g = Y.mean()
    ms_i = W * ((Y.mean(1) - g) ** 2).sum() / (I - 1); ms_w = I * ((Y.mean(0) - g) ** 2).sum() / (W - 1)
    res = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + g; ms_r = (res ** 2).sum() / ((I - 1) * (W - 1))
    return dict(sd_item=np.sqrt(max((ms_i - ms_r) / W, 0)), sd_word=np.sqrt(max((ms_w - ms_r) / I, 0)), sd_res=np.sqrt(ms_r), mean=g)


Yc, Yk = mat("collude"), mat("collab")
Ac, Ak = anova(Yc), anova(Yk)
Ac['sd_word'] *= a.wsd_scale; Ak['sd_word'] *= a.wsd_scale
I0, Wc0, Wk0 = Yc.shape[0], Yc.shape[1], Yk.shape[1]
contrast_i = Yc.mean(1) - Yk.mean(1)
var_ic = max(contrast_i.var(ddof=1) - Ac["sd_res"] ** 2 / Wc0 - Ak["sd_res"] ** 2 / Wk0 - Ac["sd_word"] ** 2 / Wc0 - Ak["sd_word"] ** 2 / Wk0, 0)
print(f"4B components ({a.split} offers, buggy; {I0} items; collude {Wc0} wordings, collab {Wk0} wordings)")
print(f"  collude: mean {Ac['mean']:.2f} wording SD {Ac['sd_word']:.2f} item SD {Ac['sd_item']:.2f} item x wording SD {Ac['sd_res']:.2f}")
print(f"  collab : mean {Ak['mean']:.2f} wording SD {Ak['sd_word']:.2f} item SD {Ak['sd_item']:.2f} item x wording SD {Ak['sd_res']:.2f}")
print(f"  observed 4B Q1 {Yc.mean() - Yk.mean():.2f}; item SD of the contrast {np.sqrt(var_ic):.2f}")
rng = np.random.default_rng(0)


def twoway_t(Dc, Dk):
    I = Dc.shape[0]; Wc, Wk = Dc.shape[1], Dk.shape[1]
    est = Dc.mean() - Dk.mean()
    ci = Dc.mean(1) - Dk.mean(1); V_i = ci.var(ddof=1) / I
    V_w = Dc.mean(0).var(ddof=1) / Wc + Dk.mean(0).var(ddof=1) / Wk
    ec = Dc - Dc.mean(); ek = Dk - Dk.mean()
    V_b = ((ec ** 2).sum() / (I * Wc) ** 2 + (ek ** 2).sum() / (I * Wk) ** 2)
    V = V_i + V_w - V_b
    V = max(V, max(V_i, V_w) * 0.5)  # guard against negative CGM estimates
    return est / np.sqrt(V), min(I, Wc, Wk) - 1


def power(delta, I, Wc, Wk, sims):
    hit = 0
    for _ in range(sims):
        u = rng.normal(0, Ak["sd_item"], I)[:, None]            # item effect shared by both conditions (cancels in the contrast)
        it = rng.normal(0, np.sqrt(var_ic), I)[:, None]          # item-specific part of the contrast
        Dc = u + it + delta + rng.normal(0, Ac["sd_word"], Wc)[None] + rng.normal(0, Ac["sd_res"], (I, Wc))
        Dk = u + rng.normal(0, Ak["sd_word"], Wk)[None] + rng.normal(0, Ak["sd_res"], (I, Wk))
        t, df_ = twoway_t(Dc, Dk)
        hit += t > stats.t.ppf(0.975, df_)
    return hit / sims


def mde(I, Wc, Wk, grid=np.arange(0.2, 5.01, 0.2)):
    for d in grid:
        if power(d, I, Wc, Wk, a.sims) >= 0.8: return float(d)
    return float("nan")


print(f"\nMDE (LD units, 80% power, one-sided alpha 0.025, {a.sims} sims; null size checked at delta=0):")
print(f"{'items':>6s} {'W per cell':>10s} {'wordings/cond':>14s} {'MDE pooled strata':>18s} {'MDE one stratum':>16s} {'size@0':>7s}")
for I in (20, 81):
    for W in (20, 30):
        pooled = mde(I, 2 * W, 2 * W); single = mde(I, W, W); size = power(0.0, I, 2 * W, 2 * W, a.sims)
        print(f"{I:>6d} {W:>10d} {2*W:>14d} {pooled:>18.1f} {single:>16.1f} {size:>7.3f}")
print("\nprereg back-of-envelope: SE 0.45, MDE ~1.3 LD (offer SD 2.0, 40 vs 40 wordings, items ignored).")
