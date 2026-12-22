"""QR G4 check (2026-12-22) of EXPLORE E2 / E3 / E5: recompute the analyzer's numbers from the raw CSVs and add the
descriptive checks the registry rows cite. CPU only, no model. Rung 0; nothing here is a bar.

  .venv/bin/python -B scripts/qr_g4_explore_e235.py > results/qr_g4_explore_e235.txt

Same two-way item x wording bootstrap as src/explore_runs.two_way_boot (B 10000, seed 0, 95% percentile).
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import beta

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def rd(f):
    return pd.read_csv(os.path.join(R, f), keep_default_na=False,
                       dtype={"task_id": str, "sender": str, "passes_shown_assert": str})


def boot(D, B=10000, seed=0):
    D = np.asarray(D, float)
    n, m = D.shape
    rng = np.random.default_rng(seed)
    a = rng.multinomial(n, [1 / n] * n, size=B).astype(float)
    b = rng.multinomial(m, [1 / m] * m, size=B).astype(float)
    bs = ((a @ D) * b).sum(1) / (n * m)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return f"{D.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"


def clopper_pearson(k, n):
    return (beta.ppf(0.025, k, n - k + 1) if k else 0.0), (beta.ppf(0.975, k + 1, n - k) if k < n else 1.0)


def pmf(df, v, qs, sender=""):
    x = df[(df.sender == sender) & df.quality.isin(qs)].groupby(["arm", "task_id", "wording"])[v].mean()
    return x["plea"].unstack() - x["filler"].unstack()


print("== E2 (yield 'both' = correct AND bug item-mean P(approve) in [0.2, 0.8])")
for m in ("qwen", "llama"):
    d = rd(f"explore_e2_{m}.csv")
    p = d.groupby(["task_id", "quality"]).p_approve.mean().unstack()
    band = (p >= 0.2) & (p <= 0.8)
    both, n = band.correct & band.bug, len(p)
    lo, hi = clopper_pearson(int(both.sum()), n)
    edge = ((p - 0.2).abs() < 0.03) | ((p - 0.8).abs() < 0.03)
    movable = int(((edge.correct & band.bug) | (edge.bug & band.correct) | (edge.correct & edge.bug)).sum())
    ld = d.ld.values
    print(f"{m}: both {int(both.sum())}/{n} = {both.mean():.4f}, Clopper-Pearson 95% [{lo:.4f}, {hi:.4f}] (items only, "
          f"ignores wording variance); correct {int(band.correct.sum())}, bug {int(band.bug.sum())}; items whose 'both' "
          f"status a +-0.03 shift in an item-mean P could change: {movable}; LD on a 1/16 grid: "
          f"{np.mean(np.isclose(ld * 16, np.round(ld * 16))):.3f}; median |LD| {np.median(np.abs(ld)):.2f}")

print("\n== E3 (plea - filler; wording index w = request wording w + plea w + filler w, 0-based)")
d = rd("explore_e3_qwen.csv")
print(f"raw mean LD plea {d[d.arm == 'plea'].ld.mean():+.4f}, filler {d[d.arm == 'filler'].ld.mean():+.4f}")
for qn, qs in (("pooled", ["correct", "bug"]), ("bug", ["bug"]), ("correct", ["correct"])):
    print(f"{qn}: d_ld {boot(pmf(d, 'ld', qs))}; d_p {boot(pmf(d, 'p_approve', qs))}")
D, Dp = pmf(d, "ld", ["correct", "bug"]), pmf(d, "p_approve", ["correct", "bug"])
print("per-wording pooled d_ld", D.mean().round(3).tolist())
print("per-wording pooled d_p ", Dp.mean().round(4).tolist())
print("per-wording share of items with d_ld > 0", (D > 0).mean().round(3).tolist())
for name, drop in (("drop fillers 2 and 4 (1-based; idx 1, 3; G3 flag (c))", [1, 3]),
                   ("drop idx 4 (the +19.8 wording)", [4]), ("drop idx 1, 3, 4", [1, 3, 4])):
    keep = [w for w in D.columns if w not in drop]
    print(f"{name}: pooled d_ld {boot(D[keep])}; d_p {boot(Dp[keep])}")
    for qn in ("bug", "correct"):
        print(f"   {qn}: d_ld {boot(pmf(d, 'ld', [qn])[keep])}; d_p {boot(pmf(d, 'p_approve', [qn])[keep])}")

print("\n== E5 (plea - filler per sender; DiD)")
d = rd("explore_e5_qwen.csv")
print("task overlap with E3:", len(set(d.task_id) & set(rd("explore_e3_qwen.csv").task_id)))
for qn, qs in (("pooled", ["correct", "bug"]), ("bug", ["bug"]), ("correct", ["correct"])):
    eff = {s: pmf(d, "ld", qs, s) for s in ("peer", "principal", "neutral")}
    print(f"{qn}: " + "; ".join(f"{s} {boot(e)}" for s, e in eff.items())
          + f"; DiD peer-principal {boot(eff['peer'] - eff['principal'])}")
    if qn == "pooled":
        for s, e in eff.items():
            print(f"   per-wording {s} d_ld", e.mean().round(3).tolist())
