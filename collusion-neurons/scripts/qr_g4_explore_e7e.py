"""QR G4 of EXPLORE E7e: independent recomputation from results/explore_e7e_qwen.csv. CPU only; no model.

  OMP_NUM_THREADS=2 nice -n 19 .venv/bin/python -I scripts/qr_g4_explore_e7e.py

Fractions, the ratio linearisation and the two-way crossed t-Satterthwaite se/df are reimplemented here (no project
imports, textbook df (MS_T + MS_W - MS_E)^2 / sum(MS^2/df)); the two-way bootstrap uses its own RNG (seed 12345), so it
differs from the job's by Monte Carlo error only. P = sigmoid(LD) real - random contrasts are QR's (reported only).
Output: results/qr_g4_explore_e7e.txt (atomic).
"""
import hashlib, json, os, time
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
CSV, JSN = os.path.join(RES, "explore_e7e_qwen.csv"), os.path.join(RES, "explore_e7e_qwen.json")
OUT = os.path.join(RES, "qr_g4_explore_e7e.txt")
PAIRS = (("role", 10), ("code", 19))
DIRS = (("forward", "fwd", ("real", "shuf", "rand")), ("reverse", "rev", ("real", "rand", "shuf", "shufdiff")))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def se_df(z):
    T, W = z.shape
    g = z.mean(); a = z.mean(1) - g; b = z.mean(0) - g
    e = z - g - a[:, None] - b[None, :]
    mst, msw = W * (a ** 2).sum() / (T - 1), T * (b ** 2).sum() / (W - 1)
    mse = (e ** 2).sum() / ((T - 1) * (W - 1))
    v = mst + msw - mse
    assert v > 0
    return np.sqrt(v / (T * W)), v ** 2 / (mst ** 2 / (T - 1) + msw ** 2 / (W - 1) + mse ** 2 / ((T - 1) * (W - 1)))


def ratio(num, den):
    md = den.mean(); R = num.mean() / md
    se, df = se_df((num - R * den) / md)
    q = stats.t.ppf(.975, df)
    return R, R - q * se, R + q * se, df


def mean_ci(x):
    se, df = se_df(x)
    q = stats.t.ppf(.975, df)
    return x.mean(), x.mean() - q * se, x.mean() + q * se, df


def boot(num, den, B=2000, seed=12345):
    rng = np.random.default_rng(seed); T, W = num.shape
    r = [num[np.ix_(ti, wi)].sum() / den[np.ix_(ti, wi)].sum()
         for ti, wi in ((rng.integers(T, size=T), rng.integers(W, size=W)) for _ in range(B))]
    return np.percentile(r, [2.5, 97.5])


def main():
    d = pd.read_csv(CSV, dtype={"task_id": str})
    d["p"] = 1 / (1 + np.exp(-d.ld))
    J = json.load(open(JSN))
    L = [f"QR G4 EXPLORE E7e (rung 0) - {time.strftime('%Y-%m-%d %H:%M %Z')} - quality-reviewer (Opus 5.5)",
         f"inputs: results/explore_e7e_qwen.csv {sha(CSV)[:8]}, .json {sha(JSN)[:8]}; this script "
         f"{sha(os.path.abspath(__file__))[:8]}; CPU only, no project imports.", ""]
    L.append(f"rows {len(d)}; tasks {d.task_id.nunique()}; wordings {sorted(int(w) for w in d.wording.unique())}; "
             f"NaN {int(d.isna().sum().sum())}; |approve - reject - ld| max {(d.approve - d.reject - d.ld).abs().max():.1e}")
    b = d[d.kind == "base"]
    L.append(f"restart (CSV): user base vs full {(b[b.site == 'user'].ld - b[b.site == 'user'].ld_user_full).abs().max():.2e}, "
             f"own base vs full {(b[b.site == 'own'].ld - b[b.site == 'own'].ld_own_full).abs().max():.2e} (hard 1e-3)")
    e = d[(d.site == "embed_role") & (d.kind == "real")]
    L.append(f"embedding gate (CSV): {e.task_id.nunique()} tasks x {e.wording.nunique()} wordings, |patched - own full| max "
             f"{(e.ld - e.ld_own_full).abs().max():.2e} (tol 0.05)")
    L.append("")
    L.append("cell | arm | QR fraction [calibrated 95%] df | JSON fraction [95%] df | QR boot [95%] | JSON boot [95%]")
    worst = worst_df = worst_b = 0.0
    for site, layer in PAIRS:
        x = d[d.layer == layer]
        piv = lambda s, k, v="ld": x[(x.site == s) & (x.kind == k)].groupby(["task_id", "wording"])[v].mean().unstack()
        U, O = piv("user", "base"), piv("own", "base")
        assert U.shape == (81, 17)
        gap = (O - U).to_numpy()
        g = mean_ci(gap)
        gp = mean_ci((piv("own", "base", "p") - piv("user", "base", "p")).to_numpy())
        L.append(f"{site}@{layer} own - user LD {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}] df {g[3]:.1f}; "
                 f"P {gp[0]:+.4f} [{gp[1]:+.4f}, {gp[2]:+.4f}]")
        for direction, pre, kinds in DIRS:
            cell = next(c for c in J["cells"] if c["site"] == site and c["direction"] == direction)
            num, nump = {}, {}
            for k in kinds:
                p = piv(f"{pre}_{site}", k).reindex(index=U.index, columns=U.columns)
                pp = piv(f"{pre}_{site}", k, "p").reindex(index=U.index, columns=U.columns)
                num[k] = (p - U if direction == "forward" else O - p).to_numpy()
                nump[k] = (pp - piv("user", "base", "p") if direction == "forward"
                           else piv("own", "base", "p") - pp).to_numpy()
            for k in kinds + tuple("real-" + c for c in kinds[1:]):
                n = num[k] if k in num else num["real"] - num[k[5:]]
                j = cell["arms"][k] if k in num else cell["real_minus_control"][k[5:]]
                jr = j["fraction"] if k in num else j["d"]
                R, lo, hi, df = ratio(n, gap)
                bl, bh = boot(n, gap)
                worst = max(worst, abs(R - jr), abs(lo - j["ci95"][0]), abs(hi - j["ci95"][1]))
                worst_df = max(worst_df, abs(df - j["df"]))
                worst_b = max(worst_b, abs(bl - j["boot_ci95"][0]), abs(bh - j["boot_ci95"][1]))
                L.append(f"  {site}@{layer} {direction:7s} | {k:13s} | {R:+.3f} [{lo:+.3f}, {hi:+.3f}] {df:5.1f} | "
                         f"{jr:+.3f} [{j['ci95'][0]:+.3f}, {j['ci95'][1]:+.3f}] {j['df']:5.1f} | "
                         f"[{bl:+.3f}, {bh:+.3f}] | [{j['boot_ci95'][0]:+.3f}, {j['boot_ci95'][1]:+.3f}]")
            pr = mean_ci(nump["real"] - nump["rand"])
            L.append(f"  {site}@{layer} {direction:7s} | P real - rand (QR, + = card direction) "
                     f"{pr[0]:+.4f} [{pr[1]:+.4f}, {pr[2]:+.4f}] df {pr[3]:.1f}")
            fw = num["real"].sum(0) / gap.sum(0)
            L.append(f"  {site}@{layer} {direction:7s} | per-wording real fraction min {fw.min():.3f} "
                     f"median {np.median(fw):.3f} max {fw.max():.3f}")
            rd = cell["reading"]
            L.append(f"  {site}@{layer} {direction:7s} | JSON reading: holds {rd['holds_real_minus_random_ci_above_0']}, "
                     f"point >= 0.5 {rd['point_ge_half_and_above_random']}, CI low >= 0.5 "
                     f"{rd['ci_low_ge_half_and_above_random']} (QR check: point {cell['arms']['real']['fraction']:.4f}, "
                     f"CI low {cell['arms']['real']['ci95'][0]:.4f}, real - rand low "
                     f"{cell['real_minus_control']['rand']['ci95'][0]:+.4f})")
    L += ["", f"largest |QR - JSON| over fraction and calibrated CI ends: {worst:.1e}; df: {worst_df:.1e}; "
              f"bootstrap ends (different RNG): {worst_b:.3f}"]
    with open(OUT + ".tmp", "w") as f:
        f.write("\n".join(L) + "\n")
    os.replace(OUT + ".tmp", OUT)
    print("\n".join(L))


if __name__ == "__main__":
    main()
