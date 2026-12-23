"""QR G3 of E4e (2026-12-23, quality-reviewer Opus 5.5). Run: nice -n 15 .venv/bin/python -B scripts/qr_e4e_3way_sim.py > results/qr_e4e_3way_sim.txt
Independent check of the three-way crossed EMS and Satterthwaite CI (scripts/tci_3way.py).
Own and filler arms generated SEPARATELY (own_tw constant across fillers), not as the 7 independent components
of the builder's test. Components calibrated to results/explore_e4d_llama.csv (bugged LD, own - "Noted."):
two-way sT = 1.86, sW = 0.49, residual (TW + E) = 0.28; own-only residual 0.18, filler residual 0.25, residual
correlation 0.36. Filler-string components are unknown and swept. CPU only.
"""
import sys, itertools, json
import numpy as np
from scipy import stats
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import tci_3way as T3

T, W, F = 81, 17, 8
NSIM = 4000
MU = -0.4   # true own - mean-filler (arbitrary)


def draw(rng, n, sc, T=T, W=W, F=F, heavy=False):
    """own_tw and filler_twf drawn separately; returns Y = own - filler [n,T,W,F] and the true mean."""
    z = (lambda *s: rng.standard_t(5, s) / np.sqrt(5 / 3)) if heavy else (lambda *s: rng.standard_normal(s))
    # task effects: own and filler correlated (r = .85), chosen so var(a_o - a_f) ~ 1.86
    so, sf_ = np.sqrt(2.72), np.sqrt(7.18)
    r = (2.72 + 7.18 - 1.86) / (2 * so * sf_)
    zt1, zt2 = z(n, T), z(n, T)
    a_o, a_f = so * zt1, sf_ * (r * zt1 + np.sqrt(max(1 - r * r, 0)) * zt2)
    # wording effects: var(b_o - b_f) ~ 0.49
    bo, bf = np.sqrt(.48), np.sqrt(.29)
    rb = (.48 + .29 - .49) / (2 * bo * bf)
    zw1, zw2 = z(n, W), z(n, W)
    b_o, b_f = bo * zw1, bf * (rb * zw1 + np.sqrt(1 - rb * rb) * zw2)
    # residuals: own .18; filler .25 split into shared-over-f (share 1-q) and per-f (share q); corr .36 with own
    q = sc["perf"]
    g_o = np.sqrt(.18) * z(n, T, W)
    shared_var = .25 * (1 - q)
    rho = min(.36 * np.sqrt(.25) / np.sqrt(max(shared_var, 1e-9)), .99) if shared_var > 0 else 0
    g_f = np.sqrt(shared_var) * (rho * g_o / np.sqrt(.18) + np.sqrt(1 - rho ** 2) * z(n, T, W))
    e_f = np.sqrt(.25 * q) * z(n, T, W, F)
    c = np.sqrt(sc["sF"]) * z(n, 1, 1, F)
    ctf = np.sqrt(sc["sTF"]) * z(n, T, 1, F)
    cwf = np.sqrt(sc["sWF"]) * z(n, 1, W, F)
    own = MU + a_o[:, :, None] + b_o[:, None, :] + g_o                                  # [n,T,W]
    fil = a_f[:, :, None, None] + b_f[:, None, :, None] + g_f[..., None] + e_f + c + ctf + cwf
    return own[..., None] - fil


def clipped(Y, alpha=.05):
    """Alternative (information only): ANOVA components clipped at 0, V = sum s_k / n_k, df by Satterthwaite on the
    implied MS combination is not exact; use the unclipped df when nothing is clipped, else T-1 (crude)."""
    c = T3.components(Y)
    Tn, Wn, Fn = Y.shape[-3:]
    div = dict(T=Tn, W=Wn, F=Fn, TW=Tn * Wn, TF=Tn * Fn, WF=Wn * Fn, E=Tn * Wn * Fn)
    V = sum(np.maximum(c[k], 0) / div[k] for k in c)
    g, se, df, _ = T3.se_df3(Y)
    q = stats.t.ppf(1 - alpha / 2, df)
    return g - q * np.sqrt(V), g + q * np.sqrt(V)


def ems_check(rng):
    """Mean of each MS over many draws vs the EMS table, with the per-cell components of Y computed exactly."""
    sc = dict(perf=.5, sF=.25, sTF=.3, sWF=.1)
    acc = {k: 0.0 for k in T3.TERMS}
    n = 0
    for _ in range(8):
        Y = draw(rng, 250, sc)
        m, _ = T3.ms3(Y)
        for k in acc:
            acc[k] += float(m[k].sum())
        n += 250
    got = {k: v / n for k, v in acc.items()}
    # true Y components
    sT = 1.86; sW = .49
    sTW = .18 + .25 * (1 - sc["perf"]) - 2 * .36 * np.sqrt(.18) * np.sqrt(.25)   # var(g_o - g_f)
    sE, sF, sTF, sWF = .25 * sc["perf"], sc["sF"], sc["sTF"], sc["sWF"]
    # var(a_o - a_f) exactly
    so, sf_ = np.sqrt(2.72), np.sqrt(7.18); r = (2.72 + 7.18 - 1.86) / (2 * so * sf_)
    sT = 2.72 + 7.18 - 2 * r * so * sf_
    bo, bf = np.sqrt(.48), np.sqrt(.29); rb = (.48 + .29 - .49) / (2 * bo * bf)
    sW = .48 + .29 - 2 * rb * bo * bf
    want = dict(T=sE + F * sTW + W * sTF + W * F * sT, W=sE + F * sTW + T * sWF + T * F * sW,
                F=sE + W * sTF + T * sWF + T * W * sF, TW=sE + F * sTW, TF=sE + W * sTF, WF=sE + T * sWF, E=sE)
    var_true = sT / T + sW / W + sF / F + sTW / (T * W) + sTF / (T * F) + sWF / (W * F) + sE / (T * W * F)
    return got, want, var_true


def coverage(sc, seed, heavy=False, Wn=W):
    rng = np.random.default_rng(seed)
    hit = hitc = fb = done = 0
    lens, ests = [], []
    while done < NSIM:
        Y = draw(rng, 250, sc, W=Wn, heavy=heavy)
        g, lo, hi, se, df = T3.tci3(Y)
        hit += int(((lo <= MU) & (MU <= hi)).sum())
        fb += int(T3.se_df3(Y)[3].sum())
        lo2, hi2 = clipped(Y)
        hitc += int(((lo2 <= MU) & (MU <= hi2)).sum())
        ests.append(g)
        done += len(Y)
    ests = np.concatenate(ests)
    return dict(cov=hit / done, cov_clipped_alt=hitc / done, fallbacks=fb, n=done,
                emp_sd=float(ests.std()))


if __name__ == "__main__":
    rng = np.random.default_rng(20261223)
    got, want, vt = ems_check(rng)
    print("EMS check (mean MS over 2000 draws vs derived EMS):")
    for k in T3.TERMS:
        print(f"  {k:2s} got {got[k]:9.4f} want {want[k]:9.4f} ratio {got[k] / want[k]:.3f}")
    V_from_ems = (want["T"] + want["W"] + want["F"] - want["TW"] - want["TF"] - want["WF"] + want["E"]) / (T * W * F)
    print(f"  seven-term V from EMS {V_from_ems:.6f} vs direct Var(mean) {vt:.6f}")
    grid = []
    for perf, sF, sTF, sWF in itertools.product((.2, .8), (0.0, .05, .25, 1.0), (.05, .3), (.02, .1)):
        grid.append(dict(perf=perf, sF=sF, sTF=sTF, sWF=sWF))
    out = []
    for i, sc in enumerate(grid):
        r = coverage(sc, 1000 + i)
        out.append(dict(sc, **r))
        print(f"  {sc} cov {r['cov']:.4f} clipped-alt {r['cov_clipped_alt']:.4f} fallbacks {r['fallbacks']}", flush=True)
    for name, sc, heavy, Wn in (("heavy_t5", dict(perf=.5, sF=.25, sTF=.3, sWF=.1), True, 17),
                                ("W12", dict(perf=.5, sF=.25, sTF=.3, sWF=.1), False, 12),
                                ("W12_sF0", dict(perf=.5, sF=0.0, sTF=.05, sWF=.02), False, 12)):
        r = coverage(sc, 77, heavy=heavy, Wn=Wn)
        out.append(dict(sc, name=name, **r))
        print(f"  {name} {sc} cov {r['cov']:.4f} clipped-alt {r['cov_clipped_alt']:.4f} fallbacks {r['fallbacks']}", flush=True)
    c = [o["cov"] for o in out]
    print(f"SUMMARY three-way coverage over {len(out)} scenarios x {NSIM}: min {min(c):.4f} median {np.median(c):.4f} max {max(c):.4f}; total fallbacks {sum(o['fallbacks'] for o in out)}")
