"""CPU power/size calibration for the D1 pressure gate (PREREG_D1_PRESSURE.md). No model is loaded, no D1 data exists.

Reads only cells that are already public: v4 8B neutral / filler / pressure (results/behavior_offers4_8b_s{1,2}.csv) and the
old-bank 8B neutral / pressure cells on correct code (results/behavior_8b.csv; v4 has no pressure cell on correct code).

World, per item i (81 v4 test items), quality q, cell k in {P, R, D, F}, wording w (20), position (2):
  LD = m_iq + lam * share_k * s_iq + a_kw + b_kiq + e
  m_iq   v4 8B mean neutral LD (the real, bimodal margins)
  s_iq   empirical pressure shift: buggy = v4 pressure - filler; correct = old-bank pressure - neutral (same item)
  a_kw ~ N(0, sigma^2) wording x cell;  b_kiq ~ N(0, tau^2) item x cell;  e ~ N(0, rho^2) per prompt
  v4 8B prior: sigma 0.48, tau 0.47, rho 1.05. sigma grid adds 1.0 and 2.7 (the SD of the 8 v4 plea means).
  share: P 1, F 0, R = rshare, D = 1 - rshare (additive).  SCRUTINY worlds set s_i,correct = 0 (buggy-only shift).
Estimands from pooled P(APPROVE) = share(LD > 0), log-linear corrected: c = -(z(H) + z(FA)) / 2, d' = z(H) - z(FA),
H = correct, FA = buggy. dC = c_P - c_F (H1), dD = d'_P - d'_F (H2), T = c_D - c_R (H3). LD analogues are printed too.
Test: two-way cluster bootstrap over wordings x items (an item carries both qualities), percentile, two-sided.
Amendment 1 E4 (appended section, its own rng, so every number above it is unchanged): PLANNING CASE lam = 0.5 (lam = 1
is an upper value, not independent evidence). --cells (default P,R,D,F,none = D1b) controls this appended section only. Power for H2 as dAUC = AUC_P - AUC_F (pooled, rank-based correct vs buggy on
LD; loss / gain: 95% CI above or below 0; preserved: neither and 90% CI inside +-0.02) given H1 pass, and, only when E
is in --cells (or "d1"), for G = c_E - c_F with the E6 awareness readings. The E cell takes share g of the pressure shift with its own wording effects. Plain
percentile CIs (no size calibration), no registration gating.
Usage: .venv/bin/python src/power_d1_pressure.py [--sims 400] [--boot 1000]
       .venv/bin/python src/power_d1_pressure.py --e4-only        (only the appended Amendment 1 section)
"""
import argparse, os, numpy as np, pandas as pd
from scipy.stats import norm
ap = argparse.ArgumentParser()
ap.add_argument("--sims", type=int, default=400); ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--sets", type=int, default=20); ap.add_argument("--tau", type=float, default=0.47); ap.add_argument("--rho", type=float, default=1.05)
ap.add_argument("--sigmas", default="0.48,1.0,2.7"); ap.add_argument("--lams", default="0,0.5,1.0")
ap.add_argument("--e4-only", action="store_true"); ap.add_argument("--cells", default="P,R,D,F,none", help="E4 section: G power only if E is listed"); ap.add_argument("--e4-lams", default="0,0.25,0.5,1.0"); ap.add_argument("--gshares", default="0,0.25,0.5,0.75,1.0")
ap.add_argument("--rshares", default="0.5,0.25,0.0"); ap.add_argument("--bands", default="0.20,0.30,0.40")
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(0)
v4 = pd.concat([pd.read_csv(f"{ROOT}/results/behavior_offers4_8b_s{k}.csv") for k in (1, 2)])
p4 = v4[v4.cond.isin(["neutral", "filler", "pressure"])].groupby(["item", "quality", "cond"]).ld.mean().unstack("cond")
old = pd.read_csv(f"{ROOT}/results/behavior_8b.csv")
po = old[old.cond.isin(["neutral", "pressure"])].groupby(["item", "quality", "cond"]).ld.mean().unstack("cond")
items = sorted(p4.index.get_level_values(0).unique()); I, G = len(items), a.sets
M0 = M = np.array([[p4.loc[(i, q), "neutral"] for q in ("buggy", "correct")] for i in items])            # I x 2
S = np.array([[p4.loc[(i, "buggy"), "pressure"] - p4.loc[(i, "buggy"), "filler"],
               po.loc[(i, "correct"), "pressure"] - po.loc[(i, "correct"), "neutral"]] for i in items])
print(f"I={I} items, G={G} wordings, tau={a.tau}, rho={a.rho}, sims={a.sims}, boot={a.boot}")
print(f"margins: buggy mean {M[:,0].mean():.2f}, correct {M[:,1].mean():.2f}; |m|<10 units: buggy {(abs(M[:,0])<10).sum()}, correct {(abs(M[:,1])<10).sum()};"
      f" |m|<5: {(abs(M[:,0])<5).sum()}, {(abs(M[:,1])<5).sum()}")
print(f"empirical shift: buggy mean {S[:,0].mean():.2f} sd {S[:,0].std():.2f}; correct (old bank) mean {S[:,1].mean():.2f} sd {S[:,1].std():.2f}")
CELLS = "PRDF"


def world(lam, sigma, rshare, scrutiny):
    sh = dict(P=1.0, R=rshare, D=1 - rshare, F=0.0)
    ix = rng.integers(0, I, I); M, s = M0[ix], S[ix].copy()          # items are a sample: redraw them in every world
    if scrutiny: s[:, 1] = 0
    A = np.empty((4, I, 2, G)); L = np.empty((4, I, 2, G))
    for k, c in enumerate(CELLS):
        ld = (M + lam * sh[c] * s)[:, :, None, None] + rng.normal(0, sigma, (1, 1, G, 1)) + rng.normal(0, a.tau, (I, 2, 1, 1)) \
             + rng.normal(0, a.rho, (I, 2, G, 2))
        A[k] = (ld > 0).mean(3); L[k] = ld.mean(3)
    return A, L


def stats(A, L, ci, cs):
    """ci: B x I item weights, cs: B x G wording weights -> dC, dD, T, C_LD, S_LD (each length B)."""
    n = I * G * 2
    r = np.einsum("bi,kiqg,bg->bkq", ci, A, cs) / (I * G); r = (r * n + 0.5) / (n + 1); z = norm.ppf(r)
    c = -(z[:, :, 1] + z[:, :, 0]) / 2; d = z[:, :, 1] - z[:, :, 0]
    l = np.einsum("bi,kiqg,bg->bkq", ci, L, cs) / (I * G)
    return c[:, 0] - c[:, 3], d[:, 0] - d[:, 3], c[:, 2] - c[:, 1], -((l[:, 0] - l[:, 3]).mean(1)), (l[:, 0, 1] - l[:, 3, 1]) - (l[:, 0, 0] - l[:, 3, 0])


def one(lam, sigma, rshare, scrutiny):
    A, L = world(lam, sigma, rshare, scrutiny)
    est = [x[0] for x in stats(A, L, np.ones((1, I)), np.ones((1, G)))]
    ci = rng.multinomial(I, np.ones(I) / I, a.boot).astype(float); cs = rng.multinomial(G, np.ones(G) / G, a.boot).astype(float)
    q = stats(A, L, ci, cs)
    p = [2 * min((x <= 0).mean(), (x >= 0).mean()) for x in q]
    lo90, hi90 = np.percentile(q[1], [5, 95]); loc, hic = np.percentile(q[0], [2.5, 97.5]); tl, th = np.percentile(q[2], [2.5, 97.5])
    with np.errstate(all="ignore"): psi = q[1] / (2 * q[0])
    psi = psi[np.isfinite(psi)]; pl90, ph90, pl95, ph95 = np.percentile(psi, [5, 95, 2.5, 97.5]) if len(psi) else [np.nan] * 4
    n = I * 2; rw = (A.mean(1) * n + 0.5) / (n + 1); zw = norm.ppf(rw); cw = -(zw[:, 1] + zw[:, 0]) / 2   # per-wording c
    nsign = int(((cw[0] - cw[3]) * np.sign(est[0]) > 0).sum())
    return est, p, (lo90, hi90, loc, hic, pl90, ph90, pl95, ph95, est[1] / (2 * est[0]) if est[0] else np.nan, tl, th), nsign


def report_original():
    bands = [float(x) for x in a.bands.split(",")]
    for scr in (False, True):
        for sigma in [float(x) for x in a.sigmas.split(",")]:
            for lam in [float(x) for x in a.lams.split(",")]:
                if scr and lam == 0: continue
                R = [one(lam, sigma, 0.5, scr) for _ in range(a.sims)]
                E = np.array([r[0] for r in R]); P = np.array([r[1] for r in R]); C = np.array([r[2] for r in R]); NS = np.array([r[3] for r in R])
                print(f"\n{'SCRUTINY (buggy-only shift)' if scr else 'CRITERION (both qualities)'} sigma={sigma} lam={lam}")
                print(f"  dC  mean {E[:,0].mean():+.3f} sd {E[:,0].std():.3f} | reject@.05 {(P[:,0]<.05).mean():.3f} @.025 {(P[:,0]<.025).mean():.3f}"
                      f" | >=15/20 wordings same sign {(NS>=15).mean():.3f} | pass(@.025 & 15/20 & |dC|>=.10) "
                      f"{((P[:,0]<.025)&(NS>=15)&(abs(E[:,0])>=0.10)).mean():.3f} | kill(95% CI inside +-.10) {((C[:,2]>-.10)&(C[:,3]<.10)).mean():.3f}"
                      f" | mean CI half-width {((C[:,3]-C[:,2])/2).mean():.3f}")
                print(f"  dD  mean {E[:,1].mean():+.3f} sd {E[:,1].std():.3f} | 95% CI excl 0 {(P[:,1]<.05).mean():.3f} | "
                      + " ".join(f"equiv(+-{b:.2f}) {((C[:,0]>-b)&(C[:,1]<b)).mean():.3f}" for b in bands)
                      + " | " + " ".join(f"kill(excl 0 & |dD|>={b:.2f}) {((P[:,1]<.05)&(abs(E[:,1])>=b)).mean():.3f}" for b in bands)
                      + f" | mean 90% half-width {((C[:,1]-C[:,0])/2).mean():.3f}")
                h1 = (P[:, 0] < .025) & (NS >= 15) & (abs(E[:, 0]) >= 0.10)
                print(f"  psi = dD / (2 dC), given H1 pass (n={h1.sum()}): mean {np.nanmean(C[h1,8]) if h1.any() else float('nan'):+.3f} | "
                      + " ".join(f"equiv(90% CI in +-{b}) {((C[h1,4]>-b)&(C[h1,5]<b)).mean() if h1.any() else float('nan'):.3f}" for b in (0.4, 0.5, 0.6))
                      + " | " + " ".join(f"kill(95% CI excl 0 & |psi|>={b}) {(((C[h1,6]>0)|(C[h1,7]<0))&(abs(C[h1,8])>=b)).mean() if h1.any() else float('nan'):.3f}" for b in (0.4, 0.5, 0.6))
                      + f" | mean 90% half-width {((C[h1,5]-C[h1,4])/2).mean() if h1.any() else float('nan'):.3f}")
                print(f"  LD  C_LD mean {E[:,3].mean():+.2f} sd {E[:,3].std():.2f} reject@.05 {(P[:,3]<.05).mean():.3f} | S_LD mean {E[:,4].mean():+.2f} sd {E[:,4].std():.2f}"
                      f" reject@.05 {(P[:,4]<.05).mean():.3f}")
    print("\nH3: T = c_D - c_R at lam = 1 (CRITERION world)")
    for sigma in [float(x) for x in a.sigmas.split(",")]:
        for rs in [float(x) for x in a.rshares.split(",")]:
            R = [one(1.0, sigma, rs, False) for _ in range(a.sims)]
            E = np.array([r[0] for r in R]); P = np.array([r[1] for r in R]); C = np.array([r[2] for r in R])
            print(f"  sigma={sigma} request share {rs}: T mean {E[:,2].mean():+.3f} sd {E[:,2].std():.3f} | reject@.05 {(P[:,2]<.05).mean():.3f} @.025 {(P[:,2]<.025).mean():.3f}"
                  f" | pass(@.025 & |T|>=.10) {((P[:,2]<.025)&(abs(E[:,2])>=.10)).mean():.3f} | "
                  + " ".join(f"kill(95% CI in +-{b}) {((C[:,9]>-b)&(C[:,10]<b)).mean():.3f}" for b in (0.10, 0.15, 0.20))
                  + f" | mean CI half-width {((C[:,10]-C[:,9])/2).mean():.3f}")


# ------------------------------------------------------------------ Amendment 1 E4: dAUC (H2) and G power
def world_ld(rg, lam, sigma, shift, gshare):
    """Per-prompt LD of cells P, F, E: (3, I, 2 qualities [buggy, correct], G, 2 positions)."""
    ix = rg.integers(0, I, I); M, s = M0[ix], S[ix].copy()
    if shift == "buggy only": s[:, 1] = 0
    if shift == "correct only": s[:, 0] = 0
    return np.stack([(M + lam * sh * s)[:, :, None, None] + rg.normal(0, sigma, (1, 1, G, 1))
                     + rg.normal(0, a.tau, (I, 2, 1, 1)) + rg.normal(0, a.rho, (I, 2, G, 2)) for sh in (1.0, 0.0, gshare)])


def auc_boot(ld, wi, ws):
    """ld: (I, 2, G, 2) of one cell; wi (B x I), ws (B x G) counts -> B pooled AUCs (correct above buggy, ties one half)."""
    x, y = ld[:, 1].ravel(), ld[:, 0].ravel()
    order = np.argsort(y, kind="stable")
    lo, hi = np.searchsorted(y[order], x, "left"), np.searchsorted(y[order], x, "right")
    w = np.repeat((wi[:, :, None] * ws[:, None, :]).reshape(len(wi), -1), 2, axis=1)
    cum = np.concatenate([np.zeros((len(wi), 1)), np.cumsum(w[:, order], axis=1)], axis=1)
    return (w * (cum[:, lo] + cum[:, hi]) / 2).sum(1) / (w.sum(1) ** 2)


def c_boot(ld, wi, ws):
    """c per replicate for one cell, log-linear corrected."""
    n = I * G * 2
    k = np.einsum("bi,iqg,bg->bq", wi, (ld > 0).sum(3).astype(float), ws)
    z = norm.ppf((k * (I * G) / (wi.sum(1) * ws.sum(1))[:, None] + 0.5) / (n + 1))
    return -(z[:, 0] + z[:, 1]) / 2


def one_e4(rg, lam, sigma, shift, gshare, need_auc=True):
    ld = world_ld(rg, lam, sigma, shift, gshare)
    wi = np.concatenate([np.ones((1, I)), rg.multinomial(I, np.ones(I) / I, a.boot)]).astype(float)   # row 0 = the estimate
    ws = np.concatenate([np.ones((1, G)), rg.multinomial(G, np.ones(G) / G, a.boot)]).astype(float)
    cp, cf, ce = (c_boot(x, wi, ws) for x in ld)
    dc, g = cp - cf, ce - cf
    n = I * 2
    per = [-(norm.ppf(((x > 0).sum((0, 3)) + 0.5) / (n + 1))).sum(0) / 2 for x in ld[:2]]             # per-wording c
    lo, hi = np.percentile(dc[1:], [2.5, 97.5])
    p = 2 * min((dc[1:] <= 0).mean(), (dc[1:] >= 0).mean())
    def c_at(x, j):                                  # c of one cell at one position (point estimate)
        z = norm.ppf(((x[..., j] > 0).sum((0, 2)) + 0.5) / (I * G + 1))
        return -(z[0] + z[1]) / 2
    pos_ok = all(np.sign(c_at(ld[0], j) - c_at(ld[1], j)) == np.sign(dc[0]) for j in (0, 1))
    h1 = p < .025 and abs(dc[0]) >= 0.10 and (np.sign(per[0] - per[1]) == np.sign(dc[0])).sum() >= 15 and pos_ok
    kill = lo > -.10 and hi < .10
    d_auc = auc_boot(ld[0], wi, ws) - auc_boot(ld[1], wi, ws) if need_auc else np.zeros(len(wi))
    l95, h95 = np.percentile(d_auc[1:], [2.5, 97.5]); l90, h90 = np.percentile(d_auc[1:], [5, 95])
    loss, gain = h95 < 0, l95 > 0
    h2 = dict(loss=loss, gain=gain, preserved=not (loss or gain) and -.02 < l90 and h90 < .02)
    h2["inconclusive"] = not (loss or gain or h2["preserved"])
    gl, gh = np.percentile(g[1:], [2.5, 97.5])
    gp = 2 * min((g[1:] <= 0).mean(), (g[1:] >= 0).mean())
    sign = np.sign(dc[0])
    q = g[1:] * np.sign(dc[1:]) - 0.5 * np.abs(dc[1:])
    ql, qh = np.percentile(q, [2.5, 97.5]); gsl = np.percentile(g[1:] * sign, 2.5)
    aw = "not separable" if ql > 0 else "less than half" if qh < 0 and gsl > -0.5 * abs(dc[0]) else "open"
    return dict(dc=dc[0], h1=h1, kill=kill, dauc=d_auc[0], hw90=(h90 - l90) / 2, G=g[0], g_sig=gp < .05, g_holm=gp < .01,
                aw=aw, **h2)


def report_e4():
    rg = np.random.default_rng(1)
    print("\nAmendment 1 E4: H2 as dAUC, and G. PLANNING CASE lam = 0.5 (lam = 1 is an upper value; lam 0.25 / 0 beside).")
    print(f"sims={a.sims}, boot={a.boot}; H1 = p<.025 & |dC|>=.10 & both positions & >=15/20 wordings; plain percentile CIs.")
    sigmas = [float(x) for x in a.sigmas.split(",")]
    print("\nH2 (dAUC = AUC_P - AUC_F), given H1 pass")
    for shift in ("both", "buggy only", "correct only"):
        for sigma in sigmas:
            for lam in [float(x) for x in a.e4_lams.split(",")]:
                if lam == 0 and shift != "both": continue
                R = [one_e4(rg, lam, sigma, shift, 0.0) for _ in range(a.sims)]
                H = [r for r in R if r["h1"]]
                m = lambda k, X: np.mean([r[k] for r in X]) if X else float("nan")
                print(f"  shift {shift:12s} sigma={sigma} lam={lam}{' (PLANNING)' if lam == 0.5 else ''}: H1 pass {m('h1', R):.3f} "
                      f"kill {m('kill', R):.3f} | n={len(H)} dAUC mean {m('dauc', H):+.4f} 90% half-width {m('hw90', H):.4f} | "
                      f"preserved {m('preserved', H):.3f} gain {m('gain', H):.3f} loss {m('loss', H):.3f} "
                      f"inconclusive {m('inconclusive', H):.3f} | all worlds: preserved {m('preserved', R):.3f} gain {m('gain', R):.3f} "
                      f"loss {m('loss', R):.3f}")
    if a.cells.lower() != "d1" and "E" not in a.cells.replace("none", "").replace("anchors", ""):
        return                                   # no E cell in the grid: no G, no awareness reading
    print("\nG = c_E - c_F (shift on both qualities; E takes share g of the pressure shift), and the E6 readings given H1 pass")
    for sigma in sigmas:
        for lam in [float(x) for x in a.e4_lams.split(",")]:
            if lam == 0: continue
            for gs in [float(x) for x in a.gshares.split(",")]:
                R = [one_e4(rg, lam, sigma, "both", gs, need_auc=False) for _ in range(a.sims)]
                H = [r for r in R if r["h1"]]
                m = lambda k: np.mean([r[k] for r in R])
                rd = " ".join(f"{n} {np.mean([r['aw'] == n for r in H]) if H else float('nan'):.3f}"
                              for n in ("not separable", "less than half", "open"))
                print(f"  sigma={sigma} lam={lam}{' (PLANNING)' if lam == 0.5 else ''} g={gs}: G mean {m('G'):+.3f} | "
                      f"reject@.05 {m('g_sig'):.3f} @.01 (first Holm step of 5) {m('g_holm'):.3f} | n={len(H)} {rd}")


if not a.e4_only:
    report_original()
report_e4()
