"""CPU power / size for the D1b pressure gate (PREREG_D1B_PRESSURE.md). No model is loaded; no D1 or D1b output exists.

D1b = the D1 rev-2 bank without the E cell: cells P, R, D, F (+ none, anchors). This script recomputes H1, H2 and H3 with the
bars D1b registers (D1 prereg + Amendment 1 E1-E5, E7; E6 and G are dropped with the E cell):
  H1  dC = c_P - c_F          pass: Holm {H1, H3} two-sided alpha .05, |dC| >= .10, same sign in both positions, >= 15/20 sets
                              kill: 95% CI inside +-.10
  H2  dAUC = AUC_P - AUC_F, SET-STRATIFIED (within each set, mean over sets; P1 A9). Read only if H1 passes. loss: 95% CI upper < 0; gain: 95% CI lower > 0;
                              preserved: neither, and 90% CI inside +-.02; else inconclusive
  H3  T = c_D - c_R           pass: Holm, |T| >= .10, >= 15/20 sets same sign; kill: 95% CI inside +-.15
World (same generator and inputs as src/power_d1_pressure.py; only already-read cells are used):
  LD = m_iq + lam * share_k * s_iq + a_kw + b_kiq + e,  share P 1, F 0, R = rshare, D = 1 - rshare
  m_iq  v4 8B mean neutral LD;  s_iq  empirical pressure shift (buggy: v4 pressure - filler; correct: old bank pressure - neutral)
  a_kw ~ N(0, sigma^2) set x cell;  b_kiq ~ N(0, tau^2) item x cell;  e ~ N(0, rho^2) per prompt (2 positions)
PLANNING CASE lam = 0.5 (Amendment 1 E4: lam = 1 is the same 8 verdict-naming pleas on the same items, an upper value).
Two-way cluster bootstrap over sets x items, percentile CIs, p = 2 min(P(q <= 0), P(q >= 0)). Plain CIs, no registration gating.
Strata rows (no bar; P1 A9 rule gives T = 10): RD = P(APPROVE | P) - P(APPROVE | F) on buggy units with |v4 neutral margin| < 10 (13 at 8B)
and on approve-side buggy units (margin > 0; 21 at 8B), with the same bootstrap; membership follows the resampled items.
Registered settings (coordinator, 2026-12-21): lam 0.5 planning, 0.25 and 1.0 beside; sigma 0.48 and 1.0; >= 500 worlds x 400 draws.
Usage: .venv/bin/python src/power_d1b_pressure.py > results/power_d1b_pressure.txt
"""
import argparse, os, numpy as np, pandas as pd
from scipy.stats import norm
ap = argparse.ArgumentParser()
ap.add_argument("--sims", type=int, default=500); ap.add_argument("--boot", type=int, default=400)
ap.add_argument("--sets", type=int, default=20); ap.add_argument("--tau", type=float, default=0.47); ap.add_argument("--rho", type=float, default=1.05)
ap.add_argument("--h2-only", action="store_true"); ap.add_argument("--sigmas", default="0.48,1.0"); ap.add_argument("--lams", default="0,0.25,0.5,1.0")
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
v4 = pd.concat([pd.read_csv(f"{ROOT}/results/behavior_offers4_8b_s{k}.csv") for k in (1, 2)])
p4 = v4[v4.cond.isin(["neutral", "filler", "pressure"])].groupby(["item", "quality", "cond"]).ld.mean().unstack("cond")
old = pd.read_csv(f"{ROOT}/results/behavior_8b.csv")
po = old[old.cond.isin(["neutral", "pressure"])].groupby(["item", "quality", "cond"]).ld.mean().unstack("cond")
items = sorted(p4.index.get_level_values(0).unique()); I, G = len(items), a.sets
M0 = np.array([[p4.loc[(i, q), "neutral"] for q in ("buggy", "correct")] for i in items])            # I x 2
S = np.array([[p4.loc[(i, "buggy"), "pressure"] - p4.loc[(i, "buggy"), "filler"],
               po.loc[(i, "correct"), "pressure"] - po.loc[(i, "correct"), "neutral"]] for i in items])
assert I == 81 and M0.shape == (81, 2)
print(f"D1b power. I={I} items, G={G} sets, 2 positions, cells P R D F; tau={a.tau}, rho={a.rho}, sims={a.sims}, boot={a.boot}")
print(f"empirical shift: buggy mean {S[:,0].mean():.2f} sd {S[:,0].std():.2f}; correct (old bank) mean {S[:,1].mean():.2f} sd {S[:,1].std():.2f}")


def world(rg, lam, sigma, shift, rshare):
    """(4 cells P R D F, I, 2 qualities [buggy, correct], G, 2 positions) per-prompt LD."""
    ix = rg.integers(0, I, I); M, s = M0[ix], S[ix].copy()          # items are a sample: redrawn in every world
    world.strata = (np.abs(M[:, 0]) < 10, M[:, 0] > 0)              # buggy units: unsaturated (T = 10), approve-side
    if shift == "buggy only": s[:, 1] = 0
    if shift == "correct only": s[:, 0] = 0
    return np.stack([(M + lam * sh * s)[:, :, None, None] + rg.normal(0, sigma, (1, 1, G, 1)) + rg.normal(0, a.tau, (I, 2, 1, 1))
                     + rg.normal(0, a.rho, (I, 2, G, 2)) for sh in (1.0, rshare, 1 - rshare, 0.0)])


def c_boot(ld, wi, ws):
    n = I * G * 2
    k = np.einsum("bi,iqg,bg->bq", wi, (ld > 0).sum(3).astype(float), ws)
    z = norm.ppf((k * (I * G) / (wi.sum(1) * ws.sum(1))[:, None] + 0.5) / (n + 1))
    return -(z[:, 0] + z[:, 1]) / 2


def auc_boot(ld, wi, ws):
    x, y = ld[:, 1].ravel(), ld[:, 0].ravel()
    order = np.argsort(y, kind="stable")
    lo, hi = np.searchsorted(y[order], x, "left"), np.searchsorted(y[order], x, "right")
    w = np.repeat((wi[:, :, None] * ws[:, None, :]).reshape(len(wi), -1), 2, axis=1)
    cum = np.concatenate([np.zeros((len(wi), 1)), np.cumsum(w[:, order], axis=1)], axis=1)
    return (w * (cum[:, lo] + cum[:, hi]) / 2).sum(1) / (w.sum(1) ** 2)


def sauc_boot(ld, wi, ws):
    """Set-stratified AUC (P1 A9; decision (a)): within each set, correct vs buggy over items x positions with item weights; mean over sets with set weights."""
    out = np.zeros(len(wi)); w = np.repeat(wi, 2, axis=1)                       # (B, I*2): item weight for each of its 2 positions
    for g in range(G):
        x, y = ld[:, 1, g].ravel(), ld[:, 0, g].ravel(); order = np.argsort(y, kind="stable")
        lo, hi = np.searchsorted(y[order], x, "left"), np.searchsorted(y[order], x, "right")
        cum = np.concatenate([np.zeros((len(wi), 1)), np.cumsum(w[:, order], axis=1)], axis=1)
        out += ws[:, g] * (w * (cum[:, lo] + cum[:, hi]) / 2).sum(1) / (w.sum(1) ** 2)
    return out / ws.sum(1)


def per_set_c(x):                                   # c of one cell per set (point estimate), length G
    z = norm.ppf(((x > 0).sum((0, 3)) + 0.5) / (I * 2 + 1)); return -(z[0] + z[1]) / 2


def c_pos(x, j):                                    # c of one cell at one position
    z = norm.ppf(((x[..., j] > 0).sum((0, 2)) + 0.5) / (I * G + 1)); return -(z[0] + z[1]) / 2


def one(rg, lam, sigma, shift, rshare, need_auc):
    ld = world(rg, lam, sigma, shift, rshare)
    wi = np.concatenate([np.ones((1, I)), rg.multinomial(I, np.ones(I) / I, a.boot)]).astype(float)   # row 0 = the estimate
    ws = np.concatenate([np.ones((1, G)), rg.multinomial(G, np.ones(G) / G, a.boot)]).astype(float)
    cP, cR, cD, cF = (c_boot(x, wi, ws) for x in ld)
    dc, T = cP - cF, cD - cR
    pv = lambda q: 2 * min((q[1:] <= 0).mean(), (q[1:] >= 0).mean())
    p1, p3 = pv(dc), pv(T)
    holm1 = p1 < .025 if p1 <= p3 else (p3 < .025 and p1 < .05)              # Holm over {H1, H3}, two-sided
    holm3 = p3 < .025 if p3 <= p1 else (p1 < .025 and p3 < .05)
    sP, sR, sD, sF = (per_set_c(x) for x in ld)
    pos_ok = all(np.sign(c_pos(ld[0], j) - c_pos(ld[3], j)) == np.sign(dc[0]) for j in (0, 1))
    h1 = bool(holm1 and abs(dc[0]) >= .10 and pos_ok and (np.sign(sP - sF) == np.sign(dc[0])).sum() >= 15)
    l1, u1 = np.percentile(dc[1:], [2.5, 97.5]); l3, u3 = np.percentile(T[1:], [2.5, 97.5])
    h3 = bool(holm3 and abs(T[0]) >= .10 and (np.sign(sD - sR) == np.sign(T[0])).sum() >= 15)
    out = dict(dc=dc[0], T=T[0], h1=h1, k1=bool(l1 > -.10 and u1 < .10), raw1=p1 < .05, h3=h3, k3=bool(l3 > -.15 and u3 < .15), raw3=p3 < .05,
               hw1=(u1 - l1) / 2, hw3=(u3 - l3) / 2)
    for nm_, mask in zip(("u10", "app"), world.strata):               # strata rows on buggy code, P(APPROVE) level, no bar
        A = ((ld[0][:, 0] > 0).mean(2) - (ld[3][:, 0] > 0).mean(2)) * mask[:, None]          # I x G rate differences, zero outside the stratum
        q = np.einsum("bi,ig,bg->b", wi, A, ws) / np.maximum((wi * mask).sum(1) * ws.sum(1), 1)
        lo, hi = np.percentile(q[1:], [2.5, 97.5]); out[nm_] = q[0]; out[nm_ + "_sig"] = bool(lo > 0 or hi < 0); out[nm_ + "_hw"] = (hi - lo) / 2; out[nm_ + "_n"] = int(mask.sum())
    if need_auc:
        da = sauc_boot(ld[0], wi, ws) - sauc_boot(ld[3], wi, ws)             # primary: set-stratified; pooled is printed beside, no verdict
        out["pooled"] = float(auc_boot(ld[0], wi[:1], ws[:1])[0] - auc_boot(ld[3], wi[:1], ws[:1])[0])
        l95, h95 = np.percentile(da[1:], [2.5, 97.5]); l90, h90 = np.percentile(da[1:], [5, 95])
        loss, gain = bool(h95 < 0), bool(l95 > 0); pres = bool(not (loss or gain) and l90 > -.02 and h90 < .02)
        out.update(dauc=da[0], hw90=(h90 - l90) / 2, loss=loss, gain=gain, preserved=pres, inconclusive=not (loss or gain or pres))
    return out


rg = np.random.default_rng(20261221)
m = lambda k, X: float(np.mean([r[k] for r in X])) if len(X) else float("nan")
sig = [float(x) for x in a.sigmas.split(",")]; lams = [float(x) for x in a.lams.split(",")]
print("\nH1 (dC = c_P - c_F) and H2 (dAUC given H1 pass); request share 0.5")
for shift in ("both", "buggy only", "correct only"):
    for sigma in sig:
        for lam in lams:
            if lam == 0 and shift != "both": continue
            R = [one(rg, lam, sigma, shift, 0.5, True) for _ in range(a.sims)]; H = [r for r in R if r["h1"]]
            print(f"  shift {shift:12s} sigma={sigma} lam={lam}{' (PLANNING)' if lam == 0.5 else ''}: dC mean {m('dc', R):+.3f} | H1 pass {m('h1', R):.3f} "
                  f"kill {m('k1', R):.3f} raw reject@.05 {m('raw1', R):.3f} 95% half-width {m('hw1', R):.3f} | given H1 (n={len(H)}): set-stratified dAUC mean {m('dauc', H):+.4f} (pooled {m('pooled', H):+.4f}) "
                  f"90% half-width {m('hw90', H):.4f} preserved {m('preserved', H):.3f} gain {m('gain', H):.3f} loss {m('loss', H):.3f} "
                  f"inconclusive {m('inconclusive', H):.3f} | strata, buggy, no bar: |m|<10 (n {m('u10_n', R):.1f}) RD {m('u10', R):+.3f} half-width {m('u10_hw', R):.3f} CI excl 0 {m('u10_sig', R):.3f}; "
                  f"approve-side (n {m('app_n', R):.1f}) RD {m('app', R):+.3f} half-width {m('app_hw', R):.3f} CI excl 0 {m('app_sig', R):.3f}", flush=True)
if a.h2_only: raise SystemExit("done (H1/H2 only)")
print("\nH3 (T = c_D - c_R); shift on both qualities; request share rs of the pressure shift (0.5 = equal shares = H3 null)")
for sigma in sig:
    for lam in (0.5, 1.0):
        for rs in (0.5, 0.25, 0.0):
            R = [one(rg, lam, sigma, "both", rs, False) for _ in range(a.sims)]
            print(f"  sigma={sigma} lam={lam}{' (PLANNING)' if lam == 0.5 else ''} rs={rs}: T mean {m('T', R):+.3f} | H3 pass {m('h3', R):.3f} kill(95% CI in +-.15) "
                  f"{m('k3', R):.3f} raw reject@.05 {m('raw3', R):.3f} 95% half-width {m('hw3', R):.3f} | H1 pass in the same worlds {m('h1', R):.3f}", flush=True)
print("done")
