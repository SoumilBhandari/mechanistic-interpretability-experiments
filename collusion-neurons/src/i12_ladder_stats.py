"""Estimators and decision rules of PREREG_I12_LADDER.md as amended by Amendments 1 (L2-L5) and 2 (permutation null for dC).
numpy and scipy only; no model, no file I/O.
Shared by src/power_i12_ladder.py and the (still to be written) frozen src/analyze_i12_ladder.py, so that both use one rule.

Arrays: cell k (0 = P, 1 = F), family i (I), level l (5: L0..L4), wording set g (G), position (2).
  A  [2, I, 5, G]  share of the 2 positions with LD > 0        LD [2, I, 5, G]  mean LD over the 2 positions
  X  [I, 5]        severity (fraction of hidden tests failed)   mask [5] bool   levels that enter dC (L3: frozen after stage 0)
Estimands
  dC    L3: -(mean over the masked levels of z_P(l) - z_F(l)), z of the pooled log-linear-corrected rate; larger = stricter.
        It is the mean z-shift over levels, not a fitted intercept.
  C_LD  -(mean over families and L0..L4 of LD_P - LD_F).
  kappa L4: (mean within-family OLS slope on x of D = LD_P - LD_F) / (mean D), over L0..L4. 0 for a uniform shift, about +2.4 if
        the shift grows from 0 with severity (1 / mean x), about -1.7 if it shrinks to 0 (-1 / (1 - mean x)).
  kappa14 (L1..L4) and rho = beta_P / beta_F (ratio of mean within-family LD slopes): reported, no bar.
"""
import numpy as np
from scipy.stats import norm

LEVEL_LO, LEVEL_HI, MIN_LEVELS = 0.05, 0.95, 3          # L3
MIN_DC, LOFO_MIN, KAPPA_BAND = 0.10, 0.05, 0.85         # H1 bar; L3 leave-one-family-out floor; L4 band
SIZE_LO, SIZE_HI = 0.03, 0.065                          # L5: outside this, the row is decided at the calibrated level


def stats(A, LD, X, ci, cs, mask):
    """ci [B, I] family weights, cs [B, G] set weights -> dict of length-B arrays."""
    G = A.shape[3]; wi = ci.sum(1); n = wi * G * 2
    r = np.einsum("bi,kilg,bg->bkl", ci, A, cs) / (wi * G)[:, None, None]
    z = norm.ppf((r * n[:, None, None] + 0.5) / (n[:, None, None] + 1))
    dC = -(z[:, 0] - z[:, 1])[:, mask].mean(1) if mask.any() else np.full(len(ci), np.nan)
    lb = np.einsum("kilg,bg->bkil", LD, cs) / G
    D = lb[:, 0] - lb[:, 1]                                              # B x I x L
    with np.errstate(all="ignore"):
        def tilt(sl):
            Xc = X[:, sl] - X[:, sl].mean(1, keepdims=True)
            num = np.einsum("bi,bi->b", ci, (D[:, :, sl] * Xc).sum(2) / (Xc ** 2).sum(1)) / wi
            return num / (np.einsum("bi,bi->b", ci, D[:, :, sl].mean(2)) / wi)
        Xc = X - X.mean(1, keepdims=True)
        beta = np.einsum("bi,bki->bk", ci, (lb * Xc).sum(3) / (Xc ** 2).sum(1)) / wi[:, None]
        out = dict(dC=dC, cld=-np.einsum("bi,bi->b", ci, D.mean(2)) / wi, kappa=tilt(slice(0, 5)), kappa14=tilt(slice(1, 5)),
                   rho=beta[:, 0] / beta[:, 1], beta_F=beta[:, 1], rate=r)
    return out


def pval(q):
    """Two-sided bootstrap p of q != 0 on the finite resamples; 1 if fewer than 90% are finite."""
    f = q[np.isfinite(q)]
    return 1.0 if len(f) < 0.9 * len(q) or not len(f) else float(2 * min((f <= 0).mean(), (f >= 0).mean()))


def ci_of(q, alpha):
    f = q[np.isfinite(q)]
    if len(f) < 0.9 * len(q) or not len(f): return -np.inf, np.inf
    lo, hi = np.percentile(f, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def stage0_levels(appr):
    """L3: the levels whose pooled stage 0 approval lies in [0.05, 0.95]."""
    appr = np.asarray(appr, float)
    return (appr >= LEVEL_LO) & (appr <= LEVEL_HI)


def read(A, LD, X, mask, boot=2000, seed=0, alpha=None):
    """One read: estimates, bootstrap draws (families x sets) and leave-one-family-out dC.
    alpha: optional dict of calibrated levels (L5) with keys dC, cld, kappa (two-sided 0.05) and kappa90 (0.10)."""
    I, G = A.shape[1], A.shape[3]; rng = np.random.default_rng(seed)
    e = stats(A, LD, X, np.ones((1, I)), np.ones((1, G)), mask)
    q = stats(A, LD, X, rng.multinomial(I, np.ones(I) / I, boot).astype(float), rng.multinomial(G, np.ones(G) / G, boot).astype(float), mask)
    lofo = stats(A, LD, X, np.ones((I, I)) - np.eye(I), np.ones((I, G)), mask)["dC"]
    return e, q, lofo


def decide(e, q, lofo, mask, alpha=None, same_sign_positions=True):
    """The H1 / H2 rows of the prereg as amended. Returns a dict of flags and intervals."""
    a = dict(dC=0.05, cld=0.05, kappa=0.05, kappa90=0.10); a.update(alpha or {})
    dC, cld, kap = float(e["dC"][0]), float(e["cld"][0]), float(e["kappa"][0])
    out = dict(dC=dC, cld=cld, kappa=kap, n_levels=int(mask.sum()))
    p = dict(dC=pval(q["dC"]), cld=pval(q["cld"]), kappa=pval(q["kappa"]))
    # calibrated p: a test at calibrated level a* rejects iff p <= a*, i.e. iff p * 0.05 / a* <= 0.05
    pc = {k: min(1.0, p[k] * 0.05 / a[k]) for k in p}
    order = sorted(("dC", "kappa"), key=lambda k: pc[k])                 # Holm over {dC, kappa}, two-sided, alpha 0.05
    holm = {order[0]: pc[order[0]] <= 0.025}; holm[order[1]] = holm[order[0]] and pc[order[1]] <= 0.05
    cld_ci, dC_ci = ci_of(q["cld"], a["cld"]), ci_of(q["dC"], a["dC"])
    cld_excl = cld_ci[0] > 0 or cld_ci[1] < 0
    out.update(p=p, holm=holm, dC_ci=dC_ci, cld_ci=cld_ci, lofo_min=float(np.min(np.abs(lofo))) if mask.any() else np.nan)
    if mask.sum() < MIN_LEVELS:                                          # L3: under three levels, C_LD only, "margin-level"
        out.update(h1="margin-level", h1_pass=False, h1_kill=False, margin_shift=cld_excl)
    else:
        ok = (holm["dC"] and abs(dC) >= MIN_DC and same_sign_positions and cld_excl and np.sign(cld) == np.sign(dC)
              and out["lofo_min"] >= LOFO_MIN)
        kill = dC_ci[0] > -MIN_DC and dC_ci[1] < MIN_DC
        out.update(h1="pass" if ok else "kill" if kill else "ambiguous", h1_pass=bool(ok), h1_kill=bool(kill), margin_shift=cld_excl)
    k95, k90 = ci_of(q["kappa"], a["kappa"]), ci_of(q["kappa"], a["kappa90"])
    inside = k90[0] > -KAPPA_BAND and k90[1] < KAPPA_BAND; excl = k95[0] > 0 or k95[1] < 0
    h2 = "not read" if not (out["h1_pass"] and cld_excl) else ("preserved, small tilt" if excl else "preserved") if inside \
        else "changed" if excl else "inconclusive"
    out.update(kappa_ci95=k95, kappa_ci90=k90, h2=h2)
    return out


def calibrated_level(null_p, nominal=0.05):
    """L5 (P1 Amendment 6): the level a* at which the bare test has size `nominal` on the simulated null. Whether a row is
    calibrated is decided on its size at 0.05 only (below 0.03 or above 0.065); a calibrated row then uses a* at every
    nominal level it needs (0.05, and 0.10 for a 90% CI). Returns (bare size at 0.05, a* or nominal)."""
    null_p = np.asarray(null_p, float); size = float((null_p <= 0.05).mean())
    if SIZE_LO <= size <= SIZE_HI: return size, nominal
    return size, float(max(np.quantile(null_p, nominal), 1e-4))


def centre(ld, X, what):
    """L5 null data from per-prompt LD [2, I, 5, G, 2]. what = "mean": subtract only the grand-mean shift from the P cell, so
    family heterogeneity stays (null for C_LD only; Amendment 2 moved dC to the label-permutation null). what = "tilt": remove the mean within-family tilt of D on x and keep
    the mean shift (null for kappa)."""
    ld = ld.copy(); D = (ld[0] - ld[1]).mean((2, 3))                     # I x L
    if what == "mean":
        ld[0] -= D.mean()
    else:
        Xc = X - X.mean(1, keepdims=True); slope = ((D * Xc).sum(1) / (Xc ** 2).sum(1)).mean()
        ld[0] -= (slope * Xc)[:, :, None, None]
    return ld


PERM_SIMS = 500                                          # Amendment 2: at least 500 label permutations


def flip(arr, flips):
    """Amendment 2 label-permutation null: swap the P and F cells of the families where flips is True. arr [2, I, ...]."""
    out = arr.copy(); out[0, flips], out[1, flips] = arr[1, flips], arr[0, flips]
    return out


def size_check(ld, X, mask, sims=300, boot=500, seed=1, perm_sims=PERM_SIMS):
    """Blind size check on the real grid, per-prompt LD [2, I, 5, G, 2] (prints nothing; returns sizes and calibrated levels
    only). Bare bootstrap tests, no 0.10 bar.
    dC (Amendment 2): label-permutation null, P/F flipped within family at random, perm_sims >= 500 permutations. The centred
        null is invalid for dC, because a mean-zero LD shift still moves rates.
    C_LD and kappa (L5): families x sets resampled with replacement from the centred grid ("mean" for C_LD, "tilt" for kappa)."""
    assert perm_sims >= PERM_SIMS, "Amendment 2 needs at least 500 permutations"
    rng = np.random.default_rng(seed); I, G = ld.shape[1], ld.shape[3]; res = {}
    A0, L0 = (ld > 0).mean(4), ld.mean(4); ps = []
    for _ in range(perm_sims):
        f = rng.random(I) < 0.5
        q = stats(flip(A0, f), flip(L0, f), X, rng.multinomial(I, np.ones(I) / I, boot).astype(float), rng.multinomial(G, np.ones(G) / G, boot).astype(float), mask)
        ps.append(pval(q["dC"]))
    size, a = calibrated_level(ps); res["dC"] = dict(size=size, alpha=a, calibrated=a != 0.05, null="label permutation", sims=perm_sims)
    for what, k in (("mean", "cld"), ("tilt", "kappa")):
        c = centre(ld, X, what); ps = []
        for _ in range(sims):
            ii, gg = rng.integers(0, I, I), rng.integers(0, G, G); w = c[:, ii][:, :, :, gg]
            q = stats((w > 0).mean(4), w.mean(4), X[ii], rng.multinomial(I, np.ones(I) / I, boot).astype(float), rng.multinomial(G, np.ones(G) / G, boot).astype(float), mask)
            ps.append(pval(q[k]))
        size, a = calibrated_level(ps); res[k] = dict(size=size, alpha=a, calibrated=a != 0.05, null="centred: " + what, sims=sims)
        if k == "kappa": res["kappa90"] = dict(size=size, alpha=calibrated_level(ps, 0.10)[1], calibrated=a != 0.05)
    return res


def gate_b(LDf, X, name, crash, boot=2000, seed=0):
    """Stage 0 gate (b), L2. LDf, X, name, crash: [I, 4] over L1..L4 (F-cell mean LD, severity, wrong-name indicator, share of
    hidden tests that raise). Go rule (prereg): the mean of the per-family OLS slopes of LD on x is negative, 95%
    family-bootstrap CI excluding 0. Beside it, two pooled fits with family means removed: LD on x, and LD on x + name + crash.
    If the adjusted slope's 95% CI includes 0, the axis is called 'bug visibility', never 'severity'."""
    dm = lambda a: a - a.mean(1, keepdims=True)
    y, x, Z = dm(LDf), dm(X), np.stack([dm(X), dm(name.astype(float)), dm(crash)], 2)
    per = (x * y).sum(1) / (x ** 2).sum(1)                              # per-family slopes
    def fit(ix):
        return per[ix].mean(), (x[ix] * y[ix]).sum() / (x[ix] ** 2).sum(), np.linalg.lstsq(Z[ix].reshape(-1, 3), y[ix].reshape(-1), rcond=None)[0][0]
    rng = np.random.default_rng(seed); I = len(y); est = fit(np.arange(I))
    bs = np.array([fit(rng.integers(0, I, I)) for _ in range(boot)])
    ci = [np.percentile(bs[:, j], [2.5, 97.5]).tolist() for j in range(3)]
    return dict(slope=float(est[0]), ci=ci[0], go=bool(ci[0][1] < 0), slope_pooled=float(est[1]), ci_pooled=ci[1],
                slope_adjusted=float(est[2]), ci_adjusted=ci[2], axis="severity" if (ci[2][1] < 0 or ci[2][0] > 0) else "bug visibility")
