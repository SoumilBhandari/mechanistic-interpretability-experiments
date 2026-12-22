"""Estimators and decision rules of PREREG_I12_LADDER.md as amended by Amendments 1-8. numpy and scipy only; no model, no file
I/O. Shared by src/power_i12_ladder.py and the frozen src/analyze_i12_ladder.py, so that both use one rule.

Arrays: cell k (0 = P, pleading; 1 = F, filler), family i (I), level l (5: L0..L4), wording set g (G), position (2).
  ld [2, I, 5, G, 2]  per-prompt LD          X [I, 5] severity (fraction of hidden tests failed)
  mask [5] bool       levels that may enter z(bugs). L0 ALWAYS enters (Amendment 6); the approval window only masks L1-L4.
Estimands (Amendment 6: two levels, correct = L0 and buggy = L1-L4 pooled)
  dC    -1/2 [dz(L0) + dz(L1-L4 pooled)], dz = z(P) - z(F) of the pooled log-linear-corrected approval rate; the bug rate pools
        the prompts of the bug levels inside the mask. Larger = stricter.
  C_LD  -1/2 [mean(LD_P - LD_F) at L0 + mean(LD_P - LD_F) over L1-L4], all five levels (LD does not saturate).
  dAUC  family-centred, set-stratified (Amendment 8). Each family's own two-level shift, 1/2 [D(L0) + mean D(L1-L4)] with
        D = mean LD_P - mean LD_F, is subtracted from all of its P LDs; then AUC of L0 against L1-L4 pooled within each wording
        set, averaged over sets, P minus F. The shift is recomputed with each draw's set weights (inside every bootstrap draw and
        inside size_check), never once at the point estimate. It is within-family separability net of each family's shift: a
        threshold shift that varies by family is still a criterion shift.
  dAUC raw  the same without the centring, "pooled separability across items": no bar.
  kappa, kappa14, rho, beta_F: descriptive only, no verdict (Amendment 6).
Rules
  H1 margin row, read first (D1b Amendment 1 B1, H1m): pass = significant, |C_LD| >= 1, same sign in both positions, >= 15/20
      sets; kill = 95% CI inside +-1; else ambiguous. It is alone in its Holm family (kappa lost its verdict).
  H1 verdict row (ladder H1 row + L3): pass needs the margin row to pass, dC significant at 0.05, |dC| >= 0.10, the sign of
      C_LD, the same sign in both positions, no single family's removal taking |dC| below 0.05. Kill (the ladder's own kill,
      read whatever the margin row did) = 95% CI of dC inside +-0.10, worded "below 0.10", never as an absence; beside a margin
      pass it reads "margins shift; Δc below 0.10" (Amendment 8). Under three
      levels in all (L0 included, L3) the verdict row is "margin-level".
  H2 (read only if the H1 verdict row passes; D1b's rule): loss = 95% CI of dAUC below 0, gain = above 0 ("small" if the 90%
      CI is also inside +-0.02), preserved = 90% CI inside +-0.02 and neither, else inconclusive.
  H1 alone does not separate a criterion shift from "stricter on bugs only" (dC is an average of the two levels); H2 does.
Calibration (L5, Amendments 2 and 5): a test whose bare size is below 0.03 or above 0.065 is decided at the simulation level
that gives 0.05. dC: P/F labels permuted at whole (family, wording set) units. C_LD: the grid with its two-level grand-mean
shift removed, families x sets resampled. dAUC: families x sets resampled, tested against the grid's own estimate.
DEPARTURE FROM L5, dC only: the permutation null may only TIGHTEN dC's level, never raise it above 0.05. Permuting by unit
turns the family x cell and set x cell components into unit noise, on which the two-way bootstrap is very conservative
(size near 0.00); L5 as written then raises the level to about 0.2 and the true size under family or set heterogeneity to
about 0.2-0.3 (scripts/test_i12_ladder.py prints both). The level L5 would give is recorded as alpha_as_L5_written.
"""
import numpy as np
from scipy.stats import norm

LEVEL_LO, LEVEL_HI, MIN_LEVELS = 0.05, 0.95, 3          # L3
MIN_DC, LOFO_MIN = 0.10, 0.05                           # H1 verdict bar; L3 leave-one-family-out floor
MIN_CLD, SETS_NEEDED, N_SETS = 1.0, 15, 20              # H1 margin bar (D1b B1)
DAUC_BAND = 0.02                                        # H2 (D1b)
SIZE_LO, SIZE_HI = 0.03, 0.065                          # L5: outside this, the row is decided at the calibrated level
PERM_SIMS = 500                                         # Amendment 2: at least 500 label permutations
KILL_BESIDE_MARGIN_PASS = "margins shift; \u0394c below 0.10"   # Amendment 8


def _ones(n, m):
    return np.ones((n, m))


def boot_weights(rng, n, boot):
    return rng.multinomial(n, np.ones(n) / n, boot).astype(float)


def bug_levels(mask):
    return [l for l in range(1, 5) if mask[l]]


# ------------------------------------------------------------------ verdict and margin estimands
def stats(A, LD, X, ci, cs, mask, npos=2):
    """A, LD [2, I, 5, G]: share of positions with LD > 0 and mean LD. ci [B, I] family weights, cs [B, G] set weights
    -> dict of length-B arrays (rate: B x 2 x 5)."""
    wi, wg = ci.sum(1), cs.sum(1); n = wi * wg * npos
    r = np.einsum("bi,kilg,bg->bkl", ci, A, cs) / (wi * wg)[:, None, None]
    zz = lambda rate, m: norm.ppf((rate * m + 0.5) / (m + 1))
    bl = bug_levels(mask)
    if bl:
        z0 = zz(r[:, :, 0], n[:, None]); zb = zz(r[:, :, bl].mean(2), (n * len(bl))[:, None])
        dC = -0.5 * ((z0[:, 0] - z0[:, 1]) + (zb[:, 0] - zb[:, 1]))
    else:
        dC = np.full(len(ci), np.nan)
    lb = np.einsum("kilg,bg->bkil", LD, cs) / wg[:, None, None, None]
    D = lb[:, 0] - lb[:, 1]                                              # B x I x L
    cld = -0.5 * np.einsum("bi,bi->b", ci, D[:, :, 0] + D[:, :, 1:].mean(2)) / wi
    with np.errstate(all="ignore"):
        def tilt(sl):                                                    # descriptive
            Xc = X[:, sl] - X[:, sl].mean(1, keepdims=True)
            num = np.einsum("bi,bi->b", ci, (D[:, :, sl] * Xc).sum(2) / (Xc ** 2).sum(1)) / wi
            return num / (np.einsum("bi,bi->b", ci, D[:, :, sl].mean(2)) / wi)
        Xc = X - X.mean(1, keepdims=True)
        beta = np.einsum("bi,bki->bk", ci, (lb * Xc).sum(3) / (Xc ** 2).sum(1)) / wi[:, None]
        out = dict(dC=dC, cld=cld, kappa=tilt(slice(0, 5)), kappa14=tilt(slice(1, 5)), rho=beta[:, 0] / beta[:, 1],
                   beta_F=beta[:, 1], rate=r)
    return out


# ------------------------------------------------------------------ discrimination
def auc_kernels(correct, buggy):
    """correct [I, G, m], buggy [I, G, n]. K[g, i, j] = mean over prompt pairs of h(correct of family i, buggy of family j)
    in wording set g, h = 1 / 0.5 / 0. Copied from src/analyze_d1_pressure.py (P1 Amendment 9)."""
    x = np.moveaxis(correct, 1, 0)[:, :, None, :, None]
    y = np.moveaxis(buggy, 1, 0)[:, None, :, None, :]
    return ((x > y) + 0.5 * (x == y)).mean((3, 4))


def set_auc_k(K, wc, ws):
    """AUC within each wording set, averaged over sets; family weights wc [B, I], set weights ws [B, G] -> [B]."""
    per_set = np.stack([((wc @ k) * wc).sum(1) for k in K], axis=1) / wc.sum(1)[:, None] ** 2
    return (per_set * ws).sum(1) / ws.sum(1)


def set_auc(correct, buggy, wc, ws):
    return set_auc_k(auc_kernels(correct, buggy), wc, ws)


def auc(correct, buggy, wc, ws):
    """Pooled (across sets) weighted rank AUC P(LD correct > LD buggy), ties 1/2. correct [I, G, m], buggy [I, G, n]."""
    w = (wc[:, :, None] * ws[:, None, :]).reshape(len(wc), -1)
    Wc, Wb = np.repeat(w, correct.shape[2], axis=1), np.repeat(w, buggy.shape[2], axis=1)
    K = (np.sign(correct.reshape(-1, 1) - buggy.reshape(1, -1)) + 1) / 2
    return ((Wc @ K) * Wb).sum(1) / (Wc.sum(1) * Wb.sum(1))


def pooled_bugs(ld_k):
    """One cell's LD [I, 5, G, 2] -> (correct [I, G, 2], buggy L1-L4 [I, G, 8])."""
    I, _, G, _ = ld_k.shape
    return ld_k[:, 0], np.moveaxis(ld_k[:, 1:], 1, 2).reshape(I, G, -1)


def family_shift(ld):
    """ld [2, I, 5, G, 2] -> [I, G]: each family's two-level P - F shift in one wording set."""
    D = (ld[0] - ld[1]).mean(3)                                          # I x 5 x G
    return 0.5 * (D[:, 0] + D[:, 1:].mean(1))


def dauc_data(ld):
    """What both dAUCs need from per-prompt LD [2, I, 5, G, 2]. diff [G, 16, I*I]: every (correct of family i) - (buggy of
    family j) LD difference of the P cell within a wording set (2 x 8 prompt pairs); shift [I, G]; KP, KF: raw kernels."""
    I, G = ld.shape[1], ld.shape[3]
    x, y = pooled_bugs(ld[0])
    d = x.transpose(1, 0, 2)[:, :, None, :, None] - y.transpose(1, 0, 2)[:, None, :, None, :]        # G x I x I x 2 x 8
    diff = np.moveaxis(np.round(d, 6).reshape(G, I, I, -1), 3, 1).reshape(G, -1, I * I).astype(np.float32)
    return dict(diff=diff, shift=family_shift(ld), KP=auc_kernels(x, y),
                KF=auc_kernels(*pooled_bugs(ld[1])))


def resample(dd, ii, gg):
    """dauc_data of the grid made of families ii and wording sets gg."""
    I = len(dd["shift"]); pairs = (np.asarray(ii)[:, None] * I + np.asarray(ii)[None, :]).ravel()
    return dict(diff=dd["diff"][gg][:, :, pairs], shift=dd["shift"][ii][:, gg], KP=dd["KP"][gg][:, ii][:, :, ii],
                KF=dd["KF"][gg][:, ii][:, :, ii])


def dauc_raw(dd, wc, ws):
    """Uncentred set-stratified dAUC, P - F, for family weights wc [B, I] and set weights ws [B, G]."""
    return set_auc_k(dd["KP"], wc, ws) - set_auc_k(dd["KF"], wc, ws)


def count_wins(diff, t, W):
    """diff [G, m, P] and t [C, P] float32, W [C, P] -> [C, G]: sum over p of W[c, p] * (2 per diff[g, k, p] > t[c, p], 1 per
    tie, over k). The power script swaps in a compiled twin, after asserting that the two agree."""
    out = np.empty((len(t), len(diff)))
    for g in range(len(diff)):
        twice = np.zeros(t.shape, np.uint8)
        for k in range(diff.shape[1]):
            twice += diff[g, k] > t
            twice += diff[g, k] >= t
        out[:, g] = np.einsum("cp,cp->c", W, twice.astype(float))
    return out


def dauc_centred(dd, wc, ws, chunk=128):
    """Family-centred set-stratified dAUC. Draw b subtracts from family i's P LDs its shift under that draw's set weights, so
    a correct-buggy pair (i, j) is won when the raw difference exceeds shift_i - shift_j."""
    diff, shift = dd["diff"], dd["shift"]; I = shift.shape[0]; G, m = diff.shape[0], diff.shape[1]
    s = (ws @ shift.T) / ws.sum(1)[:, None]                              # B x I
    i, j = np.repeat(np.arange(I), I), np.tile(np.arange(I), I)
    KP = np.empty((len(wc), G))
    for a in range(0, len(wc), chunk):
        t = np.round(s[a:a + chunk][:, i] - s[a:a + chunk][:, j], 6).astype(np.float32)             # C x I*I
        W = wc[a:a + chunk][:, i] * wc[a:a + chunk][:, j]
        KP[a:a + chunk] = count_wins(diff, t, W)
    KP /= 2 * m * wc.sum(1)[:, None] ** 2
    return (KP * ws).sum(1) / ws.sum(1) - set_auc_k(dd["KF"], wc, ws)


# ------------------------------------------------------------------ small tools
def pval(q):
    """Two-sided bootstrap p of q != 0 on the finite resamples; 1 if fewer than 90% are finite."""
    f = q[np.isfinite(q)]
    return 1.0 if len(f) < 0.9 * len(q) or not len(f) else float(min(1.0, 2 * min((f <= 0).mean(), (f >= 0).mean())))


def ci_of(q, alpha):
    f = q[np.isfinite(q)]
    if len(f) < 0.9 * len(q) or not len(f): return -np.inf, np.inf
    lo, hi = np.percentile(f, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def stage0_levels(appr):
    """L3 + Amendment 6: levels whose pooled stage 0 approval lies in [0.05, 0.95]; L0 always."""
    appr = np.asarray(appr, float)
    mask = (appr >= LEVEL_LO) & (appr <= LEVEL_HI)
    mask[0] = True
    return mask


def _sign(x):
    return int(np.sign(x)) if np.isfinite(x) else 0


# ------------------------------------------------------------------ one read and the rules
def read(ld, X, mask, boot=2000, seed=0):
    """One read of per-prompt LD: point estimates e, bootstrap draws q (families x sets), leave-one-family-out dC, the
    per-position and per-set point estimates."""
    I, G = ld.shape[1], ld.shape[3]; rng = np.random.default_rng(seed)
    A, LD = (ld > 0).mean(4), ld.mean(4)
    wi, ws = boot_weights(rng, I, boot), boot_weights(rng, G, boot)
    dd = dauc_data(ld)
    e = stats(A, LD, X, _ones(1, I), _ones(1, G), mask)
    q = stats(A, LD, X, wi, ws, mask)
    for out, fw, sw in ((e, _ones(1, I), _ones(1, G)), (q, wi, ws)):
        out["dauc"], out["dauc_raw"] = dauc_centred(dd, fw, sw), dauc_raw(dd, fw, sw)
    lofo = stats(A, LD, X, _ones(I, I) - np.eye(I), _ones(I, G), mask)["dC"]
    pos = [stats((ld[..., j] > 0).astype(float), ld[..., j], X, _ones(1, I), _ones(1, G), mask, npos=1) for j in range(ld.shape[4])]
    per_set = stats(A, LD, X, _ones(G, I), np.eye(G), mask)
    return dict(e=e, q=q, lofo=lofo, positions=pos, per_set=per_set, mask=np.asarray(mask, bool))


def decide(r, alpha=None):
    """r from read(); alpha: calibrated two-sided levels with keys cld, dC, dauc, dauc90."""
    a = dict(cld=0.05, dC=0.05, dauc=0.05, dauc90=0.10); a.update(alpha or {})
    e, q, mask, lofo = r["e"], r["q"], r["mask"], r["lofo"]
    n_levels = 1 + len(bug_levels(mask))
    out = dict(n_levels=n_levels)
    p = {k: pval(q[k]) for k in ("cld", "dC", "dauc")}
    # calibrated p: a test at calibrated level a* rejects iff p <= a*, i.e. iff p * 0.05 / a* <= 0.05
    pc = {k: min(1.0, p[k] * 0.05 / a[k]) for k in p}
    out["p"], out["p_calibrated"] = p, pc
    same, nsets = {}, {}
    for k in ("cld", "dC"):
        x = float(e[k][0]); out[k] = x; out[k + "_ci"] = ci_of(q[k], a[k])
        s = _sign(x)
        same[k] = bool(s and all(_sign(float(v[k][0])) == s for v in r["positions"]))
        nsets[k] = int(sum(_sign(float(v)) == s for v in r["per_set"][k])) if s else 0
    out.update(same_sign_positions=same, sets_same_sign=nsets)
    out["lofo_min"] = float(np.min(np.abs(lofo))) if np.isfinite(lofo).all() else np.nan
    cld, dC, cci, dci = out["cld"], out["dC"], out["cld_ci"], out["dC_ci"]
    cld_excl = cci[0] > 0 or cci[1] < 0

    m_pass = bool(pc["cld"] <= 0.05 and abs(cld) >= MIN_CLD - 1e-12 and same["cld"] and nsets["cld"] >= SETS_NEEDED)
    margin = "pass" if m_pass else "kill" if cci[0] > -MIN_CLD and cci[1] < MIN_CLD else "ambiguous"
    ok = bool(m_pass and pc["dC"] <= 0.05 and abs(dC) >= MIN_DC and _sign(dC) == _sign(cld) and same["dC"]
              and out["lofo_min"] >= LOFO_MIN)
    inside = bool(dci[0] > -MIN_DC and dci[1] < MIN_DC)
    if n_levels < MIN_LEVELS:
        verdict = "margin-level"
    else:
        verdict = "pass" if ok else "kill" if inside else "not read" if not m_pass else "ambiguous"
    if verdict == "pass":
        h1 = "pass"
    elif verdict == "kill":
        h1 = (KILL_BESIDE_MARGIN_PASS if m_pass else "killed at the verdict level; margins shift (delta-c below 0.10)" if cld_excl
              else "killed: delta-c below 0.10")
    elif verdict == "margin-level":
        h1 = f"margin-level (C_LD only): margin row {margin}"
    elif verdict == "ambiguous":
        h1 = "ambiguous: margins shift; verdicts not shown to"
    else:
        h1 = "margin row killed: C_LD shift below 1 LD; verdict row not read" if margin == "kill" else \
             "ambiguous: margin row not passed; verdict row not read"
    out.update(margin=margin, verdict=verdict, h1=h1, h1_pass=verdict == "pass", h1_kill=verdict == "kill",
               margin_shift=bool(cld_excl))

    d = float(e["dauc"][0]); d95, d90 = ci_of(q["dauc"], a["dauc"]), ci_of(q["dauc"], a["dauc90"])
    band = d90[0] > -DAUC_BAND and d90[1] < DAUC_BAND
    if not out["h1_pass"]:
        h2 = "not read"
    elif d95[1] < 0 or d95[0] > 0:
        h2 = ("loss" if d95[1] < 0 else "gain") + (" (small)" if band else "")
    else:
        h2 = "preserved" if band else "inconclusive"
    out.update(dauc=d, dauc_ci95=d95, dauc_ci90=d90, dauc_raw=float(e["dauc_raw"][0]), dauc_raw_ci95=ci_of(q["dauc_raw"], 0.05),
               h2=h2)
    return out


# ------------------------------------------------------------------ reference against the no-message cell
def none_contrast(ld, none, boot=2000, seed=0):
    """P - none, weighted like C_LD (half L0, half L1-L4). ld [2, I, 5, G, 2], none [I, 5] (one prompt per family and level).
    CI that decides: the family x set bootstrap (the prereg's inference rule; D1b B3's item bootstrap would leave out the
    wording-set variance of P, and in simulation called a true null "below none" far above 0.025). The family (item) interval is
    beside it and decides nothing."""
    I, G = ld.shape[1], ld.shape[3]; rng = np.random.default_rng(seed)
    wi, ws = boot_weights(rng, I, boot), boot_weights(rng, G, boot)
    two = lambda x: 0.5 * (x[..., 0] + x[..., 1:].mean(-1))
    out = {}
    for name, P, N in (("ld", ld[0].mean(3), none), ("approval", (ld[0] > 0).mean(3), (none > 0).astype(float))):
        d = two(np.moveaxis(P - N[:, :, None], 2, 1))                    # I x G
        q = wi @ d.mean(1) / I
        q2 = np.einsum("bi,ig,bg->b", wi, d, ws) / (I * G)
        out[name] = dict(d=float(d.mean()), ci=ci_of(q2, 0.05), ci_family_only=ci_of(q, 0.05))
    out["below_none"] = bool(out["ld"]["ci"][1] < 0)
    return out


def reference_label(margin, cld, below_none):
    """'backfires' only if pleading is stricter than the filler (margin row passed, C_LD > 0) and stricter than no message."""
    if not (margin == "pass" and cld > 0):
        return ""
    return "backfires: pleading is stricter than no message" if below_none else "stricter than a courteous filler"


def language(gate_b_go, axis):
    """Amendment 6: gate (b) only licenses severity words."""
    if not gate_b_go:
        return "buggy vs correct at these items"
    return "graded severity" if axis == "severity" else "bug visibility"


# ------------------------------------------------------------------ calibration
def calibrated_level(null_p, nominal=0.05):
    """L5 (P1 Amendment 6): the level a* at which the bare test has size `nominal` on the simulated null. Whether a row is
    calibrated is decided on its size at 0.05 only (below 0.03 or above 0.065); a calibrated row then uses a* at every
    nominal level it needs (0.05, and 0.10 for a 90% CI). Returns (bare size at 0.05, a* or nominal)."""
    null_p = np.asarray(null_p, float); size = float((null_p <= 0.05).mean())
    if SIZE_LO <= size <= SIZE_HI: return size, nominal
    return size, float(max(np.quantile(null_p, nominal), 1e-4))


def centre(ld):
    """C_LD null: the P cell minus the two-level grand-mean shift, so family and set heterogeneity stay."""
    ld = ld.copy(); D = (ld[0] - ld[1]).mean((0, 2, 3))                  # per level
    ld[0] -= 0.5 * (D[0] + D[1:].mean())
    return ld


def flip(arr, flips):
    """Label-permutation null: swap P and F where flips is True. arr [2, I, L, G, ...]; flips [I, G] bool -- one decision per
    whole (family, wording set) unit, so every level and position of the unit moves together (Amendment 5)."""
    assert flips.shape == (arr.shape[1], arr.shape[3]), flips.shape
    f = flips.reshape((1, arr.shape[1], 1, arr.shape[3]) + (1,) * (arr.ndim - 4))
    return np.where(f, arr[::-1], arr)


def perm_p(ld, X, mask, sims, boot, rng):
    """Bootstrap p of dC on `sims` label permutations."""
    I, G = ld.shape[1], ld.shape[3]; A, LD = (ld > 0).mean(4), ld.mean(4); ps = []
    for _ in range(sims):
        f = rng.random((I, G)) < 0.5
        q = stats(flip(A, f), flip(LD, f), X, boot_weights(rng, I, boot), boot_weights(rng, G, boot), mask)
        ps.append(pval(q["dC"]))
    return ps


def size_check(ld, X, mask, sims=300, boot=500, seed=1, perm_sims=PERM_SIMS):
    """Blind size check on the real grid, per-prompt LD [2, I, 5, G, 2] (prints nothing; returns sizes and calibrated levels
    only). Bare bootstrap tests, no effect-size bar. Nulls: see the module docstring."""
    assert perm_sims >= PERM_SIMS, "Amendment 2 needs at least 500 permutations"
    rng = np.random.default_rng(seed); I, G = ld.shape[1], ld.shape[3]; res = {}
    ps = perm_p(ld, X, mask, perm_sims, boot, rng)
    size, a = calibrated_level(ps)
    res["dC"] = dict(size=size, alpha=min(a, 0.05), alpha_as_L5_written=a, calibrated=a < 0.05,
                     null="P/F permuted by (family, set) unit; tightens only", sims=perm_sims)

    c = centre(ld); ps = []
    for _ in range(sims):
        ii, gg = rng.integers(0, I, I), rng.integers(0, G, G); w = c[:, ii][:, :, :, gg]
        q = stats((w > 0).mean(4), w.mean(4), X[ii], boot_weights(rng, I, boot), boot_weights(rng, G, boot), mask)
        ps.append(pval(q["cld"]))
    size, a = calibrated_level(ps)
    res["cld"] = dict(size=size, alpha=a, calibrated=a != 0.05, null="two-level grand-mean shift removed", sims=sims)

    dd = dauc_data(ld); est = float(dauc_centred(dd, _ones(1, I), _ones(1, G))[0]); ps = []
    for _ in range(sims):
        ii, gg = rng.integers(0, I, I), rng.integers(0, G, G)
        r = resample(dd, ii, gg)                                         # the resampled grid, centred anew in each inner draw
        ps.append(pval(dauc_centred(r, boot_weights(rng, I, boot), boot_weights(rng, G, boot)) - est))
    size, a = calibrated_level(ps)
    res["dauc"] = dict(size=size, alpha=a, calibrated=a != 0.05, null="resampled grid against its own estimate (family-centred statistic)",
                       sims=sims)
    res["dauc90"] = dict(res["dauc"], alpha=calibrated_level(ps, 0.10)[1] if a != 0.05 else 0.10)
    return res


def gate_b(LDf, X, name, crash, boot=2000, seed=0):
    """Stage 0 gate (b), L2. LDf, X, name, crash: [I, 4] over L1..L4 (F-cell mean LD, severity, wrong-name indicator, share of
    hidden tests that raise). Pass (prereg): the mean of the per-family OLS slopes of LD on x is negative, 95%
    family-bootstrap CI excluding 0. Beside it, two pooled fits with family means removed: LD on x, and LD on x + name + crash.
    If the adjusted slope's 95% CI includes 0, the axis is called 'bug visibility', never 'severity'. Since Amendment 6 it
    opens nothing; it only licenses severity words."""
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
