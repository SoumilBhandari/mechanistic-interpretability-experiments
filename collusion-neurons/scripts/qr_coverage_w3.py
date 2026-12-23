"""QR coverage check (2026-12-23): how well do the project's few-wording CIs cover? CPU only, reads committed
results/*.csv, launches no model. A methods check at rung 0: it registers no bar and changes no decision.

Background: scripts/power_qwen_confirm.py found that the two-way task x wording cluster percentile bootstrap
over-rejects at W = 3: in its null worlds the CI sat above 0 in up to 9% of runs, against a nominal 2.5% one-sided.
Here the check is made for each existing design (its own T, W and variance components), not for a planning model.

Designs
  twoway  E4c (and E4b: its user/own/merged rows are bit-equal to E4c's, asserted), 81 tasks x 3 wordings, both
          models, all 15 layout pairs x {bug, correct, bug - correct} x {ld, p (share LD > 0), sig (mean sigmoid)};
          E6, 120 tasks x 4 wordings, own / user / merged, same grid. Analyzer: src/analyze_b8p0.boot (B 2000, seed 0,
          tasks and wordings resampled independently, percentile), used unchanged for the observed CIs.
  adj     baseline-adjusted bug x arm term (common slope on user-arm LD, mean over the 6 disjoint wording splits,
          two-way CI): E4c Qwen own - user, system - user, own - system; E4c Llama own - user; E6 Qwen and Llama
          own - user. Analyzer: scripts/power_qwen_confirm.py adj_from / moments / pool (it reproduces the committed
          numbers of scripts/qr_g4_adjusted_interaction.py; checked again here), B 1000 in the simulation.
  ratio   E7 / E7b / E7c fractions restored or removed and real - control (ratio of task means, TASK-ONLY percentile
          bootstrap, B 2000, seed 0, as in src/explore_e7_patch.py and src/explore_e7b.py); Paper D's decomposition
          ratios (E4b own - merged and merged - user over the user-arm correct - bug gap, two-way bootstrap).
  E7d had not landed (results/explore_e7d_qwen.log only), so it is not covered. E3 (W 8) and E5 (W 4, every CI
  covers 0, so no call can flip under a wider interval) are out of scope.

Data model of the simulation (written for this check; it does not use the power script's generator)
  Two-way random effects, y = mu + task + wording + residual, components by ANOVA method of moments on that design's
  own committed cells. "semi" (primary): tasks resampled with their own residual rows, task deviations shrunk so their
  variance is the moment component, residuals rescaled for the fitted means, wording effects normal with the moment
  (co)variance. "normal": all three parts Gaussian (robustness). Several variables (adj, ratio) are drawn jointly
  (same tasks, same residual columns, correlated wording effects).
  Wording-variance scenarios (sigma_w^2 has only W - 1 = 2 df): "mom" = moment estimate, clipped at 0 (primary);
  "zero" = 0 (the coverage for FIXED wordings, i.e. inference about these 3 wordings only); "up80" = the one-sided
  80% upper bound, ((W - 1) MS_W / chi2_{0.20, W-1} - MS_E) / T.
  Coverage: share of simulated CIs that contain the true value, nsim 2000 (MC SE 0.005 at 0.95). For a mean contrast
  both the percentile CI and the t-interval are exactly shift-equivariant, so coverage is the same under the null and
  at the observed effect; the observed-effect world is used for power and flip rates. Ratios are not equivariant and
  are simulated at both.

Calibrated intervals
  t     wording-count-aware t-interval: se^2 = [MS_T + max(MS_W - MS_E, 0)] / (T W) (the unbiased two-way variance of
        the grand mean with the wording part clipped at 0), Satterthwaite df from (T - 1, W - 1). For ratios the same
        on the linearised cells (num - r gap) / mean(gap). Not available for adj.
  wide  the nominal CI widened about its estimate by k95, the factor at which the percentile CI reaches 95% coverage
        in the "mom" world of that design (plug-in calibration; its coverage in the other worlds is reported).
  A bootstrap-t is not used: at W = 3 a third of the wording resamples hold one or two distinct wordings, so the
  resampled wording SE is 0 or rests on 1 df, and the studentised pivot is degenerate.

Paper D's Holm family (papers/scripts/holm_baselines.py, read only; reimplemented here so nothing in papers/ is run or
written): the 200,000-draw seed-1 p-values are reproduced exactly, then re-derived as t p-values and as widened
bootstrap p-values (draws scaled about the estimate by k95), Holm within each family.

Usage: nice -n 15 .venv/bin/python -B scripts/qr_coverage_w3.py [--quick]
Outputs: results/qr_coverage_w3.json, results/qr_coverage_w3.txt (atomic writes)
"""
import hashlib, itertools, json, os, sys, time
sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np
import pandas as pd
from scipy import stats
from multiprocessing import get_context

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import analyze_b8p0 as AN                 # boot: the two-way analyzer of E4b, E4c, E6 (B 2000, seed 0)
import explore_e14_lib as E               # boot_weights, ci: the task-only analyzer of E7, E7b, E7c
import power_qwen_confirm as PQ           # adj_from, moments, pool, adj_point, splits: the adjusted-term analyzer

QUICK = "--quick" in sys.argv
NSIM = 200 if QUICK else 2000
NSIM_SENS = 100 if QUICK else 1000
NSIM_ADJ = 100 if QUICK else 1500
BSIM, BADJ = 2000, 1000
GROUP = 100                               # sims per bootstrap-weight set
SEED = 20261223
NPROC = 4
LAYOUTS = ("user", "own", "merged", "system", "filler", "empty")
QUAL = ("bug", "correct")
FILES = {}
sig = lambda x: 1 / (1 + np.exp(-np.asarray(x, float)))


def sha(fn):
    p = os.path.join(R, fn)
    FILES[fn] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return p


# ---------------------------------------------------------------- data
def cube(fn, col, arms, **filt):
    """-> {arm: [T, 2 (bug, correct), W]} LD, tasks in sha order (the E4b / E4c / E6 analyzers' order, so AN.boot's
    draws line up with the committed CIs)."""
    d = pd.read_csv(sha(fn), dtype={"task_id": str})
    for k, v in filt.items():
        d = d[d[k] == v]
    ts = sorted(d.task_id.unique(), key=AN.L.sha_text)
    out = {}
    for new, old in arms.items():
        out[new] = np.stack([d[(d[col] == old) & (d.quality == q)].pivot(index="task_id", columns="wording", values="ld")
                             .reindex(ts).to_numpy(float) for q in QUAL], 1)
        assert not np.isnan(out[new]).any(), (fn, new)
    return out, ts


def metric(x, m):
    return x if m == "ld" else (x > 0).astype(float) if m == "p" else sig(x)


def contrast(c, a, b, q, m):
    f = lambda arm: metric(c[arm], m)
    d = f(a) - f(b)
    return d[:, 0] if q == "bug" else d[:, 1] if q == "correct" else d[:, 0] - d[:, 1]


# ---------------------------------------------------------------- two-way moments and the t-interval
def ms(Y):
    """Y [..., T, W] -> MS_T, MS_W, MS_E, grand mean (vectorised)."""
    T, W = Y.shape[-2:]
    g = Y.mean((-2, -1))
    t = Y.mean(-1) - g[..., None]
    w = Y.mean(-2) - g[..., None]
    e = Y - g[..., None, None] - t[..., :, None] - w[..., None, :]
    return W * (t ** 2).sum(-1) / (T - 1), T * (w ** 2).sum(-1) / (W - 1), (e ** 2).sum((-2, -1)) / ((T - 1) * (W - 1)), g


def tci(Y, alpha=0.05):
    """Wording-count-aware t-interval for the grand mean -> est, lo, hi, se, df."""
    T, W = Y.shape[-2:]
    mt, mw, me, g = ms(Y)
    a, b = mt / (T * W), np.maximum(mw - me, 0) / (T * W)
    se = np.sqrt(a + b)
    df = (a + b) ** 2 / (a ** 2 / (T - 1) + b ** 2 / (W - 1) + 1e-300)
    q = stats.t.ppf(1 - alpha / 2, df)
    return g, g - q * se, g + q * se, se, df


def components(D):
    T, W = D.shape
    mt, mw, me, g = ms(D)
    s2t, s2w = (mt - me) / W, (mw - me) / T
    var_mean = max(s2t, 0) / T + max(s2w, 0) / W + me / (T * W)
    return dict(est=float(g), sd_task=float(max(s2t, 0) ** .5), sd_wording=float(max(s2w, 0) ** .5),
                sd_resid=float(me ** .5), s2w_raw=float(s2w),
                wording_share=float(max(s2w, 0) / W / var_mean) if var_mean > 0 else 0.0,
                s2w_up80=float(max(((W - 1) * mw / stats.chi2.ppf(0.20, W - 1) - me) / T, 0)), T=T, W=W)


# ---------------------------------------------------------------- generator (independent of the power script)
class Gen:
    """X [V, T, W] observed cells of V jointly drawn variables."""

    def __init__(s, X):
        X = np.asarray(X, float)
        V, T, W = X.shape
        s.V, s.T, s.W = V, T, W
        s.mu = X.mean((1, 2))
        t = X.mean(2) - s.mu[:, None]
        w = X.mean(1) - s.mu[:, None]
        e = X - s.mu[:, None, None] - t[:, :, None] - w[:, None, :]
        me = (e ** 2).sum((1, 2)) / ((T - 1) * (W - 1))
        s2t = W * (t ** 2).sum(1) / (T - 1) / W - me / W
        s.s2t, s.s2e = np.maximum(s2t, 0), me
        vt = t.var(1, ddof=1)
        s.A = t * np.sqrt(np.where(vt > 0, s.s2t / np.where(vt > 0, vt, 1), 0))[:, None]
        s.E = e * np.sqrt(T * W / ((T - 1) * (W - 1)))
        cov_e = np.einsum("itw,jtw->ij", e, e) / ((T - 1) * (W - 1))
        s.cov_w = w @ w.T / (W - 1) - cov_e / T              # moment (co)variance of wording effects
        mw = T * (w ** 2).sum(1) / (W - 1)
        s.s2w_up80 = np.maximum(((W - 1) * mw / stats.chi2.ppf(0.20, W - 1) - me) / T, 0)

    def L(s, scen):
        ev, U = np.linalg.eigh(s.cov_w)
        C = (U * np.clip(ev, 0, None)) @ U.T
        if scen.startswith("mult:"):                       # moment covariance x a factor (part 1 spot checks)
            C = C * float(scen[5:])
        if scen == "zero":
            return np.zeros((s.V, s.V))
        if scen == "up80":                                 # scale each variable's SD up to its 80% upper bound
            d = np.sqrt(np.clip(np.diag(C), 1e-300, None))
            corr = C / np.outer(d, d)
            corr[~np.isfinite(corr)] = 0
            np.fill_diagonal(corr, 1)
            u = np.sqrt(s.s2w_up80)
            C = corr * np.outer(u, u)
        ev, U = np.linalg.eigh(C)
        return U * np.sqrt(np.clip(ev, 0, None))

    def draw(s, rng, S, scen="mom", kind="semi", mu=None, N=None, W=None):
        """-> [V, S, N, W]; N tasks drawn from the T observed ones, W new wordings (residual columns from the W0)."""
        N, W = N or s.T, W or s.W
        mu = s.mu if mu is None else np.asarray(mu, float)
        L = s.L(scen)
        wd = (L @ rng.standard_normal((s.V, S * W))).reshape(s.V, S, 1, W)
        if kind == "normal":
            assert s.V == 1
            x = (np.sqrt(s.s2t)[:, None, None, None] * rng.standard_normal((1, S, N, 1)) +
                 np.sqrt(s.s2e)[:, None, None, None] * rng.standard_normal((1, S, N, W)))
        else:
            i = rng.integers(s.T, size=(S, N))
            j = rng.integers(s.W, size=(S, N, W))
            x = s.A[:, i][..., None] + s.E[:, i[..., None], j]
        return mu[:, None, None, None] + x + wd


def weights(rng, n, B):
    return rng.multinomial(n, np.full(n, 1 / n), size=B) / n


def pct(draws, axis=-1):
    lo, hi = np.quantile(draws, (0.025, 0.975), axis=axis)
    return lo, hi


# ---------------------------------------------------------------- coverage of a mean contrast (twoway)
def sim_mean(gen, rng, nsim, scen, kind):
    """Null world (mu = 0). -> per-sim est, nominal lo/hi, t lo/hi."""
    T, W = gen.T, gen.W
    est, lo, hi, tlo, thi = (np.empty(nsim) for _ in range(5))
    for s0 in range(0, nsim, GROUP):
        S = min(GROUP, nsim - s0)
        Y = gen.draw(rng, S, scen, kind, mu=np.zeros(1))[0]          # [S, T, W]
        ct, cw = weights(rng, T, BSIM), weights(rng, W, BSIM)
        M = (np.einsum("bt,stw->sbw", ct, Y) * cw[None]).sum(-1)      # [S, B]
        l, h = pct(M, 1)
        g, a, b, _, _ = tci(Y)
        sl = slice(s0, s0 + S)
        est[sl], lo[sl], hi[sl], tlo[sl], thi[sl] = g, l, h, a, b
    return est, lo, hi, tlo, thi


def needed_k(est, lo, hi, truth):
    up = np.where(truth < est, (est - truth) / np.maximum(est - lo, 1e-300), (truth - est) / np.maximum(hi - est, 1e-300))
    return np.where(truth == est, 0.0, up)


def summarize_cov(est, lo, hi, tlo, thi, truth, mu_obs, k_use=None):
    k = needed_k(est, lo, hi, truth)
    k95 = float(np.quantile(k, 0.95))
    kk = max(k95, 1.0) if k_use is None else max(k_use, 1.0)
    wlo, whi = est - kk * (est - lo), est + kk * (hi - est)
    o = dict(cov_nominal=float(((lo <= truth) & (hi >= truth)).mean()),
             err_low_nominal=float((lo > truth).mean()), err_high_nominal=float((hi < truth).mean()),
             cov_t=float(((tlo <= truth) & (thi >= truth)).mean()) if tlo is not None else None,
             err_low_t=float((tlo > truth).mean()) if tlo is not None else None,
             err_high_t=float((thi < truth).mean()) if tlo is not None else None,
             k95=k95, cov_wide_at_k=float((k <= kk).mean()), k_used=float(kk))
    if mu_obs is not None:                                          # observed-effect world by exact shift
        sh = mu_obs - truth
        ex = lambda a, b: ((a + sh > 0) | (b + sh < 0))
        en, ew = ex(lo, hi), ex(wlo, whi)
        o.update(power_nominal=float(en.mean()), power_wide=float(ew.mean()),
                 flip_nominal_to_wide=float((en & ~ew).mean()))
        if tlo is not None:
            et = ex(tlo, thi)
            o.update(power_t=float(et.mean()), flip_nominal_to_t=float((en & ~et).mean()))
    return o


def job_twoway(a):
    key, D = a
    rng = np.random.default_rng([SEED] + list(hashlib.sha256(key.encode()).digest()[:8]))
    gen = Gen(D[None])
    mu = float(D.mean())
    out = {}
    est, lo, hi, tlo, thi = sim_mean(gen, rng, NSIM, "mom", "semi")
    prim = summarize_cov(est, lo, hi, tlo, thi, 0.0, mu)
    out["mom|semi"] = prim
    for scen, kind in (("zero", "semi"), ("up80", "semi"), ("mom", "normal")):
        r = sim_mean(gen, rng, NSIM_SENS, scen, kind)
        out[f"{scen}|{kind}"] = summarize_cov(*r, 0.0, mu, k_use=prim["k95"])
    return key, out


# ---------------------------------------------------------------- ratio designs
def ratio_draws(num, gap, ct, cw=None):
    """num, gap [S, T, W]; task-only (cw None) or two-way weights -> [S, B]."""
    if cw is None:
        n, g = num.mean(-1), gap.mean(-1)
        return (n @ ct.T) / (g @ ct.T)
    f = lambda x: (np.einsum("bt,stw->sbw", ct, x) * cw[None]).sum(-1)
    return f(num) / f(gap)


def ratio_t(num, gap):
    r = num.mean((-2, -1)) / gap.mean((-2, -1))
    z = (num - r[..., None, None] * gap) / gap.mean((-2, -1))[..., None, None]
    _, lo, hi, se, df = tci(z)
    return r, r + lo, r + hi


def job_ratio(a):
    key, num, gap, how = a
    rng = np.random.default_rng([SEED] + list(hashlib.sha256(key.encode()).digest()[:8]))
    gen = Gen(np.stack([num, gap]))
    T, W = num.shape
    out = {}
    for world in ("observed", "null"):
        mu = gen.mu.copy()
        if world == "null":
            mu[0] = 0.0
        truth = mu[0] / mu[1]
        for scen, n in (("mom", NSIM), ("zero", NSIM_SENS), ("up80", NSIM_SENS)):
            est, lo, hi, tlo, thi = (np.empty(n) for _ in range(5))
            for s0 in range(0, n, GROUP):
                S = min(GROUP, n - s0)
                X = gen.draw(rng, S, scen, "semi", mu=mu)
                ct = weights(rng, T, BSIM)
                cw = weights(rng, W, BSIM) if how == "twoway" else None
                Dr = ratio_draws(X[0], X[1], ct, cw)
                l, h = pct(Dr, 1)
                r, a2, b2 = ratio_t(X[0], X[1])
                sl = slice(s0, s0 + S)
                est[sl], lo[sl], hi[sl], tlo[sl], thi[sl] = r, l, h, a2, b2
            k_use = out.get(f"{world}|mom", {}).get("k95") if scen != "mom" else None
            out[f"{world}|{scen}"] = summarize_cov(est, lo, hi, tlo, thi, truth, None, k_use=k_use)
    return key, out


# ---------------------------------------------------------------- adjusted designs
def adj_ci(x, P):
    """x [4, N, W] = user bug, user correct, contrast bug, contrast correct; P = PQ.pool output -> draws [B]."""
    ct, cw, sp, _ = P
    return PQ.adj_from([PQ.moments(ct, x[q], x[2 + q]) for q in (0, 1)], sp)


def adj_est(x, S):
    return PQ.adj_point(x[:2], x[2:], S)


def job_adj(a):
    key, X = a                                                       # X [4, T, W]
    rng = np.random.default_rng([SEED] + list(hashlib.sha256(key.encode()).digest()[:8]))
    gen = Gen(X)
    T, W = gen.T, gen.W
    S = PQ.splits(W, rng)
    big = gen.draw(np.random.default_rng(SEED), 1, "zero", "semi", N=200000)[:, 0]
    truth = float(adj_est(big, S))
    out = dict(truth_large_n=truth)
    for scen, n in (("mom", NSIM_ADJ), ("zero", NSIM_SENS // 2), ("up80", NSIM_SENS // 2)):
        pools = [PQ.pool(T, W, rng, BADJ) for _ in range(20)]
        est, lo, hi = (np.empty(n) for _ in range(3))
        for r in range(n):
            x = gen.draw(rng, 1, scen, "semi")[:, 0]
            P = pools[r % 20]
            d = adj_ci(x, P)
            lo[r], hi[r] = np.quantile(d, (0.025, 0.975))
            est[r] = adj_est(x, P[3])
        k_use = out["mom"]["k95"] if scen != "mom" else None
        out[scen] = summarize_cov(est, lo, hi, None, None, truth, None, k_use=k_use)
        out[scen]["mean_est_minus_truth"] = float(est.mean() - truth)
        if scen == "mom":
            out["_sim"] = dict(est=est, lo=lo, hi=hi)
    return key, out


# ---------------------------------------------------------------- part 1: spot checks of the power script's cells
def part1(e4c):
    """Three power cells of results/power_qwen_confirm.json recomputed with this file's generator and analyzers, plus
    the coverage of the W = 3 design under the power script's E4 wording-variance ratio."""
    PJ = json.load(open(sha("power_qwen_confirm.json")))
    ratio = PJ["meta"]["wording_var_ratio_E4_over_E4c"]
    rng = np.random.default_rng(SEED + 7)
    A = (e4c["qwen"]["own"] - e4c["qwen"]["user"])
    out = {}

    def mean_cell(D, N, W, scen, shift, nsim):
        g = Gen(D[None])
        n_ok, cov, lo_all = 0, 0, []
        for s0 in range(0, nsim, GROUP):
            S = min(GROUP, nsim - s0)
            Y = g.draw(rng, S, scen, "semi", mu=np.zeros(1), N=N, W=W)[0]
            ct, cw = weights(rng, N, 1000), weights(rng, W, 1000)
            M = (np.einsum("bt,stw->sbw", ct, Y) * cw[None]).sum(-1)
            lo, hi = pct(M, 1)
            n_ok += int((lo + shift > 0).sum())
            cov += int(((lo <= 0) & (hi >= 0)).sum())
        return n_ok / nsim, cov / nsim

    spots = [("A|pilot", 71, 3, "bug|null", "mom", 0.0), ("A|pilot", 210, 3, "bug|null", "mom", 0.0),
             ("A|E4", 120, 20, "bug|half", f"mult:{ratio}", PJ["targets"]["A"]["bug"]["half"])]
    for key, N, W, cs, scen, shift in spots:
        mine, cov = mean_cell(A[:, 0], N, W, scen, shift, NSIM)
        out[f"{key}|N{N}|W{W}|{cs}"] = dict(power_script=PJ["power"][key][f"{N}|{W}"][cs]["ld"], this_check=mine,
                                            mc_se=float((mine * (1 - mine) / NSIM) ** .5), two_sided_cov_at_null=cov)
    # adj cell: C own - merged, half effect, pilot wording variance, W 4, N 120
    c = e4c["qwen"]
    X = np.stack([c["user"][:, 0], c["user"][:, 1], (c["own"] - c["merged"])[:, 0], (c["own"] - c["merged"])[:, 1]])
    g = Gen(X)
    N, W, n = 120, 4, NSIM_ADJ // 2
    S = PQ.splits(W, rng)
    truth = float(adj_est(g.draw(np.random.default_rng(SEED), 1, "zero", "semi", N=200000, W=W)[:, 0], S))
    shift = PJ["targets"]["C"]["adj"]["half"] - truth
    pools = [PQ.pool(N, W, rng, BADJ) for _ in range(20)]
    ok = 0
    for r in range(n):
        x = g.draw(rng, 1, "mom", "semi", N=N, W=W)[:, 0]
        ok += int(np.quantile(adj_ci(x, pools[r % 20]), 0.025) + shift > 0)
    out["C|pilot|N120|W4|adj|half"] = dict(power_script=PJ["power"]["C|pilot"]["120|4"]["adj|half"]["ld"],
                                               this_check=ok / n, mc_se=float(((ok / n) * (1 - ok / n) / n) ** .5),
                                               truth_large_n=truth, power_script_truth=PJ["targets"]["C"]["adj"]["half"]
                                               - PJ["shifts"]["C|pilot|4"]["adj"]["half"])
    # coverage of the actual E4c design (N 81, W 3) for own - user bug LD with the E4 20-wording variance
    _, cov = mean_cell(A[:, 0], 81, 3, f"mult:{ratio}", 0.0, NSIM)
    out["E4c_design_own-user_bug_ld_coverage_with_E4_wording_variance"] = dict(ratio=ratio, coverage=cov)
    return out


# ---------------------------------------------------------------- Holm (papers/scripts/holm_baselines.py, reimplemented)
HOLM_BASES = ["user", "system", "merged", "empty", "filler"]


def holm(ps):
    order = np.argsort(ps)
    m, adj, run = len(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def holm_boot(mats, nt, nw, rng, ndraw=200_000, chunk=20_000):
    out = np.empty((len(mats), ndraw))
    M = np.stack(mats)
    for s in range(0, ndraw, chunk):
        n = min(chunk, ndraw - s)
        ct = rng.multinomial(nt, [1 / nt] * nt, size=n).astype(float)
        cw = rng.multinomial(nw, [1 / nw] * nw, size=n).astype(float)
        out[:, s:s + n] = np.einsum("bt,ktw,bw->kb", ct, M, cw) / (nt * nw)
    return out


def pboot(d):
    return min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    e4c, e4c_ts = {}, {}
    for m in ("qwen", "llama"):
        e4c[m], e4c_ts[m] = cube(f"explore_e4c_{m}.csv", "layout", {l: l for l in LAYOUTS})
    e4b = {m: cube(f"explore_e4b_{m}.csv", "layout", {l: l for l in ("user", "own", "merged")})[0] for m in ("qwen", "llama")}
    for m in e4b:
        for l in e4b[m]:
            assert np.array_equal(e4b[m][l], e4c[m][l]), (m, l)     # E4b's arms are E4c's (registry: 1458/1458)
    e6 = {m: cube(f"explore_e6_score_{m}.csv", "turn", dict(user="user", own="own", merged="merged"))[0]
          for m in ("qwen", "llama")}

    # ---- 1. twoway grid: observed CIs with the project's analyzer, moments, t-interval
    grid = {}
    for des, C in (("E4c", e4c), ("E6", e6)):
        arms = LAYOUTS if des == "E4c" else ("user", "own", "merged")
        for m, c in C.items():
            for a, b in itertools.combinations(arms, 2):
                a, b = (b, a) if (des == "E6" and a == "user") else (a, b)   # E6: own - user, merged - user
                for q in ("bug", "correct", "bmc"):
                    for met in ("ld", "p", "sig"):
                        D = contrast(c, a, b, q, met)
                        key = f"{des}|{m}|{a}-{b}|{q}|{met}"
                        bt = AN.boot(D)
                        g, lo, hi, se, df = tci(D)
                        grid[key] = dict(design=des, model=m, contrast=f"{a}-{b}", quality=q, metric=met, D=D,
                                         n_nonzero_cells=int((np.abs(D) > 1e-12).sum()),
                                         nominal=dict(est=bt["est"], ci95=bt["ci95"]), comp=components(D),
                                         t=dict(ci95=[float(lo), float(hi)], se=float(se), df=float(df)))
    # reproduction of committed numbers (registry rows explore-e4b/e4c/e6; sign conventions as cited)
    REF = {"E4c|qwen|user-own|bug|ld": (-2.71, -3.80, -1.78), "E4c|qwen|own-merged|bug|ld": (2.18, 1.18, 3.27),
           "E4c|qwen|own-system|bug|ld": (0.96, 0.58, 1.39), "E4c|qwen|own-filler|bug|ld": (4.62, 3.07, 6.42),
           "E4c|llama|own-filler|bug|ld": (-0.80, -1.44, -0.23), "E4c|llama|user-own|bug|p": (-0.099, -0.185, -0.025),
"E6|llama|own-user|bug|p": (0.188, 0.123, 0.260),
           "E6|qwen|own-user|bug|ld": (2.41, 1.67, 3.17), "E6|qwen|own-user|correct|ld": (-0.92, -1.68, -0.15),
           "E4c|llama|own-merged|bmc|ld": (0.25, 0.05, 0.47), "E6|llama|own-user|bmc|ld": (1.52, 1.25, 1.82)}
    repro = {}
    for k, (e, l, h) in REF.items():
        if e is None:
            continue
        n = grid[k]["nominal"]
        got = (n["est"], *n["ci95"])
        assert all(abs(x - y) < 0.0051 * max(1, abs(y)) + 0.0051 for x, y in zip(got, (e, l, h))), (k, got)
        repro[k] = dict(cited=[e, l, h], recomputed=[round(v, 4) for v in got])

    # ---- 2. ratio designs
    ratios = {}
    d7 = pd.read_csv(sha("explore_e7_patch_qwen.csv"), dtype={"task_id": str})
    ts = sorted(d7.task_id.unique())
    piv = lambda x, col: x.pivot_table(index="task_id", columns="wording", values=col).reindex(ts).to_numpy(float)
    J7 = {(c["layer"], c["site"]): c for c in json.load(open(sha("explore_e7_patch_qwen.json")))["cells"]}
    for layer, site, ctl in ((10, "role", "rand"), (19, "code", "rand"), (22, "later", "placebo")):
        g = d7[(d7.layer == layer) & (d7.site == site)].copy()
        g["num"], g["den"] = g.ld - g.ld_user, g.ld_own - g.ld_user
        real = piv(g[g.kind == "real"], "num")
        den = piv(g[g.kind == "real"], "den")
        cont = piv(g[g.kind == ctl], "num")               # mean over the control draws per (task, wording)
        ratios[f"E7|{site}@{layer}|real"] = (real, den, "task", J7[(layer, site)]["fraction_restored"]["real"])
        ratios[f"E7|{site}@{layer}|real-{ctl}"] = (real - cont, den, "task", J7[(layer, site)]["real_minus_control"][ctl])
    for fn, sites in (("explore_e7b_qwen", ((16, "rev_role"), (19, "rev_role"), (22, "rev_role"))),
                      ("explore_e7c_qwen", ((10, "rev_role"), (19, "rev_code")))):
        d = pd.read_csv(sha(fn + ".csv"), dtype={"task_id": str})
        J = json.load(open(sha(fn + ".json")))["cells"]
        for layer, site in sites:
            g = d[d.layer == layer]
            ts_ = sorted(g.task_id.unique())
            pv = lambda x: x.pivot_table(index="task_id", columns="wording", values="ld").reindex(ts_).to_numpy(float)
            u, o = pv(g[(g.site == "user") & (g.kind == "base")]), pv(g[(g.site == "own") & (g.kind == "base")])
            rr, rd = pv(g[(g.site == site) & (g.kind == "real")]), pv(g[(g.site == site) & (g.kind == "rand")])
            if fn.endswith("e7b_qwen"):
                c = [x for x in J if x["layer"] == layer and x["site"] == site and x["kind"] == "real"][0]
                ref_real, ref_rmr = dict(frac=c["frac"], ci95=c["ci95"]), c["real_minus_rand"]
            else:
                c = [x for x in J if x["layer"] == layer][0]
                ref_real, ref_rmr = dict(frac=c["real"]["fraction_removed"], ci95=c["real"]["ci95"]), c["real_minus_rand"]
            tag = "E7b" if fn.endswith("e7b_qwen") else "E7c"
            ratios[f"{tag}|{site}@{layer}|real"] = (o - rr, o - u, "task", ref_real)
            ratios[f"{tag}|{site}@{layer}|real-rand"] = (rd - rr, o - u, "task", ref_rmr)
    for m in ("qwen", "llama"):
        c = e4c[m]
        gap = c["user"][:, 1] - c["user"][:, 0]
        ratios[f"E4b|{m}|own-merged/gap"] = (c["own"][:, 0] - c["merged"][:, 0], gap, "twoway", None)
        ratios[f"E4b|{m}|merged-user/gap"] = (c["merged"][:, 0] - c["user"][:, 0], gap, "twoway", None)
    robs = {}
    for k, (num, gap, how, ref) in ratios.items():
        T = num.shape[0]
        if how == "task":
            Wt = E.boot_weights(T, 2000, 0)
            dr = (Wt @ num.mean(1)) / (Wt @ gap.mean(1))
        else:
            rng = np.random.default_rng(0)
            ct, cw = weights(rng, T, 2000), weights(rng, num.shape[1], 2000)
            dr = ratio_draws(num[None], gap[None], ct, cw)[0]
        est = float(num.sum() / gap.sum())
        ci = E.ci(dr)
        if ref is not None:
            fr = ref.get("frac", ref.get("d"))
            assert abs(fr - est) < 1e-6 and max(abs(x - y) for x, y in zip(ci, ref["ci95"])) < 1e-6, (k, est, ci, ref)
        r, lo, hi = ratio_t(num[None], gap[None])
        robs[k] = dict(est=est, ci95=ci, how=how, t_ci95=[float(lo[0]), float(hi[0])],
                       comp_num=components(num), comp_gap=components(gap), reproduced=ref is not None)

    # ---- 3. adjusted designs
    adjX = {"E4c|qwen|own-user": (e4c["qwen"], "own", "user"), "E4c|qwen|system-user": (e4c["qwen"], "system", "user"),
            "E4c|qwen|own-system": (e4c["qwen"], "own", "system"), "E4c|llama|own-user": (e4c["llama"], "own", "user"),
            "E6|qwen|own-user": (e6["qwen"], "own", "user"), "E6|llama|own-user": (e6["llama"], "own", "user")}
    ADJREF = {"E4c|qwen|own-user": (1.43, .65, 2.21), "E4c|qwen|system-user": (1.05, .37, 1.75),
              "E4c|qwen|own-system": (.38, .09, .69), "E4c|llama|own-user": (.05, -.08, .18),
              "E6|qwen|own-user": (1.94, .82, 3.11), "E6|llama|own-user": (.21, .03, .41)}
    adj_obs, adj_jobs = {}, []
    for k, (c, a, b) in adjX.items():
        X = np.stack([c["user"][:, 0], c["user"][:, 1], (c[a] - c[b])[:, 0], (c[a] - c[b])[:, 1]])
        rng = np.random.default_rng(SEED)
        P = PQ.pool(X.shape[1], X.shape[2], rng, 4000)
        d = adj_ci(X, P)
        est = float(adj_est(X, P[3]))
        ci = np.quantile(d, (0.025, 0.975)).tolist()
        ref = ADJREF[k]
        assert abs(est - ref[0]) < 0.006 and max(abs(ci[0] - ref[1]), abs(ci[1] - ref[2])) < 0.12, (k, est, ci)
        adj_obs[k] = dict(est=est, ci95_cited=list(ref[1:]), ci95_this_analyzer_B4000=ci)
        adj_jobs.append((k, X))

    # ---- 4. simulations
    jobs_tw = [(k, v["D"]) for k, v in grid.items()]
    if QUICK:
        jobs_tw = [j for j in jobs_tw if j[0].endswith("|ld") and "|bug|" in j[0]][:6]
        adj_jobs = adj_jobs[:1]
    jobs_r = [(k, v[0], v[1], v[2]) for k, v in ratios.items()]
    if QUICK:
        jobs_r = jobs_r[:2]
    sim_tw, sim_r, sim_a = {}, {}, {}
    with get_context("fork").Pool(NPROC) as po:
        ra = po.map_async(job_adj, adj_jobs, chunksize=1)
        rr = po.map_async(job_ratio, jobs_r, chunksize=1)
        for k, o in po.imap_unordered(job_twoway, jobs_tw, chunksize=4):
            sim_tw[k] = o
        sim_r = dict(rr.get())
        sim_a = dict(ra.get())

    # ---- 5. calls on the observed data
    rows = []
    for k, v in grid.items():
        if k not in sim_tw:
            continue
        s = sim_tw[k]["mom|semi"]
        est, (lo, hi) = v["nominal"]["est"], v["nominal"]["ci95"]
        kk = s["k95"]
        wide = [est - max(kk, 1) * (est - lo), est + max(kk, 1) * (hi - est)]
        call = lambda c: "excl" if c[0] > 0 or c[1] < 0 else "covers"
        v["wide"] = dict(ci95=wide, k=kk)
        v["calls"] = dict(nominal=call(v["nominal"]["ci95"]), t=call(v["t"]["ci95"]), wide=call(wide))
        rows.append(k)
    for k, v in robs.items():
        if k in sim_r:
            kk = max(sim_r[k]["observed|mom"]["k95"], 1)
            v["wide"] = [v["est"] - kk * (v["est"] - v["ci95"][0]), v["est"] + kk * (v["ci95"][1] - v["est"])]
    for k, v in adj_obs.items():
        if k in sim_a:
            kk = max(sim_a[k]["mom"]["k95"], 1)
            e, (lo, hi) = v["est"], v["ci95_cited"]
            v["wide"] = [e - kk * (e - lo), e + kk * (hi - e)]
            v["k95"] = sim_a[k]["mom"]["k95"]
            sim_a[k].pop("_sim", None)

    # ---- 6. Paper D Holm family, reproduced and re-derived
    holm_out = {}
    if not QUICK:
        rng = np.random.default_rng(1)
        for m in ("qwen", "llama"):
            perm = np.argsort(np.array(e4c_ts[m], dtype=object).astype(str))     # holm_baselines.py: tasks in string order
            c = {k: v[perm] for k, v in e4c[m].items()}
            for fam in ("verdict_gaps_bug", "ld_own_vs_baseline"):
                names, mats, keys = [], [], []
                if fam == "verdict_gaps_bug":
                    for a, b in itertools.combinations(HOLM_BASES, 2):
                        for sc, met in (("share", "p"), ("sigma", "sig")):
                            names.append(f"{b}-{a}|{sc}")
                            mats.append(metric(c[b][:, 0], met) - metric(c[a][:, 0], met))
                            keys.append((b, a, "bug", met))
                else:
                    for q, qi in (("bug", 0), ("correct", 1)):
                        for b in HOLM_BASES:
                            names.append(f"own-{b}|ld|{q}")
                            mats.append(c["own"][:, qi] - c[b][:, qi])
                            keys.append(("own", b, q, "ld"))
                d = holm_boot(mats, mats[0].shape[0], mats[0].shape[1], rng)
                p0 = [pboot(x) for x in d]
                ests = [float(x.mean()) for x in mats]
                kfac = []
                for (a, b, q, met) in keys:
                    gk = f"E4c|{m}|{a}-{b}|{q}|{met}" if f"E4c|{m}|{a}-{b}|{q}|{met}" in grid else f"E4c|{m}|{b}-{a}|{q}|{met}"
                    kfac.append(max(sim_tw[gk]["mom|semi"]["k95"], 1.0))
                pw = [pboot(e + k * (x - e)) for e, k, x in zip(ests, kfac, d)]
                pt = []
                for x in mats:
                    g, _, _, se, df = tci(x)
                    pt.append(float(2 * stats.t.sf(abs(g) / se, df)) if se > 0 else 1.0)
                holm_out[f"{m}|{fam}"] = [dict(comparison=n, est=e, p_boot=p, p_holm_boot=ph, k95=k, p_wide=w,
                                               p_holm_wide=wh, p_t=t, p_holm_t=th)
                                          for n, e, p, ph, k, w, wh, t, th in
                                          zip(names, ests, p0, holm(p0), kfac, pw, holm(pw), pt, holm(pt))]
        ref = json.load(open(os.path.join(ROOT, "papers", "derived", "holm_baselines.json")))["families"]
        for fk, rows_ in holm_out.items():
            for r, q in zip(rows_, ref[fk]):
                assert r["comparison"] == q["comparison"] and abs(r["p_boot"] - q["p"]) < 1e-12 and \
                    abs(r["p_holm_boot"] - q["p_holm"]) < 1e-12, (fk, r, q)

    p1 = part1(e4c)

    # ---- 7. write
    for v in grid.values():
        v.pop("D", None)
    meta = dict(script="scripts/qr_coverage_w3.py", written=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                script_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
                inputs_sha256=FILES, nsim=dict(twoway=NSIM, sens=NSIM_SENS, adj=NSIM_ADJ), B=dict(sim=BSIM, adj=BADJ),
                seed=SEED, quick=QUICK, wall_s=round(time.time() - t0),
                analyzers=dict(twoway="src/analyze_b8p0.boot", task_only="src/explore_e14_lib.boot_weights/ci",
                               adj="scripts/power_qwen_confirm.adj_from/moments/pool"))
    J = dict(meta=meta, reproduction=dict(twoway=repro, adj=adj_obs, ratio={k: v["reproduced"] for k, v in robs.items()},
                                          holm="exact (p and p_holm to 1e-12) vs papers/derived/holm_baselines.json" if holm_out else None),
             part1_power_spot_checks=p1, twoway=dict(obs=grid, sim=sim_tw), ratio=dict(obs=robs, sim=sim_r), adj=dict(obs=adj_obs, sim=sim_a), holm=holm_out)
    txt = report(J)
    if QUICK:
        print(txt)
        return
    for fn, t in (("qr_coverage_w3.json", json.dumps(J, indent=1, default=float)), ("qr_coverage_w3.txt", txt)):
        p = os.path.join(R, fn)
        with open(p + ".tmp", "w") as f:
            f.write(t)
        os.replace(p + ".tmp", p)
    print(txt)


# ---------------------------------------------------------------- report
CITED = {  # key -> where it is cited (registry row, HIGHLIGHTS, Paper D). Sign of the key may be the reverse of the citation.
    "E4c|qwen|user-own|bug|ld": "reg e4b/e4c; HL E4b/E4c; D case1 table, LaTeX 172",
    "E4c|qwen|user-own|bug|p": "reg e4b/e4c; HL E4c; D", "E4c|qwen|user-own|bug|sig": "reg e4b; D LaTeX 172",
    "E4c|qwen|own-merged|bug|ld": "reg e4b; HL E4b; D", "E4c|qwen|own-merged|bug|p": "reg e4b; HL E4b",
    "E4c|qwen|user-merged|bug|ld": "reg e4b; HL E4b", "E4c|qwen|own-merged|bmc|ld": "reg e4b",
    "E4c|qwen|own-system|bug|ld": "reg e4c; HL E4c; D table", "E4c|qwen|own-system|bug|p": "reg e4c; D",
    "E4c|qwen|own-filler|bug|ld": "reg e4c; D table", "E4c|qwen|own-filler|bug|p": "reg e4c; D LaTeX 172",
    "E4c|qwen|user-system|bug|ld": "reg e4c; HL E4c; D table", "E4c|qwen|merged-filler|bug|ld": "reg e4c; HL E4c; D table",
    "E4c|qwen|merged-empty|bug|ld": "reg e4c", "E4c|qwen|user-empty|bug|ld": "D LaTeX 182 (borderline)",
    "E4c|qwen|own-filler|bug|sig": "D LaTeX 172", "E4c|qwen|own-filler|correct|sig": "D LaTeX 179",
    "E4c|qwen|system-filler|bug|p": "D LaTeX 172 (nominal)", "E4c|qwen|system-filler|bug|sig": "D LaTeX 172 (nominal)",
    "E4c|qwen|user-system|bug|sig": "D LaTeX 172 (nominal)", "E4c|qwen|user-filler|bug|sig": "D LaTeX 172 (borderline)",
    "E4c|qwen|user-own|bmc|ld": "D LaTeX 191 (+2.44)", "E4c|qwen|user-own|bmc|p": "D draft 90 (E4b +0.012)",
    "E4c|llama|user-own|bug|ld": "reg e4b/e4c; HL E4b; D table, LaTeX 172 (Holm)",
    "E4c|llama|user-own|bug|p": "reg e4b/e4c; HL E4b; D LaTeX 172", "E4c|llama|user-own|bug|sig": "reg e4b/e4c note; D LaTeX 172",
    "E4c|llama|own-merged|bug|ld": "reg e4b; HL E4b; D", "E4c|llama|user-merged|bug|ld": "reg e4b; D LaTeX 182 (material gap)",
    "E4c|llama|user-merged|bug|p": "reg e4b; HL E4b", "E4c|llama|own-merged|bmc|ld": "reg e4b",
    "E4c|llama|own-merged|correct|p": "reg e4b", "E4c|llama|own-system|bug|ld": "reg e4c; HL E4c; D table",
    "E4c|llama|own-filler|bug|ld": "reg e4c; HL E4c; D table, LaTeX 171-172 (reversal, Holm)",
    "E4c|llama|own-filler|bug|p": "reg e4c note; D LaTeX 171", "E4c|llama|own-filler|bug|sig": "reg e4c note; D LaTeX 171",
    "E4c|llama|user-system|bug|ld": "reg e4c; D table", "E4c|llama|merged-filler|bug|ld": "reg e4c; HL E4c; D table",
    "E4c|llama|merged-filler|correct|ld": "reg e4c; HL E4c", "E4c|llama|user-filler|bug|ld": "D LaTeX 171 (+1.35 gap)",
    "E4c|llama|user-filler|bug|sig": "D LaTeX 171 (Holm, p < 0.001)", "E4c|llama|filler-empty|bug|ld": "D LaTeX 158 (+1.27)",
    "E4c|llama|own-filler|correct|ld": "D LaTeX 179 (-1.77)", "E4c|llama|own-filler|correct|sig": "D LaTeX 179",
    "E4c|llama|user-own|bmc|ld": "D LaTeX 191 (+0.68)", "E4c|llama|user-own|bmc|p": "D draft 90 (+0.099)",
    "E6|qwen|own-user|bug|ld": "reg e6; HL E6", "E6|qwen|own-user|bug|p": "reg e6; HL E6; D draft 91",
    "E6|qwen|own-user|correct|ld": "reg e6; HL E6; D", "E6|qwen|own-user|bmc|ld": "reg e6",
    "E6|qwen|own-user|bmc|p": "reg e6; D draft 90", "E6|qwen|own-merged|bug|ld": "reg e6; D",
    "E6|qwen|own-merged|bug|p": "reg e6; HL E6", "E6|qwen|merged-user|bug|ld": "reg e6; D",
    "E6|llama|own-user|bug|ld": "reg e6; HL E6", "E6|llama|own-user|bug|p": "reg e6; HL E6 (CONFIRM line)",
    "E6|llama|own-user|bug|sig": "reg e6", "E6|llama|own-user|correct|ld": "reg e6; HL E6; D",
    "E6|llama|own-user|correct|p": "reg e6", "E6|llama|own-user|bmc|ld": "reg e6", "E6|llama|own-user|bmc|p": "reg e6",
    "E6|llama|merged-user|bug|ld": "reg e6", "E6|llama|merged-user|bug|p": "reg e6; HL E6",
}


def f3(x):
    return f"{x:+.3f}"


def report(J):
    L = [f"QR coverage check of the few-wording CIs. {J['meta']['written']}; script {J['meta']['script_sha256'][:8]}; "
         f"wall {J['meta']['wall_s']} s", __doc__,
         "Inputs: " + ", ".join(f"{k} {v[:8]}" for k, v in J["meta"]["inputs_sha256"].items()),
         f"nsim {J['meta']['nsim']}; B {J['meta']['B']}. MC SE of a coverage near 0.95: "
         f"{(0.0475 / J['meta']['nsim']['twoway']) ** .5:.3f} (primary), {(0.0475 / J['meta']['nsim']['sens']) ** .5:.3f} (sensitivity)",
         "\nReproduction: twoway cited CIs " + json.dumps(J["reproduction"]["twoway"]),
         "  adj (power-script analyzer, B 4000, vs cited): " + "; ".join(
             f"{k} {v['est']:+.3f} [{v['ci95_this_analyzer_B4000'][0]:+.3f}, {v['ci95_this_analyzer_B4000'][1]:+.3f}] vs cited "
             f"[{v['ci95_cited'][0]:+.2f}, {v['ci95_cited'][1]:+.2f}]" for k, v in J["adj"]["obs"].items()),
         f"  ratio: E7/E7b/E7c fractions and CIs reproduced to 1e-6 from the job JSONs; Holm: {J['reproduction']['holm']}"]
    tw, sim = J["twoway"]["obs"], J["twoway"]["sim"]
    L.append("\n== 1. Two-way mean contrasts: true coverage of the nominal 95% percentile CI ==")
    L.append("cols: est | nominal CI | sd task/wording/resid | wording share of Var(mean) | coverage nominal "
             "(one-sided err low/high) mom-semi | zero | up80 | mom-normal | coverage t | k95 | t CI | widened CI | "
             "calls nom/t/wide | P(flip nom->t) at observed effect | cited")
    for des in ("E4c", "E6"):
        for m in ("qwen", "llama"):
            L.append(f"-- {des} {m} (T {81 if des == 'E4c' else 120}, W {3 if des == 'E4c' else 4})")
            for k, v in tw.items():
                if v["design"] != des or v["model"] != m or k not in sim:
                    continue
                if k not in CITED and v["calls"]["nominal"] != "excl":
                    continue
                s, c = sim[k]["mom|semi"], v["comp"]
                L.append(f"  {v['contrast']:14s} {v['quality']:7s} {v['metric']:3s} {f3(v['nominal']['est'])} "
                         f"[{f3(v['nominal']['ci95'][0])}, {f3(v['nominal']['ci95'][1])}]  sd {c['sd_task']:.3f}/{c['sd_wording']:.3f}/{c['sd_resid']:.3f}"
                         f"  wsh {c['wording_share']:.2f}  cov {s['cov_nominal']:.3f} ({s['err_low_nominal']:.3f}/{s['err_high_nominal']:.3f})"
                         f" | {sim[k]['zero|semi']['cov_nominal']:.3f} | {sim[k]['up80|semi']['cov_nominal']:.3f} | {sim[k]['mom|normal']['cov_nominal']:.3f}"
                         f"  t {s['cov_t']:.3f} (up80 {sim[k]['up80|semi']['cov_t']:.3f})  k95 {s['k95']:.2f}"
                         f"  t [{f3(v['t']['ci95'][0])}, {f3(v['t']['ci95'][1])}] df {v['t']['df']:.1f}"
                         f"  wide [{f3(v['wide']['ci95'][0])}, {f3(v['wide']['ci95'][1])}]"
                         f"  {v['calls']['nominal']}/{v['calls']['t']}/{v['calls']['wide']}  pflip {s['flip_nominal_to_t']:.2f}"
                         + (f"  [{CITED[k]}]" if k in CITED else ""))
    # summary of coverage over the grid
    L.append("\n== 2. Coverage summary over every grid contrast (mom-semi) ==")
    L.append("  (excluded as degenerate: share contrasts with < 10 non-zero cells, whose simulated worlds are not meaningful: "
             + ", ".join(k for k, v in tw.items() if v["n_nonzero_cells"] < 10) + ")")
    for des in ("E4c", "E6"):
        for met in ("ld", "p", "sig"):
            ks = [k for k, v in tw.items() if v["design"] == des and v["metric"] == met and k in sim
                  and v["n_nonzero_cells"] >= 10]
            if not ks:
                continue
            cv = np.array([sim[k]["mom|semi"]["cov_nominal"] for k in ks])
            e1 = np.array([max(sim[k]["mom|semi"]["err_low_nominal"], sim[k]["mom|semi"]["err_high_nominal"]) for k in ks])
            ct = np.array([sim[k]["mom|semi"]["cov_t"] for k in ks])
            L.append(f"  {des} {met:3s} n {len(ks):3d}: nominal coverage median {np.median(cv):.3f} min {cv.min():.3f}; "
                     f"share < 0.90 {np.mean(cv < .90):.2f}; max one-sided err median {np.median(e1):.3f} max {e1.max():.3f}; "
                     f"share one-sided > 0.05 {np.mean(e1 > .05):.2f}; t coverage median {np.median(ct):.3f} min {ct.min():.3f}")
    L.append("\n== 3. Flip list: nominal CI excludes 0, calibrated does not ==")
    for k, v in tw.items():
        if "calls" not in v or v["calls"]["nominal"] != "excl":
            continue
        if v["calls"]["t"] != "excl" or v["calls"]["wide"] != "excl":
            L.append(f"  {k:36s} {f3(v['nominal']['est'])} nominal [{f3(v['nominal']['ci95'][0])}, {f3(v['nominal']['ci95'][1])}]"
                     f" -> t [{f3(v['t']['ci95'][0])}, {f3(v['t']['ci95'][1])}] ({v['calls']['t']}), wide x{v['wide']['k']:.2f} "
                     f"[{f3(v['wide']['ci95'][0])}, {f3(v['wide']['ci95'][1])}] ({v['calls']['wide']})"
                     f"  cov {sim[k]['mom|semi']['cov_nominal']:.3f}" + (f"  [{CITED[k]}]" if k in CITED else ""))
    L.append("\n== 4. Ratio designs (fraction restored/removed; Paper D decomposition) ==")
    for k, v in J["ratio"]["obs"].items():
        s = J["ratio"]["sim"].get(k)
        if not s:
            continue
        L.append(f"  {k:28s} {v['how']:6s} {f3(v['est'])} [{f3(v['ci95'][0])}, {f3(v['ci95'][1])}]  num sd t/w/e "
                 f"{v['comp_num']['sd_task']:.2f}/{v['comp_num']['sd_wording']:.2f}/{v['comp_num']['sd_resid']:.2f}  cov obs mom "
                 f"{s['observed|mom']['cov_nominal']:.3f} ({s['observed|mom']['err_low_nominal']:.3f}/{s['observed|mom']['err_high_nominal']:.3f})"
                 f" zero {s['observed|zero']['cov_nominal']:.3f} up80 {s['observed|up80']['cov_nominal']:.3f}; null mom "
                 f"{s['null|mom']['cov_nominal']:.3f}; t(two-way) {s['observed|mom']['cov_t']:.3f}; k95 {s['observed|mom']['k95']:.2f}"
                 f"  t [{f3(v['t_ci95'][0])}, {f3(v['t_ci95'][1])}]  wide [{f3(v['wide'][0])}, {f3(v['wide'][1])}]")
    L.append("\n== 5. Baseline-adjusted bug x arm terms (two-way, mean over splits) ==")
    for k, v in J["adj"]["obs"].items():
        s = J["adj"]["sim"].get(k)
        if not s:
            continue
        L.append(f"  {k:22s} {f3(v['est'])} cited [{v['ci95_cited'][0]:+.2f}, {v['ci95_cited'][1]:+.2f}]  cov mom "
                 f"{s['mom']['cov_nominal']:.3f} ({s['mom']['err_low_nominal']:.3f}/{s['mom']['err_high_nominal']:.3f}) zero "
                 f"{s['zero']['cov_nominal']:.3f} up80 {s['up80']['cov_nominal']:.3f}; k95 {s['mom']['k95']:.2f}; wide "
                 f"[{f3(v['wide'][0])}, {f3(v['wide'][1])}]; bias of est vs large-N truth {s['mom']['mean_est_minus_truth']:+.3f}")
    L.append("\n== 6. Part 1: power-script cells recomputed independently (LD two-sided success = CI above 0) ==")
    for k, v in J["part1_power_spot_checks"].items():
        L.append(f"  {k}: " + ", ".join(f"{a} {b:.4f}" if isinstance(b, float) else f"{a} {b}" for a, b in v.items()))
    if J["holm"]:
        L.append("\n== 7. Paper D Holm family (papers/derived/holm_baselines.json), re-derived ==")
        L.append("  comparison | est | p_boot -> Holm (reproduced) | k95 | p_wide -> Holm | p_t -> Holm")
        for fk, rows in J["holm"].items():
            L.append(f"  -- {fk}")
            for r in rows:
                flag = "  CHANGES" if (r["p_holm_boot"] < .05) != (min(r["p_holm_wide"], r["p_holm_t"]) < .05) or \
                    (r["p_holm_boot"] < .05) != (r["p_holm_t"] < .05) else ""
                L.append(f"  {r['comparison']:24s} {f3(r['est'])}  {r['p_boot']:.5f} -> {r['p_holm_boot']:.5f}  k {r['k95']:.2f}  "
                         f"{r['p_wide']:.5f} -> {r['p_holm_wide']:.5f}  {r['p_t']:.5f} -> {r['p_holm_t']:.5f}{flag}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
