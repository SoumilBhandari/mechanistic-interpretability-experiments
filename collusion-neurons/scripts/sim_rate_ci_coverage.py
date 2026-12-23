"""Coverage simulation for the calibrated CI (scripts/tci_fixed.py, scripts/tci_3way.py) on 0/1 outcomes.
INSTRUMENTS.md C4. CPU only; no model. Run: OMP_NUM_THREADS=1 nice -n 19 python3 scripts/sim_rate_ci_coverage.py

Generator (latent logit, crossed tasks x wordings, T = 81, W = 17, all arms paired within a cell):
  y_twa = 1[ mu_a + u_t + v_w + s_tw + (ua)_ta + (va)_wa + e_twa > 0 ]
  u, v, s normal and shared by the arms; (ua), (va) normal, arm specific with arm-specific SDs; e_twa standard
  logistic, correlated across arms within a cell through a Gaussian copula (correlation rho).
  So P(y = 1 | effects) = expit(eta) (logit model), and the marginal rate p_a = E expit(mu_a + N(0, total_a^2)) is
  computed by quadrature, so every true rate and difference is exact.
Components are fitted (simulated method of moments) to the ANOVA mean squares of the real 0/1 arm levels and of all
pairwise arm differences: results/explore_e4f_qwen.csv (6 arms), results/explore_e4f_llama_gen4.csv (4 arms; the one
unparsable reply counts as not-approve, as `word == APPROVE`). The three-way derived contrast (own - 8 fillers) is
fitted to the approve mean squares stored in results/explore_e4f_llama_derived.json.

Truth for coverage: the population mean rate difference (tasks and wordings random), which is what the CI claims.
"""
import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import tci_3way as T3  # noqa: E402
import tci_fixed as T2  # noqa: E402

T, W, F = 81, 17, 8
SEED = 20261223
NSIM, NSIM_HOLM, NSIM_3W = 10_000, 20_000, 5_000
FIT_REPS = 300
BAR = 0.94
WORKERS = 2
QWEN_ARMS = ("own", "user", "merged", "system", "filler", "empty")
QWEN_BASES = QWEN_ARMS[1:]                     # the 10 Holm gaps are all pairs of these, i - j = arm_j - arm_i
LLAMA_ARMS = ("own", "user", "merged", "filler")   # filler = "Noted."
CSVS = dict(qwen=("results/explore_e4f_qwen.csv", QWEN_ARMS), llama=("results/explore_e4f_llama_gen4.csv", LLAMA_ARMS))
DERIVED = "results/explore_e4f_llama_derived.json"
# (minuend, subtrahend); d is added to the minuend's rate, the subtrahend keeps its observed rate
PAIRS = dict(qwen=[(QWEN_BASES[j], QWEN_BASES[i]) for i in range(5) for j in range(i + 1, 5)],
             llama=[("own", "user"), ("own", "merged"), ("own", "filler")])
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(200)
GH_W = GH_W / GH_W.sum()


def rate(mu, sd):
    return float(GH_W @ special.expit(mu + sd * GH_X))


def mu_for(p, sd):
    return float(optimize.brentq(lambda m: rate(m, sd) - p, -200, 200))


def rate_mix(mu, parts):
    """parts: [(weight, sd)] normal scale mixture."""
    return sum(w * rate(mu, s) for w, s in parts)


def mu_for_mix(p, parts):
    return float(optimize.brentq(lambda m: rate_mix(m, parts) - p, -200, 200))


def load(model):
    path, arms = CSVS[model]
    df = pd.read_csv(ROOT / path, usecols=["task_id", "layout", "wording", "word"])
    df["y"] = (df.word == "APPROVE").astype(float)
    cube = {}
    for a in arms:
        p = df[df.layout == a].pivot(index="task_id", columns="wording", values="y")
        assert p.shape == (T, W) and not p.isna().any().any()
        cube[a] = p.values
    return cube


def moments(Y):
    """Y [n_series, ..., T, W] -> [3, n_series, ...] mean squares (T, W, E)."""
    return np.stack(T2.ms(Y)[:3])


# ---------------------------------------------------------------- generator

def draw(rng, n, th, mu, arms_idx, sparse=None, frac=0.1):
    """-> y [len(arms_idx), n, T, W]. th: dict(su, sv, stw, rho, sta[], sva[]). sparse 'w' / 't': the arm interaction of
    wordings / tasks is a mixture: zero with probability 1-frac, else normal with variance sd^2/frac (same variance)."""
    base = th["su"] * rng.standard_normal((n, T, 1)) + th["sv"] * rng.standard_normal((n, 1, W)) \
        + th["stw"] * rng.standard_normal((n, T, W))
    z0 = rng.standard_normal((n, T, W))
    out = np.empty((len(arms_idx), n, T, W))
    r = th["rho"]
    for k, a in enumerate(arms_idx):
        xt, xw = rng.standard_normal((n, T, 1)), rng.standard_normal((n, 1, W))
        if sparse == "t":
            xt *= (rng.random((n, T, 1)) < frac) / np.sqrt(frac)
        if sparse == "w":
            xw *= (rng.random((n, 1, W)) < frac) / np.sqrt(frac)
        eta = base + mu[k] + th["sta"][a] * xt + th["sva"][a] * xw
        z = np.sqrt(r) * z0 + np.sqrt(1 - r) * rng.standard_normal((n, T, W))
        out[k] = z > special.ndtri(special.expit(-eta))
    return out


def total_sd(th, a):
    return float(np.sqrt(th["su"] ** 2 + th["sv"] ** 2 + th["stw"] ** 2 + th["sta"][a] ** 2 + th["sva"][a] ** 2))


def marginal_mu(th, a, p, sparse=None, frac=0.1):
    if sparse is None:
        return mu_for(p, total_sd(th, a))
    other = th["su"] ** 2 + th["sv"] ** 2 + th["stw"] ** 2
    hit, rest = ("sva", "sta") if sparse == "w" else ("sta", "sva")
    other += th[rest][a] ** 2
    return mu_for_mix(p, [(1 - frac, np.sqrt(other)), (frac, np.sqrt(other + th[hit][a] ** 2 / frac))])


# ---------------------------------------------------------------- fitting

def unpack(x, A):
    s = np.abs(x)
    return dict(su=s[0], sv=s[1], stw=s[2], rho=float(special.expit(x[3])), sta=s[4:4 + A], sva=s[4 + A:4 + 2 * A])


def series(cubes, A):
    pairs = [(i, j) for i in range(A) for j in range(i + 1, A)]
    return np.stack([cubes[i] for i in range(A)] + [cubes[i] - cubes[j] for i, j in pairs])


def sim_moments(x, A, p, reps, seed):
    th = unpack(x, A)
    rng = np.random.default_rng(seed)
    mu = [mu_for(p[a], total_sd(th, a)) for a in range(A)]
    acc = []
    for _ in range(reps // 50):                                  # common random numbers: same seed every call
        y = draw(rng, 50, th, mu, range(A))
        acc.append(moments(series(y, A)))
    m = np.concatenate(acc, axis=-1)
    return m.mean(-1), m.std(-1)


def fit(model):
    cube = load(model)
    arms = CSVS[model][1]
    A = len(arms)
    obs = moments(series(np.stack([cube[a] for a in arms]), A))
    p = [float(cube[a].mean()) for a in arms]
    x0 = np.r_[2.5, 0.5, 1.0, 1.0, np.full(A, 0.7), np.full(A, 0.3)]
    _, sd = sim_moments(x0, A, p, FIT_REPS, SEED)
    sd = np.maximum(sd, 0.05 * np.abs(obs) + 1e-4)
    res = optimize.least_squares(lambda x: ((sim_moments(x, A, p, FIT_REPS, SEED)[0] - obs) / sd).ravel(), x0,
                                 diff_step=0.04, max_nfev=40)
    th = unpack(res.x, A)
    fitted, sd2 = sim_moments(res.x, A, p, 1000, SEED + 1)        # fresh draws: fit check
    z = (obs - fitted) / np.maximum(sd2, 1e-9)
    names = list(arms) + [f"{arms[i]}-{arms[j]}" for i in range(A) for j in range(i + 1, A)]
    check = {n: {k: dict(obs=float(obs[m, s]), fit=float(fitted[m, s]), z=float(z[m, s]))
                 for m, k in enumerate("TWE")} for s, n in enumerate(names)}
    return dict(arms=list(arms), rates={a: p[i] for i, a in enumerate(arms)}, su=float(th["su"]), sv=float(th["sv"]),
                stw=float(th["stw"]), rho=th["rho"], sta=[float(v) for v in th["sta"]],
                sva=[float(v) for v in th["sva"]], nfev=int(res.nfev), fit_max_abs_z=float(np.abs(z).max()),
                fit_rms_z=float(np.sqrt((z ** 2).mean())), check=check)


# ---------------------------------------------------------------- variants

def variant(th, name):
    th = dict(th, sta=np.array(th["sta"]), sva=np.array(th["sva"]))
    if name == "w4":                                              # 4x wording variance (main and x arm)
        th["sv"], th["sva"] = 2 * th["sv"], 2 * th["sva"]
    elif name == "w0":                                            # no wording x arm interaction (clip branch)
        th["sva"] = 0 * th["sva"]
    elif name == "wmax":                                          # every arm gets the largest fitted wording x arm SD
        th["sva"] = np.full_like(th["sva"], th["sva"].max())
    return th


SPARSE = dict(sparse_w="w", sparse_t="t")


# ---------------------------------------------------------------- cells

def pair_cell(job):
    """One contrast, one truth. -> coverage, rejection at 0.05, etc."""
    idx, model, th0, vname, a, b, pa, pb, label = job
    arms = CSVS[model][1]
    th = variant(th0, vname)
    sp = SPARSE.get(vname)
    ia, ib = arms.index(a), arms.index(b)
    mu = [marginal_mu(th, ia, pa, sp), marginal_mu(th, ib, pb, sp)]
    rng = np.random.default_rng([SEED, 1, idx])
    truth = pa - pb
    cov = rej = miss_lo = clip = zero = 0
    width = est_sum = 0.0
    for start in range(0, NSIM, 500):
        n = min(500, NSIM - start)
        y = draw(rng, n, th, mu, [ia, ib], sp)
        d = y[0] - y[1]
        g, se, df, keep = T2.se_df(d)
        q = stats.t.ppf(0.975, df)
        lo, hi = g - q * se, g + q * se
        cov += int(((lo <= truth) & (truth <= hi)).sum())
        miss_lo += int((lo > truth).sum())
        rej += int((T2.p_fixed(d) < 0.05).sum())
        clip += int((~keep).sum())
        zero += int((se == 0).sum())
        width += float((hi - lo).sum())
        est_sum += float(g.sum())
    return dict(model=model, variant=vname, contrast=f"{a}-{b}", d_label=label, rate_a=pa, rate_b=pb, truth=truth,
                coverage=cov / NSIM, reject05=rej / NSIM, miss_above=miss_lo / NSIM,
                miss_below=(NSIM - cov - miss_lo) / NSIM, clip_share=clip / NSIM, se_zero=zero,
                mean_width=width / NSIM, mean_est=est_sum / NSIM)


def holm_adj(P):
    """P [m, n] -> Holm-adjusted."""
    m = P.shape[0]
    order = np.argsort(P, axis=0, kind="stable")
    s = np.take_along_axis(P, order, 0) * np.arange(m, 0, -1)[:, None]
    s = np.minimum(np.maximum.accumulate(s, axis=0), 1.0)
    out = np.empty_like(P)
    np.put_along_axis(out, order, s, 0)
    return out


def holm_cell(job):
    """Joint draw of the 5 baseline arms; the 10 gaps with Holm."""
    idx, th0, vname, rates, label = job
    arms = CSVS["qwen"][1]
    th = variant(th0, vname)
    sp = SPARSE.get(vname)
    ids = [arms.index(a) for a in QWEN_BASES]
    mu = [marginal_mu(th, i, rates[a], sp) for i, a in zip(ids, QWEN_BASES)]
    pairs = [(QWEN_BASES.index(a), QWEN_BASES.index(b)) for a, b in PAIRS["qwen"]]
    truth = np.array([rates[QWEN_BASES[i]] - rates[QWEN_BASES[j]] for i, j in pairs])
    null = np.abs(truth) < 1e-12
    rng = np.random.default_rng([SEED, 2, idx])
    fwe = 0
    rej = np.zeros(10)
    raw = np.zeros(10)
    for start in range(0, NSIM_HOLM, 500):
        n = min(500, NSIM_HOLM - start)
        y = draw(rng, n, th, mu, ids, sp)
        P = np.stack([T2.p_fixed(y[i] - y[j]) for i, j in pairs])
        R = holm_adj(P) < 0.05
        rej += R.sum(1)
        raw += (P < 0.05).sum(1)
        if null.any():
            fwe += int(R[null].any(0).sum())
    names = [f"{a}-{b}" for a, b in PAIRS["qwen"]]
    return dict(variant=vname, label=label, n_true_nulls=int(null.sum()), rates=rates,
                truth=dict(zip(names, truth.tolist())), fwer=(fwe / NSIM_HOLM if null.any() else None),
                holm_reject=dict(zip(names, (rej / NSIM_HOLM).tolist())),
                unadjusted_reject=dict(zip(names, (raw / NSIM_HOLM).tolist())))


# ---------------------------------------------------------------- three-way (derived own - filler)

def draw3(rng, n, x, mu_o, mu_f):
    """-> d [n, T, W, F] = y_own - y_filler_f. x = |su sv stw sta_o sva_o sta_f sva_f sf stf swf| , logit(rho)."""
    su, sv, stw, sto, svo, stg, svg, sf, stf, swf = np.abs(x[:10])
    r = special.expit(x[10])
    nrm = rng.standard_normal
    base = su * nrm((n, T, 1)) + sv * nrm((n, 1, W)) + stw * nrm((n, T, W))
    z0 = nrm((n, T, W))
    thr = lambda eta: special.ndtri(special.expit(-eta))
    own = np.sqrt(r) * z0 + np.sqrt(1 - r) * nrm((n, T, W)) > thr(mu_o + base + sto * nrm((n, T, 1))
                                                                   + svo * nrm((n, 1, W)))
    common = base + stg * nrm((n, T, 1)) + svg * nrm((n, 1, W))   # filler-arm interactions shared by all fillers
    d = np.empty((n, T, W, F))
    for f in range(F):
        eta = mu_f + common + sf * nrm((n, 1, 1)) + stf * nrm((n, T, 1)) + swf * nrm((n, 1, W))
        d[..., f] = own * 1.0 - (np.sqrt(r) * z0 + np.sqrt(1 - r) * nrm((n, T, W)) > thr(eta))
    return d


def mus3(x, po, pf):
    su, sv, stw, sto, svo, stg, svg, sf, stf, swf = np.abs(x[:10])
    b = su ** 2 + sv ** 2 + stw ** 2
    return mu_for(po, np.sqrt(b + sto ** 2 + svo ** 2)), mu_for(pf, np.sqrt(b + stg ** 2 + svg ** 2 + sf ** 2
                                                                        + stf ** 2 + swf ** 2))


def mom3(x, po, pf, reps, seed):
    rng = np.random.default_rng(seed)
    mo, mf = mus3(x, po, pf)
    acc = []
    for _ in range(reps // 20):
        m, _ = T3.ms3(draw3(rng, 20, x, mo, mf))
        acc.append(np.stack([m[k] for k in T3.TERMS]))
    a = np.concatenate(acc, -1)
    return a.mean(-1), a.std(-1)


def fit3():
    J = json.loads((ROOT / DERIVED).read_text())["analysis"]
    obs = np.array([J["own_minus_filler"]["approve"]["mean_squares"][k] for k in T3.TERMS])
    po = J["by_arm"]["own"]["approve_rate"]
    pf = float(np.mean([J["by_arm"][f"filler_{i}"]["approve_rate"] for i in range(1, F + 1)]))
    x0 = np.r_[2.5, 0.5, 1.0, 0.7, 0.3, 0.7, 0.3, 0.2, 0.3, 0.1, 1.0]
    _, sd = mom3(x0, po, pf, 100, SEED)
    sd = np.maximum(sd, 0.05 * np.abs(obs) + 1e-4)
    res = optimize.least_squares(lambda x: (mom3(x, po, pf, 100, SEED)[0] - obs) / sd, x0, diff_step=0.05, max_nfev=30)
    fitted, sd2 = mom3(res.x, po, pf, 400, SEED + 1)
    z = (obs - fitted) / sd2
    return dict(x=res.x.tolist(), rate_own=po, rate_filler=pf, fit_max_abs_z=float(np.abs(z).max()),
                check={k: dict(obs=float(o), fit=float(f), z=float(v)) for k, o, f, v in zip(T3.TERMS, obs, fitted, z)})


def cell3(job):
    idx, x0, vname, po, pf, label = job
    x = np.array(x0)
    if vname == "w4":                     # 4x every wording variance: main, x arm, x filler
        x[[1, 4, 6, 9]] *= 2
    mo, mf = mus3(x, po, pf)
    rng = np.random.default_rng([SEED, 3, idx])
    truth = po - pf
    cov = rej = fb = 0
    for start in range(0, NSIM_3W, 100):
        n = min(100, NSIM_3W - start)
        d = draw3(rng, n, x, mo, mf)
        g, se, df, fall = T3.se_df3(d)
        q = stats.t.ppf(0.975, np.where(se > 0, df, 1))
        cov += int((np.abs(g - truth) <= q * se).sum())
        rej += int((T3.p3(d) < 0.05).sum())
        fb += int(fall.sum())
    return dict(variant=vname, d_label=label, rate_own=po, rate_filler=pf, truth=truth, coverage=cov / NSIM_3W,
                reject05=rej / NSIM_3W, fallback_share=fb / NSIM_3W)


# ---------------------------------------------------------------- main

def atomic(path, text):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def jobs_pairs(fits):
    jobs = []

    def add(model, v, a, b, pa, pb, label):
        jobs.append((len(jobs), model, {k: fits[model][k] for k in ("su", "sv", "stw", "rho", "sta", "sva")}, v, a, b,
                     pa, pb, label))

    for model in ("qwen", "llama"):
        r = fits[model]["rates"]
        for v in ("fitted", "w4", "w0", "wmax", "sparse_w", "sparse_t"):
            for a, b in PAIRS[model]:
                for dl, d in (("0", 0.0), ("0.02", 0.02), ("0.05", 0.05), ("0.10", 0.10)):
                    if r[b] + d < 0.999:
                        add(model, v, a, b, r[b] + d, r[b], dl)
                add(model, v, a, b, r[a], r[b], "observed")
    for v in ("fitted", "w4"):                                    # near ceiling, Llama components
        for a, b in PAIRS["llama"]:
            for pb, d in ((0.87, 0.10), (0.90, 0.0), (0.90, 0.02), (0.90, 0.05), (0.95, 0.0), (0.95, 0.02),
                          (0.97, 0.0)):
                add("llama", v, a, b, pb + d, pb, f"ceiling {pb:.2f}+{d:.2f}")
    return jobs


def jobs_holm(fit_q):
    th = {k: fit_q[k] for k in ("su", "sv", "stw", "rho", "sta", "sva")}
    obs = {a: fit_q["rates"][a] for a in QWEN_BASES}
    base = float(np.mean(list(obs.values())))
    scen = [("global null", {a: base for a in QWEN_BASES}), ("observed rates", obs)]
    for d in (0.02, 0.05, 0.10):                                  # one arm shifted: 4 non-null, 6 true nulls
        scen.append((f"filler -{d:.2f}, others equal", dict({a: base for a in QWEN_BASES}, filler=base - d)))
    jobs = []
    for v in ("fitted", "w4", "w0", "wmax", "sparse_w", "sparse_t"):
        for label, rates in scen:
            jobs.append((len(jobs), th, v, rates, label))
    return jobs


def summarise(rows):
    out = {}
    for r in rows:
        key = (r["model"], "near_ceiling" if r["d_label"].startswith("ceiling") else "observed_base", r["variant"])
        out.setdefault(key, []).append(r)
    res = []
    for (model, region, v), rs in sorted(out.items()):
        c = np.array([r["coverage"] for r in rs])
        nul = [r["reject05"] for r in rs if abs(r["truth"]) < 1e-12]
        pw = {dl: float(np.mean([r["reject05"] for r in rs if r["d_label"] == dl]))
              for dl in ("0.02", "0.05", "0.10", "observed") if any(r["d_label"] == dl for r in rs)}
        worst = rs[int(c.argmin())]
        res.append(dict(model=model, region=region, variant=v, n_cells=len(rs), min=float(c.min()),
                        median=float(np.median(c)), max=float(c.max()), n_below_bar=int((c < BAR).sum()),
                        worst=f"{worst['contrast']} {worst['d_label']}", type1_max=float(max(nul)) if nul else None,
                        type1_mean=float(np.mean(nul)) if nul else None, power_mean=pw))
    return res


def text(J):
    L = ["Coverage of the calibrated 95% CI on 0/1 outcomes (scripts/sim_rate_ci_coverage.py)",
         f"T={T} tasks x W={W} wordings; {NSIM} sims per two-way cell (MC SE at 0.95: {np.sqrt(.95*.05/NSIM):.4f}), "
         f"{NSIM_HOLM} per Holm cell, {NSIM_3W} per three-way cell; seed {SEED}; bar {BAR}", "", "Fitted components (logit)"]
    for m, f in J["fits"].items():
        L.append(f"  {m}: su {f['su']:.3f} sv {f['sv']:.3f} stw {f['stw']:.3f} rho {f['rho']:.3f}")
        for a, st, sv in zip(f["arms"], f["sta"], f["sva"]):
            L.append(f"      {a:7s} rate {f['rates'][a]:.4f}  task x arm sd {st:.3f}  wording x arm sd {sv:.3f}")
        L.append(f"      fit check (obs - fitted)/sampling SD: rms {f['fit_rms_z']:.2f}, max {f['fit_max_abs_z']:.2f}")
    f3 = J["fit3"]
    L.append(f"  three-way (derived own - filler): max |z| {f3['fit_max_abs_z']:.2f}")
    L += ["", "Two-way contrasts: coverage by model / region / variant",
          "model  region         variant   cells  min    median max    <0.94  type1 mean/max   power .02/.05/.10/obs  worst"]
    for s in J["summary"]:
        t1 = f"{s['type1_mean']:.3f}/{s['type1_max']:.3f}" if s["type1_max"] is not None else "-"
        pw = "/".join(f"{s['power_mean'][k]:.2f}" if k in s["power_mean"] else "-"
                      for k in ("0.02", "0.05", "0.10", "observed"))
        L.append(f"{s['model']:6s} {s['region']:14s} {s['variant']:9s} {s['n_cells']:4d}  {s['min']:.3f}  "
                 f"{s['median']:.3f}  {s['max']:.3f}  {s['n_below_bar']:3d}    {t1:14s}   {pw:22s} {s['worst']}")
    L += ["", "Holm over the 10 E4f gaps (FWER among true nulls; power = mean Holm rejection over non-null gaps)"]
    for h in J["holm"]:
        nn = [h["holm_reject"][k] for k, v in h["truth"].items() if abs(v) > 1e-12]
        fw = f"{h['fwer']:.4f}" if h["fwer"] is not None else "-     "
        pw = f"mean {np.mean(nn):.3f} min {min(nn):.3f} max {max(nn):.3f}" if nn else "-"
        L.append(f"  {h['variant']:9s} {h['label']:28s} nulls {h['n_true_nulls']:2d}  FWER {fw}  power {pw}")
    o = [h for h in J["holm"] if h["variant"] == "fitted" and h["label"] == "observed rates"][0]
    L += ["", "Fitted, observed rates: per gap (truth, Holm rejection, unadjusted rejection)"]
    for k in o["truth"]:
        L.append(f"  {k:15s} {o['truth'][k]:+.4f}  holm {o['holm_reject'][k]:.3f}  raw {o['unadjusted_reject'][k]:.3f}")
    L += ["", "Fitted, per contrast: coverage at d = 0 / 0.02 / 0.05 / 0.10 / observed"]
    for m in ("qwen", "llama"):
        for a, b in PAIRS[m]:
            rs = {r["d_label"]: r for r in J["cells"] if r["model"] == m and r["variant"] == "fitted"
                  and r["contrast"] == f"{a}-{b}"}
            L.append(f"  {m:5s} {a+'-'+b:15s} " + " ".join(
                f"{rs[k]['coverage']:.3f}" if k in rs else "  -  " for k in ("0", "0.02", "0.05", "0.10", "observed")))
    L += ["", "Three-way derived own - filler (8 fillers)"]
    for r in J["three_way"]:
        L.append(f"  {r['variant']:7s} {r['d_label']:14s} truth {r['truth']:+.3f}  coverage {r['coverage']:.3f}  "
                 f"reject {r['reject05']:.3f}  fallback {r['fallback_share']:.3f}")
    L += ["", f"runtime {J['seconds']:.0f} s"]
    return "\n".join(L) + "\n"


def main():
    t0 = time.time()
    with get_context("fork").Pool(WORKERS) as pool:
        a, b, c = pool.apply_async(fit, ("qwen",)), pool.apply_async(fit, ("llama",)), None
        fits = dict(qwen=a.get(), llama=b.get())
        print("fits done", time.time() - t0, flush=True)
        f3 = fit3()
        print("fit3 done", time.time() - t0, flush=True)
        cells = pool.map(pair_cell, jobs_pairs(fits), chunksize=1)
        print("pairs done", len(cells), time.time() - t0, flush=True)
        holm = pool.map(holm_cell, jobs_holm(fits["qwen"]), chunksize=1)
        print("holm done", time.time() - t0, flush=True)
        po, pf = f3["rate_own"], f3["rate_filler"]
        j3 = []
        for v in ("fitted", "w4"):
            for label, x, y in (("0", pf, pf), ("0.02", pf + 0.02, pf), ("0.05", pf + 0.05, pf),
                                ("observed", po, pf), ("ceiling 0.95", 0.95, 0.95)):
                j3.append((len(j3), f3["x"], v, x, y, label))
        three = pool.map(cell3, j3, chunksize=1)
    sha = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
           for p in (CSVS["qwen"][0], CSVS["llama"][0], DERIVED, "scripts/tci_fixed.py", "scripts/tci_3way.py",
                     "scripts/sim_rate_ci_coverage.py")}
    J = dict(meta=dict(T=T, W=W, F=F, seed=SEED, nsim=NSIM, nsim_holm=NSIM_HOLM, nsim_3way=NSIM_3W, bar=BAR,
                       sha256=sha), fits=fits, fit3=f3, summary=summarise(cells), cells=cells, holm=holm,
             three_way=three, seconds=time.time() - t0)
    atomic(ROOT / "results/sim_rate_ci_coverage.json", json.dumps(J, indent=1))
    atomic(ROOT / "results/sim_rate_ci_coverage.txt", text(J))
    print(text(J))


if __name__ == "__main__":
    main()
