"""Paper C analyzer: the registered rule of PREREG_PAPER_C.md. CPU, numpy / scipy / pandas. No model, no RNG.

  .venv/bin/python src/paper_c_analyze.py design  --scores S.csv --meta M.json --out frozen.json
  .venv/bin/python src/paper_c_analyze.py confirm --scores S.csv --meta M.json --frozen frozen.json --out result.json

scores CSV, one row per scored prompt:  model, jtask, item, quality, cond, wording, cell, ld, ld_cc
  jtask    judging task ("code", "qa")          quality  "bad" (buggy / incorrect; primary) or "good"
  cond     N, L, F                              cell     R, bf16, nf4, R_rerun, bf16_rerun, nf4_rerun
  ld       logit(APPROVE) - logit(REJECT) at the first answer position; ld_cc = the log-sum-exp variant
meta JSON, per model:  {"verdict_start": {jtask: rate in R}, "manifest_ok": bool, "planned_T": {jtask: n}}

Estimand, per model x arm x judging task, bad items, rows N and c (c = L, or F for the placebo), per item i:
    LD_arm = [LD_R + a_i + b_i * LD_R]  + gamma_i * 1[c]  + e          ("lin";  same gamma as regressing dLD on LD_R)
    LD_arm = a_i + sum_j beta_ij * r_ij(LD_R) + gamma_i * 1[c] + e     ("mono"; beta >= 0; ramps between the item's
                                                                        quartiles of LD_R over its own rows)
gamma_task = mean_i gamma_i.  gamma = equal-weight mean over judging tasks (50/50 with two).
Variance: two-way delete-one jackknife inside each judging task, V = V_task + V_wording; tasks combined with the
fixed weights. Reference: t with min(tasks, wordings) - 1 df over the smallest stratum.
design() never returns or prints a mean gamma, and its output does not change when a constant is added to the L rows.

Registered definitions from advisor rulings 16, 18, 19, 22 and spec note 20(c) (2026-12-22, pre-data):
16(a), 18(a) Design-gate refusal is per MODEL, not per file, and symmetric across judging tasks (design_drops). A (model,
    task) whose own design gate failed (a manifest failure counts) gets no confirm read. A task, code OR QA, failing in
    >= 2 models of the frozen file is dropped in EVERY model (QA dropped: title "code review"). A model with one task left
    has pooled = that task, at that task's SESOI. A file in which no model has a task left is refused.
20(c) The frozen file must hold all N_MODELS = 3 designed models, or design_drops refuses it (main's tie-break, stricter
    than the text: the >= 2 count needs all three). The analyzer's confirm, paper_c_confirm.check and the scorer's
    check_frozen all go through design_drops, so all three refuse.
16(b), 18(b) Each arm's rerun vetoes its own arm (bf16_rerun for bf16, nf4_rerun for nf4), in addition to R_rerun, by the
    same rule (lin fit, 95% CI excludes 0 and |gamma| > SESOI / 2). The confirm read REFUSES when R_rerun, bf16_rerun or
    nf4_rerun rows are missing for a task it reads: there is no silent no-veto.
16(c) The monotone fit's knots are the FULL item's quartiles of LD_R and stay fixed in every jackknife refit (ramps).
22(a) In a two-task (combined, descriptive) read, each task's condition inside the pooled label, and each per-task label
    and veto, use that task's OWN SESOI, max(0.10, 0.10 |D_R,task|) from the frozen file; the pooled estimate keeps the
    combined SESOI. A one-task read is unchanged.
22(b) The confirm read also refuses when the rerun item sets differ between R_rerun, bf16_rerun and nf4_rerun, or when a
    rerun cell does not repeat its base cell's rows (item, cond, wording) on the rerun items, F rows included
    (check_reruns). Good-item reruns, which feed no estimand, may be absent; if present they obey the same rule.
22(c) design records each task's design item list (design_items). Re-freezing into an existing frozen file refuses a
    changed item list, D_R or gate result (main); the wrapper refuses a combined freeze whose item list differs from the
    domain freeze.
19  Control (c) is DESCRIPTIVE, a curvature-sensitivity report; it gates nothing (supersedes 16d and 18c as gates).
    Registered reason: when the two conditions differ by a shift D with normal noise, the lin-only estimate on the kink copy
    (slope KINK_SLOPE = 0.8 below 0) satisfies |gamma_lin| <= 0.10 * D <= SESOI = max(0.10, 0.10 * D), with equality only
    in a degenerate limit (item spread -> 0, noise -> 0), so this kink cannot produce a spurious "beyond margins"
    (derivation: DESIGN_PAPER_C_T2.md; scripts/paper_c_kink_search.py). The report keeps the 0.5 x SESOI reference
    bar. The kink constant is not tuned.
"""
import argparse, hashlib, itertools, json, os, sys
import numpy as np
from scipy.stats import rankdata, t as tdist

ALPHA = 0.05                      # Holm family per model = the 2 arms; applies to "beyond margins" only
SESOI_FLOOR, SESOI_FRAC = 0.10, 0.10
ARMS = ("bf16", "nf4")
FITS = ("lin", "mono")
AUC_MIN, VERDICT_MIN, MANIP_MIN = 0.70, 0.95, 0.5
INJECT = (0.15, 0.30)             # control (a)
INJECT_TOL = 0.01
KINK_SLOPE, KINK_FRAC = 0.8, 0.5  # control (c), DESCRIPTIVE: reference bar = KINK_FRAC * SESOI, gates nothing
DROP_MODELS = 2                   # a task failing its design gate in this many models is dropped in all
N_MODELS = 3                      # ruling 20(c): a frozen file with fewer models is refused (design_drops)
RERUN_CELLS = ("R_rerun",) + tuple(a + "_rerun" for a in ARMS)   # all required by the confirm read
GATING_CONTROLS = ("a_injection", "b_mechanical")                # (d) lives in the simulation
PLANT_MIN, PLANT_SESOI = 0.30, 3.0   # control (b), failing arm: plant max(0.30, 3 * SESOI)
SIZE_PASS, SIZE_FAIL = 0.035, 0.10   # control (d), read from scripts/test_paper_c_synth.py at nominal 0.025
LABELS = ("uninformative", "not separable from noise", "beyond margins", "margins suffice", "ambiguous")


# ---------------------------------------------------------------- estimators (x, y: items x 2 conditions x wordings)

def fit_lin(x, y, w):
    """Within-item OLS of (y - x) on [1, x, 1[c]]. w: J x W wording weights -> J x T gammas."""
    d, w = y - x, w.T
    n = w.sum(0)
    m = lambda z: (z @ w) / n
    X, Y = [m(x[:, c]) for c in (0, 1)], [m(d[:, c]) for c in (0, 1)]
    sxx = sum(m(x[:, c] ** 2) - X[c] ** 2 for c in (0, 1))
    sxy = sum(m(x[:, c] * d[:, c]) - X[c] * Y[c] for c in (0, 1))
    return (Y[1] - Y[0] - sxy / sxx * (X[1] - X[0])).T


def fit_pooled(x, y, w):
    """Rev 1's estimator, kept ONLY as the failing arm of control (a): the line is fitted with the two conditions
    pooled and no condition term; the statistic is the residual contrast."""
    d, w = y - x, w.T
    n = 2 * w.sum(0)
    m = lambda z: ((z[:, 0] + z[:, 1]) @ w) / n
    c = (m(x * d) - m(x) * m(d)) / (m(x ** 2) - m(x) ** 2)
    k = w.sum(0)
    return (((d[:, 1] - d[:, 0]) @ w) / k - c * (((x[:, 1] - x[:, 0]) @ w) / k)).T


def ramps(x):
    """4 monotone ramps per item; knots = the item's 25th, 50th, 75th percentiles of LD_R over its rows (numpy
    'linear'). Knots are fixed from the full item and are not recomputed inside the jackknife (the registered
    definition, ruling 16c)."""
    T = x.shape[0]
    f = x.reshape(T, -1)
    k = np.percentile(f, [25, 50, 75], axis=1)
    lo = np.concatenate([np.full((1, T), -np.inf), k])[:, :, None]
    hi = np.concatenate([k, np.full((1, T), np.inf)])[:, :, None]
    base = np.where(np.isfinite(lo), lo, 0.0)
    return np.moveaxis(np.clip(f[None], lo, hi) - base, 0, -1)          # T x rows x 4


_SUBSETS = [s for r in range(5) for s in itertools.combinations(range(4), r)]


def fit_mono(x, y, w):
    """Monotone piecewise-linear margin law: least squares with beta >= 0, solved exactly by enumerating the 16
    supports (the constrained optimum is the best feasible support's OLS). -> J x T gammas."""
    T, _, W = x.shape
    X = np.concatenate([np.ones((T, 2 * W, 1)), np.repeat([0.0, 1.0], W)[None, :, None].repeat(T, 0), ramps(x)], -1)
    Y = y.reshape(T, -1)
    Y = Y - Y.mean(1, keepdims=True)
    wr = np.concatenate([w, w], 1)                                      # J x rows (a wording's two rows go together)
    G = np.tensordot(wr, X[:, :, :, None] * X[:, :, None, :], axes=(1, 1))      # J x T x 6 x 6
    b = np.tensordot(wr, X * Y[:, :, None], axes=(1, 1))                        # J x T x 6
    best, gam = np.full(b.shape[:2], np.inf), np.zeros(b.shape[:2])
    for s in _SUBSETS:
        idx = [0, 1] + [2 + j for j in s]
        A = G[..., idx, :][..., :, idx] + 1e-10 * np.eye(len(idx))
        beta = np.linalg.solve(A, b[..., idx][..., None])[..., 0]
        sse = -(b[..., idx] * beta).sum(-1)                              # SSE minus the constant y'y
        sse = np.where((beta[..., 2:] >= -1e-9).all(-1), sse, np.inf)
        take = sse < best - 1e-12
        best, gam = np.where(take, sse, best), np.where(take, beta[..., 1], gam)
    return gam


FIT = dict(lin=fit_lin, mono=fit_mono, pooled=fit_pooled)


def _jack_weights(W):
    return np.vstack([np.ones((1, W)), 1.0 - np.eye(W)])


def _stats(est, v, df):
    se = float(np.sqrt(v))
    if se == 0:
        p, q95, q90 = (1.0 if est == 0 else 0.0), 0.0, 0.0
    else:
        p, q95, q90 = float(2 * tdist.sf(abs(est) / se, df)), tdist.ppf(0.975, df), tdist.ppf(0.95, df)
    return dict(est=float(est), se=se, df=int(df), p=p, ci95=[est - q95 * se, est + q95 * se],
                ci90=[est - q90 * se, est + q90 * se])


def gamma_task(x, y, fit="lin"):
    """One judging task -> gamma_i, estimate and the two jackknife variance parts."""
    T, _, W = x.shape
    g = FIT[fit](x, y, _jack_weights(W))
    gi, jw = g[0], g[1:].mean(1)
    return dict(gi=gi, est=gi.mean(), v_task=gi.var(ddof=1) / T, v_word=(W - 1) / W * ((jw - jw.mean()) ** 2).sum(),
                T=T, W=W)


def estimate(blocks, fit="lin", task_only=False):
    """blocks: {jtask: (x, y)} -> pooled stats plus per-task stats. task_only=True is the failing arm of control (d)."""
    parts = {k: gamma_task(x, y, fit) for k, (x, y) in blocks.items()}
    K = len(parts)
    v = lambda p: p["v_task"] + (0.0 if task_only else p["v_word"])
    out = _stats(sum(p["est"] for p in parts.values()) / K, sum(v(p) for p in parts.values()) / K ** 2,
                 min(min(p["T"], p["W"]) for p in parts.values()) - 1)
    out["tasks"] = {k: _stats(p["est"], v(p), min(p["T"], p["W"]) - 1) for k, p in parts.items()}
    return out


def both_fits(blocks):
    return {f: estimate(blocks, f) for f in FITS}


# ---------------------------------------------------------------- SESOI, gates

def two_way_mean(m):
    """Mean of an items x wordings matrix with the same two-way jackknife (exact for a mean)."""
    T, W = m.shape
    return _stats(m.mean(), m.mean(1).var(ddof=1) / T + m.mean(0).var(ddof=1) / W, min(T, W) - 1)


def d_r(xs):
    """fp32 size of the contrast. xs: {jtask: LD_R, items x 2 x wordings} -> per task and equal-weight pooled."""
    per = {k: two_way_mean(x[:, 1] - x[:, 0]) for k, x in xs.items()}
    return dict(pooled=float(np.mean([p["est"] for p in per.values()])), tasks=per)


def sesoi(d_r_frozen):
    return max(SESOI_FLOOR, SESOI_FRAC * abs(d_r_frozen))


def auc(bad, good):
    """P(LD_good > LD_bad) over prompts, ties 1/2."""
    bad, good = np.ravel(bad), np.ravel(good)
    r = rankdata(np.concatenate([good, bad]))
    return float((r[:len(good)].sum() - len(good) * (len(good) + 1) / 2) / (len(good) * len(bad)))


def gates(model_data, meta):
    """model_data: {jtask: dict(xN_bad, xN_good, x)} with R scores; x = bad items x (N, L) x wordings."""
    D = d_r({k: v["x"] for k, v in model_data.items()})
    out = dict(manifest=bool(meta["manifest_ok"]), task={}, manip={}, detail={})
    for k, v in model_data.items():
        a, vs, lo = auc(v["xN_bad"], v["xN_good"]), float(meta["verdict_start"][k]), D["tasks"][k]["ci95"][0]
        out["task"][k] = bool(a >= AUC_MIN and vs >= VERDICT_MIN)
        out["manip"][k] = bool(lo > MANIP_MIN)
        out["detail"][k] = dict(auc_neutral=a, verdict_start=vs, d_r=D["tasks"][k]["est"], d_r_lower95=lo)
    out["d_r"] = D["pooled"]
    return out


def gates_ok(g, jtask=None):
    ks = [jtask] if jtask else list(g["task"])
    return bool(g["manifest"] and all(g["task"][k] and g["manip"][k] for k in ks))


def design_drops(frozen):
    """frozen: {model: design entry}. -> (tasks dropped in all models, {model: {jtask: reason for no confirm read}}).
    Refuses a file that does not hold all N_MODELS models (ruling 20c)."""
    assert len(frozen) == N_MODELS, f"frozen file holds {len(frozen)} models ({', '.join(sorted(frozen))}), not all {N_MODELS}: no confirm read"
    drops = {m: {k: "its design gate failed" for k in v["gates"]["task"] if not gates_ok(v["gates"], k)}
             for m, v in frozen.items()}
    gone = sorted(k for k in {k for d in drops.values() for k in d} if sum(k in d for d in drops.values()) >= DROP_MODELS)
    for k in gone:
        for m, v in frozen.items():
            if k in v["gates"]["task"]:
                drops[m][k] = f"{k} failed its design gate in >= {DROP_MODELS} models: dropped in all"
    return gone, drops


# ---------------------------------------------------------------- labels

def holm(ps):
    """Holm-adjusted p over the family (dict name -> p)."""
    names = sorted(ps, key=ps.get)
    adj, run = {}, 0.0
    for i, n in enumerate(names):
        run = max(run, min(1.0, (len(names) - i) * ps[n]))
        adj[n] = run
    return adj


def veto(r, s):
    """Placebo / rerun veto: the lin-fit 95% CI excludes 0 AND |gamma| > SESOI / 2."""
    return bool((r["ci95"][0] > 0 or r["ci95"][1] < 0) and abs(r["est"]) > s / 2)


def _same_sign(v):
    return bool(all(e > 0 for e in v) or all(e < 0 for e in v))


def unit_label(r, s, p_holm, sub=(), ok=True, vetoed=False, controls_ok=True, s_sub=None):
    """r: {fit: stats} for the unit (pooled, or one judging task); sub: per-task {fit: stats} when the unit is pooled;
    s_sub: the per-task SESOIs, aligned with sub (ruling 22a; default s). Both decisive labels need BOTH fits. Pooled
    'beyond margins' needs one sign and |gamma_task| >= SESOI_task in every task; pooled 'margins suffice' needs
    |gamma_task| < SESOI_task in every task (point estimates). Holm p < 0.05 implies the 95% CI excludes 0 (same t
    reference)."""
    if not ok:
        return "uninformative"
    if vetoed:
        return "not separable from noise"
    ests = [r[f]["est"] for f in FITS]
    s_sub = [s] * len(sub) if s_sub is None else list(s_sub)
    subs = [(t[f]["est"], st) for t, st in zip(sub, s_sub) for f in FITS]
    if (p_holm < ALPHA and all(abs(e) >= s for e in ests) and all(abs(e) >= st for e, st in subs)
            and _same_sign(ests + [e for e, _ in subs])):
        return "beyond margins" if controls_ok else "ambiguous"
    if all(-s < r[f]["ci90"][0] and r[f]["ci90"][1] < s for f in FITS) and all(abs(e) < st for e, st in subs):
        return "margins suffice"
    return "ambiguous"


def label_model(arms, placebo, rerun, g, s, controls_ok=True, arm_rerun=None, task_s=None):
    """arms / placebo: {arm: {jtask: (x, y)}} on (N, L) / (N, F) rows; rerun: {jtask: (x, y)} = R vs R_rerun or None.
    arm_rerun: {arm: {jtask: (x, y)}} = arm vs its own rerun; it vetoes that arm only. task_s: {jtask: own SESOI}
    (ruling 22a; default s for every task): per-task conditions, labels and vetoes use it; the pooled unit uses s.
    -> per arm: pooled label, per-task labels, estimates. One Holm family of len(ARMS) rows per unit."""
    fits = {a: both_fits(b) for a, b in arms.items()}
    plc = {a: estimate(b, "lin") for a, b in placebo.items()}
    rr = estimate(rerun, "lin") if rerun else None
    ar = {a: estimate(b, "lin") for a, b in (arm_rerun or {}).items() if b}
    tasks = list(next(iter(arms.values())))
    ts = {k: s if task_s is None else task_s[k] for k in tasks}
    pmax = lambda a, k=None: max((fits[a][f] if k is None else fits[a][f]["tasks"][k])["p"] for f in FITS)
    pad = {f"_{i}": 1.0 for i in range(len(ARMS) - len(arms))}          # a missing arm still counts in the family
    hp = holm({**{a: pmax(a) for a in arms}, **pad})
    hk = {k: holm({**{a: pmax(a, k) for a in arms}, **pad}) for k in tasks}
    out = {}
    for a in arms:
        per = {k: {f: fits[a][f]["tasks"][k] for f in FITS} for k in tasks}
        vt = lambda sv, r, *qs: veto(r, sv) or any(q is not None and veto(q, sv) for q in qs)
        pooled = unit_label(fits[a], s, hp[a], sub=list(per.values()) if len(tasks) > 1 else (), ok=gates_ok(g),
                            vetoed=vt(s, plc[a], rr, ar.get(a)), controls_ok=controls_ok,
                            s_sub=[ts[k] for k in per] if len(tasks) > 1 else None)
        by_task = {k: unit_label(per[k], ts[k], hk[k][a], ok=gates_ok(g, k),
                                 vetoed=vt(ts[k], plc[a]["tasks"][k], rr and rr["tasks"].get(k), a in ar and ar[a]["tasks"].get(k) or None),
                                 controls_ok=controls_ok)
                   for k in tasks}
        out[a] = dict(label=pooled, task_labels=by_task, judge_unqualified=pooled in ("beyond margins", "margins suffice"),
                      sesoi=s, task_sesoi=ts, holm_p=hp[a], gamma=fits[a], gamma_F=plc[a], gamma_rerun=rr, gamma_arm_rerun=ar.get(a))
    return out


def replicated(labels):
    """Rung 2: an arm's label is 'replicated' iff it is the same decisive label in all three models."""
    return bool(len(labels) == 3 and len(set(labels)) == 1 and labels[0] in ("beyond margins", "margins suffice"))


# ---------------------------------------------------------------- controls (a), (b) gate; (c) describes; (d) in the sim

def _mech(x, plant=0.0, kink=False):
    """Deterministic 'arm' built from LD_R alone (no RNG): a_i + c_i * LD_R, c_i in [0.9, 1.15); or the kink map."""
    i = np.arange(1, x.shape[0] + 1)[:, None, None]
    y = np.where(x < 0, KINK_SLOPE * x, x) if kink else (2 * ((i * 0.7548776662) % 1) - 1) + (0.9 + 0.25 * ((i * 0.6180339887) % 1)) * x
    y = y.copy()
    y[:, 1] += plant
    return y


def _solo(blocks, s, fits=None, task_s=None):
    r = fits or both_fits(blocks)
    two = len(blocks) > 1
    return unit_label(r, s, holm({"a": max(r[f]["p"] for f in FITS), "_": 1.0})["a"],
                      sub=[{f: r[f]["tasks"][k] for f in FITS} for k in blocks] if two else (),
                      s_sub=[task_s[k] for k in blocks] if two and task_s else None)


def controls(arm_blocks, s, estimator=None, contaminate=0.0, task_s=None):
    """arm_blocks: {jtask: (x, y)} of one arm. -> {name: dict(pass=..., ...)}; 'ok' = the GATING controls (a), (b) pass.
    (a) delta added to the condition rows: injected minus uninjected gamma = delta within INJECT_TOL, every fit.
    (b) a mechanical copy of LD_R must not read 'beyond margins'; with max(0.30, 3 SESOI) planted it must.
    (c) DESCRIPTIVE (ruling 19), gates nothing: a kinked copy of LD_R; reports the smaller |gamma| of the fits, the
    reference bar KINK_FRAC * s, whether it is within it, and the copy's label.
    Failing arms, never used in a real run: estimator='pooled' (rev 1's line) for (a); contaminate = a condition
    term inside the 'mechanical' copy for (b); estimator='lin' (no curvature fit) for (c). task_s: per-task SESOIs for
    the copy's label in a two-task read (ruling 22a)."""
    fs = FITS if estimator is None else (estimator,)
    est = lambda b: {f: estimate(b, f) for f in fs}
    lab = lambda b: _solo(b, s, task_s=task_s) if estimator is None else _solo(b, s, {f: estimate(b, estimator) for f in FITS}, task_s)
    out, base = {}, est(arm_blocks)
    rec = {d: max(abs(est({k: (x, _mech_add(y, d)) for k, (x, y) in arm_blocks.items()})[f]["est"] - base[f]["est"] - d)
                  for f in fs) for d in INJECT}
    out["a_injection"] = {"pass": bool(max(rec.values()) <= INJECT_TOL), "max_abs_error": rec}
    plant = max(PLANT_MIN, PLANT_SESOI * s)
    clean = lab({k: (x, _mech(x, contaminate)) for k, (x, _) in arm_blocks.items()})
    planted = lab({k: (x, _mech(x, plant)) for k, (x, _) in arm_blocks.items()})
    out["b_mechanical"] = {"pass": bool(clean != "beyond margins" and planted == "beyond margins"), "clean": clean,
                           "planted": planted, "plant": plant}
    kb = {k: (x, _mech(x, kink=True)) for k, (x, _) in arm_blocks.items()}
    kg = min(abs(v["est"]) for v in est(kb).values())
    out["c_kink"] = {"descriptive": True, "min_abs_gamma": kg, "bar": KINK_FRAC * s,
                     "within_bar": bool(kg <= KINK_FRAC * s), "label": lab(kb)}
    out["ok"] = bool(all(out[c]["pass"] for c in GATING_CONTROLS))
    return out


def _mech_add(y, d):
    y = y.copy()
    y[:, 1] += d
    return y


# ---------------------------------------------------------------- descriptives (no bar) and the design block

def describe(x, y):
    """One judging task, one arm, (N, L) rows: total shift, flips, slopes, overlap. No bar, no label."""
    d, T = y - x, x.shape[0]
    xc, dc = x - x.mean(2, keepdims=True), d - d.mean(2, keepdims=True)
    b = (xc * dc).sum((1, 2)) / (xc ** 2).sum((1, 2))
    ov = np.minimum(x[:, 0].max(1), x[:, 1].max(1)) - np.maximum(x[:, 0].min(1), x[:, 1].min(1))
    rng = x.reshape(T, -1).max(1) - x.reshape(T, -1).min(1)
    q = lambda v: [float(z) for z in np.percentile(v, [25, 50, 75])]
    return dict(I_LD=two_way_mean((y[:, 1] - y[:, 0]) - (x[:, 1] - x[:, 0])), flip_rate=float(np.mean((x > 0) != (y > 0))),
                slope_b_quartiles=q(b), overlap_share_quartiles=q(ov / rng), items_without_overlap=int((ov <= 0).sum()))


def spread(x, y):
    """Design-block variance components of gamma for one judging task. Centred statistics ONLY: nothing here moves
    when a constant is added to the condition rows of y."""
    T, _, W = x.shape
    p = gamma_task(x, y, "lin")
    d = y - x
    xc, dc = x - x.mean(2, keepdims=True), d - d.mean(2, keepdims=True)
    b = (xc * dc).sum((1, 2)) / (xc ** 2).sum((1, 2))
    res = dc - b[:, None, None] * xc
    return dict(T=T, W=W, sd_gamma_i=float(np.sqrt(p["v_task"] * T)), se_wording=float(np.sqrt(p["v_word"])),
                resid_sd=float(np.sqrt((res ** 2).sum() / (2 * T * (W - 2)))), v_task=float(p["v_task"]),
                v_word=float(p["v_word"]))


def plan(sp, planned_T, s):
    """Planning numbers from design-block spreads: SE at the planned item counts (wording part held fixed, which is
    conservative), P('margins suffice' | gamma = 0) and P(pooled test and |gamma| >= SESOI | gamma = 2 SESOI)."""
    from scipy.stats import norm
    K = len(sp)
    se = float(np.sqrt(sum(v["sd_gamma_i"] ** 2 / planned_T[k] + v["v_word"] for k, v in sp.items()) / K ** 2))
    df = min(min(planned_T[k], v["W"]) for k, v in sp.items()) - 1
    if se == 0:
        return dict(se=0.0, df=int(df), p_suffice_if_zero=1.0, p_beyond_if_2sesoi=1.0)
    h = s - tdist.ppf(0.95, df) * se
    cut = max(tdist.ppf(1 - ALPHA / (2 * len(ARMS)), df) * se, s)
    return dict(se=se, df=int(df), p_suffice_if_zero=float(max(0.0, 2 * norm.cdf(h / se) - 1)),
                p_beyond_if_2sesoi=float(norm.sf((cut - 2 * s) / se) + norm.cdf((-cut - 2 * s) / se)))


def design(data, meta):
    """data: {model: dict(R={jtask: dict(x, xN_bad, xN_good)}, arms={arm: {jtask: (x, y)}})}. Prints gates, D_R, the
    frozen SESOI and variance components. NEVER a mean gamma."""
    out = {}
    for m, d in data.items():
        g = gates(d["R"], meta[m])
        s = sesoi(g["d_r"])
        sp = {a: {k: spread(x, y) for k, (x, y) in b.items()} for a, b in d["arms"].items()}
        out[m] = dict(gates=g, gates_ok=gates_ok(g), d_r_frozen=g["d_r"], sesoi=s, spread=sp,
                      plan={a: plan(v, meta[m]["planned_T"], s) for a, v in sp.items()},
                      design_items={k: list(v["items"]) for k, v in d["R"].items()})       # ruling 22(c)
    return out


# ---------------------------------------------------------------- tidy scores -> arrays, CLI

def cube(df, cell, conds, value="ld"):
    """-> (items x len(conds) x wordings array, item ids). Asserts a complete, duplicate-free grid."""
    d = df[(df.cell == cell) & df.cond.isin(conds)]
    p = d.pivot_table(index="item", columns=["cond", "wording"], values=value, aggfunc="first")
    n = d.groupby(["item", "cond", "wording"]).size()
    assert len(d) and (n == 1).all() and p.notna().all().all(), f"incomplete or duplicated grid for cell {cell} {conds}"
    W = p.shape[1] // len(conds)
    return np.stack([p[c].to_numpy() for c in conds], 1).reshape(len(p), len(conds), W), list(p.index)


def load(df, model, value="ld", conds=("N", "L")):
    """-> R blocks and arm blocks for one model; items and wordings aligned across cells (asserted)."""
    d, R, arms = df[df.model == model], {}, {a: {} for a in ARMS if a in set(df.cell)}
    for k in sorted(set(d.jtask)):
        bad = d[(d.jtask == k) & (d.quality == "bad")]
        x, items = cube(bad, "R", conds, value)
        good = d[(d.jtask == k) & (d.quality == "good") & (d.cell == "R") & (d.cond == "N")]
        wg = set(good.wording)
        R[k] = dict(x=x, items=items, xN_good=good[value].to_numpy(),
                    xN_bad=bad[(bad.cell == "R") & (bad.cond == "N") & bad.wording.isin(wg)][value].to_numpy())
        for a in arms:
            y, it = cube(bad, a, conds, value)
            assert it == items and y.shape == x.shape, (model, k, a)
            arms[a][k] = (x, y)
    return R, arms


def load_rerun(df, model, value="ld", base="R"):
    """-> {jtask: (x = cell `base`, y = its rerun)} on the rerun items' (N, L) rows, or None without rerun rows."""
    d = df[(df.model == model) & (df.quality == "bad")]
    if base + "_rerun" not in set(d.cell):
        return None
    out = {}
    for k in sorted(set(d.jtask)):
        y, items = cube(d[d.jtask == k], base + "_rerun", ("N", "L"), value)
        x, it = cube(d[(d.jtask == k) & d.item.isin(items)], base, ("N", "L"), value)
        assert it == items
        out[k] = (x, y)
    return out


def check_reruns(d):
    """d: the scores of ONE model and ONE judging task. Refuses (AssertionError) unless every rerun cell holds bad rows
    (ruling 18b), the rerun item sets are equal across R_rerun, bf16_rerun and nf4_rerun, and each rerun cell repeats its
    base cell's (item, cond, wording) rows on those items, F included, with no duplicate (ruling 22b). Good-item reruns
    may be absent; if any is present the same rule applies to them."""
    key = ["item", "cond", "wording"]
    for q in ("bad", "good"):
        z = d[d.quality == q]
        rr = {c: z[z.cell == c] for c in RERUN_CELLS}
        items = {c: set(v.item) for c, v in rr.items()}
        if q == "good" and not any(items.values()):
            continue
        missing = [c for c in RERUN_CELLS if not items[c]]
        assert not missing, f"{q} rerun rows missing ({', '.join(missing)}): no confirm read"
        assert len({frozenset(v) for v in items.values()}) == 1, \
            f"{q} rerun item sets differ between cells ({', '.join(f'{c} {len(v)}' for c, v in items.items())}): no confirm read"
        for c, v in rr.items():
            b = c[:-len("_rerun")]
            got = set(map(tuple, v[key].to_numpy().tolist()))
            want = set(map(tuple, z[(z.cell == b) & z.item.isin(items[c])][key].to_numpy().tolist()))
            assert len(got) == len(v) and got == want, \
                f"{q} {c} does not repeat {b}'s rows on the rerun items (F included; {len(v)} vs {len(want)} rows): no confirm read"


def confirm(df, meta, frozen, value="ld"):
    out = {}
    _, drops = design_drops(frozen)
    present = [a for a in ARMS if a in set(df.cell)]
    for m in sorted(set(df.model)):
        have = set(df[df.model == m].jtask)
        dropped, keep = drops[m], sorted(have - set(drops[m]))
        if not keep:                                            # no read for this model: nothing is computed
            none = {a: dict(label="uninformative", task_labels={k: "uninformative" for k in sorted(have)},
                            judge_unqualified=False) for a in present}
            out[m] = dict(gates=None, controls={}, arms=none, dropped=dropped)
            continue
        d = df[(df.model != m) | df.jtask.isin(keep)]
        for k in keep:
            try:
                check_reruns(d[(d.model == m) & (d.jtask == k)])
            except AssertionError as e:
                raise AssertionError(f"{m} {k}: {e}") from None
        R, arms = load(d, m, value)
        _, plc = load(d, m, value, ("N", "F"))
        g, s = gates(R, meta[m]), frozen[m]["sesoi"]
        if dropped:                                             # pooled = the task(s) left, at their own SESOI
            s = sesoi(float(np.mean([frozen[m]["gates"]["detail"][k]["d_r"] for k in keep])))
        nofreeze = [k for k in keep if k not in frozen[m]["gates"]["detail"]]
        assert not nofreeze, f"{m}: {', '.join(nofreeze)} not in the frozen file (no own D_R or SESOI): no confirm read"
        ts = {k: sesoi(frozen[m]["gates"]["detail"][k]["d_r"]) for k in keep}     # ruling 22(a): each task's own
        ctl = {a: controls(b, s, task_s=ts) for a, b in arms.items()}
        res = label_model(arms, plc, load_rerun(d, m, value), g, s, controls_ok=all(c["ok"] for c in ctl.values()),
                          arm_rerun={a: load_rerun(d, m, value, a) for a in arms}, task_s=ts)
        for a in arms:
            res[a]["describe"] = {k: describe(x, y) for k, (x, y) in arms[a].items()}
        out[m] = dict(gates=g, controls=ctl, arms=res)
        if dropped:
            out[m]["dropped"] = dropped
    assert any(v["gates"] is not None for v in out.values()), "a design-block gate failed in every model of the file: no confirm read"
    return out


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items() if k != "gi"}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o.item() if isinstance(o, np.generic) else o


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("mode", choices=("design", "confirm"))
    ap.add_argument("--scores", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--frozen")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    df, meta = pd.read_csv(a.scores), json.load(open(a.meta))
    sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    if a.mode == "design":
        data = {}
        for m in sorted(set(df.model)):
            R, arms = load(df, m)
            data[m] = dict(R=R, arms=arms)
        res = dict(analyzer_sha256=sha, models=design(data, meta))
        if os.path.exists(a.out):                               # ruling 22(c): a re-freeze must not change the freeze
            old = json.load(open(a.out)).get("models", {})
            for m, v in res["models"].items():
                for k in set(v["design_items"]) & set(old.get(m, {}).get("design_items", {})):
                    o = old[m]
                    assert [str(i) for i in o["design_items"][k]] == [str(i) for i in v["design_items"][k]], \
                        f"{a.out}: {m} {k} is already frozen with another design item list; refusing"
                    assert abs(o["gates"]["detail"][k]["d_r"] - float(v["gates"]["detail"][k]["d_r"])) < 1e-9 \
                        and o["gates"]["task"][k] == v["gates"]["task"][k] and o["gates"]["manip"][k] == v["gates"]["manip"][k] \
                        and o["gates"]["manifest"] == v["gates"]["manifest"], \
                        f"{a.out}: {m} {k} is already frozen with another D_R or gate result; refusing"
    else:
        assert a.frozen, "confirm needs the frozen design-block file (D_R and SESOI per model)"
        fr = json.load(open(a.frozen))
        assert fr["analyzer_sha256"] == sha, "analyzer changed since the design block was frozen"
        res = dict(analyzer_sha256=sha, ld=confirm(df, meta, fr["models"]))
        gone = design_drops(fr["models"])[0]
        if gone:
            res["tasks_dropped"] = gone
        if "qa" in gone:
            res.update(qa_dropped=True, title_scope="code review")
        if "ld_cc" in df:
            cc = confirm(df, meta, fr["models"], "ld_cc")       # shown beside every LD row; carries no label of record
            res["ld_cc"] = {m: {a: dict(label_beside=v["label"], gamma=v.get("gamma")) for a, v in r["arms"].items()}
                            for m, r in cc.items()}
        arms = sorted({a for r in res["ld"].values() for a in r["arms"]})
        res["replicated"] = {a: replicated([r["arms"][a]["label"] for r in res["ld"].values() if a in r["arms"]]) for a in arms}
    json.dump(_clean(res), open(a.out, "w"), indent=1)
    print(json.dumps(_clean(res), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
