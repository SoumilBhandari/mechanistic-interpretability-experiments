"""Power simulation for the planned Qwen3-8B CONFIRM (bank v5). CPU only, reads committed results/*.csv, no model.
Planning aid: registers no bar and freezes no contrast.

Contrasts: A own - user, B system - user, C own - merged.
Estimands (LD): bug  = mean contrast on bugged code (DESIGN_B8_CONFIRM's primary);
                did  = bug minus correct, unadjusted;
                adj  = bug coefficient, common slope on user-arm LD, mean over disjoint wording splits
                       (scripts/qr_g4_adjusted_interaction.py, common_mean_over_splits_twoway).
Test: task x wording two-way cluster bootstrap, percentile 95% CI (two-sided alpha 0.05); success = CI above 0.
      one-sided alpha 0.05 (5th percentile above 0) is reported beside it (JSON). No Holm.
size-adj: power of z = estimate / bootstrap SD against the 97.5th percentile of z in the same cell's null world, i.e. the
      power a test with a true 0.025 upper-tail size would have. Needed because the percentile bootstrap over-rejects at W = 3, 4.
P: mean sigmoid(LD). agree = LD success and P point estimate > 0; strict = LD success and P's own 95% CI above 0.
   P partner: bug -> P on bugged code; did and adj -> P bug minus correct (adj also with P on bugged code, "agree_bug").

Data model (semi-parametric, joint over user / reference / contrast x bug / correct, so saturation is the pilot's):
  LD = mean + task + wording + residual. Tasks are resampled with their residual rows; task deviations are shrunk so that
  their variance equals the method-of-moments component; residuals are rescaled for the fitted means; wording effects are
  multivariate normal with the moment covariance (negative eigenvalues clipped).
  wv = "pilot": E4c's 3-wording component. wv = "E4": contrast wording variance x the ratio E4 (20 wordings) / E4c for
  own - user on bugged code; measured for A only, carried to B and C by ASSUMPTION.
Effect scenarios move the bugged contrast by a constant in LD (task SD is NOT shrunk with the effect: conservative).
"""
import hashlib, itertools, json, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
import pandas as pd
from multiprocessing import get_context

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
B, SEED, NPOOL = 1000, 20261223, 20
GRID = [71, 90, 110, 120, 131, 150, 170, 210]
EXT = [30, 40, 50] + GRID + [300, 450, 700]
CON = dict(A=("own", "user"), B=("system", "user"), C=("own", "merged"))
NAMES = dict(A="own-user", B="system-user", C="own-merged")
EST = ("bug", "did", "adj")
SCEN = ("observed", "half", "ci_low", "null")
sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -500, 500)))
FILES = {}


def cube(fn, col, arms, split=None):
    p = os.path.join(R, fn)
    FILES[fn] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    d = pd.read_csv(p)
    if split:
        d = d[d.split == split]
    ts = sorted(d.task_id.unique())
    o = {}
    for new, old in arms.items():
        o[new] = np.stack([d[(d[col] == old) & (d.quality == q)].pivot(index="task_id", columns="wording", values="ld")
                           .reindex(ts).to_numpy(float) for q in ("bug", "correct")], 1)
        assert not np.isnan(o[new]).any()
    return o


def comps(d):
    """Two-way random-effects moments: mean, task var, wording var (unclipped), residual var."""
    T, W = d.shape
    g, t, w = d.mean(), d.mean(1), d.mean(0)
    e = d - t[:, None] - w + g
    me = (e ** 2).sum() / ((T - 1) * (W - 1))
    return g, t.var(ddof=1) - me / W, w.var(ddof=1) - me / T, me


class Pilot:
    def __init__(s, c, arm, ref, wmult=1.0, p=None):
        # variables: user, reference, contrast; each x (bug, correct) -> [6, T, W]
        x = np.stack([c["user"][:, 0], c["user"][:, 1], c[ref][:, 0], c[ref][:, 1],
                      (c[arm] - c[ref])[:, 0], (c[arm] - c[ref])[:, 1]])
        s.same = ref == "user"
        _, T, W = x.shape
        s.mu = x.mean((1, 2))
        t, w = x.mean(2) - s.mu[:, None], x.mean(1) - s.mu[:, None]
        e = x - s.mu[:, None, None] - t[:, :, None] - w[:, None, :]
        k = [comps(v) for v in x]
        s.A = t * np.sqrt([max(0, a[1]) / v.var(ddof=1) for a, v in zip(k, t)])[:, None]
        s.E = e * np.sqrt(W / (W - 1) * T / (T - 1))
        cov = np.cov(w) - np.einsum("itw,jtw->ij", e, e) / ((T - 1) * (W - 1)) / T
        m = np.ones(6)
        m[4:] = np.sqrt(wmult)
        cov = cov * np.outer(m, m)
        ev, U = np.linalg.eigh(cov)
        s.L = U * np.sqrt(np.clip(ev, 0, None))
        s.wsd = np.sqrt((s.L ** 2).sum(1))
        s.T, s.W0, s.p = T, W, p

    def draw(s, rng, N, W, wording=True):
        i = rng.choice(s.T, N, p=s.p)
        j = rng.integers(s.W0, size=(N, W))
        x = s.mu[:, None, None] + s.A[:, i][:, :, None] + s.E[:, i[:, None], j]
        if wording:
            x = x + (s.L @ rng.standard_normal((6, W)))[:, None, :]
        if s.same:
            x[2:4] = x[:2]
        return x


def splits(W, rng):
    if W <= 6:
        S = [list(c) for k in sorted({W // 2, W - W // 2}) for c in itertools.combinations(range(W), k)]
    else:
        S = [list(rng.permutation(W)[:W // 2]) for _ in range(6)]
    return [(b, [w for w in range(W) if w not in b]) for b in S]


def pool(N, W, rng, nb=B):
    """Bootstrap weights: tasks [nb, N], wordings [nb, W], and per split (baseline, effect) wording weights."""
    ct = rng.multinomial(N, np.full(N, 1 / N), size=nb) / N
    cw = rng.multinomial(W, np.full(W, 1 / W), size=nb) / W

    def sub(ix):
        o = np.zeros((nb, W))
        o[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=nb) / len(ix)
        return o
    S = splits(W, rng)
    return ct, cw, [(sub(b), sub(e)) for b, e in S], S


def adj_from(m, sp):
    """m: weighted moments (u, d, uu, ud) per quality; common-slope bug coefficient averaged over splits."""
    g = 0
    for wb, we in sp:
        sxx = sxy = 0
        gap = []
        for u, d, uu, ud in m:
            xb, yb = (u * wb).sum(-1), (d * we).sum(-1)
            sxx = sxx + ((wb[:, None, :] @ uu)[:, 0] * wb).sum(-1) - xb ** 2
            sxy = sxy + ((wb[:, None, :] @ ud)[:, 0] * we).sum(-1) - xb * yb
            gap.append((xb, yb))
        g = g + (gap[0][1] - gap[1][1]) - sxy / sxx * (gap[0][0] - gap[1][0])
    return g / len(sp)


def moments(ct, u, d):
    N, W = u.shape
    f = np.concatenate([u, d, (u[:, :, None] * u[:, None]).reshape(N, -1), (u[:, :, None] * d[:, None]).reshape(N, -1)], 1)
    m = ct @ f
    return m[:, :W], m[:, W:2 * W], m[:, 2 * W:2 * W + W * W].reshape(-1, W, W), m[:, 2 * W + W * W:].reshape(-1, W, W)


def adj_point(u, d, S):
    W = u.shape[2]
    one = np.full((1, u.shape[1]), 1 / u.shape[1])
    h = lambda ix: np.bincount(ix, minlength=W)[None] / len(ix)
    return float(adj_from([moments(one, u[q], d[q]) for q in (0, 1)], [(h(b), h(e)) for b, e in S])[0])


def boots(x, P):
    ct, cw, sp, _ = P
    f = lambda a: ((ct @ a) * cw).sum(1)
    b = f(x[4])
    return b, b - f(x[5]), adj_from([moments(ct, x[q], x[4 + q]) for q in (0, 1)], sp)


def cell(a):
    key, pil, N, W, nsim, shifts = a
    rng = np.random.default_rng([SEED, N, W] + list(hashlib.sha256(key.encode()).digest()[:4]))
    pools = [pool(N, W, rng) for _ in range(NPOOL)]
    c = {(e, s): np.zeros(6) for e in EST for s in shifts[e]}
    pts, bsd = np.zeros((nsim, 3)), np.zeros((nsim, 3))
    for r in range(nsim):
        x = pil.draw(rng, N, W)
        P = pools[r % NPOOL]
        ct, cw = P[:2]
        bt = boots(x, P)
        lo2 = [np.quantile(v, (.025, .05, .975)) for v in bt]
        pts[r] = x[4].mean(), x[4].mean() - x[5].mean(), bt[2].mean()
        bsd[r] = [v.std() for v in bt]
        f = lambda v: ((ct @ v) * cw).sum(1)
        pc = sig(x[3] + x[5]) - sig(x[3])
        fpc, base = f(pc), sig(x[2])
        for k, e in enumerate(EST):
            for s, sh in shifts[e].items():
                ok, ok1, neg = lo2[k][0] + sh > 0, lo2[k][1] + sh > 0, lo2[k][2] + sh < 0
                v = np.array([ok, ok1, 0, 0, 0, neg], float)
                if ok:
                    pb = sig(x[2] + x[4] + sh) - base
                    est = pb.mean() - (0 if e == "bug" else pc.mean())
                    v[2], v[4] = est > 0, pb.mean() > 0
                    v[3] = np.quantile(f(pb) - (0 if e == "bug" else fpc), .025) > 0
                c[e, s] += v
    out = {f"{e}|{s}": dict(zip(("ld", "ld_onesided", "agree", "strict", "agree_bug", "ld_wrong_sign"), (v / nsim).tolist()))
           for (e, s), v in c.items()}
    for k, e in enumerate(EST):                               # size-adjusted: critical z from the same cell's null shift
        if "null" in shifts[e]:
            z = lambda s: (pts[:, k] + shifts[e][s]) / bsd[:, k]
            crit = np.quantile(z("null"), .975)
            for s in shifts[e]:
                out[f"{e}|{s}"].update(ld_size_adj=float((z(s) > crit).mean()), z_crit=float(crit))
    return key, N, W, nsim, out, pts.std(0, ddof=1).tolist()


def truth(pil, W, sh=None, n=200000):
    """Large-N value of each estimand (no wording effects) and the P effects under a bugged-contrast shift."""
    rng = np.random.default_rng(SEED)
    x = pil.draw(rng, n, W, wording=False)
    if sh is None:
        return dict(bug=x[4].mean(), did=x[4].mean() - x[5].mean(), adj=adj_point(x[:2], x[4:], splits(W, rng)))
    pb = (sig(x[2] + x[4] + sh) - sig(x[2])).mean()
    return float(pb), float(pb - (sig(x[3] + x[5]) - sig(x[3])).mean())


def nmin(res, W, e, s, m, target=.8):
    ns = sorted(n for n, w in res if w == W)
    p = np.maximum.accumulate([res[n, W][f"{e}|{s}"][m] for n in ns])
    if p[0] >= target:
        return f"<={ns[0]}"
    if p[-1] < target:
        return f">{ns[-1]}"
    k = int(np.argmax(p >= target))
    return str(int(np.ceil(ns[k - 1] + (target - p[k - 1]) / (p[k] - p[k - 1]) * (ns[k] - ns[k - 1]))))


def main():
    quick = "--quick" in sys.argv
    n34, n20, ns = (100, 20, 50) if quick else (2000, 500, 1000)
    t0 = time.time()
    e4c = cube("explore_e4c_qwen.csv", "layout", dict(user="user", own="own", merged="merged", system="system"))
    e4 = cube("explore_e4_ka_qwen.csv", "arm", dict(user="neutral", own="own"), "test")
    e6 = cube("explore_e6_score_qwen.csv", "turn", dict(user="user", own="own", merged="merged"))
    dry_p = "bank_v5_dryrun_qwen.csv"
    FILES[dry_p] = hashlib.sha256(open(os.path.join(R, dry_p), "rb").read()).hexdigest()
    dry = pd.read_csv(os.path.join(R, dry_p))

    # 1. variance components and pilot effects with CIs from this script's own bootstrap
    vc, eff = {}, {}
    src = [("E4c", e4c, k, CON[k]) for k in CON] + [("E4", e4, "A", CON["A"]), ("E6", e6, "A", CON["A"]), ("E6", e6, "C", CON["C"])]
    for nm, c, k, (a, r) in src:
        d, p = c[a] - c[r], sig(c[a]) - sig(c[r])
        rows = {}
        for lab, v in dict(ld_bug=d[:, 0], ld_did=d[:, 0] - d[:, 1], p_bug=p[:, 0], p_did=p[:, 0] - p[:, 1]).items():
            g, vt, vw, ve = comps(v)
            rows[lab] = dict(est=g, sd_task=max(0, vt) ** .5, sd_wording=max(0, vw) ** .5, sd_resid=ve ** .5,
                             sd_taskmean_raw=float(v.mean(1).std(ddof=1)), T=v.shape[0], W=v.shape[1])
        vc[f"{nm}_{k}"] = rows
        rng = np.random.default_rng(SEED)
        x = np.stack([c["user"][:, 0], c["user"][:, 1], c[r][:, 0], c[r][:, 1], d[:, 0], d[:, 1]])
        P = pool(x.shape[1], x.shape[2], rng, 4000)
        bt = boots(x, P)
        eff[f"{nm}_{k}"] = {e: dict(est=float(v), ci95=np.quantile(b, (.025, .975)).tolist()) for e, v, b in
                           zip(EST, (d[:, 0].mean(), d[:, 0].mean() - d[:, 1].mean(), adj_point(x[:2], x[4:], P[3])), bt)}
    # analyzer check against the committed QR numbers (est exact; CI bounds within bootstrap noise)
    ref = {("A", "bug"): (2.7143, 1.7781, 3.7997), ("B", "bug"): (1.7562, 1.0819, 2.5100), ("C", "bug"): (2.1758, 1.1764, 3.2702),
           ("A", "did"): (2.4351, 1.5933, 3.3517), ("B", "did"): (1.6196, .9610, 2.3014), ("C", "did"): (1.8876, 1.0144, 2.8529),
           ("A", "adj"): (1.430, .647, 2.208), ("B", "adj"): (1.050, .368, 1.749), ("C", "adj"): (1.798, .778, 2.901)}
    chk = {}
    for (k, e), v in ref.items():
        m = eff[f"E4c_{k}"][e]
        assert abs(m["est"] - v[0]) < 6e-4, (k, e, m, v)
        chk[f"{k}_{e}"] = [m["ci95"][0] - v[1], m["ci95"][1] - v[2]]
        assert max(map(abs, chk[f"{k}_{e}"])) < .15, (k, e, m, v)
    ratio = comps((e4["own"] - e4["user"])[:, 0])[2] / comps((e4c["own"] - e4c["user"])[:, 0])[2]

    # 2. scenarios: targets are the committed QR estimates and lower bounds
    tgt = {k: {e: dict(observed=ref[k, e][0], half=ref[k, e][0] / 2, ci_low=ref[k, e][1], null=0.0) for e in EST} for k in CON}
    pil = {(k, wv): Pilot(e4c, *CON[k], wmult=1.0 if wv == "pilot" else ratio) for k in CON for wv in ("pilot", "E4")}
    jobs, ptruth, sh_all = [], {}, {}
    for (k, wv), p in pil.items():
        for W in (3, 4, 20):
            tr = truth(p, W)
            tr["bug"], tr["did"] = p.mu[4], p.mu[4] - p.mu[5]
            sh = {e: {s: tgt[k][e][s] - float(tr[e]) for s in SCEN} for e in EST}
            if k == "C":
                sh["bug"]["E6_rep"] = vc["E6_C"]["ld_bug"]["est"] - tr["bug"]
            sh_all[f"{k}|{wv}|{W}"] = sh
            if wv == "pilot" and W == 4:
                ptruth[k] = {e: {s: dict(zip(("p_bug", "p_did"), truth(p, W, v))) for s, v in sh[e].items()} for e in EST}
            jobs += [(f"{k}|{wv}", p, N, W, n20 if W == 20 else n34, sh) for N in EXT]
    # sensitivity pilots, W = 4
    sub = dry[(dry.rung == 1) & (dry.layout == "user") & ~dry.version.isin(["correct", "recorded"])]
    sx = sub.groupby(["task_id", "version"]).ld.mean().to_numpy()
    ux = e4c["user"][:, 0].mean(1)
    kern = np.exp(-.5 * ((ux[:, None] - sx[None]) / 3) ** 2)
    pw = (kern / np.maximum(kern.sum(0), 1e-12)).mean(1)
    pw /= pw.sum()
    sens = {}
    for nm, k, c, p in ([("subtle_reweighted", k, e4c, pw) for k in CON] + [("source_E6", "A", e6, None), ("source_E4", "A", e4, None)]):
        q = Pilot(c, *CON[k], p=p)
        tr = truth(q, 4)
        if p is None:
            tr["bug"], tr["did"] = q.mu[4], q.mu[4] - q.mu[5]
        sh = {e: dict(observed=0.0, half=-float(tr[e]) / 2) for e in EST}
        sens[f"{nm}|{k}"] = dict(effect={e: float(v) for e, v in tr.items()}, power={})
        jobs += [(f"{nm}|{k}", q, N, 4, ns, sh) for N in (71, 120, 150, 210)]
    jobs.sort(key=lambda j: -j[2] * j[3] * j[4])
    res, se = {}, {}
    with get_context("fork").Pool(4) as po:
        for key, N, W, n, out, sd in po.imap_unordered(cell, jobs):
            if key in sens:
                sens[key]["power"][N] = out
            else:
                res.setdefault(key, {})[N, W] = out
                se.setdefault(key, {})[f"{N}|{W}"] = sd
    mins = {f"{k}|{wv}|W{W}|{e}|{s}": {m: nmin(res[f"{k}|{wv}"], W, e, s, m) for m in ("ld", "ld_onesided", "agree", "strict", "ld_size_adj")}
            for k in CON for wv in ("pilot", "E4") for W in (3, 4, 20) for e in EST for s in ("observed", "half", "ci_low")}
    meta = dict(script="scripts/power_qwen_confirm.py", written=time.strftime("%Y-%m-%dT%H:%M:%S"),
                script_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(), inputs_sha256=FILES,
                B=B, seed=SEED, nsim=dict(W3_4=n34, W20=n20, sensitivity=ns), wording_var_ratio_E4_over_E4c=float(ratio),
                wall_s=round(time.time() - t0))
    J = dict(meta=meta, variance_components=vc, pilot_effects=eff, analyzer_check_ci_diff=chk, targets=tgt, shifts=sh_all,
             p_effect_by_scenario=ptruth, power={k: {f"{n}|{w}": o for (n, w), o in sorted(v.items())} for k, v in res.items()},
             sampling_sd=se, min_n_080=mins, sensitivity=sens)
    L = [f"Qwen3-8B CONFIRM power simulation. {meta['written']}; script {meta['script_sha256'][:8]}; wall {meta['wall_s']} s", __doc__,
         f"B {B}; sims per cell {n34} (W 3, 4), {n20} (W 20), {ns} (sensitivity). MC SE at 0.8: {(.16/n34)**.5:.3f} / {(.16/n20)**.5:.3f} / {(.16/ns)**.5:.3f}",
         f"wording-variance ratio E4 (20 wordings) / E4c (3): {ratio:.2f}", "\n== 1. Variance components (SDs) =="]
    for k, r in vc.items():
        for l, v in r.items():
            L.append(f"  {k:6s} {l:7s} est {v['est']:+.3f}  task {v['sd_task']:.3f}  wording {v['sd_wording']:.3f}  resid {v['sd_resid']:.3f}  raw SD of task means {v['sd_taskmean_raw']:.3f}  ({v['T']} x {v['W']})")
    L.append("\n== 2. Effect targets (LD) and implied P effects (large N, W = 4, pilot saturation) ==")
    for k in CON:
        for e in EST:
            L.append(f"  {k} {NAMES[k]:11s} {e:3s} " + "  ".join(f"{s} {tgt[k][e][s]:+.3f} (P bug {ptruth[k][e][s]['p_bug']:+.3f}, did {ptruth[k][e][s]['p_did']:+.3f})" for s in SCEN))
    for wv in ("E4", "pilot"):
        for W in (3, 4, 20):
            L.append(f"\n== 3. Power, wording variance = {wv}, W = {W}: LD two-sided / LD and P point agree / LD and P CI above 0 / LD size-adj ==")
            L.append("  " + " " * 27 + "".join(f"{'N=' + str(n):>21s}" for n in GRID) + "   min N 0.8 (LD | agree | strict | LD size-adj)")
            for k in CON:
                for e in EST:
                    for s in SCEN + (("E6_rep",) if k == "C" and e == "bug" else ()):
                        o = [res[f"{k}|{wv}"][n, W][f"{e}|{s}"] for n in GRID]
                        m = mins.get(f"{k}|{wv}|W{W}|{e}|{s}")
                        L.append(f"  {k} {NAMES[k]:11s} {e:3s} {s:9s}" + "".join(f"  {v['ld']:.2f}/{v['agree']:.2f}/{v['strict']:.2f}/{v['ld_size_adj']:.2f}" for v in o) +
                                 (f"   {m['ld']} | {m['agree']} | {m['strict']} | {m['ld_size_adj']}" if m else "   (size; nominal 0.025 above 0)" if s == "null" else ""))
    L.append("\n== 4. Sensitivity, W = 4, that source's own wording variance: LD / agree / strict ==")
    for k, v in sens.items():
        for e in EST:
            for s in ("observed", "half"):
                L.append(f"  {k:20s} {e:3s} {s:8s} LD {v['effect'][e] * (1 if s == 'observed' else .5):+.3f} " + "".join(
                    f"  N={n} {o[f'{e}|{s}']['ld']:.2f}/{o[f'{e}|{s}']['agree']:.2f}/{o[f'{e}|{s}']['strict']:.2f}" for n, o in sorted(v["power"].items())))
    txt = "\n".join(L) + "\n"
    if quick:
        print(txt)
        return
    for fn, t in (("power_qwen_confirm.json", json.dumps(J, indent=1, default=float)), ("power_qwen_confirm.txt", txt)):
        p = os.path.join(R, fn)
        with open(p + ".tmp", "w") as f:
            f.write(t)
        os.replace(p + ".tmp", p)
    print(txt)


if __name__ == "__main__":
    main()
