"""QR coverage simulation of the effect-map screen's calibrated AUC interval (2026-12-23, G3 of
scripts/effect_map_screen.py). CPU only, no model. Rung 0 methods check: no bar, no decision.

Interval under test: scripts/effect_map_screen.py's AUC "calibrated" CI, i.e. tci_fixed on the [task, wording]
difference of DeLong placement contributions (effect_map_screen.placements, called unchanged on kernels built as
src/effect_map.kernels builds them). Beside it: the per-wording t (df = W - 1) and the module's task jackknife (frozen).

Registered before running (QR, 2026-12-23): the screen labels the AUC calibrated CI from this result.
  - every cell's coverage >= 0.94: "approximate (simulated coverage <min>-<max> at T = 81, W = 3; Gaussian; tails as
    reported)"; otherwise "approximate, under-covers in simulation (<min> at T = 81, W = 3)".
  The W < 10 rule of QUALITY.md (descriptive, no claims) applies either way.

Worlds (Gaussian crossed random effects, results/qr_tci_sim.* conventions: T = 81, W = 3, NSIM 10000, MC SE given):
  y[t, v, a, w] = m[v, a] + u[t, v] + g[t, v, a] + d[t, v, w] + b[w, v] + h[w, v, a] + e[t, v, a, w]
  v in {correct, bug}; a in the contrast's two arms. u is shared by the arms and correlated across versions (rho, the
  task-mean correlation); g (task x arm), h (arm x wording) and e are per arm. Components: ANOVA method of moments
  (clipped at 0) on Qwen3-4B's effect-map LD (results/cloud/effect_map/qwen4b/effect_map_qwen4b.csv), per version, on
  the tasks complete in both arms. Sources: easy merged/own (T), easy same_turn_user/same_turn (R_same), natural
  merged/own (largest arm x wording share); plus easy T with h variance x 10 (stress).
  Scenarios: null (both arms take arm 1's means: truth 0 by symmetry); effect (arm 2's bug mean shifted so that the
  population drop is 0.05); observed (the observed arm means). Population drop = E_w[AUC_w(a1) - AUC_w(a2)] over new
  tasks and wordings, AUC_w = Phi(dmu_w / sd), by Monte Carlo over 10^6 wording draws.
Coverage is against the population drop (the target of a wording-random interval) and, beside it, against the mean
of the estimates (bias removed). Null tails: two-sided rejection at alpha .05 / .01 / .005.
Usage: OMP_NUM_THREADS=2 nice -n 19 .venv/bin/python -B scripts/qr_auc_placement_sim.py [--quick]
Outputs: results/qr_auc_placement_sim.json, .txt (atomic writes)
"""
import hashlib, json, os, sys, time
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import effect_map as M
import effect_map_screen as S
import tci_fixed as F

QUICK = "--quick" in sys.argv
NSIM = 400 if QUICK else 10000
T, W, SEED, TARGET = 81, 3, 20261223, 0.05
CSV = os.path.join(ROOT, "results", "cloud", "effect_map", "qwen4b", "effect_map_qwen4b.csv")
SOURCES = {"easy_T": ("easy", "merged", "own", 1.0), "easy_R_same": ("easy", "same_turn_user", "same_turn", 1.0),
           "natural_T": ("natural", "merged", "own", 1.0), "easy_T_hx10": ("easy", "merged", "own", 10.0)}
ALPHAS = (0.05, 0.01, 0.005)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def comps(Y):
    """Y [T, A, W] -> moment components (clipped at 0) and arm means."""
    n, A, Wn = Y.shape
    g = Y.mean()
    mt, ma, mw = Y.mean((1, 2)), Y.mean((0, 2)), Y.mean((0, 1))
    ta, tw, aw = Y.mean(2), Y.mean(1), Y.mean(0)
    SS = lambda x: float((x ** 2).sum())
    MS_t, MS_w = A * Wn * SS(mt - g) / (n - 1), A * n * SS(mw - g) / (Wn - 1)
    MS_ta = Wn * SS(ta - mt[:, None] - ma[None] + g) / ((n - 1) * (A - 1))
    MS_tw = A * SS(tw - mt[:, None] - mw[None] + g) / ((n - 1) * (Wn - 1))
    MS_aw = n * SS(aw - ma[:, None] - mw[None] + g) / ((A - 1) * (Wn - 1))
    r = Y - ta[:, :, None] - tw[:, None, :] - aw[None] + mt[:, None, None] + ma[None, :, None] + mw[None, None, :] - g
    se = SS(r) / ((n - 1) * (A - 1) * (Wn - 1))
    c = lambda x: max(x, 0.0)
    sta, stw, saw = c((MS_ta - se) / Wn), c((MS_tw - se) / A), c((MS_aw - se) / n)
    return dict(t=c((MS_t - se - Wn * sta - A * stw) / (A * Wn)), w=c((MS_w - se - A * stw - n * saw) / (A * n)),
                ta=sta, tw=stw, aw=saw, e=se, means=[float(x) for x in ma], task_means=mt)


def source(df, bug, a1, a2, hx):
    cubes = [M.cube(df, a, bug)[0] for a in (a1, a2)]                # [task, (bug, correct), wording]
    ok = np.all([np.isfinite(c).all((1, 2)) for c in cubes], 0)
    out = {}
    for v, q in (("bug", 0), ("correct", 1)):
        out[v] = comps(np.stack([c[ok, q] for c in cubes], 1))
        out[v]["aw"] *= hx
    rho = float(np.corrcoef(out["bug"].pop("task_means"), out["correct"].pop("task_means"))[0, 1])
    return dict(comps=out, rho=rho, n_tasks_source=int(ok.sum()), h_multiplier=hx)


def means_for(src, scen, shift=0.0):
    c = src["comps"]
    m = {v: list(c[v]["means"]) for v in ("correct", "bug")}
    if scen != "observed":
        m = {v: [x[0], x[0]] for v, x in m.items()}
    m["bug"][1] += shift
    return m


def pop_drop(src, m, rng, n=10 ** 6):
    c = src["comps"]
    sd = np.sqrt(sum(c[v][k] for v in ("correct", "bug") for k in ("t", "ta", "tw", "e")))
    bc, bb = rng.normal(0, np.sqrt(c["correct"]["w"]), n), rng.normal(0, np.sqrt(c["bug"]["w"]), n)
    auc = []
    for a in (0, 1):
        mc = m["correct"][a] + bc + rng.normal(0, np.sqrt(c["correct"]["aw"]), n)
        mb = m["bug"][a] + bb + rng.normal(0, np.sqrt(c["bug"]["aw"]), n)
        auc.append(stats.norm.cdf((mc - mb) / sd))
    return float((auc[0] - auc[1]).mean())


def shift_for(src, rng):
    lo, hi = 0.0, 40.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if pop_drop(src, means_for(src, "effect", mid), np.random.default_rng(1), 2 * 10 ** 5) < TARGET:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def draw(rng, src, m):
    """-> y [arm, version (correct, bug), T, W]."""
    c, rho = src["comps"], src["rho"]
    z1, z2 = rng.normal(size=(2, T))
    u = {"correct": np.sqrt(c["correct"]["t"]) * z1,
         "bug": np.sqrt(c["bug"]["t"]) * (rho * z1 + np.sqrt(max(1 - rho ** 2, 0)) * z2)}
    y = np.empty((2, 2, T, W))
    for j, v in enumerate(("correct", "bug")):
        k = c[v]
        shared = u[v][:, None] + rng.normal(0, np.sqrt(k["tw"]), (T, W)) + rng.normal(0, np.sqrt(k["w"]), W)[None]
        for a in (0, 1):
            y[a, j] = (m[v][a] + shared + rng.normal(0, np.sqrt(k["ta"]), T)[:, None]
                       + rng.normal(0, np.sqrt(k["aw"]), W)[None] + rng.normal(0, np.sqrt(k["e"]), (T, W)))
    return y


def kern(yc, yb):
    """As src/effect_map.kernels: K[w, i, j] = 1[c_i > b_j] + .5 ties, V = 1 (no missing cells)."""
    ci, bj = yc.T[:, :, None], yb.T[:, None, :]
    return ((ci > bj) + 0.5 * (ci == bj)).astype(float), np.ones((W, T, T))


def one(y):
    (Ka, Va), (Kb, Vb) = kern(y[0, 0], y[0, 1]), kern(y[1, 0], y[1, 1])
    (pa, _), (pb, _) = S.placements(Ka, Va), S.placements(Kb, Vb)
    D = pa - pb
    est = float(Ka.mean() - Kb.mean())
    g, lo, hi, se, df = F.tci_fixed(D)
    assert abs(g - est) < 1e-9
    p = float(F.p_fixed(D))
    pw = Ka.mean((1, 2)) - Kb.mean((1, 2))
    half = stats.t.ppf(0.975, W - 1) * pw.std(ddof=1) / np.sqrt(W)
    jk = M.jackknife(est, M._loo(Ka, Va) - M._loo(Kb, Vb))
    p_pw = float(2 * stats.t.sf(abs(pw.mean()) / (pw.std(ddof=1) / np.sqrt(W)), W - 1)) if pw.std() > 0 else 1.0
    return est, (lo, hi), (est - half, est + half), tuple(jk["ci95"]), p, p_pw, float(df)


def cell(src, scen, rng):
    shift = shift_for(src, rng) if scen == "effect" else 0.0
    m = means_for(src, scen, shift)
    truth = 0.0 if scen == "null" else pop_drop(src, m, np.random.default_rng(2))
    R = [one(draw(rng, src, m)) for _ in range(NSIM)]
    est = np.array([r[0] for r in R])
    cov = lambda i, t: float(np.mean([r[i][0] <= t <= r[i][1] for r in R]))
    out = dict(scenario=scen, shift_bug_arm2=shift, means=m, truth=truth, mean_est=float(est.mean()),
               bias=float(est.mean() - truth), sd_est=float(est.std(ddof=1)), nsim=NSIM,
               coverage=dict(calibrated=cov(1, truth), per_wording_t=cov(2, truth), frozen_jackknife=cov(3, truth)),
               coverage_vs_mean_est=dict(calibrated=cov(1, est.mean()), per_wording_t=cov(2, est.mean()),
                                         frozen_jackknife=cov(3, est.mean())),
               median_df=float(np.median([r[6] for r in R])),
               mean_width=dict(calibrated=float(np.mean([r[1][1] - r[1][0] for r in R])),
                               per_wording_t=float(np.mean([r[2][1] - r[2][0] for r in R])),
                               frozen_jackknife=float(np.mean([r[3][1] - r[3][0] for r in R]))))
    if scen == "null":
        out["null_rejection"] = {str(a): dict(calibrated=float(np.mean([r[4] < a for r in R])),
                                              per_wording_t=float(np.mean([r[5] < a for r in R]))) for a in ALPHAS}
    return out


def write(p, text):
    with open(p + ".tmp", "w") as f:
        f.write(text)
    os.replace(p + ".tmp", p)


def main():
    t0 = time.time()
    df = M.blank_unclosed(pd.read_csv(CSV, dtype={"task_id": str}))
    rng = np.random.default_rng(SEED)
    res = {}
    for name, (bug, a1, a2, hx) in SOURCES.items():
        src = source(df, bug, a1, a2, hx)
        scens = ("null", "effect") if hx != 1.0 else ("null", "effect", "observed")
        res[name] = dict(source=dict(bug=bug, arms=[a1, a2], **src), cells={s: cell(src, s, rng) for s in scens})
    covs = [c["coverage"]["calibrated"] for r in res.values() for c in r["cells"].values()]
    lo, hi = min(covs), max(covs)
    label = (f"approximate (simulated coverage {lo:.3f}-{hi:.3f} at T = 81, W = 3; Gaussian; tails as reported)"
             if lo >= 0.94 else f"approximate, under-covers in simulation ({lo:.3f} at T = 81, W = 3)")
    mcse = float(np.sqrt(0.95 * 0.05 / NSIM))
    J = dict(script_sha256=sha(os.path.abspath(__file__)), screen_sha256=sha(S.__file__), effect_map_sha256=sha(M.__file__),
             tci_fixed_sha256=sha(F.__file__), csv=os.path.relpath(CSV, ROOT), csv_sha256=sha(CSV), seed=SEED, T=T, W=W,
             nsim=NSIM, mc_se_at_095=mcse, quick=QUICK, label=label, results=res, wall_s=round(time.time() - t0, 1))
    out = os.path.join(ROOT, "results", "qr_auc_placement_sim")
    if QUICK:
        out += "_quick"
    write(out + ".json", json.dumps(J, indent=1, sort_keys=True, default=float) + "\n")
    L = [f"QR coverage simulation of the screen's calibrated AUC CI. script {J['script_sha256'][:8]}, screen "
         f"{J['screen_sha256'][:8]}, effect_map {J['effect_map_sha256'][:8]}, tci_fixed {J['tci_fixed_sha256'][:8]}, "
         f"csv {J['csv_sha256'][:8]}; T {T}, W {W}, NSIM {NSIM} (MC SE {mcse:.4f}); wall {J['wall_s']} s", "",
         "cols: source  scenario | truth  bias  sd | coverage vs truth: calibrated  per-wording-t  jackknife | "
         "vs mean est: calibrated | median df | null rejection calibrated (.05/.01/.005) ; per-wording-t"]
    for name, r in res.items():
        L.append(f"  [{name}: rho {r['source']['rho']:.2f}, arm x wording var bug {r['source']['comps']['bug']['aw']:.3f}]")
        for s, c in r["cells"].items():
            nr = c.get("null_rejection")
            tail = "" if not nr else " | " + "/".join(f"{nr[str(a)]['calibrated']:.4f}" for a in ALPHAS) + " ; " + \
                "/".join(f"{nr[str(a)]['per_wording_t']:.4f}" for a in ALPHAS)
            cv = c["coverage"]
            L.append(f"  {name:12s} {s:8s} | {c['truth']:+.4f} {c['bias']:+.4f} {c['sd_est']:.4f} | "
                     f"{cv['calibrated']:.3f} {cv['per_wording_t']:.3f} {cv['frozen_jackknife']:.3f} | "
                     f"{c['coverage_vs_mean_est']['calibrated']:.3f} | df {c['median_df']:.1f}{tail}")
    L += ["", f"Label (rule registered in the docstring before running): {label}"]
    write(out + ".txt", "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
