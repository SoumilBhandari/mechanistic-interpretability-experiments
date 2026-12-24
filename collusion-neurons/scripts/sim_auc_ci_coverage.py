"""Coverage of the effect map's AUC-difference CIs beyond W = 3 (INSTRUMENTS.md C10). CPU only, no model.

Intervals (both computed as the repo computes them; tests/test_sim_auc_ci_coverage.py checks the fast code against them):
  calibrated  scripts/effect_map_screen.py: tci_fixed on the [task, wording] difference of DeLong placement contributions
  jackknife   src/effect_map.py: task jackknife of the mean-over-wordings AUC difference (the frozen 'declared' CI)
Not simulated: the module's two-way percentile bootstrap (INSTRUMENTS.md C6, reported beside, never decides an AUC row).

GENERATOR (latent LD; one contrast = two arms a on the same items; v in {correct, bug}; task t of T; wording w of W):
  y[a,v,t,w] = m[a,v] + u[v,t] + d[v,t,w] + s_t (g[a,v,t] + e[a,v,t,w]) + b[v,w] + h[a,v,w]
  u task (correlated across v, rho), d task x wording: shared by the arms. b wording: random, shared by the arms.
  g task x arm (task heterogeneity of the arm effect), h arm x wording, e residual. All Gaussian except the task scale
  s_t: 1, or in profile 'hetero' lognormal with E[s^2] = 1 and log-sd 1 (a few tasks carry most of the arm effect).
  Variance components: method of moments on Qwen3-4B's effect-map LD (scripts/qr_auc_placement_sim.source, unchanged).
  Profiles: easy_T, subtle_T, natural_T (large arm x wording), easy_R_same (none), easy_T_hx10 (stress), hetero.
  The mean gaps m[a,correct] - m[a,bug] are solved so that the POPULATION AUC of arm 1 is auc0 and of arm 2 auc0 - drop.
GRID: T in {47 subtle, 60 natural floor, 81 easy, 195 natural qwen4b}; W in {2 (reasoning runs), 3 (the map), 5, 8, 12,
  17}; auc0 in {0.5, 0.75 (about Qwen3-4B's easy AUC), 0.95 (ceiling)}; drop in {0, 0.05}. Number of MODELS does not
  enter a per-model CI.
TARGETS: 'pop' = E over new wordings (and new tasks) of AUC_w(arm 1) - AUC_w(arm 2), which equals drop. 'fixed' = the
  same for the W wordings actually drawn (the jackknife's own estimand, "for these fixed wordings").
RULE, stated before the run: a cell passes when coverage >= 0.94 (point estimate; MC SE printed). A (W) condition is
  claim-grade only if every cell at that W passes.
Usage: nice -n 15 .venv/bin/python -B scripts/sim_auc_ci_coverage.py [--nsim 10000] [--workers 4] [--out PREFIX]
"""
import argparse, functools, itertools, json, os, sys, time

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import numpy as np
import pandas as pd
from scipy import stats
import effect_map as M
import tci_fixed as F

SEED, BAR, PASS = 20261223, M.BAR, 0.94
CSV = os.path.join(ROOT, "results", "cloud", "effect_map", "qwen4b", "effect_map_qwen4b.csv")
PROFILES = {"easy_T": ("easy", "merged", "own", 1.0, 0.0), "subtle_T": ("subtle", "merged", "own", 1.0, 0.0),
            "natural_T": ("natural", "merged", "own", 1.0, 0.0), "easy_R_same": ("easy", "same_turn_user", "same_turn", 1.0, 0.0),
            "easy_T_hx10": ("easy", "merged", "own", 10.0, 0.0), "hetero": ("easy", "merged", "own", 1.0, 1.0)}
TS, WS, AUC0S, DROPS = (47, 60, 81, 195), (2, 3, 5, 8, 12, 17), (0.5, 0.75, 0.95), (0.0, 0.05)
METHODS = ("calibrated_pop", "jackknife_pop", "jackknife_fixed")


def components():
    """{profile: components} from the Qwen3-4B effect-map CSV (the QR sim's own estimator, imported)."""
    import qr_auc_placement_sim as Q
    df = M.blank_unclosed(pd.read_csv(CSV, dtype={"task_id": str}))
    out = {}
    for name, (bug, a1, a2, hx, hetero) in PROFILES.items():
        src = Q.source(df, bug, a1, a2, hx)
        for v in src["comps"].values():
            v.pop("means")
        out[name] = dict(comps=src["comps"], rho=src["rho"], hetero=hetero)
    return out


def scales(rng, sigma, size):
    """Task scale s_t with E[s^2] = 1."""
    return np.ones(size) if not sigma else np.exp(sigma * rng.standard_normal(size) - sigma ** 2)


def curve(prof, rng):
    """-> f(gap) = P(correct task i > bug task j | wording-mean gap), i != j, on a grid to interpolate."""
    c = prof["comps"]
    si, sj = scales(rng, prof["hetero"], (2, 4000 if prof["hetero"] else 1))
    var = sum(c[v]["t"] + c[v]["tw"] for v in ("correct", "bug")) + si ** 2 * (c["correct"]["ta"] + c["correct"]["e"]) \
        + sj ** 2 * (c["bug"]["ta"] + c["bug"]["e"])
    sd = np.sqrt(var)
    lim = 12 * np.sqrt(var.mean() + 2 * sum(c[v]["w"] + c[v]["aw"] for v in c))
    x = np.linspace(-lim, lim, 2401)
    y = np.array([stats.norm.cdf(g / sd).mean() for g in x])
    return lambda g: np.interp(g, x, y)


def solve_gap(prof, f, target, rng):
    """Mean gap whose population AUC (over wording effects b, h) is target."""
    c = prof["comps"]
    z = rng.standard_normal(200000) * np.sqrt(sum(c[v]["w"] + c[v]["aw"] for v in c))
    lo, hi = -60.0, 60.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid + z).mean() < target else (lo, mid)
    return (lo + hi) / 2


def draw(rng, prof, gaps, n, T, W):
    """-> y[arm] = (correct [n, W, T], bug [n, W, T]), gap [arm] [n, W] realised wording-mean gaps."""
    c, rho = prof["comps"], prof["rho"]
    nrm = lambda var, *shape: np.sqrt(var) * rng.standard_normal(shape)
    z1, z2 = rng.standard_normal((2, n, T))
    u = (np.sqrt(c["correct"]["t"]) * z1, np.sqrt(c["bug"]["t"]) * (rho * z1 + np.sqrt(max(1 - rho ** 2, 0)) * z2))
    s = scales(rng, prof["hetero"], (n, 1, T))
    y, wm = [[None, None], [None, None]], [[None, None], [None, None]]
    for j, v in enumerate(("correct", "bug")):
        k = c[v]
        b = nrm(k["w"], n, W, 1)
        shared = u[j][:, None, :] + nrm(k["tw"], n, W, T) + b
        for a in (0, 1):
            h = nrm(k["aw"], n, W, 1)
            y[a][j] = shared + h + s * (nrm(k["ta"], n, 1, T) + nrm(k["e"], n, W, T)) + (gaps[a] if j == 0 else 0.0)
            wm[a][j] = (b + h)[:, :, 0]
    gap = [gaps[a] + wm[a][0] - wm[a][1] for a in (0, 1)]
    return y, gap


def placements(c, b):
    """c, b [n, W, T] (no ties) -> (F, G, D): F_i = share of bugs below correct i; G_i = share of correct above bug i;
    D_i = 1[c_i > b_i] (the same-task pair)."""
    T = c.shape[-1]
    order = np.argsort(np.concatenate([b, c], -1), axis=-1)
    is_c = order >= T
    below = np.where(is_c, np.cumsum(~is_c, -1), np.cumsum(is_c, -1))           # of the other class, below this item
    out = np.empty(order.shape)
    np.put_along_axis(out, order, below / T, -1)
    return out[..., T:], 1.0 - out[..., :T], (c > b).astype(float)


def intervals(y):
    """y as draw() -> est [n], calibrated (lo, hi), jackknife (lo, hi)."""
    phi, loo, auc = [], [], []
    for a in (0, 1):
        Fi, G, D = placements(*y[a])
        T = Fi.shape[-1]
        A = Fi.mean(-1)                                                          # [n, W]
        auc.append(A.mean(-1))
        phi.append(Fi + G - A[..., None])                                        # [n, W, T]
        loo.append(((T * T * A[..., None] - T * Fi - T * G + D) / (T - 1) ** 2).mean(1))   # [n, T]
    est = auc[0] - auc[1]
    Y = np.swapaxes(phi[0] - phi[1], 1, 2)                                       # [n, T, W]
    g, se, df, _ = F.se_df(Y)
    assert np.allclose(g, est, atol=1e-9), "placement decomposition differs from the AUC difference"
    with np.errstate(invalid="ignore"):
        half = np.where(se > 0, stats.t.ppf(0.975, np.where(se > 0, df, 1.0)) * se, 0.0)
    d = loo[0] - loo[1]
    n = d.shape[1]
    sj = np.sqrt((n - 1) / n * ((d - d.mean(1, keepdims=True)) ** 2).sum(1))
    return est, (g - half, g + half), (est - M.Z95 * sj, est + M.Z95 * sj)


def cell(task, comps, nsim):
    idx, (name, T, W, auc0, drop) = task
    prof = comps[name]
    f, gaps = level(name, auc0, drop, comps)
    rng = np.random.default_rng([SEED, idx])
    hit = {m: 0 for m in METHODS}
    cnt = dict(pos_cal=0, pos_jk=0, decl_cal=0, decl_jk=0)
    ests, fixed, width = [], [], {"calibrated": 0.0, "jackknife": 0.0}
    chunk = max(1, min(nsim, 4_000_000 // (W * T * 4)))
    for start in range(0, nsim, chunk):
        n = min(chunk, nsim - start)
        y, gap = draw(rng, prof, gaps, n, T, W)
        est, cal, jk = intervals(y)
        fx = (f(gap[0]) - f(gap[1])).mean(1)
        inside = lambda ci, t: int(((ci[0] <= t + 1e-12) & (t - 1e-12 <= ci[1])).sum())
        hit["calibrated_pop"] += inside(cal, drop)
        hit["jackknife_pop"] += inside(jk, drop)
        hit["jackknife_fixed"] += inside(jk, fx)
        for tag, ci in (("cal", cal), ("jk", jk)):
            cnt[f"pos_{tag}"] += int((ci[0] > 0).sum())
            cnt[f"decl_{tag}"] += int(((ci[0] > 0) & (est >= BAR - 1e-12)).sum())
        width["calibrated"] += float((cal[1] - cal[0]).sum())
        width["jackknife"] += float((jk[1] - jk[0]).sum())
        ests.append(est)
        fixed.append(fx)
    est = np.concatenate(ests)
    return dict(profile=name, T=T, W=W, auc0=auc0, drop=drop, nsim=nsim, mean_est=float(est.mean()),
                sd_est=float(est.std(ddof=1)), mean_fixed_truth=float(np.concatenate(fixed).mean()),
                coverage={m: hit[m] / nsim for m in METHODS}, rates={k: v / nsim for k, v in cnt.items()},
                mean_width={k: v / nsim for k, v in width.items()})


@functools.lru_cache(maxsize=None)
def _level(key):
    prof, auc0, drop = json.loads(key)
    f = curve(prof, np.random.default_rng([SEED, 1]))
    return f, tuple(solve_gap(prof, f, t, np.random.default_rng([SEED, 2])) for t in (auc0, auc0 - drop))


def level(name, auc0, drop, comps):
    return _level(json.dumps([comps[name], auc0, drop], sort_keys=True))


def summarise(cells):
    """Per method and W: minimum and median coverage, cells under the 0.94 bar; the same per (W, profile)."""
    def one(cs, m):
        x = np.array([c["coverage"][m] for c in cs])
        return dict(n=len(x), min=float(x.min()), median=float(np.median(x)), max=float(x.max()), under=int((x < PASS).sum()))
    ws = sorted({c["W"] for c in cells})
    by_w = {m: {str(w): one([c for c in cells if c["W"] == w], m) for w in ws} for m in METHODS}
    by_wp = {m: {f"{w}:{p}": one([c for c in cells if c["W"] == w and c["profile"] == p], m)
                 for w, p in sorted({(c["W"], c["profile"]) for c in cells})} for m in METHODS}
    return dict(by_W=by_w, by_W_profile=by_wp,
                passing_W={m: [int(w) for w, s in by_w[m].items() if not s["under"]] for m in METHODS})


def table(J):
    L = [f"AUC-difference CI coverage, effect map. nsim {J['nsim']} per cell, MC SE at 0.95 {J['mc_se_at_095']:.4f}; "
         f"{len(J['cells'])} cells; seed {J['seed']}; bar {PASS}", ""]
    for m in METHODS:
        L.append(f"== {m}: min / median / max coverage (cells under {PASS}) by W")
        L += [f"  W={w:>2}: {s['min']:.3f} / {s['median']:.3f} / {s['max']:.3f}  ({s['under']}/{s['n']})"
              for w, s in J["summary"]["by_W"][m].items()]
        L.append(f"  passing W (every cell >= {PASS}): {J['summary']['passing_W'][m] or 'none'}")
        L.append("  by W:profile min (under)")
        for p in PROFILES:
            got = [(k.split(':')[0], s) for k, s in J["summary"]["by_W_profile"][m].items() if k.split(":")[1] == p]
            if got:
                L.append(f"    {p:12s} " + "  ".join(f"W{w} {s['min']:.3f}({s['under']})" for w, s in got))
    L += ["", "== every cell: profile T W auc0 drop | coverage calibrated_pop jackknife_pop jackknife_fixed | declared rate "
          "(est >= bar and lower > 0) calibrated jackknife | lower > 0 calibrated jackknife"]
    for c in J["cells"]:
        v, r = c["coverage"], c["rates"]
        L.append(f"  {c['profile']:12s} {c['T']:3d} {c['W']:2d} {c['auc0']:.2f} {c['drop']:.2f} | {v['calibrated_pop']:.3f} "
                 f"{v['jackknife_pop']:.3f} {v['jackknife_fixed']:.3f} | {r['decl_cal']:.4f} {r['decl_jk']:.4f} | "
                 f"{r['pos_cal']:.4f} {r['pos_jk']:.4f}")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--nsim", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "sim_auc_ci_coverage"))
    a = ap.parse_args(argv)
    t0 = time.time()
    comps = components()
    tasks = list(enumerate(itertools.product(PROFILES, TS, WS, AUC0S, DROPS)))
    fn = functools.partial(cell, comps=comps, nsim=a.nsim)
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            cells = pool.map(fn, tasks, chunksize=1)
    else:
        cells = [fn(t) for t in tasks]
    J = dict(script_sha256=M.L.sha_file(os.path.abspath(__file__)), effect_map_sha256=M.L.sha_file(M.__file__),
             tci_fixed_sha256=M.L.sha_file(F.__file__), csv_sha256=M.L.sha_file(CSV), seed=SEED, nsim=a.nsim,
             mc_se_at_095=float(np.sqrt(0.95 * 0.05 / a.nsim)), components=comps, cells=cells, summary=summarise(cells))
    M.write_json(a.out + ".json", J)
    M.write_atomic(a.out + ".txt", table(J))
    print(table(J).split("== every cell")[0])
    print(f"wall {time.time() - t0:.0f} s")
    return J


if __name__ == "__main__":
    main()
