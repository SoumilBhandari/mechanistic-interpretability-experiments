"""QR check of the claim that scripts/qr_coverage_w3.py's `tci` leaves MS_E out of the Satterthwaite df (2026-12-23).
CPU only (nice 15, 4 processes), reads committed CSVs, launches no model. Rung 0 methods check: no bar, no decision.

Registered before running (QR, 2026-12-23): the fix under test is scripts/tci_fixed.py variant "fixed" (Satterthwaite
df of the combination the estimator actually uses; the clip at 0 unchanged). "unclipped" and "clip_df3" are
sensitivity only. The claim is CONFIRMED if, in the direct simulation below, tci-as-is under-covers (median true
coverage over the W = 3 cells below 0.94) and tci-fixed reaches about 95% (median >= 0.94 over the same cells).
Otherwise it is reported as not confirmed, with the numbers.

Variance components: ANOVA method of moments (clipped at 0) on bugged-code LD of each source's main contrasts:
own - user, own - filler, and the 10 between-baseline gaps "i-j" = LD[j] - LD[i] among user / merged / system /
filler / empty (E4d Llama has only user / merged / filler: 3 gaps). Sources: results/explore_e4c_{qwen,llama}.csv
(W0 = 3) and results/explore_e4d_{qwen,llama}.csv (W0 = 17).

Worlds: T = 81, W in {3, 17}, true mean 0, for every source x contrast. Generators: "normal" (Gaussian crossed random
effects, the primary direct simulation) and "semi" (scripts/qr_coverage_w3.py's Gen, executed from its own source:
observed task effects shrunk to the moment variance, observed residual rows, Gaussian wording effects).
Intervals (nominal 95%, two-sided): t-asis, t-fixed, t-unclipped, t-clip_df3; the two-way percentile bootstrap (tasks
and wordings resampled independently, B 2000, as src/analyze_b8p0.boot); and the k95-widened bootstrap CI with a
PLUG-IN k95, as the project uses it: k95(r) is tabulated on a grid of the wording-variance ratio r = s2w / (s2t/W +
s2e/(TW)) (1000 sims x B 1000 per grid point, s2t and s2e at truth), and each simulated data set is widened by
max(k95(r_hat), 1) at its own moment estimate r_hat (k95 is scale- and shift-invariant). Coverage over NSIM = 4000
sims (t intervals also over NSIM_T = 20000); MC SE reported.
Tail check (added after run 1, before run 2): two-sided rejection rate of a true null at alpha 0.05 / 0.01 / 0.005 for
each t variant (Holm over 10 tests uses p-values near 0.005-0.05).
Mechanism sweep: Gaussian, T = 81, W in {3, 17}, s2e = 1, s2t in {0.01, 0.1, 1}, lambda = T s2w / s2e in a grid;
t intervals only, 20000 sims.

Console prints coverage only (no LD). Components are stored in the JSON.
Usage: nice -n 15 .venv/bin/python -B scripts/qr_tci_sim.py [--quick]
Outputs: results/qr_tci_sim.json, results/qr_tci_sim.txt (atomic writes)
"""
import ast, hashlib, itertools, json, os, sys, time
sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np
import pandas as pd
from scipy import stats
from multiprocessing import get_context

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import tci_fixed as F

QUICK = "--quick" in sys.argv
NSIM, NSIM_T, NK, B, BK = (400, 2000, 200, 500, 300) if QUICK else (4000, 20000, 1000, 2000, 1000)
T = 81
WS = (3, 17)
SEED = 20261223
NPROC = 4
VARIANTS = ("asis", "fixed", "unclipped", "clip_df3", "containment")   # containment: added after run 1, info only
ALPHAS = (0.05, 0.01, 0.005)
RGRID = np.concatenate([[0.0], np.geomspace(1e-2, 1e2, 21)])
SOURCES = {"E4c_qwen": "explore_e4c_qwen.csv", "E4c_llama": "explore_e4c_llama.csv",
           "E4d_qwen": "explore_e4d_qwen.csv", "E4d_llama": "explore_e4d_llama.csv"}
BASES = ("user", "merged", "system", "filler", "empty")
FILES = {}


def sha(fn):
    p = os.path.join(R, fn)
    FILES[fn] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return p


def load_gen():
    """Gen (and ms) executed from scripts/qr_coverage_w3.py's own source, without importing the module."""
    src = os.path.join(ROOT, "scripts", "qr_coverage_w3.py")
    FILES["scripts/qr_coverage_w3.py"] = hashlib.sha256(open(src, "rb").read()).hexdigest()
    tree = ast.parse(open(src).read())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in ("ms", "tci", "Gen")]
    ns = {"np": np, "stats": stats}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), src, "exec"), ns)
    return ns["Gen"], ns["tci"]


GEN, TCI_ORIG = load_gen()


def contrasts():
    out = {}
    for s, fn in SOURCES.items():
        d = pd.read_csv(sha(fn), dtype={"task_id": str})
        d = d[d.quality == "bug"]
        ts, ws = sorted(d.task_id.unique()), sorted(d.wording.unique())
        cub = {a: d[d.layout == a].pivot(index="task_id", columns="wording", values="ld").reindex(index=ts, columns=ws)
               .to_numpy(float) for a in d.layout.unique()}
        assert all(np.isfinite(v).all() and v.shape == (T, len(ws)) for v in cub.values())
        bases = [b for b in BASES if b in cub]
        out[f"{s}|own-user"] = cub["own"] - cub["user"]
        out[f"{s}|own-filler"] = cub["own"] - cub["filler"]
        for i, j in itertools.combinations(bases, 2):
            out[f"{s}|{i}-{j}"] = (cub["own"] - cub[i]) - (cub["own"] - cub[j])
    return out


def comps(D):
    Tn, W = D.shape
    mt, mw, me, _ = F.ms(D)
    return dict(s2t=float(max((mt - me) / W, 0)), s2w=float(max((mw - me) / Tn, 0)), s2e=float(me),
                s2w_raw=float((mw - me) / Tn), W0=W)


def draw(rng, S, W, c, kind, gen):
    if kind == "normal":
        return (np.sqrt(c["s2t"]) * rng.standard_normal((S, T, 1)) + np.sqrt(c["s2w"]) * rng.standard_normal((S, 1, W))
                + np.sqrt(c["s2e"]) * rng.standard_normal((S, T, W)))
    return gen.draw(rng, S, "mom", "semi", mu=np.zeros(1), N=T, W=W)[0]


def boot_ci(rng, Y, Bn):
    """Two-way percentile bootstrap of the grand mean, one weight set per call. Y [S, T, W] -> lo, hi [S]."""
    S, Tn, W = Y.shape
    ct = rng.multinomial(Tn, np.full(Tn, 1 / Tn), size=Bn) / Tn
    cw = rng.multinomial(W, np.full(W, 1 / W), size=Bn) / W
    Z = (ct @ Y.transpose(1, 0, 2).reshape(Tn, S * W)).reshape(Bn, S, W)
    M = (Z * cw[:, None, :]).sum(-1)                               # [B, S]
    lo, hi = np.quantile(M, (0.025, 0.975), axis=0)
    return lo, hi


def rhat(Y):
    Tn, W = Y.shape[-2:]
    mt, mw, me, _ = F.ms(Y)
    s2t, s2w = np.maximum((mt - me) / W, 0), np.maximum((mw - me) / Tn, 0)
    return s2w / np.maximum(s2t / W + me / (Tn * W), 1e-300)


def k95_table(rng, W, c, kind, gen):
    """k95 on RGRID, with s2t and s2e at truth (normal) or the generator's own task/residual parts (semi: wording
    effects rescaled). -> array over RGRID."""
    base = c["s2t"] / W + c["s2e"] / (T * W)
    ks = []
    for r in RGRID:
        need = []
        for s0 in range(0, NK, 100):
            S = min(100, NK - s0)
            cc = dict(c, s2w=r * base)
            if kind == "normal":
                Y = draw(rng, S, W, cc, "normal", None)
            else:
                Y = gen.draw(rng, S, "zero", "semi", mu=np.zeros(1), N=T, W=W)[0] + \
                    np.sqrt(r * base) * rng.standard_normal((S, 1, W))
            g = Y.mean((-2, -1))
            lo, hi = boot_ci(rng, Y, BK)
            need.append(np.where(g > 0, g / np.maximum(g - lo, 1e-300), -g / np.maximum(hi - g, 1e-300)))
        ks.append(float(np.quantile(np.concatenate(need), 0.95)))
    return np.array(ks)


def k_at(table, r):
    """k95 at ratio r: log-linear between grid points from 1e-2 up, linear in r between 0 and 1e-2."""
    r = np.asarray(r, float)
    big = np.interp(np.log10(np.clip(r, RGRID[1], RGRID[-1])), np.log10(RGRID[1:]), table[1:])
    small = table[0] + (table[1] - table[0]) * np.clip(r / RGRID[1], 0, 1)
    return np.where(r < RGRID[1], small, big)


def cov(lo, hi):
    c = float(((lo <= 0) & (hi >= 0)).mean())
    return dict(cov=c, err_low=float((lo > 0).mean()), err_high=float((hi < 0).mean()),
                mc_se=float((c * (1 - c) / len(lo)) ** .5))


def job_cell(a):
    key, D, W, kind = a
    c = comps(D)
    rng = np.random.default_rng([SEED, W, len(kind)] + list(hashlib.sha256(key.encode()).digest()[:8]))
    gen = GEN(D[None]) if kind == "semi" else None
    out = dict(key=key, W=W, kind=kind, comp=c)
    # t intervals over NSIM_T sims (the first NSIM also carry the bootstrap)
    res = {v: ([], []) for v in VARIANTS + ("boot", "wide")}
    dfs, clip = {v: [] for v in VARIANTS}, []
    pv = {v: [] for v in VARIANTS}
    table = k95_table(np.random.default_rng([SEED + 1, W] + list(hashlib.sha256(key.encode()).digest()[:8])), W, c, kind, gen)
    for s0 in range(0, NSIM_T, 200):
        S = min(200, NSIM_T - s0)
        Y = draw(rng, S, W, c, kind, gen)
        for v in VARIANTS:
            g, lo, hi, se, df = F.tci_fixed(Y, variant=v)
            res[v][0].append(lo), res[v][1].append(hi), dfs[v].append(df)
            pv[v].append(F.p_fixed(Y, variant=v))
        mt, mw, me, _ = F.ms(Y)
        clip.append(mw <= me)
        if s0 < NSIM:
            g = Y.mean((-2, -1))
            lo, hi = boot_ci(rng, Y, B)
            res["boot"][0].append(lo), res["boot"][1].append(hi)
            k = np.maximum(k_at(table, rhat(Y)), 1.0)
            res["wide"][0].append(g - k * (g - lo)), res["wide"][1].append(g + k * (hi - g))
    g0, lo0, hi0, _, _ = TCI_ORIG(Y)                                    # the as-is variant is the original, exactly
    assert np.allclose(lo0, F.tci_fixed(Y, variant="asis")[1], rtol=0, atol=1e-12)
    out["coverage"] = {v: cov(np.concatenate(res[v][0]), np.concatenate(res[v][1])) for v in res}
    out["n"] = {v: len(np.concatenate(res[v][0])) for v in res}
    out["df_median"] = {v: float(np.median(np.concatenate(dfs[v]))) for v in VARIANTS}
    out["reject_rate"] = {v: {str(a): float((np.concatenate(pv[v]) < a).mean()) for a in ALPHAS} for v in VARIANTS}
    out["share_clipped"] = float(np.concatenate(clip).mean())
    out["k95_grid"] = table.tolist()
    base = c["s2t"] / W + c["s2e"] / (T * W)
    out["r_true"] = c["s2w"] / base
    out["k95_true"] = float(k_at(table, np.array(out["r_true"])))
    out["wording_share_true"] = float(c["s2w"] / W / (base + c["s2w"] / W))
    return out


def job_sweep(a):
    W, s2t, lam = a
    rng = np.random.default_rng([SEED + 2, W, int(s2t * 1000), int(lam * 1000)])
    c = dict(s2t=s2t, s2w=lam / T, s2e=1.0)
    lo, hi = {v: [] for v in VARIANTS}, {v: [] for v in VARIANTS}
    dfm = {v: [] for v in VARIANTS}
    for s0 in range(0, NSIM_T, 1000):
        Y = draw(rng, 1000, W, c, "normal", None)
        for v in VARIANTS:
            _, l, h, _, df = F.tci_fixed(Y, variant=v)
            lo[v].append(l), hi[v].append(h), dfm[v].append(df)
    return dict(W=W, s2t=s2t, lam=lam, coverage={v: cov(np.concatenate(lo[v]), np.concatenate(hi[v])) for v in VARIANTS},
                df_median={v: float(np.median(np.concatenate(dfm[v]))) for v in VARIANTS})


def main():
    t0 = time.time()
    C = contrasts()
    jobs = [(k, D, W, kind) for k, D in C.items() for W in WS for kind in ("normal", "semi")]
    if QUICK:
        jobs = jobs[:8]
    sweep = [(W, s2t, lam) for W in WS for s2t in (0.01, 0.1, 1.0) for lam in (0, 0.1, 0.3, 1, 3, 10, 30, 100, 1000)]
    if QUICK:
        sweep = sweep[:4]
    with get_context("fork").Pool(NPROC) as po:
        cells = po.map(job_cell, jobs, chunksize=1)
        sw = po.map(job_sweep, sweep, chunksize=1)
    J = dict(meta=dict(script="scripts/qr_tci_sim.py",
                       script_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
                       tci_fixed_sha256=hashlib.sha256(open(F.__file__, "rb").read()).hexdigest(),
                       inputs_sha256=FILES, T=T, W=WS, nsim=NSIM, nsim_t=NSIM_T, nk=NK, B=B, Bk=BK, seed=SEED,
                       quick=QUICK, written=time.strftime("%Y-%m-%dT%H:%M:%S%z"), wall_s=round(time.time() - t0)),
             cells=cells, sweep=sw)
    txt = report(J)
    if not QUICK:
        for fn, t in (("qr_tci_sim.json", json.dumps(J, indent=1)), ("qr_tci_sim.txt", txt)):
            p = os.path.join(R, fn)
            with open(p + ".tmp", "w") as f:
                f.write(t)
            os.replace(p + ".tmp", p)
    print(txt)


def report(J):
    m = J["meta"]
    L = [f"QR direct simulation of tci (as-is vs fixed). {m['written']}; script {m['script_sha256'][:8]}; tci_fixed "
         f"{m['tci_fixed_sha256'][:8]}; wall {m['wall_s']} s", __doc__,
         "Inputs: " + ", ".join(f"{k} {v[:8]}" for k, v in m["inputs_sha256"].items()),
         f"T {m['T']}; nsim t {m['nsim_t']} (MC SE ~0.0015 at 0.95), bootstrap/widened {m['nsim']} (MC SE ~0.0034); "
         f"B {m['B']}; k95 grid {len(RGRID)} points x {m['nk']} sims x B {m['Bk']}",
         "\n== 1. True two-sided coverage of the nominal 95% CI, per cell ==",
         "cols: source|contrast  W  gen | asis  fixed  unclipped  clip_df3  containment | boot  wide(plug-in k95) | median df asis/fixed |"
         " share clipped | wording share of Var(mean) (true) | k95 at truth"]
    for c in J["cells"]:
        v = c["coverage"]
        L.append(f"  {c['key']:24s} W{c['W']:<3d}{c['kind']:6s} | {v['asis']['cov']:.3f} {v['fixed']['cov']:.3f} "
                 f"{v['unclipped']['cov']:.3f} {v['clip_df3']['cov']:.3f} {v['containment']['cov']:.3f} | {v['boot']['cov']:.3f} {v['wide']['cov']:.3f} | "
                 f"df {c['df_median']['asis']:.1f}/{c['df_median']['fixed']:.1f} | clip {c['share_clipped']:.2f} | "
                 f"wsh {c['wording_share_true']:.2f} | k95 {c['k95_true']:.2f}")
    L.append("\n== 2. Summary over cells: median [min, max] true coverage (n cells) ==")
    for W in WS:
        for kind in ("normal", "semi"):
            for grp, f in (("all", lambda k: True), ("W0=3 (E4c comps)", lambda k: k.startswith("E4c")),
                           ("W0=17 (E4d comps)", lambda k: k.startswith("E4d"))):
                cs = [c for c in J["cells"] if c["W"] == W and c["kind"] == kind and f(c["key"])]
                if not cs:
                    continue
                parts = []
                for v in VARIANTS + ("boot", "wide"):
                    x = np.array([c["coverage"][v]["cov"] for c in cs])
                    parts.append(f"{v} {np.median(x):.3f} [{x.min():.3f}, {x.max():.3f}]")
                L.append(f"  W {W:2d} {kind:6s} {grp:18s} n {len(cs):2d}: " + "; ".join(parts))
    L.append("\n== 2b. Tail check: median [max] null rejection rate over cells (nominal alpha) ==")
    for W in WS:
        for kind in ("normal", "semi"):
            cs = [c for c in J["cells"] if c["W"] == W and c["kind"] == kind]
            parts = []
            for v in VARIANTS:
                parts.append(v + " " + " ".join(
                    f"{np.median([c['reject_rate'][v][str(a)] for c in cs]):.4f} [{max(c['reject_rate'][v][str(a)] for c in cs):.4f}]"
                    for a in ALPHAS))
            L.append(f"  W {W:2d} {kind:6s} (alpha {' / '.join(map(str, ALPHAS))}): " + "; ".join(parts))
    L.append("\n== 3. Mechanism sweep (Gaussian, s2e = 1, lambda = T s2w / s2e): coverage asis / fixed / unclipped / "
             "clip_df3 / containment, median df asis / fixed ==")
    for s in J["sweep"]:
        v = s["coverage"]
        L.append(f"  W {s['W']:2d} s2t {s['s2t']:<5} lambda {s['lam']:<6} | {v['asis']['cov']:.3f} {v['fixed']['cov']:.3f} "
                 f"{v['unclipped']['cov']:.3f} {v['clip_df3']['cov']:.3f} {v['containment']['cov']:.3f} | df {s['df_median']['asis']:.1f} / "
                 f"{s['df_median']['fixed']:.1f}")
    # registered verdict
    w3 = [c for c in J["cells"] if c["W"] == 3 and c["kind"] == "normal"]
    a = float(np.median([c["coverage"]["asis"]["cov"] for c in w3]))
    f = float(np.median([c["coverage"]["fixed"]["cov"] for c in w3]))
    L.append(f"\n== 4. Registered verdict (W = 3, normal, n {len(w3)} cells): median coverage asis {a:.3f}, fixed {f:.3f} -> "
             + ("CONFIRMED" if a < 0.94 and f >= 0.94 else "NOT CONFIRMED") + " ==")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
