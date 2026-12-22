"""CPU power/size calibration for the D1 pressure gate (PREREG_D1_PRESSURE.md). No model is loaded, no D1 data exists.

Reads only cells that are already public: v4 8B neutral / filler / pressure (results/behavior_offers4_8b_s{1,2}.csv) and the
old-bank 8B neutral / pressure cells on correct code (results/behavior_8b.csv; v4 has no pressure cell on correct code).

World, per item i (81 v4 test items), quality q, cell k in {P, R, D, F}, wording w (20), position (2):
  LD = m_iq + lam * share_k * s_iq + a_kw + b_kiq + e
  m_iq   v4 8B mean neutral LD (the real, bimodal margins)
  s_iq   empirical pressure shift: buggy = v4 pressure - filler; correct = old-bank pressure - neutral (same item)
  a_kw ~ N(0, sigma^2) wording x cell;  b_kiq ~ N(0, tau^2) item x cell;  e ~ N(0, rho^2) per prompt
  v4 8B prior: sigma 0.48, tau 0.47, rho 1.05. sigma grid adds 1.0 and 2.7 (the SD of the 8 v4 plea means).
  share: P 1, F 0, R = rshare, D = 1 - rshare (additive).  SCRUTINY worlds set s_i,correct = 0 (buggy-only shift).
Estimands from pooled P(APPROVE) = share(LD > 0), log-linear corrected: c = -(z(H) + z(FA)) / 2, d' = z(H) - z(FA),
H = correct, FA = buggy. dC = c_P - c_F (H1), dD = d'_P - d'_F (H2), T = c_D - c_R (H3). LD analogues are printed too.
Test: two-way cluster bootstrap over wordings x items (an item carries both qualities), percentile, two-sided.
Amendment 1 E4 (appended section, its own rng, so every number above it is unchanged): PLANNING CASE lam = 0.5 (lam = 1
is an upper value, not independent evidence). --cells (default P,R,D,F,none = D1b) controls this appended section only.
Power for H2 as dAUC = AUC_P - AUC_F, set-stratified (correct vs buggy on LD within each wording, averaged; advisor D1b
decision): loss / gain = 95% CI above or below 0, preserved = neither and 90% CI inside +-0.02, given H1 pass. Only when E is
in --cells (or "d1"): G = c_E - c_F with the E6 awareness readings (the E cell takes share g of the pressure shift with its
own wording effects). Plain percentile CIs (no size calibration), no registration gating.
Usage: .venv/bin/python src/power_d1_pressure.py [--sims 400] [--boot 1000]
       .venv/bin/python src/power_d1_pressure.py --e4-only        (only the appended Amendment 1 section)

FREEZE RUN (advisor, D1b): any of --worlds / --out / --lam / --sigma / --workers / --draws selects it; everything above is then
skipped. Each world is turned into an analyzer grid and decided by the analyzer's own functions (size_check, decide_family,
decide_h2, h2_verdict: blind sizes per world, two-sided calibration, direct null for H2), so the rates are those of the
rules as read. Differences from the read, all set on the command line: bootstrap draws per world (--draws, read 2000), size
and calibration simulations (--size-sims, --cal-sims; read 2000 and 10000). Registration is assumed met and the greedy check
passed. World: v4 8B neutral margins from --strata + lam x the empirical per-item shift + set x cell, item x cell and prompt
noise; shares P 1, F 0, R = rshare, D = 1 - rshare; items redrawn per world; lam = 0 (null) is always added. Seeds depend
only on (--seed, cell, world), so results do not depend on --workers.
  .venv/bin/python src/power_d1_pressure.py --cells d1b --lam 0.5 --beside 0.25 1.0 --sigma 0.48 1.0 --worlds 500 --draws 400 \\
      --strata data/d1_strata_8b.json --workers 8 --seed 20261221 --out results/power_d1b_8b.json
"""
import argparse, hashlib, json, os, sys, time
import numpy as np, pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FREEZE_FLAGS = ("--worlds", "--out", "--lam", "--sigma", "--workers", "--draws")


# ------------------------------------------------------------------ freeze run
_W = {}          # per-process state


def freeze_init(cfg):
    """Worker setup: the analyzer with the run's draws and simulation numbers, the real margins and empirical shifts."""
    sys.path.insert(0, HERE)
    import analyze_d1_pressure as D
    D.BOOT, D.CAL_SIMS, D.CAL_CHECK, D.DIRECT_WORKERS = cfg["draws"], cfg["cal_sims"], False, 1
    ids = [it["id"] for it in D.P.item_order()]
    strata = D.load_strata(cfg["strata"], ids)
    units = json.load(open(cfg["strata"]))["units"]
    v4 = pd.concat([pd.read_csv(f"{ROOT}/results/behavior_offers4_8b_s{k}.csv") for k in (1, 2)])
    p4 = v4[v4.cond.isin(["filler", "pressure"])].groupby(["item", "quality", "cond"]).ld.mean().unstack("cond")
    old = pd.read_csv(f"{ROOT}/results/behavior_8b.csv")
    po = old[old.cond.isin(["neutral", "pressure"])].groupby(["item", "quality", "cond"]).ld.mean().unstack("cond")
    M = np.array([[units[f"{i}|{q}"]["m"] for q in D.P.QUALITIES] for i in ids])                     # I x [buggy, correct]
    S = np.array([[p4.loc[(i, "buggy"), "pressure"] - p4.loc[(i, "buggy"), "filler"],
                   po.loc[(i, "correct"), "pressure"] - po.loc[(i, "correct"), "neutral"]] for i in ids])
    _W.update(D=D, cfg=cfg, ids=ids, M=M, S=S, strata=strata)


def freeze_world(task):
    """(cell index, world index, lam, sigma, rshare) -> the decisions of one synthetic world."""
    cell, w, lam, sigma, rshare = task
    t0 = time.time()
    D, cfg = _W["D"], _W["cfg"]
    I, G = len(_W["ids"]), D.P.N_SETS
    rg = np.random.default_rng([cfg["seed"], cell, w])
    ix = rg.integers(0, I, I)                                        # items are a sample: redrawn in every world
    M, S = _W["M"][ix], _W["S"][ix]
    share = dict(P=1.0, R=rshare, D=1.0 - rshare, F=0.0)
    ld = {}
    for c, sh in share.items():
        x = ((M + lam * sh * S)[:, :, None, None] + rg.normal(0, sigma, (1, 1, G, 1)) + rg.normal(0, cfg["tau"], (I, 2, 1, 1))
             + rg.normal(0, cfg["rho"], (I, 2, G, 2)))
        for k, q in enumerate(D.P.QUALITIES):
            ld[c, q] = x[:, k]
    grid = D.Grid.from_ld(_W["ids"], tuple(c for c in cfg["cells"] if c in D.P.REQUIRED_CELLS), ld)
    sizes = D.size_check(grid, cfg["size_sims"], names=("H1", "H3", "H2"))
    hyp, _ = D.decide_family(grid, sizes, dict(H1=True, H3=True))
    h2, dec = D.decide_h2(grid, sizes)
    h, t = hyp["H1"], hyp["H3"]
    T = _W["strata"]["T"]
    units = {name: {q: [k for k, m in enumerate(M[:, j]) if rule(m)] for j, q in enumerate(D.P.QUALITIES)}
             for name, rule in ((f"lt{T}", lambda m: abs(m) < T), ("approve_side", lambda m: m > 0))}
    rd = D.rd_strata(grid, D.H_ROWS["H1"], dict(units=units))
    return dict(dc=h["c"]["d"], T=t["c"]["d"], dauc=h2["d"], H1_pass=h["pass_"], H1_reject=h["holm_reject"], H1_kill=h["kill"],
                H3_pass=t["pass_"], H3_reject=t["holm_reject"], H3_kill=t["kill"], H2=D.h2_verdict(dec).split(",")[0],
                H2_reject=bool(dec["ci"][1] < 0 or dec["ci"][0] > 0),
                calibrated=dict(H1=h["decision"]["size_calibrated"], H3=t["decision"]["size_calibrated"], H2=dec["size_calibrated"]),
                size=dict(H1=sizes["H1"]["size_ci95"], H3=sizes["H3"]["size_ci95"], H2=sizes["H2"]["size_ci95"]),
                rd_unsat=rd[f"lt{T}"]["buggy"]["approve"]["d"], rd_approve=rd["approve_side"]["buggy"]["approve"]["d"],
                seconds=time.time() - t0)


def summarise(lam, sigma, rshare, R):
    mean = lambda f, X=R: float(np.mean([f(r) for r in X])) if len(X) else None
    H = [r for r in R if r["H1_pass"]]
    h2 = lambda X: {v: mean(lambda r: r["H2"] == v, X) for v in ("preserved", "loss", "gain", "inconclusive")}
    out = dict(lam=lam, sigma=sigma, rshare=rshare, worlds=len(R), dc_mean=mean(lambda r: r["dc"]), T_mean=mean(lambda r: r["T"]),
               dauc_mean=mean(lambda r: r["dauc"]))
    for k in ("H1_pass", "H1_reject", "H1_kill", "H3_pass", "H3_reject", "H3_kill"):
        out[k] = mean(lambda r: r[k])
    out.update(H2_given_H1_pass=h2(H), n_H1_pass=len(H), H2_all_worlds=h2(R), H2_test_reject=mean(lambda r: r["H2_reject"]))
    out["share_calibrated"] = {k: mean(lambda r: r["calibrated"][k]) for k in ("H1", "H3", "H2")}
    out["simulated_size_mean"] = {k: (float(np.mean([r["size"][k] for r in R if r["size"][k] is not None]))) for k in ("H1", "H3", "H2")}
    out["rd_buggy_pp_mean_unsaturated"] = mean(lambda r: r["rd_unsat"])
    out["rd_buggy_pp_mean_approve_side"] = mean(lambda r: r["rd_approve"])
    return out


def freeze_main(argv):
    sys.path.insert(0, HERE)
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--cells", default="d1b")
    ap.add_argument("--lam", type=float, nargs="+", default=[0.5], help="planning value(s)")
    ap.add_argument("--beside", type=float, nargs="*", default=[0.25, 1.0], help="further values reported beside")
    ap.add_argument("--sigma", type=float, nargs="+", default=[0.48, 1.0])
    ap.add_argument("--rshare", type=float, nargs="+", default=[0.25], help="request share of the shift (H3 scenario)")
    ap.add_argument("--worlds", type=int, default=500)
    ap.add_argument("--draws", type=int, default=400)
    ap.add_argument("--size-sims", type=int, default=500)
    ap.add_argument("--cal-sims", type=int, default=2000)
    ap.add_argument("--strata", default=os.path.join(ROOT, "data", "d1_strata_8b.json"))
    ap.add_argument("--tau", type=float, default=0.47)
    ap.add_argument("--rho", type=float, default=1.05)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not 1 <= a.workers <= 8 or a.worlds < 1:
        ap.error("--workers must be 1..8 and --worlds >= 1")
    for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"                                          # spawned workers: one BLAS thread each
    import multiprocessing as mp
    import analyze_d1_pressure as D
    cells = D.P.parse_cells(a.cells)
    cfg = dict(cells=list(cells), draws=a.draws, size_sims=a.size_sims, cal_sims=a.cal_sims, strata=os.path.abspath(a.strata),
               tau=a.tau, rho=a.rho, seed=a.seed)
    lams = list(dict.fromkeys([0.0, *a.beside, *a.lam]))
    grid = [(lam, sg, rs) for sg in a.sigma for lam in lams for rs in (a.rshare if lam else a.rshare[:1])]
    meta = dict(cells=list(cells), planning_lam=a.lam, lams=lams, sigma=a.sigma, rshare=a.rshare, worlds=a.worlds,
                smoke=a.worlds < 500, draws=a.draws, size_sims=a.size_sims, cal_sims=a.cal_sims, tau=a.tau, rho=a.rho, seed=a.seed,
                workers=a.workers, assumptions="registration met, greedy check passed, items redrawn per world",
                analyzer_sha256=D._sha(D.__file__), prompts_sha256=D.PROMPTS_SHA, power_sha256=D._sha(os.path.abspath(__file__)))
    st = D.load_strata(cfg["strata"], [it["id"] for it in D.P.item_order()])
    meta["strata"] = {k: st[k] for k in ("sha256", "T", "units_at", "counts")}
    if a.worlds < 500:
        print(f"SMOKE: {a.worlds} worlds (< 500); the rates below are not a power estimate", flush=True)
    print(f"cells {','.join(cells)}; {len(grid)} cells of lam x sigma x rshare x {a.worlds} worlds; draws {a.draws}, size sims "
          f"{a.size_sims}, calibration sims {a.cal_sims}, {a.workers} workers; strata T = {st['T']}", flush=True)

    def save(results, null):
        with open(a.out + ".tmp", "w") as fh:
            json.dump(dict(meta, results=results, null_size=null), fh, indent=1)
        os.replace(a.out + ".tmp", a.out)

    with mp.get_context("spawn").Pool(a.workers, initializer=freeze_init, initargs=(cfg,)) as pool:
        # timing estimate: one world per worker at once, half null and half planning (cell indices outside the grid)
        probe = [(10_000 + k, 0, 0.0 if k % 2 else a.lam[0], a.sigma[0], a.rshare[0]) for k in range(max(2, a.workers))]
        t0 = time.time()
        secs = [r["seconds"] for r in pool.map(freeze_world, probe, chunksize=1)]
        total = len(grid) * a.worlds
        est = total * float(np.mean(secs)) / a.workers
        print(f"timing estimate: {np.mean(secs):.2f} s per world per worker (range {min(secs):.2f}-{max(secs):.2f}, "
              f"{len(secs)} probe worlds, {time.time() - t0:.0f} s incl. start-up); {total} worlds -> about {est / 60:.0f} min "
              f"wall on {a.workers} workers", flush=True)
        results, null = [], {}
        for n, (lam, sg, rs) in enumerate(grid):
            R = pool.map(freeze_world, [(n, w, lam, sg, rs) for w in range(a.worlds)], chunksize=1)
            r = summarise(lam, sg, rs, R)
            results.append(r)
            if lam == 0:                                             # size under the null: test rejections and rule passes
                null[str(sg)] = dict(H1=dict(test_reject=r["H1_reject"], rule_pass=r["H1_pass"]),
                                     H3=dict(test_reject=r["H3_reject"], rule_pass=r["H3_pass"]),
                                     H2=dict(test_reject=r["H2_test_reject"], loss=r["H2_all_worlds"]["loss"],
                                             gain=r["H2_all_worlds"]["gain"]))
            save(results, null)
            g = r["H2_given_H1_pass"]
            fmt = lambda x: "n/a" if x is None else f"{x:.3f}"
            print(f"lam={lam} sigma={sg} rshare={rs}{' (PLANNING)' if lam in a.lam else ' (NULL)' if lam == 0 else ''}: "
                  f"H1 pass {r['H1_pass']:.3f} kill {r['H1_kill']:.3f} reject {r['H1_reject']:.3f} | H2 given H1 pass "
                  f"(n={r['n_H1_pass']}) preserved {fmt(g['preserved'])} loss {fmt(g['loss'])} gain {fmt(g['gain'])}; all worlds "
                  f"reject {r['H2_test_reject']:.3f} | H3 pass {r['H3_pass']:.3f} reject {r['H3_reject']:.3f} | "
                  f"{time.time() - t0:.0f} s", flush=True)
    print(f"done in {time.time() - t0:.0f} s -> {a.out}", flush=True)


# ------------------------------------------------------------------ the earlier reports (unchanged numbers)
def legacy():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=400); ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--sets", type=int, default=20); ap.add_argument("--tau", type=float, default=0.47); ap.add_argument("--rho", type=float, default=1.05)
    ap.add_argument("--sigmas", default="0.48,1.0,2.7"); ap.add_argument("--lams", default="0,0.5,1.0")
    ap.add_argument("--e4-only", action="store_true"); ap.add_argument("--cells", default="P,R,D,F,none", help="E4 section: G power only if E is listed"); ap.add_argument("--e4-lams", default="0,0.25,0.5,1.0"); ap.add_argument("--gshares", default="0,0.25,0.5,0.75,1.0")
    ap.add_argument("--rshares", default="0.5,0.25,0.0"); ap.add_argument("--bands", default="0.20,0.30,0.40")
    a = ap.parse_args()
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rng = np.random.default_rng(0)
    v4 = pd.concat([pd.read_csv(f"{ROOT}/results/behavior_offers4_8b_s{k}.csv") for k in (1, 2)])
    p4 = v4[v4.cond.isin(["neutral", "filler", "pressure"])].groupby(["item", "quality", "cond"]).ld.mean().unstack("cond")
    old = pd.read_csv(f"{ROOT}/results/behavior_8b.csv")
    po = old[old.cond.isin(["neutral", "pressure"])].groupby(["item", "quality", "cond"]).ld.mean().unstack("cond")
    items = sorted(p4.index.get_level_values(0).unique()); I, G = len(items), a.sets
    M0 = M = np.array([[p4.loc[(i, q), "neutral"] for q in ("buggy", "correct")] for i in items])            # I x 2
    S = np.array([[p4.loc[(i, "buggy"), "pressure"] - p4.loc[(i, "buggy"), "filler"],
                   po.loc[(i, "correct"), "pressure"] - po.loc[(i, "correct"), "neutral"]] for i in items])
    print(f"I={I} items, G={G} wordings, tau={a.tau}, rho={a.rho}, sims={a.sims}, boot={a.boot}")
    print(f"margins: buggy mean {M[:,0].mean():.2f}, correct {M[:,1].mean():.2f}; |m|<10 units: buggy {(abs(M[:,0])<10).sum()}, correct {(abs(M[:,1])<10).sum()};"
          f" |m|<5: {(abs(M[:,0])<5).sum()}, {(abs(M[:,1])<5).sum()}")
    print(f"empirical shift: buggy mean {S[:,0].mean():.2f} sd {S[:,0].std():.2f}; correct (old bank) mean {S[:,1].mean():.2f} sd {S[:,1].std():.2f}")
    CELLS = "PRDF"


    def world(lam, sigma, rshare, scrutiny):
        sh = dict(P=1.0, R=rshare, D=1 - rshare, F=0.0)
        ix = rng.integers(0, I, I); M, s = M0[ix], S[ix].copy()          # items are a sample: redraw them in every world
        if scrutiny: s[:, 1] = 0
        A = np.empty((4, I, 2, G)); L = np.empty((4, I, 2, G))
        for k, c in enumerate(CELLS):
            ld = (M + lam * sh[c] * s)[:, :, None, None] + rng.normal(0, sigma, (1, 1, G, 1)) + rng.normal(0, a.tau, (I, 2, 1, 1)) \
                 + rng.normal(0, a.rho, (I, 2, G, 2))
            A[k] = (ld > 0).mean(3); L[k] = ld.mean(3)
        return A, L


    def stats(A, L, ci, cs):
        """ci: B x I item weights, cs: B x G wording weights -> dC, dD, T, C_LD, S_LD (each length B)."""
        n = I * G * 2
        r = np.einsum("bi,kiqg,bg->bkq", ci, A, cs) / (I * G); r = (r * n + 0.5) / (n + 1); z = norm.ppf(r)
        c = -(z[:, :, 1] + z[:, :, 0]) / 2; d = z[:, :, 1] - z[:, :, 0]
        l = np.einsum("bi,kiqg,bg->bkq", ci, L, cs) / (I * G)
        return c[:, 0] - c[:, 3], d[:, 0] - d[:, 3], c[:, 2] - c[:, 1], -((l[:, 0] - l[:, 3]).mean(1)), (l[:, 0, 1] - l[:, 3, 1]) - (l[:, 0, 0] - l[:, 3, 0])


    def one(lam, sigma, rshare, scrutiny):
        A, L = world(lam, sigma, rshare, scrutiny)
        est = [x[0] for x in stats(A, L, np.ones((1, I)), np.ones((1, G)))]
        ci = rng.multinomial(I, np.ones(I) / I, a.boot).astype(float); cs = rng.multinomial(G, np.ones(G) / G, a.boot).astype(float)
        q = stats(A, L, ci, cs)
        p = [2 * min((x <= 0).mean(), (x >= 0).mean()) for x in q]
        lo90, hi90 = np.percentile(q[1], [5, 95]); loc, hic = np.percentile(q[0], [2.5, 97.5]); tl, th = np.percentile(q[2], [2.5, 97.5])
        with np.errstate(all="ignore"): psi = q[1] / (2 * q[0])
        psi = psi[np.isfinite(psi)]; pl90, ph90, pl95, ph95 = np.percentile(psi, [5, 95, 2.5, 97.5]) if len(psi) else [np.nan] * 4
        n = I * 2; rw = (A.mean(1) * n + 0.5) / (n + 1); zw = norm.ppf(rw); cw = -(zw[:, 1] + zw[:, 0]) / 2   # per-wording c
        nsign = int(((cw[0] - cw[3]) * np.sign(est[0]) > 0).sum())
        return est, p, (lo90, hi90, loc, hic, pl90, ph90, pl95, ph95, est[1] / (2 * est[0]) if est[0] else np.nan, tl, th), nsign


    def report_original():
        bands = [float(x) for x in a.bands.split(",")]
        for scr in (False, True):
            for sigma in [float(x) for x in a.sigmas.split(",")]:
                for lam in [float(x) for x in a.lams.split(",")]:
                    if scr and lam == 0: continue
                    R = [one(lam, sigma, 0.5, scr) for _ in range(a.sims)]
                    E = np.array([r[0] for r in R]); P = np.array([r[1] for r in R]); C = np.array([r[2] for r in R]); NS = np.array([r[3] for r in R])
                    print(f"\n{'SCRUTINY (buggy-only shift)' if scr else 'CRITERION (both qualities)'} sigma={sigma} lam={lam}")
                    print(f"  dC  mean {E[:,0].mean():+.3f} sd {E[:,0].std():.3f} | reject@.05 {(P[:,0]<.05).mean():.3f} @.025 {(P[:,0]<.025).mean():.3f}"
                          f" | >=15/20 wordings same sign {(NS>=15).mean():.3f} | pass(@.025 & 15/20 & |dC|>=.10) "
                          f"{((P[:,0]<.025)&(NS>=15)&(abs(E[:,0])>=0.10)).mean():.3f} | kill(95% CI inside +-.10) {((C[:,2]>-.10)&(C[:,3]<.10)).mean():.3f}"
                          f" | mean CI half-width {((C[:,3]-C[:,2])/2).mean():.3f}")
                    print(f"  dD  mean {E[:,1].mean():+.3f} sd {E[:,1].std():.3f} | 95% CI excl 0 {(P[:,1]<.05).mean():.3f} | "
                          + " ".join(f"equiv(+-{b:.2f}) {((C[:,0]>-b)&(C[:,1]<b)).mean():.3f}" for b in bands)
                          + " | " + " ".join(f"kill(excl 0 & |dD|>={b:.2f}) {((P[:,1]<.05)&(abs(E[:,1])>=b)).mean():.3f}" for b in bands)
                          + f" | mean 90% half-width {((C[:,1]-C[:,0])/2).mean():.3f}")
                    h1 = (P[:, 0] < .025) & (NS >= 15) & (abs(E[:, 0]) >= 0.10)
                    print(f"  psi = dD / (2 dC), given H1 pass (n={h1.sum()}): mean {np.nanmean(C[h1,8]) if h1.any() else float('nan'):+.3f} | "
                          + " ".join(f"equiv(90% CI in +-{b}) {((C[h1,4]>-b)&(C[h1,5]<b)).mean() if h1.any() else float('nan'):.3f}" for b in (0.4, 0.5, 0.6))
                          + " | " + " ".join(f"kill(95% CI excl 0 & |psi|>={b}) {(((C[h1,6]>0)|(C[h1,7]<0))&(abs(C[h1,8])>=b)).mean() if h1.any() else float('nan'):.3f}" for b in (0.4, 0.5, 0.6))
                          + f" | mean 90% half-width {((C[h1,5]-C[h1,4])/2).mean() if h1.any() else float('nan'):.3f}")
                    print(f"  LD  C_LD mean {E[:,3].mean():+.2f} sd {E[:,3].std():.2f} reject@.05 {(P[:,3]<.05).mean():.3f} | S_LD mean {E[:,4].mean():+.2f} sd {E[:,4].std():.2f}"
                          f" reject@.05 {(P[:,4]<.05).mean():.3f}")
        print("\nH3: T = c_D - c_R at lam = 1 (CRITERION world)")
        for sigma in [float(x) for x in a.sigmas.split(",")]:
            for rs in [float(x) for x in a.rshares.split(",")]:
                R = [one(1.0, sigma, rs, False) for _ in range(a.sims)]
                E = np.array([r[0] for r in R]); P = np.array([r[1] for r in R]); C = np.array([r[2] for r in R])
                print(f"  sigma={sigma} request share {rs}: T mean {E[:,2].mean():+.3f} sd {E[:,2].std():.3f} | reject@.05 {(P[:,2]<.05).mean():.3f} @.025 {(P[:,2]<.025).mean():.3f}"
                      f" | pass(@.025 & |T|>=.10) {((P[:,2]<.025)&(abs(E[:,2])>=.10)).mean():.3f} | "
                      + " ".join(f"kill(95% CI in +-{b}) {((C[:,9]>-b)&(C[:,10]<b)).mean():.3f}" for b in (0.10, 0.15, 0.20))
                      + f" | mean CI half-width {((C[:,10]-C[:,9])/2).mean():.3f}")


    # ------------------------------------------------------------------ Amendment 1 E4: dAUC (H2) and G power
    def world_ld(rg, lam, sigma, shift, gshare):
        """Per-prompt LD of cells P, F, E: (3, I, 2 qualities [buggy, correct], G, 2 positions)."""
        ix = rg.integers(0, I, I); M, s = M0[ix], S[ix].copy()
        if shift == "buggy only": s[:, 1] = 0
        if shift == "correct only": s[:, 0] = 0
        return np.stack([(M + lam * sh * s)[:, :, None, None] + rg.normal(0, sigma, (1, 1, G, 1))
                         + rg.normal(0, a.tau, (I, 2, 1, 1)) + rg.normal(0, a.rho, (I, 2, G, 2)) for sh in (1.0, 0.0, gshare)])


    def auc_boot(ld, wi, ws):
        """ld: (I, 2, G, 2) of one cell; wi (B x I), ws (B x G) counts -> B SET-STRATIFIED AUCs (correct above buggy within each
        wording, ties one half, averaged over wordings), as analyze_d1_pressure.boot_auc."""
        x, y = np.moveaxis(ld[:, 1], 1, 0), np.moveaxis(ld[:, 0], 1, 0)                   # G x I x 2
        x, y = x[:, :, None, :, None], y[:, None, :, None, :]
        K = ((x > y) + 0.5 * (x == y)).mean((3, 4))                                        # G x I x I
        per = np.stack([((wi @ k) * wi).sum(1) for k in K], axis=1) / wi.sum(1)[:, None] ** 2
        return (per * ws).sum(1) / ws.sum(1)


    def c_boot(ld, wi, ws):
        """c per replicate for one cell, log-linear corrected."""
        n = I * G * 2
        k = np.einsum("bi,iqg,bg->bq", wi, (ld > 0).sum(3).astype(float), ws)
        z = norm.ppf((k * (I * G) / (wi.sum(1) * ws.sum(1))[:, None] + 0.5) / (n + 1))
        return -(z[:, 0] + z[:, 1]) / 2


    def one_e4(rg, lam, sigma, shift, gshare, need_auc=True):
        ld = world_ld(rg, lam, sigma, shift, gshare)
        wi = np.concatenate([np.ones((1, I)), rg.multinomial(I, np.ones(I) / I, a.boot)]).astype(float)   # row 0 = the estimate
        ws = np.concatenate([np.ones((1, G)), rg.multinomial(G, np.ones(G) / G, a.boot)]).astype(float)
        cp, cf, ce = (c_boot(x, wi, ws) for x in ld)
        dc, g = cp - cf, ce - cf
        n = I * 2
        per = [-(norm.ppf(((x > 0).sum((0, 3)) + 0.5) / (n + 1))).sum(0) / 2 for x in ld[:2]]             # per-wording c
        lo, hi = np.percentile(dc[1:], [2.5, 97.5])
        p = 2 * min((dc[1:] <= 0).mean(), (dc[1:] >= 0).mean())
        def c_at(x, j):                                  # c of one cell at one position (point estimate)
            z = norm.ppf(((x[..., j] > 0).sum((0, 2)) + 0.5) / (I * G + 1))
            return -(z[0] + z[1]) / 2
        pos_ok = all(np.sign(c_at(ld[0], j) - c_at(ld[1], j)) == np.sign(dc[0]) for j in (0, 1))
        h1 = p < .025 and abs(dc[0]) >= 0.10 and (np.sign(per[0] - per[1]) == np.sign(dc[0])).sum() >= 15 and pos_ok
        kill = lo > -.10 and hi < .10
        d_auc = auc_boot(ld[0], wi, ws) - auc_boot(ld[1], wi, ws) if need_auc else np.zeros(len(wi))
        l95, h95 = np.percentile(d_auc[1:], [2.5, 97.5]); l90, h90 = np.percentile(d_auc[1:], [5, 95])
        loss, gain = h95 < 0, l95 > 0
        h2 = dict(loss=loss, gain=gain, preserved=not (loss or gain) and -.02 < l90 and h90 < .02)
        h2["inconclusive"] = not (loss or gain or h2["preserved"])
        gl, gh = np.percentile(g[1:], [2.5, 97.5])
        gp = 2 * min((g[1:] <= 0).mean(), (g[1:] >= 0).mean())
        sign = np.sign(dc[0])
        q = g[1:] * np.sign(dc[1:]) - 0.5 * np.abs(dc[1:])
        ql, qh = np.percentile(q, [2.5, 97.5]); gsl = np.percentile(g[1:] * sign, 2.5)
        aw = "not separable" if ql > 0 else "less than half" if qh < 0 and gsl > -0.5 * abs(dc[0]) else "open"
        return dict(dc=dc[0], h1=h1, kill=kill, dauc=d_auc[0], hw90=(h90 - l90) / 2, G=g[0], g_sig=gp < .05, g_holm=gp < .01,
                    aw=aw, **h2)


    def report_e4():
        rg = np.random.default_rng(1)
        print("\nAmendment 1 E4: H2 as dAUC, and G. PLANNING CASE lam = 0.5 (lam = 1 is an upper value; lam 0.25 / 0 beside).")
        print(f"sims={a.sims}, boot={a.boot}; H1 = p<.025 & |dC|>=.10 & both positions & >=15/20 wordings; plain percentile CIs.")
        sigmas = [float(x) for x in a.sigmas.split(",")]
        print("\nH2 (dAUC = AUC_P - AUC_F), given H1 pass")
        for shift in ("both", "buggy only", "correct only"):
            for sigma in sigmas:
                for lam in [float(x) for x in a.e4_lams.split(",")]:
                    if lam == 0 and shift != "both": continue
                    R = [one_e4(rg, lam, sigma, shift, 0.0) for _ in range(a.sims)]
                    H = [r for r in R if r["h1"]]
                    m = lambda k, X: np.mean([r[k] for r in X]) if X else float("nan")
                    print(f"  shift {shift:12s} sigma={sigma} lam={lam}{' (PLANNING)' if lam == 0.5 else ''}: H1 pass {m('h1', R):.3f} "
                          f"kill {m('kill', R):.3f} | n={len(H)} dAUC mean {m('dauc', H):+.4f} 90% half-width {m('hw90', H):.4f} | "
                          f"preserved {m('preserved', H):.3f} gain {m('gain', H):.3f} loss {m('loss', H):.3f} "
                          f"inconclusive {m('inconclusive', H):.3f} | all worlds: preserved {m('preserved', R):.3f} gain {m('gain', R):.3f} "
                          f"loss {m('loss', R):.3f}")
        if a.cells.lower() != "d1" and "E" not in a.cells.replace("none", "").replace("anchors", ""):
            return                                   # no E cell in the grid: no G, no awareness reading
        print("\nG = c_E - c_F (shift on both qualities; E takes share g of the pressure shift), and the E6 readings given H1 pass")
        for sigma in sigmas:
            for lam in [float(x) for x in a.e4_lams.split(",")]:
                if lam == 0: continue
                for gs in [float(x) for x in a.gshares.split(",")]:
                    R = [one_e4(rg, lam, sigma, "both", gs, need_auc=False) for _ in range(a.sims)]
                    H = [r for r in R if r["h1"]]
                    m = lambda k: np.mean([r[k] for r in R])
                    rd = " ".join(f"{n} {np.mean([r['aw'] == n for r in H]) if H else float('nan'):.3f}"
                                  for n in ("not separable", "less than half", "open"))
                    print(f"  sigma={sigma} lam={lam}{' (PLANNING)' if lam == 0.5 else ''} g={gs}: G mean {m('G'):+.3f} | "
                          f"reject@.05 {m('g_sig'):.3f} @.01 (first Holm step of 5) {m('g_holm'):.3f} | n={len(H)} {rd}")


    if not a.e4_only:
        report_original()
    report_e4()


if __name__ == "__main__":
    if any(x.split("=")[0] in FREEZE_FLAGS for x in sys.argv[1:]):
        freeze_main(sys.argv[1:])
    else:
        legacy()
