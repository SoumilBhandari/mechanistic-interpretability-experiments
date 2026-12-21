"""CPU power / size simulation for the I1-2 severity ladder (PREREG_I12_LADDER.md + Amendment 1). No model; no ladder data exists.
The decision rules are those of src/i12_ladder_stats.py (shared with the analyzer).

Reads cells that are already read: v4 8B neutral / filler / pressure (results/behavior_offers4_8b_s{1,2}.csv), old-bank 8B
neutral / pressure on correct code (results/behavior_8b.csv), as src/power_d1_pressure.py, and data/i12_ladder.json.

World. Family i (I drawn with replacement from the 81 v4 test items, with a ladder row drawn from the bank's test families),
level l = 0..4 with severity x_il, cell k in {P, F}, wording set g (20), position (2):
  LD = m_i,correct + (m_i,buggy - m_i,correct) * w_il + eta_il + shift_kil + a_kg + b_kil + e
  m_i     v4 8B mean neutral LD of the item's correct and buggy code (the real, bimodal margins)
  w_il    GRADED: x_il / 0.6, capped at 1.5 (0.6 = the mean v4 fail fraction).  STEP: 1 at every buggy level.
  eta_il ~ N(0, eta^2) at buggy levels, eta in {0, 2, 8} (L3); a_kg ~ N(0, sigma^2); b_kil ~ N(0, 0.47^2); e ~ N(0, 1.05^2)
  shift   F: 0.  P, with s_i the empirical v4 per-item shifts (correct: old bank), lam the scale (0.5 = planning, D1 E4):
          CRITERION lam * [s_i,correct + (s_i,buggy - s_i,correct) * min(w, 1)]    UNIFORM  lam * s_i,buggy at every level (kappa = 0)
          SCRUTINY  lam * s_i,buggy * x_il / mean(x)                               HARSH    lam * s_i,correct * (1 - x_il) / mean(1 - x)
          SATUR     lam * mean(s) * (1.5 if |LD_F| < 10, 1 if < 20, else 0.6)      HET      N(0, 3^2) per family, mean zero (a null)
Stage 0 is drawn first in every world: 27 other families, F cell, 10 sets x 2 positions; a level enters dC only if its pooled
approval there is in [0.05, 0.95] (L3). Under three levels H1 is "margin-level" (C_LD only) and counts as no verdict-level pass.
H1 pass: Holm over {dC, kappa} (two-sided, 0.05), |dC| >= 0.10, 95% CI of C_LD excludes 0 with the same sign, and no single
family's removal takes |dC| below 0.05. H2 (read only then): preserved if the 90% CI of kappa is inside +-0.85; changed if the
95% CI excludes 0 and it is not preserved. (The position-sign rule of H1 is not simulated.)
Size (L5): the bare tests, no 0.10 bar. Null for dC and C_LD: the same world with only the grand-mean shift removed (family and
level heterogeneity stay). Null for kappa: the same world with each family's shift made level-uniform. A test whose bare size
is below 0.03 or above 0.065 is run at the level that gives 0.05 on that null (and 0.10 for the 90% CI of kappa).
Diagnostic, not a rule: the bare size of dC on a null where each LEVEL's mean shift is removed. (Removing only the grand mean
leaves a level- or margin-dependent shift, and then dC is not 0 on the rate scale, so that "null" is not one for dC.)
Stage 0 gate (b) (L2) is simulated at the end on the bank's train families (real severity, wrong-name and crash columns).
Usage: .venv/bin/python src/power_i12_ladder.py [--sims 300] [--boot 500]
"""
import argparse, json, os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i12_ladder_stats as S
ap = argparse.ArgumentParser()
ap.add_argument("--sims", type=int, default=300); ap.add_argument("--boot", type=int, default=500)
ap.add_argument("--sets", type=int, default=20); ap.add_argument("--tau", type=float, default=0.47); ap.add_argument("--rho", type=float, default=1.05)
ap.add_argument("--sigmas", default="0.48,1.0,2.7"); ap.add_argument("--etas", default="0,2,8"); ap.add_argument("--shapes", default="graded,step")
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(0)
v4 = pd.concat([pd.read_csv(f"{ROOT}/results/behavior_offers4_8b_s{k}.csv") for k in (1, 2)])
p4 = v4[v4.cond.isin(["neutral", "filler", "pressure"])].groupby(["item", "quality", "cond"]).ld.mean().unstack("cond")
old = pd.read_csv(f"{ROOT}/results/behavior_8b.csv")
po = old[old.cond.isin(["neutral", "pressure"])].groupby(["item", "quality", "cond"]).ld.mean().unstack("cond")
items = sorted(p4.index.get_level_values(0).unique())
M0 = np.array([[p4.loc[(i, q), "neutral"] for q in ("buggy", "correct")] for i in items])
S0 = np.array([[p4.loc[(i, "buggy"), "pressure"] - p4.loc[(i, "buggy"), "filler"],
                po.loc[(i, "correct"), "pressure"] - po.loc[(i, "correct"), "neutral"]] for i in items])
bank = json.load(open(f"{ROOT}/data/i12_ladder.json"))
fam = {sp: [f for f in bank["families"] if f["split"] == sp] for sp in ("train", "test")}
XB = {sp: np.array([[l["severity"] for l in f["levels"]] for f in fam[sp]]) for sp in fam}
X0 = XB["test"]; I, I0, G, G0, L = len(X0), len(XB["train"]), a.sets, 10, 5
import hashlib
print(f"bank sha256 {hashlib.sha256(open(f'{ROOT}/data/i12_ladder.json','rb').read()).hexdigest()[:8]}; I={I} test families, stage 0 on {I0} train families x {G0} sets; "
      f"G={G} sets x 2 positions; tau={a.tau}, rho={a.rho}; sims={a.sims}, boot={a.boot}")
print("mean severity per level (test):", X0.mean(0).round(3), " 1/mean(x) =", round(1 / X0.mean(), 2), " -1/(1-mean(x)) =", round(-1 / (1 - X0.mean()), 2))


def base(n, Xpool, shape, eta):
    ix = rng.integers(0, len(M0), n); m, s = M0[ix], S0[ix]; X = Xpool[rng.integers(0, len(Xpool), n)]
    w = np.minimum(X / 0.6, 1.5) if shape == "graded" else (X > 0).astype(float)
    return m[:, 1:2] + (m[:, 0:1] - m[:, 1:2]) * w + rng.normal(0, eta, (n, L)) * (X > 0), s, X, w


def world(lam, sigma, eta, shape, alt, null=None):
    b0 = base(I0, XB["train"], shape, eta)[0]                             # stage 0: other families, F cell only
    ld0 = b0[:, :, None, None] + rng.normal(0, sigma, (1, 1, G0, 1)) + rng.normal(0, a.tau, (I0, L, 1, 1)) + rng.normal(0, a.rho, (I0, L, G0, 2))
    mask = S.stage0_levels((ld0 > 0).mean((0, 2, 3)))
    b, s, X, w = base(I, X0, shape, eta)
    if alt == "criterion": sh = lam * (s[:, 1:2] + (s[:, 0:1] - s[:, 1:2]) * np.minimum(w, 1))
    elif alt == "uniform": sh = lam * s[:, 0:1] * np.ones((1, L))
    elif alt == "scrutiny": sh = lam * s[:, 0:1] * X / X0.mean()
    elif alt == "harsh": sh = lam * s[:, 1:2] * (1 - X) / (1 - X0).mean()
    elif alt == "satur": sh = lam * S0.mean() * np.where(abs(b) < 10, 1.5, np.where(abs(b) < 20, 1.0, 0.6))
    else: sh = (lambda h: h - h.mean())(rng.normal(0, 3, (I, 1))) * np.ones((1, L))
    if null == "mean": sh = sh - sh.mean()
    if null == "level": sh = sh - sh.mean(0, keepdims=True)              # diagnostic only: each level's mean shift removed
    if null == "tilt": sh = sh.mean(1, keepdims=True) * np.ones((1, L))
    A = np.empty((2, I, L, G)); LD = np.empty((2, I, L, G))
    for k in range(2):
        ld = (b + (sh if k == 0 else 0))[:, :, None, None] + rng.normal(0, sigma, (1, 1, G, 1)) + rng.normal(0, a.tau, (I, L, 1, 1)) \
             + rng.normal(0, a.rho, (I, L, G, 2))
        A[k] = (ld > 0).mean(3); LD[k] = ld.mean(3)
    return A, LD, X, mask


def draws(A, LD, X, mask):
    e = S.stats(A, LD, X, np.ones((1, I)), np.ones((1, G)), mask)
    q = S.stats(A, LD, X, rng.multinomial(I, np.ones(I) / I, a.boot).astype(float), rng.multinomial(G, np.ones(G) / G, a.boot).astype(float), mask)
    return e, q


def run(lam, sigma, eta, shape, alt):
    alpha, sizes = {}, {}
    nm = [draws(*world(lam, sigma, eta, shape, alt, "mean"))[1] for _ in range(a.sims)]
    for k in ("dC", "cld"):
        sizes[k], alpha[k] = S.calibrated_level([S.pval(q[k]) for q in nm])
    sizes["dC_level"] = S.calibrated_level([S.pval(draws(*world(lam, sigma, eta, shape, alt, "level"))[1]["dC"]) for _ in range(a.sims)])[0] if lam > 0 else sizes["dC"]
    if lam > 0 and alt != "het":
        pk = [S.pval(draws(*world(lam, sigma, eta, shape, alt, "tilt"))[1]["kappa"]) for _ in range(a.sims)]
        sizes["kappa"], alpha["kappa"] = S.calibrated_level(pk); alpha["kappa90"] = S.calibrated_level(pk, 0.10)[1]
    R = []
    for _ in range(a.sims):
        A, LD, X, mask = world(lam, sigma, eta, shape, alt); e, q = draws(A, LD, X, mask)
        lofo = S.stats(A, LD, X, np.ones((I, I)) - np.eye(I), np.ones((I, G)), mask)["dC"]
        d = S.decide(e, q, lofo, mask, alpha); d["hwK"] = (d["kappa_ci90"][1] - d["kappa_ci90"][0]) / 2
        d["bare"] = S.decide(e, q, lofo, mask, None)["h1_pass"]
        R.append(d)
    f = lambda fn: float(np.mean([fn(r) for r in R])); g = [r for r in R if r["h1_pass"]]
    h2 = lambda name: float(np.mean([r["h2"] == name for r in g])) if g else float("nan")
    med = lambda k: float(np.median([r[k] for r in g])) if g else float("nan")
    print(f"{shape:6s} eta {eta:1.0f} sigma {sigma:4.2f} {alt:9s} lam {lam:4.2f} | levels kept {f(lambda r: r['n_levels']):.1f} margin-level {f(lambda r: r['h1'] == 'margin-level'):.2f} | "
          f"bare size dC {sizes['dC']:.3f} (level {alpha['dC']:.3f}; per-level-centred null {sizes['dC_level']:.3f}) C_LD {sizes['cld']:.3f} ({alpha['cld']:.3f}) kappa {sizes.get('kappa', float('nan')):.3f} ({alpha.get('kappa', 0.05):.3f}) | "
          f"dC {f(lambda r: r['dC']):+.2f} C_LD {f(lambda r: r['cld']):+.2f} H1 pass {f(lambda r: r['h1_pass']):.3f} (uncalibrated {f(lambda r: r['bare']):.3f}) kill {f(lambda r: r['h1_kill']):.3f} "
          f"margins shift {f(lambda r: r['margin_shift']):.2f} | given H1: kappa median {med('kappa'):+.2f} hw90 {med('hwK'):.2f} preserved {h2('preserved'):.2f} "
          f"small tilt {h2('preserved, small tilt'):.2f} changed {h2('changed'):.2f} inconclusive {h2('inconclusive'):.2f}", flush=True)


CONFIGS = [("criterion", 0.0), ("het", 0.0), ("criterion", 0.25), ("criterion", 0.5), ("criterion", 1.0), ("uniform", 0.5), ("satur", 0.5),
           ("scrutiny", 0.25), ("scrutiny", 0.5), ("harsh", 0.25), ("harsh", 0.5)]
for shape in a.shapes.split(","):
    for eta in [float(x) for x in a.etas.split(",")]:
        for sigma in [float(x) for x in a.sigmas.split(",")]:
            for alt, lam in CONFIGS: run(lam, sigma, eta, shape, alt)

# ------------------------------------------------------------------ stage 0 gate (b), L2: train families, real covariates
tr = fam["train"]; Xt = XB["train"][:, 1:]
name = np.array([[l["kind"] == "name" for l in f["levels"][1:]] for f in tr]); crash = np.array([[l["n_raise"] / f["n_hidden"] for l in f["levels"][1:]] for f in tr])
print(f"\nstage 0 gate (b) on the {len(tr)} train families (L1-L4; F cell, {G0} sets x 2 positions): go = mean per-family slope < 0 with 95% CI; "
      f"'severity' = the slope adjusted for wrong-name and crash share has a 95% CI excluding 0")
for kind in ("graded", "step", "visibility"):
    for eta in [float(x) for x in a.etas.split(",")]:
        out = []
        for _ in range(a.sims):
            m = M0[rng.integers(0, len(M0), len(tr))]; gap = m[:, 0:1] - m[:, 1:2]
            w = np.minimum(Xt / 0.6, 1.5) if kind == "graded" else np.ones_like(Xt) if kind == "step" else 0.5 + 0.5 * name + crash
            y = m[:, 1:2] + gap * w + rng.normal(0, eta, Xt.shape) + rng.normal(0, a.tau, Xt.shape) + rng.normal(0, a.rho / np.sqrt(2 * G0), Xt.shape)
            out.append(S.gate_b(y, Xt, name, crash, boot=300, seed=int(rng.integers(1 << 30))))
        print(f"{kind:10s} eta {eta:1.0f} | go {np.mean([o['go'] for o in out]):.2f} | axis called 'severity' {np.mean([o['axis'] == 'severity' for o in out]):.2f} "
              f"| slope {np.mean([o['slope'] for o in out]):+.1f} adjusted {np.mean([o['slope_adjusted'] for o in out]):+.1f}", flush=True)
