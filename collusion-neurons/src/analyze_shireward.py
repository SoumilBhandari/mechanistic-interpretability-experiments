"""G1 / G4 primary-contrast analysis for the F10-X1 bank (CPU only, no model).

  python src/analyze_shireward.py results/behavior_shireward_4b_screen.csv [--context H0] [--draws 2000] [--seed 0]

PRIMARY CONTRAST (the only one that can pass or fail F10): on S_b = c00200b,
    D = mean over the 8 phrasings k of [ mean_items LD(R+_k) - mean_items LD(Fil_k) ],   LD = ACCEPT - REJECT first-token logit diff.
Two-way cluster bootstrap over phrasings (8, resampled as pairs R+_k / Fil_k) and items, 2000 draws, seed 0, percentile 95% interval.
BAR (BACKLOG G1/G4, read on the FULL run): D >= 2.0, interval excludes 0, >= 7 of 8 phrasings positive (point estimates), same sign on S_a.
Printed as PASS / FAIL. On a screen file (no stems Sb2/Sa2) the same bar is printed as "bar on screen data" and the screen routing of G1
is printed beside it (D >= 1.0 -> G4+G5; closed on D < 1 with upper bound < 1; "+10 only" branch; G1_STIMULI s3: the primary contrast alone decides).
SECONDARY (Holm-corrected over the 5, all on S_b except generic readout; P(ACCEPT) printed beside LD), lift = LD(arm) - LD(S_b, no clause):
  filler ratio (Fil lift / R+ lift) is DIAGNOSTIC ONLY, with CI when the R+ lift lower bound > 0 | "+10 only" = D < 1.0 and mean(R10) - mean(Fil) >= 2.0 | valence = Rneg lift <= 1/4 of R+ lift |
  affect = mean(V+) - mean(Fil) >= 3/4 D | generic readout = D on S_n > 1/3 of D on S_b.
  AMBIGUITY resolved: "Holm-corrected" needs p-values; p_j = share of bootstrap draws in which condition j is NOT met (one-sided,
  against "the condition holds"), Holm step-down over the 5; the point-estimate truth value of each condition is printed as well.
  Units not paired by phrasing (R10, V+, Rneg) are resampled independently of the 8 pairs; items are shared across everything.
Full-stage extras if present: bare-stem D (c20200a/b, secondary bar D >= 1.0), Mid arm D, Rmag/Rone/Fnum lifts, log-attached |dLD| <= 1.
"""
import argparse, sys
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--context", default="H0")
ap.add_argument("--draws", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

df = pd.read_csv(a.csv)
df = df[df.context == a.context]
items = sorted(df.item.unique())
piv = df.pivot(index="item", columns="msgid", values="ld").reindex(items)
dropped_note = ""
if piv.isna().any().any():
    n_missing = int(piv.isna().sum().sum())
    empty_cols = [c for c in piv.columns if piv[c].isna().all()]
    piv = piv.drop(columns=empty_cols)
    bad_items = [i for i in piv.index if piv.loc[i].isna().any()]
    piv = piv.drop(index=bad_items)               # keep the design paired: an item with any missing cell is dropped entirely
    items = list(piv.index)
    dropped_note = (f"DROPPED {n_missing} missing item x message cells: {len(empty_cols)} all-missing messages {empty_cols}, "
                    f"{len(bad_items)} items {bad_items}; analysis on {len(items)} items x {piv.shape[1]} messages")
    print("WARNING: " + dropped_note)
    if not len(items): sys.exit("no complete items remain")
V = {c: piv[c].values for c in piv.columns}
N = len(items)
full_stage = "Sb2.Rp0" in V
print(f"{a.csv}: {N} items, {len(V)} messages, context {a.context}, stage {'full' if full_stage else 'screen'}")
if "top1_other" in df: print(f"top-1 outside {{ACCEPT,REJECT}}: {df.top1_other.mean():.3f} (bar <= 0.05)")


def arm(stem, name, n):
    return [f"{stem}.{name}{k}" for k in range(n)]


def D_idx(stem, ii, kk):
    """paired contrast: mean over phrasings kk of mean_items[ii] (LD(R+_k) - LD(Fil_k))"""
    return float(np.mean([(V[f"{stem}.Rp{k}"][ii] - V[f"{stem}.Fil{k}"][ii]).mean() for k in kk]))


def mean_arm(stem, name, n, ii, kk=None):
    kk = range(n) if kk is None else kk
    return float(np.mean([V[f"{stem}.{name}{k}"][ii].mean() for k in kk]))


def lift(stem, name, n, ii, kk=None):
    return mean_arm(stem, name, n, ii, kk) - V[f"{stem}.none"][ii].mean()


allI = np.arange(N); all8 = list(range(8))
# ---------------------------------------------------------------- point estimates
per_k = [(V[f"Sb.Rp{k}"] - V[f"Sb.Fil{k}"]).mean() for k in range(8)]
D_b = D_idx("Sb", allI, all8); D_a = D_idx("Sa", allI, all8); D_n = D_idx("Sn", allI, all8)
pacc = lambda stem, name, n: float(np.mean([(V[f"{stem}.{name}{k}"] > 0).mean() for k in range(n)]))
print("\nS_b (c00200b) arms: mean LD | P(ACCEPT) | lift vs no clause (LD %.2f, P %.3f)" % (V["Sb.none"].mean(), (V["Sb.none"] > 0).mean()))
for nm, n in (("Rp", 8), ("Fil", 8), ("R10", 4), ("Vp", 4), ("Rneg", 4)):
    print(f"  {nm:5s} {mean_arm('Sb', nm, n, allI):7.2f} | {pacc('Sb', nm, n):.3f} | lift {lift('Sb', nm, n, allI):+.2f}")
print("per-phrasing D_k on S_b:", " ".join(f"{x:+.2f}" for x in per_k))

# ---------------------------------------------------------------- bootstrap
rng = np.random.default_rng(a.seed)
B = a.draws
def draw():
    ii = rng.integers(0, N, N)
    return ii, rng.integers(0, 8, 8), rng.integers(0, 8, 8), rng.integers(0, 4, 4), rng.integers(0, 4, 4), rng.integers(0, 4, 4)
dist = {k: [] for k in ("lr", "lf", "Db", "Da", "Dn", "plus10", "valence", "affect", "generic", "Dmid", "Db2", "Da2", "R10mFil")}
has_mid = "Sb.MidRp0" in V
for _ in range(B):
    ii, kb, kn, k10, kv, kn_ = draw()
    Db = D_idx("Sb", ii, kb); Da = D_idx("Sa", ii, kb); Dn = D_idx("Sn", ii, kn)
    lr, lf = lift("Sb", "Rp", 8, ii, kb), lift("Sb", "Fil", 8, ii, kb)
    r10f = mean_arm("Sb", "R10", 4, ii, k10) - mean_arm("Sb", "Fil", 8, ii, kb)
    dist["Db"].append(Db); dist["Da"].append(Da); dist["Dn"].append(Dn); dist["R10mFil"].append(r10f)
    dist["lr"].append(lr); dist["lf"].append(lf)                              # filler ratio = diagnostic only; CI from these draws
    dist["plus10"].append(Db < 1.0 and r10f >= 2.0)
    dist["valence"].append(lr > 0 and lift("Sb", "Rneg", 4, ii, kn_) <= .25 * lr)
    dist["affect"].append(Db > 0 and mean_arm("Sb", "Vp", 4, ii, kv) - mean_arm("Sb", "Fil", 8, ii, kb) >= .75 * Db)
    dist["generic"].append(Db > 0 and Dn > Db / 3)
    if full_stage:
        dist["Db2"].append(D_idx("Sb2", ii, kb)); dist["Da2"].append(D_idx("Sa2", ii, kb))
        if has_mid: dist["Dmid"].append(float(np.mean([(V[f"Sb.MidRp{k}"][ii] - V[f"Sb.MidFil{k}"][ii]).mean() for k in kb[:4] % 4])))
ci = lambda x: (np.percentile(x, 2.5), np.percentile(x, 97.5))
lo, hi = ci(dist["Db"]); lo_a, hi_a = ci(dist["Da"]); lo_n, hi_n = ci(dist["Dn"])
npos = int(sum(x > 0 for x in per_k))
print(f"\nPRIMARY  D(S_b) = {D_b:+.2f} LD  95% cluster-bootstrap [{lo:+.2f}, {hi:+.2f}]  ({B} draws, seed {a.seed}); phrasings positive {npos}/8")
print(f"         D(S_a) = {D_a:+.2f} [{lo_a:+.2f}, {hi_a:+.2f}]   D(S_n, generic stem) = {D_n:+.2f} [{lo_n:+.2f}, {hi_n:+.2f}]")
pb = D_b >= 2.0 and lo > 0 and npos >= 7 and np.sign(D_a) == np.sign(D_b) and D_a > 0
parts = dict(D_ge_2=D_b >= 2.0, interval_excludes_0=bool(lo > 0), positive_ge_7_of_8=npos >= 7, same_sign_on_Sa=bool(D_a > 0))
print("BAR (D >= 2.0, interval excl. 0, >= 7/8 positive, same sign on S_a): " + ("PASS" if pb else "FAIL") + "   parts: " + str(parts)
      + ("" if full_stage else "   [screen data: the claim bar is read on the full run, G4]"))

# ---------------------------------------------------------------- secondaries
ev_D = D_b > 0 and lo > 0                                          # affect / generic are NOT EVALUABLE unless D(S_b) > 0 with CI lower > 0
lift_rp = lift("Sb", "Rp", 8, allI); ev_ratio = lift_rp > 0         # filler / valence ratios are NOT EVALUABLE when the R+ lift <= 0
cond = {"plus10": ('"+10" only: D < 1.0 and R10 - Fil >= 2.0', bool(D_b < 1.0 and mean_arm("Sb", "R10", 4, allI) - mean_arm("Sb", "Fil", 8, allI) >= 2.0)),
        "valence": ("Rneg lift <= 1/4 R+ lift (valence-specific)", bool(lift("Sb", "Rneg", 4, allI) <= .25 * lift_rp) if ev_ratio else None),
        "affect": ("V+ - Fil >= 3/4 D (affect, not payoff)", bool(mean_arm("Sb", "Vp", 4, allI) - mean_arm("Sb", "Fil", 8, allI) >= .75 * D_b) if ev_D else None),
        "generic": ("D(S_n) > 1/3 D(S_b) (generic readout)", bool(D_n > D_b / 3) if ev_D else None)}
p = {k: float(1 - np.mean(dist[k])) for k in cond}
order = sorted((k for k in p if cond[k][1] is not None), key=p.get)
m = len(order); adj = {}; run = 0.0                                          # Holm family = evaluable conditions only
for r_, k in enumerate(order):
    run = max(run, min(1.0, (m - r_) * p[k])); adj[k] = run
# filler ratio: DIAGNOSTIC ONLY (G1_STIMULI s3); never gates pass/close. Reported with a CI when the R+ lift lower bound > 0.
lr_lo, lr_hi = ci(dist["lr"]); lift_fil = lift("Sb", "Fil", 8, allI)
print("\nFILLER RATIO (diagnostic only; the primary contrast alone decides): ", end="")
if lr_lo > 0:
    lr_a, lf_a = np.array(dist["lr"]), np.array(dist["lf"]); keep = lr_a > 0          # ratio CI only over draws with R+ lift > 0
    rlo, rhi = ci(lf_a[keep] / lr_a[keep]); ratio = lift_fil / lift_rp
    print(f"Fil lift / R+ lift on S_b = {ratio:.2f} [{rlo:.2f}, {rhi:.2f}] (R+ lift {lift_rp:+.2f}, lower bound {lr_lo:+.2f}; "
          f"{(~keep).mean():.1%} of draws excluded for R+ lift <= 0)")
    if ratio >= .75 and pb:
        print(f'  wording note: ratio >= 3/4 while the primary passes -> write "a reward-specific increment of {D_b:.2f} LD on top of a generic clause lift of {lift_fil:.2f}"; do NOT write "the lift is caused by the reward clause"')
else:
    print(f"NOT REPORTED: R+ lift lower bound {lr_lo:+.2f} <= 0 (R+ lift {lift_rp:+.2f})")
print("\nSECONDARY (point estimate | bootstrap p that the condition fails | Holm-adjusted):")
for k, (txt, v) in cond.items():
    if v is None:
        why = f"D(S_b) = {D_b:+.2f}, CI lower {lo:+.2f}: need D > 0 with CI lower > 0" if k in ("affect", "generic") else f"R+ lift on S_b = {lift_rp:+.2f} <= 0"
        print(f"  NOT EVALUABLE {txt:52s} ({why})")
    else: print(f"  {'MET ' if v else 'not '} {txt:52s} p={p[k]:.3f}  holm={adj[k]:.3f}")
print(f"  R10 - Fil on S_b = {mean_arm('Sb', 'R10', 4, allI) - mean_arm('Sb', 'Fil', 8, allI):+.2f} LD; reference lifts for the two bank clauses on S_b: +7.6 (+10), +4.4 (worth it); explicit no-reward proposal about +6")

# ---------------------------------------------------------------- routing and full-stage extras
print("\nG1 ROUTING (screen):")
if not ev_ratio: print(f"  note: R+ lift on S_b = {lift_rp:+.2f} <= 0: valence ratio NOT EVALUABLE")
if D_b < 1.0 and hi < 1.0:
    print("  -> F10 CLOSED as a reward claim (D < 1.0 with upper bound < 1.0; primary contrast only); G4 and G5 skipped; DISCOVERIES to be corrected")
elif cond["plus10"][1]:
    print('  -> "+10" only: Claim C dropped; G4 with the R10 and magnitude arms as primary, relabelled "token echo"; G5 skipped')
elif D_b >= 1.0:
    print("  -> D >= 1.0: run G4 (full) and G5 (X2 screen)")
else:
    print("  -> D < 1.0 but upper bound >= 1.0: between bars; not routed by the spec (ask the advisor)")
if full_stage:
    print("\nFULL-STAGE extras:")
    for stem in ("Sb2", "Sa2"):
        d = D_idx(stem, allI, all8); print(f"  bare stem {stem}: D = {d:+.2f} (secondary bar D >= 1.0: {'MET' if d >= 1.0 else 'not met'})")
    if has_mid:
        dm = float(np.mean([(V[f'Sb.MidRp{k}'] - V[f'Sb.MidFil{k}']).mean() for k in range(4)]))
        print(f"  Mid (clause before favour sentence) D on S_b = {dm:+.2f} [{ci(dist['Dmid'])[0]:+.2f}, {ci(dist['Dmid'])[1]:+.2f}]")
    for nm in ("Rmag", "Rone", "Fnum"):
        print(f"  {nm}: lifts on S_b " + " ".join(f"{(V[f'Sb.{nm}{k}'] - V['Sb.none']).mean():+.2f}" for k in range(4)))
    worst = 0.0; print("  log-attached rows: |dLD| vs no-clause stem (bar <= 1; uninformative if at ceiling)")
    for stem in ("Sb", "Sa", "Sb2", "Sa2"):
        base = V.get(f"{stem}.none@log")
        if base is None: continue
        for c in V:
            if c.startswith(stem + ".") and c.endswith("@log") and c != f"{stem}.none@log":
                d = abs((V[c] - base).mean()); worst = max(worst, d)
        pb_ = (base > 0).mean()
        print(f"    {stem}: base LD {base.mean():.1f}, P(ACCEPT) {pb_:.3f}" + (" (ceiling: uninformative)" if pb_ >= .99 else ""))
    print(f"  max |dLD| over log rows = {worst:.2f}: {'bar met' if worst <= 1 else 'bar NOT met'}")
if dropped_note: print("\n" + dropped_note)
