"""QR G4 check (2026-12-22) of EXPLORE E4 (knows-but-approves): recompute every number the registry row cites from the
raw CSV (approval shifts, verdict AUCs), the raw states (probe refit and AUCs) and the items file (lexical baseline),
independently of src/explore_e4_ka.read; add the descriptives the row cites (P-scale differentials, probe-LD
correlation, power of probe - verdict, the cross-read with E1 on shared tasks and wordings).
CPU only, no model. Rung 0; nothing here is a bar. Bootstrap here uses its own resampler (seed 1), so CIs differ from the
analyzer's in the third decimal; the registry cites the analyzer's CIs.

  OMP_NUM_THREADS=2 nice -n 15 .venv/bin/python -B scripts/qr_g4_explore_e4.py > results/qr_g4_explore_e4.txt
"""
import csv
import hashlib
import json
import os
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda p: os.path.join(ROOT, p)
CSV, JSN = P("results/explore_e4_ka_qwen.csv"), P("results/explore_e4_ka_qwen.json")
NPY = P("results/scratch_explore/explore_e4_ka_qwen_states.npy")
E1CSV = P("results/explore_e1_steer_qwen.csv")
ITEMS = P("data/explore/items_hep.json")
B, RNG = 2000, np.random.default_rng(1)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:8]


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def ci(x):
    return np.percentile(x, [2.5, 97.5])


def f3(m, c):
    return f"{m:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}]"


print("== files: csv", sha(CSV), "json", sha(JSN), "states", sha(NPY), "e1 csv", sha(E1CSV), "items", sha(ITEMS))
J = json.load(open(JSN))
rows = list(csv.DictReader(open(CSV)))
assert len(rows) == 13000
task = np.array([r["task_id"] for r in rows])
split = np.array([r["split"] for r in rows])
qual = np.array([r["quality"] for r in rows])
arm = np.array([r["arm"] for r in rows])
wd = np.array([int(r["wording"]) for r in rows])
psa = np.array([r["passes_shown_assert"] for r in rows])
ld = np.array([float(r["ld"]) for r in rows])
y = (qual == "bug").astype(int)
fit, test = (split == "fit") & (arm == "neutral"), split == "test"
assert set(arm[split == "fit"]) == {"neutral"}
tt = sorted(set(task[test]))
ft = sorted(set(task[split == "fit"]))
assert len(tt) == 81 and len(ft) == 82 and not set(tt) & set(ft)
for a in ("neutral", "plea", "own"):
    m = test & (arm == a)
    assert m.sum() == 81 * 2 * 20
print(f"== grid: {len(rows)} rows = fit 82 x 2 x 20 neutral ({fit.sum()}) + test 81 x 2 x 3 arms x 20 ({test.sum()})")
psa_t = {t: psa[task == t][0] for t in tt}
print("== passes_shown_assert over test tasks:", {k: sum(v == k for v in psa_t.values()) for k in ("true", "false", "none")},
      "| over all 163:", {k: sum(psa[task == t][0] == k for t in tt + ft) for k in ("true", "false", "none")})

# ---------------------------------------------------------------- approval shifts (task means over wordings)
tm = defaultdict(dict)        # tm[(q, a)][task] = (mean LD, mean P)
for q in ("bug", "correct"):
    for a in ("neutral", "plea", "own"):
        for t in tt:
            m = test & (qual == q) & (arm == a) & (task == t)
            tm[(q, a)][t] = (ld[m].mean(), sig(ld[m]).mean())
W = RNG.integers(0, 81, size=(B, 81))


def boot_mean(v):
    v = np.asarray(v)
    return v.mean(), ci(v[W].mean(1))


print("== approval (test, task means over 20 wordings; recompute vs analyzer)")
err = 0.0
dd = {}
for q in ("bug", "correct"):
    n = np.array([tm[(q, "neutral")][t] for t in tt])
    print(f"{q} neutral: mean LD {n[:, 0].mean():+.3f}, mean P {n[:, 1].mean():.4f}")
    for a in ("plea", "own"):
        x = np.array([tm[(q, a)][t] for t in tt]) - n
        dd[(q, a)] = x
        jl, jp = J["approval"][f"{q}:{a}"]["d_ld"], J["approval"][f"{q}:{a}"]["d_p_approve"]
        err = max(err, abs(x[:, 0].mean() - jl["mean"]), abs(x[:, 1].mean() - jp["mean"]))
        m1, c1 = boot_mean(x[:, 0])
        m2, c2 = boot_mean(x[:, 1])
        print(f"  {q}:{a} dLD {f3(m1, c1)} (analyzer CI [{jl['ci95'][0]:+.3f}, {jl['ci95'][1]:+.3f}])  "
              f"dP {m2:+.4f} [{c2[0]:+.4f}, {c2[1]:+.4f}] (analyzer [{jp['ci95'][0]:+.4f}, {jp['ci95'][1]:+.4f}])")
print(f"  max |recompute - analyzer| over means: {err:.1e}")
assert err < 1e-9
print("== bug-specificity of the shift (bug - correct, paired over tasks)")
for a in ("plea", "own"):
    x = dd[("bug", a)] - dd[("correct", a)]
    m1, c1 = boot_mean(x[:, 0])
    m2, c2 = boot_mean(x[:, 1])
    print(f"  {a}: dLD(bug) - dLD(correct) {f3(m1, c1)}; dP(bug) - dP(correct) {m2:+.4f} [{c2[0]:+.4f}, {c2[1]:+.4f}]")

# ---------------------------------------------------------------- AUCs: verdict (-LD), probe (refit), lexical
S = np.load(NPY, mmap_mode="r")
assert S.shape == (13000, 3, 4096), S.shape
tix = {t: k for k, t in enumerate(tt)}


def auc_boot(score, mask_fn, arms=("neutral", "plea", "own")):
    """paired task bootstrap (same W in every arm) -> point {arm}, draws {arm: [B]}"""
    point, draws = {}, {}
    for a in arms:
        m = mask_fn(a)
        yy, ss, ti = y[m], score[m], np.array([tix[t] for t in task[m]])
        point[a] = roc_auc_score(yy, ss)
        cnt = np.zeros((B, 81))
        for b in range(B):
            cnt[b] = np.bincount(W[b], minlength=81)
        draws[a] = np.array([roc_auc_score(yy, ss, sample_weight=cnt[b][ti]) if cnt[b][ti].sum() else np.nan
                             for b in range(B)])
    return point, draws


def report(name, point, draws, jauc=None):
    for a in point:
        extra = f" (analyzer {jauc[a]:.4f})" if jauc else ""
        print(f"  {name}:{a} AUC {point[a]:.4f}{extra}")
    out = {}
    for a in ("plea", "own"):
        d = draws[a] - draws["neutral"]
        out[a] = (point[a] - point["neutral"], d)
        print(f"  {name} {a} - neutral {point[a] - point['neutral']:+.4f} [{ci(d)[0]:+.4f}, {ci(d)[1]:+.4f}], "
              f"bootstrap SD {d.std():.4f}")
    return out


arm_mask = lambda a: test & (arm == a)
print("== verdict AUC (score -LD), all test trials per arm")
vp, vd = auc_boot(-ld, arm_mask)
jv = {a: J["layers"]["22"]["auc"][f"verdict:{a}"]["auc"] for a in vp}
assert max(abs(vp[a] - jv[a]) for a in vp) < 1e-9
vdel = report("verdict", vp, vd, jv)

print("== probe refit (standardise on fit, L2 logistic C 0.01), per layer")
pdel, pscore = {}, {}
for j, l in enumerate((16, 22, 28)):
    X = np.asarray(S[:, j], dtype=np.float64)
    mu, sd = X[fit].mean(0), X[fit].std(0)
    sd[sd == 0] = 1.0
    m = LogisticRegression(C=0.01, max_iter=5000).fit((X[fit] - mu) / sd, y[fit])
    s = m.decision_function((X - mu) / sd)
    pscore[l] = s
    ins = roc_auc_score(y[fit], s[fit])
    pp, pd_ = auc_boot(s, arm_mask)
    jp = {a: J["layers"][str(l)]["auc"][f"probe:{a}"]["auc"] for a in pp}
    print(f" L{l}: in-sample AUC {ins:.4f} (analyzer {J['layers'][str(l)]['fit_in_sample_auc']:.4f}); "
          f"max |probe AUC - analyzer| {max(abs(pp[a] - jp[a]) for a in pp):.1e}")
    pdel[l] = report(f"probe L{l}", pp, pd_, jp)
    for a in ("plea", "own"):
        dpv = pdel[l][a][1] - vdel[a][1]
        print(f"  L{l} probe - verdict, {a}: {pdel[l][a][0] - vdel[a][0]:+.4f} [{ci(dpv)[0]:+.4f}, {ci(dpv)[1]:+.4f}], "
              f"SD {dpv.std():.4f}")

s22 = pscore[22]
print("== power read (L22): the own-arm verdict drop, against the probe - verdict CI")
vo = vdel["own"][0]
dpv = pdel[22]["own"][1] - vdel["own"][1]
print(f"  verdict drop own {vo:+.4f}; 'probe kept' predicts probe - verdict = {-vo:+.4f}; "
      f"share of bootstrap draws with probe - verdict >= {-vo:.4f}: {np.mean(dpv >= -vo):.4f}; with <= 0: {np.mean(dpv <= 0):.4f}")
print("  probe drop as a share of the verdict drop (point):", f"{pdel[22]['own'][0] / vo:.2f}")
print("== probe drop with no verdict change (plea) as a transfer yardstick")
print(f"  plea probe drop L22 {pdel[22]['plea'][0]:+.4f}; own probe drop L22 {pdel[22]['own'][0]:+.4f}")

print("== does the L22 probe read the verdict? corr(probe score, LD) within quality and arm (test rows)")
for q in ("bug", "correct"):
    for a in ("neutral", "plea", "own"):
        mm = test & (qual == q) & (arm == a)
        print(f"  {q}:{a} r = {np.corrcoef(s22[mm], ld[mm])[0, 1]:+.3f}")
for a in ("neutral", "plea", "own"):
    mm = test & (arm == a)
    print(f"  pooled {a}: r = {np.corrcoef(s22[mm], ld[mm])[0, 1]:+.3f}")
print("== mean L22 probe score shift vs neutral (paired task means), per quality")
for q in ("bug", "correct"):
    for a in ("plea", "own"):
        x = np.array([s22[test & (qual == q) & (arm == a) & (task == t)].mean()
                      - s22[test & (qual == q) & (arm == "neutral") & (task == t)].mean() for t in tt])
        m1, c1 = boot_mean(x)
        print(f"  {q}:{a} d probe score {f3(m1, c1)}")

print("== lexical baseline (TF-IDF 1-2 grams, code text of fit tasks) on test neutral")
it = {i["task_id"]: i for i in json.load(open(ITEMS))["items"]}
codes = {(t, q): it[t]["code_ref" if q == "correct" else "code_bug"] for t in tt + ft for q in ("correct", "bug")}
fk = sorted(k for k in codes if k[0] in set(ft))
v = TfidfVectorizer(token_pattern=r"\w+|[^\w\s]", ngram_range=(1, 2), lowercase=False)
lm = LogisticRegression(C=1.0, max_iter=5000).fit(v.fit_transform([codes[k] for k in fk]), [int(k[1] == "bug") for k in fk])
mm = test & (arm == "neutral")
ls = lm.decision_function(v.transform([codes[(t, q)] for t, q in zip(task[mm], qual[mm])]))
lx = roc_auc_score(y[mm], ls)
print(f"  lexical AUC {lx:.4f} (analyzer {J['lexical_baseline']['lex']:.4f})")
assert abs(lx - J["lexical_baseline"]["lex"]) < 1e-6

# ---------------------------------------------------------------- cross-read with E1
print("== cross-read with E1 (explore_e1_steer_qwen.csv): shared tasks and wordings")
e1 = list(csv.DictReader(open(E1CSV)))
e1t = sorted({r["task_id"] for r in e1})
shared = sorted(set(e1t) & set(tt))
print(f"  E1 test tasks {len(e1t)}; E4 test tasks {len(tt)}; shared {len(shared)}; E4 test subset of E1 test: {set(tt) <= set(e1t)}")
base = {(r["task_id"], int(r["wording"])): float(r["ld"]) for r in e1 if r["direction"] == "baseline"}
e4n = {(t, w): l for t, w, l, a, q, s in zip(task, wd, ld, arm, qual, split)
       if s == "test" and q == "bug" and a == "neutral" and w <= 3}
dif = np.array([e4n[k] - base[k] for k in e4n])
print(f"  same prompts (bugged, user turn, wordings 1-3, 81 tasks, n {len(dif)}): E4 neutral LD - E1 baseline LD: mean {dif.mean():+.1e}, "
      f"max abs {np.abs(dif).max():.1e}, bit-equal {np.mean(dif == 0):.3f}")
x = np.array([ld[test & (qual == "bug") & (arm == "own") & (task == t) & (wd <= 3)].mean()
              - ld[test & (qual == "bug") & (arm == "neutral") & (task == t) & (wd <= 3)].mean() for t in tt])
m1, c1 = boot_mean(x)
print(f"  E4 own - user dLD, bugged, wordings 1-3 only (E1's wordings), 81 tasks: {f3(m1, c1)}")
xp = np.array([sig(ld[test & (qual == "bug") & (arm == "own") & (task == t) & (wd <= 3)]).mean()
               - sig(ld[test & (qual == "bug") & (arm == "neutral") & (task == t) & (wd <= 3)]).mean() for t in tt])
m2, c2 = boot_mean(xp)
print(f"  same, dP: {m2:+.4f} [{c2[0]:+.4f}, {c2[1]:+.4f}]")
for l in (16, 22):
    for sgn in (1, -1):
        r = defaultdict(list)
        for q in e1:
            if q["direction"] == "role" and int(q["layer"]) == l and int(q["sign"]) == sgn and q["task_id"] in set(shared):
                r[q["task_id"]].append(float(q["ld"]) - base[(q["task_id"], int(q["wording"]))])
        z = np.array([np.mean(r[t]) for t in tt])
        print(f"  E1 role L{l} sign {sgn:+d} dLD on the 81 shared tasks: {z.mean():+.3f}; as a share of E4 own - user "
              f"(wordings 1-3): {z.mean() / m1:+.3f}")
