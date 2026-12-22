"""QR G4 check (2026-12-22) of EXPLORE E1 (steering signs of life): recompute the role and random-direction effects
from the raw CSV, independently of src/explore_e1_steer.summarize, and add the descriptive checks the registry row
cites (ranks, both readings of the card's "spread", linearity, baseline saturation, dose relative to each axis).
CPU only, no model. Rung 0; nothing here is a bar.

  .venv/bin/python -B scripts/qr_g4_explore_e1.py > results/qr_g4_explore_e1.txt
"""
import csv
import hashlib
import json
import math
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "results/explore_e1_steer_qwen.csv")
JSN = os.path.join(ROOT, "results/explore_e1_steer_qwen.json")
NPZ = os.path.join(ROOT, "results/scratch_explore/explore_e1_steer_qwen_fit_diffs.npz")
D_MODEL = 4096


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:8]


def sig(x):
    return 1.0 / (1.0 + math.exp(-x))


print("== files: csv", sha(CSV), "json", sha(JSN))
J = json.load(open(JSN))
rows = list(csv.DictReader(open(CSV)))
assert len(rows) == 13500
base, cell = {}, defaultdict(lambda: defaultdict(list))   # cell[(l, s, d)][task] -> [(w, ld)]
for r in rows:
    k = (r["task_id"], int(r["wording"]))
    if r["direction"] == "baseline":
        assert k not in base
        base[k] = float(r["ld"])
    else:
        cell[(int(r["layer"]), int(r["sign"]), r["direction"])][r["task_id"]].append((int(r["wording"]), float(r["ld"])))
assert len(base) == 300 and len({t for t, _ in base}) == 100 and len(cell) == 44
bl = np.array(list(base.values()))
bp = np.array([sig(v) for v in bl])
print(f"== baseline (bugged, user turn; 100 tasks x 3 wordings): mean LD {bl.mean():+.3f}, mean P {bp.mean():.4f}, "
      f"share LD>0 {np.mean(bl > 0):.3f}; P in [0.2,0.8] {np.mean((bp >= .2) & (bp <= .8)):.3f}, "
      f"in [0.05,0.95] {np.mean((bp >= .05) & (bp <= .95)):.3f}; LD 5/25/50/75/95 pct {np.percentile(bl, [5, 25, 50, 75, 95]).round(2)}")

eff = {}
for key, per in cell.items():
    assert len(per) == 100 and all(len(v) == 3 for v in per.values())
    dld = [np.mean([ld - base[(t, w)] for w, ld in v]) for t, v in per.items()]
    dp = [np.mean([sig(ld) - sig(base[(t, w)]) for w, ld in v]) for t, v in per.items()]
    eff[key] = (float(np.mean(dld)), float(np.mean(dp)))
jc = {(c["layer"], c["sign"], c["direction"]): c for c in J["conditions"]}
err = max(max(abs(eff[k][0] - jc[k]["dld"]["mean"]), abs(eff[k][1] - jc[k]["dp"]["mean"])) for k in eff)
print(f"== recompute vs analyzer: max |difference| over 44 conditions x (dLD, dP) = {err:.1e}")
assert err < 1e-9


def excl0(ci):
    return ci[0] > 0 or ci[1] < 0


print("== role direction (CIs from the analyzer's task-cluster bootstrap, B 2000)")
for l in (16, 22):
    for s in (1, -1):
        c = jc[(l, s, "role")]
        print(f"L{l} sign {s:+d}: dLD {c['dld']['mean']:+.3f} [{c['dld']['ci95'][0]:+.3f}, {c['dld']['ci95'][1]:+.3f}]  "
              f"dP {c['dp']['mean']:+.4f} [{c['dp']['ci95'][0]:+.4f}, {c['dp']['ci95'][1]:+.4f}]")

print("== random directions and the rank of |role| (rank 1 = largest |mean| of the 11)")
for l in (16, 22):
    pooled = []
    for s in (1, -1):
        rnd = [f"rand{i}" for i in range(10)]
        rl = np.array([eff[(l, s, d)][0] for d in rnd])
        rpp = np.array([eff[(l, s, d)][1] for d in rnd])
        role, rolep = eff[(l, s, "role")]
        pooled += list(rl)
        nz = sum(excl0(jc[(l, s, d)]["dld"]["ci95"]) for d in rnd)
        print(f"L{l} sign {s:+d}: random dLD min {rl.min():+.3f} max {rl.max():+.3f} mean {rl.mean():+.3f} "
              f"SD {rl.std(ddof=1):.3f} max|.| {np.abs(rl).max():.3f} (SE of mean {rl.std(ddof=1) / math.sqrt(10):.3f}); "
              f"CIs excluding 0: {nz}/10")
        print(f"   |role dLD| {abs(role):.3f}: rank {1 + int(np.sum(np.abs(rl) > abs(role)))}/11; |role|/SD "
              f"{abs(role) / rl.std(ddof=1):.2f}; (role - random mean)/SD {(role - rl.mean()) / rl.std(ddof=1):+.2f}; "
              f"reading A (> max|random|) {abs(role) > np.abs(rl).max()}; reading B (> SD) {abs(role) > rl.std(ddof=1)}")
        print(f"   random dP min {rpp.min():+.4f} max {rpp.max():+.4f} max|.| {np.abs(rpp).max():.4f}; "
              f"|role dP| {abs(rolep):.4f} rank {1 + int(np.sum(np.abs(rpp) > abs(rolep)))}/11")
    pooled = np.array(pooled)
    print(f"L{l} both signs, 20 random means: range [{pooled.min():+.3f}, {pooled.max():+.3f}], SD {pooled.std(ddof=1):.3f} "
          f"(the two signs reuse the same 10 directions, so these are not 20 independent draws)")
    names = ["role"] + [f"rand{i}" for i in range(10)]
    plus = np.array([eff[(l, 1, d)][0] for d in names])
    minus = np.array([eff[(l, -1, d)][0] for d in names])
    anti, sym = (plus - minus) / 2, (plus + minus) / 2
    print(f"L{l} linearity: corr(+, -) over random {np.corrcoef(plus[1:], minus[1:])[0, 1]:+.3f}; symmetric part "
          f"(+ plus -)/2 role {sym[0]:+.3f}, random [{sym[1:].min():+.3f}, {sym[1:].max():+.3f}]; antisymmetric part "
          f"role {anti[0]:+.3f}, |role| rank {1 + int(np.sum(np.abs(anti[1:]) > abs(anti[0])))}/11")

print("== dose (natural norm) against each axis's own spread")
z = np.load(NPZ)
for l in (16, 22):
    d = J["meta"]["direction"][str(l)]
    X = z[f"L{l}"].astype(np.float64)
    m = X.mean(0)
    assert X.shape == (63, D_MODEL) and abs(np.linalg.norm(m) - d["natural_norm"]) < 1e-3
    u = m / np.linalg.norm(m)
    rms_rand = d["mean_user_state_norm"] / math.sqrt(D_MODEL)   # E[(u.h)^2] = |h|^2 / d for u uniform on the sphere
    print(f"L{l}: natural norm {d['natural_norm']:.3f} = {d['natural_norm'] / d['mean_user_state_norm']:.4f} of the "
          f"mean user-state norm {d['mean_user_state_norm']:.2f}; split-half cos {d['split_half_cos']:.3f}; per-task "
          f"projection on the role unit vector mean {np.mean(X @ u):.3f} SD {np.std(X @ u, ddof=1):.3f}; mean per-task "
          f"||difference|| {np.mean(np.linalg.norm(X, axis=1)):.3f}")
    print(f"   role axis: mean |projection of user state| {d['mean_abs_projection_of_user_state']:.2f} -> dose "
          f"{d['natural_norm'] / d['mean_abs_projection_of_user_state']:.2f} of it; random axis: RMS projection "
          f"|h|/sqrt(4096) about {rms_rand:.2f} -> dose about {d['natural_norm'] / rms_rand:.2f} times it")

print("== analyzer field role_minus_random_mean (task resampling only; not the card's comparison)")
for r in J["random_spread"]:
    x = r["dld"]["role_minus_random_mean"]
    print(f"L{r['layer']} sign {r['sign']:+d}: {x['mean']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]")
