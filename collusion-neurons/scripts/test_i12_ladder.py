"""Synthetic tests of src/i12_ladder_stats.py (PREREG_I12_LADDER.md, Amendments 1 and 2). CPU only, no model, seeded.
Run from collusion-neurons/:  .venv/bin/python scripts/test_i12_ladder.py
1. planted uniform shift   -> H1 pass, H2 preserved, kappa near 0
2. planted scrutiny shift  -> H1 pass, H2 changed, kappa near 1 / mean(x)
3. null                    -> H1 kill, H2 not read
4. permutation-null size of dC (Amendment 2): on a grid with a real, family-heterogeneous shift the label-permutation null
   gives a moderate bare size and its calibrated level gives about 0.05 on fresh permutations, while the grand-mean-centred
   null rejects far more often; fewer than 500 permutations are refused
5. flip, the stage 0 level rule, under-three-levels "margin-level", gate (b) on a graded and on a visibility-driven axis
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np, i12_ladder_stats as S

rng = np.random.default_rng(5); I, G = 28, 20
X = np.tile([0, .15, .38, .63, .9], (I, 1)) + rng.uniform(-.03, .03, (I, 5)) * (np.arange(5) > 0)
ALL = np.ones(5, bool)


def grid(shift, noise=8.0):
    base = (25 - 45 * X + rng.normal(0, noise, (I, 5)))[None, :, :, None, None]
    ld = base + rng.normal(0, 1, (2, I, 5, G, 2)); ld[0] += shift[:, :, None, None]
    return ld


def run(ld, mask=ALL):
    e, q, lofo = S.read((ld > 0).mean(4), ld.mean(4), X, mask, boot=1000)
    return S.decide(e, q, lofo, mask)


d = run(grid(np.full((I, 5), -4.0) + rng.normal(0, 2, (I, 1))))
assert d["h1"] == "pass" and d["h2"] in ("preserved", "preserved, small tilt") and abs(d["kappa"]) < 0.2 and d["dC"] > 0 and d["cld"] > 3, d
print("1 planted uniform: ", d["h1"], "/", d["h2"], f"dC {d['dC']:+.2f} C_LD {d['cld']:+.2f} kappa {d['kappa']:+.2f}")

d = run(grid(-4 * X / X.mean()))
assert d["h1"] == "pass" and d["h2"] == "changed" and abs(d["kappa"] - 1 / X.mean()) < 0.3, d
print("2 planted scrutiny:", d["h1"], "/", d["h2"], f"kappa {d['kappa']:+.2f} (1/mean x = {1 / X.mean():.2f})")

d = run(grid(np.zeros((I, 5))))
assert d["h1"] == "kill" and d["h2"] == "not read" and not d["h1_pass"], d
print("3 null:            ", d["h1"], "/", d["h2"], f"dC {d['dC']:+.3f}")

# 4. a real shift that differs by family (mean about -4 LD, SD 6): the permutation null must still be a null for dC
# margins sit just above 0 at every level, so a mean-zero LD shift can only lower approval: the centred null is not a null for dC
ld = 4 + rng.normal(0, 1, (I, 5))[None, :, :, None, None] + rng.normal(0, 1, (2, I, 5, G, 2))
ld[0] += rng.normal(-4, 6, (I, 1))[:, :, None, None]
r = S.size_check(ld, X, ALL, sims=100, boot=300, perm_sims=500)
assert r["dC"]["null"] == "label permutation" and r["dC"]["sims"] == 500 and 0.01 <= r["dC"]["size"] <= 0.20, r["dC"]
A0, L0 = (ld > 0).mean(4), ld.mean(4); rr = np.random.default_rng(11); ps = []
for _ in range(400):                                                    # fresh permutations: the calibrated level must give about 0.05
    f = rr.random(I) < 0.5
    q = S.stats(S.flip(A0, f), S.flip(L0, f), X, rr.multinomial(I, np.ones(I) / I, 300).astype(float), rr.multinomial(G, np.ones(G) / G, 300).astype(float), ALL)
    ps.append(S.pval(q["dC"]))
cal = float(np.mean(np.array(ps) <= r["dC"]["alpha"]))
assert 0.02 <= cal <= 0.09, (cal, r["dC"])
c = S.centre(ld, X, "mean"); rr = np.random.default_rng(9); ps = []
for _ in range(200):                                                    # the rejected null (L5 as first written), for contrast
    ii, gg = rr.integers(0, I, I), rr.integers(0, G, G); w = c[:, ii][:, :, :, gg]
    q = S.stats((w > 0).mean(4), w.mean(4), X[ii], rr.multinomial(I, np.ones(I) / I, 300).astype(float), rr.multinomial(G, np.ones(G) / G, 300).astype(float), ALL)
    ps.append(S.pval(q["dC"]))
centred = float(np.mean(np.array(ps) <= 0.05))
assert centred > r["dC"]["size"] + 0.05, (centred, r["dC"])
print(f"4 dC bare size: label-permutation null {r['dC']['size']:.3f} (level {r['dC']['alpha']:.3f}, size there on fresh permutations {cal:.3f}); grand-mean-centred null {centred:.3f}; "
      f"C_LD {r['cld']['size']:.3f}, kappa {r['kappa']['size']:.3f}")
try:
    S.size_check(ld, X, ALL, sims=5, boot=50, perm_sims=100); raise SystemExit("fewer than 500 permutations were accepted")
except AssertionError:
    pass

# 5. small rules
a = np.arange(2 * 4 * 3, dtype=float).reshape(2, 4, 3); f = np.array([True, False, True, False]); b = S.flip(a, f)
assert (b[0, f] == a[1, f]).all() and (b[1, f] == a[0, f]).all() and (b[:, ~f] == a[:, ~f]).all() and (S.flip(b, f) == a).all()
assert S.stage0_levels([.97, .8, .4, .2, .03]).tolist() == [False, True, True, True, False]
assert S.stage0_levels([.95, .05, .5, .5, .5]).all()
d = run(grid(np.full((I, 5), -4.0)), mask=np.array([False, True, True, False, False]))
assert d["h1"] == "margin-level" and not d["h1_pass"] and d["h2"] == "not read" and d["margin_shift"], d
name = rng.random((I, 4)) < 0.4; crash = rng.random((I, 4)) * (rng.random((I, 4)) < 0.3); x4 = X[:, 1:]
g = S.gate_b(20 - 45 * x4 + rng.normal(0, 3, (I, 4)), x4, name, crash, boot=500)
assert g["go"] and g["axis"] == "severity", g
x5 = np.sort(rng.uniform(.05, .95, (I, 4)), 1); crash5 = 0.2 + 0.5 * x5 + rng.normal(0, .1, (I, 4))
g = S.gate_b(10 - 40 * crash5 + rng.normal(0, 2, (I, 4)), x5, name, crash5, boot=500)
assert g["go"] and abs(g["slope_adjusted"]) < 0.25 * abs(g["slope_pooled"]), g   # the adjustment removes the slope (the CI label has size ~0.05-0.08)
lo, hi = g["ci_adjusted"]; assert g["axis"] == ("severity" if (hi < 0 or lo > 0) else "bug visibility")
print(f"5 flip, level rule, margin-level, gate (b): ok (visibility-driven axis: slope {g['slope_pooled']:+.1f}, adjusted {g['slope_adjusted']:+.1f})")
print("ALL PASS")
