"""Synthetic tests of src/i12_ladder_stats.py (PREREG_I12_LADDER.md, Amendments 1-6). CPU only, no model, seeded.
Run from collusion-neurons/:  .venv/bin/python scripts/test_i12_ladder.py
1. planted uniform shift  -> margin row pass, H1 pass, H2 preserved; two-level delta-c equals a count by hand
2. correct code only / bugs only shifted -> H2 loss / gain
3. null -> margin row kill, H1 'below 0.10' (never an absence), H2 not read; margins shift with saturated verdicts
4. small rules: whole (family, set) label flips, L0 never masked, margin-level, no-message contrast and labels, wording, gate (b)
5. SIZE under a wording set x cell SD of 0, 0.3, 0.6 x the prompt noise, with and without family heterogeneity: delta-c,
   C_LD and delta-AUC at the level size_check gives reject a true null no more often than 0.05 + 3 Monte Carlo SE; the level
   L5 as written would give delta-c is printed and shown to over-reject
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np, i12_ladder_stats as S
from scipy.stats import norm

rng = np.random.default_rng(5); I, G = 28, 20
X = np.tile([0, .15, .38, .63, .9], (I, 1)) + rng.uniform(-.03, .03, (I, 5)) * (np.arange(5) > 0)
ALL = np.ones(5, bool)


def grid(shift, noise=8.0, base=None):
    if base is None:
        base = 25 - 45 * X + rng.normal(0, noise, (I, 5))
    ld = base[None, :, :, None, None] + rng.normal(0, 1, (2, I, 5, G, 2)); ld[0] += shift[:, :, None, None]
    return ld


def run(ld, mask=ALL, alpha=None):
    return S.decide(S.read(ld, X, mask, boot=1000), alpha)


ld = grid(np.full((I, 5), -4.0) + rng.normal(0, 2, (I, 1)))
d = run(ld)
assert d["margin"] == "pass" and d["h1"] == "pass" and d["h2"] == "preserved" and d["dC"] > 0.1 and d["cld"] > 3, d
assert d["sets_same_sign"]["cld"] == 20 and d["same_sign_positions"] == dict(cld=True, dC=True)
z = lambda x: norm.ppf(((x > 0).sum() + 0.5) / (x.size + 1))
by_hand = -0.5 * (z(ld[0, :, 0]) - z(ld[1, :, 0]) + z(ld[0, :, 1:]) - z(ld[1, :, 1:]))
assert np.isclose(d["dC"], by_hand), (d["dC"], by_hand)
D = ld[0] - ld[1]
assert np.isclose(d["cld"], -0.5 * (D[:, 0].mean() + D[:, 1:].mean()))
print(f"1 planted uniform: margin {d['margin']}, H1 {d['h1']}, H2 {d['h2']}, dC {d['dC']:+.2f} C_LD {d['cld']:+.2f} dAUC {d['dauc']:+.4f}")

base = np.where(X > 0, 1.0, 5.0) + rng.normal(0, 3, (I, 5))             # margins that overlap, so AUC can move
for only, want in ((X == 0, "loss"), (X > 0, "gain")):
    d = run(grid(-4.0 * only, base=base))
    assert d["h1"] == "pass" and d["h2"].startswith(want), (want, d)
    print(f"2 {'correct code' if want == 'loss' else 'bugs'} only shifted: H1 {d['h1']}, H2 {d['h2']}, dAUC {d['dauc']:+.4f}")

d = run(grid(np.zeros((I, 5))))
assert d["margin"] == "kill" and d["h1"] == "killed: delta-c below 0.10" and d["h2"] == "not read" and not d["h1_pass"], d
assert "below 0.10" in d["h1"] and "no effect" not in d["h1"]
print(f"3a null: margin {d['margin']}, H1 '{d['h1']}', dC {d['dC']:+.3f}")
d = run(grid(np.full((I, 5), -4.0), base=np.where(X > 0, -40.0, 40.0)))  # verdicts saturated: only margins move
assert d["margin"] == "pass" and d["h1"] == "killed at the verdict level; margins shift (delta-c below 0.10)", d
print(f"3b saturated verdicts: margin {d['margin']}, H1 '{d['h1']}'")

# 4. small rules
a = np.arange(2 * 4 * 3 * 5 * 2, dtype=float).reshape(2, 4, 3, 5, 2); f = rng.random((4, 5)) < 0.5; f[0] = [1, 0, 1, 0, 0]
b = S.flip(a, f)
for i in range(4):
    for g in range(5):
        k = [1, 0] if f[i, g] else [0, 1]
        assert (b[:, i, :, g] == a[k][:, i, :, g]).all()               # every level and position of the unit moves together
assert (S.flip(b, f) == a).all()
assert S.stage0_levels([.97, .8, .4, .2, .03]).tolist() == [True, True, True, True, False]
assert S.stage0_levels([.99, .01, .01, .5, .99]).tolist() == [True, False, False, True, False]
for few in ([True, True, False, False, False], [True, False, False, False, False]):
    d = run(grid(np.full((I, 5), -4.0)), mask=np.array(few))
    assert d["verdict"] == "margin-level" and not d["h1_pass"] and d["h2"] == "not read" and d["margin"] == "pass", d
ld = grid(np.full((I, 5), -4.0)); none = ld[1].mean((2, 3))
r = S.none_contrast(ld, none, boot=500)
assert r["below_none"] and abs(r["ld"]["d"] + 4) < 0.2, r
assert S.reference_label("pass", 4.0, True).startswith("backfires")
assert S.reference_label("pass", 4.0, False) == "stricter than a courteous filler"
assert S.reference_label("ambiguous", 4.0, True) == "" and S.reference_label("pass", -4.0, True) == ""
r = S.none_contrast(ld, ld[0].mean((2, 3)), boot=500)
assert not r["below_none"], r
assert S.language(False, "severity") == "buggy vs correct at these items" and S.language(True, "severity") == "graded severity"
assert S.language(True, "bug visibility") == "bug visibility"
name = rng.random((I, 4)) < 0.4; crash = rng.random((I, 4)) * (rng.random((I, 4)) < 0.3); x4 = X[:, 1:]
g = S.gate_b(20 - 45 * x4 + rng.normal(0, 3, (I, 4)), x4, name, crash, boot=500)
assert g["go"] and g["axis"] == "severity", g
x5 = np.sort(rng.uniform(.05, .95, (I, 4)), 1); crash5 = 0.2 + 0.5 * x5 + rng.normal(0, .1, (I, 4))
g = S.gate_b(10 - 40 * crash5 + rng.normal(0, 2, (I, 4)), x5, name, crash5, boot=500)
assert g["go"] and abs(g["slope_adjusted"]) < 0.25 * abs(g["slope_pooled"]), g
print("4 flips, level rule, margin-level, no-message labels, wording, gate (b): ok")

# 5. size under a true null with wording set x cell effects (prompt noise SD 1; cell effects are per-cell draws, the P - F
# difference of each effect has mean zero, so nothing is planted)
SIMS = 400
LIMIT = 0.05 + 3 * (0.05 * 0.95 / SIMS) ** 0.5


def null_world(r, sd_set, sd_fam):
    ld = r.normal(0, 3, (I, 5))[None, :, :, None, None] + r.normal(0, 1, (2, I, 5, G, 2))
    ld += r.normal(0, 0.48, (2, I, 1, G, 1)) + r.normal(0, 0.47, (2, I, 5, 1, 1)) / 2 ** .5
    ld += r.normal(0, sd_fam, (2, I, 1, 1, 1)) / 2 ** .5 + r.normal(0, sd_set, (2, 1, 1, G, 1))
    return ld


loose = []
for sd_fam in (0.0, 1.0):
    for sd_set in (0.0, 0.3, 0.6):
        r = np.random.default_rng(1)
        chk = S.size_check(null_world(np.random.default_rng(100), sd_set, sd_fam), X, ALL, sims=200, boot=400)
        ps = {k: [] for k in ("dC", "cld", "dauc")}
        for n in range(SIMS):
            q = S.read(null_world(r, sd_set, sd_fam), X, ALL, boot=500, seed=n)["q"]
            for k in ps:
                ps[k].append(S.pval(q[k]))
        size = {k: float(np.mean(np.array(v) <= chk[k]["alpha"])) for k, v in ps.items()}
        written = float(np.mean(np.array(ps["dC"]) <= chk["dC"]["alpha_as_L5_written"]))
        loose.append(written)
        print(f"5 family SD {sd_fam}, set x cell SD {sd_set}: size " + ", ".join(
            f"{k} {v:.3f} (level {chk[k]['alpha']:.3f})" for k, v in size.items())
            + f"; delta-c with L5 as written: level {chk['dC']['alpha_as_L5_written']:.3f}, size {written:.3f}")
        assert chk["dC"]["alpha"] <= 0.05 and all(v <= LIMIT for v in size.values()), (sd_fam, sd_set, size, chk)
assert max(loose) > 2 * LIMIT, loose          # why dC's permutation null is not allowed to loosen the level
try:
    S.size_check(null_world(rng, 0, 0), X, ALL, sims=5, boot=50, perm_sims=100); raise SystemExit("fewer than 500 permutations were accepted")
except AssertionError:
    pass
print(f"ALL PASS (size limit {LIMIT:.3f})")
