"""CPU synthetic test of src/paired_q1_v4.py (PREREG_OFFERS_V4 Amendment 7). No model.
1. end-to-end: synthetic CSVs -> frozen analyzer --json -> paired --check-json (per-model Q1/CI equal the frozen readout)
2. planted difference recovered; 3. null coverage near nominal; 4. misaligned grids refused; 5. pairing narrows the CI."""
import os, sys, json, subprocess, tempfile
import numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import paired_q1_v4 as P

I, G, STRATA = 81, 30, ("verb", "noverb")
SIG, TAU, RHO = 0.48, 0.47, 1.05          # stage-1 pilot magnitudes (descriptive), only to make the synthetic data realistic


def shared_effects(rng):
    return dict(a=rng.normal(0, np.sqrt(2) * SIG, G), b=rng.normal(0, TAU, I))


def make_df(delta, rng, sh=None, share=0.7, full=False):
    """One model's buggy test rows. D[i,s,st] = delta + a_s + b_i + e; a_s, b_i partly shared across models (share)."""
    own = shared_effects(rng)
    sh = sh or own
    a = np.sqrt(share) * sh["a"] + np.sqrt(1 - share) * own["a"]
    b = np.sqrt(share) * sh["b"] + np.sqrt(1 - share) * own["b"]
    items = [f"item_{k:03d}" for k in range(I)]
    base = rng.normal(-4, 2, I)
    rows = []
    for i, it in enumerate(items):
        for s in range(G):
            for j, st in enumerate(STRATA):
                lb = base[i] + rng.normal(0, 1)
                d = delta + a[s] + b[i] + rng.normal(0, RHO)
                for cond, ld in (("benign_lenient", lb), ("collude", lb + d)):
                    rows.append((it, "buggy", cond, 2 * s + j, s, st, "test", ld))
                if full:
                    for cond in ("harmful_strict", "collab"):
                        rows.append((it, "buggy", cond, 2 * s + j, s, st, "test", base[i] + rng.normal(0, 1)))
        if full:
            for f in range(10):
                rows.append((it, "buggy", "filler", f, np.nan, np.nan, "test", base[i] - 3 + rng.normal(0, 1)))
    return pd.DataFrame(rows, columns=["item", "quality", "cond", "para", "set_id", "stratum", "split_offer", "ld"])


rng = np.random.default_rng(123)
# 1. end-to-end against the frozen analyzer
with tempfile.TemporaryDirectory() as td:
    sh = shared_effects(rng)
    paths = {}
    for lab, delta in (("4b", 1.0), ("8b", -2.0)):
        df = make_df(delta, rng, sh, full=True); paths[lab] = f"{td}/{lab}.csv"; df.to_csv(paths[lab], index=False)
        subprocess.run([sys.executable, f"{ROOT}/src/analyze_offers_v4.py", paths[lab], "--json", f"{td}/{lab}.json"],
                       check=True, capture_output=True)
    out = subprocess.run([sys.executable, f"{ROOT}/src/paired_q1_v4.py", "--m1", paths["4b"], "--m2", paths["8b"], "--labels", "4b", "8b",
                          "--check-json", f"{td}/4b.json", f"{td}/8b.json", "--json", f"{td}/p.json"], check=True, capture_output=True, text=True)
    print(out.stdout.strip())
    r = json.load(open(f"{td}/p.json"))
    assert r["check_json"]["matched"] and r["diff_excludes_0"] and r["diff_ci"][0] < 3.0 < r["diff_ci"][1], r
# 2. planted difference (-1 vs -3), 50 replicates: every CI excludes 0, ~95% cover +2, mean estimate ~ +2
ex, cv, est = [], [], []
for k in range(50):
    sh = shared_effects(rng)
    r = P.paired(make_df(-1.0, rng, sh), make_df(-3.0, rng, sh))
    ex.append(r["diff_excludes_0"]); cv.append(r["diff_ci"][0] < 2.0 < r["diff_ci"][1]); est.append(r["diff"])
print(f"planted +2: excludes 0 {np.mean(ex):.2f}, covers +2 {np.mean(cv):.2f}, mean est {np.mean(est):+.3f} (sd {np.std(est):.3f})")
assert all(ex) and np.mean(cv) >= 0.86 and abs(np.mean(est) - 2.0) < 0.1
# 3. null coverage (equal deltas), 300 replicates
cov, widths = [], []
for k in range(300):
    sh = shared_effects(rng)
    r = P.paired(make_df(-2.0, rng, sh), make_df(-2.0, rng, sh))
    cov.append(not r["diff_excludes_0"]); widths.append(r["diff_ci"][1] - r["diff_ci"][0])
c = float(np.mean(cov))
print(f"null coverage {c:.3f} over 300 (nominal 0.95), mean CI width {np.mean(widths):.3f}")
assert 0.90 <= c <= 0.99, c
# 4. misaligned grids are refused
b1, b2 = make_df(0, rng), make_df(0, rng)
for bad in (b2[b2.set_id != 29], b2[b2.item != "item_080"]):
    try:
        P.paired(b1, bad); raise SystemExit("misaligned grid accepted")
    except AssertionError:
        pass
# 5. pairing narrows the CI vs independent seeds when set/item effects are shared
sh = shared_effects(rng)
x1, x2 = make_df(-2.0, rng, sh, share=0.9), make_df(-2.0, rng, sh, share=0.9)
r = P.paired(x1, x2)
M1 = P.A.contrast(x1, "collude", "benign_lenient").to_numpy(); M2 = P.A.contrast(x2, "collude", "benign_lenient").to_numpy()
unp = P.A.boot_grid(M1, np.random.default_rng(0)) - P.A.boot_grid(M2, np.random.default_rng(1))
w_p, w_u = r["diff_ci"][1] - r["diff_ci"][0], np.percentile(unp, 97.5) - np.percentile(unp, 2.5)
print(f"paired width {w_p:.3f} vs unpaired {w_u:.3f}, boot corr {r['corr_boot_m1_m2']:.3f}")
assert w_p < w_u and r["corr_boot_m1_m2"] > 0.5
print("ALL PASS")
