"""scripts/sim_auc_ci_coverage.py: its vectorised intervals equal the repo's (effect_map_screen placements + tci_fixed;
effect_map kernels + task jackknife), its generator does what the docstring says, and it is deterministic. CPU, no model,
synthetic components only.
  nice -n 15 .venv/bin/python -B tests/test_sim_auc_ci_coverage.py"""
import os, sys, tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import numpy as np
import pandas as pd
import effect_map as M
import effect_map_screen as S
import tci_fixed as F
import sim_auc_ci_coverage as C

_V = dict(t=9.0, w=0.5, ta=1.0, tw=0.8, aw=0.4, e=0.6)
COMPS = {"p": dict(comps=dict(correct=dict(_V), bug=dict(_V)), rho=0.5, hetero=0.0),
         "het": dict(comps=dict(correct=dict(_V), bug=dict(_V)), rho=0.5, hetero=1.0)}


def test_intervals_equal_the_repo_code():
    rng = np.random.default_rng(0)
    y, _ = C.draw(rng, COMPS["p"], (3.0, 2.0), 4, 23, 5)
    est, cal, jk = C.intervals(y)
    for s in range(4):
        rows = [dict(task_id=f"t{t:02d}", version=v, arm=arm, wording=w + 1, ld=y[a][j][s, w, t])
                for a, arm in enumerate(("merged", "own")) for j, v in enumerate(("correct", "easy"))
                for w in range(5) for t in range(23)]
        df = pd.DataFrame(rows)
        c, per_w = S.auc_intervals(df, "merged", "own", "easy")          # the screen's calibrated interval
        assert abs(c["est"] - est[s]) < 1e-12 and np.allclose(c["ci95"], [cal[0][s], cal[1][s]], atol=1e-12)
        x, z = M.mask_shared(M.kernels(df, "merged", "easy")[:2], M.kernels(df, "own", "easy")[:2])
        one = np.ones(23)
        r = M.jackknife(M._auc(*x, one) - M._auc(*z, one), M._loo(*x) - M._loo(*z))     # the module's frozen one
        assert abs(r["est"] - est[s]) < 1e-12 and np.allclose(r["ci95"], [jk[0][s], jk[1][s]], atol=1e-12)


def test_population_auc_and_truth():
    for name in ("p", "het"):
        prof = COMPS[name]
        f = C.curve(prof, np.random.default_rng(1))
        assert abs(f(0.0) - 0.5) < 1e-9 and f(50.0) > 0.99
        for target in (0.5, 0.75, 0.95):
            gap = C.solve_gap(prof, f, target, np.random.default_rng(2))
            y, got = C.draw(np.random.default_rng(3), prof, (gap, gap), 3000, 60, 3)
            auc = C.placements(*y[0])[0].mean()
            assert abs(auc - target) < 0.006, (name, target, auc)          # the estimator agrees with the target
            assert abs(f(got[0]).mean() - target) < 0.006
    # the shared parts are shared: b and d are common to the arms, h, g and e are not
    y, gap = C.draw(np.random.default_rng(4), COMPS["p"], (1.0, 1.0), 2000, 30, 4)
    d0, d1 = (y[0][0] - y[1][0]).var(), (y[0][0] - y[0][1]).var()
    assert abs(d0 - 2 * (_V["ta"] + _V["aw"] + _V["e"])) < 0.15 and d1 > d0
    assert abs((gap[0] - gap[1]).var() - 4 * _V["aw"]) < 0.1


def test_scales():
    assert (C.scales(np.random.default_rng(0), 0.0, 5) == 1).all()
    s = C.scales(np.random.default_rng(0), 1.0, 10 ** 6)
    assert abs((s ** 2).mean() - 1) < 0.02 and s.max() > 5


def test_cell_deterministic_and_seeded_per_cell():
    task = (7, ("p", 30, 3, 0.75, 0.05))
    a, b = C.cell(task, COMPS, 3000), C.cell(task, COMPS, 3000)
    assert a == b and C.cell((8, task[1]), COMPS, 3000)["mean_est"] != a["mean_est"]
    assert abs(a["mean_est"] - 0.05) < 0.01 and abs(a["mean_fixed_truth"] - 0.05) < 0.02
    assert a["coverage"]["calibrated_pop"] > 0.85 and a["coverage"]["jackknife_fixed"] > 0.9
    assert a["coverage"]["jackknife_pop"] < a["coverage"]["calibrated_pop"]      # wording-blind: under-covers
    assert a["rates"]["decl_jk"] <= a["rates"]["pos_jk"] and a["rates"]["pos_cal"] <= a["rates"]["pos_jk"]


def test_cell_counts_exactly_nsim_over_several_chunks():
    seen = []
    real_draw, real_int = C.draw, C.intervals

    def draw(rng, prof, gaps, n, T, W):
        seen.append(dict(n=n))
        return real_draw(rng, prof, gaps, n, T, W)

    def intervals(y):
        out = real_int(y)
        seen[-1].update(est=out[0], cal=out[1], jk=out[2])
        return out
    C.draw, C.intervals = draw, intervals
    try:
        r = C.cell((3, ("p", 195, 17, 0.75, 0.05)), COMPS, 700)           # chunk 301: three chunks
    finally:
        C.draw, C.intervals = real_draw, real_int
    assert [x["n"] for x in seen] == [301, 301, 98]
    est = np.concatenate([x["est"] for x in seen])
    for tag, key, name in (("cal", "cal", "calibrated"), ("jk", "jk", "jackknife")):
        lo, hi = (np.concatenate([x[key][i] for x in seen]) for i in (0, 1))
        assert r["rates"][f"pos_{tag}"] == (lo > 0).mean() and r["rates"][f"decl_{tag}"] == ((lo > 0) & (est >= 0.04)).mean()
        assert abs(r["mean_width"][name] - (hi - lo).mean()) < 1e-12
    r = C.cell((3, ("p", 600, 3, 0.75, 0.02)), COMPS, 500)                # declared needs the point bar too
    assert r["rates"]["decl_jk"] < r["rates"]["pos_jk"]


def test_components_profiles_curve_and_main():
    comps = C.components()
    assert set(comps) == set(C.PROFILES) and {k for k, v in comps.items() if v["hetero"]} == {"hetero"}
    base, hx = comps["easy_T"]["comps"], comps["easy_T_hx10"]["comps"]
    assert all(abs(hx[v]["aw"] - 10 * base[v]["aw"]) < 1e-12 and hx[v]["ta"] == base[v]["ta"] for v in base)
    assert comps["hetero"]["comps"] == base and comps["natural_T"]["comps"] != base != comps["subtle_T"]["comps"]
    c = COMPS["p"]["comps"]
    sd = np.sqrt(sum(c[v][k] for v in c for k in ("t", "tw", "ta", "e")))
    f = C.curve(COMPS["p"], np.random.default_rng(1))
    from scipy.stats import norm
    for g in (-12.0, -3.0, 2.5, 12.0, 25.0):
        assert abs(f(g) - norm.cdf(g / sd)) < 1e-5, (g, f(g))
    old = C.TS, C.WS, C.AUC0S, C.DROPS
    C.TS, C.WS, C.AUC0S, C.DROPS = (20,), (2, 3), (0.5,), (0.0,)
    try:
        out = os.path.join(tempfile.mkdtemp(), "x")
        J = C.main(["--nsim", "20", "--workers", "1", "--out", out])
    finally:
        C.TS, C.WS, C.AUC0S, C.DROPS = old
    assert len(J["cells"]) == 2 * len(C.PROFILES) and abs(J["mc_se_at_095"] - np.sqrt(0.95 * 0.05 / 20)) < 1e-12
    import json
    assert json.load(open(out + ".json"))["cells"] == J["cells"]
    text = open(out + ".txt").read()
    for k, v in J["summary"]["by_W_profile"]["calibrated_pop"].items():
        assert v["n"] == 1, k
    for m in C.METHODS:                                                  # each profile's line holds its own cells
        for p in C.PROFILES:
            row = f"    {p:12s} " + "  ".join(f"W{w} {s['min']:.3f}({s['under']})" for w in (2, 3)
                                           for s in [J["summary"]["by_W_profile"][m][f"{w}:{p}"]])
            assert row in text, row
    import qr_auc_placement_sim as Q                                      # natural / R_same: the source as it is
    import pandas as pd
    df = M.blank_unclosed(pd.read_csv(C.CSV, dtype={"task_id": str}))
    for name, args in (("natural_T", ("natural", "merged", "own")), ("easy_R_same", ("easy", "same_turn_user", "same_turn"))):
        assert all(comps[name]["comps"][v]["aw"] == Q.source(df, *args, 1.0)["comps"][v]["aw"] for v in ("correct", "bug"))


def test_grid_covers_the_design():
    assert set(C.WS) >= {2, 3, 5, 8, 12, 17} and set(C.TS) >= {M.MIN_NATURAL, 81, 47}
    assert M.N_WORDINGS in C.WS and M.N_THINK_WORDINGS in C.WS and 0.5 in C.AUC0S and M.BAR - 0.05 < max(C.DROPS) < 0.1


def test_summary_and_table():
    def c(W, p, cal, jk):
        return dict(profile=p, T=81, W=W, auc0=0.5, drop=0.0, coverage=dict(calibrated_pop=cal, jackknife_pop=jk,
                    jackknife_fixed=jk), rates=dict(decl_cal=0, decl_jk=0, pos_cal=0, pos_jk=0))
    cells = [c(3, "easy_T", 0.939, 0.95), c(3, "hetero", 0.96, 0.95), c(5, "easy_T", 0.94, 0.95)]
    s = C.summarise(cells)
    assert s["passing_W"] == dict(calibrated_pop=[5], jackknife_pop=[3, 5], jackknife_fixed=[3, 5])
    assert s["by_W"]["calibrated_pop"]["3"] == dict(n=2, min=0.939, median=0.9495, max=0.96, under=1)
    J = dict(nsim=1, mc_se_at_095=0.0, cells=cells, seed=C.SEED, summary=s)
    assert "passing W (every cell >= 0.94): [5]" in C.table(J)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
    print("ALL PASS")
