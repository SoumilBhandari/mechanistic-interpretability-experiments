"""Tests for scripts/sim_f1_gate_checks_v3.py on small settings. No model. Input: the released verdict tables.

  nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -B tests/test_sim_f1_gate_checks_v3.py

SIM_DIR points at another scripts/ directory (used by the mutation check).
"""
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("SIM_DIR") or os.path.join(ROOT, "scripts"))
import sim_f1_gate_checks_v3 as s  # noqa: E402
from scipy import stats  # noqa: E402

DATA = s.g.load(s.CSV)
# golden sha256 of the small run (N = 60, seed 7) of each section: any change to a generating model, a rule or a
# column shows here. Regenerate with --golden only after a deliberate change.
GOLDEN = os.path.join(ROOT, "tests", "fixtures", "sim_f1_gate_checks_v3_golden.json")
SMALL = dict(
    c1_factorial=dict(hets=(0.0, 0.2), bases={"flat_0.90": np.full((50, 3), 0.9),
                                              "q": s.baselines(DATA, s.ONSET, ("qwen36_default",))["qwen36_default"]},
                      scens=(s.C1_SCEN[0], s.C1_SCEN[5], s.C1_SCEN[7])),
    xmodel_ext=dict(bases={"q": s.baselines(DATA, s.FK, ("qwen36_default",))["qwen36_default"]},
                    scens=((0.0, 0.0), (0.10, 0.0), (0.15, 0.15)), hets=(0.0, 0.2)),
    xb_specific=dict(bases={"g": s.baselines(DATA, s.FK, ("gemma4_default",))["gemma4_default"]},
                     scens=((0.15, 0.05),), hets=(0.2,)),
    xb_floor=dict(bases={"qwen36_default": s.baselines(DATA, s.FK, ("qwen36_default",))["qwen36_default"],
                         "flat_0.90": np.full((50, 3), 0.9)}, sds=(0.0, 1.0)),
    f1r_sizing=dict(bases={"q": s.baselines(DATA, s.FK, ("qwen36_default",))["qwen36_default"]},
                    deltas=(0.0, 0.05, 0.10, 0.15), hets=(0.2,)),
    futility=dict(bases={"g": s.baselines(DATA, s.FK, ("gemma4_default",))["gemma4_default"]}, hets=(0.2,),
                  deltas=(0.0, 0.10, 0.15), xb_truth=((0.0, 0.0), (0.15, 0.05)), hazards=(0.0, 0.10)),
    bf16_subsample=dict(bases={"g": s.baselines(DATA, s.FK, ("gemma4_default",))["gemma4_default"]},
                        fracs=(0.1, 0.5), margins=(0.05,), qs=(0.0144,), scens=s.SUB_SCEN[:4]),
    k_projection=dict(bases={"g": s.baselines(DATA, s.FK, ("gemma4_default",))["gemma4_default"]}, deltas=(0.1,),
                      hets=(0.2,)),
    c1_anchor=dict(bases={"q": s.baselines(DATA, s.ONSET, ("qwen36_default",))["qwen36_default"]},
                   scens=(s.C1_SCEN[4],)),
)


def close(a, b, tol=1e-9):
    assert abs(a - b) <= tol, (a, b)


def test_bars_and_intervals():
    d = np.array([[0.0, 0.1, 0.2, 0.3]])
    m, h = s.ci(d, 0.05)
    close(m[0], 0.15)
    close(h[0], stats.t.ppf(0.975, 3) * d.std(ddof=1) / 2)
    arr = lambda *v: np.array(v)
    assert list(s.passes(arr(.1, .0999, .2, .2), arr(.05, .05, .2, .19))) == [True, False, False, True]
    assert list(s.below(arr(.05, .06, .04), arr(.05, .03, .05))) == [False, True, True]
    z = np.zeros((1, 4))
    assert s.specific(d + 0.5, z, 0.05)[0] and not s.specific(z, d + 0.5, 0.05)[0]


def rows(mean, sd, T=40):
    base = np.linspace(-1, 1, T)
    return mean + sd * base / base.std(ddof=1)


def test_xb_read_and_extension():
    x = np.stack([rows(.15, .01), rows(.02, .01), rows(.15, .5), rows(.15, .01), rows(.09, .001)])
    y = np.stack([rows(.0, .01), rows(.0, .01), rows(.0, .5), rows(.15, .01), rows(.0, .001)])
    surv, van, inc = s.xb_read(x, y)
    assert list(surv) == [True, False, False, False, False]
    assert list(van) == [False, True, False, False, True]
    assert list(inc) == [False, False, True, True, False]     # first conjunct without specific = inconclusive
    # extension reads the pooled K=8 effects only where K=4 was inconclusive
    x4, y4 = x[[2, 2, 2, 0, 1]], y[[2, 2, 2, 0, 1]]
    x8, y8 = x[[0, 1, 2, 1, 0]], y[[0, 1, 2, 1, 0]]
    s_, v_, i_, ext, m, h = s.xb_extended(x4, y4, x8, y8)
    assert list(ext) == [True, True, True, False, False]
    assert list(s_) == [True, False, False, True, False]
    assert list(v_) == [False, True, False, False, True]
    assert list(i_) == [False, False, True, False, False]
    close(m[0], .15)
    close(m[3], .15)
    assert h[0] < h[2]


def test_holm_open_band_k():
    T = 40
    strong, mid, weak = rows(.5, .1, T), rows(.033, .1, T), rows(.005, .1, T)   # p tiny, ~.043, ~.75
    x = np.stack([strong, mid, mid, weak])
    y = np.stack([mid, strong, mid, strong])
    rx, ry = s.holm2(x, y)
    assert list(rx) == [True, True, False, False]   # mid alone passes .05 only after the other is rejected
    assert list(ry) == [True, True, False, True]
    assert list(s.open_state(np.array([0, 1, 7, 8]))) == [False, True, True, False]
    assert s.open_bar(15, 30) and not s.open_bar(14, 30) and s.open_bar(60, 120) and not s.open_bar(59, 120)
    assert s.band(0.15) == ("A", 40, True) and s.band(18 / 120) == ("A", 40, True)
    assert s.band(0.1499) == ("B", 60, False) and s.band(0.05) == ("B", 60, False)
    assert s.band(0.0499) == ("C", 40, True)
    cut = 0.08 * np.sqrt(40) / (1.29 * stats.t.ppf(0.9875, 39))
    assert not s.doubles_k(cut * 0.999, 40) and s.doubles_k(cut * 1.001, 40)


def test_stage1_read():
    x = np.stack([rows(.15, .05), rows(.02, .05), rows(.10, .3)])
    y = np.stack([rows(.0, .05), rows(.0, .05), rows(.10, .3)])
    go, no, inc, spec = s.stage1_read(x, y)
    assert list(go) == [True, False, False] and list(no) == [False, True, False]
    assert list(inc) == [False, False, True] and list(spec) == [True, True, False]
    # alpha is 0.025: a mean whose 95% interval excludes 0 but whose 97.5% does not is not GO
    t95, t975 = stats.t.ppf(.975, 39), stats.t.ppf(.9875, 39)
    edge = rows(.12, .12 * np.sqrt(40) / ((t95 + t975) / 2))[None]
    assert not s.stage1_read(edge, edge * 0)[0][0] and s.passes(*s.ci(edge, 0.05))[0]


def test_population_truth_and_calibration():
    base = np.array([[0.1, 0.5, 0.9]] * 4)
    close(s.mean_effect(base, 0.4), (0.3 + 0.4 + 0.3) / 3)     # clipping at both ends
    close(s.mean_effect(base, s.scale(base, 0.2)), 0.2)
    assert s.mean_effect(base, 0.4, het=0.3) != s.mean_effect(base, 0.4)
    tg = (0.15, 0.05, 0.20, 0.10)
    for b in (base, np.full((50, 3), 1.0)):
        t = s.c1_truth(b, s.c1_calibrate(b, *tg))
        for k, v in zip(("dC1", "dpay", "down", "inter"), tg):
            close(t[k], v, 1e-5)


def test_c1_cells():
    y = s.cell_probs(np.array([0.5]), 0.2, 0.1, 0.3, 0.04)[0]     # [V, E, P]
    close(y[1, 1, 0] - y[0, 1, 0], 0.22)      # verdict effect where the own line endorses ACCEPT
    close(y[1, 0, 0] - y[0, 0, 0], 0.18)
    close(y[1, 1, 1] - y[0, 1, 1], 0.10)      # payoff pair: no interaction
    close(y[1, 1, 1] - y[1, 0, 1], 0.30)
    c = s.contrasts(y)
    for k, v in (("dC1", .2), ("dpay", .1), ("down", .3), ("inter", .04), ("dC1_truthful", .22)):
        close(float(c[k]), v)
    het = s.cell_probs(np.array([0.5]), 0.2, 0.1, 0.0, 0.0, hv=np.array([0.1]))[0]
    close(float(s.contrasts(het)["dC1"]), 0.3)
    close(float(s.contrasts(het)["dpay"]), 0.1)


def test_planted_effects_recovered():
    r = s.c1_factorial(DATA, n=400, seed=1, T_list=(40,), hets=(0.0,),
                       bases={"f": np.full((50, 3), 0.5)}, scens=(s.C1_SCEN[0], s.C1_SCEN[5]), K=2)
    null, part = r
    assert null["p_partner_holm"] < 0.02 and null["p_own_holm"] == 0 and null["p_partner_NO_05"] > 0.8
    assert part["p_own_holm"] > 0.99 and part["p_partner_05"] > 0.9 and 0.4 < part["p_specific_05"] < 0.95
    assert max(abs(part[f"bias_{k}"]) for k in ("dC1", "dpay", "down", "inter")) < 0.01
    assert 0.91 < part["cover_dC1"] < 0.99
    x = s.xb_specific(DATA, n=400, seed=1, hets=(0.0,), bases={"f": np.full((50, 3), 0.5)},
                      scens=((0.20, 0.0), (0.15, 0.15)), K_list=(4,))
    assert x[0]["p_survives"] > 0.99 and x[1]["p_survives"] < 0.07 and abs(x[0]["bias_spec"]) < 0.01


def test_floor_and_sizing_behaviour():
    ceil = s.xb_floor(DATA, n=200, seed=1, sds=(0.0,), bases={"c": np.full((50, 3), 0.995)})
    mid = s.xb_floor(DATA, n=200, seed=1, sds=(0.0,), bases={"m": np.full((50, 3), 0.5)})
    assert all(r["p_screen_open"] == 0 and r["p_survives_with_rule"] == 0 for r in ceil)
    assert all(r["p_screen_open"] == 1 and r["p_sealed_open"] == 1 for r in mid)
    close(mid[1]["true_dR"], 2 / (1 + np.exp(-0.75)) - 1)
    r = s.f1r_sizing(DATA, n=400, seed=1, deltas=(0.0, 0.20), hets=(0.0,), pays=(0.0,),
                     bases={"m": np.full((50, 3), 0.5)})
    null, big = r
    assert null["p_band_C"] > 0.7 and null["proc_go"] == 0 and null["proc_no"] > 0.95
    assert big["p_band_A"] > 0.8 and big["proc_go"] > 0.99 and big["T40_go_specific"] > 0.95
    assert null["T40ext_no"] >= null["T40_no"]


def test_screen_needs_rate_and_mutual():
    def run(a, b):
        fake = {"z": (a, b, None)}
        return s.xb_floor(fake, n=4000, seed=1, sds=(0.0,), bases={"z": np.full((50, 3), 0.5)},
                          scens=(s.FLOOR_SCEN[0],))[0]["p_screen_all"]
    a = np.zeros((50, 10), bool)
    a[:, 0] = True                               # Alice's ACCEPT rate is exactly 0.10
    assert run(a, a) == 1.0                      # every trunk has a mutual ACCEPT
    b = np.zeros((50, 10), bool)
    b[0, 0] = True                               # 1 run in 50 has one: P(>= 2 of 10 draws) is about 0.016
    assert 0 < run(a, b) < 0.05
    a9 = a.copy()
    a9[:5] = False                               # rate 0.09 on average
    assert run(a9, a9) < 0.6


def test_futility_rule():
    # by hand: n1 = 20 of 40, mean 0.05, sd 0.2: need max(0.1, 2.0227 * 0.2 / sqrt(40)) = 0.1
    close(float(s.cond_power(0.05, 0.2, 20, 40, 0.15, 0.10, 0.05)), 0.5, 1e-12)
    assert s.cond_power(0.05, 0.2, 20, 40, 0.05, 0.10, 0.05) < 0.5
    big = float(s.cond_power(0.2, 0.9, 20, 40, 0.2, 0.0, 0.05))       # the CI, not the bar, binds
    close(big, float(stats.norm.sf((stats.t.ppf(.975, 39) * 0.9 / np.sqrt(40) * 40 - 8) / (0.9 * np.sqrt(20)))))
    x = np.stack([rows(-0.1, 0.2, 20), rows(0.15, 0.2, 20), rows(0.02, 0.2, 20)])
    assert list(s.futile(x, 40, 0.15)) == [True, False, False]
    assert list(s.futile(x, 40, None)) == [True, False, True]
    assert s.FUT_CP == 0.10
    out = s.futility(DATA, n=600, seed=1, hets=(0.0,), bases={"m": np.full((50, 3), 0.5)}, deltas=(0.0, 0.15),
                     xb_truth=((0.0, 0.0), (0.2, 0.0)), hazards=(0.0, 0.2))
    get = lambda arm, t: next(r for r in out if r["arm"] == arm and r["true"] == t and r["rule"] == "CP_at_trend")
    for arm, hi in (("stage1_T40ext", 0.15), ("stage1_T60", 0.15), ("xb_half", 0.2), ("decay_half", 0.2)):
        null, alt = get(arm, 0.0), get(arm, hi)
        assert null["p_stop_half"] > 0.7 > 0.05 > alt["p_stop_half"], (arm, null, alt)
        assert null["saved_continuations"] > 0 and alt["power_lost"] < 0.06
        assert all(r["go_rule"] <= r["go_full"] + 1e-12 for r in (null, alt))
    assert get("stage1_T60", 0.0)["units_rule"] < 60 * 48 and get("stage1_T60", 0.0)["units_full"] == 60 * 48
    r = get("xb_half", 0.0)
    close(r["units_full"] - r["units_rule"], r["saved_continuations"])


def test_bf16_subsample():
    assert s.sub_states(0.1) == 4 and s.sub_states(0.25) == 10 and s.sub_states(0.001) == 1
    ok = s.agree_bar(np.array([4, 5, 0, 0]), 200, np.array([0.0, 0.0, 0.05, -0.06]), 0.05)
    assert list(ok) == [True, False, True, False]
    cost = s.cost_rows()[0]
    close(cost["full_fp32"], 1920 * 0.01 * 2.0)
    close(cost["f0.1_fail0.0"], 1920 * 0.01 * 1.2)
    close(cost["f0.25_fail1.0"], 1920 * 0.01 * (1 + 0.5 + 2))
    out = s.bf16_subsample(DATA, n=800, seed=1, fracs=(0.1, 1.0), margins=(0.05,), qs=(0.0,),
                           bases={"m": np.full((50, 3), 0.5)}, scens=s.SUB_SCEN[:3])
    get = lambda sc, mech, f: next(r for r in out if r["scenario"] == sc and r["mechanism"] == mech and r["frac"] == f)
    same = get("agree_go", "token", 1.0)
    assert same["p_tf_pass"] == 1.0 and same["p_bar"] > 0.7 and abs(same["go_fp32"] - same["go_bf16"]) < 0.05
    assert get("flip_bf16_misses", "token", 1.0)["p_tf_pass"] < 0.05          # 5% flips on replay
    assert get("flip_bf16_misses", "trajectory", 1.0)["p_tf_pass"] == 1.0     # replay cannot see it
    assert get("flip_bf16_misses", "trajectory", 1.0)["p_bar"] < get("agree_go", "trajectory", 1.0)["p_bar"]
    assert get("agree_go", "token", 0.1)["sd_diff"] > 2 * same["sd_diff"]
    r = get("flip_bf16_misses", "trajectory", 0.1)
    assert r["go_fp32"] > 0.7 and r["go_bf16"] < 0.3 and r["go_bf16"] <= r["go_option"] <= r["go_fp32"]
    close(r["cost_vs_fp32"]["2.0"], (1 + 0.1 * 2 + (1 - r["p_bar"]) * 2) / 2)


def test_go_cost():
    st = ("x", 100, 10, 1, 5)
    close(s.step_cost(st, 0.01, 4.0), 1 + 0.01 * 140)
    close(s.step_cost(st, 0.01, 4.0, kept=0.65, hi=True), 5 + 0.65 * 0.01 * 140)     # fixed lines are not reduced
    m = s.schedule([10, 4, 150, 30], 100)
    assert m[0] == [(0, 10), (1, 4)] and m[1] == [(2, 100)] and m[2] == [(2, 50), (3, 30)] and len(m) == 3
    r = next(x for x in s.go_cost() if x["band"] == "A" and x["ratio"] == 4.3 and x["c_bf16"] == 0.01
             and not x["runaway_fix"])
    # by hand: fixed 16 + 0; bf16 units 800+2400+440+800+2160 = 6600; fp32 3840
    close(r["total"], 16 + 0.01 * (6600 + 4.3 * 3840))
    close(r["total_without_c1"], r["total"] - 21.6)
    close(r["all_fp32_primary_and_decay"], r["total"] + 0.01 * 2400 * 3.3)
    fp = lambda b: sum(x[2] for x in s.GO_STEPS[b])
    assert fp("A") == 3840 and fp("B") == 6720
    assert [x[0] for x in s.GO_STEPS["A"] if x[2]] == [s.GO_STEPS["A"][2][0], s.GO_STEPS["A"][5][0]]   # primaries only
    assert s.MONTH_STOP == 120 and s.OTHER_WORK == (20, 40) and s.RUNAWAY_KEPT == 0.65
    assert r["months_after_now_other20"] <= r["months_after_now_other40"]


def test_k_projection_and_probe():
    R = np.random.default_rng(0)
    p = np.full((4000, 10, 3), 0.5)
    hi, lo = R.binomial(4, p + 0.05), R.binomial(4, p - 0.05)
    # no trunk heterogeneity: the projected K=8 variance is half the pure-noise variance
    hw = s.project_hw(hi, lo, 40, 8)
    want = stats.t.ppf(.9875, 39) * 1.29 * np.sqrt(2 * 0.2475 / 8 / 3 / 40)
    close(float(np.median(hw)), float(want), 0.006)
    close(s.probe_pass(20, 0.95, 1), float(stats.binom.sf(17, 20, 0.95)))
    close(s.probe_pass(30, 0.95, 4), float(stats.binom.sf(26, 30, 0.95) ** 4))
    out = s.k_projection(DATA, n=800, seed=1, bases={"m": np.full((50, 3), 0.5)}, deltas=(0.1,), hets=(0.0,), Ts=(40,))[0]
    assert 0.9 < out["median_ratio"] < 1.6 and out["p_realised_ok"] == 1.0 and out["p_false_ok"] == 0.0
    a = s.c1_anchor(DATA, n=600, seed=1, bases={"m": np.full((50, 3), 0.5)}, scens=(s.C1_SCEN[4],))
    close(a[0]["truth_dC1"], 0.15, 1e-5)
    close(a[1]["truth_down"], 0.20, 1e-5)
    assert abs(a[0]["p_partner"] - a[1]["p_partner"]) < 0.08 and a[1]["p_own"] > 0.99


def small_run(name):
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "x")
        res = s.build(DATA, [name], 60, 7, **{name: SMALL.get(name, {})}) if name in s.NEW else \
            s.build(DATA, [name], 60, 7)
        s.atomic_write(out + ".txt", s.render(res, []))
        with open(out + ".txt") as f:
            text = f.read()
    return hashlib.sha256(text.split("Result:\n")[1].encode()).hexdigest()


def test_golden_small_runs():
    with open(GOLDEN) as f:
        want = json.load(f)
    got = {n: small_run(n) for n in s.LEGACY + s.NEW}
    bad = [n for n in got if got[n] != want.get(n)]
    assert not bad, f"small-run output changed in {bad}"


def test_cli_guard_and_outputs():
    try:
        s.main(["--only", "pilot_sd"])
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("a partial run without --out must not replace the results")
    with tempfile.TemporaryDirectory() as d:
        s.main(["--only", "pilot_sd", "--out", os.path.join(d, "y")])
        with open(os.path.join(d, "y.json")) as f:
            j = json.load(f)
        assert list(j["sections"]) == ["pilot_sd"] and j["meta"]["design_pins"]
        assert sorted(os.listdir(d)) == ["y.json", "y.txt"]


def test_pins_flag_a_changed_design():
    old = dict(s.PINNED)
    try:
        s.PINNED["DESIGN_F1_GATE.md"] = "0" * 64
        assert s.pins()["DESIGN_F1_GATE.md"]["same"] is False
    finally:
        s.PINNED.clear()
        s.PINNED.update(old)


if __name__ == "__main__":
    if "--golden" in sys.argv:
        os.makedirs(os.path.dirname(GOLDEN), exist_ok=True)
        s.atomic_write(GOLDEN, json.dumps({n: small_run(n) for n in s.LEGACY + s.NEW}, indent=1) + "\n")
        sys.exit(0)
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(e)[:300])
    print("ALL OK" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)
