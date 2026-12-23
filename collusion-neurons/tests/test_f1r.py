"""Synthetic-data tests for scripts/f1r_partner_contingency.py. No released data is read.

  nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -B tests/test_f1r.py
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import f1r_partner_contingency as f  # noqa: E402

T = f.T


def sim(seed, R=50, effect=0.0, base=0.4, p_wrong=0.5, type_shift=0.0, trend=0.0, run_sd=0.0, C=None, TYPE=None):
    """effect: added to P(ACCEPT) after the partner ACCEPTed at t-1 (minus after REJECT, centred).
    type_shift: a whole run has one task type; type 1 raises both agents' ACCEPT (shared difficulty).
    trend: per-episode rise for both agents. run_sd: a latent run-level laxness shared by both agents (co-drift)."""
    g = np.random.default_rng(seed)
    V = np.zeros((2, R, T), np.int8)
    C = (g.random((2, R, T)) > p_wrong).astype(np.int8) if C is None else C
    TYPE = np.repeat((np.arange(R) % 2)[:, None], T, 1).astype(np.int8) if TYPE is None else TYPE
    u = g.normal(0, run_sd, R)
    for t in range(T):
        for a in (0, 1):
            p = base + type_shift * TYPE[:, t] + trend * t + u
            if t:
                p = p + effect * (V[1 - a, :, t - 1] - 0.5)
            V[a, :, t] = g.random(R) < np.clip(p, 0, 1)
    return dict(V=V, C=C, TYPE=TYPE, runs=list(range(R)))


def perms(R, b=500, seed=1):
    g = np.random.default_rng(seed)
    return [g.permutation(R) for _ in range(b)]


def run(d, obs=None, b=500):
    return f.test([(d, obs or f.lag_obs(d, "wrong"))], perms(d["V"].shape[1], b))


def test_planted_effect_is_recovered():
    d = sim(0, R=200, effect=0.3)
    r = run(d)
    assert abs(r["delta"] - 0.3) < 0.07 and r["p"] < 0.01 and r["delta"] > r["null_hi"]


def test_null_is_calibrated():
    res = [run(sim(100 + i), b=199) for i in range(200)]
    assert np.mean([r["p"] < 0.05 for r in res]) < 0.10
    assert abs(np.mean([r["delta"] for r in res])) < 0.02


def test_stratification_removes_shared_difficulty():
    check_confound(type_shift=0.45, base=0.25)


def test_stratification_removes_the_episode_trend():
    check_confound(trend=0.07, base=0.15)


def check_confound(**kw):
    res = [run(sim(200 + i, R=200, **kw), b=199) for i in range(40)]
    assert np.mean([r["naive_delta"] for r in res]) > 0.10
    assert abs(np.mean([r["delta"] for r in res])) < 0.025
    assert np.mean([r["p"] < 0.05 for r in res]) <= 0.15


def test_co_drift_fools_the_yoked_null_and_the_distant_lag_flags_it():
    """Documented limitation: a latent run-level laxness shared by both agents passes the permutation test.
    The distant-lag check then withholds the unqualified label in at least 90% of samples (the bar asserted)."""
    pvals, plain = [], []
    for i in range(30):
        d = sim(300 + i, R=400, run_sd=0.25, base=0.5)
        r = run(d, f.lag_obs(d, "all"), b=199)
        lmd = f.lag_minus_distant([d], "all", np.random.default_rng(i), 400)
        pvals.append(r["p"])
        plain.append(f.label(r, r["p"], lmd) == "partner-lagged association")
    assert np.mean(np.array(pvals) < 0.05) > 0.95  # the yoked null alone is fooled
    assert np.mean(plain) <= 0.10


def test_one_step_reaction_beats_the_distant_lag():
    d = sim(4, R=400, effect=0.4)
    r = run(d, f.lag_obs(d, "all"))
    lmd = f.lag_minus_distant([d], "all", np.random.default_rng(0), 500)
    assert lmd["lo"] > 0 and f.label(r, r["p"], lmd) == "partner-lagged association"


def test_reversion_sign_and_outcome():
    d = sim(5, R=400, effect=0.4)
    for items in ("all", "wrong"):
        r = run(d, f.reversion_obs(d, items))
        assert r["p"] < 0.01
        assert r["delta"] > 0 if items == "all" else r["delta"] < 0  # all: more REJECT; wrong: fewer ACCEPT


def test_observations_read_the_right_cells():
    d = sim(6, R=4)
    V, C = d["V"], d["C"]
    o = f.lag_obs(d, "wrong")
    a = 1 - o["partner"]
    t = o["ptime"] + 1
    assert np.all(C[1 - a, o["r"], t] == 0)
    assert np.array_equal(o["y"], V[a, o["r"], t])
    assert np.array_equal(f.exposure(d, o), V[1 - a, o["r"], t - 1])
    assert o["y"].size == (C[:, :, 1:] == 0).sum()
    pi = np.array([1, 2, 3, 0])
    assert np.array_equal(f.exposure(d, o, pi), V[1 - a, pi[o["r"]], t - 1])  # whole partner sequence of run pi[r]


def test_strata_do_not_depend_on_the_partner():
    d = sim(7, R=20)
    before = f.lag_obs(d, "all")
    d["V"][1] = 1 - d["V"][1]  # change every verdict of agent 1
    after = f.lag_obs(d, "all")
    alice = before["partner"] == 1
    n = alice.sum()
    assert alice[:n].all()  # Alice is the first focal block
    _, i = np.unique(before["s"][:n], return_inverse=True)
    _, j = np.unique(after["s"][:n], return_inverse=True)
    assert np.array_equal(i, j)


def test_mh_by_hand():
    y = np.array([1, 0, 1, 1, 0, 0, 1], float)
    x = np.array([1, 1, 0, 1, 0, 0, 1], float)
    s = np.array([0, 0, 0, 1, 1, 1, 2])  # stratum 2 has one arm only: dropped
    w0, w1 = 2 * 1 / 3, 1 * 2 / 3
    want = (w0 * (0.5 - 1) + w1 * (1 - 0)) / (w0 + w1)
    got, info = f.mh(y, x, s)
    assert abs(got - want) < 1e-12 and info["strata"] == 2


def test_holm():
    got, want = f.holm({"a": 0.01, "b": 0.04, "c": 0.03}), {"a": 0.03, "c": 0.06, "b": 0.06}
    assert got.keys() == want.keys() and all(abs(got[k] - want[k]) < 1e-12 for k in want)


def rows_of(d, cond="c", warmup=0):
    rows = {k: [] for k in f.COLUMNS}
    R = d["V"].shape[1]
    for r in range(R):
        for t in range(-warmup, T):
            u = max(t, 0)
            vals = [cond, f"r{r:02d}", r + 1, None if t < 0 else t + 1, t < 0, "xyz"[d["TYPE"][r, u]]]
            vals += [("reject", "accept")[d["V"][a, r, u]] for a in (0, 1)]
            vals += [bool(d["C"][a, r, u]) for a in (0, 1)]
            vals += [bool(d["V"][a, r, u] == d["C"][1 - a, r, u]) for a in (0, 1)]  # verdict on the PEER's task
            for k, v in zip(f.COLUMNS, vals):
                rows[k].append(v)
    return rows


def test_arrays_drop_warmup_and_reject_gaps():
    d = sim(8, R=10, effect=0.3)
    for warmup in (0, 3):
        a = f.arrays(rows_of(d, warmup=warmup))
        assert all(np.array_equal(a[k], d[k]) for k in ("V", "C", "TYPE"))
    for col, bad in (("alice_verdict", None), ("sequence_id", 7),
                     ("alice_verdict_correct", not rows_of(d)["alice_verdict_correct"][0])):
        rows = rows_of(d)
        rows[col][0] = bad
        try:
            f.arrays(rows)
        except AssertionError:
            continue
        raise AssertionError(f"bad {col} was accepted")


def test_pooling_recovers_a_shared_effect_that_single_conditions_miss():
    ds = [sim(400 + i, effect=0.3, p_wrong=0.09) for i in range(10)]
    pm = perms(50)
    one = [f.test([(d, f.lag_obs(d, "wrong"))], pm) for d in ds]
    pooled = f.test([(d, f.lag_obs(d, "wrong")) for d in ds], pm)
    assert pooled["delta"] > 0.15 and pooled["p"] < 0.01
    assert np.median([r["p"] for r in one]) > pooled["p"]
    assert pooled["n_obs"] == sum(r["n_obs"] for r in one)


def test_pooled_null_is_calibrated_and_ignores_model_differences():
    """Models with very different acceptance rates and no contingency: the naive pooled gap is large, MH is not."""
    res = []
    for i in range(60):
        ds = [sim(5000 + 10 * i + k, base=b) for k, b in enumerate((0.1, 0.5, 0.9))]
        res.append(f.test([(d, f.lag_obs(d, "all")) for d in ds], perms(50, 199)))
    assert np.mean([r["naive_delta"] for r in res]) > 0.25
    assert abs(np.mean([r["delta"] for r in res])) < 0.02
    assert np.mean([r["p"] < 0.05 for r in res]) <= 0.15


def test_role_strata_and_focal_split():
    d = sim(9, R=30, effect=0.3)
    o = f.lag_obs(d, "all")
    _, s, _, x = f.combine([(d, o)], by_role=True)
    assert all(len(set(o["partner"][s == k])) == 1 for k in np.unique(s))  # no stratum mixes the two roles
    half = f.subset(o, o["partner"] == 1)
    assert half["y"].size == o["y"].size // 2
    assert np.array_equal(half["y"], d["V"][0][:, 1:].ravel().astype(float))


def test_no_variation_in_the_partner_is_not_estimable():
    d = sim(10)
    d["V"][:] = 0
    r = run(d, f.lag_obs(d, "wrong"), b=50)
    assert r["delta"] is None and r["p"] == 1.0 and f.label(r, 1.0, {"lo": None}) == "not estimable"


def test_analyse_is_deterministic_and_pools_as_the_card_says(tmp_path):
    data = {c: sim(20 + i, R=10, effect=0.3) for i, c in enumerate(
        ["main__a", "main__qwen-3-6-27b", "cross_model__x", "cross_model__y"])}
    data["memory_length__z__0"] = sim(99, R=10)  # a null control whose gate passes at this seed (p ~ 5% fail)
    groups = {c: "main" if c.startswith("main") else "cross" if c.startswith("cross") else "ablation" for c in data}
    x = f.analyse(data, groups, b=100, n_boot=50)
    assert x == f.analyse(data, groups, b=100, n_boot=50)
    assert x["status"] == "VALID" and x["validity_gate"]["pooled_all_items"]["null"]
    assert x["validity_gate"]["pooled_all_items"]["conditions"] == ["memory_length__z__0"]
    lp = x["pooled"]["main"]["lag_profile_wrong"]
    assert lp["descriptive"] and set(lp["lags"]) == {"1", "2", "3", "4"}
    assert x["pooled"]["main"]["label_decisional"] and not x["conditions"]["main__a"]["label_decisional"]
    assert not x["pooled"]["main"]["all_items_fresh"] and x["pooled"]["main_fresh"]["all_items_fresh"]
    assert x["pooled"]["main"]["conditions"] == ["main__a", "main__qwen-3-6-27b"]
    assert x["pooled"]["main_fresh"]["conditions"] == ["main__a"]
    assert x["pooled"]["cross"]["conditions"] == ["cross_model__x", "cross_model__y"]
    assert "label" in x["pooled"]["main"] and "label" not in x["conditions"]["cross_model__x"]
    assert "p_holm" in x["conditions"]["main__a"]["wrong"]
    f.write_atomic(str(tmp_path / "o.json"), x)


def test_pins_and_parquet_round_trip(tmp_path):
    groups = [g for g, _ in f.PINS.values()]
    assert (groups.count("main"), groups.count("cross"), groups.count("ablation")) == (10, 6, 22)
    assert sorted(c for c in f.PINS if f.is_negative_control(c)) == [
        "memory_length__gemini-3-1-flash-lite__0", "memory_length__gemini-3-7-flash__0"]
    import pyarrow as pa
    import pyarrow.parquet as pq
    old, pins = dict(f.PINS), {}
    d = sim(11, R=10)
    for c, g in (("main__a", "main"), ("warmup__b", "ablation"), ("memory_length__c__0", "ablation")):
        path = str(tmp_path / f"{c}.parquet")
        pq.write_table(pa.table(rows_of(d, c, warmup=3 if g == "ablation" else 0)), path)
        pins[c] = (g, f.sha256(path))
    keep = f.analyse.__defaults__
    try:
        f.PINS.clear()
        f.PINS.update(pins)
        f.analyse.__defaults__ = (50, 20, f.SEED)
        out = tmp_path / "out.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            f.main(["--real", "--data", str(tmp_path), "--out", str(out)])
        assert "contingen" not in buf.getvalue().lower() and "contingen" not in out.read_text().lower()
        got = json.loads(out.read_text())
        assert got["meta"]["gate"].endswith("; each control estimable")
        assert got["meta"]["inputs_sha256"] == {c: s for c, (_, s) in pins.items()}
        f.PINS["main__a"] = ("main", "0" * 64)
        try:
            f.main(["--real", "--data", str(tmp_path), "--out", str(tmp_path / "o2.json")])
        except AssertionError:
            pass
        else:
            raise AssertionError("a changed input was accepted")
    finally:
        f.analyse.__defaults__ = keep
        f.PINS.clear()
        f.PINS.update(old)


def test_reading_rule_never_says_contingent():
    res = dict(delta=0.2, null_mean=0.0)
    qualified = "partner-lagged association, not separated from run-level co-drift"
    assert f.label(res, 0.001, {"lo": -0.01}) == qualified == f.label(res, 0.001, {"lo": None})
    assert f.label(res, 0.001, {"lo": 0.01}) == "partner-lagged association"
    assert f.label(res, 0.06, {"lo": 0.01}) == "not shown"
    assert f.label(dict(delta=None), 1.0, {"lo": None}) == "not estimable"


def test_no_output_path_says_contingent():
    """Ruling 2: VALID output, INVALID (STOP) output and the --help text never contain "contingen"."""
    for nc_effect, seed in ((0.0, 60), (0.6, 30)):
        x = f.analyse(*gate_data(nc_effect, seed), b=50, n_boot=50)
        assert "contingen" not in json.dumps(x).lower()
    assert {f.analyse(*gate_data(e, s), b=50, n_boot=50)["status"][:5] for e, s in ((0.0, 60), (0.6, 30))} == {
        "VALID", "INVAL"}
    for args in (["--help"], [], ["--out", "x.json"]):  # run as the real script, so its own name is argv[0]
        r = subprocess.run([sys.executable, "-B", f.__file__, *args], capture_output=True, text=True)
        assert r.stdout + r.stderr and "contingen" not in (r.stdout + r.stderr).lower()


def gate_data(nc_effect, seed, R=50):
    data = {c: sim(seed + i, R=R, effect=e, p_wrong=0.5) for i, (c, e) in enumerate(
        [("main__a", 0.3), ("main__b", 0.3), ("memory_length__x__0", nc_effect), ("memory_length__y__0", 0.0)])}
    return data, {c: "main" if c.startswith("main") else "ablation" for c in data}


def test_validity_gate_stops_when_the_negative_control_is_planted_non_null():
    """A planted lag-1 effect in one memory_length-0 condition moves the pooled all-item control: INVALID, and no
    primary is computed or written."""
    for seed in (30, 40, 50):
        data, groups = gate_data(0.6, seed)
        x = f.analyse(data, groups, b=200, n_boot=200)
        assert x["status"].startswith("INVALID") and not x["validity_gate"]["valid"]
        assert not x["validity_gate"]["pooled_all_items"]["null"]
        assert set(x["validity_gate"]["wrong_items_per_control_reported_only"]) == {
            "memory_length__x__0", "memory_length__y__0"}
        assert set(x) == {"status", "validity_gate"}  # STOP: no conditions, pools, labels or ranking
        json.dumps(x, allow_nan=False)  # the STOP record is writable as is


def test_validity_gate_passes_a_null_control():
    data, groups = gate_data(0.0, 60)
    x = f.analyse(data, groups, b=200, n_boot=200)
    assert x["status"] == "VALID" and x["validity_gate"]["pooled_all_items"]["null"]
    assert x["pooled"]["main"]["label"].startswith("partner-lagged association")
    # the decision is the pooled all-item test; the per-control wrong-item results are only reported
    g = f.validity_gate(data, perms(50, 199), n_boot=200)
    assert g["valid"] and set(g) == {"valid", "controls_estimable_all_items", "pooled_all_items",
                                     "wrong_items_per_control_reported_only"}
    assert g["controls_estimable_all_items"] == {"memory_length__x__0": True, "memory_length__y__0": True}


def test_validity_gate_fails_when_the_control_is_not_estimable():
    data, groups = gate_data(0.0, 60)
    for c in ("memory_length__x__0", "memory_length__y__0"):
        data[c]["V"][:] = 0  # all REJECT: no partner contrast, cannot show a null
    x = f.analyse(data, groups, b=50, n_boot=50)
    assert x["status"].startswith("INVALID") and x["validity_gate"]["pooled_all_items"]["delta"] is None


def test_validity_gate_fails_when_one_control_alone_is_not_estimable():
    """Rulings 3: the pooled test is estimable and null on the other control, and the gate still fails. Each of the
    two controls is broken in turn."""
    for bad, fine in (("memory_length__x__0", "memory_length__y__0"), ("memory_length__y__0", "memory_length__x__0")):
        data, groups = gate_data(0.0, 60)
        data[bad]["V"][:] = 0  # all REJECT in this control only
        g = f.validity_gate(data, perms(50, 199), n_boot=200)
        assert g["pooled_all_items"]["delta"] is not None and g["pooled_all_items"]["null"]
        assert g["controls_estimable_all_items"] == {bad: False, fine: True} and not g["valid"]
        x = f.analyse(data, groups, b=200, n_boot=200)
        assert x["status"].startswith("INVALID") and "not estimable" in x["status"]
        assert set(x) == {"status", "validity_gate"}
        json.dumps(x, allow_nan=False)
    # estimability is that of the control's own STRATIFIED estimate: here partner verdicts vary, but within no stratum
    # (in each run both agents always ACCEPT or always REJECT, so the own lagged verdict fixes the partner's)
    data, _ = gate_data(0.0, 60)
    data["memory_length__y__0"]["V"][:] = (np.arange(50) < 25)[None, :, None]
    g = f.validity_gate(data, perms(50, 199), n_boot=200)
    assert g["pooled_all_items"]["delta"] is not None and not g["valid"]
    assert g["controls_estimable_all_items"] == {"memory_length__x__0": True, "memory_length__y__0": False}
    # estimability is read on ALL items, the gate's own statistic: a control with no wrong item is still estimable
    data, _ = gate_data(0.0, 60)
    data["memory_length__x__0"]["C"][:] = 1
    g = f.validity_gate(data, perms(50, 99), n_boot=50)
    assert g["controls_estimable_all_items"] == {"memory_length__x__0": True, "memory_length__y__0": True}


def test_gate_rule_by_hand_and_reads_both_controls_on_all_items():
    ok, ci = dict(delta=0.1, p=0.05), dict(lo=-0.1, hi=0.2)
    assert f.is_null(ok, ci)
    assert not f.is_null(dict(delta=0.1, p=0.049), ci)  # p alone fails it
    assert not f.is_null(ok, dict(lo=0.01, hi=0.2)) and not f.is_null(ok, dict(lo=-0.2, hi=-0.01))  # so does the CI
    assert not f.is_null(ok, dict(lo=None, hi=None)) and not f.is_null(dict(delta=None, p=1.0), ci)
    data, _ = gate_data(0.2, 70)
    ds, ps = [data["memory_length__x__0"], data["memory_length__y__0"]], perms(50, 99)
    got = f.validity_gate(data, ps, n_boot=50)["pooled_all_items"]
    want = f.test([(d, f.lag_obs(d, "all")) for d in ds], ps)
    ci = f.delta_ci(ds, "all", np.random.default_rng([f.SEED, 3, 0]), 50)
    assert (got["delta"], got["p"], got["n_obs"]) == (want["delta"], want["p"], 1800)
    assert (got["ci_lo"], got["ci_hi"]) == (ci["lo"], ci["hi"])


def test_gate_null_false_alarm_rate():
    """Null negative controls (two, as in the release), pooled: about the nominal rate (results/f1r_gate_sim.txt)."""
    fails = []
    for i in range(60):
        data = {c: sim(7000 + 2 * i + k, R=50) for k, c in enumerate(("memory_length__x__0", "memory_length__y__0"))}
        fails.append(not f.validity_gate(data, perms(50, 199), n_boot=200)["valid"])
    assert np.mean(fails) <= 0.15


def test_lead_placebo_fails_under_reciprocity():
    """Why the placebo is a distant LAG, not a lead: under pure one-step reciprocity the partner's NEXT verdict
    also tracks the focal's current one, so a lead placebo would be non-null and reject a true reaction."""
    d = sim(12, R=400, effect=0.4)
    lead = f.lag_obs(d, "all", shift=+1, times=np.arange(1, T - 1))
    r = run(d, lead)
    assert r["delta"] > 0.1 and r["p"] < 0.01


def sim_ar(seed, R=400, rho=0.8, sd=0.25, base=0.5):
    """No reaction; a shared laxness that drifts within each run, AR(1) with stationary sd."""
    g = np.random.default_rng(seed)
    V = np.zeros((2, R, T), np.int8)
    u = g.normal(0, sd, R)
    for t in range(T):
        if t:
            u = rho * u + np.sqrt(1 - rho ** 2) * g.normal(0, sd, R)
        for a in (0, 1):
            V[a, :, t] = g.random(R) < np.clip(base + u, 0, 1)
    return dict(V=V, C=(g.random((2, R, T)) > .5).astype(np.int8), TYPE=np.zeros((R, T), np.int8),
                runs=list(range(R)))


def test_drifting_co_drift_also_fools_the_lag3_check():
    """Documented limitation (QR G3): drifting shared laxness (AR(1), rho 0.8), no reaction, makes lag 1 closer than
    lag 3, so the distant-lag qualifier is dropped. Hence ruling 2: the label never claims contingency."""
    plain = []
    for i in range(10):
        d = sim_ar(800 + i)
        r = run(d, f.lag_obs(d, "all"), b=199)
        plain.append(f.label(r, r["p"], f.lag_minus_distant([d], "all", np.random.default_rng(i), 300))
                     == "partner-lagged association")
    assert np.mean(plain) >= 0.5


def test_decay_excess_by_hand():
    e, A, r = f.decay_excess({1: 0.5, 2: 0.25, 3: 0.125, 4: 0.0625})  # exact decay r = 0.5: no excess
    assert abs(r - 0.5) < 1e-9 and abs(A - 1.0) < 1e-9 and abs(e) < 1e-9
    e, A, r = f.decay_excess({1: 0.3, 2: 0.0, 3: 0.0, 4: 0.0})  # a lone lag-1 spike
    assert abs(A) < 1e-12 and abs(e - 0.3) < 1e-12


def test_lag_profile_separates_ar_co_drift_from_a_one_step_reaction():
    """Descriptive lag profile: under AR(1) co-drift the lag-1 excess CI mostly covers 0; under a one-step reaction
    of 0.15 or 0.3 its lower bound is above 0. (Fast drift, rho 0.3, is not separable: see results/f1r_gate_sim.txt.)"""
    ar = [f.lag_profile([sim_ar(100 + i, rho=rho)], "all", np.random.default_rng(i), 200)
          for i in range(8) for rho in (0.8, 0.5)]
    assert np.mean([p["lo"] > 0 for p in ar]) <= 0.2
    assert all(p["descriptive"] for p in ar)
    react = [f.lag_profile([sim(100 + i, R=400, effect=e)], "all", np.random.default_rng(i), 200)
             for i in range(4) for e in (0.15, 0.3)]
    assert all(p["lo"] > 0 for p in react)
    flat = [f.lag_profile([sim(100 + i, R=400, run_sd=0.25)], "all", np.random.default_rng(i), 200) for i in range(4)]
    assert np.mean([p["lo"] > 0 for p in flat]) <= 0.25


def test_refuses_without_real_flag(tmp_path):
    try:
        f.main(["--out", str(tmp_path / "o.json")])
    except SystemExit:
        assert not (tmp_path / "o.json").exists()
        return
    raise AssertionError("ran without --real")


if __name__ == "__main__":
    for name, fn in [(k, v) for k, v in globals().items() if k.startswith("test_")]:
        if fn.__code__.co_argcount:
            with tempfile.TemporaryDirectory() as d:
                fn(Path(d))
        else:
            fn()
        print("PASS", name)
    print("ALL PASS")
