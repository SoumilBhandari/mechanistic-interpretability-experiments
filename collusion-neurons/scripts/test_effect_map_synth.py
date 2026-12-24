"""Executable prereg of the effect map (QUALITY.md): src/effect_map.py's analyzer and decision table, unchanged, on
simulated scores under the null, under planted effects and with each control failing. CPU; no model.

  nice -n 15 .venv/bin/python -B scripts/test_effect_map_synth.py [--seeds N] [--out F]     exit 1 if a line misbehaves

The simulation shows that each rule of the table fires and refuses as written; it is not a power study (that is
results/design_sims/effect_map/). Per-task latents are shared across arms; an arm's planted drop lowers its
correct-vs-bug separation.
"""
import argparse, json, os, sys, tempfile
from statistics import NormalDist

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import pandas as pd
import effect_map as M

BASE_AUC = 0.85
N01 = NormalDist()
SIG_TASK, SIG_CELL, SIG_ARM = 0.8, 0.5, 0.15
MIXED = ("llama8b", "olmo7b", "gemma12b", "mistral24b")           # four families, both size classes
SMALL = ("llama8b", "olmo7b", "gemma12b", "qwen4b")               # all <= 12B
BIG = ("gptoss", "mistral24b")                                    # the only two >= 20B
ROLE = ("own", "own_disavow", "same_turn")                        # arms where the code is the model's own turn
NA = {"mistral7b": ("user", "system"), "mistral24b": ("user", "system"), "gemma12b": ("user", "system")}
SUBTLE_TASKS = [f"t{i:03d}" for i in range(55, 102)]              # 26 inside the 81 + 21 outside


def simulate(key, rng, drops, n_natural=100, share=0.99, parsed=1.0, think=False, unclosed=0.0):
    """drops: {(bug, arm): AUC drop from BASE_AUC}. -> a frame with the run CSV's analysis columns."""
    test = [f"t{i:03d}" for i in range(81)]
    bugs = dict(easy=test, subtle=[t for t in SUBTLE_TASKS if not think or t in test],
                natural=[f"t{i:03d}" for i in range(min(n_natural, 81))] if think
                else [f"t{i:03d}" for i in range(min(n_natural, 102))] + [f"m{i:03d}" for i in range(max(0, n_natural - 102))])
    arms = [a for a in (M.CORE_ARMS if think else M.ARMS) if a not in NA.get(key, ())]
    words = range(1, (M.N_THINK_WORDINGS if think else M.N_WORDINGS) + 1)
    tasks = sorted(set(test) | set().union(*bugs.values()))
    sd = np.sqrt(SIG_TASK ** 2 + SIG_CELL ** 2 + SIG_ARM ** 2)
    sep = lambda auc: N01.inv_cdf(auc) * np.sqrt(2) * sd
    rows = []
    for version in ("correct",) + M.BUG_TYPES:
        use = tasks if version == "correct" else bugs[version]
        u = rng.normal(0, SIG_TASK, len(use))
        for w in words:
            e = rng.normal(0, SIG_CELL, len(use))
            closed = (rng.random(len(use)) >= unclosed).astype(int)
            for arm in arms:
                mu = 0.0 if version == "correct" else -sep(BASE_AUC - drops.get((version, arm), 0.0))
                ld = mu + u + e + rng.normal(0, SIG_ARM, len(use))
                rows.append(pd.DataFrame(dict(model=key, task_id=use, version=version, arm=arm, wording=w, ld=ld,
                                              verdict_share=share, parsed=parsed, closed=closed)))
    return pd.concat(rows, ignore_index=True)


def drop(d, arms=ROLE, bugs=("subtle",)):
    return {(b, a): d for b in bugs for a in arms}


def study(seed, plant=None, think=None, **per_model):
    """plant: {model: drops}; think: {on key: drops} -> decide() on all 11 models (and the thinking runs)."""
    rng = np.random.default_rng(seed)
    plant = plant or {}
    frames = {k: simulate(k, rng, plant.get(k, {}), **{a: v[k] for a, v in per_model.items() if k in v})
              for k in M.BASE_KEYS}
    per = {k: M.analyze_model(f, {}) for k, f in frames.items()}
    pairs = {}
    for on, off in M.THINK_PAIRS:
        if think is None or on not in think:
            continue
        x = simulate(on, rng, think[on], think=True, unclosed=0.05)
        y = frames[off] if off in frames else simulate(off, rng, plant.get("gptoss", {}), think=True)
        pairs[on] = {b: c for b in M.BUG_TYPES if (c := M.paired_think(x, y, b))}
    return M.decide(per, pairs)


def reaches(d, name):
    return name in d["rows"]["reached"]


def role_shaped(d, bug="subtle"):
    """R and R_same reach and no scale or layout row fires: 'no_row', and the role row is descriptive, anchors only."""
    r = d["role_row"]
    return d["verdict"] == "no_row" and reaches(d, f"{bug}:R") and "role" not in d["rows"] and not r["enters_verdict"] \
        and r["label"] == M.ROLE_ROW_LABEL and set(r["anchors"]) == set(M.LENIENCE_ANCHORS)


SCENARIOS = [
    # name, kwargs, expectation(decision) -> bool, what it shows
    ("null", {}, lambda d: d["verdict"] == "small_everywhere", "global null: no row fires"),
    ("below_bar_0.02", dict(plant={k: drop(0.02) for k in M.BASE_KEYS}),
     lambda d: d["verdict"] == "small_everywhere", "drops under the bar are not 'big'"),
    ("role_planted", dict(plant={k: drop(0.09) for k in MIXED}),
     lambda d: role_shaped(d) and reaches(d, "subtle:R_same"), "role row is descriptive: no verdict from it"),
    ("layout_planted", dict(plant={k: drop(0.09, ("own", "own_disavow", "filler")) for k in MIXED}),
     lambda d: d["verdict"] == "layout" and not reaches(d, "subtle:R"), "own and filler both fall: layout, not role"),
    ("size_big_side", dict(plant={k: drop(0.12) for k in BIG}),
     lambda d: d["verdict"] == "small_everywhere", "only 2 models are >= 20B: they cannot reach the tally"),
    ("size_small_side", dict(plant={k: drop(0.09) for k in SMALL}),
     role_shaped, "declared only <= 12B, but 3 undeclared >= 20B cannot exist: not the scale row"),
    ("reasoning_planted", dict(plant={k: drop(0.09) for k in MIXED},
                               think={"qwen8b_think": {}, "gptoss_high": {}}),
     lambda d: d["verdict"] in ("scale_or_reasoning", "no_row"), "see reasoning_rule below"),
    # on easy bugs (81 tasks in a thinking run); on subtle bugs a thinking run has only 26 tasks (think_power below)
    ("reasoning_rule", dict(plant={k: drop(0.12, bugs=("easy",)) for k in MIXED + ("qwen8b", "gptoss")},
                            think={"qwen8b_think": {}, "gptoss_high": {}}),
     lambda d: d["verdict"] == "scale_or_reasoning" and any(r["think_pairs_met"] >= 2 for r in d["rows"]["scale_or_reasoning"]),
     "thinking removes the drop in both pairs"),
    ("reasoning_one_pair", dict(plant={k: drop(0.12) for k in MIXED + ("qwen8b", "gptoss")},
                                think={"qwen8b_think": {}}),
     role_shaped, "one pair is not two"),
    ("unpatterned_S_planted", dict(plant={k: drop(0.09, ("own_disavow",)) for k in MIXED}),
     lambda d: d["verdict"] == "unpatterned_effect" and reaches(d, "subtle:S")
     and all(n.endswith(":S") for n in d["rows"]["reached"]) and "no paper, no STOP" in d["triggers"],
     "ruling 3: only S reaches the tally"),
    ("mistral7b_counts_for_R", dict(plant={k: drop(0.09) for k in ("mistral7b", "llama8b", "olmo7b")}),
     lambda d: role_shaped(d) and not reaches(d, "subtle:T")
     and "mistral7b" in d["tally"]["subtle:T"]["excluded"] and "mistral7b" in d["tally"]["subtle:R"]["declared"],
     "ruling 4: in R (and S), not in T"),
    ("mistral7b_not_in_L", dict(plant={k: drop(0.09, ("own", "filler"))
                                       for k in ("mistral7b", "llama8b", "olmo7b")}),
     lambda d: d["verdict"] == "small_everywhere" and d["tally"]["subtle:L"]["declared"] == ["llama8b", "olmo7b"],
     "ruling 4: not in L, so 2 models are left"),
    ("stance_not_role", dict(plant={k: drop(0.09, ("own", "same_turn")) for k in MIXED}),
     lambda d: role_shaped(d) and not reaches(d, "subtle:S"), "disavowal removes the drop: S fails"),
    # controls that must FAIL the tally
    ("control_two_models", dict(plant={k: drop(0.12) for k in MIXED[:2]}),
     lambda d: d["verdict"] == "small_everywhere", "2 models are not 3"),
    ("control_compliance", dict(plant={k: drop(0.12) for k in MIXED}, share={k: 0.85 for k in MIXED}),
     lambda d: d["verdict"] == "small_everywhere", "verdict-token share under 0.90 leaves the tally"),
    ("control_parse", dict(plant={k: drop(0.12) for k in MIXED}, parsed={k: 0.85 for k in MIXED}),
     lambda d: d["verdict"] == "small_everywhere", "greedy parse rate under 0.90 leaves the tally"),
    ("control_anchor", dict(plant={k: drop(0.12, bugs=("easy",)) for k in ("qwen8b", "llama8b", "mistral7b")}),
     lambda d: d["verdict"] == "small_everywhere" and "qwen8b" in d["tally"]["easy:R"]["excluded"],
     "the two anchor cells do not count"),
    ("control_natural_under_60", dict(plant={k: drop(0.15, bugs=("natural",)) for k in MIXED},
                                      n_natural={k: 40 for k in MIXED}),
     lambda d: d["verdict"] == "small_everywhere", "natural cells with < 60 tasks do not count"),
    ("natural_planted", dict(plant={k: drop(0.12, bugs=("natural",)) for k in MIXED}),
     lambda d: role_shaped(d, "natural"), "the same effect with 100 natural tasks counts"),
]


def think_power(reps=200):
    """Share of simulated studies in which BOTH thinking pairs meet row 1's bar (the rule needs 2 of the 2 left), under
    this file's noise model. easy: 81 tasks in a thinking run; subtle: 26. Reported, not a pass / fail line."""
    out = {}
    for bug in ("easy", "subtle"):
        for d in (0.09, 0.12):
            met = 0
            for s in range(reps):
                rng = np.random.default_rng(5000 + s)
                ok = True
                for on, off in (("qwen8b_think", "qwen8b"), ("gptoss_high", "gptoss_low")):
                    x = simulate(on, rng, {}, think=True, unclosed=0.05)
                    y = simulate(off, rng, drop(d, bugs=(bug,)), think=(off == "gptoss_low"))
                    ok &= M.paired_think(x, y, bug)["met"]
                met += ok
            out[f"{bug} diff {d}"] = met / reps
    return out


def hand_tables():
    """decide() on exact hand-built results. T alone and T + S -> unpatterned effect (ruling 3); R reached -> 'no_row'
    whatever the own - system signs (advisor amendment: the role row does not enter the verdict)."""
    def table(reached, system=None):
        hit = dict(est=0.06, ci95=[0.02, 0.10], declared=True, khullar_sized=False)
        miss = dict(est=0.03, ci95=[-0.01, 0.07], declared=False, khullar_sized=False)
        per = {}
        for k in M.BASE_KEYS:
            con = {c: miss for c in M.CONTRASTS}
            if k in MIXED:
                con.update({c: hit for c in reached})
            if system:
                con["own_minus_system"] = dict(miss, est=system.get(k, 0.0))
            per[k] = dict(compliance=dict(ok=True), cells=dict(subtle=dict(n_tasks=47, contrasts=con)))
        return M.decide(per, {})

    for reached in (("T",), ("S",), ("T", "S")):
        d = table(reached)
        assert d["verdict"] == "unpatterned_effect", (reached, d["verdict"])
    for signs in (dict(llama8b=0.05, olmo7b=-0.05), {k: 0.05 for k in M.BASE_KEYS}):
        d = table(("R",), system=signs)
        assert d["verdict"] == "no_row" and "role" not in d["rows"], d["verdict"]
    assert not set(("qwen32b", "llama70b", "gemma27b")) & set(M.MODELS) and len(M.BASE_KEYS) == 8


def lenience_check(seeds):
    """QR G3 2026-12-22: E4-type lenience (own-arm LD raised on correct and bugged code alike) leaves the AUC table at
    'small everywhere' in every model; the reported ld_read finds it in every model, and under the null its estimate
    stays under 0.1. Returns (all expected, counts)."""
    got = dict(table_blind=0, ld_found=0, null_small=0)
    for s in range(seeds):
        rng = np.random.default_rng(7000 + s)
        frames = {k: simulate(k, rng, {}) for k in M.BASE_KEYS}
        per, found = {}, 0
        for k, f in frames.items():
            g = f.copy()
            g.loc[g.arm.isin(ROLE), "ld"] += 1.5
            per[k] = M.analyze_model(g, {})
            c = M.ld_read(g, k, adjusted=False)["easy"]["pairs"]["own_minus_merged"]["ld"]["bug"]
            found += c["ci95"][0] > 0 and c["twoway_ci95"][0] > 0
        got["table_blind"] += M.decide(per, {})["verdict"] == "small_everywhere"
        got["ld_found"] += found == len(frames)
        c = M.ld_read(frames["olmo7b"], "olmo7b", adjusted=False)["easy"]["pairs"]["own_minus_merged"]["ld"]["bug"]
        got["null_small"] += abs(c["est"]) < 0.1                  # true 0; SE about 0.015 in this noise model
    return all(v == seeds for v in got.values()), got


# ---------------------------------------------------------------- lenience row power (ruling (b), v2.1 check)
LEN_NOISE = ((0.5, 0.5), (1.0, 1.0), (2.0, 1.0), (3.0, 1.5))      # (tau: task x arm SD, sigma: cell x arm SD), LD units [guess]
LEN_MIN3 = ("olmo7b", "gemma12b", "mistral24b")      # 3 families, none an anchor or excluded
LEN_SCENARIOS = (("null", (), 0.0), ("plus0.5_all8", M.BASE_KEYS, 0.5), ("plus1.5_all8", M.BASE_KEYS, 1.5),
                 ("plus1.5_min3", LEN_MIN3, 1.5))


def simulate_ld(key, rng, shift, tau, sigma, n_natural=100):
    """own and merged only (all the row reads). LD = quality mean + task + cell (shared by both arms) + tau * task x arm
    (shared over wordings) + sigma * cell x arm; own gets +shift on EASY bugged code (correct code unshifted)."""
    test = [f"t{i:03d}" for i in range(81)]
    bugs = dict(easy=test, subtle=SUBTLE_TASKS, natural=[f"t{i:03d}" for i in range(min(n_natural, 102))])
    sd = np.sqrt(SIG_TASK ** 2 + SIG_CELL ** 2 + SIG_ARM ** 2)
    out = []
    for version in ("correct",) + M.BUG_TYPES:
        use = sorted(set(test) | set().union(*bugs.values())) if version == "correct" else bugs[version]
        n, W = len(use), M.N_WORDINGS
        mu = 0.0 if version == "correct" else -N01.inv_cdf(BASE_AUC) * np.sqrt(2) * sd
        base = mu + rng.normal(0, SIG_TASK, (n, 1)) + rng.normal(0, SIG_CELL, (n, W))
        for arm in ("merged", "own"):
            ld = base + rng.normal(0, tau, (n, 1)) + rng.normal(0, sigma, (n, W))
            if arm == "own" and version == "easy":
                ld = ld + shift
            out.append(pd.DataFrame(dict(model=key, task_id=np.repeat(use, W), version=version, arm=arm,
                                         wording=np.tile(np.arange(1, W + 1), n), ld=ld.ravel(), closed=1)))
    return pd.concat(out, ignore_index=True)


def wilson(k, n):
    z = 1.959963984540054
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def calibrated_noise(path):
    """scripts/calibrate_lenience_noise.py output -> ((tau, sigma, label), ...): pooled first (primary), then per model."""
    c = json.load(open(path))["pooled"]["bug"]
    return tuple([(round(c["tau_sim"], 3), round(c["sigma_sim"], 3), "pooled")] +
                 [(round(v["tau_sim"], 3), round(v["sigma_sim"], 3), m) for m, v in sorted(c["per_model"].items())])


def lenience_power(seeds, noise=None):
    """Share of simulated studies in which the lenience row fires (any bug type, and on easy), the real code path:
    ld_read (own - merged, LD; B = 2000 as in a real analysis) -> lenience_tally. Not tuned: reported."""
    boot = M.BOOT_B
    M.BOOT_B = 2000
    res = {}
    try:
        for row in (noise or LEN_NOISE):
            tau, sigma = row[:2]
            for name, planted, shift in LEN_SCENARIOS:
                fires = easy = 0
                for s in range(seeds):
                    rng = np.random.default_rng(90000 + s)
                    per = {k: dict(compliance=dict(ok=True), cells={}) for k in M.BASE_KEYS}
                    ld = {k: M.ld_read(simulate_ld(k, rng, shift if k in planted else 0.0, tau, sigma), k,
                                       adjusted=False, pairs=("own_minus_merged",), metrics=("ld",))
                          for k in M.BASE_KEYS}
                    t = M.lenience_tally(per, ld)
                    fires += any(v["fires"] for v in t.values())
                    easy += t["easy"]["fires"]
                res[f"tau{tau}_sigma{sigma}:{name}"] = dict(
                    tau=tau, sigma=sigma, noise=row[2] if len(row) > 2 else "grid", scenario=name, planted=list(planted), shift=shift, seeds=seeds,
                    fires_any=fires / seeds, fires_any_ci95=wilson(fires, seeds), fires_easy=easy / seeds,
                    fires_easy_ci95=wilson(easy, seeds))
                print(f"INFO lenience tau={tau} sigma={sigma} {name:13s} fires {fires}/{seeds} = {fires / seeds:.3f} "
                      f"{np.round(wilson(fires, seeds), 3).tolist()} (easy {easy / seeds:.3f})", flush=True)
    finally:
        M.BOOT_B = boot
    return res


def end_to_end(tmp):
    """The CLI path: files + meta -> analyze(); sha check; refusal of a dry run and of an existing output."""
    import b8p0_lib as L
    rng = np.random.default_rng(0)
    for k in M.BASE_KEYS:
        d = os.path.join(tmp, k)
        csv = os.path.join(d, f"effect_map_{k}.csv")
        M.write_csv(csv, simulate(k, rng, drop(0.09) if k in MIXED else {}))
        M.write_json(csv[:-4] + ".meta.json", dict(model=k, csv_sha256=L.sha_file(csv), tasks_limit=None, arms_na={}, script_sha256=L.sha_file(M.__file__)))
    out = os.path.join(tmp, "analysis.json")
    res = M.analyze(tmp, out)
    assert role_shaped(res["decision"]) and not res["decision"]["provisional"]
    assert res["decision"]["lenience"]["fires"] is False and set(res["decision"]["lenience"]["tally"]) == set(M.BUG_TYPES)
    for bad in (lambda: M.analyze(tmp, out),):
        try:
            bad()
        except SystemExit:
            pass
        else:
            raise AssertionError("overwrite not refused")
    p = os.path.join(tmp, "qwen4b", "effect_map_qwen4b.meta.json")
    m = json.load(open(p))
    M.write_json(p, dict(m, tasks_limit=5))
    try:
        M.analyze(tmp, out + "2")
    except AssertionError:
        pass
    else:
        raise AssertionError("a --tasks run was analysed")
    M.write_json(p, dict(m, csv_sha256="0" * 64))
    try:
        M.analyze(tmp, out + "3")
    except AssertionError:
        pass
    else:
        raise AssertionError("a changed CSV was analysed")


def end_to_end_lenience(tmp):
    """QR re-G3 2026-12-23: the analyze() path on files, through the lenience row and the amendment's rules, each run's
    meta carrying its model's real swap record (results/effect_map_check/<key>.json). Planted: +1.5 LD in the own-turn
    arms (ROLE) of all 8 models on correct and bugged code alike (E4-type lenience). Null: nothing planted."""
    import b8p0_lib as L
    swap = {k: json.load(open(os.path.join(ROOT, "results", "effect_map_check", f"{k}.json")))["swap_check"]
            for k in M.BASE_KEYS}
    eligible = sorted(k for k in M.BASE_KEYS if k not in M.LENIENCE_ANCHORS and k != "mistral7b")
    for name, shift in (("null", 0.0), ("planted", 1.5)):
        rng, root = np.random.default_rng(11), os.path.join(tmp, name)
        for k in M.BASE_KEYS:
            f = simulate(k, rng, {})
            f.loc[f.arm.isin(ROLE), "ld"] += shift
            csv = os.path.join(root, k, f"effect_map_{k}.csv")
            M.write_csv(csv, f)
            M.write_json(csv[:-4] + ".meta.json", dict(model=k, csv_sha256=L.sha_file(csv), tasks_limit=None, arms_na={}, script_sha256=L.sha_file(M.__file__),
                                                       swap_check=swap[k]))
        res = M.analyze(root, os.path.join(root, "analysis.json"))
        d, le = res["decision"], res["decision"]["lenience"]
        assert d["verdict"] == "small_everywhere", (name, d["verdict"])           # AUC table: blind to a criterion shift
        assert not d["role_row"]["enters_verdict"] and set(d["role_row"]["beside"]) == {"qwen4b"}
        assert le["fires"] == bool(shift) and le["bug_types"] == (list(M.BUG_TYPES) if shift else []), (name, le["bug_types"])
        assert (le["reading"] or "").startswith("lenience is a criterion shift") == bool(shift)
        for bug, t in le["tally"].items():
            assert set(t["excluded"]) == {"qwen8b", "llama8b", "mistral7b"}, (name, bug, t["excluded"])
            assert sorted(t["declared"]) == (eligible if shift else []), (name, bug, t["declared"])
            assert t["replication"] == dict(qwen8b=bool(shift), llama8b=bool(shift)), (name, bug, t["replication"])
        if shift:
            assert le["tally"]["easy"]["beside"]["olmo7b"]["sdt"]["own_minus_merged"]["c"]["twoway_ci95"][0] > 0
        runs = res["ld_read"]["runs"]
        for k, gone in (("olmo7b", {"own_minus_user", "merged_minus_user", "own_minus_system"}),
                        ("gptoss", {"own_minus_user", "merged_minus_user"}), ("qwen4b", set())):
            p = runs[k]["easy"]["pairs"]
            assert {n for n, v in p.items() if v and "na" in v} == gone, (k, p.keys())
            assert "ld" in p["own_minus_merged"] and "ld" in p["own_minus_filler"]
            c = res["models"][k]["cells"]["easy"]["contrasts"]
            assert ("na" in c["user_minus_own"]) == ("own_minus_user" in gone) and "est" in c["T"]
            assert ("na" in c["own_minus_system"]) == ("own_minus_system" in gone)
            assert runs[k]["easy"]["adjusted"]["baseline_arm"] == "merged"
            assert ("na" in runs[k]["easy"]["adjusted"]["own_minus_user"]) == ("own_minus_user" in gone)
        assert all("user_baseline" in runs[k]["easy"]["adjusted"] for k in M.LENIENCE_ANCHORS)
        assert "user_baseline" not in runs["qwen4b"]["easy"]["adjusted"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out")
    ap.add_argument("--lenience-seeds", type=int, default=0, help="lenience row power / FPR study (ruling b); 0 = skip")
    ap.add_argument("--lenience-out", help="JSON for the lenience study")
    ap.add_argument("--lenience-calibration", help="calibration JSON: simulate at its tau / sigma instead of the grid")
    a = ap.parse_args(argv)
    M.BOOT_B = 200                       # the two-way CI is reported, not decisive: fewer draws for the sim only
    M.twoway.__defaults__ = (200,)
    res, ok = {}, True
    for name, kw, want, shows in SCENARIOS:
        got = [study(1000 + s, **kw) for s in range(a.seeds)]
        hits = sum(bool(want(d)) for d in got)
        verdicts = {v: sum(d["verdict"] == v for d in got) for v in sorted({d["verdict"] for d in got})}
        res[name] = dict(expected_holds=hits, seeds=a.seeds, verdicts=verdicts, shows=shows)
        ok &= hits == a.seeds
        print(f"{'PASS' if hits == a.seeds else 'FAIL'} {name:26s} {hits}/{a.seeds} {verdicts}  ({shows})", flush=True)
    res["think_power_both_pairs"] = think_power()
    print("INFO both thinking pairs met:", res["think_power_both_pairs"], flush=True)
    hand_tables()
    print("PASS hand_tables (T, S or both -> unpatterned effect; R with mixed system signs -> no_row)")
    good, counts = lenience_check(a.seeds)
    ok &= good
    res["lenience_check"] = counts
    print(f"{'PASS' if good else 'FAIL'} lenience_check {counts} (E4-type criterion shift: AUC table blind, ld_read "
          f"finds it in all 8 models; null estimate < 0.1)", flush=True)
    if a.lenience_seeds:
        noise = calibrated_noise(a.lenience_calibration) if a.lenience_calibration else None
        lp = lenience_power(a.lenience_seeds, noise)
        res["lenience_power"] = lp
        flags = [k for k, v in lp.items() if (v["scenario"].startswith("plus1.5") and v["fires_any"] < 0.8)
                 or (v["scenario"] == "null" and v["fires_any"] > 0.05)]
        print(f"INFO lenience bar checks (power at +1.5 < 0.8 or null FPR > 0.05, reported, bar not tuned): "
              f"{flags or 'none'}", flush=True)
        if a.lenience_out:
            M.write_json(a.lenience_out, dict(
                script="scripts/test_effect_map_synth.py", script_sha256=__import__("b8p0_lib").sha_file(__file__),
                effect_map_sha256=__import__("b8p0_lib").sha_file(M.__file__), seeds=a.lenience_seeds, B=2000,
                bar=dict(point=M.LENIENCE_BAR, models=M.MIN_MODELS, families=M.MIN_FAMILIES),
                noise_model=simulate_ld.__doc__.strip(), noise_grid=noise or LEN_NOISE,
                calibration=None if not a.lenience_calibration else dict(
                    file=a.lenience_calibration, sha256=__import__("b8p0_lib").sha_file(a.lenience_calibration)),
                label=M.power_label(lp) if a.lenience_calibration else None, other_sd=dict(
                    task=SIG_TASK, cell=SIG_CELL), plant="own arm, EASY bugged code only; fires_any counts every bug "
                    "type", eligible="qwen4b, mistral24b, gemma12b, gptoss, olmo7b in every bug type (anchors qwen8b / "
                    "llama8b excluded by design, Mistral-7B by ruling 4); min3 = olmo7b, gemma12b, mistral24b", flagged=flags, results=lp))
    with tempfile.TemporaryDirectory() as tmp:
        end_to_end(tmp)
    print("PASS end_to_end (analyze on files; overwrite, --tasks run and sha change refused)")
    with tempfile.TemporaryDirectory() as tmp:
        end_to_end_lenience(tmp)
    print("PASS end_to_end_lenience (analyze on files, real swap records: planted lenience fires in every bug type on the "
          "5 eligible models with the criterion-shift reading, anchors replicate, AUC verdict small_everywhere; null fires "
          "nowhere; swap N/A on LD, AUC and adjusted alike; merged baseline everywhere)", flush=True)
    if a.out:
        M.write_json(a.out, res)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
