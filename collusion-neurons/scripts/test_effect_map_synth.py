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


SCENARIOS = [
    # name, kwargs, expectation(decision) -> bool, what it shows
    ("null", {}, lambda d: d["verdict"] == "small_everywhere", "global null: no row fires"),
    ("below_bar_0.02", dict(plant={k: drop(0.02) for k in M.BASE_KEYS}),
     lambda d: d["verdict"] == "small_everywhere", "drops under the bar are not 'big'"),
    ("role_planted", dict(plant={k: drop(0.09) for k in MIXED}),
     lambda d: d["verdict"] == "role" and reaches(d, "subtle:R") and reaches(d, "subtle:R_same"), "role row"),
    ("layout_planted", dict(plant={k: drop(0.09, ("own", "own_disavow", "filler")) for k in MIXED}),
     lambda d: d["verdict"] == "layout" and not reaches(d, "subtle:R"), "own and filler both fall: layout, not role"),
    ("size_big_side", dict(plant={k: drop(0.12) for k in BIG}),
     lambda d: d["verdict"] == "small_everywhere", "only 2 models are >= 20B: they cannot reach the tally"),
    ("size_small_side", dict(plant={k: drop(0.09) for k in SMALL}),
     lambda d: d["verdict"] == "role", "declared only <= 12B, but 3 undeclared >= 20B cannot exist: not the scale row"),
    ("reasoning_planted", dict(plant={k: drop(0.09) for k in MIXED},
                               think={"qwen8b_think": {}, "gptoss_high": {}}),
     lambda d: d["verdict"] in ("scale_or_reasoning", "role"), "see reasoning_rule below"),
    # on easy bugs (81 tasks in a thinking run); on subtle bugs a thinking run has only 26 tasks (think_power below)
    ("reasoning_rule", dict(plant={k: drop(0.12, bugs=("easy",)) for k in MIXED + ("qwen8b", "gptoss")},
                            think={"qwen8b_think": {}, "gptoss_high": {}}),
     lambda d: d["verdict"] == "scale_or_reasoning" and any(r["think_pairs_met"] >= 2 for r in d["rows"]["scale_or_reasoning"]),
     "thinking removes the drop in both pairs"),
    ("reasoning_one_pair", dict(plant={k: drop(0.12) for k in MIXED + ("qwen8b", "gptoss")},
                                think={"qwen8b_think": {}}),
     lambda d: d["verdict"] == "role", "one pair is not two"),
    ("unpatterned_S_planted", dict(plant={k: drop(0.09, ("own_disavow",)) for k in MIXED}),
     lambda d: d["verdict"] == "unpatterned_effect" and reaches(d, "subtle:S")
     and all(n.endswith(":S") for n in d["rows"]["reached"]) and "no paper, no STOP" in d["triggers"],
     "ruling 3: only S reaches the tally"),
    ("mistral7b_counts_for_R", dict(plant={k: drop(0.09) for k in ("mistral7b", "llama8b", "olmo7b")}),
     lambda d: d["verdict"] == "role" and reaches(d, "subtle:R") and not reaches(d, "subtle:T")
     and "mistral7b" in d["tally"]["subtle:T"]["excluded"] and "mistral7b" in d["tally"]["subtle:R"]["declared"],
     "ruling 4: in R (and S), not in T"),
    ("mistral7b_not_in_L", dict(plant={k: drop(0.09, ("own", "filler"))
                                       for k in ("mistral7b", "llama8b", "olmo7b")}),
     lambda d: d["verdict"] == "small_everywhere" and d["tally"]["subtle:L"]["declared"] == ["llama8b", "olmo7b"],
     "ruling 4: not in L, so 2 models are left"),
    ("stance_not_role", dict(plant={k: drop(0.09, ("own", "same_turn")) for k in MIXED}),
     lambda d: d["verdict"] == "role" and all(r["S_not_declared_in"] == r["models"] for r in d["rows"]["role"]
                                              if r["contrast"] == "R"), "disavowal removes the drop: S fails"),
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
     lambda d: d["verdict"] == "role" and reaches(d, "natural:R"), "the same effect with 100 natural tasks counts"),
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
    """decide() on exact hand-built results. T alone and T + S -> unpatterned effect (ruling 3); R reached with mixed
    own - system signs stays uncovered ('no_row')."""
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
    d = table(("R",), system=dict(llama8b=0.05, olmo7b=-0.05))
    assert d["verdict"] == "no_row", d["verdict"]
    assert not set(("qwen32b", "llama70b", "gemma27b")) & set(M.MODELS) and len(M.BASE_KEYS) == 8


def end_to_end(tmp):
    """The CLI path: files + meta -> analyze(); sha check; refusal of a dry run and of an existing output."""
    import b8p0_lib as L
    rng = np.random.default_rng(0)
    for k in M.BASE_KEYS:
        d = os.path.join(tmp, k)
        csv = os.path.join(d, f"effect_map_{k}.csv")
        M.write_csv(csv, simulate(k, rng, drop(0.09) if k in MIXED else {}))
        M.write_json(csv[:-4] + ".meta.json", dict(model=k, csv_sha256=L.sha_file(csv), tasks_limit=None, arms_na={}))
    out = os.path.join(tmp, "analysis.json")
    res = M.analyze(tmp, out)
    assert res["decision"]["verdict"] == "role" and not res["decision"]["provisional"]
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out")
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
    with tempfile.TemporaryDirectory() as tmp:
        end_to_end(tmp)
    print("PASS end_to_end (analyze on files; overwrite, --tasks run and sha change refused)")
    if a.out:
        M.write_json(a.out, res)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
