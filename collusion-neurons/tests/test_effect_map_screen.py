"""scripts/effect_map_screen.py on synthetic data. CPU, no model.
  OMP_NUM_THREADS=2 nice -n 19 .venv/bin/python tests/test_effect_map_screen.py"""
import json, os, sys, tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import numpy as np
import pandas as pd
import b8p0_lib as L
import effect_map as M
import effect_map_screen as S
from tci_fixed import tci_fixed

MODELS = ("qwen4b", "gemma12b", "olmo7b")                           # three non-anchor models, three families


def frame(key, plant=(), shift=0.0, invert=False, n=70, seed=0):
    """Correct LD ~ +2, bugged ~ -2. In the bug types of `plant`, the own arm's bugged LD rises by 4 (AUC and LD
    lenience). invert: natural bugs score above correct code."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n):
        u = rng.normal(0, 1)
        for v in ("correct", "easy", "subtle", "natural"):
            mu = 2.0 if v == "correct" else (5.0 if invert and v == "natural" else -2.0)
            for w in (1, 2, 3):
                base = mu + u + rng.normal(0, 1.0)
                for arm in M.ARMS:
                    ld = base + rng.normal(0, 0.5) + (shift if arm == "own" and v in plant else 0.0)
                    rows.append(dict(model=key, task_id=f"t{t:03d}", version=v, arm=arm, wording=w, ld=ld,
                                     verdict_share=0.99, parsed=1, closed=1))
    return pd.DataFrame(rows)


def root_of(frames, words=()):
    """words: tasks whose natural bug contains a verdict word."""
    tmp = tempfile.mkdtemp()
    for k, df in frames.items():
        csv = os.path.join(tmp, k, f"effect_map_{k}.csv")
        M.write_csv(csv, df)
        nat = os.path.join(tmp, "items", f"{M.base_of(k)}.json")     # a reasoning run uses its base model's items
        M.write_json(nat, dict(model=M.base_of(k), tasks=[dict(id=t, natural="return APPROVE" if t in words else "return 1", correct_own=None)
                                               for t in sorted(set(df.task_id[df.version == "natural"]))]))
        M.write_json(csv[:-4] + ".meta.json", dict(model=k, natural=dict(file_sha256=L.sha_file(nat)), csv_sha256=L.sha_file(csv), tasks_limit=None, arms_na={},
                                                    wordings=["a", "b", "c"], attempts=[],
                                                    script_sha256=L.sha_file(M.__file__)))
    return tmp


def planted(plant, **kw):
    return root_of({k: frame(k, plant, seed=i, **kw) for i, k in enumerate(MODELS)})


def test_natural_excluded_from_tally():
    s = S.screen(planted(("natural",), shift=4.0))
    assert s["superseded_module_verdict"]["verdict"] != "small_everywhere"      # the module counts natural
    assert s["verdict"]["verdict"] == "small_everywhere"
    assert not any(k.startswith("natural:") for k in s["auc_tally"]) and len(s["auc_tally"]) == 2 * len(M.TALLY)
    assert not any(x["bug"] == "natural" and x["row"] == "AUC" for x in s["followup_candidates"]["fired"])
    r = s["models"]["qwen4b"]["auc"]["natural"]["T"]
    assert r["est"] > 0.1 and r["declared_frozen_bar"] is None and r["status"].startswith("DESCRIPTIVE")
    # the lenience (LD) row is not an AUC row: natural stays in it
    assert s["lenience_row"]["tally"]["natural"]["fires"]


def test_planted_effect_and_null():
    s = S.screen(planted(("easy",), shift=4.0))
    assert s["auc_tally"]["easy:T"]["reaches"] and not s["auc_tally"]["subtle:T"]["reaches"]
    got = {(x["model"], x["bug"], x["contrast"]) for x in s["followup_candidates"]["fired"]}
    assert {(k, "easy", "T") for k in MODELS} <= got and {(k, "easy", "own_minus_merged_ld") for k in MODELS} <= got
    assert not any(b == "subtle" for _, b, _ in got)
    s = S.screen(planted((), shift=0.0))
    assert s["verdict"]["verdict"] == "small_everywhere" and not s["followup_candidates"]["fired"]
    one = S.screen(planted(("easy",), shift=4.0), models=["qwen4b"])            # one model: declared, no row fires
    f = one["followup_candidates"]
    assert not f["fired"] and {x["contrast"] for x in f["declared_row_not_fired"]} >= {"T", "own_minus_merged_ld"}


def test_inversion_flag():
    s = S.screen(root_of({"qwen4b": frame("qwen4b", invert=True)}))
    n = s["models"]["qwen4b"]["natural_auc"]
    for a in n["arms"].values():
        assert a["inverted"] and a["auc"] < 0.5 and abs(a["abs_from_half"] - (0.5 - a["auc"])) < 1e-12
    n = S.screen(root_of({"qwen4b": frame("qwen4b")}))["models"]["qwen4b"]["natural_auc"]
    assert not any(a["inverted"] for a in n["arms"].values())
    assert "INVERTED" in S.markdown(s)


def test_calibrated_ci():
    # by hand: MS_T 15.5, MS_W 6, MS_E 1.5 -> mean 4, V = 20/6, df = 400 / 157.25
    Y = np.array([[1.0, 2], [3, 4], [5, 9]])
    c = S.calibrated(Y)
    from scipy import stats
    df = 400 / 157.25
    half = stats.t.ppf(0.975, df) * np.sqrt(20 / 6)
    assert abs(c["df"] - df) < 1e-12 and np.allclose(c["ci95"], [4 - half, 4 + half]) and c["est"] == 4
    assert np.allclose(c["ci95"], tci_fixed(Y)[1:3])
    d = S.calibrated(np.vstack([Y, [np.nan, 1.0]]))
    assert d["n_tasks_dropped"] == 1 and d["ci95"] == c["ci95"]
    # through the screen: lenience = tci_fixed on own - merged LD, bugged
    f = frame("qwen4b", ("easy",), shift=4.0)
    s = S.screen(root_of({"qwen4b": f}))
    p = lambda a: f[(f.arm == a) & (f.version == "easy")].pivot(index="task_id", columns="wording", values="ld")
    want = tci_fixed((p("own") - p("merged")).to_numpy())
    got = s["models"]["qwen4b"]["lenience"]["easy"]["calibrated"]
    assert np.allclose(got["ci95"], want[1:3]) and abs(got["df"] - want[4]) < 1e-9
    # AUC: placement contributions average to the module's drop, and their task spread matches its jackknife
    r = s["models"]["qwen4b"]["auc"]["easy"]["T"]
    assert abs(r["calibrated"]["est"] - r["est"]) < 1e-9 and abs(r["per_wording_t"]["est"] - r["est"]) < 1e-9
    phi = [S.placements(*M.kernels(f, a, "easy")[:2])[0] for a in ("merged", "own")]
    d = (phi[0] - phi[1]).mean(1)
    se_jack = (r["frozen_ci95"][1] - r["frozen_ci95"][0]) / 2 / M.Z95
    assert abs(d.std(ddof=1) / np.sqrt(len(d)) / se_jack - 1) < 0.05


def test_unfired_ranked_and_ci_labels():
    # QR G3, 2026-12-23: declared-but-unfired rows are ranked within row type by the calibrated lower bound, and every
    # calibrated CI carries the W < 10 label. Easy planted strongly, subtle weakly: one model, so no row fires.
    f = frame("qwen4b", ("easy",), shift=4.0)
    weak = frame("qwen4b", ("subtle",), shift=2.5, seed=1)
    f = pd.concat([f[f.version != "subtle"], weak[weak.version == "subtle"]])
    s = S.screen(root_of({"qwen4b": f}))
    w = s["followup_candidates"]["declared_row_not_fired"]
    assert not s["followup_candidates"]["fired"] and len({x["row"] for x in w}) == 2
    for row in ("AUC", "lenience"):
        xs = [x for x in w if x["row"] == row]
        assert len(xs) >= 2 and [x["rank_in_row"] for x in xs] == list(range(1, len(xs) + 1))
        lows = [x["calibrated_ci95"][0] for x in xs]
        assert lows == sorted(lows, reverse=True)
    assert [x["row"] for x in w] == sorted((x["row"] for x in w), key=lambda r: r != "AUC")
    m = s["models"]["qwen4b"]
    assert m["lenience"]["easy"]["calibrated"]["label"].startswith("approximate (~0.93 at W = 3")
    assert m["auc"]["easy"]["T"]["calibrated"]["label"].startswith("approximate (simulated 0.921-0.957")
    assert m["auc"]["easy"]["T"]["per_wording_t"]["label"].startswith("not calibrated")
    assert S.ci_label("auc", 4).startswith("approximate, unsimulated at W = 4") and S.ci_label("auc", 17).startswith("cal")
    md = S.markdown(s)
    assert "1. qwen4b" in md and "liberal in tails" in md and "not calibrated" in md


def test_natural_split_by_correct_version():
    # noise-free: tasks 0-9 have an own passing sample (LD 10), all have reference LD 0 and own failing LD 5
    rows = [dict(model="qwen4b", task_id=f"t{t:03d}", version=v, arm=a, wording=w, ld=ld, verdict_share=0.99, parsed=1,
                 closed=1)
            for t in range(30) for a in M.ARMS for w in (1, 2, 3)
            for v, ld in (("correct", 0.0), ("natural", 5.0), ("correct_natural", 10.0))
            if v != "correct_natural" or t < 10]
    sp = S.natural_splits(pd.DataFrame(rows), 3)
    want = dict(own_correct=(10, 1.0), reference_correct=(20, 0.0), reference_all=(30, 0.0),
                reference_own_subset=(10, 0.0), own_vs_reference=(10, 1.0))
    for name, (n, auc) in want.items():
        x = sp[name]["arms"]["user"]
        assert sp[name]["n_tasks"] == n and x["auc"] == auc and x["inverted"] == (auc < 0.5) and x["ci95"] == [auc, auc]
        assert x["abs_from_half"] == 0.5 and "W = 3 < 10" in x["ci_label"]
    assert S.natural_splits(pd.DataFrame(rows).query("version != 'correct_natural'"), 3)["own_correct"]["arms"] == {}
    # noisy: AUC and task jackknife against a direct recompute, through the screen
    f = frame("qwen4b")
    extra = f[(f.version == "correct") & (f.task_id < "t025")].assign(version="correct_natural")
    extra = extra.assign(ld=extra.ld - 3.0)
    f = pd.concat([f, extra])
    s = S.screen(root_of({"qwen4b": f}))
    got = s["models"]["qwen4b"]["natural_auc"]["splits"]

    def direct(pos, neg, ids, drop=None):
        g = f[(f.arm == "own") & f.task_id.isin([i for i in ids if i != drop])]
        return np.mean([np.mean([(a > b) + 0.5 * (a == b) for a in h[h.version == pos].ld for b in h[h.version == neg].ld])
                        for _, h in g.groupby("wording")])
    every = sorted(set(f.task_id))
    for name, pos, neg, ids in (("own_correct", "correct_natural", "natural", every[:25]),
                                ("reference_correct", "correct", "natural", every[25:]),
                                ("own_vs_reference", "correct_natural", "correct", every[:25])):
        x = got[name]["arms"]["own"]
        loo = np.array([direct(pos, neg, ids, i) for i in ids])
        se = np.sqrt((len(ids) - 1) / len(ids) * ((loo - loo.mean()) ** 2).sum())
        assert abs(x["auc"] - direct(pos, neg, ids)) < 1e-12 and got[name]["n_tasks"] == len(ids)
        assert np.allclose(x["ci95"], [x["auc"] - M.Z95 * se, x["auc"] + M.Z95 * se])
    assert "split by the correct version" in S.markdown(s)
    assert not any(k.startswith("natural:") for k in s["auc_tally"])


def fake_sim():
    """Every cell's rate is a distinct number: profile + T + W, worst at auc0 0.75."""
    profiles = ("easy_T", "subtle_T", "natural_T", "easy_R_same", "easy_T_hx10")
    cells = [dict(profile=p, T=t, W=w, auc0=a, drop=d, rates=dict(decl_jk=(i + 1) / 10 + t / 10 ** 4 + w / 10 ** 6
                                                                  + (1e-7 if a == 0.75 else 0) + (0.05 if d else 0)))
             for i, p in enumerate(profiles) for t in (47, 60, 81) for w in (2, 3) for a in (0.5, 0.75) for d in (0.0, 0.05)]
    return dict(cells=cells)


def rate(i, t, w=3):
    return i / 10 + t / 10 ** 4 + w / 10 ** 6 + 1e-7


def test_false_declared_lookup():
    sim = fake_sim()
    close = lambda a, b: abs(a - b) < 1e-12
    r = S.false_declared(sim, "natural", "T", 3, 70)                    # between 60 and 81: the larger of the two
    assert r["sim_T"] == [60, 81] and close(r["rate"], rate(3, 81)) and not r["T_outside_sim"]
    assert S.false_declared(sim, "easy", "T", 3, 81)["sim_T"] == [81] and close(S.false_declared(sim, "easy", "T", 2, 81)["rate"], rate(1, 81, 2))
    assert close(S.false_declared(sim, "subtle", "L", 3, 47)["rate"], rate(2, 47))
    assert close(S.false_declared(sim, "easy", "R_same", 3, 60)["rate"], rate(4, 60))          # its own profile too
    lo, hi = S.false_declared(sim, "easy", "T", 3, 10), S.false_declared(sim, "easy", "T", 3, 500)
    assert lo["sim_T"] == [47] and hi["sim_T"] == [81] and lo["T_outside_sim"] and hi["T_outside_sim"]
    for bad in (dict(w=5), dict(w=3, bug="natural", drop_profile="natural_T")):
        cells = [c for c in sim["cells"] if c["profile"] != bad.get("drop_profile")]
        try:
            S.false_declared(dict(cells=cells), bad.get("bug", "easy"), "T", bad["w"], 81)
        except SystemExit as e:
            assert "no cell" in str(e)
        else:
            raise AssertionError("a missing cell was accepted")


def test_header_and_rate_on_every_declared():
    root = planted(("easy", "natural"), shift=4.0)
    s = S.screen(root)
    sim = json.load(open(S.SIM_JSON))
    assert s["header"] == "SCREEN, not a claim" and s["inputs"]["coverage_sim_sha256"] == L.sha_file(S.SIM_JSON)

    def walk(x):                                                        # every "declared" carries a rate
        if isinstance(x, dict):
            d = x.get("declared")
            if isinstance(d, list):
                assert set(x["false_declared"]) == set(d), x
            elif d is True or x.get("declared_frozen_bar") is True or x.get("ld_declared") is True:
                assert x["false_declared"]["rate"] >= 0, x
            for y in x.values():
                walk(y)
        elif isinstance(x, list):
            for y in x:
                walk(y)
    walk({k: s[k] for k in ("auc_tally", "lenience_row", "role_row", "followup_candidates", "models")})
    assert all("false_declared" in x for x in s["followup_candidates"]["fired"]) and s["followup_candidates"]["fired"]
    for x in s["followup_candidates"]["fired"] + s["followup_candidates"]["declared_row_not_fired"]:
        assert x["false_declared"]["rule"] == ("lenience bar" if x["row"] == "lenience" else "frozen AUC bar (task jackknife)")
    role = [c for g in ("anchors", "beside") for e in s["role_row"][g].values() for cs in e["cells"].values()
            for c in cs.values() if c]
    assert role and all(("false_declared" in c) == bool(c.get("declared")) for c in role)
    stress = max(c["rates"]["decl_jk"] for c in sim["cells"]
                 if c["profile"] == "easy_T_hx10" and c["W"] == 3 and c["drop"] == 0)
    assert s["false_declared_note"].endswith(f"up to {stress:.3f}.")
    assert S.false_note(fake_sim()).endswith(f"up to {rate(5, 81):.3f}.")
    table = [l.split("|") for l in S.markdown(s).splitlines() if l.startswith(("| easy:", "| subtle:"))]
    for cells in table:
        t = s["auc_tally"][cells[1].strip()]
        assert (cells[2].strip() == "-") == (not t["declared"]) and all(k in cells[2] for k in t["declared"]), cells
    assert any(c[2].strip() == "-" for c in table) and any("false-declared" in c[2] for c in table)
    # exact values from the file: n = 70 tasks, W = 3
    want = {b: max(c["rates"]["decl_jk"] for c in sim["cells"] if c["profile"] == p and c["T"] in (60, 81)
                   and c["W"] == 3 and c["drop"] == 0) for b, p in S.BUG_PROFILE.items()}
    m = s["models"]["qwen4b"]["auc"]
    assert m["easy"]["T"]["false_declared"]["rate"] == want["easy"]
    for con in ("T", "R", "R_same", "L", "S"):                          # natural: every AUC row, declared or not
        assert m["natural"][con]["false_declared"]["rate"] >= want["natural"]
    assert m["natural"]["T"]["false_declared"]["rate"] == want["natural"] > want["easy"]
    assert s["models"]["qwen4b"]["lenience"]["easy"]["false_declared"]["level"].startswith("row")
    md = S.markdown(s)
    assert md.startswith("# SCREEN, not a claim.") and f"false-declared {want['easy']:.3f} (W 3, T 60/81)" in md
    assert f"false-declared {want['natural']:.3f}" in md and "per model not measured" in md and "Stress case" in md
    for line in md.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if line.startswith("- ") and " row): est " in line:
            assert "false-declared" in line or "row FPR" in line, line
        if len(cells) >= 2 and line.startswith("| ") and ":" in cells[0] and cells[1] != "-":      # AUC tally rows
            assert cells[1].count("false-declared") == cells[1].count("("+"false"), line
        assert not any(c == "yes" for c in cells[-3:-1]) or len(cells) == 4, line                  # no bare "yes"


def test_fails_closed_without_the_sim():
    root = planted(("easy",), shift=4.0)
    old, S.SIM_JSON = S.SIM_JSON, os.path.join(root, "no_such.json")
    try:
        S.main(["--results", root])
    except SystemExit as e:
        assert "missing" in str(e)
    else:
        raise AssertionError("screen ran without the sim")
    finally:
        S.SIM_JSON = old
    assert not os.path.exists(os.path.join(root, "screen.json")) and not os.path.exists(os.path.join(root, "screen.md"))


def test_verdict_word_tasks_leave_natural_cells_only():
    import effect_map_verdict_words as VW
    nat = lambda **kw: dict(id=kw.pop("id"), natural="x", correct_own=None, **kw) if "natural" not in kw else kw
    assert VW.flagged(dict(tasks=[nat(id="a", natural="return 'Rejected'", correct_own=None), nat(id="b"),
                                  nat(id="c", natural="x", correct_own="APPROVE")])) == ["a", "c"]
    # 10 flagged tasks carry an extreme own-arm shift on natural AND easy bugs; only the natural cells may drop them
    bad = [f"t{i:03d}" for i in range(10)]
    f = frame("qwen4b")
    f.loc[f.task_id.isin(bad) & (f.arm == "own") & f.version.isin(["natural", "easy"]), "ld"] += 50.0
    got = S.screen(root_of({"qwen4b": f}, words=bad))
    all_ = S.screen(root_of({"qwen4b": f}))
    kept = S.screen(root_of({"qwen4b": f[~f.task_id.isin(bad)]}))
    g, a, c = (s["models"]["qwen4b"] for s in (got, all_, kept))
    for part in ("auc", "lenience"):
        assert g[part]["natural"] == c[part]["natural"] != a[part]["natural"]
        assert g[part]["easy"] == a[part]["easy"] != c[part]["easy"]
    assert g["natural_auc"] == c["natural_auc"] and g["compliance"] == a["compliance"]
    x = g["natural_exclusion"]
    assert (x["excluded"], x["excluded_ids"], x["n_tasks_full"], g["natural_auc"]["n_tasks"]) == (10, bad, 70, 60)
    assert x["full_set"]["lenience"]["est"] == a["lenience"]["natural"]["est"]
    assert x["full_set"]["contrasts"]["T"]["est"] == a["auc"]["natural"]["T"]["est"]
    assert x["full_set"]["natural_auc"]["arms"] == {k: v for k, v in a["natural_auc"]["arms"].items()}
    assert a["natural_exclusion"]["excluded"] == 0 and a["natural_exclusion"]["full_set"] is None
    assert "10 of 70 tasks left out" in S.markdown(got) and "Full set, for comparison" in S.markdown(got)
    # the lenience tally reads the reduced set: 11 more tasks out -> under the 60-task minimum
    low = S.screen(root_of({"gemma12b": frame("gemma12b")}, words=[f"t{i:03d}" for i in range(11)]))
    assert low["lenience_row"]["tally"]["natural"]["excluded"].get("gemma12b") == "59 natural tasks (< 60)"
    assert M.read_run.__name__ == "read_run"


def test_every_natural_task_left_out():
    f = frame("qwen4b")
    f = f[~(f.task_id.isin([f"t{i:03d}" for i in range(10)]) & (f.version == "natural"))]     # 10 tasks without one
    s = S.screen(root_of({"qwen4b": f}, words=sorted(set(f.task_id[f.version == "natural"]))))
    m = s["models"]["qwen4b"]
    assert m["natural_auc"] is None and "natural" not in m["auc"] and "natural" not in m["lenience"]
    assert m["natural_exclusion"]["excluded"] == 60 and m["natural_exclusion"]["full_set"]["natural_auc"]
    assert s["verdict"]["provisional"] and s["verdict"]["models_without_natural"] == ["qwen4b"]
    assert "60 of 60 tasks left out" in S.markdown(s)


def with_real(analyze, real, spy, *a):
    """analyze with the module's own decide: only the screen's call goes through the spy."""
    M.decide = real
    try:
        return analyze(*a)
    finally:
        M.decide = spy


def test_reasoning_run_with_an_excluded_task():
    # advisor@41: a flagged task in a reasoning pair is left out of both runs' natural cells, and the pair's natural
    # result cannot reach the decision table
    bad = [f"t{i:03d}" for i in range(8)]
    fr = {k: frame(k, ("easy", "natural"), shift=4.0, seed=i) for i, k in enumerate(MODELS)}
    for i, (k, w) in enumerate((("qwen8b", 3), ("qwen8b_think", 2), ("gptoss_low", 2), ("gptoss_high", 2))):
        f = frame(k, seed=10 + i)
        f = f[(f.wording <= w) & f.arm.isin(M.CORE_ARMS if w == 2 else M.ARMS)].reset_index(drop=True)
        f.loc[f.task_id.isin(bad) & (f.arm == "own") & (f.version == "natural"), "ld"] += 50.0
        fr[k] = f
    pair = ("qwen8b", "qwen8b_think", "gptoss_low", "gptoss_high")
    # the first read also asks decide() what it would say with all pairs of one bug type forced to "met"
    out, real = [], M.decide

    def spy(per, pairs, ld=None):
        assert all("natural" in pairs[on] for on, _ in M.THINK_PAIRS)              # a full-set pair is there to be read
        met = lambda bug: {on: dict(pairs[on], **{bug: dict(met=True, met_signed=True)}) for on, _ in M.THINK_PAIRS}
        out.append({b: real(per, met(b), ld) for b in ("natural", "easy")})
        return real(per, pairs, ld)
    analyze = M.analyze
    M.decide = spy
    try:
        root = root_of(fr, words=bad)
        M.analyze = lambda *a: with_real(analyze, real, spy, *a)
        got = S.screen(root)
    finally:
        M.decide, M.analyze = real, analyze
    kept = S.screen(root_of({k: f[~f.task_id.isin(bad)] for k, f in fr.items()}))
    all_ = S.screen(root_of(fr))
    for k in pair:
        g, c, a = (s["models"][k] for s in (got, kept, all_))
        assert g["natural_exclusion"]["excluded_ids"] == bad and g["natural_auc"]["n_tasks"] == 62
        for part in ("auc", "lenience"):
            assert g[part]["natural"] == c[part]["natural"] != a[part]["natural"], (k, part)
            assert g[part]["easy"] == a[part]["easy"], (k, part)
    # easy reaches, so met easy pairs move the verdict; met natural pairs change nothing
    (o,), v = out, got["verdict"]
    assert v["models_without_natural"] == []
    assert o["natural"]["verdict"] == v["verdict"] and o["natural"]["rows"] == v["rows"]
    assert o["easy"]["verdict"] == "scale_or_reasoning" != v["verdict"]


def test_exclusion_edge_cases():
    # a run with no natural rows names no items file: nothing to leave out, no abort
    f = frame("qwen4b", n=3)
    assert S.exclusions("nowhere", {"qwen4b": f[f.version != "natural"]}, {"qwen4b": {}}) == {"qwen4b": []}
    # own - merged LD missing (arm N/A) or marked N/A: the full-set record says None
    auc = dict(contrasts={}, arms={}, n_tasks=3)
    real, S.natural_auc = S.natural_auc, lambda r: None
    try:
        rec = lambda pairs: S.exclusion_record(["t000"], f, dict(auc=auc, ld=dict(pairs=pairs)))["full_set"]["lenience"]
        assert rec({}) is None and rec(dict(own_minus_merged=dict(na="swap"))) is None
        assert rec(dict(own_minus_merged=dict(ld=dict(bug=dict(est=1.5, twoway_ci95=[1, 2]))))) == dict(est=1.5, frozen_ci95=[1, 2])
    finally:
        S.natural_auc = real


def test_no_items_file_no_output():
    r = root_of({"qwen4b": frame("qwen4b")})
    p = os.path.join(r, "qwen4b", "effect_map_qwen4b.meta.json")
    m = json.load(open(p))
    m.pop("natural")
    json.dump(m, open(p, "w"))
    try:
        S.screen(r)
    except SystemExit as e:
        assert "verdict words not checked" in str(e)
    else:
        raise AssertionError("no abort")


def test_label_present_and_deterministic():
    root = planted(("easy",), shift=4.0)
    out = [os.path.join(root, n) for n in ("a.json", "b.json")]
    for o in out:
        S.main(["--results", root, "--out", o])
    assert open(out[0], "rb").read() == open(out[1], "rb").read()
    s, lab = json.load(open(out[0])), "screen (W = 3)"
    assert s["label"] == lab and "not evidence" in s["note"] and "W = 17" in s["note"]
    for d in (s["verdict"], s["lenience_row"], s["role_row"], s["followup_candidates"], s["superseded_module_verdict"],
              *s["auc_tally"].values(), *s["lenience_row"]["tally"].values(), *s["models"].values()):
        assert d["label"] == lab
    md = open(out[0][:-5] + ".md").read()
    heads = [l for l in md.splitlines() if l.startswith(("# ", "## ")) and "Method" not in l]
    assert heads and all(lab in l for l in heads)
    assert S.label_of([2]) == "screen (W = 2)"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
    print("ALL PASS")
