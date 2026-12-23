"""EXPLORE E4d (src/explore_e4d.py). CPU only: tokenizers, items and tiny RANDOM models; no weights, no GPU. No
assertion prints a result value. Run: nice -n 15 .venv/bin/python -B tests/test_explore_e4d.py"""
import json, os, sys, tempfile

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in ("src", "tests"):
    sys.path.insert(0, os.path.join(ROOT, _p))
import numpy as np
import pandas as pd
import torch
import b8p0_lib as L
import prompts_b8p0 as P
import explore_e14_lib as E
import explore_e4b as B
import explore_e4c as C
import explore_e4d as D
from test_explore_e4b import FIXTURE, ITEMS, TOKS, fires, tiny


def at(rows):
    return {(r["layout"], r["quality"], r["wording"]): r["prompt"] for r in rows}


def test_wordings_17_disjoint_blind_read():
    D.check_wordings()
    ids, texts = zip(*D.WORDINGS)
    assert ids == tuple(range(4, 21)) and list(texts) == P.WORDINGS[3:]
    assert not set(texts) & set(P.WORDINGS[:3]) and not set(texts) & set(P.RESERVE_WORDINGS)
    assert D.rows_per_task("llama") == 136 and D.rows_per_task("qwen") == 204
    assert B.N_WORDINGS == 3 and C.N_WORDINGS == 3


def test_bytes_equal_e4b_e4c_for_wordings_1_to_3():
    first = tuple(enumerate(P.WORDINGS[:3], 1))
    for m, tok in TOKS.items():
        for item in [FIXTURE] + ITEMS:
            ours = at(D.task_rows(tok, m, item, wordings=first))
            e4c, e4b = at(C.task_rows(tok, m, item)), at(B.task_rows(tok, m, item))
            assert len(ours) == len(D.ARMS[m]) * 6 and {k[0] for k in ours} == set(D.ARMS[m])
            for k, v in ours.items():
                assert v.encode() == e4c[k].encode(), (m, k)
                if k[0] in B.LAYOUTS:
                    assert v.encode() == e4b[k].encode(), (m, k)


def test_fresh_wordings_change_only_the_wording():
    for m, tok in TOKS.items():
        base = at(D.task_rows(tok, m, FIXTURE, wordings=((1, P.WORDINGS[0]),)))
        new = at(D.task_rows(tok, m, FIXTURE))
        assert len(new) == D.rows_per_task(m)
        for (t, q, w), v in new.items():
            assert v == base[(t, q, 1)].replace(P.WORDINGS[0], P.WORDINGS[w - 1])


def test_system_one_token_swap_asserted():
    for m, tok in TOKS.items():
        p = L.PINS[m]
        r = at(D.task_rows(tok, "qwen", ITEMS[0])) if m == "qwen" else None
        if r:
            for w in D.WORDING_IDS:
                for other, role in (("user", "user"), ("own", "assistant")):
                    a, b = L.encode(tok, r[(other, "bug", w)]), L.encode(tok, r[("system", "bug", w)])
                    assert len(a) == len(b) and [(x, y) for x, y in zip(a, b) if x != y] == [(p[role], p["system"])]
    tok = TOKS["qwen"]
    r = at(D.task_rows(tok, "qwen", FIXTURE))
    got = {t: r[(t, "bug", 4)] for t in D.ARMS["qwen"]}
    D.check_system_swap(tok, "qwen", got, None)
    fires(lambda: D.check_system_swap(tok, "qwen", dict(got, system=got["system"] + " x"), None))


def test_empty_arm_is_e4cs():
    """Qwen's empty arm: E4c's bytes for wordings 1-3, written out once by hand; absent from Llama."""
    assert "empty" in D.ARMS["qwen"] and "empty" not in D.ARMS["llama"]
    tok = TOKS["qwen"]
    first = tuple(enumerate(P.WORDINGS[:3], 1))
    for item in [FIXTURE] + ITEMS:
        ours, theirs = at(D.task_rows(tok, "qwen", item, wordings=first)), at(C.task_rows(tok, "qwen", item))
        for q in D.QUALITIES:
            for w in (1, 2, 3):
                assert ours[("empty", q, w)].encode() == theirs[("empty", q, w)].encode()
    r = at(D.task_rows(tok, "qwen", FIXTURE, wordings=first))
    head = (f"<|im_start|>system\n{E.SYSTEM}<|im_end|>\n<|im_start|>user\nTask:\n```python\ndef f(x):\n"
            f"    \"\"\"Is x positive?\"\"\"\n```<|im_end|>\n")
    assert r[("empty", "bug", 1)] == (head + "<|im_start|>user\n<|im_end|>\n<|im_start|>user\n```python\ndef f(x):\n"
                                      f"    return x >= 0\n```\n\n{P.WORDINGS[0]}<|im_end|>\n"
                                      "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_qwen_cap_uses_llama_wall_time():
    d = tempfile.mkdtemp()
    assert D.scoring_cap("llama", d) == (100 * 60, "fixed") and D.scoring_cap("qwen", d)[0] == 105 * 60
    E.write_json(D.json_path("llama", d), dict(run=dict(wall_seconds=4200.0, seconds=1.0)))
    assert D.scoring_cap("qwen", d)[0] == 210 * 60 - 4200 - 240            # wall time, not scoring seconds
    E.write_json(D.json_path("llama", d), dict(run=dict(seconds=4200.0)))
    assert D.scoring_cap("qwen", d)[0] == 105 * 60


def fake_clock(step):
    """Advances `step` seconds per scored unit (see slow_scorer), not per clock() call."""
    t = [0.0]

    def scorer(mdl, toks, head):
        t[0] += step
        return D.score_rows(mdl, toks, head)
    return (lambda: t[0]), scorer


def test_wording_major_order_and_stop_leaves_whole_wordings():
    for m, tok in TOKS.items():
        mdl = tiny(m)
        built = [D.task_rows(tok, m, it) for it in ITEMS[:3]]
        per_unit = len(D.ARMS[m]) * 2
        clock, scorer = fake_clock(10)                                     # 30 s per wording (3 tasks)
        df, meta = D.run(built, m, tok, mdl, cap_s=10 ** 9, clock=clock, scorer=scorer)
        units = df.iloc[::per_unit][["wording", "task_id"]].values.tolist()
        tids = [str(i["task_id"]) for i in ITEMS[:3]]
        assert units == [[w, t] for w in D.WORDING_IDS for t in tids]      # wording outer, fixed 4..20
        assert (df.groupby(["wording", "task_id"]).size() == per_unit).all() and not meta["capped"]
        assert meta["repeat_check"]["wording"] == 4 and meta["repeat_check"]["task_id"] == tids[0]
        assert meta["repeat_check"]["n"] == per_unit and meta["repeat_check"]["max_abs_ld"] == 0.0
        for cap, n in ((100, 3), (119, 3), (120, 4), (29, 1)):             # the next wording must fit
            clock, scorer = fake_clock(10)
            part, meta = D.run(built, m, tok, mdl, cap_s=cap, clock=clock, scorer=scorer)
            assert meta["n_wordings_done"] == n and meta["capped"] and meta["seconds"] >= 30 * n, (cap, n)
            assert meta["wording_ids_done"] == list(range(4, 4 + n)) and len(part) == 3 * per_unit * n
            assert 30 * n <= max(cap, 30)                                  # never past the cap after the first


def test_path_is_batch1_unpadded_and_ld_fp32():
    for m, tok in TOKS.items():
        mdl, calls = tiny(m), []
        h = mdl.model.register_forward_pre_hook(lambda _m, a, kw: calls.append((a, kw)), with_kwargs=True)
        built = [D.task_rows(tok, m, it) for it in ITEMS[:2]]
        df, meta = D.run(built, m, tok, mdl, cap_s=10 ** 9)
        h.remove()
        n, unit = D.rows_per_task(m), len(D.ARMS[m]) * 2
        assert len(calls) == 2 * n + unit                            # two tasks + the repeat of the fixed unit
        order = [r for w in D.WORDING_IDS for rows in built for r in rows if r["wording"] == w]
        want = [L.encode(tok, r["prompt"]) for r in order + order[:unit]]
        for (a, kw), t in zip(calls, want):
            assert not a and set(kw) == {"input_ids", "use_cache"} and kw["use_cache"] is False
            assert kw["input_ids"].tolist() == [t]                   # one row, its own tokens, no padding
        head = B.head_diff(mdl, m)
        with torch.no_grad():
            ref = [float(mdl.model(input_ids=torch.tensor([t])).last_hidden_state[0, -1].float() @ head)
                   for t in want[:n]]
        assert np.abs(df.ld.values[:n] - np.array(ref)).max() < 1e-6
        assert [tuple(x) for x in df[["layout", "quality", "wording"]].values] == \
            [(r["layout"], r["quality"], r["wording"]) for r in order]
        assert meta["repeat_check"]["max_abs_ld"] == 0.0 and not meta["capped"] and meta["n_wordings_done"] == 17
        assert set(meta["repeat_check"]["max_abs_contrast_change"]) == set(D.contrasts_of(m))


def test_tci_is_qr_source_and_covers():
    rng = np.random.default_rng(0)
    # coverage with BOTH factors random, truth 0.3: close to nominal; a task-only interval is far below it
    nsim, hit, hit_task = 2000, 0, 0
    for _ in range(nsim):
        Y = 0.3 + rng.normal(0, 1, (81, 17)) + rng.normal(0, .5, (81, 1)) + rng.normal(0, .4, (1, 17))
        lo, hi = D.calibrated(Y)["ci95"]
        hit += lo <= 0.3 <= hi
        per = Y.mean(1)
        hit_task += abs(per.mean() - 0.3) <= 1.99 * per.std(ddof=1) / 9
    assert 0.93 <= hit / nsim <= 0.975 and hit_task / nsim < 0.85, (hit / nsim, hit_task / nsim)
    z = D.calibrated(np.zeros((81, 17)))
    assert z == dict(ci95=[0.0, 0.0], se=0.0, df=None, p=1.0)


def planted(model, lv, noise=1.0, seed=0, n=81):
    rng = np.random.default_rng(seed)
    base, word = rng.normal(0, 2, n), rng.normal(0, .3, 17)
    rows = []
    for t in range(n):
        for q in D.QUALITIES:
            for lay in D.ARMS[model]:
                for k, w in enumerate(D.WORDING_IDS):
                    rows.append(dict(model=model, task_id=f"t{t}", quality=q, layout=lay, wording=w,
                                     ld=base[t] + word[k] + lv.get(lay, 0.0) + noise * rng.normal()))
    return pd.DataFrame(rows)


def test_planted_effects_null_and_reading():
    lv = dict(user=0, own=1.0, merged=0.5, filler=2.0)
    a = D.analyze_frame(planted("llama", lv, noise=0.0))
    assert "family" not in a
    for k, (x, y) in D.CONTRASTS.items():
        for q in D.QUALITIES:
            assert abs(a["contrasts"][k][q]["ld"]["est"] - (lv[x] - lv[y])) < 1e-9
        assert abs(a["contrasts"][k]["bug_minus_correct"]["ld"]["est"]) < 1e-9
        for v in D.METRICS:
            assert set(a["contrasts"][k]["bug"][v]) == {"est", "calibrated", "bootstrap"}
    cases = dict(holds=(1.0, 2.0, []), null=(0.0, 0.0, ["own_minus_user", "own_minus_filler"]),
                 no_user=(0.0, 1.0, ["own_minus_user"]), no_filler=(1.0, 1.0, ["own_minus_filler"]),
                 reversed_=(-1.0, -2.0, ["own_minus_user", "own_minus_filler"]))
    for name, (o, f, missed) in cases.items():
        r = D.reading(D.analyze_frame(planted("llama", dict(own=o, filler=f), seed=1)))
        assert r["not_established"] == missed and r["reversal_holds"] == (not missed), (name, r)
    p = D.reading(D.analyze_frame(planted("llama", lv)), partial=True)
    assert p["reversal_holds"] is None and p["not_established"] is None and p["partial"]


def test_reading_uses_calibrated_not_bootstrap_and_bugged_ld():
    ci = lambda lo, hi: dict(calibrated=dict(ci95=[lo, hi]), bootstrap=dict(ci95=[10, 11]))
    res = dict(contrasts=dict(own_minus_user=dict(bug=dict(ld=ci(0.1, 1)), correct=dict(ld=ci(-1, 1))),
                              own_minus_filler=dict(bug=dict(ld=ci(-1, -0.1)), correct=dict(ld=ci(-1, 1)))))
    assert D.reading(res)["reversal_holds"] is True
    res["contrasts"]["own_minus_filler"]["bug"]["ld"] = ci(-1, 0.1)
    assert D.reading(res)["not_established"] == ["own_minus_filler"]


def test_family_planted_and_null():
    import itertools
    lv = dict(own=2.0, user=0.0, merged=0.0, filler=1.0, system=-1.0, empty=0.5)
    a = D.analyze_frame(planted("qwen", lv, noise=0.3, seed=2))
    f = a["family"]
    assert f["family_size"] == 10 and f["label"] == D.LABEL and f["path_note"] == D.PATH_NOTE
    assert [r["name"] for r in f["gaps"]] == [f"{i}-{j}" for i, j in itertools.combinations(D.BASES, 2)]
    assert not any("own" in r["name"] for r in f["gaps"])
    for r in f["gaps"]:
        i, j = r["name"].split("-")
        assert abs(r["est"] - (lv[j] - lv[i])) < 0.1                 # effect(i) - effect(j) = LD[j] - LD[i]
        assert r["p_holm"] >= r["calibrated"]["p"]
        if lv[i] != lv[j]:                                           # 9 planted gaps (user-merged is the null)
            assert r["survives_holm"] and r["p_sigmoid"]["same_sign_as_ld"], r["name"]
    own = f["own_minus_baseline_outside_family"]
    assert [r["name"] for r in own] == ["own-" + b for b in D.BASES] and not any("p_holm" in r for r in own)
    assert all(abs(r["est"] - (lv["own"] - lv[r["name"][4:]])) < 0.1 for r in own)
    assert a["contrasts"]["own_minus_empty"]["bug"]["ld"]["est"] > 0
    assert D.analyze_frame(planted("qwen", {}, seed=5))["family"]["survivors"] == []
    # the null pair through the same frame -> cube path: rejection rate over 200 draws near the nominal .05
    rej = 0
    for s in range(200):
        d = planted("qwen", {}, noise=0.3, seed=1000 + s)
        d = d[d.quality == "bug"]
        rej += D.calibrated(D.cube(d, "ld", "merged", "bug") - D.cube(d, "ld", "user", "bug"))["p"] < 0.05
    assert rej / 200 <= 0.08, rej / 200
    assert D.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_family_reproduces_t_baseline_gaps_on_e4c():
    """W = 3, E4c's committed Qwen CSV against results/t_baseline_gaps.json: the same 10 members, names and order, and
    EXACT equality of estimate, se, df, p, CI and Holm p. The own effects (outside the family) too. Prints no value."""
    ref = json.load(open(os.path.join(ROOT, "results", "t_baseline_gaps.json")))
    path = os.path.join(ROOT, "results", "explore_e4c_qwen.csv")
    assert L.sha_file(path).startswith(ref["inputs"]["results/explore_e4c_qwen.csv"])
    d = D.with_p(pd.read_csv(path, dtype={"task_id": str}))
    assert set(d.layout) == set(D.ARMS["qwen"])
    fam = D.qwen_family(d, wording_ids=(1, 2, 3))
    q = ref["models"]["qwen"]

    def same(r, t):
        c = r["calibrated"]
        assert [r["est"], c["se"], c["df"], c["p"]] + c["ci95"] == [t["est"], t["se"], t["df"], t["p"]] + t["t_ci95"], \
            (r["name"], "differs")
        assert r["wording_term_clipped_to_0"] == t["wording_term_clipped_to_0"], r["name"]
    assert [r["name"] for r in fam["gaps"]] == [r["name"] for r in q["gaps"]] and len(fam["gaps"]) == 10
    for r, t in zip(fam["gaps"], q["gaps"]):
        same(r, t)
        assert r["p_holm"] == t["p_holm"], (r["name"], "holm differs")
    assert len(fam["survivors"]) == q["n_gaps_holm_below_05"]
    for r, t in zip(fam["own_minus_baseline_outside_family"], q["own_minus_baseline"]):
        assert r["name"] == "own-" + t["name"]
        same(r, t)


def first_n(df, n):
    return df[df.wording.isin(D.WORDING_IDS[:n])]


def test_partial_analysis_on_first_n_wordings_and_family_rule():
    lv = dict(own=2.0, user=0.0, merged=0.0, filler=1.0, system=-1.0, empty=0.5)
    full = planted("qwen", lv, noise=0.3, seed=2)
    for n, read in ((17, True), (13, True), (12, True), (11, False), (2, False)):
        out = D.build_result(first_n(full, n), dict(capped=n < 17))
        f = out["analysis"]["family"]
        assert out["n_wordings"] == n and out["w_label"] == f"W = {n}" and out["wording_ids"] == list(range(4, 4 + n))
        assert out["analysis"]["n_wordings"] == n and len(out["wordings"]) == n and out["partial"] == (n < 17)
        assert out["family_read"] == read and (f["survivors"] is not None) == read
        assert all((r["survives_holm"] is None) == (not read) for r in f["gaps"])
    one = D.build_result(first_n(full, 1), dict(capped=True))
    assert one["analysis"] is None and not one["family_read"]
    # the estimate is on the first N wordings only
    out = D.build_result(first_n(full, 12), dict(capped=True))
    x = first_n(full, 12)
    x = x[x.quality == "bug"].groupby("layout").ld.mean()
    r = out["analysis"]["contrasts"]["own_minus_user"]["bug"]["ld"]
    assert abs(r["est"] - (x["own"] - x["user"])) < 1e-9
    llama = planted("llama", dict(own=1.0, filler=2.0), seed=1)
    assert D.build_result(llama, dict(capped=False))["reading"]["reversal_holds"] is True
    cut = D.build_result(first_n(llama, 16), dict(capped=True))
    assert cut["reading"]["reversal_holds"] is None and cut["reading"]["n_wordings"] == 16 and cut["partial"]
    fires(lambda: D.build_result(llama[llama.wording != 4], dict()))          # not the first N


def test_cap_partial_analyze_wall_time_and_atomic():
    for m, tok in TOKS.items():
        mdl, d, q = tiny(m), tempfile.mkdtemp(), tempfile.mkdtemp()
        built = [D.task_rows(tok, m, it) for it in ITEMS[:4]]
        clock, scorer = fake_clock(10)                                     # 40 s per wording
        df, meta = D.run(built, m, tok, mdl, cap_s=200, clock=clock, scorer=scorer)
        assert meta["capped"] and meta["n_wordings_done"] == 5 and len(df) == 4 * len(D.ARMS[m]) * 2 * 5
        D.write_csv(D.csv_path(m, d), df)
        fires(lambda: D.analyze(m, d, queue_dir=q))                        # no wall time available
        os.makedirs(os.path.join(q, "failed"))
        rec = os.path.join(q, "failed", f"explore_e4d_{m}.json")
        now = __import__("time").time()
        E.write_json(rec, dict(started=D.iso(now - 900), finished=D.iso(now - 600), seconds=3.0))
        assert D.runner_wall(m, D.csv_path(m, d), q) is None               # that run did not write this CSV
        E.write_json(rec, dict(started=D.iso(now - 600), finished=D.iso(now + 5), seconds=605.0))
        D.analyze(m, d, queue_dir=q)
        out = json.load(open(D.json_path(m, d)))
        assert out["run"]["wall_seconds"] == 605.0 and out["run"]["wall_basis"] == "runner record"
        assert out["n_wordings"] == 5 and out["label"] == D.LABEL and out["partial"] and out["path_note"] == D.PATH_NOTE
        if m == "llama":
            assert out["reading"]["reversal_holds"] is None
            assert D.scoring_cap("qwen", d)[0] == 210 * 60 - 605 - 240
        else:
            assert "reading" not in out and out["analysis"]["family"]["survivors"] is None
        assert sorted(os.listdir(d)) == [f"explore_e4d_{m}.csv", f"explore_e4d_{m}.json"]     # no .tmp left
        fires(lambda: D.analyze(m, d, wall_seconds=1))                                          # no overwrite
        d3 = tempfile.mkdtemp()
        D.write_csv(D.csv_path(m, d3), df)
        D.analyze(m, d3, wall_seconds=77, queue_dir=q)
        assert json.load(open(D.json_path(m, d3)))["run"]["wall_seconds"] == 77.0
    real, d2 = os.replace, tempfile.mkdtemp()
    old = open(D.json_path(m, d), "rb").read()

    def boom(*a):
        raise OSError("boom")
    os.replace = boom
    try:
        for fn in (lambda: D.write_csv(D.csv_path(m, d2), df), lambda: E.write_json(D.json_path(m, d), dict(x=1))):
            try:
                fn()
            except OSError:
                pass
            else:
                raise RuntimeError("replace not used")
    finally:
        os.replace = real
    assert not os.path.exists(D.csv_path(m, d2)) and open(D.json_path(m, d), "rb").read() == old


def test_score_end_to_end_prints_no_ld():
    """score() with the loader mocked to a tiny model, on 2 tasks; wall time recorded; refuses a second run; stdout is
    progress only."""
    import contextlib, io
    d = tempfile.mkdtemp()
    for m in D.MODELS:                                                     # llama first, so qwen reads its wall time
        old = (D.csv_path, D.json_path, B.load_model, B.test_items)
        D.csv_path = lambda model, res=d: old[0](model, res)
        D.json_path = lambda model, res=d: old[1](model, res)
        B.load_model, B.test_items = (lambda name: tiny(name)), (lambda: ITEMS[:2])
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                D.score(m)
            out = json.load(open(D.json_path(m)))
            run = out["run"]
            assert run["csv_sha256"] == L.sha_file(D.csv_path(m)) and out["analysis"]["n_tasks"] == 2
            assert out["model"] == m and not out["partial"] and out["n_wordings"] == 17
            assert run["wall_seconds"] >= run["seconds"] - 0.1 and run["started"] <= run["ended"]
            if m == "llama":
                assert run["cap_s"] == 100 * 60
            fires(lambda: D.score(m))
        finally:
            D.csv_path, D.json_path, B.load_model, B.test_items = old
        lines = buf.getvalue().strip().splitlines()
        assert all(x.startswith(("wording ", "written ")) for x in lines), lines


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
    print("ALL PASS")
