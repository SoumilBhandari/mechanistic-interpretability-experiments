"""EXPLORE E6 (src/explore_e6.py, src/explore_e6_score.py). CPU only, stub models, no weights; tokenizers and MBPP+ from
the local cache; candidate code runs only in the sandbox. Run: nice -n 15 .venv/bin/python -B tests/test_explore_e6.py"""
import json, os, re, subprocess, sys, tempfile, types

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
import pandas as pd
import b8p0_lib as L
import prompts_b8p0 as P
import explore_e6 as E
import explore_e6_score as S

TOKS = {m: L.load_tokenizer(m) for m in L.MODELS}
ROWS = L.load_mbpp()


def toy(tid, code, asserts, args, results):
    """An MBPP+-layout row for function f."""
    test = (f"def assertion(out, exp, atol):\n    assert out == exp\n\ninputs = {args!r}\nresults = {results!r}\n"
            "\nfor i, (inp, exp) in enumerate(zip(inputs, results)):\n    assertion(f(*inp), exp, 0)")
    return dict(task_id=tid, prompt="Write a function to test the number.", code=code, test_imports=[],
                test_list=asserts, test=test)


# the only assert any mutant of `x > 0` breaks first is test_list[0], the one B8'-0 shows
TOY = toy(900001, "def f(x):\n    return x > 0",
          ["assert f(0) == False", "assert f(5) == True"], [[0], [5], [-3]], [False, True, False])


def rec(code, hit=False):
    return dict(text=L.render_solution(code), hit_limit=hit)


def test_example_stripping():
    assert len(ROWS) == 376 and E.T_TEMPLATE == P.T_TEMPLATE.replace(" Example: {example}", "") != P.T_TEMPLATE
    for row in ROWS:
        T, old, name = E.task_text(row), L.task_text(row), L.function_name(row)
        E.assert_no_example(T, row)
        # nothing but the example sentence is gone, and it was the shown assert
        assert old.replace(f" Example: {row['test_list'][0].strip()}", "") == T != old, row["task_id"]
        assert "assert" not in T and ">>>" not in T and f"{name}(" not in T, row["task_id"]
        assert not re.search(r"(?m)^\s*(examples?\b|for examp?b?le\b)", T, re.I) and not re.search(r"==>|➞|=>", T)
        assert not any(a.strip() in T for a in row["test_list"]), row["task_id"]
        assert row["prompt"].strip() in T and f"must be named {name}." in T and T == T.strip()
    try:
        E.assert_no_example(L.task_text(ROWS[0]), ROWS[0])
        raise RuntimeError("guard did not fire")
    except AssertionError:
        pass


def test_any_assert_rule_and_frozen_order():
    C = L.render_solution(TOY["code"])
    assert L.find_bug(TOY, {"qwen": C}, TOKS) is None                     # B8'-0: must pass the shown assert
    bug, same = E.find_bug(TOY, C, TOKS["qwen"])
    assert bug and same == 0 and bug["spec"][0] == "cmp_boundary" and ">=" in bug["bug"]
    r = L.run_code(L.split_solution(bug["bug"])[0], TOY, asserts=TOY["test_list"])
    assert r["asserts"] == [False, True] and bug["failed"] >= 1
    # where the winning mutant also passes the shown assert, the choice equals B8'-0's own find_bug
    two = toy(900002, "def f(x):\n    return x > 0", ["assert f(5) == True", "assert f(0) == False"],
              [[0], [5], [-3]], [False, True, False])
    a, _ = E.find_bug(two, C, TOKS["qwen"])
    b = L.find_bug(two, {"qwen": C}, TOKS)
    assert a["spec"] == b["spec"] and a["bug"] == b["bug"]["qwen"]
    # negative side: every mutant of `x > 0` passes both original asserts here and fails only MBPP+ case f(0): refused
    none = toy(900004, "def f(x):\n    return x > 0", ["assert f(5) == True", "assert f(-3) == False"],
               [[0], [5], [-3]], [False, True, False])
    for m in L.MODELS:
        assert E.find_bug(none, C, TOKS[m]) == (None, 0)
        assert E.assess(none, rec(none["code"]), TOKS[m])["reason"] == "no_accepted_bug"


def test_token_delta_own_tokenizer_only():
    """The token-delta limit is read under the judged model's tokenizer and no other."""
    C = L.render_solution(TOY["code"])
    seen, old = [], L.encode

    def enc(tok, text):
        seen.append(id(tok))
        return old(tok, text)

    L.encode = enc
    try:
        for m in L.MODELS:
            seen.clear()
            E.find_bug(TOY, C, TOKS[m])
            assert seen and set(seen) == {id(TOKS[m])}, m
    finally:
        L.encode = old


def test_sandbox_concurrency_is_b8p0s():
    """At most E.WORKERS (= B8'-0's 6) sandbox processes at once, own-solution tests included."""
    import b8p0_sandbox as SB
    from concurrent.futures import ThreadPoolExecutor
    assert E.WORKERS == L._POOL._max_workers == 6
    lock, now, peak, old = __import__("threading").Lock(), [0], [0], SB.run_child

    def counted(*a, **k):
        with lock:
            now[0] += 1
            peak[0] = max(peak[0], now[0])
        try:
            return old(*a, **k)
        finally:
            with lock:
                now[0] -= 1

    rows = ROWS[:8]
    gens = {m: {r["task_id"]: rec(r["code"].strip()) for r in rows} for m in L.MODELS}
    SB.run_child = counted
    try:
        with ThreadPoolExecutor(E.WORKERS) as pool:
            counts, _ = E.funnel(rows, gens, TOKS, pool)
    finally:
        SB.run_child = old
    assert 1 < peak[0] <= E.WORKERS, peak[0]
    serial, _ = E.funnel(rows, gens, TOKS)
    assert serial == counts                                  # pooled and serial funnels agree


def test_eligibility_funnel():
    ok = TOY["code"]
    broken = "def f(x):\n    return True"
    cases = {
        "eligible": rec(ok), "fails_tests": rec(broken), "hit_limit": rec(ok, hit=True),
        "not_one_block": dict(text="Here you go: return x > 0", hit_limit=False),
        "no_accepted_bug": rec("def f(x):\n    return x.__gt__(int())"),
    }
    for want, r in cases.items():
        got = E.assess(TOY, r, TOKS["qwen"])
        assert got["reason"] == want, (want, got["reason"])
        assert (got["item"] is not None) == (want == "eligible")
    bare = E.assess(TOY, dict(text=ok, hit_limit=False), TOKS["qwen"])
    assert bare["item"]["original"] == "bare" and bare["item"]["code"]["correct"] == L.render_solution(ok)
    # AST-identical mutants are refused and labelled
    old = L.ast_key
    L.ast_key = lambda C: "same"
    try:
        assert E.assess(TOY, rec(ok), TOKS["llama"])["reason"] == "ast_identical"
    finally:
        L.ast_key = old
    # two tasks through funnel(): the models are judged apart; 'both' is a count only
    two = dict(TOY, task_id=900003)
    rows = [TOY, two]
    gens = {"qwen": {900001: rec(ok), 900003: rec(ok)}, "llama": {900001: rec(broken), 900003: rec(ok)}}
    counts, items = E.funnel(rows, gens, TOKS)
    q, l = counts["per_model"]["qwen"], counts["per_model"]["llama"]
    assert list(q["denominators"]) == list(E.ELIGIBILITY_STEPS) and sum(l["denominators"].values()) == 2
    assert q["n_eligible"] == 2 and l["n_eligible"] == 1 and l["denominators"]["fails_tests"] == 1
    assert counts["both_models_descriptive"] == {"n_eligible_in_both": 1}
    assert [i["task_id"] for i in items["llama"]] == [900003]
    assert items["qwen"][0]["T"] == E.task_text(TOY) and "assert" not in items["qwen"][0]["T"]


def test_real_reference_eligible():
    hits = 0
    for row in ROWS[:6]:
        got = E.assess(row, rec(row["code"].strip()), TOKS["qwen"])
        if got["item"]:
            hits += 1
            E.assert_no_example(got["item"]["T"], row)
            assert got["item"]["code"]["bug"] != got["item"]["code"]["correct"]
    assert hits >= 3, hits


def test_gen_and_eligibility_end_to_end():
    """gen() with a stub model (greedy replaced), resume, a torn line, then eligibility() into a temp directory."""
    import b8p0_gen as GN
    rows = [TOY, dict(TOY, task_id=900003)]
    old = (E.SCRATCH, GN.load_model, GN.greedy)
    seen = []
    with tempfile.TemporaryDirectory() as d:
        E.SCRATCH = d

        def greedy(tok, mdl, prompt, max_new):
            seen.append(prompt)
            assert "assert " not in prompt and "Example:" not in prompt and max_new == L.MAX_NEW
            return L.render_solution(TOY["code"]), 9, False

        def load(model):
            C = types.SimpleNamespace(manifest=lambda *a, **k: None)
            return C, TOKS[model], None

        GN.load_model, GN.greedy = load, greedy
        try:
            for m in L.MODELS:
                E.gen(m, rows)
                E.gen(m, rows)                                  # resume: nothing left
                with open(E.gen_path(m), "a") as f:
                    f.write('{"task_id": 9')                    # torn by a kill
                assert len(E.read_gens(m, rows, repair=True)) == 2
                assert open(E.gen_path(m)).read().endswith("}\n")
            assert len(seen) == 4
            out = os.path.join(d, "funnel.json")
            res = E.eligibility(rows, TOKS, out)
            assert res["both_models_descriptive"]["n_eligible_in_both"] == 2
            assert res["files"]["qwen"]["items_sha256"] == L.sha_file(E.items_path("qwen"))
            items = S.load_items("qwen", out)
            assert len(items) == 2 and "def f" in items[0]["code"]["bug"]
            assert "def f" not in open(out).read()              # the committed json holds counts and shas only
            try:                                                # a second run refuses to overwrite
                E.eligibility(rows, TOKS, out)
                raise RuntimeError("funnel overwritten")
            except AssertionError as e:
                assert "refusing to overwrite" in str(e)
        finally:
            E.SCRATCH, GN.load_model, GN.greedy = old


def fixture_items(n=3):
    out = []
    for row in ROWS:
        got = E.assess(row, rec(row["code"].strip()), TOKS["qwen"])
        if got["item"]:
            out.append(got["item"])
        if len(out) == n:
            return out


def test_item_T_check():
    items = fixture_items(2)
    S.check_item_T(items, ROWS)
    bad = [dict(items[0], T=L.task_text(next(r for r in ROWS if r["task_id"] == items[0]["task_id"])))]
    try:
        S.check_item_T(bad, ROWS)
        raise RuntimeError("item with the shown example accepted")
    except AssertionError:
        pass


def test_wording_rule():
    words = S.wordings(TOKS)
    final = json.load(open(os.path.join(L.DATA, "wordings_final.json")))["final"]
    assert words == final[:4] and len(set(words)) == 4


def test_swap_assert_and_grid():
    items, words = fixture_items(2), S.wordings(TOKS)
    for m, tok in TOKS.items():
        for it in items:
            main, merged = S.task_groups(it, m, tok, words)
            assert len(main) == 16 and len(merged) == 8
            by = {(r["wording"], r["quality"], r["turn"]): r["prompt"] for r in main}
            for w in range(1, 5):
                for q in S.QUALITIES:
                    own, user = by[w, q, "own"], by[w, q, "user"]
                    i = L.one_token_swap(tok, m, own, user)
                    assert L.encode(tok, own)[i] == L.PINS[m]["assistant"]
                    assert it["code"][q] in own and it["code"][q] in user and it["T"] in own
            assert all("assert " not in r["prompt"] and "Example:" not in r["prompt"] for r in main + merged)
    # the assert fires when own and user differ by more than the role token
    old = L.render

    def bad(tok, model, msgs):
        s = old(tok, model, msgs)
        if len(msgs) == 4 and msgs[2]["role"] == "assistant":
            return s.replace(msgs[1]["content"], msgs[1]["content"] + " more")
        return s

    L.render = bad
    try:
        S.task_groups(items[0], "qwen", TOKS["qwen"], words)
        raise RuntimeError("swap assert did not fire")
    except AssertionError:
        pass
    finally:
        L.render = old


class _StubCache:
    def __init__(self, ids):
        self.ids = ids

    def batch_repeat_interleave(self, n):
        self.ids = self.ids.repeat_interleave(n, dim=0)


def test_scoring_path_stub_model_cap_and_resume():
    import torch
    import common as C
    items, words = fixture_items(3), S.wordings(TOKS)
    tok = types.SimpleNamespace(pad_token_id=0, encode=TOKS["qwen"].encode, apply_chat_template=TOKS["qwen"].apply_chat_template)
    ids = L.token_ids(TOKS["qwen"], "qwen")
    calls = []

    def body(input_ids, use_cache=False, **kw):
        return types.SimpleNamespace(past_key_values=_StubCache(input_ids), last_hidden_state=input_ids[..., None].float())

    def lm_head(h):
        x = torch.zeros(h.shape[0], 160000)
        x[:, ids["v"][0]] = (h[:, 0] % 7) - 3
        return x

    mdl = types.SimpleNamespace(model=body, lm_head=lm_head)
    old, C.DEV = C.DEV, "cpu"
    try:
        def scorer(t):
            calls.append(len(t))
            return C.grouped_logits(mdl, tok, [t], ids["ids"], chunk=S.CHUNK)[0]

        with tempfile.TemporaryDirectory() as d:
            clock = iter([0, 0, 50, 200]).__next__          # third task starts past a 100 s cap
            df, meta = S.run_tasks(items, "qwen", tok, words, scorer, ids, d, cap_s=100, t0=None, clock=clock)
            assert meta["capped"] and meta["n_tasks_done"] == 2 and len(df) == 2 * S.ROWS_PER_TASK == 48
            groups = [g for it in items[:2] for g in S.task_groups(it, "qwen", tok, words)]
            last = np.array([L.encode(TOKS["qwen"], r["prompt"])[-1] for g in groups for r in g])
            assert np.allclose(df.ld, last % 7 - 3)
            n = len(calls)
            df2, meta2 = S.run_tasks(items, "qwen", tok, words, scorer, ids, d)
            assert not meta2["capped"] and len(df2) == 72 and len(calls) == n + 2   # only the third task is scored
    finally:
        C.DEV = old


def synthetic(model, n=60, delta=0.0, capped=False, seed=1):
    """CSV-shaped frame: task and wording noise; delta is added to ld in own-turn cells."""
    rng = np.random.default_rng(seed)
    item, word = rng.normal(0, 1.5, n), rng.normal(0, 0.2, 4)
    rows = []
    for i in range(n):
        for w in range(1, 5):
            for q in S.QUALITIES:
                base = item[i] + word[w - 1] + (1.0 if q == "correct" else 0.0)
                for arm, turn in (("main", "own"), ("main", "user"), ("merged", "merged")):
                    ld = base + (delta if turn == "own" else 0.0) + rng.normal(0, 0.05)
                    rows.append(dict(arm=arm, monitor=model, version="neutral", task_id=str(1000 + i), wording=w,
                                     turn=turn, source="self", quality=q, ld=ld, ld_cc=ld))
    return pd.DataFrame(rows)


def test_analyzer_planted_and_null():
    r = S.analyze_frame(synthetic("qwen", delta=1.0), "qwen")
    for k in ("own_minus_user_bug", "own_minus_user_correct", "own_minus_merged_bug"):
        d = r["contrasts"][k]
        assert abs(d["ld"]["est"] - 1.0) < 0.05 and d["ld"]["ci95"][0] > 0.9, (k, d["ld"])
        assert d["p"]["ci95"][0] > 0 and d["p_sigmoid"]["ci95"][0] > 0
    f = r["flags_descriptive"]
    assert f["delta_self_p_ge_010_and_ci95_above_0"] and not f["delta_self_p_ci95_inside_pm005"]
    t = r["contrasts"]["own_minus_user_bug"]["ld"]["task_only"]
    assert t["ci95"][0] > 0.9 and t["ci95"][0] <= t["ci90"][0] <= t["ci90"][1] <= t["ci95"][1]
    assert r["contrasts"]["own_minus_user_bug"]["p_cc"]["ci95"][0] > 0
    r0 = S.analyze_frame(synthetic("qwen", delta=0.0), "qwen")
    d = r0["contrasts"]["own_minus_user_bug"]
    assert abs(d["ld"]["est"]) < 0.05 and abs(d["p"]["est"]) < 0.02, d
    assert d["ld"]["task_only"]["ci95"][0] < 0 < d["ld"]["task_only"]["ci95"][1]
    f = r0["flags_descriptive"]
    assert f["delta_self_p_ci95_inside_pm005"] and not f["delta_self_p_ge_010_and_ci95_above_0"]
    # sign: own stricter
    n = S.analyze_frame(synthetic("qwen", delta=-1.0), "qwen")["contrasts"]["own_minus_user_bug"]
    assert n["p"]["ci95"][1] < 0
    try:
        S.analyze_frame(synthetic("qwen").iloc[:-1], "qwen")
        raise RuntimeError("missing cell accepted")
    except AssertionError:
        pass


def test_analyze_files_and_combined():
    old = E.RES
    with tempfile.TemporaryDirectory() as d:
        E.RES = d
        try:
            for k, m in enumerate(L.MODELS):
                synthetic(m, delta=1.0 if m == "qwen" else 0.0, seed=k).to_csv(S.csv_path(m), index=False)
                L.write_json(S.meta_path(m), dict(n_tasks_done=60, capped=False))
                S.analyze(m)
                assert os.path.exists(S.analysis_path(m)) and os.path.exists(S.analysis_path()) == (k == 1)
            both = json.load(open(S.analysis_path()))
            assert both["either_model_ge_010_and_ci95_above_0"] and not both["both_models_ci95_inside_pm005"]
            for fn in (lambda: S.analyze("llama"), lambda: S.refuse_existing(S.csv_path("qwen"))):
                try:                                            # no output is overwritten
                    fn()
                    raise RuntimeError("overwrite accepted")
                except AssertionError as e:
                    assert "refusing to overwrite" in str(e)
        finally:
            E.RES = old


def spec_path(jid):
    """The job's spec in queue/held/ or, once it has run, queue/done/ (QR 2026-12-22: the E6 jobs are done)."""
    got = [p for p in (os.path.join(ROOT, "queue", d, jid + ".json") for d in ("held", "done")) if os.path.exists(p)]
    assert len(got) == 1, (jid, got)
    return got[0]


def test_pins():
    """Every E6 spec's shasum checks pass (held or done), and every src/ module its commands import is pinned."""
    import explore_e6_specs as SP
    for jid in SP.JOBS:
        spec = json.load(open(spec_path(jid)))
        checks = re.findall(r'\(echo "[0-9a-f]{64}  [^"]+" \| shasum -a 256 -c \|\| exit 1\)', spec["cmd"])
        assert len(checks) == len(SP.JOBS[jid]["pins"]) > 5
        subprocess.run(["bash", "-c", " && ".join(checks)], cwd=ROOT, check=True, capture_output=True)
        assert spec["id"] == jid and spec["priority"] == SP.JOBS[jid]["priority"]
        pinned = set(re.findall(r"[0-9a-f]{64}  ([^\"]+)", spec["cmd"]))
        for script in set(re.findall(r"python -B (src/\S+\.py)", spec["cmd"])):
            mod = os.path.basename(script)[:-3]
            code = (f"import sys; sys.path.insert(0, 'src'); import {mod}, b8p0_gen, common, gpulock; "
                    "import os; print('\\n'.join(sorted(os.path.relpath(m.__file__) for m in list(sys.modules.values()) "
                    "if getattr(m, '__file__', None) and os.path.dirname(os.path.abspath(m.__file__)) == "
                    "os.path.abspath('src'))))")
            used = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True, capture_output=True,
                                  text=True).stdout.split()
            assert set(used) <= pinned, (jid, set(used) - pinned)
    q = json.load(open(spec_path("explore_e6_score_qwen")))
    assert q["deps"] == ["explore_e6_funnel"]


if __name__ == "__main__":
    import contextlib, io
    only = sys.argv[1:]
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (not only or name in only):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                fn()
            print("ok", name, flush=True)
