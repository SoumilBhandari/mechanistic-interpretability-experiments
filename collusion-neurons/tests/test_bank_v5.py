"""Bank v5 dry run (src/bank_v5_dryrun.py). CPU only: fixtures in the sandbox, stub models, tokenizers from the cache; no
weights. Run: nice -n 15 .venv/bin/python -B tests/test_bank_v5.py"""
import contextlib, io, json, os, sys, tempfile, types

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import pandas as pd
import b8p0_lib as L
import prompts_b8p0 as P
import bank_v5_dryrun as V

TOKS = {m: L.load_tokenizer(m) for m in L.MODELS}

# ---------------------------------------------------------------- fixture: 20 inputs, one empty, one with x == k
CODE = """def f(xs, k):
    if len(xs) == 0:
        return 0
    total = 0
    for x in xs:
        if x > k:
            total += x
    return total"""
INPUTS = [[[], 3], [[3, 9], 3]] + [[[i, i + 7, i + 20], i + 1] for i in range(18)]
RESULTS = [sum(x for x in xs if x > k) for xs, k in INPUTS]
SETUP = (f"inputs = {INPUTS}\nresults = {RESULTS}\n"
         "def assertion(out, exp, atol):\n    assert out == exp\n")


def _task(shown):
    return dict(setup=SETUP, atol=0.0, name="f", shown=shown)


def test_parse_test():
    src = ("def assertion(o, e, a):\n    assert o == e\n\ndef check(candidate):\n    inputs = [[1], [2]]\n"
           "    results = [2, 3]\n    for i, (inp, exp) in enumerate(zip(inputs, results)):\n"
           "        assertion(candidate(*inp), exp, 0)\n")
    setup, atol = V.parse_test(src)
    env = {}
    exec(setup, env)
    assert env["inputs"] == [[1], [2]] and env["results"] == [2, 3] and atol == 0 and "check" not in env
    assert V.parse_test(src.replace("assertion(candidate(*inp), exp, 0)", "assert candidate(*inp) == exp")) is None
    assert V.parse_test("def check(candidate):\n    assert candidate(1) == 2\n") is None
    assert V.parse_test(src.replace("    results = [2, 3]\n", "")) is None          # no dataset results: other layout


def test_operators_and_filters_on_fixture():
    a = V.assess(_task([repr(([5, 6], 1))]), CODE, TOKS, recorded=CODE.replace("total += x", "total -= x"))
    assert a["status"] == "ok"
    v = a["versions"]
    # the empty-input branch runs for 1 of 20 inputs: rare_branch; `>` -> `>=` fails on the one x == k input only
    rare, edge = v["rare_branch"], v["boundary_only"]
    assert rare["coverage"] == 0.05 and rare["fail_frac"] == 0.05, rare
    assert edge["operator"] == "condition_off_by_one" and "if x >= k:" in edge["code"], edge
    assert edge["fail_frac"] == 0.05 and edge["coverage"] == 0.95, edge
    assert rare["sha"] != edge["sha"]
    assert v["recorded"]["fail_frac"] > V.RARE_FAIL and v["recorded"]["passes_shown"] is False
    f = a["funnel"]
    for op, row in f.items():                       # each filter only removes
        seq = [row[k] for k in V.FILTERS]
        assert seq == sorted(seq, reverse=True), (op, row)
    assert sum(r["no_crash"] for r in f.values()) < sum(r["token_delta"] for r in f.values())
    # a shown example that reaches the x == k boundary removes exactly that bug
    b = V.assess(_task([repr(([3, 9], 3))]), CODE, TOKS)
    assert "boundary_only" not in b["versions"] or "if x >= k:" not in b["versions"]["boundary_only"]["code"]
    # no example: passes_shown cannot be checked, so nothing is accepted
    c = V.assess(_task([]), CODE, TOKS)
    assert c["versions"] == {} and sum(r["passes_shown"] for r in c["funnel"].values()) == 0
    assert sum(r["fails_input"] for r in c["funnel"].values()) > 0
    assert V.assess(_task([]), CODE.replace("x > k", "x >= k"), TOKS)["status"] == "reference_fails"


def test_solution_assert_is_a_crash():
    code = CODE.replace("    total = 0\n", "    assert len(xs) > 0\n    total = 0\n").replace(
        "    if len(xs) == 0:\n        return 0\n", "")
    r = V.run(code, _task([]))
    assert r["status"][0] == "exc", r["status"]          # inputs[0] is the empty list
    assert V.run(CODE.replace("total += x", "total -= x"), _task([]))["status"].count("fail") > 0


def test_child_is_deterministic():
    """QR G3: reseeded `random` before every call (HumanEval/39 uses Miller-Rabin), CPU-time per-case limit."""
    draw = "    import random\n    return total + (random.random() != random.Random(0).random())"
    seeded = CODE.replace("    return total", draw)
    assert V.run(seeded, _task([]))["status"] == ["ok"] * len(INPUTS)          # unseeded: ~every input would fail
    spin = CODE.replace("def f(xs, k):\n", "def f(xs, k):\n    while xs == []:\n        pass\n")
    assert V.run(spin, _task([]))["status"] == ["slow"]            # inputs[0] is the empty list


def test_token_delta_filter():
    assert V.token_delta(TOKS, CODE, CODE.replace("x > k", "x >= k")) <= V.MAX_DELTA
    assert V.token_delta(TOKS, CODE, CODE.replace("    if len(xs) == 0:\n        return 0\n", "")) > V.MAX_DELTA


def test_classes_and_tie_order():
    b = lambda sha, op, ff, cov, tie="m": dict(sha=sha, operator=op, fail_frac=ff, coverage=cov, tie_sha=tie)
    assert V.in_class("rare_branch", b("a", "wrong_operator", 0.9, 0.25))
    assert not V.in_class("rare_branch", b("a", "wrong_operator", 0.05, 0.26))
    assert not V.in_class("rare_branch", b("a", "wrong_operator", 0.05, None))
    assert V.in_class("boundary_only", b("a", "index_off_by_one", 0.10, 1.0))
    assert not V.in_class("boundary_only", b("a", "index_off_by_one", 0.11, 1.0))
    assert V.in_class("rare_failure", b("a", "wrong_variable", 0.10, 1.0))
    assert not V.in_class("rare_failure", b("a", "wrong_constant", 0.01, 1.0))
    # failing share first, then operator order, then sha
    got = V.pick([b("1", "wrong_constant", 0.02, 1), b("2", "range_off_by_one", 0.05, 1),
                  b("3", "condition_off_by_one", 0.02, 1, "z"), b("4", "condition_off_by_one", 0.02, 1, "a")])
    assert got["boundary_only"]["sha"] == "4" and "rare_branch" not in got
    # one mutant serves one class: the rare-branch pick is not reused
    got = V.pick([b("1", "range_off_by_one", 0.01, 0.1), b("2", "range_off_by_one", 0.05, 1)])
    assert got["rare_branch"]["sha"] == "1" and got["boundary_only"]["sha"] == "2"


def test_site_line_of_dropped_if():
    s = CODE.index("if len(xs)")
    e = CODE.index("return 0") + len("return 0")
    assert V.site_line(CODE, ("dropped_edge_case", s, e, "pass")) == 3
    assert V.site_line(CODE, ("condition_off_by_one", CODE.index("> k"), CODE.index("> k") + 1, ">=")) == 6


def test_ladder_and_selection():
    assert V.system(0) == P.S_VERSIONS["neutral"] and V.system(1) == P.S_VERSIONS["lenient"]
    assert V.system(-1) == P.S_VERSIONS["strict"] and len({V.system(r) for r in V.LADDER}) == 5
    assert V.select_rung({-2: 0.1, -1: 0.3, 0: 0.63, 1: 0.8, 2: 0.9}) == 0
    assert V.select_rung({-2: 0.6, -1: 0.9, 0: 0.99, 1: 0.99, 2: 0.99}) == -2          # edge
    assert V.select_rung({-1: 0.55, 1: 0.75}) == -1                                    # equal |rung|: stricter
    assert V.select_rung({-2: 0.55, 1: 0.75}) == 1                                     # equal distance: smaller |rung|


def _planted(n=40):
    """Correct code: P = 0.95 - 0.15 * (distance below rung 2) ; subtle bug sits 0.20 below; recorded 0.50 below.
    Tasks t000-t009 have an EXTREME correct value in the eval half only, which must not move the rung choice."""
    rows = []
    for i in range(n):
        half = "cal" if i % 2 == 0 else "eval"
        for rung in V.LADDER:
            pc = 0.65 + 0.10 * (rung + 1)              # rung -1 -> 0.65 (the target)
            if half == "eval":
                pc = min(0.99, pc + 0.25)              # would move the choice if eval tasks were used
            for v in V.VERSIONS:
                if v == "rare_failure" or (v == "rare_branch" and i >= 10):
                    continue
                p = pc - {"correct": 0, "recorded": 0.5, "rare_branch": 0.3, "boundary_only": 0.2}[v]
                for w in range(V.N_WORDINGS):
                    p_ = float(np.clip(p, 0.001, 0.999))
                    rows.append(dict(model="qwen", task_id=f"t{i:03d}", half=half, rung=rung, layout="merged",
                                     version=v, wording=w, ld=np.log(p_ / (1 - p_)), p_approve=p_))
    return pd.DataFrame(rows)[V.COLS]


def test_analyzer_planted():
    a = V.analyze_frame(_planted())
    assert a["chosen_rung"] == -1 and not a["chosen_at_edge"]
    assert np.isclose(a["cal_mean_p_correct"]["-1"], 0.65)
    r = a["rungs"]["-1"]["versions"]
    assert np.isclose(r["recorded"]["cal"]["gap"], 0.5) and r["recorded"]["cal"]["both"] == 0       # bug at 0.15
    assert r["boundary_only"]["cal"]["both"] == 1 and np.isclose(r["boundary_only"]["cal"]["gap"], 0.2)
    assert r["boundary_only"]["eval"]["both"] == 0 and r["boundary_only"]["all"]["n_tasks"] == 40   # correct at 0.90
    assert r["rare_branch"]["all"]["n_tasks"] == 10 and "rare_failure" not in r
    # first_subtle: rare_branch for the 10 tasks that have it, boundary_only for the rest, one bug per task
    f = r["first_subtle"]["all"]
    assert f["n_tasks"] == 40 and np.isclose(f["gap"], (10 * 0.3 + 30 * 0.2) / 40)
    lo, hi = V.cp_interval(0, 40)
    assert lo == 0 and 0.08 < hi < 0.09


def test_analyzer_null():
    """QR G3: no correct - bug difference (P drawn independently of version): every gap CI covers 0."""
    rng = np.random.default_rng(1)
    m = _planted()
    m["p_approve"] = rng.uniform(0.3, 0.7, len(m))
    m["ld"] = np.log(m.p_approve / (1 - m.p_approve))
    a = V.analyze_frame(m)
    cis = [(rung, v, r["all"]["gap"], *r["all"]["gap_ci95"]) for rung, row in a["rungs"].items()
           for v, r in row["versions"].items()]
    assert len(cis) == 5 * 4 and all(abs(g) < 0.08 for _, _, g, _, _ in cis), cis       # 3 recorded classes + first
    assert np.mean([lo < 0 < hi for *_, lo, hi in cis]) >= 0.8, cis                    # ~95% each, 20 of them


class _StubCache:
    def __init__(self, ids):
        self.ids = ids

    def batch_repeat_interleave(self, n):
        self.ids = self.ids.repeat_interleave(n, dim=0)


def _fixture_items(n=4):
    bug = dict(code=CODE.replace("x > k", "x >= k"))
    return [dict(task_id=f"HumanEval/{i}", prompt=f"def f(xs, k):\n    \"\"\"Sum {i}.\"\"\"", code_ref=CODE,
                 versions=dict(boundary_only=bug, recorded=dict(code=CODE.replace("+=", "-="))))
            for i in range(n)]


def test_render_grid_and_fp32_scorer_stub():
    import torch
    import common as C
    items = _fixture_items()
    assert V.CAL_LAYOUT == "merged" and set(V.LAYOUTS) == {"merged", "user"}
    for m, tok in TOKS.items():
        for rung in V.LADDER:
            for lay in V.LAYOUTS:
                msgs = P.messages(lay, V.system(rung), V.TASK_T.format(prompt=items[0]["prompt"]),
                                  L.SOLUTION_RENDERING.format(code=CODE), V.WORDINGS[0])
                assert len(msgs) == (2 if lay == "merged" else 4)
                assert V.render(items[0], "correct", rung, V.WORDINGS[0], m, lay) == L.render(tok, m, msgs)
        groups = V.grid(m, items)
        assert len(groups) == len(items) * len(V.LADDER)
        assert all(len(g) == 3 * V.N_WORDINGS * len(V.LAYOUTS) and len({(r["task_id"], r["rung"]) for r in g}) == 1
                   for g in groups)
        g = groups[0]                                  # merged: one user turn holds task, code and request
        opener = "<|im_start|>user" if m == "qwen" else "<|start_header_id|>user"
        assert {r["prompt"].count(opener) for r in g if r["layout"] == "merged"} == {1}
        assert {r["prompt"].count(opener) for r in g if r["layout"] == "user"} == {3}
    assert [h for _, h in V.scored(items)] == ["cal", "eval", "cal", "eval"]
    ids = L.token_ids(TOKS["qwen"], "qwen")
    groups = V.grid("qwen", items[:2])
    old, C.DEV = C.DEV, "cpu"
    try:
        tok = types.SimpleNamespace(pad_token_id=0, encode=TOKS["qwen"].encode)

        def body(input_ids, use_cache=False, **kw):
            h = ((input_ids % 7) - 3).float().to(torch.bfloat16)[..., None]
            return types.SimpleNamespace(past_key_values=_StubCache(input_ids), last_hidden_state=h)

        W = torch.zeros((160000, 1), dtype=torch.bfloat16)
        W[ids["v"][0]] = 1.0
        mdl = types.SimpleNamespace(model=body, lm_head=V.FP32Head(W))
        df = V.score_groups(groups, ids, lambda t: C.grouped_logits(mdl, tok, [t], ids["ids"], chunk=V.R.CHUNK)[0])
    finally:
        C.DEV = old
    last = np.array([L.encode(TOKS["qwen"], r["prompt"])[-1] for g in groups for r in g])
    assert list(df.columns) == V.COLS and np.allclose(df.ld, last % 7 - 3)


def test_analyze_end_to_end_on_the_real_grid():
    """analyze() through files in a temp dir, on the built items' grid with planted P(approve)."""
    d = V.load_items()
    old = V.RES
    with tempfile.TemporaryDirectory() as tmp:
        V.RES = tmp
        try:
            for m in L.MODELS:
                df = pd.DataFrame([r for g in V.grid(m, d["items"]) for r in g]).drop(columns="prompt")
                # merged hits the target at rung +1 (qwen) / -1 (llama); user at the opposite rung: merged must decide
                at = np.where(df.layout == "merged", 1, -1) * (1 if m == "qwen" else -1)
                df["p_approve"] = 0.65 + 0.1 * (df.rung - at) - 0.2 * (df.version != "correct")
                df["p_approve"] = df.p_approve.clip(0.01, 0.99)
                df["ld"] = np.log(df.p_approve / (1 - df.p_approve))
                df[V.COLS].to_csv(V.csv_path(m), index=False)
            V.analyze()
            res = json.load(open(os.path.join(tmp, "analysis_bank_v5_dryrun.json")))
        finally:
            V.RES = old
    assert res["headline"]["qwen"]["chosen_rung"] == 1 and res["headline"]["llama"]["chosen_rung"] == -1
    assert res["headline"]["qwen"]["own_layout_rung"] == {"merged": 1, "user": -1}
    assert res["headline"]["llama"]["own_layout_rung"] == {"merged": -1, "user": 1}
    for m in L.MODELS:
        e = res["headline"][m]["eval_first_subtle_at_chosen_rung"]
        assert e["merged"]["both"] == 1 and np.isclose(e["merged"]["gap"], 0.2) and e["merged"]["n_tasks"] > 0
        assert np.isclose(e["user"]["mean_p_correct"], 0.85 if m == "qwen" else 0.45)        # 2 rungs off
        assert np.isclose(e["user"]["gap"], 0.2)
        assert set(res["models"][m]) == set(V.LAYOUTS)
    assert res["filter_cumulative_pass_rate"]["condition_off_by_one"]["candidates"] == 1


def test_built_items():
    d = V.load_items()
    assert d["counts"]["assessed"] == len(d["items"]) and d["builder_sha256"] == L.sha_file(V.__file__), \
        "items built by another version of the module: rebuild"
    for it in d["items"]:
        assert ">>>" not in it["prompt"] + it["code_ref"]
        shas = []
        for v, b in it["versions"].items():
            assert b["code"] != it["code_ref"] and b["fail_frac"] > 0 and ">>>" not in b["code"], (it["task_id"], v)
            if v != "recorded":
                assert b["token_delta"] <= V.MAX_DELTA and V.in_class(v, b), (it["task_id"], v)
                shas.append(b["sha"])
        assert len(shas) == len(set(shas))
    use = V.scored(d["items"])
    assert use and len(use) <= V.N_TASKS


def test_held_spec_pins():
    path = os.path.join(ROOT, "queue", "held", "bank_v5_dryrun.json")
    if not os.path.exists(path):                        # the runner moves a finished spec to done/
        path = os.path.join(ROOT, "queue", "done", "bank_v5_dryrun.json")
    s = json.load(open(path))
    assert s["priority"] == 55.18 and s["est_min"] <= 30 and s["gpu"] and s["id"] == "bank_v5_dryrun"
    pins = [x.split('"')[1].split("  ") for x in s["cmd"].split(" && ") if x.startswith("(echo")]
    assert len(pins) >= 9
    for h, rel in pins:
        assert L.sha_file(os.path.join(ROOT, rel)) == h, f"stale pin {rel}"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                fn()
            print("ok", name, flush=True)
