"""Bank v5 phase 2 (src/bank_v5_v2.py): sec. 2b operators, in-contract domain, empty/zero rule, held-out slice, blind
sheet. CPU only; sandbox; no weights. Run: nice -n 15 .venv/bin/python -B tests/test_bank_v5_v2.py"""
import ast, json, os, re, sys, warnings
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", category=SyntaxWarning)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import b8p0_lib as L
import b8p0_sandbox as SB
import explore_mutator as E
import bank_v5_dryrun as V
import bank_v5_mbpp as M
import bank_v5_v2 as W


def edits(code, eligible=frozenset(), ops=W.NEW_OPS):
    return {(c[0], E.apply(code, c)) for c in W.all_candidates(code, set(eligible), ops)}


def test_threshold_directions_and_int_only():
    for op, want in (("<", ["b - 1"]), ("<=", ["b + 1"]), (">", ["b + 1"]), (">=", ["b - 1"]),
                     ("==", ["b + 1", "b - 1"]), ("!=", ["b + 1", "b - 1"])):
        code = f"def f(a, b):\n    return a {op} b"
        el = W.int_pairs(code, "f", ["(1, 2)", "(3, 3)"])
        got = {m.split(op + " ")[1] for o, m in edits(code, el) if o == "threshold_shift"}
        assert got == set(want), (op, got)
    code = "def f(a, b):\n    return a > b"
    assert not W.int_pairs(code, "f", ["(1.5, 2)"]) and not W.int_pairs(code, "f", ["(True, 0)"])
    assert not W.int_pairs(code, "f", ["(1, 2)", "('a', 'b')"])                  # int on EVERY evaluation
    for skipped in ("a > 3", "-1 < a", "a > b - 1", "a in b", "a is b"):
        assert not W.threshold_pairs(f"def f(a, b):\n    return {skipped}"), skipped
    chain = "def f(a, b, c):\n    return a < b <= c"                           # short circuit: c never read
    assert len(W.int_pairs(chain, "f", ["(5, 1, 2)"])) == 1
    low = "def f(a, b, c):\n    return a > b | c"
    assert ("threshold_shift", "def f(a, b, c):\n    return a > (b | c) + 1") in edits(low, W.int_pairs(low, "f", ["(1,2,3)"]))


def test_constant_and_string_operators():
    code = "def f(x):\n    if x > 0.5:\n        return 'a', \"Yes\", 2.0 ** x, f'{x}ab', ' ', ''\n    return 'z'"
    got = edits(code)
    new = {o: sorted(m for p, m in got if p == o) for o in W.NEW_OPS}
    text = "\n".join(m for _, m in got)
    assert any("x > 0.6:" in m for m in new["float_constant"]) and any("x > 0.4:" in m for m in new["float_constant"])
    assert "3.0 ** x" in text and "1.0 ** x" in text
    assert any("'b', \"Yes\"" in m for m in new["char_shift"]) and any("return 'y'" in m for m in new["char_shift"])
    assert len(new["char_shift"]) == 2                      # 'a' -> 'b' (no predecessor), 'z' -> 'y' (no successor)
    assert len(new["string_trim"]) == 2 and any('"es"' in m for m in new["string_trim"]) and any(
        '"Ye"' in m for m in new["string_trim"])
    assert all("f'{x}ab'" in m for _, m in got)
    neg = "def f(x):\n    return 0.0 ** x"
    assert any("(-1.0) ** x" in m for _, m in edits(neg))


def test_guard_operators():
    code = "def f(n):\n    if n:\n        return 1\n    elif n > 1:\n        return 2\n    if n < 0:\n        n = 1\n    return 0"
    got = {(o, m) for o, m in edits(code) if o.startswith("guard")}
    assert got == set(), "an if with an elif has an else: not a guard; a body not ending in a jump is not one either"
    code = "def f(n):\n    if n:\n        return 1\n    return 0"
    got = dict(edits(code))
    assert "if False:" in got["guard_false"] and "if True:" in got["guard_true"]
    c = next(c for c in W.all_candidates(code, set()) if c[0] == "guard_false")
    assert V.site_line(code, c) == 3                                    # coverage is read on the guard's body
    assert "guard_false" in V.BOUNDARY_OPS and "threshold_shift" in V.BOUNDARY_OPS
    assert "guard_true" not in V.BOUNDARY_OPS and "float_constant" not in V.BOUNDARY_OPS


def test_dedup_counts_a_source_once():
    code = "def f(a):\n    b = a\n    return b"
    texts = [E.apply(code, c) for c in W.all_candidates(code, set())]
    assert len(texts) == len(set(texts))


def test_domain_rules():
    dom = lambda seeds, prompt="": W.Domain([ast.literal_eval(s) for s in seeds], prompt)
    d = dom(["([1, 3, 5], 3)", "([2, 4, 6, 8], 4)", "([1, 2, 9], 3)"])
    v = lambda x, d=d: d.violations(x)
    assert not v(([2, 7, 9, 9], 4))
    assert v(([2, 7], 2, 1)) == {"D1"} and v(("ab", 2)) == {"D2"} and "D3" in v(([-1, 2], 2))
    assert "D3" in v(([0, 2], 2)) and v(([], 0)) >= {"D4"} and v(([1, 2, 3], 5)) == {"D6"}
    assert v(([3, 2, 1], 3)) == {"D7"} and "D9" in v(([1, 2, 99], 3))
    s = dom(["('0101',)", "('1100',)"])
    assert not s.violations(("10",)) and s.violations(("12",)) == {"D5"}
    s = dom(["('abc d',)", "('xy z',)"])
    assert not s.violations(("qq q",)) and s.violations(("Q",)) == {"D5"} and s.violations(("a.",)) == {"D5"}
    m = dom(["([[1, 2], [3, 4]],)", "([[5, 6, 7], [8, 9, 1], [2, 3, 4]],)"])
    assert not m.violations(([[1]],)) and m.violations(([[1, 2], [3]],)) == {"D8"}
    assert m.violations(([[1, 2, 3], [4, 5, 6]],)) == {"D8"}                    # square stays square
    pairs = dom(["([(1, 2), (3, 4)],)", "([(5, 1)],)"])
    assert pairs.violations(([(1, 2, 3)],)) == {"D8"}
    rec = dom(["([('a', 1), ('b', 2)],)"])
    assert not rec.violations(([("a", 2)],)) and rec.violations(([(2, "a")],)) == {"D2"}
    num = dom(["(1.5,)", "(2.5,)"])
    assert not num.violations((2,))
    p = dom(["([1, 2], 1)"], "Search a sorted array of distinct numbers.")
    assert p.violations(([2, 2], 1)) >= {"prompt:distinct"}
    assert dom(["([3, 1],)"], "a sorted array").prompt_rules == []       # a seed violates it: dropped


def test_seeds_are_in_their_own_domain():
    used, _, n, held = W.used_tasks()
    fresh = W.fresh_tasks()[0]
    for t in used + fresh:
        seeds = [ast.literal_eval(s) for s in t["seeds"]]
        d = W.Domain(seeds, t["prompt"])
        assert not any(d.violations(s) for s in seeds), t["task_id"]
    assert n == 163 + 376 and held == n // 3
    want = sorted([(t["source"], t["task_id"]) for t in used if t["heldout"]], key=str)
    assert want == sorted([(t["source"], t["task_id"]) for t in W.used_tasks()[0] if t["heldout"]], key=str)


def test_empty_zero_rule():
    b = lambda sha, deg, f: dict(operator="wrong_constant", sha=sha, tie_sha=sha, fail_frac=f, coverage=1.0,
                                 fails_only_on_empty_or_zero=deg)
    bugs = [b("x", True, 0.01), b("y", False, 0.05)]
    assert W.picks(W.keep(bugs))["boundary_only"]["sha"] == "y"               # re-picked after removal
    c = W.counts([bugs, [b("z", True, 0.01)]])
    assert c["tasks_before_empty_zero"] == 2 and c["tasks_after_empty_zero"] == 1
    assert M.degenerate("([], 3)") and M.degenerate("(0,)") and not M.degenerate("(False, [0])")


def test_funnel_runs_in_sandbox_and_is_deterministic():
    t = next(t for t in W.fresh_tasks()[0] if t["task_id"] == 327)
    toks = {m: L.load_tokenizer(m) for m in L.MODELS}
    orig = V.run, V.pick, E.candidates
    with ThreadPoolExecutor(5) as pool:
        a, b = (json.dumps(W.do_task(t, toks, pool), sort_keys=True) for _ in range(2))
    assert a == b and (V.run, V.pick, E.candidates) == orig
    r = json.loads(a)
    assert r["status"] == "ok" and r["subtle"]
    dom = W.Domain([ast.literal_eval(s) for s in t["seeds"]], t["prompt"])
    assert all(not dom.violations(ast.literal_eval(x)) for x, _ in r["inputs"])
    assert all(x["blind_input"] in [i for i, _ in r["inputs"]] for x in r["subtle"])
    real, calls = SB.run_child, []

    def refuse(program, payload, **k):
        calls.append(1)
        return "", True

    SB.run_child = refuse
    try:
        assert W.do_task(t, toks, None)["status"] == "validation_killed" and calls
    finally:
        SB.run_child = real


def test_outputs():
    if not os.path.exists(W.FUNNEL_OUT):
        print("  (outputs not built yet)")
        return
    f = json.load(open(W.FUNNEL_OUT))
    # the blind key was moved, byte-identical (sha a0205bf6), from W.KEY_OUT to private storage after the build
    key_path = W.KEY_OUT if os.path.exists(W.KEY_OUT) else os.path.join(ROOT, "papers", "derived",
                                                                      os.path.basename(W.KEY_OUT))
    for p in (W.FRESH_OUT, W.USED_OUT, W.SHEET_OUT, key_path):
        assert f["shas"][os.path.basename(p)] == L.sha_file(p), p
    assert f["shas"]["bank_v5_v2.py"] == L.sha_file(W.__file__)
    fresh, used = W.read_gz(W.FRESH_OUT)["tasks"], W.read_gz(W.USED_OUT)["tasks"]
    assert f["fresh"]["final_confirm_n"] == sum(bool(W.keep(r.get("subtle", []))) for r in fresh)
    assert f["fresh"]["configs"]["old_inputs_old_operators"]["tasks_before_empty_zero"] == 131
    assert f["fresh"]["configs"]["old_inputs_old_operators"]["tasks_after_empty_zero"] == 120
    c = f["used"]["counts"]
    for k in ("assessed", "tasks_after_empty_zero"):
        assert c["all"][k] == c["calibration"][k] + c["heldout"][k]
    for r in fresh + used:
        if "inputs" in r and "subtle" in r:
            dom = W.Domain([ast.literal_eval(s) for s in r["seeds"]], r["prompt"])
            assert all(not dom.violations(ast.literal_eval(x)) for x, _ in r["inputs"]), r["task_id"]
    sheet, key = open(W.SHEET_OUT).read(), json.load(open(key_path))["items"]
    assert len(key) == 36 and sum(k["kind"] == "control" for k in key) == 6 and sheet.count("## Item ") == 36
    by = {r["task_id"]: r for r in fresh}
    blocks = sheet.split("## Item ")[1:]
    for k, blk in zip(key, blocks):
        r = by[k["task_id"]]
        assert r["prompt"] in blk and W.call_text(r["entry_point"], k["input"]) in blk
        v = W.Domain([ast.literal_eval(s) for s in r["seeds"]], r["prompt"]).violations(ast.literal_eval(k["input"]))
        assert v == ({k["violated_rule"]} if k["kind"] == "control" else set()), (k["item"], v)
    for word in ("control", "planted", "bug", "mutant", "operator", "boundary_only", "rare_", "task_id"):
        assert word not in sheet.split("## Item ")[0].lower()
    for bug_op in W.ALL_OPS:
        assert bug_op not in sheet
    assert not re.search(r"\b[0-9a-f]{64}\b", sheet)


if __name__ == "__main__":
    only = sys.argv[1:]
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (not only or name in only):
            fn()
            print("ok", name, flush=True)
