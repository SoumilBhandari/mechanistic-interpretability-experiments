"""Bank v5 fresh MBPP pool (src/bank_v5_mbpp.py). CPU only: a few cached tasks in the sandbox, tokenizers from the
cache; no weights. Run: nice -n 15 .venv/bin/python -B tests/test_bank_v5_mbpp.py"""
import ast, json, os, subprocess, sys, warnings
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", category=SyntaxWarning)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import b8p0_lib as L
import b8p0_sandbox as SB
import bank_v5_dryrun as V
import bank_v5_mbpp as M

TOKS = {m: L.load_tokenizer(m) for m in L.MODELS}
ROWS = M.load_full()[0]
PLUS = {r["task_id"] for r in L.load_mbpp(raw=True)}
FRESH = M.fresh_rows(ROWS, PLUS)
TASK_IDS = (671, 327, 334)          # small candidate sets; all three carried a subtle bug in the smoke run


def row(tid):
    return next(r for r in FRESH if r["task_id"] == tid)


def test_pool_by_id():
    assert len(ROWS) == 974 and len(PLUS) == 378 and len(FRESH) == 596
    assert not {r["task_id"] for r in FRESH} & PLUS


def test_clean_code():
    src = 'def f(a):\r\n    """Doc: f(1) == 1"""\r\n    return a\r\nprint(f(1))\r\n'
    assert M.clean_code(src) == "def f(a):\n    return a"
    assert M.entry_point(M.clean_code(src), "assert f(1) == 1") == "f"


def test_generator_is_seeded_and_keeps_the_domain():
    seeds = ["([1, 3, 5, 9], 4, 3)", "([2, 4, 6], 3, 6)", "([1, 2, 8, 9, 11], 5, 2)"]
    a = M.proposals(7, seeds, 200)
    assert a == M.proposals(7, seeds, 200) and a != M.proposals(8, seeds, 200) and a[:3] == seeds and len(a) == 200
    for s in a:
        xs, n, k = ast.literal_eval(s)
        assert type(xs) is list and n == len(xs) and xs == sorted(xs) and all(x >= 0 for x in xs) and k >= 0, s
    # same proposals under another str-hash order
    code = (f"import sys; sys.path.insert(0, {os.path.join(ROOT, 'src')!r}); import bank_v5_mbpp as M; "
            "print(M.proposals(7, [\"({'a', 'bb', 'c'}, 'xyz')\", \"({'d', 'e'}, 'ab')\"], 50))")
    out = {subprocess.run([sys.executable, "-B", "-c", code], env=dict(os.environ, PYTHONHASHSEED=h),
                          capture_output=True, text=True, check=True).stdout for h in ("1", "2", "3")}
    assert len(out) == 1, "proposals depend on the str-hash order"


def test_generator_keeps_tables_rectangular():
    # two asserts with matrices of different widths
    seeds = ["([[1, 2, 3], [4, 5, 6]], 2)", "([[1, 2, 3, 4], [5, 6, 7, 8]], 2)"]
    for s in M.proposals(3, seeds, 300):
        assert len({len(row) for row in ast.literal_eval(s)[0]}) <= 1, s


def test_validation_keeps_only_terminating_inputs():
    code = "def f(n):\n    if n > 50:\n        while True:\n            pass\n    return 10 // n"
    st, kept, why, n_seed = M.make_inputs(1, code, "f", ["(5,)", "(40,)", "(2,)"])
    assert st == "ok" and n_seed == 3 and why.get("Over") and why.get("ZeroDivisionError"), why
    assert all(0 < ast.literal_eval(a)[0] <= 50 and ast.literal_eval(o) == 10 // ast.literal_eval(a)[0] for a, o in kept)


def test_dataset_code_runs_only_in_the_sandbox():
    real, calls = SB.run_child, []

    def refuse(program, payload, **k):
        calls.append(payload["code"])
        return "", True                                 # as if killed: nothing may run anywhere else

    SB.run_child = refuse
    try:
        rec = M.do_task(row(327), TOKS, None)
    finally:
        SB.run_child = real
    assert calls and rec["status"] == "reference_does_not_load" and "versions" not in rec
    # inside the sandbox, $HOME is unreadable
    probe = f"def f(n):\n    open({os.path.abspath(__file__)!r}).read()\n    return n"
    status, _ = M.seed_args(dict(test_list=["assert f(1) == 1"], test_setup_code=""), probe, "f")
    assert status == "reference_fails_asserts"
    src = open(M.__file__).read()
    parent = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and
              getattr(n.func, "id", None) in ("exec", "eval")]
    assert not parent, "exec / eval in the parent module (child programs are strings)"


def test_task_funnel_is_deterministic_and_consistent():
    orig_run, orig_pick = V.run, V.pick
    with ThreadPoolExecutor(M.WORKERS) as pool:
        for tid in TASK_IDS:
            a, b = (json.dumps(M.do_task(row(tid), TOKS, pool), sort_keys=True) for _ in range(2))
            assert a == b, tid
            r = json.loads(a)
            assert r["status"] == "ok" and r["n_inputs"] == len(r["inputs"]) <= M.N_INPUTS and r["versions"], tid
            for bug in r["accepted"]:
                assert bug["token_delta"] <= V.MAX_DELTA and bug["fail_frac"] > 0
            s = M.summarise([r])
            f = [s["funnel_total"][k] for k in M.STAGES]
            assert f == sorted(f, reverse=True) and s["tasks_with_any_subtle"] == 1
    assert V.run is orig_run and V.pick is orig_pick


def test_disjointness():
    sig = lambda c, n: M.ast_signature(c, n)
    a = sig("def area(l, b):\n    out = l * b\n    return out", "area")
    b = sig("def rect(x, y):\n    '''doc'''\n    r = x * y\n    return r", "rect")
    c = sig("def rect(x, y):\n    r = x + y\n    return r", "rect")
    assert a[0] == b[0] and a[0] != c[0]
    fresh = [dict(task_id=1, text="Write a function to find the area of a rectangle."),
             dict(task_id=2, text="Write a python function to find the area of the rectangle"),
             dict(task_id=3, text="Write a function to reverse words in a sentence."),
             dict(task_id=4, text="Something else entirely about prime gaps.")]
    sets = {"mbppplus": [(9, ["Write a function to reverse the words in a sentence."], None)],
            "humanevalplus": [("HumanEval/0", ["unrelated spec"], a)]}
    ex, _ = M.disjointness(fresh, {4: b}, sets)
    assert set(ex) == {2, 3, 4}, ex
    assert ex[2] == {"fresh_earlier": ["prompt_overlap"]} and ex[3]["mbppplus"] and ex[4] == {
        "humanevalplus": ["ast_exact"]}, ex


def test_written_pool():
    if not os.path.exists(M.POOL_OUT):
        print("  (pool not built yet)")
        return
    d, f = json.load(open(M.POOL_OUT)), json.load(open(M.FUNNEL_OUT))
    assert d["tasks_sha256"] == L.sha_text(json.dumps(d["tasks"], sort_keys=True)) == f["shas"]["tasks_sha256"]
    assert f["shas"]["mbpp_pool.json"] == L.sha_file(M.POOL_OUT)
    assert f["shas"]["bank_v5_mbpp.py"] == L.sha_file(M.__file__)
    ids = [t["task_id"] for t in d["tasks"]]
    assert len(ids) == len(set(ids)) == f["pool"]["after_disjointness"] and not set(ids) & PLUS
    assert not {str(i) for i in ids} & set(f["pool"]["excluded"])
    for t in d["tasks"]:
        if "code_ref" in t:
            assert ">>>" not in t["code_ref"] and "assert " not in t["prompt"]
        for b in t.get("subtle_candidates", []):
            assert b["classes"] and b["token_delta"] <= V.MAX_DELTA and b["fail_frac"] > 0
    n = sum(bool(t.get("versions")) for t in d["tasks"])
    assert n == f["summary"]["tasks_with_any_subtle"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
