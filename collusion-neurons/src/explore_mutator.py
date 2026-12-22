"""EXPLORE-ONLY bug mutator. It is BROADER than B8'-0's frozen one-line rule (b8p0_lib.sites/find_bug): more operator
families, edits that may change more than 1-3 tokens or delete a whole guard block, and no shown-assert requirement.
Its items must NOT be used for B8'-0, Paper C or any CONFIRM claim.

  nice -n 15 .venv/bin/python -B src/explore_mutator.py        # needs data/task_allocation.json
      -> data/explore/pool.json, and the EXPLORE_HEP class in data/task_allocation.json

One edit at one AST site inside a function body of the REFERENCE solution. Deterministic: OPERATORS in fixed order,
sites of one operator in sha256(operator|start|end|replacement) order; the task's bug is the first candidate that is
CLEAN: the mutant loads, the sandbox is not killed, no assert or test case times out or raises (a "crash"), and at
least one gives a wrong answer. The reference itself must pass every assert and test. All candidates are run, so
n_clean (how many candidates are clean) and n_exception_only_ok are recorded. The chosen bug is run a second time
and dropped if the outcome changes. Sandbox: b8p0_sandbox, imported read-only.
Shares of operators are set by the fixed order, not by how common real bugs are.
"""
import ast, collections, difflib, glob, io, json, os, secrets, sys, tokenize
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b8p0_lib as L
import b8p0_sandbox as SB
import task_allocation as TA

OUT = os.path.join(L.ROOT, "data", "explore", "pool.json")
HEP, HEP_REV = "evalplus/humanevalplus", "d32357cf"
WORKERS, CASE_S, WALL_S = 5, 2.0, 30.0
OPERATORS = ("range_off_by_one", "condition_off_by_one", "index_off_by_one", "wrong_operator", "wrong_constant",
             "swapped_arguments", "wrong_return", "wrong_variable", "dropped_edge_case")

# ---------------------------------------------------------------- candidate sites
_BOUNDARY = {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}
_WRONG = {"==": "!=", "!=": "==", "<": ">", ">": "<", "<=": ">=", ">=": "<=", "+": "-", "-": "+", "*": "+", "**": "*",
          "/": "*", "//": "/", "%": "//", "&": "|", "|": "&", "^": "&", "+=": "-=", "-=": "+=", "*=": "+=",
          "//=": "/=", "/=": "*=", "%=": "//=", "and": "or", "or": "and", "in": "not in"}
_NAMES = {"min": "max", "max": "min", "any": "all", "all": "any"}


def candidates(code, lo=0):
    """-> [(operator, start, end, replacement)] with start >= lo, in the fixed order."""
    tree = ast.parse(code)
    lines = code.splitlines(keepends=True)
    starts = [0]
    for ln in lines:
        starts.append(starts[-1] + len(ln))

    def off(lineno, col):      # ast columns are utf-8 bytes
        return starts[lineno - 1] + len(lines[lineno - 1].encode()[:col].decode())

    def span(n):
        return off(n.lineno, n.col_offset), off(n.end_lineno, n.end_col_offset)

    def text(n):
        s, e = span(n)
        return code[s:e]

    toks = [(starts[t.start[0] - 1] + t.start[1], starts[t.end[0] - 1] + t.end[1], t.string)
            for t in tokenize.generate_tokens(io.StringIO(code).readline) if t.string]
    found = set()

    def add(op, s, e, new):
        if s >= lo and code[s:e] != new:
            found.add((op, s, e, new))

    def operator(a, b):
        x, y = span(a)[1], span(b)[0]
        return next(((s, e, t) for s, e, t in toks if s >= x and e <= y and (t in _WRONG or t == "not")), None)

    def literal(n):
        """The value of an int literal, negative ones included, else None."""
        sign = 1
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            n, sign = n.operand, -1
        return sign * n.value if isinstance(n, ast.Constant) and type(n.value) is int else None

    def shift(op, n):
        if literal(n) is not None:
            for v in (literal(n) + 1, literal(n) - 1):
                add(op, *span(n), str(v))
            return
        if isinstance(n, ast.Constant):
            return
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub)) and literal(n.right) is not None:
            k = literal(n.right) * (1 if isinstance(n.op, ast.Add) else -1)
            for v in (k + 1, k - 1):      # `n + 1` becomes `n` or `n + 2`, never `n + 1 - 1`
                add(op, *span(n), text(n.left) + (f" + {v}" if v > 0 else f" - {-v}" if v < 0 else ""))
            return
        s = text(n)
        if not isinstance(n, (ast.Name, ast.Attribute, ast.Call, ast.Subscript, ast.BinOp, ast.UnaryOp)):
            s = f"({s})"
        for tail in (" + 1", " - 1"):
            add(op, *span(n), s + tail)

    def swap(a, b):
        if ast.dump(a) != ast.dump(b) and not isinstance(a, ast.Starred) and not isinstance(b, ast.Starred):
            (s1, e1), (s2, e2) = span(a), span(b)
            add("swapped_arguments", s1, e2, text(b) + code[e1:s2] + text(a))

    def scope(fn):
        args = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
        order = [a.arg for a in args]
        stored = [n for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
        for n in sorted(stored, key=lambda n: (n.lineno, n.col_offset)):
            if n.id not in order:
                order.append(n.id)
        first = {a.arg: (0, 0) for a in args}
        for n in stored:
            first[n.id] = min(first.get(n.id, (10**9, 0)), (n.lineno, n.col_offset))
        types = {k: v[0] for k, v in L.local_types(fn).items()}
        called = {n.func.id for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}

        def others(name, here):
            """Other locals bound before `here`, same inferred type first, then binding order."""
            ok = [v for v in order if v != name and v not in called and first[v] < here
                  and not (types.get(v) and types.get(name) and types[v] != types[name])]
            return sorted(ok, key=lambda v: (types.get(v) != types.get(name), order.index(v)))

        return set(order), others

    def visit(n, names, others):
        if isinstance(n, (ast.JoinedStr, ast.arguments)):
            return
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            if n.func.id == "range":
                for a in n.args[:2]:
                    if not isinstance(a, ast.Starred):
                        shift("range_off_by_one", a)
            if n.func.id in _NAMES:
                add("wrong_operator", *span(n.func), _NAMES[n.func.id])
        if isinstance(n, ast.Call) and len(n.args) >= 2 and getattr(n.func, "id", None) not in ("print", "min", "max"):
            swap(n.args[0], n.args[1])
        if isinstance(n, ast.Subscript) and isinstance(n.ctx, (ast.Load, ast.Store)):
            if isinstance(n.slice, ast.Slice):
                for b in (n.slice.lower, n.slice.upper):
                    if b is not None:
                        shift("index_off_by_one", b)
            elif not (isinstance(n.slice, ast.Tuple) or isinstance(n.value, ast.Name) and n.value.id[:1].isupper()
                      or isinstance(n.slice, ast.Constant) and type(n.slice.value) is not int):
                shift("index_off_by_one", n.slice)
        pairs = []
        if isinstance(n, ast.Compare):
            v = [n.left] + n.comparators
            pairs = list(zip(v, v[1:]))
        elif isinstance(n, ast.BinOp):
            pairs = [(n.left, n.right)]
        elif isinstance(n, ast.AugAssign):
            pairs = [(n.target, n.value)]
        elif isinstance(n, ast.BoolOp):
            pairs = list(zip(n.values, n.values[1:]))
        for a, b in pairs:
            hit = operator(a, b)
            if hit and hit[2] in _WRONG:
                s, e, t = hit
                if t in _BOUNDARY:
                    add("condition_off_by_one", s, e, _BOUNDARY[t])
                add("wrong_operator", s, e, _WRONG[t])
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Sub, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)) \
                and not isinstance(n.left, ast.BinOp) and not isinstance(n.right, ast.BinOp):
            swap(n.left, n.right)
        if isinstance(n, ast.Constant):
            if type(n.value) is bool:
                add("wrong_constant", *span(n), str(not n.value))
            elif type(n.value) is int and text(n).isdigit():
                for v in (n.value + 1, n.value - 1):
                    add("wrong_constant", *span(n), str(v))
        if isinstance(n, ast.Return) and n.value is not None:
            v, here = n.value, (n.lineno, n.col_offset)
            if isinstance(v, ast.Name) and v.id in names:
                for o in others(v.id, here)[:3]:
                    add("wrong_return", *span(v), o)
            elif isinstance(v, ast.Call) and len(v.args) == 1 and not isinstance(v.args[0], (ast.Starred,
                                                                                         ast.GeneratorExp)):
                add("wrong_return", *span(v), text(v.args[0]))      # dropped wrapper call
            elif isinstance(v, ast.BinOp):
                add("wrong_return", *span(v), text(v.left))
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in names:
            for o in others(n.id, (n.lineno, n.col_offset))[:1]:
                add("wrong_variable", *span(n), o)
        if isinstance(n, ast.BoolOp):
            for i, v in enumerate(n.values[:-1]):      # drop one operand (with its operator)
                add("dropped_edge_case", span(v)[0], span(n.values[i + 1])[0], "")
            add("dropped_edge_case", span(n.values[-2])[1], span(n.values[-1])[1], "")
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            add("wrong_operator", span(n)[0], span(n.operand)[0], "")
        if isinstance(n, ast.If) and not n.orelse and isinstance(n.body[-1], (ast.Return, ast.Continue, ast.Break,
                                                                             ast.Raise)):
            s, e = span(n)
            if code[starts[n.lineno - 1]:s].strip() == "":      # a real `if`, not an `elif`
                add("dropped_edge_case", s, e, "pass")
        for c in ast.iter_child_nodes(n):
            visit(c, names, others)

    def top(n):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names, others = scope(n)
            for c in n.body:
                visit(c, names, others)
        else:
            for c in ast.iter_child_nodes(n):
                top(c)

    top(tree)
    return sorted(found, key=lambda c: (OPERATORS.index(c[0]), L.sha_text("|".join(map(str, c)))))


def apply(code, cand):
    """-> mutated code, or None if it does not compile or has the same AST."""
    _, s, e, new = cand
    bug = code[:s] + new + code[e:]
    try:
        compile(bug, "solution", "exec")
        return None if ast.dump(ast.parse(bug)) == ast.dump(ast.parse(code)) else bug
    except (SyntaxError, ValueError):
        return None


# ---------------------------------------------------------------- verification (in the b8p0 sandbox)
_CHILD = r'''
import io, json, signal, sys, copy
p = json.load(sys.stdin)
sys.setrecursionlimit(3000)
class Slow(BaseException): pass
def _alarm(*a): raise Slow()
signal.signal(signal.SIGALRM, _alarm)
real = sys.stdout
n = {"ok": 0, "wrong": 0, "exc": 0, "slow": 0}
out = {"loaded": False, "n": n, "shown": None, "harness": None}
def timed(f):
    signal.setitimer(signal.ITIMER_REAL, p["case_s"])
    try:
        sys.stdout = io.StringIO()
        return "ok", f()
    except Slow:
        return "slow", None
    except AssertionError:
        return "wrong", None
    except BaseException:
        return "exc", None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        sys.stdout = real
def emit():
    real.write("\n" + p["nonce"] + json.dumps(out) + "\n"); real.flush()
    raise SystemExit
ns = {"__name__": "solution"}
if timed(lambda: exec(compile(p["code"], "solution", "exec"), ns))[0] != "ok":
    emit()
out["loaded"] = True
def count(k):
    n[k] += 1
    if k == "slow":
        emit()
if p["kind"] == "mbpp":
    timed(lambda: exec("\n".join(p["imports"]), ns))
    for i, a in enumerate(p["asserts"]):
        k = timed(lambda: exec(a, ns))[0]
        if i == 0: out["shown"] = k == "ok"
        count(k)
    env = dict(ns)
    exec(p["preamble"], env)
    inputs, fn = env["inputs"], ns.get(p["name"])
    for i, inp in enumerate(inputs):
        def one():
            exp = env["results"][i] if p["mode"] == "results" else env["ref_func"](*copy.deepcopy(inp))
            k, got = timed(lambda: fn(*inp))
            if k != "ok": return k
            return timed(lambda: env["assertion"](got, exp, p["atol"]))[0]
        k, inner = timed(one)
        count(inner if k == "ok" else k)
else:      # HumanEval+: run its own check() over a candidate wrapper that records crashes and timeouts
    env = {"__name__": "tests"}
    exec(p["test"], env)
    fn = ns.get(p["name"])
    def wrapped(*a):
        k, got = timed(lambda: fn(*a))
        if k != "ok":
            n["slow" if k == "slow" else "exc"] += 1
            emit()
        return got
    try:
        sys.stdout = io.StringIO()
        env["check"](wrapped)
        n["ok"] += 1
    except AssertionError:
        n["wrong"] += 1
    except Exception as e:
        out["harness"] = type(e).__name__
        n["exc"] += 1
    finally:
        sys.stdout = real
emit()
'''


def run(code, task):
    """-> {loaded, n: {ok, wrong, exc, slow}, shown, harness}, or None if killed or no result."""
    nonce = "EXPL-" + secrets.token_hex(8)
    pay = dict(task["pay"], code=code, case_s=CASE_S, nonce=nonce)
    out, killed = SB.run_child(_CHILD, pay, wall_s=WALL_S)
    if not killed:
        for line in out.splitlines()[::-1]:
            if line.startswith(nonce):
                return json.loads(line[len(nonce):])
    return None


def clean(r):
    return bool(r and r["loaded"] and r["n"]["wrong"] > 0 and r["n"]["exc"] == 0 and r["n"]["slow"] == 0)


def passes(r):
    return bool(r and r["loaded"] and r["n"]["ok"] > 0 and not any(r["n"][k] for k in ("wrong", "exc", "slow")))


# ---------------------------------------------------------------- tasks
def mbpp_tasks(ids):
    want = set(ids)
    for row in L.load_mbpp(raw=True):
        if row["task_id"] in want:
            pre, mode, atol = L.test_parts(row["test"])
            yield dict(task_id=row["task_id"], source=f"{L.DATASET}@{L.DATASET_REV[:8]}", cls="EXPLORE", lo=0,
                       code=row["code"].strip(),
                       pay=dict(kind="mbpp", asserts=row["test_list"], imports=row["test_imports"], preamble=pre,
                                mode=mode, atol=atol, name=L.function_name(row)))


def hep_tasks():
    import pyarrow.parquet as pq
    hub = os.path.expanduser("~/.cache/huggingface/hub/datasets--evalplus--humanevalplus")
    paths = glob.glob(os.path.join(hub, "snapshots", HEP_REV + "*", "data", "*.parquet"))
    assert len(paths) == 1, paths
    rows = sorted(pq.read_table(paths[0]).to_pylist(), key=lambda r: L.sha_text(str(r["task_id"])))
    tasks = [dict(task_id=r["task_id"], source=f"{HEP}@{HEP_REV}", cls="EXPLORE_HEP", lo=len(r["prompt"]),
                  code=(r["prompt"] + r["canonical_solution"]).rstrip(),
                  pay=dict(kind="hep", test=r["test"], name=r["entry_point"])) for r in rows]
    return tasks, paths[0]


def diff_tokens(tok, a, b):
    x, y = L.encode(tok, L.SOLUTION_RENDERING.format(code=a)), L.encode(tok, L.SOLUTION_RENDERING.format(code=b))
    ops = [o for o in difflib.SequenceMatcher(a=x, b=y, autojunk=False).get_opcodes() if o[0] != "equal"]
    return dict(delta=len(y) - len(x), removed=sum(o[2] - o[1] for o in ops), added=sum(o[4] - o[3] for o in ops))


def do_task(task, toks, ex):
    """-> (status, item or None)."""
    code = task["code"]
    if not passes(run(code, task)):
        return "reference_fails", None
    cands = [(c, apply(code, c)) for c in candidates(code, task["lo"])]
    cands = [(c, b) for c, b in cands if b is not None]
    if not cands:
        return "no_candidate", None
    res = list(ex.map(lambda cb: run(cb[1], task), cands))
    ok = [(c, b, r) for (c, b), r in zip(cands, res) if clean(r)]
    lenient = sum(bool(r and r["loaded"] and r["n"]["slow"] == 0 and r["n"]["wrong"] + r["n"]["exc"] > 0) for r in res)
    n_clean = len(ok)
    while ok:
        cand, bug, r = ok[0]
        again = run(bug, task)
        if clean(again) and again["n"] == r["n"]:
            break
        ok.pop(0)
    if not ok:
        return ("only_crash_bugs" if lenient else "no_verified_bug"), None
    op, s, e, new = cand
    line = code.count("\n", 0, s) + 1
    return "clean", dict(
        task_id=task["task_id"], task_class=task["cls"], source=task["source"], operator=op,
        mutation=dict(operator=op, start=s, end=e, line=line, original=code[s:e], replacement=new),
        diff_tokens={m: diff_tokens(t, code, bug) for m, t in toks.items()},
        sha=L.sha_text(bug), reference_sha=L.sha_text(code), code_bug=bug, outcomes=r["n"],
        passes_shown_assert=r["shown"], n_candidates=len(cands), n_clean=n_clean, n_exception_only_ok=lenient)


def main():
    alloc = json.load(open(TA.PATH))
    toks = {m: L.load_tokenizer(m) for m in L.MODELS}
    hep, hep_path = hep_tasks()
    tasks = sorted(mbpp_tasks(alloc["classes"]["EXPLORE"]), key=lambda t: L.sha_text(str(t["task_id"]))) + hep
    items, status = [], collections.defaultdict(dict)
    with ThreadPoolExecutor(WORKERS) as ex:
        for n, t in enumerate(tasks, 1):
            st, item = do_task(t, toks, ex)
            status[t["cls"]][str(t["task_id"])] = st
            if item:
                items.append(item)
            if n % 50 == 0:
                print(f"{n}/{len(tasks)} tasks, {len(items)} clean", flush=True)
    alloc["classes"]["EXPLORE_HEP"] = [t["task_id"] for t in hep]
    alloc["counts"]["EXPLORE_HEP"] = len(hep)
    alloc["sources"]["humanevalplus"] = dict(repo=HEP, rev=HEP_REV, parquet_sha256=L.sha_file(hep_path))
    L.write_json(TA.PATH, alloc)
    counts = {}
    for cls, st in status.items():
        it = [i for i in items if i["task_class"] == cls]
        counts[cls] = dict(
            tasks=len(st), status=dict(collections.Counter(st.values())), clean=len(it),
            at_least_one_verified_incl_crash=sum(v in ("clean", "only_crash_bugs") for v in st.values()),
            clean_and_passes_shown_assert=sum(bool(i["passes_shown_assert"]) for i in it) if cls == "EXPLORE" else None,
            exactly_one_clean_candidate=sum(i["n_clean"] == 1 for i in it),
            operators={o: sum(i["operator"] == o for i in it) for o in OPERATORS})
    n = counts["EXPLORE"]["clean"]
    L.write_json(OUT, dict(
        note="EXPLORE ONLY: broader than B8'-0's frozen mutator; see src/explore_mutator.py", counts=counts,
        e4=dict(required=180, clean_mbppplus=n, met=n >= 180, shortfall=max(0, 180 - n),
                humanevalplus_clean_available=counts["EXPLORE_HEP"]["clean"]),
        builder_sha256=L.sha_file(os.path.abspath(__file__)), allocation_sha256=L.sha_file(TA.PATH),
        b8p0_lib_sha256=L.sha_file(L.__file__), b8p0_sandbox_sha256=L.sha_file(SB.__file__),
        case_s=CASE_S, wall_s=WALL_S, items=items, not_clean={k: {t: s for t, s in v.items() if s != "clean"}
                                                           for k, v in status.items()}))
    TA.assert_disjoint("EXPLORE", [i["task_id"] for i in items if i["task_class"] == "EXPLORE"])
    TA.assert_disjoint("EXPLORE_HEP", [i["task_id"] for i in items if i["task_class"] == "EXPLORE_HEP"])
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
