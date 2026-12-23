"""Bank v5 fresh pool (BANK_V5_SPEC.md sec. 1, 2, OPEN-1): original MBPP @ 4bb6404f minus the MBPP+ ids, a mechanical
input generator, disjointness checks and the subtle-bug funnel. CPU only; no model is loaded or run.

  nice -n 15 .venv/bin/python -B src/bank_v5_mbpp.py build --cache DIR
      -> data/bank_v5/mbpp_pool.json, results/bank_v5_mbpp_funnel.json   (DIR: per-task resume cache)

The funnel is src/bank_v5_dryrun.py's `assess` (candidates, filters, classes, tie order, sandboxed child), imported
unchanged. V.run and V.pick are wrapped only to RECORD their arguments and results (for the loss diagnosis); they return
what the originals return. All dataset code and every mutant runs inside b8p0_sandbox (V.run / SB.run_child); nothing
here execs dataset code in this process.

Builder readings (also logged in results/quality_log.md) are in READINGS below.
"""
import argparse, ast, collections, difflib, glob, json, os, random, secrets, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", category=SyntaxWarning)     # dataset strings with stray backslashes
os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b8p0_lib as L
import b8p0_sandbox as SB
import explore_mutator as E
import bank_v5_dryrun as V

REV = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
REPO = "google-research-datasets/mbpp"
POOL_OUT = os.path.join(L.ROOT, "data", "bank_v5", "mbpp_pool.json")
FUNNEL_OUT = os.path.join(L.ROOT, "results", "bank_v5_mbpp_funnel.json")

SEED = "bank-v5-mbpp-inputs-1"
N_INPUTS, N_PROPOSALS = 500, 3000      # valid inputs kept per task; distinct proposals tried
LINE_CALL, LINE_TASK = 20_000, 1_000_000   # reference budget in traced line events (deterministic, unlike time)
CPU_CALL, GEN_WALL = 1.0, 120.0        # safety net only: CPU s per validation call; validation child wall
WORKERS = 4                            # mutants in parallel
JACCARD, AST_RATIO, AST_MIN_NODES = 0.8, 0.9, 40
NEED_FRACTION, HEP_K, HEP_N = 0.35, 47, 157
STAGES = V.FILTERS

READINGS = [
    "R1 pool: the `full` config (974 ids; `sanitized` has 427 and cannot give 596); all 378 MBPP+ ids removed.",
    "R2 reference: CRLF -> LF; docstrings and top-level statements that call a solution function are removed; comments kept.",
    "R3 entry point: the first call in test_list[0] to a function the solution defines at top level.",
    "R4 'shown (removed) examples' (filter 5): the argument tuples of ALL dataset asserts in test_list (not only the first).",
    "R5 test inputs: the assert inputs plus generated ones, deduplicated; challenge_test_list is not used.",
    "R6 expected outputs: the reference's own output; comparison is HumanEval+'s assertion() with atol 0, copied.",
    f"R7 'terminates without error': no exception, at most {LINE_CALL} traced lines, same literal-representable output "
    "on two calls; assert inputs are kept even if over the line budget.",
    f"R8 count: up to {N_INPUTS} valid inputs per task; no minimum per task.",
    "R9 domain: negative numbers only where an assert argument there is negative; an int equal to len(another argument) "
    "in every assert stays so; a list sorted in every assert stays sorted; rectangular nesting keeps row length.",
    f"R10 prompt near-duplicate: normalised exact, or content-word Jaccard >= {JACCARD}; against MBPP+ (its docstring "
    "and the original text of its ids), HumanEval+ (docstring before the examples), and earlier fresh tasks.",
    f"R11 AST near-duplicate: entry function alpha-renamed, docstring-free: exact dump, or node-sequence ratio >= "
    f"{AST_RATIO} when both have >= {AST_MIN_NODES} nodes; same comparison sets.",
    "R12 within the fresh pool the first task in sha256(task_id) order is kept.",
    "R13 excluded tasks are dropped before the funnel; they are not assessed.",
]


# ---------------------------------------------------------------- data
def load_full():
    """-> all 974 rows of the cached `full` config, and {file: sha256}. Never downloads."""
    snap = os.path.expanduser(f"~/.cache/huggingface/hub/datasets--{REPO.replace('/', '--')}/snapshots/{REV}/full")
    paths = sorted(glob.glob(os.path.join(snap, "*.parquet")))
    assert len(paths) == 4, ("original MBPP not cached; not downloading", snap, paths)
    import pyarrow.parquet as pq
    rows = [r for p in paths for r in pq.read_table(p).to_pylist()]
    assert len(rows) == 974 == len({r["task_id"] for r in rows})
    return rows, {os.path.basename(p): L.sha_file(p) for p in paths}


def fresh_rows(rows, plus_ids):
    return sorted((r for r in rows if r["task_id"] not in plus_ids), key=lambda r: L.sha_text(str(r["task_id"])))


# ---------------------------------------------------------------- code cleaning
def clean_code(code):
    """CRLF -> LF, docstrings removed, top-level example calls removed. -> code, or raises SyntaxError."""
    code = code.replace("\r\n", "\n").replace("\r", "\n").strip("\n").rstrip()
    tree = ast.parse(code)
    defs = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    drop = []                                         # (first line, last line, replacement or None)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            d = node.body[0]
            if isinstance(d, ast.Expr) and isinstance(d.value, ast.Constant) and isinstance(d.value.value, str):
                drop.append((d.lineno, d.end_lineno, " " * d.col_offset + "pass" if len(node.body) == 1 else None))
    for n in tree.body:
        if not isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.Assign)) and any(
                isinstance(c, ast.Call) and getattr(c.func, "id", None) in defs for c in ast.walk(n)):
            drop.append((n.lineno, n.end_lineno, None))
    lines = code.split("\n")
    for a, b, new in sorted(drop, reverse=True):
        lines[a - 1:b] = [] if new is None else [new]
    out = "\n".join(lines).strip("\n").rstrip()
    ast.parse(out)
    return out


def entry_point(code, first_assert):
    defs = {n.name for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)}
    calls = [n for n in ast.walk(ast.parse(first_assert)) if isinstance(n, ast.Call)
             and getattr(n.func, "id", None) in defs]
    calls.sort(key=lambda n: (n.lineno, n.col_offset))
    return calls[0].func.id if calls else None


# ---------------------------------------------------------------- sandboxed: seed arguments, input validation
_SEEDS = r'''
import io, json, sys, copy, ast, signal
p = json.load(sys.stdin)
sys.setrecursionlimit(3000)
class Slow(BaseException): pass
def _alarm(*a): raise Slow()
signal.signal(signal.SIGPROF, _alarm)
real = sys.stdout
sys.stdout = io.StringIO()
out = {"loaded": False, "passed": [], "args": [], "why": None}
try:
    signal.setitimer(signal.ITIMER_PROF, 5.0)
    ns = {"__name__": "solution"}
    exec(compile(p["code"], "solution", "exec"), ns)
    for m in ("math", "re", "collections", "itertools", "heapq"):      # asserts may use a module the code omits
        if m not in ns and any(m + "." in a for a in p["asserts"]):
            ns[m] = __import__(m)
    if p["setup"].strip(): exec(p["setup"], ns)
    fn = ns[p["name"]]
    out["loaded"] = True
    state = {"depth": 0, "calls": []}
    def rec(*a, **k):
        if state["depth"] == 0:
            state["calls"].append(None if k else repr(copy.deepcopy(a)))
        state["depth"] += 1
        try:
            return fn(*a, **k)
        finally:
            state["depth"] -= 1
    ns[p["name"]] = rec
    for src in p["asserts"]:
        state["calls"] = []
        try:
            exec(src, ns)
            out["passed"].append(True)
        except Exception as e:
            out["passed"].append(False)
            out["why"] = type(e).__name__
        out["args"].append(state["calls"])
except BaseException as e:
    out["why"] = type(e).__name__
finally:
    signal.setitimer(signal.ITIMER_PROF, 0)
    sys.stdout = real
real.write("\n" + p["nonce"] + json.dumps(out) + "\n")
'''

_VALIDATE = r'''
import io, json, sys, ast, signal, random
p = json.load(sys.stdin)
sys.setrecursionlimit(3000)
class Slow(BaseException): pass
class Over(BaseException): pass
def _alarm(*a): raise Slow()
signal.signal(signal.SIGPROF, _alarm)
real = sys.stdout
inf, nan = float("inf"), float("nan")
env = {"inf": inf, "nan": nan, "set": set, "frozenset": frozenset}
def plain(x, d=0):
    if d > 20: raise TypeError("deep")
    if x is None or type(x) in (bool, int, str, bytes, complex): return x
    if type(x) is float:
        if x != x: raise TypeError("nan")
        return x
    if type(x) is list: return [plain(y, d + 1) for y in x]
    if type(x) is tuple: return tuple(plain(y, d + 1) for y in x)
    if type(x) in (set, frozenset): return type(x)(plain(y, d + 1) for y in x)
    if isinstance(x, dict): return {plain(k, d + 1): plain(v, d + 1) for k, v in x.items()}
    raise TypeError("unsupported " + type(x).__name__)
ns = {"__name__": "solution"}
sys.stdout = io.StringIO()
exec(compile(p["code"], "solution", "exec"), ns)
fn = ns[p["name"]]
used, out = 0, {"ok": [], "why": {}, "over_budget_seeds": 0}
def canon(x):
    if type(x) is set: return "{" + ", ".join(sorted(map(canon, x))) + "}" if x else "set()"
    if type(x) is frozenset: return "frozenset(" + canon(set(x)) + ")"
    if type(x) is list: return "[" + ", ".join(map(canon, x)) + "]"
    if type(x) is tuple: return "(" + ", ".join(map(canon, x)) + ("," if len(x) == 1 else "") + ")"
    if type(x) is dict: return "{" + ", ".join(canon(k) + ": " + canon(v) for k, v in x.items()) + "}"
    return repr(x)
def call(src, budget):
    global used
    args = eval(src, env)
    n = [0]
    def tr(frame, event, arg):
        if frame.f_code.co_filename != "solution": return None
        if event == "line":
            n[0] += 1
            if n[0] > budget: raise Over()
        return tr
    random.seed(0)
    sys.stdout = io.StringIO()
    signal.setitimer(signal.ITIMER_PROF, p["cpu_call"])
    try:
        sys.settrace(tr)
        try:
            got = fn(*args)
        finally:
            sys.settrace(None)
        value = plain(got)
        text = canon(value)
        if len(text) > 2000: raise TypeError("long")
        back = eval(text, env)
        if not (back == value and type(back) is type(value)): raise TypeError("roundtrip")
        return text
    finally:
        used += n[0]
        signal.setitimer(signal.ITIMER_PROF, 0)
        sys.stdout = real
for i, src in enumerate(p["inputs"]):
    seed = i < p["n_seed"]
    if not seed and (len(out["ok"]) >= p["n_keep"] or used >= p["line_task"]): break
    try:
        a = call(src, 10 ** 7 if seed else p["line_call"])
        b = call(src, 10 ** 7 if seed else p["line_call"])
        if a != b: raise TypeError("nondeterministic")
        out["ok"].append([i, a])
    except BaseException as e:
        k = type(e).__name__ + (":" + str(e)[:40] if type(e) is TypeError and str(e).startswith(("unsupported", "nan", "long", "roundtrip", "nondet", "deep")) else "")
        out["why"][k] = out["why"].get(k, 0) + 1
out["lines_used"] = used
real.write("\n" + p["nonce"] + json.dumps(out) + "\n")
'''


def sandboxed(program, payload, wall_s):
    nonce = "BV5M-" + secrets.token_hex(8)
    out, killed = SB.run_child(program, dict(payload, nonce=nonce), wall_s=wall_s)
    if not killed:
        for line in out.splitlines()[::-1]:
            if line.startswith(nonce):
                return json.loads(line[len(nonce):])
    return None


def seed_args(row, code, name):
    """-> (status, [repr of argument tuple per assert]) by running the asserts against the reference in the sandbox."""
    r = sandboxed(_SEEDS, dict(code=code, name=name, asserts=row["test_list"], setup=row["test_setup_code"] or ""),
                  V.WALL_S)
    if not (r and r["loaded"]):
        return "reference_does_not_load", []
    if not (r["passed"] and all(r["passed"])):
        return "reference_fails_asserts", []
    seeds = []
    for calls in r["args"]:
        if not calls or calls[0] is None:
            return "unsupported_example_args", []
        for c in calls:
            try:
                ast.literal_eval(c)
            except (ValueError, SyntaxError, TypeError):
                return "unsupported_example_args", []
            seeds.append(c)
    return "ok", list(dict.fromkeys(canon(ast.literal_eval(c)) for c in seeds))


# ---------------------------------------------------------------- the input generator (pure: literals only)
class Domain:
    """What the assert arguments at one position (recursively: their elements) look like."""

    def __init__(self, values):
        nums = [v for v in values if type(v) in (int, float)]
        self.neg = any(v < 0 for v in nums)
        self.cap = min(10**7, max([20] + [2 * abs(v) for v in nums if abs(v) != float("inf")]))
        strs = [v for v in values if type(v) is str]
        chars = sorted(set("".join(strs)))
        if len(chars) > 2:
            for pool in ("abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789"):
                if set(chars) & set(pool):
                    chars = sorted(set(chars) | set(pool))
        self.chars = chars or list("ab1 ")
        self.strs = strs
        seqs = [v for v in values if type(v) in (list, tuple, set, frozenset, str, dict)]
        self.max_len = max([8] + [2 * len(v) + 3 for v in seqs])
        kids = [x for v in values if type(v) in (list, tuple, set, frozenset) for x in sorted_safe(v)]
        self.elems = kids
        self.elem = Domain(kids) if kids else None
        keys = [k for v in values if type(v) is dict for k in v]
        vals = [x for v in values if type(v) is dict for x in v.values()]
        self.key, self.val = (Domain(keys), Domain(vals)) if keys else (None, None)
        self.keys, self.vals = keys, vals


def canon(x):
    """repr with set elements sorted, so the written string does not depend on this process's str-hash order."""
    if type(x) is set:
        return "{" + ", ".join(sorted(map(canon, x))) + "}" if x else "set()"
    if type(x) is list:
        return "[" + ", ".join(map(canon, x)) + "]"
    if type(x) is tuple:
        return "(" + ", ".join(map(canon, x)) + ("," if len(x) == 1 else "") + ")"
    if type(x) is dict:
        return "{" + ", ".join(f"{canon(k)}: {canon(v)}" for k, v in x.items()) + "}"
    return repr(x)


def sorted_safe(v):
    """A hash-order-independent element order for sets; sequences keep their own."""
    return sorted(v, key=canon) if type(v) in (set, frozenset) else v


def mutate_num(v, dom, rng):
    if type(v) is float:
        if abs(v) == float("inf"):
            return v
        new = rng.choice([v + 1, v - 1, v * 2, v / 2, v + rng.uniform(-2, 2), rng.uniform(0, dom.cap / 2), 0.0, 1.0,
                          -v if dom.neg else v + 0.5])
        new = round(new, 3)
    else:
        icap = int(dom.cap)                        # the cap is a float when the seeds hold floats
        small = max(10, min(icap, 2 * abs(v)))
        new = rng.choice([v + 1, v - 1, v + 2, v - 2, v * 2, v // 2, 0, 1, 2, 3, rng.randint(0, 10),
                          rng.randint(0, small), rng.randint(0, small), rng.randint(0, icap),
                          -v if dom.neg else v + 3, rng.randint(-small, small) if dom.neg else rng.randint(0, small)])
    if not dom.neg and new < 0:
        new = -new
    cap = type(new)(dom.cap)
    return max(-cap, min(cap, new))


def mutate_str(v, dom, rng):
    c = lambda: rng.choice(dom.chars)
    i = rng.randrange(len(v)) if v else 0
    op = rng.randrange(10)
    if op == 0 or not v:
        new = v[:i] + c() + v[i:]
    elif op == 1:
        new = v[:i] + v[i + 1:]
    elif op == 2:
        new = v[:i] + c() + v[i + 1:]
    elif op == 3:
        new = v[:i] + v[i] + v[i:]
    elif op == 4:
        new = v[::-1]
    elif op == 5:
        new = v[:i]
    elif op == 6:
        new = v + rng.choice(dom.strs or [v])
    elif op == 7:
        j = rng.randrange(len(v))
        chars = list(v)
        chars[i], chars[j] = chars[j], chars[i]
        new = "".join(chars)
    elif op == 8:
        new = "".join(c() for _ in range(rng.randint(0, min(dom.max_len, len(v) + 4))))
    else:
        new = v.swapcase() if rng.random() < 0.5 else v[i:]
    return new[:dom.max_len]


def mutate_seq(v, dom, rng):
    """v: list (tuples are converted by the caller). Keeps a rectangular table rectangular."""
    v = list(v)
    elem = dom.elem
    if elem is None:
        return v
    fresh = lambda: mutate(rng.choice(dom.elems), elem, rng)
    # a table is decided per VALUE: two asserts may use matrices of different widths (seen in the first build)
    table = bool(v) and all(type(x) in (list, tuple) for x in v) and len({len(x) for x in v}) == 1
    rows = list(v) if table else dom.elems          # a table takes new rows only from itself

    def one(x):
        if table and x:                    # change one cell, keep the row length
            y = list(x)
            j = rng.randrange(len(y))
            y[j] = mutate(y[j], elem.elem, rng)
            return type(x)(y)
        return mutate(x, elem, rng)

    i = rng.randrange(len(v)) if v else 0
    op = rng.choice([0, 1, 2, 3, 4, 5, 6, 6, 6, 7, 8, 9])
    if not v or op == 0:
        v.insert(i, one(rng.choice(rows)) if table else fresh())
    elif op == 1:
        del v[i]
    elif op == 2:
        v.insert(rng.randrange(len(v) + 1), v[i])
    elif op == 3:
        j = rng.randrange(len(v))
        v[i], v[j] = v[j], v[i]
    elif op == 4:
        v.reverse()
    elif op == 5:
        rng.shuffle(v)
    elif op == 6:
        v[i] = one(v[i])
    elif op == 7:
        v = [] if rng.random() < 0.3 else [v[i]]
    elif op == 8:
        v = [rng.choice(rows) if rng.random() < 0.5 else (one(rng.choice(rows)) if table else fresh())
             for _ in range(rng.randint(1, min(dom.max_len, len(v) + 4)))]
    else:
        v[i] = v[rng.randrange(len(v))]
    return v[:dom.max_len]


def mutate(v, dom, rng):
    """One type-preserving change of a literal value."""
    if dom is None or v is None:
        return v
    if type(v) is bool:
        return not v
    if type(v) in (int, float):
        return mutate_num(v, dom, rng)
    if type(v) is str:
        return mutate_str(v, dom, rng)
    if type(v) is list:
        return mutate_seq(v, dom, rng)
    if type(v) is tuple:
        if v and (len({type(x) for x in v}) > 1 or type(v[0]) in (str, list, tuple) and rng.random() < 0.5):
            y = list(v)                    # record-like tuple: keep its shape
            i = rng.randrange(len(y))
            y[i] = mutate(y[i], Domain([v[i]]) if len({type(x) for x in v}) > 1 else dom.elem, rng)
            return tuple(y)
        return tuple(mutate_seq(v, dom, rng))
    if type(v) in (set, frozenset):
        return type(v)(mutate_seq(sorted_safe(v), dom, rng))
    if type(v) is dict:
        d = dict(v)
        keys = list(d)
        op = rng.randrange(3)
        if op == 0 and keys and dom.val:
            k = rng.choice(keys)
            d[k] = mutate(d[k], dom.val, rng)
        elif op == 1 and keys:
            del d[rng.choice(keys)]
        elif dom.key:
            d[mutate(rng.choice(dom.keys), dom.key, rng)] = mutate(rng.choice(dom.vals), dom.val, rng)
        return d
    return v


def constraints(seeds):
    """-> ([(int position, sized position)] with int == len in every seed, [positions of lists sorted in every seed])."""
    n = len(seeds[0])
    if any(len(s) != n for s in seeds):
        return [], []
    sized = (list, tuple, str)
    links = []
    for i in range(n):
        for j in range(n):
            if i != j and all(type(s[i]) is int and type(s[j]) in sized and s[i] == len(s[j]) for s in seeds):
                links.append((i, j))
                break
    def is_sorted(x):
        try:
            return list(x) == sorted(x)
        except TypeError:
            return False
    ordered = [i for i in range(n) if all(type(s[i]) in (list, tuple) and is_sorted(s[i]) for s in seeds)
               and any(len(s[i]) >= 3 for s in seeds)]
    return links, ordered


def proposals(task_id, seed_reprs, n=N_PROPOSALS):
    """Deterministic, seeded: distinct reprs of perturbed argument tuples, seeds first."""
    seeds = [ast.literal_eval(s) for s in seed_reprs]
    out = dict.fromkeys(seed_reprs)
    if not seeds or not seeds[0]:
        return list(out)
    rng = random.Random(int(L.sha_text(f"{SEED}|{task_id}"), 16))
    width = max(map(len, seeds))
    doms = [Domain([s[i] for s in seeds if i < len(s)]) for i in range(width)]
    links, ordered = constraints(seeds)
    pool = list(seeds)
    for _ in range(n * 6):
        if len(out) >= n:
            break
        base = rng.choice(seeds if rng.random() < 0.6 else pool)
        args = list(base)
        if not args:
            continue
        for _ in range(rng.choice([1, 1, 1, 2, 2, 3, 4])):
            i = rng.randrange(len(args))
            if any(i == a for a, _ in links):
                i = next(b for a, b in links if a == i)
            args[i] = mutate(args[i], doms[i], rng)
        try:
            for i in ordered:
                args[i] = type(args[i])(sorted(args[i]))
            for i, j in links:
                args[i] = len(args[j])
        except TypeError:
            continue
        t = tuple(args)
        s = canon(t)
        if s not in out and len(s) <= 1000:
            out[s] = None
            pool.append(t)
    return list(out)


ASSERTION = '''inf = float("inf")
def is_floats(x):
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple)):
        return all(isinstance(i, float) for i in x)
    return False
def assertion(out, exp, atol):
    exact_match = out == exp
    if atol == 0 and is_floats(exp):
        atol = 1e-6
    if not exact_match and atol != 0:
        import numpy as np
        assert np.allclose(out, exp, rtol=1e-07, atol=atol)
    else:
        assert exact_match
'''


def make_inputs(task_id, code, name, seeds):
    """-> (status, [(args repr, reference output repr)], rejection counts, number of seed inputs)."""
    props = proposals(task_id, seeds)
    r = sandboxed(_VALIDATE, dict(code=code, name=name, inputs=props, n_seed=len(seeds), n_keep=N_INPUTS,
                                  line_call=LINE_CALL, line_task=LINE_TASK, cpu_call=CPU_CALL), GEN_WALL)
    if r is None:
        return "validation_killed", [], {}, 0
    kept = [(props[i], out) for i, out in r["ok"]]
    if sum(i < len(seeds) for i, _ in r["ok"]) != len(seeds):
        return "unsupported_reference_output", [], r["why"], 0
    return "ok", kept, r["why"], len(seeds)


def harness_task(name, inputs, n_seed):
    """The dict V.assess / V.run expect. inputs: [(args repr, output repr)]."""
    setup = ("inputs = [" + ",\n".join(f"list({a})" for a, _ in inputs) + "]\nresults = ["
             + ",\n".join(o for _, o in inputs) + "]\n")
    return dict(setup=ASSERTION + setup, atol=0, name=name, shown=[a for a, _ in inputs[:n_seed]])


# ---------------------------------------------------------------- disjointness
_STOP = set("write a an the python function program to find given of that which from in for and or is are".split())


def norm_prompt(s):
    return " ".join("".join(c if c.isalnum() else " " for c in s.lower()).split())


def words(s):
    return frozenset(norm_prompt(s).split()) - _STOP


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def description(prompt):
    """The docstring description of an MBPP+ / HumanEval+ prompt: before any example."""
    for q in ('"""', "'''"):
        if q in prompt:
            prompt = prompt.split(q)[1]
            break
    for mark in (">>>", "\nassert ", "Example", "example:", "For example"):
        prompt = prompt.split(mark)[0]
    return prompt.strip()


class _Rename(ast.NodeTransformer):
    def __init__(self, names):
        self.names = names

    def _n(self, x):
        return self.names.get(x, x)

    def visit_Name(self, n):
        n.id = self._n(n.id)
        return n

    def visit_arg(self, n):
        n.arg, n.annotation = self._n(n.arg), None
        return n

    def visit_FunctionDef(self, n):
        n.name, n.returns, n.decorator_list = self._n(n.name), None, []
        d = n.body[0]
        if isinstance(d, ast.Expr) and isinstance(d.value, ast.Constant) and isinstance(d.value.value, str):
            n.body = n.body[1:] or [ast.Pass()]
        self.generic_visit(n)
        return n


def ast_signature(code, name):
    """-> (exact dump, node token sequence) of the entry function (whole module if not found), alpha-renamed."""
    tree = ast.parse(code.replace("\r\n", "\n"))
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name), tree)
    names = {}
    for n in ast.walk(fn):                  # breadth-first: binding names only; builtins and attributes stay
        bound = (n.name if isinstance(n, ast.FunctionDef) else n.arg if isinstance(n, ast.arg) else
                 n.id if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) else None)
        if bound is not None and bound not in names:
            names[bound] = f"v{len(names)}"
    fn = _Rename(names).visit(fn)
    seq = []

    def walk(n):
        if isinstance(n, (ast.Load, ast.Store, ast.Del)):
            return
        extra = [repr(getattr(n, f)) for f in ("id", "arg", "attr", "value") if isinstance(getattr(n, f, None),
                                                                                         (str, int, float, bool))]
        seq.append(type(n).__name__ + "".join(extra))
        for c in ast.iter_child_nodes(n):
            walk(c)

    walk(fn)
    return ast.dump(fn), tuple(seq)


def ast_ratio(a, b):
    if min(len(a), len(b)) < AST_MIN_NODES or 2 * min(len(a), len(b)) / (len(a) + len(b)) < 0.85:
        return 0.0
    m = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return m.ratio() if m.quick_ratio() >= 0.85 else 0.0


def reference_sets(all_rows):
    """-> {source: [(id, [prompt texts], ast signature)]} for MBPP+ and HumanEval+."""
    plus = L.load_mbpp(raw=True)
    orig = {r["task_id"]: r for r in all_rows}
    out = {"mbppplus": [], "humanevalplus": []}
    for r in plus:
        o = orig[r["task_id"]]
        code = r["code"].strip()
        name = L.function_name(r)
        out["mbppplus"].append((r["task_id"], [description(r["prompt"]), o["text"]], ast_signature(code, name)))
        oc = clean_code(o["code"])
        on = entry_point(oc, o["test_list"][0])
        out["mbppplus"].append((r["task_id"], [o["text"]], ast_signature(oc, on)))
    for t in E.hep_tasks()[0]:
        out["humanevalplus"].append((t["task_id"], [description(t["code"])], ast_signature(t["code"], t["pay"]["name"])))
    return out


def best_matches(text, sig, refs):
    """-> {exact_prompt, jaccard, exact_ast, ast_ratio: (value, id)} against one reference list."""
    w, n = words(text), norm_prompt(text)
    ep = next((i for i, ts, _ in refs if n in map(norm_prompt, ts)), None)
    j = max(((jaccard(w, words(t)), str(i)) for i, ts, _ in refs for t in ts), default=(0.0, ""))
    ea = next((i for i, _, s in refs if s and sig and s[0] == sig[0]), None)
    r = max(((ast_ratio(sig[1], s[1]), str(i)) for i, _, s in refs if s and sig), default=(0.0, ""))
    return dict(exact_prompt=(ep is not None, ep), jaccard=j, exact_ast=(ea is not None, ea), ast_ratio=r)


def flags(m):
    return [k for k, hit in (("prompt_exact", m["exact_prompt"][0]), ("prompt_overlap", m["jaccard"][0] >= JACCARD),
                             ("ast_exact", m["exact_ast"][0]), ("ast_near", m["ast_ratio"][0] >= AST_RATIO)) if hit]


def disjointness(fresh, sigs, sets):
    """fresh rows in sha order. -> ({task_id: {source: [flags]}}, per-task best scores)."""
    excluded, scores, earlier = {}, {}, []
    for r in fresh:
        tid = r["task_id"]
        hits, sc = {}, {}
        for source, refs in list(sets.items()) + [("fresh_earlier", earlier)]:
            m = best_matches(r["text"], sigs.get(tid), refs)
            if flags(m):
                hits[source] = flags(m)
            sc[source] = m
        scores[tid] = sc
        if hits:
            excluded[tid] = hits
        else:
            earlier.append((tid, [r["text"]], sigs.get(tid)))
    return excluded, scores


# ---------------------------------------------------------------- the funnel (V.assess, recorded)
def assess_recorded(task, code_ref, toks, pool):
    """V.assess unchanged, plus its accepted list and every child record (keyed by code)."""
    log, accepted = {}, []
    run0, pick0 = V.run, V.pick

    def run(code, t, ref=None, trace=False):
        r = run0(code, t, ref=ref, trace=trace)
        log[code] = r
        return r

    def pick(acc):
        accepted.extend(acc)
        return pick0(acc)

    V.run, V.pick = run, pick
    try:
        a = V.assess(task, code_ref, toks, pool)
    finally:
        V.run, V.pick = run0, pick0
    return a, accepted, log


def degenerate(args_repr):
    """Some argument is an empty container or a numeric zero: an input a reader may call out of contract."""
    return any((type(a) in (str, list, tuple, set, frozenset, dict) and not a) or (type(a) in (int, float) and a == 0)
               for a in ast.literal_eval(args_repr))


def diagnose(code_ref, toks, log, n_seed):
    """Per candidate that passed the token filter, the stage it reached, from the recorded child results."""
    base = log[code_ref]
    n = len(base["status"])
    rows = []
    for cand in E.candidates(code_ref):
        bug = E.apply(code_ref, cand)
        if bug is None or V.token_delta(toks, code_ref, bug) > V.MAX_DELTA:
            continue
        r = log[bug]
        row = dict(op=cand[0])
        if r is None:
            row["stage"], row["crash"] = "crash", "child_killed"
        elif not r["loaded"]:
            row["stage"], row["crash"] = "crash", "does_not_load"
        elif {"slow", "exc"} & set(r["status"]) or len(r["status"]) != n:
            row["stage"], row["crash"] = "crash", ("time_out" if "slow" in r["status"] else "exception")
        else:
            fails = r["status"].count("fail")
            line = V.site_line(code_ref, cand)
            c = (sum(line in x for x in base["lines"]) / n) or None
            row.update(fail_frac=fails / n, coverage=c)
            if not fails:
                row["stage"] = "equivalent_on_inputs"
            else:
                row["stage"] = "accepted" if r["shown_same"] is True else "rejected_examples"
                row["seed_fail"] = [s == "fail" for s in r["status"][:n_seed]]
                b = dict(operator=cand[0], fail_frac=fails / n, coverage=c)
                row["eligible"] = [k for k in V.CLASSES if V.in_class(k, b)]
        rows.append(row)
    return rows


# ---------------------------------------------------------------- build
def do_task(row, toks, pool):
    """One fresh task -> record (JSON-able)."""
    tid = row["task_id"]
    rec = dict(task_id=tid, status="ok")
    try:
        code = clean_code(row["code"])
    except SyntaxError:
        return dict(rec, status="reference_syntax_error")
    name = entry_point(code, row["test_list"][0])
    if name is None:
        return dict(rec, status="no_entry_point")
    st, seeds = seed_args(row, code, name)
    if st != "ok":
        return dict(rec, status=st)
    st, inputs, why, n_seed = make_inputs(tid, code, name, seeds)
    rec.update(prompt=row["text"].strip(), entry_point=name, code_ref=code, rejected_inputs=why)
    if st != "ok":
        return dict(rec, status=st)
    rec.update(n_seed=n_seed, n_inputs=len(inputs), inputs=[list(x) for x in inputs])
    task = harness_task(name, inputs, n_seed)
    try:
        a, accepted, log = assess_recorded(task, code, toks, pool)
    except RecursionError:
        return dict(rec, status="mutator_error")
    if a["status"] != "ok":
        base = log.get(code)
        tail = sorted(set(base["status"])) if base and base["loaded"] else None
        return dict(rec, status=a["status"], base_status=tail)
    diag = diagnose(code, toks, log, n_seed)
    f = {k: sum(o[k] for o in a["funnel"].values()) for k in STAGES}
    assert f["token_delta"] == len(diag) and f["passes_shown"] == sum(d["stage"] == "accepted" for d in diag)
    assert f["fails_input"] == sum(d["stage"] in ("accepted", "rejected_examples") for d in diag), tid
    for b in accepted:
        b["classes"] = [c for c in V.CLASSES if V.in_class(c, b)]
        b["fails_only_on_empty_or_zero"] = all(
            degenerate(inputs[i][0]) for i, s in enumerate(log[b["code"]]["status"]) if s == "fail")
    rec.update(funnel=a["funnel"], diagnosis=diag, versions=a["versions"], accepted=accepted)
    return rec


def summarise(recs):
    """Totals of the candidate funnel, the task-level funnel, classes and the examples-filter diagnosis."""
    ok = [r for r in recs if r["status"] == "ok"]
    funnel = {o: {k: sum(r["funnel"][o][k] for r in ok) for k in STAGES} for o in V.OPERATORS}
    total = {k: sum(funnel[o][k] for o in V.OPERATORS) for k in STAGES}
    per_task = {k: sum(sum(o[k] for o in r["funnel"].values()) > 0 for r in ok) for k in STAGES}
    classes = {c: sum(c in r["versions"] for r in ok) for c in V.CLASSES}
    any_subtle = sum(bool(r["versions"]) for r in ok)
    diag = [dict(d, task_id=r["task_id"], n_seed=r["n_seed"]) for r in ok for d in r["diagnosis"]]
    rej = [d for d in diag if d["stage"] == "rejected_examples"]

    def why(d):
        k = sum(d["seed_fail"])
        return "type_only_mismatch_no_assert_fails" if k == 0 else f"fails_{k}_of_{d['n_seed']}_asserts"

    split = lambda rows: dict(sorted(collections.Counter(map(why, rows)).items()))
    eligible = [d for d in diag if d["stage"] in ("accepted", "rejected_examples") and d["eligible"]]
    el_rej = [d for d in eligible if d["stage"] == "rejected_examples"]
    by_task = collections.defaultdict(list)
    for d in eligible:
        by_task[d["task_id"]].append(d)

    def tasks_with(keep):
        return sum(any(keep(d) for d in ds) for ds in by_task.values())

    assert tasks_with(lambda d: d["stage"] == "accepted") == any_subtle
    bands = [(0, .02), (.02, .05), (.05, .1), (.1, .25), (.25, .5), (.5, 1.01)]
    band = [dict(fail_frac=f"({a}, {min(b, 1)}]", fails_input=len(x), rejected_examples=sum(
        d["stage"] == "rejected_examples" for d in x)) for a, b in bands for x in
        [[d for d in diag if "seed_fail" in d and a < d["fail_frac"] <= b]]]
    diagnosis = dict(
        rejected_total=len(rej), rejected_by_asserts_failed=split(rej),
        rejected_not_class_eligible=len(rej) - len(el_rej), rejected_class_eligible=len(el_rej),
        rejected_class_eligible_by_asserts_failed=split(el_rej), class_eligible_total=len(eligible),
        by_fail_frac_band=band,
        by_operator={o: dict(fails_input=sum(d["op"] == o and "seed_fail" in d for d in diag),
                             rejected=sum(d["op"] == o for d in rej),
                             class_eligible=sum(d["op"] == o for d in eligible),
                             class_eligible_rejected=sum(d["op"] == o for d in el_rej)) for o in V.OPERATORS},
        crash_loss=dict(collections.Counter(d["crash"] for d in diag if d["stage"] == "crash")),
        equivalent_on_all_inputs=sum(d["stage"] == "equivalent_on_inputs" for d in diag),
        tasks_class_eligible_before_examples_filter=len(by_task),
        counterfactual_NOT_APPLIED=dict(
            tasks_if_only_first_assert_is_shown=tasks_with(lambda d: not d["seed_fail"][0] and not (
                d["stage"] == "rejected_examples" and sum(d["seed_fail"]) == 0)),
            tasks_if_no_examples_filter=len(by_task)))
    subtle = [[b for b in r["accepted"] if b["classes"]] for r in ok]
    diagnosis["tasks_whose_every_subtle_bug_fails_only_on_empty_or_zero"] = sum(
        bool(x) and all(b["fails_only_on_empty_or_zero"] for b in x) for x in subtle)
    diagnosis["subtle_candidates_total"] = sum(map(len, subtle))
    diagnosis["subtle_candidates_failing_only_on_empty_or_zero"] = sum(
        b["fails_only_on_empty_or_zero"] for x in subtle for b in x)
    return dict(funnel_by_operator=funnel, funnel_total=total, tasks_with_a_survivor=per_task,
                tasks_assessed=len(ok), tasks_with_class=classes, tasks_with_any_subtle=any_subtle,
                diagnosis=diagnosis)


def fraction(k, n):
    return dict(k=k, n=n, fraction=k / n if n else None, clopper_pearson_95=V.cp_interval(k, n) if n else None)


def quantiles(x):
    x = sorted(x)
    return {q: x[round(f * (len(x) - 1))] for q, f in (("min", 0), ("p10", .1), ("p25", .25), ("median", .5),
                                                          ("p75", .75), ("max", 1))} if x else {}


def build(cache, limit=None):
    for p in (POOL_OUT, FUNNEL_OUT):
        assert limit or not os.path.exists(p), f"refusing to overwrite {p}"
    t0 = time.time()
    rows, data_sha = load_full()
    plus_ids = {r["task_id"] for r in L.load_mbpp(raw=True)}
    fresh = fresh_rows(rows, plus_ids)
    assert len(plus_ids) == 378 and len(fresh) == 596 and not {r["task_id"] for r in fresh} & plus_ids
    sigs = {}
    for r in fresh:
        try:
            c = clean_code(r["code"])
            sigs[r["task_id"]] = ast_signature(c, entry_point(c, r["test_list"][0]))
        except SyntaxError:
            pass
    excluded, scores = disjointness(fresh, sigs, reference_sets(rows))
    pool_rows = [r for r in fresh if r["task_id"] not in excluded][:limit]
    print(f"fresh {len(fresh)}, excluded {len(excluded)}, to assess {len(pool_rows)}", flush=True)
    toks = {m: L.load_tokenizer(m) for m in L.MODELS}
    shas = {os.path.basename(m.__file__): L.sha_file(m.__file__) for m in (V, E, SB, L)}
    me = L.sha_file(os.path.abspath(__file__))
    cdir = os.path.join(cache, L.sha_text(me + json.dumps(shas, sort_keys=True))[:12])
    os.makedirs(cdir, exist_ok=True)
    recs = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for k, r in enumerate(pool_rows, 1):
            path = os.path.join(cdir, f"{r['task_id']}.json")
            if os.path.exists(path):
                rec = json.load(open(path))
            else:
                rec = do_task(r, toks, pool)
                L.write_json(path, rec)
                rec = json.load(open(path))
            recs.append(rec)
            if k % 20 == 0:
                s = sum(bool(x.get("versions")) for x in recs)
                print(f"{k}/{len(pool_rows)} tasks, {s} with a subtle bug, {time.time() - t0:.0f}s", flush=True)
    if limit:
        return recs
    s = summarise(recs)
    keep = ("task_id", "status", "prompt", "entry_point", "code_ref", "n_seed", "n_inputs", "inputs", "versions",
            "accepted")
    tasks = [{k: r[k] for k in keep if k in r} for r in recs]
    for t in tasks:
        if "accepted" in t:                 # subtle-bug candidates: accepted mutants in at least one class
            t["subtle_candidates"] = sorted((b for b in t.pop("accepted") if b["classes"]), key=V.tie_key)
    body = dict(note="Bank v5 fresh pool; dataset code and mechanical mutants only, no model output (BANK_V5_SPEC.md)",
                source=f"{REPO}@{REV} full (CC-BY-4.0) minus MBPP+ ids", tasks=tasks)
    body["tasks_sha256"] = L.sha_text(json.dumps(tasks, sort_keys=True))
    os.makedirs(os.path.dirname(POOL_OUT), exist_ok=True)
    with open(POOL_OUT + ".tmp", "w") as f:
        json.dump(body, f, sort_keys=True, separators=(",", ":"))
        f.write("\n")
    os.replace(POOL_OUT + ".tmp", POOL_OUT)

    ok = [r for r in recs if r["status"] == "ok"]
    n_in = [r["n_inputs"] for r in ok]
    rej = collections.Counter()
    for r in recs:
        rej.update(r.get("rejected_inputs", {}))
    by_flag = collections.Counter(f"{src}:{fl}" for h in excluded.values() for src, fls in h.items() for fl in fls)
    sens = {}
    for key, field, cuts in (("prompt_jaccard", "jaccard", (0.6, 0.7, 0.8, 0.9)),
                             ("ast_ratio", "ast_ratio", (0.85, 0.9, 0.95))):
        sens[key] = {str(c): sum(max(m[field][0] for m in sc.values()) >= c for sc in scores.values()) for c in cuts}
    L.write_json(FUNNEL_OUT, dict(
        lane="CPU build, no model", readings=READINGS,
        seeds=dict(input_generator=SEED, per_task="sha256(seed|task_id)", child_random_seed=0),
        settings=dict(n_inputs=N_INPUTS, n_proposals=N_PROPOSALS, line_call=LINE_CALL, line_task=LINE_TASK,
                      cpu_call_s=CPU_CALL, validation_wall_s=GEN_WALL, mutant_case_cpu_s=V.CASE_S,
                      mutant_wall_s=V.WALL_S, workers=WORKERS, max_token_delta=V.MAX_DELTA,
                      rare_coverage=V.RARE_COVERAGE, rare_fail=V.RARE_FAIL,
                      sandbox="b8p0_sandbox.run_child: sandbox-exec deny-default, rlimits, 2048 MB RSS watchdog, python -I"),
        shas=dict(shas, **{"bank_v5_mbpp.py": me, "mbpp_pool.json": L.sha_file(POOL_OUT)}, data_parquet=data_sha,
                  tasks_sha256=body["tasks_sha256"]),
        pool=dict(all=len(rows), mbppplus_ids=len(plus_ids), fresh_by_id=len(fresh), excluded_near_duplicate=len(excluded),
                  excluded_by_source_and_check=dict(sorted(by_flag.items())),
                  excluded={str(k): v for k, v in excluded.items()},
                  matches={str(k): {s: {f: list(x) for f, x in m.items()} for s, m in scores[k].items() if s in excluded[k]}
                           for k in excluded},
                  sensitivity_tasks_at_or_above=sens, after_disjointness=len(pool_rows),
                  status=dict(collections.Counter(r["status"] for r in recs))),
        inputs=dict(tasks=len(ok), quantiles=quantiles(n_in), total=sum(n_in),
                    tasks_below={str(c): sum(n < c for n in n_in) for c in (10, 20, 50, 100, N_INPUTS)},
                    rejected_proposals=dict(rej.most_common()),
                    per_task={str(r["task_id"]): r["n_inputs"] for r in ok}),
        summary=s,
        subtle=dict(of_assessed=fraction(s["tasks_with_any_subtle"], len(ok)),
                    of_after_disjointness=fraction(s["tasks_with_any_subtle"], len(pool_rows)),
                    of_fresh_by_id=fraction(s["tasks_with_any_subtle"], len(fresh)),
                    of_assessed_with_100_inputs=fraction(sum(bool(r["versions"]) for r in ok if r["n_inputs"] >= 100),
                                                         sum(r["n_inputs"] >= 100 for r in ok)),
                    humanevalplus=fraction(HEP_K, HEP_N), need_fraction=NEED_FRACTION, need_tasks=210),
        runtime_s=round(time.time() - t0, 1), load_average_at_end=list(os.getloadavg())))
    return recs


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--limit", type=int, help="smoke run on the first N tasks; writes no output file")
    a = ap.parse_args(argv)
    recs = build(a.cache, a.limit)
    if a.limit:
        for r in recs:
            f = r.get("funnel")
            print(r["task_id"], r["status"], r.get("n_inputs"), r.get("rejected_inputs"),
                  f and {k: sum(o[k] for o in f.values()) for k in STAGES}, list(r.get("versions", {})))


if __name__ == "__main__":
    main()
