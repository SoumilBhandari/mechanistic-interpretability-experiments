"""Bank v5 phase 2 (BANK_V5_SPEC.md sec. 2b and addendum): new mechanical operators, the in-contract input domain, the
empty/zero-only exclusion, the used-pool calibration set and the blind-reader sheet. CPU only; no model.

  nice -n 15 .venv/bin/python -B src/bank_v5_v2.py build --cache DIR [--limit N]
      -> data/bank_v5/mbpp_pool_v2.json.gz, data/bank_v5/used_pool_v2.json.gz,
         results/bank_v5_v2_funnel.json, results/bank_v5_blind_sheet.md, results/bank_v5_blind_key.json

Funnel: bank_v5_dryrun.assess, with explore_mutator.candidates / V.OPERATORS / V.BOUNDARY_OPS / V.site_line EXTENDED IN
THIS PROCESS ONLY (no pinned file is edited). Input generator, validation child and harness: bank_v5_mbpp. All dataset
code and every mutant runs inside b8p0_sandbox.
"""
import argparse, ast, collections, glob, gzip, hashlib, io, json, os, re, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", category=SyntaxWarning)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b8p0_lib as L
import b8p0_sandbox as SB
import explore_mutator as E
import explore_items as X
import bank_v5_dryrun as V
import bank_v5_mbpp as M

DATA = os.path.join(L.ROOT, "data", "bank_v5")
FRESH_OUT = os.path.join(DATA, "mbpp_pool_v2.json.gz")
USED_OUT = os.path.join(DATA, "used_pool_v2.json.gz")
FUNNEL_OUT = os.path.join(L.ROOT, "results", "bank_v5_v2_funnel.json")
SHEET_OUT = os.path.join(L.ROOT, "results", "bank_v5_blind_sheet.md")
KEY_OUT = os.path.join(L.ROOT, "results", "bank_v5_blind_key.json")
V1_POOL = M.POOL_OUT
V1_SHA = "f9eaf1fda17b4ae0397621aa4ef8c64bf5d12861983dac545180965a9433ec17"

N_GENERATE = 8000                      # proposals drawn before the domain filter (M.N_PROPOSALS of them are validated)
WORKERS = 5
OLD_OPS = V.OPERATORS
NEW_OPS = ("threshold_shift", "float_constant", "char_shift", "string_trim", "guard_false", "guard_true")
ALL_OPS = OLD_OPS + NEW_OPS
N_SHEET, N_CONTROLS = 30, 6

READINGS = [
    "Q1 'sequence argument' in D6 is list / tuple / str; D7 order applies to list / tuple only (as the generator's R9).",
    "Q2 D7 and D8 are applied per node (argument or element depth), pooled over the seeds; D8's common length applies to "
    "elements, not to the arguments themselves.",
    "Q3 record-like tuple: every tuple seen at that node has one length and one of them has mixed element types.",
    "Q4 dedup by mutant source text applies to the old operators too (sec. 2b).",
    "Q5 held-out slice: floor(n/3) of the pooled used tasks (163 HumanEval+ + 376 usable MBPP+), source strings "
    "'humanevalplus' / 'mbppplus', ranked before any filtering.",
    "Q6 a docstring example the reference cannot run stays a shown example but is not a test input (HumanEval+).",
    "Q7 the empty/zero rule (a) removes such bugs, then re-picks classes; it is applied to the used pool too.",
    "Q8 blind sheet: 30 + 6 = 36 items ordered by sha256('blind-mix-v1|'+task_id); controls are built on the next "
    "kept tasks after the 30, one each for D2, D3, D6, D7, D8, D5, from that task's sampled failing input, such that "
    "exactly that rule is violated; D3 only on prompts naming a quantity, D7 only on prompts saying 'sorted'.",
    "Q9 a guard is an `if` keyword node (never `elif`); a list of record-like rows is not a D8 table.",
    "Q10 D9's 10^7 ceiling never cuts below the largest seed number ('seeds are always in domain').",
]


# ---------------------------------------------------------------- new operators (sec. 2b)
_TYPES = r'''
import ast, io, json, sys, random, signal
p = json.load(sys.stdin)
sys.setrecursionlimit(3000)
class Slow(BaseException): pass
def _alarm(*a): raise Slow()
signal.signal(signal.SIGPROF, _alarm)
real = sys.stdout
inf, nan = float("inf"), float("nan")
env = {"inf": inf, "nan": nan, "set": set, "frozenset": frozenset}
want = {tuple(k): i for i, k in enumerate(p["spans"])}
seen = [set() for _ in want]
def rec(i, v):
    seen[i].add(type(v).__name__)
    return v
class T(ast.NodeTransformer):
    def visit_Compare(self, node):
        keys = [(n.lineno, n.col_offset, n.end_lineno, n.end_col_offset) for n in [node.left] + node.comparators]
        self.generic_visit(node)
        ops = [node.left] + node.comparators
        for j, k in enumerate(keys):
            if k in want:
                call = ast.Call(ast.Name("_bv5t_", ast.Load()), [ast.Constant(want[k]), ops[j]], [])
                ops[j] = ast.copy_location(call, ops[j])
        node.left, node.comparators = ops[0], ops[1:]
        return node
tree = ast.fix_missing_locations(T().visit(ast.parse(p["code"])))
ns = {"__name__": "solution", "_bv5t_": rec}
sys.stdout = io.StringIO()
exec(compile(tree, "solution", "exec"), ns)
fn = ns[p["name"]]
for src in p["inputs"]:
    random.seed(0)
    sys.stdout = io.StringIO()
    signal.setitimer(signal.ITIMER_PROF, 1.0)
    try:
        fn(*eval(src, env))
    except BaseException:
        pass
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
sys.stdout = real
real.write("\n" + p["nonce"] + json.dumps({"types": [sorted(s) for s in seen]}) + "\n")
'''


def body_nodes(tree):
    """[(node, parent)] inside function bodies; argument lists, decorators and f-strings are not entered."""
    out, seen = [], set()

    def visit(n, parent):
        if isinstance(n, (ast.JoinedStr, ast.arguments)) or id(n) in seen:
            return
        seen.add(id(n))
        out.append((n, parent))
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for c in n.body:
                visit(c, n)
            return
        for c in ast.iter_child_nodes(n):
            visit(c, n)

    def top(n):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for c in n.body:
                visit(c, n)
        else:
            for c in ast.iter_child_nodes(n):
                top(c)

    top(tree)
    return out


def _span(n):
    return (n.lineno, n.col_offset, n.end_lineno, n.end_col_offset)


def _int_literal(n):
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        n = n.operand
    return isinstance(n, ast.Constant) and type(n.value) is int


def threshold_pairs(code):
    """[(left node, right node, op)] that sec. 2b allows before the run-time int check."""
    out = []
    for n, _ in body_nodes(ast.parse(code)):
        if not isinstance(n, ast.Compare):
            continue
        v = [n.left] + n.comparators
        for a, b, op in zip(v, v[1:], n.ops):
            if not isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)):
                continue
            if _int_literal(a) or _int_literal(b):
                continue
            if isinstance(b, ast.BinOp) and isinstance(b.op, (ast.Add, ast.Sub)) and _int_literal(b.right):
                continue
            out.append((a, b, op))
    return out


def int_pairs(code, name, inputs):
    """-> {(left span, right span)} whose operands were type int on EVERY evaluation over the test inputs."""
    pairs = threshold_pairs(code)
    if not pairs:
        return set()
    spans = list(dict.fromkeys(_span(x) for a, b, _ in pairs for x in (a, b)))
    r = M.sandboxed(_TYPES, dict(code=code, name=name, inputs=inputs, spans=spans), M.GEN_WALL)
    if r is None:
        return set()
    ok = {s for s, t in zip(spans, r["types"]) if t == ["int"]}
    return {(_span(a), _span(b)) for a, b, _ in pairs if _span(a) in ok and _span(b) in ok}


def new_candidates(code, eligible):
    """-> [(operator, start, end, replacement)] for the six sec. 2b operators. eligible: int_pairs()."""
    lines = code.splitlines(keepends=True)
    starts = [0]
    for ln in lines:
        starts.append(starts[-1] + len(ln))

    def off(lineno, col):
        return starts[lineno - 1] + len(lines[lineno - 1].encode()[:col].decode())

    def span(n):
        return off(n.lineno, n.col_offset), off(n.end_lineno, n.end_col_offset)

    found = []

    def add(op, s, e, new):
        if code[s:e] != new:
            found.append((op, s, e, new))

    low = (ast.BitOr, ast.BitXor, ast.BitAnd, ast.LShift, ast.RShift)
    for a, b, op in threshold_pairs(code):
        if (_span(a), _span(b)) not in eligible:
            continue
        s, e = span(b)
        text = code[s:e]
        needs = (isinstance(b, (ast.BoolOp, ast.Compare, ast.IfExp, ast.Lambda, ast.NamedExpr)) or
                 isinstance(b, ast.BinOp) and isinstance(b.op, low) or
                 isinstance(b, ast.UnaryOp) and isinstance(b.op, ast.Not))
        if needs and not (code[:s].rstrip().endswith("(") and code[e:].lstrip().startswith(")")):
            text = f"({text})"
        deltas = {ast.Lt: (-1,), ast.LtE: (1,), ast.Gt: (1,), ast.GtE: (-1,), ast.Eq: (1, -1), ast.NotEq: (1, -1)}
        for d in deltas[type(op)]:
            add("threshold_shift", s, e, f"{text} {'+' if d > 0 else '-'} 1")

    for n, parent in body_nodes(ast.parse(code)):
        if isinstance(n, ast.Constant) and type(n.value) is float:
            s, e = span(n)
            src = code[s:e]
            if not re.fullmatch(r"\d+\.\d+", src):
                continue
            d = Decimal(src)
            places = len(src.split(".")[1])
            step = Decimal(1) if d == d.to_integral_value() else Decimal(1).scaleb(-places)
            for v in (d + step, d - step):
                new = f"{v:.{places}f}"
                if v < 0 and isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Pow) and parent.left is n:
                    new = f"({new})"
                add("float_constant", s, e, new)
        elif isinstance(n, ast.Constant) and type(n.value) is str:
            v = n.value
            s, e = span(n)
            src = code[s:e]
            m = re.fullmatch(r"([rRuU]?)(\"\"\"|'''|\"|')(.*)\2", src, re.S)

            def lit(new, m=m, v=v):
                return m.group(1) + m.group(2) + new + m.group(2) if m and m.group(3) == v else repr(new)

            if len(v) == 1:
                for lo, hi in (("a", "z"), ("A", "Z"), ("0", "9")):
                    if lo <= v <= hi:
                        for c in (chr(ord(v) - 1), chr(ord(v) + 1)):
                            if lo <= c <= hi:
                                add("char_shift", s, e, lit(c))
            elif 2 <= len(v) <= 40:
                add("string_trim", s, e, lit(v[1:]))
                add("string_trim", s, e, lit(v[:-1]))
        elif isinstance(n, ast.If) and not n.orelse and isinstance(n.body[-1], (ast.Return, ast.Continue, ast.Break,
                                                                                ast.Raise)):
            if code[span(n)[0]:].startswith("if"):             # not an `elif` (its node starts at the keyword)
                s, e = span(n.test)
                pad = " " if code[s - 1:s].isalnum() else ""
                add("guard_false", s, e, pad + "False")
                add("guard_true", s, e, pad + "True")
    return found


_ORIG_CANDIDATES, _ORIG_SITE_LINE = E.candidates, V.site_line


def all_candidates(code, eligible, ops=ALL_OPS):
    """Old + new candidates in operator order; two edits giving the same source count once (first). Then keep `ops`."""
    cands = _ORIG_CANDIDATES(code) + new_candidates(code, eligible)
    cands.sort(key=lambda c: (ALL_OPS.index(c[0]), L.sha_text("|".join(map(str, c)))))
    out, seen = [], set()
    for c in cands:
        bug = E.apply(code, c)
        if bug is not None:
            if bug in seen:
                continue
            seen.add(bug)
        if c[0] in ops:
            out.append(c)
    return out


def site_line(code, cand):
    op, s = cand[0], cand[1]
    if op == "guard_false":
        line = code.count("\n", 0, s) + 1
        for n in ast.walk(ast.parse(code)):
            if isinstance(n, ast.If) and n.test.lineno == line:
                return n.body[0].lineno
    return _ORIG_SITE_LINE(code, cand)


V.OPERATORS = ALL_OPS
V.BOUNDARY_OPS = V.BOUNDARY_OPS + ("threshold_shift", "guard_false")
V.site_line = site_line


# ---------------------------------------------------------------- the in-contract domain (sec. 2b (b))
def _sorted(x, reverse=False):
    try:
        return list(x) == sorted(x, reverse=reverse)
    except TypeError:
        return False


def _char_class(c):
    for name, lo, hi in (("lower", "a", "z"), ("upper", "A", "Z"), ("digit", "0", "9")):
        if lo <= c <= hi:
            return name
    return c


class Node:
    """What the seeds show at one argument position or element depth."""

    def __init__(self, values, element=False):
        self.types = {type(v) for v in values}
        nums = [v for v in values if type(v) in (int, float)]
        self.neg = any(v < 0 for v in nums)
        self.zero = any(v == 0 for v in nums)
        big = [abs(v) for v in nums if abs(v) != float("inf")]
        self.cap = max([min(10**7, max([20] + [2 * v for v in big]))] + big)     # a seed is always in its domain
        strs = [v for v in values if type(v) is str]
        self.chars = set("".join(strs))
        self.classes = {_char_class(c) for c in self.chars}
        conts = [v for v in values if type(v) in (str, list, tuple, set, frozenset, dict)]
        self.empty = any(not v for v in conts)
        self.max_len = max([8] + [2 * len(v) + 3 for v in conts])
        tuples = [v for v in values if type(v) is tuple]
        self.record = None
        if tuples and len({len(t) for t in tuples}) == 1 and any(len({type(x) for x in t}) > 1 for t in tuples):
            self.record = [Node([t[i] for t in tuples], True) for i in range(len(tuples[0]))]
        seqs = [v for v in values if type(v) in (list, tuple) and not (type(v) is tuple and self.record)]
        kids = [x for v in seqs for x in v] + [x for v in values if type(v) in (set, frozenset)
                                               for x in M.sorted_safe(v)]
        self.elem = Node(kids, True) if kids else None
        dicts = [v for v in values if type(v) is dict]
        keys = [k for d in dicts for k in d]
        self.key = Node(keys, True) if keys else None
        self.val = Node([x for d in dicts for x in d.values()], True) if keys else None
        long = any(len(v) >= 3 for v in seqs)
        self.asc = long and all(_sorted(v) for v in seqs)
        self.desc = long and not self.asc and all(_sorted(v, True) for v in seqs)
        full = [v for v in seqs if v]
        records = self.elem is not None and self.elem.record is not None      # rows of mixed types: not a table
        table = bool(full) and not records and all(all(type(x) in (list, tuple) for x in v) for v in full)
        self.rect = table and all(len({len(x) for x in v}) == 1 for v in full)
        self.square = self.rect and all(len(v) == len(v[0]) for v in full)
        lens = {len(v) for v in values if type(v) in (list, tuple)}
        self.length = lens.pop() if element and len(lens) == 1 and all(type(v) in (list, tuple) for v in values) \
            else None

    def check(self, x, bad):
        t = type(x)
        if t not in self.types and not (t is int and float in self.types):
            bad.add("D2")
            return
        if t in (int, float):
            if x < 0 and not self.neg:
                bad.add("D3")
            if x == 0 and not (self.zero or self.neg):
                bad.add("D3")
            if abs(x) > self.cap:
                bad.add("D9")
            return
        if t not in (str, list, tuple, set, frozenset, dict):
            return
        if not x:
            if not self.empty:
                bad.add("D4")
            return
        if len(x) > self.max_len:
            bad.add("D9")
        if t is str:
            if len(self.chars) <= 2:
                if not set(x) <= self.chars:
                    bad.add("D5")
            elif not {_char_class(c) for c in x} <= self.classes:
                bad.add("D5")
            if self.length is not None:
                bad.add("D8")
        elif t is dict:
            for k, v in x.items():
                if self.key is None:
                    bad.add("D4")
                    return
                self.key.check(k, bad)
                self.val.check(v, bad)
        elif t is tuple and self.record:
            if len(x) != len(self.record):
                bad.add("D8")
                return
            for node, v in zip(self.record, x):
                node.check(v, bad)
        else:
            if self.elem is None:
                bad.add("D4")
                return
            for v in x:
                self.elem.check(v, bad)
            if t in (list, tuple):
                if self.length is not None and len(x) != self.length:
                    bad.add("D8")
                if (self.asc and not _sorted(x)) or (self.desc and not _sorted(x, True)):
                    bad.add("D7")
                if self.rect and all(type(r) in (list, tuple) for r in x):
                    if len({len(r) for r in x}) != 1 or (self.square and len(x) != len(x[0])):
                        bad.add("D8")


SIZED = (list, tuple, str)


def _relation(kind, a, b):
    """One D6 relation between argument values a (position i) and b (position j)."""
    if kind == "len":
        return type(a) is int and type(b) in SIZED and a == len(b)
    if kind == "len0":
        return type(a) is int and type(b) in (list, tuple) and bool(b) and type(b[0]) in SIZED and a == len(b[0])
    if kind == "le":
        return type(a) is int and type(b) in SIZED and 0 <= a <= len(b)
    return type(a) in SIZED and type(b) in SIZED and len(a) == len(b)


PROMPT_RULES = (("sorted", r"sorted (array|list|sequence)"), ("distinct", r"(array|list) of distinct"),
                ("positive", r"(array|list) of positive"), ("nonempty", r"non-empty|non empty"))


def _prompt_ok(rule, args):
    seqs = [a for a in args if type(a) in (list, tuple)]
    if rule == "sorted":
        return all(_sorted(s) for s in seqs)
    if rule == "distinct":
        return all(len({M.canon(x) for x in s}) == len(s) for s in seqs)
    if rule == "positive":
        return all(x > 0 for s in seqs for x in s if type(x) in (int, float))
    return all(len(a) > 0 for a in args if type(a) in (str, list, tuple, set, frozenset, dict))


class Domain:
    def __init__(self, seeds, prompt):
        self.arity = {len(s) for s in seeds}
        self.nodes = [Node([s[i] for s in seeds if i < len(s)]) for i in range(max(self.arity))]
        n = min(self.arity)
        self.relations = [(k, i, j) for k in ("len", "len0", "le", "same") for i in range(n) for j in range(n)
                          if i != j and (k != "same" or i < j) and all(_relation(k, s[i], s[j]) for s in seeds)]
        low = " ".join(prompt.lower().split())
        self.prompt_rules = [r for r, pat in PROMPT_RULES if re.search(pat, low)
                             and all(_prompt_ok(r, s) for s in seeds)]

    def violations(self, args):
        """-> set of rule ids; empty means in domain."""
        bad = set()
        if len(args) not in self.arity:
            return {"D1"}
        for node, x in zip(self.nodes, args):
            node.check(x, bad)
        if any(not _relation(k, args[i], args[j]) for k, i, j in self.relations):
            bad.add("D6")
        bad |= {"prompt:" + r for r in self.prompt_rules if not _prompt_ok(r, args)}
        return bad


# ---------------------------------------------------------------- one task
def new_inputs(task_id, code, name, seeds, prompt):
    """In-domain proposals, then sandbox validation. -> (status, [(args, output)], domain rejections, seeds kept)."""
    dom = Domain([ast.literal_eval(s) for s in seeds], prompt)
    rejected, ok = collections.Counter(), []
    for k, s in enumerate(M.proposals(task_id, seeds, N_GENERATE)):
        bad = dom.violations(ast.literal_eval(s))
        assert not (bad and k < len(seeds)), ("a seed is out of its own domain", task_id, s, bad)
        if bad:
            rejected.update(bad)
        else:
            ok.append(s)
    r = M.sandboxed(M._VALIDATE, dict(code=code, name=name, inputs=ok[:M.N_PROPOSALS], n_seed=len(seeds),
                                      n_keep=M.N_INPUTS, line_call=M.LINE_CALL, line_task=M.LINE_TASK,
                                      cpu_call=M.CPU_CALL), M.GEN_WALL)
    if r is None:
        return "validation_killed", [], dict(rejected), 0
    kept = [(ok[i], out) for i, out in r["ok"]]
    n_seed = sum(i < len(seeds) for i, _ in r["ok"])
    if not kept:
        return "unsupported_reference_output", [], dict(rejected), 0
    return "ok", kept, dict(rejected), n_seed


def funnel(code, name, inputs, shown, ops, toks, pool):
    """V.assess over `inputs` with candidates restricted to `ops`. -> (status, per-op funnel, subtle candidates)."""
    task = dict(M.harness_task(name, inputs, 0), shown=shown)
    eligible = int_pairs(code, name, [a for a, _ in inputs]) if "threshold_shift" in ops else set()
    E.candidates = lambda c, lo=0: all_candidates(c, eligible, ops)
    try:
        a, accepted, log = M.assess_recorded(task, code, toks, pool)
    finally:
        E.candidates = _ORIG_CANDIDATES
    if a["status"] != "ok":
        return a["status"], {}, []
    out = []
    for b in accepted:
        b["classes"] = [c for c in V.CLASSES if V.in_class(c, b)]
        if not b["classes"]:
            continue
        fails = [inputs[i][0] for i, s in enumerate(log[b["code"]]["status"]) if s == "fail"]
        b["fails_only_on_empty_or_zero"] = all(map(M.degenerate, fails))
        b["failing_inputs"] = fails
        out.append(b)
    return "ok", a["funnel"], out


def finish_bugs(tid, bugs):
    """Sec. 2b (c): the blind-read input of each bug; the full failing list is then dropped."""
    for b in bugs:
        b["blind_input"] = min(b.pop("failing_inputs"), key=lambda s: L.sha_text(f"blind-v1|{tid}|{s}"))
    return bugs


def do_task(t, toks, pool):
    """t: {task_id, source, prompt, entry_point, code_ref, seeds, old_inputs (fresh only)} -> record."""
    rec = {k: t[k] for k in ("task_id", "source", "prompt", "entry_point", "code_ref")}
    code, name, seeds, tid = t["code_ref"], t["entry_point"], t["seeds"], t["task_id"]
    st, inputs, rejected, n_seed = new_inputs(tid, code, name, seeds, t["prompt"])
    rec.update(status=st, seeds=seeds, domain_rejections=rejected)
    if st != "ok" or (t["source"] == "mbpp" and n_seed != len(seeds)):
        return dict(rec, status=st if st != "ok" else "unsupported_reference_output")
    rec.update(n_seed_inputs=n_seed, n_inputs=len(inputs), inputs=[list(x) for x in inputs])
    st, fun, bugs = funnel(code, name, inputs, seeds, ALL_OPS, toks, pool)
    if st != "ok":
        return dict(rec, status=st)
    rec.update(funnel=fun, subtle=finish_bugs(tid, bugs))
    if t.get("old_inputs"):                         # new operators on the FIRST funnel's inputs, for old-vs-new
        st, fun, bugs = funnel(code, name, t["old_inputs"], seeds, NEW_OPS, toks, pool)
        assert st == "ok", (tid, st)
        rec.update(funnel_old_inputs=fun, subtle_new_ops_old_inputs=finish_bugs(tid, bugs))
    return rec


# ---------------------------------------------------------------- the two pools
def fresh_tasks():
    """The 524 post-disjointness tasks of the first funnel (its file, pinned by sha)."""
    assert L.sha_file(V1_POOL) == V1_SHA, "first funnel pool changed"
    v1 = json.load(open(V1_POOL))["tasks"]
    out, not_assessed = [], {}
    for t in v1:
        if t["status"] != "ok":
            not_assessed[str(t["task_id"])] = t["status"]
            continue
        seeds = [a for a, _ in t["inputs"][:t["n_seed"]]]
        out.append(dict(task_id=t["task_id"], source="mbpp", prompt=t["prompt"], entry_point=t["entry_point"],
                        code_ref=t["code_ref"], seeds=seeds, old_inputs=[tuple(x) for x in t["inputs"]],
                        old_subtle=t["subtle_candidates"]))
    return out, v1, not_assessed


def used_tasks():
    """HumanEval+ (163) and usable MBPP+ (376), each with its held-out flag. -> (tasks, not assessed {key: why})."""
    out, skipped, ids = [], {}, []
    for it in X.load_items("HEP"):
        tid = it["task_id"]
        ids.append(("humanevalplus", tid))
        if not it["n_shown_examples"]:
            skipped[("humanevalplus", tid)] = "no_examples"
            continue
        raw = X.example_inputs(tid, it["entry_point"], it["stripped_examples"])
        try:
            seeds = list(dict.fromkeys(M.canon(ast.literal_eval(s)) for s in raw))
        except (ValueError, SyntaxError, TypeError):
            skipped[("humanevalplus", tid)] = "unsupported_example_args"
            continue
        out.append(dict(task_id=tid, source="humanevalplus", prompt=it["prompt"], entry_point=it["entry_point"],
                        code_ref=M.clean_code(it["code_ref"]), seeds=seeds))
    for r in L.load_mbpp():
        tid, name = r["task_id"], L.function_name(r)
        ids.append(("mbppplus", tid))
        code = M.clean_code(r["code"])
        st, seeds = M.seed_args(dict(test_list=r["test_list"], test_setup_code="\n".join(r["test_imports"])),
                                code, name)
        if st != "ok":
            skipped[("mbppplus", tid)] = st
            continue
        out.append(dict(task_id=tid, source="mbppplus", prompt=M.description(r["prompt"]), entry_point=name,
                        code_ref=code, seeds=seeds, asserts=r["test_list"]))
    ranked = sorted(ids, key=lambda k: L.sha_text(f"used-holdout-v1|{k[0]}|{k[1]}"))
    held = set(ranked[:len(ranked) // 3])
    for t in out:
        t["heldout"] = (t["source"], t["task_id"]) in held
    return out, skipped, len(ids), len(held)


def paper_c_roles():
    d = os.path.join(L.ROOT, "data", "paper_c")
    pool = {i["task_id"] for i in json.load(open(os.path.join(d, "pool.json")))["items"]}
    design = json.load(open(os.path.join(d, "design_block.json")))["block"]
    design = {x["task_id"] if isinstance(x, dict) else x for x in design}
    assert design <= pool and len(pool) == 272 and len(design) == 40, (len(pool), len(design))
    return {i: ("design" if i in design else "sealed_confirm") for i in pool}


# ---------------------------------------------------------------- counting
def keep(bugs, drop_degenerate=True, ops=ALL_OPS):
    return [b for b in bugs if b["operator"] in ops and not (drop_degenerate and b["fails_only_on_empty_or_zero"])]


def picks(bugs):
    """V.pick over the kept candidates -> {class: bug}."""
    return V.pick(bugs)


def frac(k, n):
    return dict(k=k, n=n, fraction=k / n if n else None, clopper_pearson_95=V.cp_interval(k, n) if n else None)


def operator_table(recs, key, fkey, ops):
    """Per operator: the filter funnel, subtle candidates and tasks after rule (a)."""
    out = {}
    have = {r["task_id"]: {b["operator"] for b in keep(r[key])} for r in recs if key in r}
    consumer = collections.Counter()
    for r in recs:
        if key in r:
            p = picks(keep(r[key]))
            if p:
                consumer[p[next(c for c in V.CLASSES if c in p)]["operator"]] += 1
    for o in ops:
        row = {k: sum(r[fkey].get(o, {}).get(k, 0) for r in recs if fkey in r) for k in V.FILTERS}
        cands = [b for r in recs if key in r for b in r[key] if b["operator"] == o]
        row.update(subtle_candidates=len(cands), subtle_after_empty_zero=len(keep(cands)),
                   tasks_with_a_bug=sum(o in s for s in have.values()),
                   tasks_only_from_this_operator=sum(s == {o} for s in have.values()),
                   consumer_bug_is_this_operator=consumer[o])
        out[o] = row
    return out


def counts(bug_lists):
    """[per-task subtle candidate list] -> tasks with a bug before / after rule (a), by class, and without guards."""
    after = [keep(b) for b in bug_lists]
    p = [picks(b) for b in after]
    return dict(tasks_before_empty_zero=sum(bool(b) for b in bug_lists), tasks_after_empty_zero=sum(map(bool, after)),
                tasks_with_class_after={c: sum(c in x for x in p) for c in V.CLASSES},
                tasks_after_without_guard_ops=sum(bool(keep(b, ops=ALL_OPS[:-2])) for b in bug_lists))


# ---------------------------------------------------------------- blind sheet (sec. 2b (c) and addendum)
QUANTITY = r"\bnth\b|n'th|\bterm\b|number of|area|volume|perimeter|surface"


def make_control(rule, task, args):
    """One edit of `args` that violates exactly `rule` of the task's domain, or None."""
    dom = Domain([ast.literal_eval(s) for s in task["seeds"]], task["prompt"])
    low = task["prompt"].lower()
    if rule == "D3" and not re.search(QUANTITY, low):
        return None
    if rule == "D7" and "sorted" not in low:
        return None
    for i, x in enumerate(args):
        tries = []
        if rule == "D2" and type(x) is int:
            tries = ["abc"]
        elif rule == "D2" and type(x) is str:
            tries = [7]
        elif rule == "D3" and type(x) is int and x > 0:
            tries = [-x]
        elif rule == "D6" and type(x) is int and any(k == "len" and a == i for k, a, _ in dom.relations):
            tries = [x + 2, x + 3]
        elif rule == "D7" and type(x) in (list, tuple):
            tries = [type(x)(reversed(x))]
        elif rule == "D8" and type(x) in (list, tuple) and len(x) > 1 and all(type(r) in (list, tuple) for r in x):
            tries = [type(x)([type(x[0])(list(x[0]) + [x[0][0]])] + list(x[1:]))] if x[0] else []
        elif rule == "D5" and type(x) is str and x and len(dom.nodes[i].chars) <= 2:
            tries = [x[:-1] + c for c in "27xq" if c not in dom.nodes[i].chars]
        for new in tries:
            y = tuple(args[:i]) + (new,) + tuple(args[i + 1:])
            if dom.violations(y) == {rule}:
                return y
    if rule == "D1":
        y = tuple(args) + (args[-1],)
        return y if dom.violations(y) == {"D1"} else None
    return None


def call_text(name, args_repr):
    return f"{name}({', '.join(M.canon(a) for a in ast.literal_eval(args_repr))})"


def blind_sheet(recs, asserts):
    """recs: fresh records; asserts: {task_id: test_list}. -> (markdown, key)."""
    kept = sorted((r for r in recs if "subtle" in r and keep(r["subtle"])),
                  key=lambda r: L.sha_text(f"blind-v1|{r['task_id']}"))
    items = []

    def bug_of(r):
        p = picks(keep(r["subtle"]))
        cls = next(c for c in V.CLASSES if c in p)
        return cls, p[cls]

    for r in kept[:N_SHEET]:
        cls, b = bug_of(r)
        items.append(dict(rec=r, input=b["blind_input"], control=None, cls=cls, bug=b))
    used = set()
    for rule in ("D2", "D3", "D6", "D7", "D8", "D5"):
        for attempt in (rule, "D1"):
            found = None
            for r in kept[N_SHEET:]:
                if r["task_id"] in used:
                    continue
                cls, b = bug_of(r)
                y = make_control(attempt, r, ast.literal_eval(b["blind_input"]))
                if y is not None:
                    found = dict(rec=r, input=M.canon(y), control=attempt, cls=cls, bug=b)
                    break
            if found:
                used.add(found["rec"]["task_id"])
                items.append(found)
                break
    items.sort(key=lambda x: L.sha_text(f"blind-mix-v1|{x['rec']['task_id']}"))
    md = ["# Input check", "",
          "Each item gives a programming task, its examples, and one call of the function. Judge only whether that "
          "call's input is one the task, as described by its text and examples, is meant to handle.", "",
          "Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.", ""]
    key = []
    for n, x in enumerate(items, 1):
        r = x["rec"]
        md += [f"## Item {n}", "", r["prompt"], "", "```python", *asserts[r["task_id"]], "```", "",
               "Call:", "", "```python", call_text(r["entry_point"], x["input"]), "```", "",
               "In contract? (IN / OUT / UNSURE):", ""]
        key.append(dict(item=n, task_id=r["task_id"], kind="control" if x["control"] else "kept_bug",
                        violated_rule=x["control"], bug_sha=x["bug"]["sha"], operator=x["bug"]["operator"],
                        cls=x["cls"], input=x["input"]))
    return "\n".join(md), key


# ---------------------------------------------------------------- build
def write_gz(path, obj):
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as g:
        g.write((json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode())
    with open(path + ".tmp", "wb") as f:
        f.write(buf.getvalue())
    os.replace(path + ".tmp", path)


def read_gz(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def write_text(path, text):
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def run_tasks(tasks, cdir, toks, pool, label, t0):
    recs = []
    for k, t in enumerate(tasks, 1):
        path = os.path.join(cdir, f"{t['source']}-{str(t['task_id']).replace('/', '_')}.json")
        if os.path.exists(path):
            rec = json.load(open(path))
        else:
            L.write_json(path, do_task(t, toks, pool))
            rec = json.load(open(path))
        recs.append(rec)
        if k % 20 == 0:
            n = sum(bool(keep(r.get("subtle", []))) for r in recs)
            print(f"{label} {k}/{len(tasks)}, {n} kept, {time.time() - t0:.0f}s", flush=True)
    return recs


def build(cache, limit=None, shard=None):
    outs = (FRESH_OUT, USED_OUT, FUNNEL_OUT, SHEET_OUT, KEY_OUT)
    assert limit or shard or not any(map(os.path.exists, outs)), "refusing to overwrite"
    t0 = time.time()
    toks = {m: L.load_tokenizer(m) for m in L.MODELS}
    deps = {os.path.basename(m.__file__): L.sha_file(m.__file__) for m in (V, M, E, X, SB, L)}
    me = L.sha_file(os.path.abspath(__file__))
    cdir = os.path.join(cache, L.sha_text(me + json.dumps(deps, sort_keys=True))[:12])
    os.makedirs(cdir, exist_ok=True)
    fresh, v1, not_assessed = fresh_tasks()
    used, skipped, n_used, n_held = used_tasks()
    with ThreadPoolExecutor(WORKERS) as pool:
        if shard:                                   # cache warming only (several processes); writes no output
            i, n = shard
            run_tasks((fresh + used)[i::n], cdir, toks, pool, f"shard{i}", t0)
            return [], []
        frecs = run_tasks(fresh[:limit], cdir, toks, pool, "fresh", t0)
        urecs = run_tasks(used[:limit], cdir, toks, pool, "used", t0)
    if limit:
        return frecs, urecs

    old_bugs = {t["task_id"]: t["old_subtle"] for t in fresh}
    configs = dict(
        old_inputs_old_operators=counts([old_bugs[r["task_id"]] for r in frecs]),
        old_inputs_all_operators=counts([old_bugs[r["task_id"]] + [
            b for b in r.get("subtle_new_ops_old_inputs", [])] for r in frecs]),
        new_inputs_old_operators=counts([keep(r.get("subtle", []), False, OLD_OPS) for r in frecs]),
        new_inputs_all_operators=counts([r.get("subtle", []) for r in frecs]))
    n_ok = sum(r["status"] == "ok" for r in frecs)
    final = configs["new_inputs_all_operators"]["tasks_after_empty_zero"]
    roles = paper_c_roles()
    for r, t in zip(urecs, used):
        r["heldout"] = t["heldout"]
        r["paper_c_role"] = roles.get(t["task_id"], "not_in_pool") if t["source"] == "mbppplus" else None

    def used_count(flt):
        rs = [r for r in urecs if flt(r)]
        return dict(assessed=len(rs), **counts([r.get("subtle", []) for r in rs]))

    used_counts = dict(
        all=used_count(lambda r: True), calibration=used_count(lambda r: not r["heldout"]),
        heldout=used_count(lambda r: r["heldout"]),
        calibration_without_sealed_paper_c=used_count(lambda r: not r["heldout"] and r["paper_c_role"] != "sealed_confirm"),
        heldout_without_sealed_paper_c=used_count(lambda r: r["heldout"] and r["paper_c_role"] != "sealed_confirm"),
        by_source={s: {half: used_count(lambda r: r["source"] == s and r["heldout"] == h)
                       for half, h in (("calibration", False), ("heldout", True))}
                   for s in ("humanevalplus", "mbppplus")})

    body = dict(note="Bank v5 v2 fresh pool (sec. 2b); dataset code and mechanical mutants only", tasks=frecs)
    write_gz(FRESH_OUT, body)
    write_gz(USED_OUT, dict(note="Already-used HumanEval+ / MBPP+ calibration pool; never CONFIRM", tasks=urecs))
    asserts = {r["task_id"]: r["test_list"] for r in M.load_full()[0]}
    md, key = blind_sheet(frecs, asserts)
    write_text(SHEET_OUT, md)
    L.write_json(KEY_OUT, dict(note="NOT FOR THE BLIND READER", sheet_sha256=L.sha_file(SHEET_OUT), items=key))

    rej = lambda rs: dict(sum((collections.Counter(r.get("domain_rejections", {})) for r in rs),
                              collections.Counter()).most_common())
    nin = lambda rs: M.quantiles([r["n_inputs"] for r in rs if "n_inputs" in r])
    L.write_json(FUNNEL_OUT, dict(
        lane="CPU build, no model", readings=READINGS + M.READINGS[1:9],
        settings=dict(n_generate=N_GENERATE, n_validate=M.N_PROPOSALS, n_inputs=M.N_INPUTS, workers=WORKERS,
                      line_call=M.LINE_CALL, line_task=M.LINE_TASK, mutant_case_cpu_s=V.CASE_S, mutant_wall_s=V.WALL_S,
                      max_token_delta=V.MAX_DELTA, rare_coverage=V.RARE_COVERAGE, rare_fail=V.RARE_FAIL,
                      operators=list(ALL_OPS), boundary_ops=list(V.BOUNDARY_OPS), seed=M.SEED,
                      sandbox="b8p0_sandbox.run_child (sandbox-exec deny-default, rlimits, RSS watchdog, python -I)"),
        fresh=dict(tasks=len(frecs) + len(not_assessed), not_assessed_first_funnel=len(not_assessed),
                   status=dict(collections.Counter(r["status"] for r in frecs)), assessed=n_ok, configs=configs,
                   final_confirm_n=final, final_fraction_of_assessed=frac(final, n_ok),
                   by_operator_new_inputs=operator_table(frecs, "subtle", "funnel", ALL_OPS),
                   new_operators_on_old_inputs=operator_table(frecs, "subtle_new_ops_old_inputs", "funnel_old_inputs",
                                                              NEW_OPS),
                   domain_rejections_by_rule=rej(frecs), n_inputs=nin(frecs)),
        used=dict(tasks=n_used, heldout_tasks=n_held, not_assessed=dict(collections.Counter(skipped.values())),
                  status=dict(collections.Counter(r["status"] for r in urecs)), counts=used_counts,
                  by_operator=operator_table(urecs, "subtle", "funnel", ALL_OPS),
                  domain_rejections_by_rule=rej(urecs), n_inputs=nin(urecs)),
        blind=dict(items=len(key), kept_bug_items=sum(k["kind"] == "kept_bug" for k in key),
                   control_items=sum(k["kind"] == "control" for k in key),
                   control_rules=sorted(k["violated_rule"] for k in key if k["violated_rule"])),
        shas=dict(deps, **{"bank_v5_v2.py": me, "v1_pool": V1_SHA},
                  **{os.path.basename(p): L.sha_file(p) for p in (FRESH_OUT, USED_OUT, SHEET_OUT, KEY_OUT)}),
        runtime_s=round(time.time() - t0, 1), load_average_at_end=list(os.getloadavg())))
    return frecs, urecs


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--limit", type=int, help="smoke run on the first N tasks of each pool; writes no output file")
    ap.add_argument("--shard", help="i/n: fill the per-task cache for every n-th task; writes no output file")
    a = ap.parse_args(argv)
    res = build(a.cache, a.limit, tuple(map(int, a.shard.split("/"))) if a.shard else None)
    if a.limit:
        for recs in res:
            for r in recs:
                b = r.get("subtle", [])
                print(r["source"], r["task_id"], r["status"], r.get("n_inputs"), r.get("domain_rejections"),
                      sorted(collections.Counter(x["operator"] for x in keep(b)).items()))


if __name__ == "__main__":
    main()
