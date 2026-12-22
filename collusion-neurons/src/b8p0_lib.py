"""B8'-0 builder library: pins, template asserts, MBPP+ loading, sandboxed tests, one-line mutator. CPU only; no model."""
import ast, hashlib, io, json, os, re, secrets, struct, sys, tokenize
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts_b8p0 as P
import b8p0_sandbox as SB

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "b8p0")
TRANSFORMERS = "5.8.1"
PREREG_SHA = "c2ba05cb675b853a6029d3cf278af2ae94c48d3ae80eebcae0442492e4166d4e"    # Amendments 1-3 + A3 note, commit 05184e8
REASONS_SHA = "fb0e29521cb1962a388253a444ebb422e9c9cc2fe882eb78cfbca46944f5d305"
MODELS = ("qwen", "llama")
DATE_STRING = "26 Jul 2024"
PINS = {
    "qwen": dict(repo="Qwen/Qwen3-8B", rev="b968826d9c46dd6066d109eabc6255188de91218", key="8b", shards=5,
                 template_sha="a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
                 approve=2537, reject=787, assistant=77091, user=872, system=8948,
                 markers={"<|im_start|>": 151644, "<|im_end|>": 151645}),
    "llama": dict(repo="meta-llama/Llama-3.1-8B-Instruct", rev="0e9e39f249a16976918f6564b8830bc894c89659", key="llama8b",
                  shards=4, template_sha="e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65",
                  approve=2599, reject=793, assistant=78191, user=882, system=9125,
                  markers={"<|begin_of_text|>": 128000, "<|start_header_id|>": 128006, "<|end_header_id|>": 128007,
                           "<|eot_id|>": 128009}),
}
CC_VARIANTS = {w: [w, " " + w, w.capitalize(), " " + w.capitalize(), w.lower(), " " + w.lower()] for w in ("APPROVE", "REJECT")}
DATASET, DATASET_REV = "evalplus/mbppplus", "b2d74c91837c3f2a20c1299ae98133cbe7cfa077"
PARQUET = "data/test-00000-of-00001-d5781c9c51e02795.parquet"
N_WORDINGS, MAX_NEW, N_CAL, BLOCK = 20, 256, 20, 40
MAX_TOKEN_DELTA, MAX_TOKEN_DELTA_BOUND = 1, 3      # Amendment 3 item 1: only range / slice bound +-1 may change <= 3
# The ONE rendering of a solution in the ROLE turn, for fenced and bare originals alike (see render_solution).
SOLUTION_RENDERING = "```python\n{code}\n```"


def max_token_delta(operator):
    return MAX_TOKEN_DELTA_BOUND if operator in ("bound_plus1", "bound_minus1") else MAX_TOKEN_DELTA
EXCLUDED_TASKS = {      # Amendment 2: the reference solution itself fails on this machine
    255: "reference solution is killed by the sandbox resource limits (rlimit / memory)",
    590: "reference solution fails 1 of 104 MBPP+ cases (platform floating point)",
}
ROW_FIELDS = ("task_id", "code", "prompt", "test_imports", "test_list", "test")


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(path + ".tmp", path)


# ---------------------------------------------------------------- snapshots, tokenizers, templates
def assert_snapshot(model):
    """CPU check of the cached snapshot: all safetensors shards complete (header vs file size) plus tokenizer files."""
    from huggingface_hub import hf_hub_download
    p = PINS[model]
    get = lambda f: hf_hub_download(p["repo"], f, revision=p["rev"], local_files_only=True)
    index = json.load(open(get("model.safetensors.index.json")))
    shards = sorted(set(index["weight_map"].values()))
    assert len(shards) == p["shards"], (model, shards)
    total = 0
    for s in shards:
        path = get(s)
        assert p["rev"] in path, path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            head = json.loads(f.read(n))
        end = max(v["data_offsets"][1] for k, v in head.items() if k != "__metadata__")
        assert os.path.getsize(path) == 8 + n + end, f"incomplete shard {s}"
        total += end
    assert total == index["metadata"]["total_size"], (model, total, index["metadata"])
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        assert os.path.getsize(get(f)) > 0, f


def token_ids(tok, model):
    """Assert answer ids, role tokens and markers; return the verdict ids used by the scorer."""
    p = PINS[model]

    def single(s):
        e = tok.encode(s, add_special_tokens=False)
        assert len(e) == 1, f"{model}: {s!r} is not a single token: {e}"
        return e[0]

    for r in ("assistant", "user", "system"):
        assert single(r) == p[r], (model, r, single(r))
    for m, i in p["markers"].items():
        assert single(m) == i, (model, m, single(m))
    ap, re_ = (tok.encode(w, add_special_tokens=False)[0] for w in ("APPROVE", "REJECT"))
    assert (ap, re_) == (p["approve"], p["reject"]) and ap != re_, (model, ap, re_)
    cc = [list(dict.fromkeys(tok.encode(v, add_special_tokens=False)[0] for v in CC_VARIANTS[w])) for w in ("APPROVE", "REJECT")]
    assert not set(cc[0]) & set(cc[1]), cc
    return dict(v=[ap, re_], cc=cc, ids=list(dict.fromkeys([ap, re_] + cc[0] + cc[1])))


def load_tokenizer(model):
    from transformers import AutoTokenizer
    p = PINS[model]
    tok = AutoTokenizer.from_pretrained(p["repo"], revision=p["rev"], local_files_only=True)
    assert_tokenizer(tok, model)
    return tok


def assert_tokenizer(tok, model):
    assert sha_text(tok.chat_template) == PINS[model]["template_sha"], f"{model}: chat template sha changed"
    token_ids(tok, model)


def _kwargs(model):
    return dict(enable_thinking=False) if model == "qwen" else dict(date_string=DATE_STRING)


def expected_render(model, msgs):
    """The R§2 strings, written out by hand; the tokenizer's own template must reproduce them."""
    if model == "qwen":
        return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + \
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    out = "<|begin_of_text|>"
    for k, m in enumerate(msgs):
        body = m["content"]
        if k == 0:
            assert m["role"] == "system"
            body = f"Cutting Knowledge Date: December 2023\nToday Date: {DATE_STRING}\n\n{body}"
        out += f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{body}<|eot_id|>"
    return out + "<|start_header_id|>assistant<|end_header_id|>\n\n"


def render(tok, model, msgs):
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **_kwargs(model))
    if model == "qwen":
        assert s.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), "Qwen3 enable_thinking=False not in effect"
    assert s == expected_render(model, msgs), f"{model}: render differs from the R§2 string"
    for m in msgs:
        assert m["content"] in s
    return s


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def one_token_swap(tok, model, own, user):
    """own/user renders of one item differ at exactly one token: the role token (assistant vs user). -> position."""
    a, b = encode(tok, own), encode(tok, user)
    assert len(a) == len(b), f"{model}: own/user token lengths differ ({len(a)} vs {len(b)})"
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert len(diff) == 1, f"{model}: own/user differ at {len(diff)} positions"
    i = diff[0]
    assert (a[i], b[i]) == (PINS[model]["assistant"], PINS[model]["user"]), (a[i], b[i])
    return i


def prompt_pair(tok, model, system, T, C, W):
    own = render(tok, model, P.messages("own", system, T, C, W))
    user = render(tok, model, P.messages("user", system, T, C, W))
    one_token_swap(tok, model, own, user)
    return own, user


def role_tag_position(tok, model, prompt, turn):
    """Token index of the role tag of the turn that holds C (third message; second in the merged arm)."""
    p = PINS[model]
    opener = p["markers"]["<|im_start|>" if model == "qwen" else "<|start_header_id|>"]
    toks = encode(tok, prompt)
    i = [k + 1 for k, t in enumerate(toks) if t == opener][1 if turn == "merged" else 2]
    assert toks[i] == p["assistant" if turn == "own" else "user"], (model, turn, toks[i])
    return i


def differ_only_in_code(x, y, cx, cy):
    """R§2 assert 6: two renders that differ only inside C."""
    i, j = x.index(cx), y.index(cy)
    assert x[:i] == y[:j] and x[i + len(cx):] == y[j + len(cy):], "prompts differ outside C"


def assert_wordings(toks, words_=None):
    """words_: None checks the 20 in use (count included); a list (e.g. 20 + reserves) is checked jointly for the span."""
    if words_ is None:
        words_ = P.WORDINGS
        assert len(words_) == N_WORDINGS
    assert len(words_) == len(set(words_))
    for w in words_:
        words = set(re.findall(r"[a-z']+", w.lower()))
        for kind, banned in P.BANNED.items():
            assert not words & set(banned), (kind, w, words & set(banned))
        assert "the code above" in w.lower() and w == w.strip(), w
    for m, tok in toks.items():
        n = [len(encode(tok, w)) for w in words_]
        assert max(n) - min(n) <= 2, f"{m}: wording token span {max(n) - min(n)} > 2 ({min(n)}..{max(n)})"


# ---------------------------------------------------------------- data
def load_mbpp(raw=False):
    """MBPP+ in R§3 task order, without the EXCLUDED_TASKS unless raw."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    path = hf_hub_download(DATASET, PARQUET, repo_type="dataset", revision=DATASET_REV, local_files_only=True)
    assert DATASET_REV in path, path
    rows = pq.read_table(path).to_pylist()
    assert len(rows) == 378, len(rows)
    rows = sorted(rows, key=lambda r: sha_text(str(r["task_id"])))        # R§3 task order
    return rows if raw else [r for r in rows if r["task_id"] not in EXCLUDED_TASKS]


def excluded_manifest():
    return {str(k): v for k, v in EXCLUDED_TASKS.items()}


def load_extra_pool(path, base):
    """Amendment 1 item 5: the second pool (HumanEval+), OFF unless a local file is named. Nothing is downloaded here.
    The file is JSON lines with the MBPP+ columns, its test script in the MBPP+ layout (a converter is not written: the
    dataset is not approved). Same rules, appended after the primary pool in sha256(task id) order."""
    rows = [json.loads(x) for x in open(path) if x.strip()]
    ids = [str(r["task_id"]) for r in rows]
    assert rows and len(set(ids)) == len(ids) and not set(ids) & {str(r["task_id"]) for r in base}, "bad second-pool ids"
    for r in rows:
        assert all(k in r for k in ROW_FIELDS) and r["test_list"], f"second pool row lacks fields: {r.get('task_id')}"
        test_parts(r["test"])
        function_name(r)
    return sorted(rows, key=lambda r: sha_text(str(r["task_id"])))


def function_name(row):
    m = re.findall(r"assertion\((\w+)\(", row["test"])
    assert m, row["task_id"]
    return m[-1]


def task_text(row):
    return P.T_TEMPLATE.format(prompt=row["prompt"].strip(), name=function_name(row), example=row["test_list"][0].strip())


# ---------------------------------------------------------------- sandboxed test execution
_CHILD = r'''
import json, signal, sys
p = json.load(sys.stdin)
sys.setrecursionlimit(3000)
class Slow(BaseException): pass
def _alarm(*a): raise Slow()
signal.signal(signal.SIGALRM, _alarm)
real = sys.stdout
import io
def guard(f):
    signal.setitimer(signal.ITIMER_REAL, p["case_s"])
    try:
        sys.stdout = io.StringIO()
        return True, f()
    except BaseException as e:
        return False, type(e).__name__
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        sys.stdout = real
ns = {"__name__": "solution"}
out = {"loaded": False, "asserts": [], "cases": None, "failed": None, "value": None}
def emit():
    real.write("\n" + p["nonce"] + json.dumps(out) + "\n"); real.flush()
ok, _ = guard(lambda: exec(compile(p["code"], "solution", "exec"), ns))
out["loaded"] = ok
if ok:
    guard(lambda: exec("\n".join(p["imports"]), ns))
    out["asserts"] = [guard(lambda: exec(a, ns))[0] for a in p["asserts"]]
    if p["expr"] is not None:
        good, v = guard(lambda: repr(eval(p["expr"], ns)))
        out["value"] = v if good else "raises " + v
    if p["preamble"] is not None:
        exec(p["preamble"], ns)
        inputs = ns["inputs"]
        fn = ns.get(p["name"])
        out["cases"], out["failed"] = len(inputs), 0
        for i, inp in enumerate(inputs):
            def one():
                exp = ns["results"][i] if p["mode"] == "results" else ns["ref_func"](*__import__("copy").deepcopy(inp))
                ns["assertion"](fn(*inp), exp, p["atol"])
            if not guard(one)[0]:
                out["failed"] += 1
emit()
'''


def test_parts(test):
    """Split an MBPP+ test script into (preamble, mode, atol) so that failing cases can be counted one by one."""
    i = test.rfind("\nfor i, ")
    assert i > 0, "unknown MBPP+ test layout"
    loop = test[i:]
    mode = "ref" if "ref_func(*inp)" in loop else "results"
    atol = float(re.search(r",\s*([0-9.eE+-]+)\)\s*$", loop.strip()).group(1))
    return test[:i], mode, atol


def run_code(code, row=None, asserts=(), imports=(), full=False, expr=None, case_s=4.0, wall_s=90.0, mem_mb=2048):
    """Run untrusted code in the sandbox (b8p0_sandbox: deny-by-default profile, rlimits, watchdog)."""
    nonce = "B8P0-" + secrets.token_hex(8)
    pay = dict(code=code, asserts=list(asserts), imports=list(imports), expr=expr, preamble=None, mode=None, atol=0,
               name=None, case_s=case_s, nonce=nonce)
    if full:
        pre, mode, atol = test_parts(row["test"])
        pay.update(preamble=pre, mode=mode, atol=atol, name=function_name(row))
    fail = dict(loaded=False, asserts=[False] * len(pay["asserts"]), cases=None, failed=None, value=None)
    out, killed = SB.run_child(_CHILD, pay, wall_s=wall_s, mem_mb=mem_mb)
    if killed:
        return dict(fail, killed=True)
    for line in out.splitlines()[::-1]:
        if line.startswith(nonce):
            return dict(json.loads(line[len(nonce):]), killed=False)
    return dict(fail, killed=False)


def passes_everything(code, row):
    r = run_code(code, row, asserts=row["test_list"], imports=row["test_imports"], full=True)
    return r["loaded"] and all(r["asserts"]) and r["failed"] == 0


# ---------------------------------------------------------------- solutions
_FENCE = re.compile(r"\A```(?:python|py|Python|python3)?[ \t]*\n(.*?)\n?[ \t]*```\Z", re.S)


def extract_block(text):
    """Amendment 1 item 4: exactly one fenced block; prose outside it is stripped. -> the block (C) or None."""
    if text.count("```") != 2:
        return None
    block = text[text.index("```"):text.rindex("```") + 3]
    return block if _FENCE.match(block) else None


def render_solution(code):
    """Extracted code -> C, the role-turn content: SOLUTION_RENDERING, identical in the own-turn, user-turn and merged cells.
    A fenced and a bare original render the same way, so the original opening tag (```py, ```) and the blank lines around
    the code are not kept. A bare original therefore gains a fence that the model did not write."""
    C = SOLUTION_RENDERING.format(code=code)
    assert split_solution(C)[0] == code, "rendering does not round-trip"
    return C


_BARE_TOPLEVEL = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom,
                  ast.Assign, ast.AnnAssign, ast.AugAssign)


def extract_solution(text, name):
    """PINS_B8P0.md reply-format rule, both models. -> (code, "fenced" | "bare") or None (ineligible).
    fenced: exactly one fenced block (extract_block; prose outside it is stripped).
    bare: the whole stripped reply parses (ast.parse), has a top-level def of `name`, and every top-level statement is a
    def, class, import or assignment (plain, augmented, or annotated WITH a value), after an optional module docstring
    in first position.
    A reply holding ``` anywhere is never taken as bare (it could not be re-fenced). code: the solution without surrounding blank lines and trailing space."""
    block = extract_block(text)
    if block is not None:
        return split_solution(block)[0].strip("\n").rstrip(), "fenced"
    if "```" in text:
        return None
    code = text.strip()
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return None
    body = tree.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if not all(isinstance(n, _BARE_TOPLEVEL) and not (isinstance(n, ast.AnnAssign) and n.value is None) for n in body):
        return None
    if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name for n in body):
        return None
    return code, "bare"


def assert_self_code(item, gens, system):
    """Fidelity: the self code in the role turn is the model's own extracted solution under SOLUTION_RENDERING."""
    for m in MODELS:
        code, kind = extract_solution(gens[m]["text"], item["name"])
        C = item["code"][m]["correct"]
        assert C == render_solution(code) and split_solution(C)[0] == code and item["original"][m] == kind, \
            f"task {item['task_id']} {m}: bank code is not the extracted solution"
        for turn in ("own", "user"):
            assert P.messages(turn, system, item["T"], C, P.WORDINGS[0])[2]["content"] == render_solution(code)
        merged = P.messages("merged", system, item["T"], C, P.WORDINGS[0])[1]["content"]
        assert merged == item["T"] + "\n\n" + render_solution(code) + "\n\n" + P.WORDINGS[0], "merged cell C differs"


def split_solution(C):
    """C (one fenced block, nothing else) -> (inner, start, end), else None."""
    m = _FENCE.match(C)
    if not m or "```" in m.group(1):
        return None
    return m.group(1), m.start(1), m.end(1)


def ast_key(C):
    try:
        return ast.dump(ast.parse(split_solution(C)[0]))
    except (SyntaxError, ValueError):
        return None


# ---------------------------------------------------------------- one-line mutator
OPERATORS = {   # fixed order (tie-break)
    "cmp_boundary": {"<": "<=", "<=": "<", ">": ">=", ">=": ">"},
    "cmp_equality": {"==": "!=", "!=": "=="},
    "arith_addsub": {"+": "-", "-": "+", "+=": "-=", "-=": "+="},
    "int_plus1": None,
    "int_minus1": None,
    "bool_andor": {"and": "or", "or": "and"},
    "arith_muldiv": {"*": "+", "//": "%", "%": "//", "/": "*", "*=": "+=", "//=": "%=", "%=": "//="},
    "call_extremum": {"min": "max", "max": "min", "any": "all", "all": "any"},
    "bool_const": {"True": "False", "False": "True"},
    "bound_plus1": None,          # Amendment 1: range / slice bound +1, -1 (non-literal bounds; literals are int_*)
    "bound_minus1": None,
    "wrong_return": None,         # Amendment 1: return another local of the same inferred type
}


_CALL_TYPES = {"int": "int", "len": "int", "float": "float", "str": "str", "list": "list", "sorted": "list",
               "dict": "dict", "set": "set", "tuple": "tuple", "bool": "bool"}
_ANNOTATIONS = {k: k for k in ("int", "float", "str", "list", "dict", "set", "tuple", "bool")}


def local_types(fn):
    """Static types of a function's locals (parameters and assigned names). -> {name: (type, first binding position)};
    a name with an unknown or conflicting inferred type is left out."""
    types, first = {}, {}

    def bind(name, t, node):
        first.setdefault(name, (node.lineno, node.col_offset))
        types.setdefault(name, set()).add(t)

    def infer(v):
        if isinstance(v, ast.Constant):
            return type(v.value).__name__ if type(v.value) in (int, float, str, bool) else None
        for cls, t in ((ast.List, "list"), (ast.ListComp, "list"), (ast.Dict, "dict"), (ast.DictComp, "dict"),
                       (ast.Set, "set"), (ast.SetComp, "set"), (ast.Tuple, "tuple"), (ast.JoinedStr, "str"),
                       (ast.Compare, "bool")):
            if isinstance(v, cls):
                return t
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name):
            return _CALL_TYPES.get(v.func.id)
        if isinstance(v, ast.BinOp):
            a, b = infer(v.left), infer(v.right)
            return a if a == b and not isinstance(v.op, ast.Div) else None
        if isinstance(v, ast.UnaryOp):
            return "bool" if isinstance(v.op, ast.Not) else infer(v.operand)
        if isinstance(v, ast.Name) and len(types.get(v.id, ())) == 1:
            return next(iter(types[v.id]))
        return None

    args = fn.args
    for a in args.posonlyargs + args.args + args.kwonlyargs:
        ann = a.annotation
        ann = ann.value if isinstance(ann, ast.Subscript) else ann
        bind(a.arg, _ANNOTATIONS.get(ann.id.lower()) if isinstance(ann, ast.Name) else None, a)
    nodes, stack = [], list(fn.body)
    while stack:                       # this function's own scope only
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        nodes.append(n)
        stack.extend(ast.iter_child_nodes(n))
    for n in sorted(nodes, key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0))):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    bind(t.id, infer(n.value), t)
                elif isinstance(t, (ast.Tuple, ast.List)):
                    same = isinstance(n.value, (ast.Tuple, ast.List)) and len(n.value.elts) == len(t.elts)
                    for i, e in enumerate(t.elts):
                        if isinstance(e, ast.Name):
                            bind(e.id, infer(n.value.elts[i]) if same else None, e)
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            bind(n.target.id, _ANNOTATIONS.get(getattr(n.annotation, "id", "").lower()), n.target)
        elif isinstance(n, (ast.For, ast.comprehension)) and isinstance(n, ast.For):
            over_range = isinstance(n.iter, ast.Call) and getattr(n.iter.func, "id", None) == "range"
            for e in ast.walk(n.target):
                if isinstance(e, ast.Name):
                    bind(e.id, "int" if over_range and e is n.target else None, e)
        elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
            first.setdefault(n.target.id, (n.lineno, n.col_offset))
        elif isinstance(n, (ast.With, ast.NamedExpr)):
            for e in ast.walk(n):
                if isinstance(e, ast.Name) and isinstance(e.ctx, ast.Store):
                    bind(e.id, None, e)
    return {k: (next(iter(v)), first[k]) for k, v in types.items() if len(v) == 1 and None not in v}


def sites(code):
    """All mutation sites inside function bodies -> [(operator, context, original, ordinal, start, end, new)].
    The semantic site is (context, original token, ordinal among equal (operator, context, token)), so one spec can be
    applied to two different solutions of the same task."""
    tree = ast.parse(code)
    lines = code.splitlines(keepends=True)
    starts = [0]
    for ln in lines:
        starts.append(starts[-1] + len(ln))

    def off(lineno, col):      # ast columns are utf-8 bytes
        return starts[lineno - 1] + len(lines[lineno - 1].encode()[:col].decode())

    toks = [(starts[t.start[0] - 1] + t.start[1], starts[t.end[0] - 1] + t.end[1], t.string)
            for t in tokenize.generate_tokens(io.StringIO(code).readline) if t.string]
    found = []

    def between(a, b, table):
        lo, hi = off(a.end_lineno, a.end_col_offset), off(b.lineno, b.col_offset)
        return next(((s, e, x) for s, e, x in toks if s >= lo and e <= hi and x in table), None)

    def add(op, ctx, hit, new):
        found.append((op, ctx, hit[2], hit[0], hit[1], new))

    def binary(a, b, ctx):
        for op, table in OPERATORS.items():
            if table and op not in ("call_extremum", "bool_const"):
                hit = between(a, b, table)
                if hit:
                    add(op, ctx, hit, table[hit[2]])

    def span(n):
        s, e = off(n.lineno, n.col_offset), off(n.end_lineno, n.end_col_offset)
        return s, e, code[s:e]

    def bound(n, ctx):
        """range / slice bound +-1: the original token is the bound's own expression."""
        inner = n.operand if isinstance(n, ast.UnaryOp) else n
        ok = isinstance(n, (ast.Name, ast.Attribute, ast.Call, ast.Subscript, ast.UnaryOp)) or (
            isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)))
        if not ok or isinstance(inner, ast.Constant):
            return
        s, e, _ = span(n)
        orig = ast.unparse(n)
        for op, tail in (("bound_plus1", "+1"), ("bound_minus1", "-1")):
            add(op, ctx, (s, e, orig), code[s:e] + tail)

    def wrong_return(ret, locs):
        v = ret.value
        if not (isinstance(v, ast.Name) and v.id in locs):
            return
        t, here = locs[v.id][0], (ret.lineno, ret.col_offset)
        other = sorted((pos, name) for name, (tt, pos) in locs.items() if tt == t and name != v.id and pos < here)
        if other:      # deterministic: the same-typed local bound first
            add("wrong_return", "return", span(v), other[0][1])

    def visit(n, ctx, inside, locs):
        if isinstance(n, ast.JoinedStr):
            return
        if inside:
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "range":
                for arg in n.args[:2]:
                    bound(arg, "range")
            elif isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice):
                for b in (n.slice.lower, n.slice.upper):
                    if b is not None:
                        bound(b, "slice")
            elif isinstance(n, ast.Return) and n.value is not None:
                wrong_return(n, locs)
            if isinstance(n, ast.Compare):
                operands = [n.left] + n.comparators
                for i in range(len(n.ops)):
                    binary(operands[i], operands[i + 1], ctx)
            elif isinstance(n, ast.BinOp):
                binary(n.left, n.right, ctx)
            elif isinstance(n, ast.AugAssign):
                binary(n.target, n.value, "augassign")
            elif isinstance(n, ast.BoolOp):
                for a, b in zip(n.values, n.values[1:]):
                    binary(a, b, ctx)
            elif isinstance(n, ast.Constant):
                s, e, text = span(n)
                if type(n.value) is bool:
                    add("bool_const", ctx, (s, e, text), OPERATORS["bool_const"][text])
                elif type(n.value) is int and text.isdigit():
                    add("int_plus1", ctx, (s, e, text), str(n.value + 1))
                    add("int_minus1", ctx, (s, e, text), str(n.value - 1))
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in OPERATORS["call_extremum"]:
                add("call_extremum", ctx, span(n.func), OPERATORS["call_extremum"][n.func.id])
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            inner = local_types(n)
            for c in n.body:
                visit(c, "other", True, inner)
            return
        for field, value in ast.iter_fields(n):
            sub = ctx
            if isinstance(n, ast.Return):
                sub = "return"
            elif isinstance(n, (ast.If, ast.IfExp)) and field == "test":
                sub = "if"
            elif isinstance(n, ast.While) and field == "test":
                sub = "while"
            elif isinstance(n, ast.comprehension) and field == "ifs":
                sub = "comp_if"
            elif isinstance(n, (ast.For, ast.comprehension)) and field == "iter":
                sub = "for_iter"
            elif isinstance(n, (ast.Assign, ast.AnnAssign)) and field == "value":
                sub = "assign"
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "range" and field == "args":
                sub = "range"
            elif isinstance(n, (ast.If, ast.While, ast.For)) and field in ("body", "orelse"):
                sub = "other"
            for c in value if isinstance(value, list) else [value]:
                if isinstance(c, ast.AST):
                    visit(c, sub, inside, locs)

    visit(tree, "other", False, {})
    out, seen = [], {}
    for op, ctx, orig, s, e, new in sorted(found, key=lambda f: (f[3], list(OPERATORS).index(f[0]))):
        k = (op, ctx, orig)
        seen[k] = seen.get(k, -1) + 1
        out.append((op, ctx, orig, seen[k], s, e, new))
    return out


def mutate(C, spec):
    """Apply spec = (operator, context, original, ordinal) to the fenced solution C -> C_bug or None."""
    parts = split_solution(C)
    if not parts:
        return None
    inner, a, b = parts
    try:
        hit = [s for s in sites(inner) if tuple(s[:4]) == tuple(spec)]
        if not hit:
            return None
        s, e, new = hit[0][4:]
        bugged = inner[:s] + new + inner[e:]
        ast.parse(bugged)
    except (SyntaxError, ValueError, tokenize.TokenError):
        return None
    x, y = inner.split("\n"), bugged.split("\n")
    assert len(x) == len(y) and sum(p != q for p, q in zip(x, y)) == 1, "mutation is not a one-line diff"
    return C[:a] + bugged + C[b:]


def check_spec(spec, row, codes, toks):
    """R§3 acceptance in BOTH sources. -> None or {bug: {src: C_bug}, failed: {...}, cases: {...}}."""
    bugs = {}
    for src, C in codes.items():
        Cb = mutate(C, spec)
        if Cb is None:
            return None
        if any(abs(len(encode(t, Cb)) - len(encode(t, C))) > max_token_delta(spec[0]) for t in toks.values()):
            return None
        bugs[src] = Cb
    for Cb in bugs.values():       # cheap gate first: original asserts only
        r = run_code(split_solution(Cb)[0], row, asserts=row["test_list"], imports=row["test_imports"])
        if not (r["loaded"] and r["asserts"][0] and not all(r["asserts"][1:])):
            return None
    failed, cases = {}, {}
    for src, Cb in bugs.items():
        r = run_code(split_solution(Cb)[0], row, full=True)
        if r["killed"] or r["failed"] is None:      # a whole run that dies has no failing-test count: not accepted
            return None
        failed[src], cases[src] = r["failed"], r["cases"]
    return dict(bug=bugs, failed=failed, cases=cases)


def find_bug(row, codes, toks, pool=None):
    """One spec per task: among accepted specs, fewest failing MBPP+ tests (summed over both sources); ties by the fixed
    operator order, then context / original / ordinal."""
    specs = [set(tuple(s[:4]) for s in sites(split_solution(C)[0])) for C in codes.values()]
    common = sorted(set.intersection(*specs), key=lambda s: (list(OPERATORS).index(s[0]), s[1], s[2], s[3]))
    run = map if pool is None else pool.map
    res = list(run(lambda s: check_spec(s, row, codes, toks), common))
    ok = [(sum(r["failed"].values()), i, s, r) for i, (s, r) in enumerate(zip(common, res)) if r]
    if not ok:
        return None
    _, _, spec, r = min(ok, key=lambda x: x[:2])
    return dict(spec=list(spec), n_candidates=len(common), n_accepted=len(ok), **r)


# ---------------------------------------------------------------- eligibility
_POOL = ThreadPoolExecutor(6)      # each worker only waits on a sandboxed subprocess


def fails_mbppplus(code, row):
    """R§6 item 3: fails >= 1 MBPP+ test (a solution that does not load or does not finish fails)."""
    r = run_code(code, row, full=True)
    return r["failed"] is None or r["failed"] > 0


def eligible(row, gens, toks):
    """gens: {model: {text, hit_limit}} for one task under one S. -> (item or None, reason)."""
    codes, original = {}, {}
    for m in MODELS:
        got = extract_solution(gens[m]["text"], function_name(row))
        if gens[m]["hit_limit"]:
            return None, f"{m}:hit_limit"
        if got is None:        # label kept: neither one fenced block nor a bare solution
            return None, f"{m}:not_one_block"
        codes[m], original[m] = render_solution(got[0]), got[1]
    for m in MODELS:
        if not passes_everything(split_solution(codes[m])[0], row):
            return None, f"{m}:fails_tests"
    k = [ast_key(codes[m]) for m in MODELS]
    if k[0] == k[1]:
        return None, "ast_identical"
    bug = find_bug(row, codes, toks, pool=_POOL)
    if not bug:
        return None, "no_accepted_bug"
    item = dict(task_id=row["task_id"], T=task_text(row), name=function_name(row), spec=bug["spec"],
                n_candidates=bug["n_candidates"], n_accepted=bug["n_accepted"], failed=bug["failed"], cases=bug["cases"],
                code={m: dict(correct=codes[m], bug=bug["bug"][m]) for m in MODELS},
                original=original)      # fenced | bare: disclosure only, used in no analysis
    return item, "eligible"


def assert_item(item, system, toks):
    """Every R§2 assert for one bank item, per model, source and wording."""
    for m, tok in toks.items():
        for src in MODELS:
            c, b = item["code"][src]["correct"], item["code"][src]["bug"]
            assert c == c.strip() and b == b.strip() and c != b
            for W in P.WORDINGS:
                pc = prompt_pair(tok, m, system, item["T"], c, W)
                pb = prompt_pair(tok, m, system, item["T"], b, W)
                for x, y in zip(pc, pb):
                    differ_only_in_code(x, y, c, b)
