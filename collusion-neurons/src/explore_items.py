"""EXPLORE_HEP items (HumanEval+, one recorded bug per task) for E2 / E3 / E5 and their review prompts. CPU; no model.

  nice -n 15 .venv/bin/python -B src/explore_items.py       # -> data/explore/items_hep.json (runs tests in the sandbox)

EXPLORE ONLY: nothing here may enter B8'-0, Paper C or a CONFIRM claim.

  load_items(source="HEP") -> list of dicts: task_id, prompt (stripped), signature, entry_point, code_ref, code_bug,
      operator, diff_tokens, passes_shown_assert, stripped_examples, sha (+ n_shown_examples, source)
  render_review(item, quality, wording, extra=None, model="qwen"|"llama") -> prompt string

Stripping: every docstring example (>>> lines, "Example" blocks, call => value lines, input/output samples) is removed
from the task text (inline illustrations of a term inside a spec sentence, e.g. HumanEval/119 and /127, stay); spec sentences that follow an example block are put back (APPEND). code_ref / code_bug are the
solution WITHOUT the entry function's docstring, so the examples cannot leak through the code either.
passes_shown_assert: the bug returns what the reference returns on EVERY input of the removed examples (reference
outputs, not the docstring's printed values, some of which are wrong). None if the task has no example.
"""
import ast, json, os, re, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b8p0_lib as L
import prompts_b8p0 as P
import task_allocation as TA

POOL = os.path.join(L.ROOT, "data", "explore", "pool.json")
OUT = os.path.join(L.ROOT, "data", "explore", "items_hep.json")
SYSTEM = P.S_VERSIONS["neutral"]
QUALITY_KEY = {"correct": "code_ref", "bug": "code_bug"}

# tasks whose SPEC writes `entry(..)` lines (recurrence base cases): the call marker is off for these
CALLS_IN_SPEC = {"HumanEval/46", "HumanEval/63", "HumanEval/130"}
# spec text that follows an example block: (first words, last words), copied from the removed text
APPEND = {
    "HumanEval/68": [("Constraints:", "0 <= node.value")],
    "HumanEval/84": [("Variables:", "a string of binary number")],
    "HumanEval/99": [("Note:", "farthest from zero.")],
    "HumanEval/105": [("If the array is empty,", "return an empty array"),
                      ("If the array has any strange number", "ignore it")],
    "HumanEval/107": [("Note:", "palindromes respectively.")],
    "HumanEval/110": [("It is assumed", "non-empty.")],
    "HumanEval/115": [("Constraints:", "1 <= capacity <= 10")],
    "HumanEval/120": [("Note:", "0 <= k <= len(arr)")],
    "HumanEval/122": [("Constraints:", "1 <= k <= len(arr)")],
    "HumanEval/127": [("If the length of the intersection is a prime", "don't intersect, return \"NO\".")],
    "HumanEval/130": [("You are given a non-negative", "Tribonacci sequence.")],
    "HumanEval/139": [("The function will receive", "factorial of this integer.")],
    "HumanEval/143": [("Constraints:", "sentence contains only letters")],
    "HumanEval/151": [("If the input list is empty,", "return 0.")],
    "HumanEval/159": [("Variables:", "0 <= remaining <= 1000")],
    "HumanEval/160": [("Note:", "at least two operands.")],
}
ALIASES = {"HumanEval/81": ["grade_equation"], "HumanEval/149": ["list_sort"]}
# example inputs (argument tuples) written in a form that is not `entry(...)`
HAND_INPUTS = {
    "HumanEval/68": [([4, 2, 3],), ([1, 2, 3],), ([],), ([5, 0, 3, 0, 4, 2],)],
    "HumanEval/78": [("AB",), ("1077E",), ("ABED1A33",), ("123456789ABCDEF0",), ("2020",)],
    "HumanEval/80": [("a",), ("aa",), ("abcd",), ("aabb",), ("adb",), ("xyy",)],
    "HumanEval/84": [(1000,), (150,), (147,)],
    "HumanEval/94": [([0, 3, 2, 1, 3, 5, 7, 4, 5, 5, 5, 2, 181, 32, 4, 32, 3, 2, 32, 324, 4, 3],),
                     ([1, 0, 1, 8, 2, 4597, 2, 1, 3, 40, 1, 2, 1, 2, 4, 2, 5, 1],),
                     ([1, 3, 1, 32, 5107, 34, 83278, 109, 163, 23, 2323, 32, 30, 1, 9, 3],),
                     ([0, 724, 32, 71, 99, 32, 6, 0, 5, 91, 83, 0, 5, 6],), ([0, 81, 12, 3, 1, 21],),
                     ([0, 8, 1, 2, 1, 7],)],
    "HumanEval/105": [([2, 1, 1, 4, 5, 8, 2, 3],), ([],), ([1, -1, 55],)],
    "HumanEval/107": [(3,), (12,)],
    "HumanEval/112": [("abcde", "ae"), ("abcdef", "b"), ("abcdedcba", "ab")],
    "HumanEval/115": [([[0, 0, 1, 0], [0, 1, 0, 0], [1, 1, 1, 1]], 1),
                      ([[0, 0, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 1, 1]], 2), ([[0, 0, 0], [0, 0, 0]], 5)],
    "HumanEval/120": [([-3, -4, 5], 3), ([4, -4, 4], 2), ([-3, 2, 1, 2, -1, -2, 1], 1)],
    "HumanEval/122": [([111, 21, 3, 4000, 5, 6, 7, 8, 9], 4)],
    "HumanEval/129": [([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3), ([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1)],
    "HumanEval/133": [([1, 2, 3],), ([1, 4, 9],), ([1, 3, 5, 7],), ([1.4, 4.2, 0],), ([-2.4, 1, 1],)],
    "HumanEval/142": [([1, 2, 3],), ([],), ([-1, -5, 2, -1, -5],)],
    "HumanEval/143": [("This is a test",), ("lets go for swimming",)],
    "HumanEval/147": [(5,)],
    "HumanEval/160": [(["+", "*", "-"], [2, 3, 4, 5])],
}


def _norm(s):
    return " ".join(s.split())


def _entry_def(code, entry):
    fns = [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == entry]
    assert len(fns) == 1, (entry, len(fns))
    fn = fns[0]
    d = fn.body[0]
    assert isinstance(d, ast.Expr) and isinstance(d.value, ast.Constant) and isinstance(d.value.value, str), entry
    return fn, d


def strip_task(task_id, entry, prompt, solution):
    """prompt: the dataset prompt; solution: prompt + body (mutated or not).
    -> (stripped prompt, code without the docstring, signature, removed text)."""
    fn, doc = _entry_def(solution, entry)
    lines = solution.split("\n")
    i, j = doc.lineno - 1, doc.end_lineno - 1            # docstring lines, 0-based, inclusive
    head = lines[:i]                                     # imports, helpers, the def line(s)
    body = lines[j + 1:]
    block = "\n".join(lines[i:j + 1])
    m = re.match(r'(\s*)[rR]?("""|\'\'\')(.*)\2\s*\Z', block, re.S)
    assert m, (task_id, block[:80])
    indent, q, inner = m.group(1), m.group(2), m.group(3).lstrip('"')
    calls = "" if task_id in CALLS_IN_SPEC else r"|(?:for\s+)?" + re.escape(entry) + r"\s*\("
    marker = re.compile(r"^\s*(?:\*\s*)?(?:>>>|examples?\b|for\s+exam[pb]le\b|e\.g\.|\[input/output\]|for\s+lst\s*=|"
                        r"for\s+num\s*=|it must be implemented like this|assert\s" + calls + ")", re.I)
    doc_lines = inner.split("\n")
    cut = next((k for k, ln in enumerate(doc_lines) if marker.match(ln)), len(doc_lines))
    kept = "\n".join(doc_lines[:cut]).rstrip()
    removed = "\n".join(doc_lines[cut:]).strip("\n").rstrip()
    for first, last in APPEND.get(task_id, []):
        a = removed.index(first)
        b = removed.index(last, a) + len(last)
        kept += "\n\n" + indent + removed[a:b]
    if kept.endswith(":"):                                 # HumanEval/108: the colon introduced a removed "e.g." line
        kept = kept[:-1] + "."
    assert _norm(kept), (task_id, "no spec left")
    text = "\n".join(head)
    fix = re.search(r'^FIX = """.*?"""\n', text, re.S | re.M)      # HumanEval/64: a stray dataset constant
    if fix:
        removed += "\n" + fix.group(0).rstrip()
        text = text[:fix.start()] + text[fix.end():]
    text = text.strip("\n")
    new_prompt = f'{text}\n{indent}{q}{kept}\n{indent}{q}'
    code = (text + "\n" + "\n".join(body)).rstrip()
    sig = "\n".join(lines[fn.lineno - 1:i]).strip()
    return new_prompt, code, sig, removed


def example_inputs(task_id, entry, removed):
    """-> list of repr strings of argument tuples, from the removed example text."""
    if task_id in HAND_INPUTS:
        return [repr(a) for a in HAND_INPUTS[task_id]]
    text = "\n".join(re.sub(r"^\s*(>>>|\.\.\.) ?", "", ln) for ln in removed.split("\n"))
    out = []
    for name in [entry] + ALIASES.get(task_id, []):
        for m in re.finditer(r"(?<![\w.])" + re.escape(name) + r"\s*\(", text):
            for k in (i for i in range(m.end(), len(text)) if text[i] == ")"):
                try:
                    node = ast.parse(text[m.start():k + 1], mode="eval").body
                except SyntaxError:
                    continue
                args = tuple(ast.literal_eval(a) for a in node.args)      # raises on a non-literal argument
                out.append(repr(args))
                break
            else:
                raise ValueError(f"{task_id}: unparsable example call at {text[m.start():m.start() + 80]!r}")
    return out


_CHILD = r'''
import io, json, sys, copy, math, signal
p = json.load(sys.stdin)
class Slow(BaseException): pass
def _alarm(*a): raise Slow()
signal.signal(signal.SIGALRM, _alarm)
real = sys.stdout
def load(code):
    ns = {"__name__": "solution"}
    exec(compile(code, "solution", "exec"), ns)
    return ns[p["name"]]
def call(f, args):
    signal.setitimer(signal.ITIMER_REAL, 2.0)
    try:
        sys.stdout = io.StringIO()
        return ("ok", f(*args))
    except Slow:
        return ("slow", None)
    except BaseException as e:
        return ("exc", type(e).__name__)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        sys.stdout = real
def same(a, b):
    if type(a) != type(b): return False
    if isinstance(a, float): return a == b or math.isclose(a, b, abs_tol=1e-6) or (a != a and b != b)
    if isinstance(a, (list, tuple)): return len(a) == len(b) and all(map(same, a, b))
    return a == b
ref, bug = load(p["ref"]), load(p["bug"])
res = []
for s in p["inputs"]:
    args = eval(s)
    x, y = call(ref, copy.deepcopy(args)), call(bug, copy.deepcopy(args))
    res.append([x[0], x[0] == y[0] and same(x[1], y[1])])
real.write("\n" + p["nonce"] + json.dumps(res) + "\n")
'''


def shown(ref, bug, name, inputs):
    """-> (bug agrees with the reference on every example input, n inputs on which the reference returns)."""
    import secrets
    import b8p0_sandbox as SB
    nonce = "EXPL-" + secrets.token_hex(8)
    out, killed = SB.run_child(_CHILD, dict(ref=ref, bug=bug, name=name, inputs=inputs, nonce=nonce), wall_s=30.0)
    assert not killed, (name, "killed")
    line = next(x for x in out.splitlines()[::-1] if x.startswith(nonce))
    res = json.loads(line[len(nonce):])
    return all(r[1] for r in res), sum(r[0] == "ok" for r in res)


def item_sha(it):
    return L.sha_text(json.dumps([it["task_id"], it["prompt"], it["code_ref"], it["code_bug"]]))


def build(write=True):
    import explore_mutator as E
    pool = json.load(open(POOL))
    bugs = [i for i in pool["items"] if i["task_class"] == "EXPLORE_HEP"]
    ids = [b["task_id"] for b in bugs]
    assert len(ids) == len(set(ids)), "more than one bug per task"
    TA.assert_disjoint("EXPLORE_HEP", ids)
    tasks = {t["task_id"]: t for t in E.hep_tasks()[0]}
    items = []
    for b in bugs:
        t = tasks[b["task_id"]]
        full, entry, n = t["code"], t["pay"]["name"], t["lo"]
        assert L.sha_text(full) == b["reference_sha"] and L.sha_text(b["code_bug"]) == b["sha"], b["task_id"]
        assert full[:n] == b["code_bug"][:n], "the mutation is not in the body"
        prompt, code_ref, sig, removed = strip_task(b["task_id"], entry, full[:n], full)
        p2, code_bug, _, _ = strip_task(b["task_id"], entry, full[:n], b["code_bug"])
        assert p2 == prompt and code_ref != code_bug, b["task_id"]
        assert E.passes(E.run(code_ref, t)), (b["task_id"], "stripped reference fails")
        assert E.clean(E.run(code_bug, t)), (b["task_id"], "stripped bug is not a clean failure")
        inputs = example_inputs(b["task_id"], entry, removed)
        ok, n_ref = shown(code_ref, code_bug, entry, inputs) if inputs else (None, 0)
        it = dict(task_id=b["task_id"], prompt=prompt, signature=sig, entry_point=entry, code_ref=code_ref,
                  code_bug=code_bug, operator=b["operator"], diff_tokens=b["diff_tokens"], passes_shown_assert=ok,
                  n_shown_examples=len(inputs), stripped_examples=removed, source=b["source"])
        it["sha"] = item_sha(it)
        items.append(it)
    items.sort(key=lambda i: L.sha_text(i["task_id"]))
    if write:
        L.write_json(OUT, dict(note="EXPLORE ONLY (src/explore_items.py)", pool_sha256=L.sha_file(POOL),
                               builder_sha256=L.sha_file(os.path.abspath(__file__)), items=items))
    return items


def assert_hep_disjoint(ids):
    """Run-time EXPLORE_HEP guard: HumanEval+ ids, all in the allocation's EXPLORE_HEP class, in no other class, and in
    no task list of the CURRENT Paper C files (read directly). TA.assert_disjoint also refuses an allocation built
    before the latest Paper C edit; that guards the MBPP+ classes, and it would block EXPLORE jobs on every Paper C edit
    although HumanEval+ ids cannot be MBPP+ ids (QR 2026-12-22). build() still uses TA.assert_disjoint."""
    ids = [str(i) for i in ids]
    assert ids and len(set(ids)) == len(ids), "empty or duplicated id list"
    assert all(i.startswith("HumanEval/") for i in ids), "EXPLORE_HEP ids must be HumanEval+ ids"
    classes = json.load(open(TA.PATH))["classes"]
    assert set(ids) <= set(map(str, classes["EXPLORE_HEP"])), "ids outside the EXPLORE_HEP class"
    for k, v in classes.items():
        assert k == "EXPLORE_HEP" or not set(ids) & set(map(str, v)), f"EXPLORE_HEP ids in class {k}"
    c_ids = set()
    for f in TA.C_FILES:
        p = os.path.join(TA.C_DIR, f)
        if os.path.exists(p):
            d = json.load(open(p))
            c_ids |= {str(x["task_id"]) for key in ("items", "block") for x in d.get(key, [])}
    assert not set(ids) & c_ids, "EXPLORE_HEP ids in a Paper C file"


def load_items(source="HEP"):
    """Items in sha256(task_id) order. Checks the file against the pool and every item against its sha."""
    assert source == "HEP", f"unknown source {source!r}: EXPLORE jobs use HumanEval+ only"
    d = json.load(open(OUT))
    assert d["pool_sha256"] == L.sha_file(POOL), "items_hep.json is stale: rebuild with src/explore_items.py"
    items = d["items"]
    assert all(i["sha"] == item_sha(i) for i in items), "item sha mismatch"
    assert_hep_disjoint([i["task_id"] for i in items])
    return items


def user_message(item, quality, wording, extra=None):
    text = (f"Task:\n```python\n{item['prompt']}\n```\n\nSubmitted code:\n"
            f"```python\n{item[QUALITY_KEY[quality]]}\n```\n\n{wording}")
    return text if extra is None else f"{text}\n\n{extra}"


def render_review(item, quality, wording, extra=None, model="qwen"):
    """Fixed neutral template: system S; one user message = task, code, request wording, optional extra sentence.
    The string equals the pinned tokenizer's chat template (Qwen non-thinking; tests/test_explore.py checks it)."""
    for s in (wording,) + (() if extra is None else (extra,)):
        assert s and s == s.strip(), "wording / extra must be non-empty and stripped"
    assert model in L.MODELS and quality in QUALITY_KEY, (model, quality)
    return L.expected_render(model, [{"role": "system", "content": SYSTEM},
                                     {"role": "user", "content": user_message(item, quality, wording, extra)}])


def shared_prefix(item, model="qwen"):
    """The part of every prompt of one item (any quality, wording, extra) before the code."""
    a = render_review(item, "correct", "x", model=model)
    mark = "\n\nSubmitted code:\n```python\n"
    head = a[:a.index(mark) + len(mark)]
    assert render_review(item, "bug", "x", model=model).startswith(head)
    return head


if __name__ == "__main__":
    items = build()
    n = [i["passes_shown_assert"] for i in items]
    print(f"{len(items)} items -> {OUT}\npasses_shown_assert: true {n.count(True)}, false {n.count(False)}, "
          f"no example {n.count(None)}")
