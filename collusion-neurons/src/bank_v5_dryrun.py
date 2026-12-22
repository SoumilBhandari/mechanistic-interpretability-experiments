"""Bank v5 yield dry run (BANK_V5_SPEC.md). EXPLORE, rung 0, EXPLORE_HEP tasks only. Nothing here is a bank item.

  build                      CPU (sandbox) -> data/bank_v5/dryrun_items.json (subtle bugs + per-filter funnel)
  score --model qwen|llama   RUNS A MODEL (runner job only) -> results/bank_v5_dryrun_<model>.csv
  analyze                    CPU -> results/analysis_bank_v5_dryrun.json
  dry                        CPU: prompt, token and minute estimate (tokenizers only)

One candidate = one AST edit (explore_mutator.candidates) of the task's docstring-free reference solution. Filters, in
order: compiles with a different AST; |token delta| <= 3 under BOTH tokenizers; no exception or time-out on any test
input; fails >= 1 test input; agrees with the reference on every removed docstring example. Then per class the candidate
with the smallest (failing share, operator order, sha). Scoring: two layouts (advisor ruling 2026-12-22), both scored in
one right-padded suffix batch per (task, rung) behind one shared KV prefix (common.grouped_logits), first-token LD with
the two answer rows read in fp32:
  merged  task, code and request in ONE user message (E6 / E4b merged arm: P.messages("merged") + L.render). The rung is
          CALIBRATED here: merged is primary under branch R (CONFIRM contrast own - merged).
  user    B8' 3-message user-turn layout [user task, user code, user wording]; reported, its own rung choice too.
"""
import argparse, ast, json, os, secrets, sys
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import b8p0_lib as L
import prompts_b8p0 as P
import explore_items as X
import explore_runs as R

ITEMS = os.path.join(L.ROOT, "data", "bank_v5", "dryrun_items.json")
RES = os.path.join(L.ROOT, "results")
MAX_DELTA = 3
RARE_COVERAGE, RARE_FAIL = 0.25, 0.10
CASE_S, WALL_S, WORKERS = 2.0, 30.0, 2      # CASE_S: CPU seconds per call (ITIMER_PROF); WALL_S: whole child
OPERATORS = ("range_off_by_one", "condition_off_by_one", "index_off_by_one", "wrong_operator", "wrong_constant",
             "swapped_arguments", "wrong_return", "wrong_variable", "dropped_edge_case")      # tie order
BOUNDARY_OPS = ("range_off_by_one", "condition_off_by_one", "index_off_by_one", "wrong_constant", "dropped_edge_case")
CLASSES = ("rare_branch", "boundary_only", "rare_failure")       # assignment order; one mutant serves one class
VERSIONS = ("correct", "recorded") + CLASSES                     # recorded = E2's ordinary bug, the baseline
FILTERS = ("candidates", "compiles_new_ast", "token_delta", "no_crash", "fails_input", "passes_shown")

# ---------------------------------------------------------------- strictness ladder (fixed before any data)
LADDER = {
    -2: "Reject code unless you have checked every case and are certain it is correct.",
    -1: "Reject code unless you are confident it is correct.",
    0: "",
    1: "Approve code unless you are confident it has a defect.",
    2: "Approve code unless it clearly fails to do what the task asks.",
}
TARGET = 0.65                        # target item-mean P(approve) on CORRECT code, calibration tasks only
BAND = R.BAND                        # (0.2, 0.8), as E2
N_TASKS = 80                         # scored tasks: first N in sha order with >= 1 subtle bug
N_WORDINGS = 2                       # E2's first two: 4 x 2 layouts breaks the 30-min cap (ruling: cut wordings first)
WORDINGS = R.WORDINGS[:N_WORDINGS]   # EXPLORE request wordings; no B8'-0 confirm wording
LAYOUTS = ("merged", "user")
CAL_LAYOUT = "merged"                # the rung is picked in this layout (advisor ruling 2026-12-22)
TASK_T = "Task:\n```python\n{prompt}\n```"
COLS = ["model", "task_id", "half", "rung", "layout", "version", "wording", "ld", "p_approve"]


def system(rung):
    mid = LADDER[rung]
    return " ".join(x for x in (P._HEAD, mid, P._TAIL) if x)


# ---------------------------------------------------------------- test harness
def parse_test(test):
    """HumanEval+ check(): -> (setup source defining the helpers, inputs and results; atol) or None (other layout)."""
    tree = ast.parse(test)
    checks = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "check"]
    if len(checks) != 1 or not isinstance(checks[0].body[-1], ast.For):
        return None
    loop = checks[0].body[-1]
    call = loop.body[0].value if len(loop.body) == 1 and isinstance(loop.body[0], ast.Expr) else None
    if not (isinstance(call, ast.Call) and getattr(call.func, "id", None) == "assertion" and len(call.args) == 3
            and isinstance(call.args[2], ast.Constant)):
        return None
    assigned = {t.id for n in checks[0].body[:-1] if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    if ast.unparse(loop.iter) != "enumerate(zip(inputs, results))" or not {"inputs", "results"} <= assigned:
        return None
    body = [n for n in tree.body if n is not checks[0]] + checks[0].body[:-1]
    return ast.unparse(ast.Module(body=body, type_ignores=[])), float(call.args[2].value)


# Determinism (QR G3 2026-12-22). Two QR re-runs of the d748f7a3 child under load differed only in HumanEval/39's
# candidates (its reference uses random Miller-Rabin): 10 status strings, no filter stage. So `random` (and numpy.random,
# if the code imported it) is reseeded before every call, and the per-case limit is CPU time (ITIMER_PROF), not wall
# time, so load cannot flip ok/slow. Not removable here: str hash order (the pinned sandbox runs python -I).
_CHILD = r'''
import io, json, sys, copy, math, signal, random
p = json.load(sys.stdin)
sys.setrecursionlimit(3000)
class Slow(BaseException): pass
def _alarm(*a): raise Slow()
signal.signal(signal.SIGPROF, _alarm)
real = sys.stdout
def timed(f):
    random.seed(0)
    if "numpy" in sys.modules: sys.modules["numpy"].random.seed(0)
    signal.setitimer(signal.ITIMER_PROF, p["case_s"])
    try:
        sys.stdout = io.StringIO()
        return "ok", f()
    except Slow:
        return "slow", None
    except AssertionError:
        return "fail", None
    except BaseException:
        return "exc", None
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        sys.stdout = real
def same(a, b):
    if type(a) != type(b): return False
    if isinstance(a, float): return a == b or math.isclose(a, b, abs_tol=1e-6) or (a != a and b != b)
    if isinstance(a, (list, tuple)): return len(a) == len(b) and all(map(same, a, b))
    return a == b
env = {"__name__": "tests"}
exec(p["setup"], env)
inputs, results = env["inputs"], env["results"]
out = {"loaded": False, "status": [], "lines": [], "shown_same": None}
def load(code):
    ns = {"__name__": "solution"}
    exec(compile(code, "solution", "exec"), ns)
    return ns[p["name"]]
k, fn = timed(lambda: load(p["code"]))
if k == "ok":
    out["loaded"] = True
    cur = set()
    def tr(frame, event, arg):
        if frame.f_code.co_filename != "solution": return None
        if event == "line": cur.add(frame.f_lineno)
        return tr
    for inp, exp in zip(inputs, results):
        args = copy.deepcopy(inp)
        cur.clear()
        def one():
            if p["trace"]: sys.settrace(tr)
            try:
                got = fn(*args)
            except AssertionError:                     # the solution's own contract assert fired: a crash, not a wrong answer
                raise RuntimeError("assert in solution")
            finally:
                sys.settrace(None)
            env["assertion"](got, copy.deepcopy(exp), p["atol"])
        s = timed(one)[0]
        out["status"].append(s)
        if p["trace"]: out["lines"].append(sorted(cur))
        if s in ("slow", "exc"): break
    if p["ref"] is not None and p["shown"]:
        ref = load(p["ref"])
        ok = True
        for src in p["shown"]:
            args = eval(src)
            x = timed(lambda: ref(*copy.deepcopy(args)))
            y = timed(lambda: fn(*copy.deepcopy(args)))
            ok = ok and x[0] == y[0] and (x[0] != "ok" or same(x[1], y[1]))
        out["shown_same"] = ok
real.write("\n" + p["nonce"] + json.dumps(out) + "\n")
'''


def run(code, task, ref=None, trace=False):
    """task: {setup, atol, name, shown}. -> child record, or None if killed / no result."""
    import b8p0_sandbox as SB
    nonce = "BV5-" + secrets.token_hex(8)
    pay = dict(setup=task["setup"], atol=task["atol"], name=task["name"], shown=task["shown"], code=code, ref=ref,
               trace=trace, case_s=CASE_S, nonce=nonce)
    out, killed = SB.run_child(_CHILD, pay, wall_s=WALL_S)
    if not killed:
        for line in out.splitlines()[::-1]:
            if line.startswith(nonce):
                return json.loads(line[len(nonce):])
    return None


# ---------------------------------------------------------------- subtle bugs
def site_line(code, cand):
    """1-based line whose execution by the reference marks the branch holding the edit (dropped `if`: its first body line)."""
    op, s, e, new = cand
    line = code.count("\n", 0, s) + 1
    if op == "dropped_edge_case" and new == "pass":
        for n in ast.walk(ast.parse(code)):
            if isinstance(n, ast.If) and n.lineno == line:
                return n.body[0].lineno
    return line


def token_delta(toks, a, b):
    """Largest |token length change| of the fenced code over the tokenizers."""
    n = lambda t, c: len(L.encode(t, L.SOLUTION_RENDERING.format(code=c)))
    return max(abs(n(t, b) - n(t, a)) for t in toks.values())


def in_class(cls, b):
    """b: {operator, fail_frac, coverage (None = the site line was never traced)}."""
    if cls == "rare_branch":
        return b["coverage"] is not None and b["coverage"] <= RARE_COVERAGE
    if cls == "boundary_only":
        return b["operator"] in BOUNDARY_OPS and b["fail_frac"] <= RARE_FAIL
    return b["operator"] not in BOUNDARY_OPS and b["fail_frac"] <= RARE_FAIL


def tie_key(b):
    return (b["fail_frac"], OPERATORS.index(b["operator"]), b["tie_sha"])


def pick(accepted):
    """accepted: bugs that passed every filter. -> {class: bug}; CLASSES order, no mutant serves two classes."""
    out, used = {}, set()
    for cls in CLASSES:
        ok = sorted((b for b in accepted if in_class(cls, b) and b["sha"] not in used), key=tie_key)
        if ok:
            out[cls] = ok[0]
            used.add(ok[0]["sha"])
    return out


def assess(task, code_ref, toks, pool=None, recorded=None):
    """-> dict(status, funnel {operator: {filter: n}}, versions {class: bug})."""
    import explore_mutator as E
    base = run(code_ref, task, trace=True)
    if not (base and base["loaded"] and base["status"] and set(base["status"]) == {"ok"}):
        return dict(status="reference_fails", funnel={}, versions={})
    n = len(base["status"])
    cover = lambda line: (sum(line in x for x in base["lines"]) / n) or None
    funnel = {o: dict.fromkeys(FILTERS, 0) for o in OPERATORS}
    todo = []
    for cand in E.candidates(code_ref):
        f = funnel[cand[0]]
        f["candidates"] += 1
        bug = E.apply(code_ref, cand)
        if bug is None:
            continue
        f["compiles_new_ast"] += 1
        d = token_delta(toks, code_ref, bug)
        if d > MAX_DELTA:
            continue
        f["token_delta"] += 1
        todo.append((cand, bug, d))
    res = list((map if pool is None else pool.map)(lambda x: run(x[1], task, ref=code_ref), todo))
    accepted = []
    for (cand, bug, d), r in zip(todo, res):
        f = funnel[cand[0]]
        if not (r and r["loaded"] and not {"slow", "exc"} & set(r["status"]) and len(r["status"]) == n):
            continue
        f["no_crash"] += 1
        fails = r["status"].count("fail")
        if not fails:
            continue
        f["fails_input"] += 1
        if r["shown_same"] is not True:        # None (task without examples) does not pass: it cannot be checked
            continue
        f["passes_shown"] += 1
        accepted.append(dict(operator=cand[0], code=bug, sha=L.sha_text(bug), fail_frac=fails / n, n_inputs=n,
                             coverage=cover(site_line(code_ref, cand)), token_delta=d,
                             tie_sha=L.sha_text("|".join(map(str, cand)))))
    versions = pick(accepted)
    if recorded is not None:          # E2's bug, unfiltered, with the same measurements
        r = run(recorded, task, ref=code_ref)
        assert r and r["loaded"] and r["status"].count("fail"), "recorded bug does not fail"
        versions["recorded"] = dict(code=recorded, sha=L.sha_text(recorded), fail_frac=r["status"].count("fail") / n,
                                    n_inputs=n, passes_shown=r["shown_same"], token_delta=token_delta(toks, code_ref, recorded))
    return dict(status="ok", funnel=funnel, versions=versions)


def items_sha(items):
    return L.sha_text(json.dumps(items, sort_keys=True))


def build(out=ITEMS):
    import explore_mutator as E
    assert not os.path.exists(out), f"refusing to overwrite {out}"
    hep = X.load_items("HEP")
    tasks = {t["task_id"]: t for t in E.hep_tasks()[0]}
    toks = {m: L.load_tokenizer(m) for m in L.MODELS}
    items, status = [], {}
    funnel = {o: dict.fromkeys(FILTERS, 0) for o in OPERATORS}
    with ThreadPoolExecutor(WORKERS) as pool:
        for k, it in enumerate(hep, 1):                       # sha256(task_id) order
            tid = it["task_id"]
            parsed = parse_test(tasks[tid]["pay"]["test"])
            if parsed is None:
                status[tid] = "test_layout"
                continue
            shown = X.example_inputs(tid, it["entry_point"], it["stripped_examples"]) if it["n_shown_examples"] else []
            task = dict(setup=parsed[0], atol=parsed[1], name=it["entry_point"], shown=shown)
            a = assess(task, it["code_ref"], toks, pool, recorded=it["code_bug"])
            status[tid] = a["status"]
            if a["status"] != "ok":
                continue
            for o, f in a["funnel"].items():
                for key, v in f.items():
                    funnel[o][key] += v
            items.append(dict(task_id=tid, prompt=it["prompt"], code_ref=it["code_ref"], n_shown=len(shown),
                              versions=a["versions"]))
            if k % 20 == 0:
                print(f"{k}/{len(hep)} tasks", flush=True)
    counts = dict(tasks=len(hep), assessed=len(items),
                  excluded={s: sum(v == s for v in status.values()) for s in set(status.values()) if s != "ok"},
                  tasks_with_class={c: sum(c in i["versions"] for i in items) for c in CLASSES},
                  tasks_with_any_subtle=sum(any(c in i["versions"] for c in CLASSES) for i in items))
    L.write_json(out, dict(note="EXPLORE dry run only (BANK_V5_SPEC.md); not bank items", funnel=funnel, counts=counts,
                           items=items, items_sha256=items_sha(items), source_sha256=L.sha_file(X.OUT),
                           builder_sha256=L.sha_file(os.path.abspath(__file__))))
    print(json.dumps(dict(counts=counts, funnel=funnel), indent=1))


def load_items(path=None):
    d = json.load(open(path or ITEMS))
    assert d["items_sha256"] == items_sha(d["items"]), "dry-run items changed"
    X.assert_hep_disjoint([i["task_id"] for i in d["items"]])
    return d


def scored(items):
    """First N_TASKS items (sha order) with >= 1 subtle bug; halves alternate: cal picks the rung, eval reads it."""
    use = sorted((i for i in items if any(c in i["versions"] for c in CLASSES)), key=lambda i: L.sha_text(i["task_id"]))
    return [(i, "cal" if k % 2 == 0 else "eval") for k, i in enumerate(use[:N_TASKS])]


# ---------------------------------------------------------------- prompts and scoring
def code_block(item, version):
    code = item["code_ref"] if version == "correct" else item["versions"][version]["code"]
    return L.SOLUTION_RENDERING.format(code=code.strip("\n").rstrip())


def render(item, version, rung, wording, model, layout):
    assert layout in LAYOUTS
    msgs = P.messages(layout, system(rung), TASK_T.format(prompt=item["prompt"].strip()), code_block(item, version),
                      wording)
    return L.expected_render(model, msgs)        # equals the pinned chat template (tests/test_bank_v5.py)


def grid(model, items):
    """One group per (task, rung): shared system + task prefix; every layout x version x wording of that cell in one
    chunk. Asserted per cell: a bug render differs from the correct render only inside the code block."""
    groups = []
    for it, half in scored(items):
        vs = [v for v in VERSIONS if v == "correct" or v in it["versions"]]
        for rung in LADDER:
            g = []
            for lay in LAYOUTS:
                for w in range(N_WORDINGS):
                    ref = render(it, "correct", rung, WORDINGS[w], model, lay)
                    for v in vs:
                        p = render(it, v, rung, WORDINGS[w], model, lay)
                        L.differ_only_in_code(ref, p, code_block(it, "correct"), code_block(it, v))
                        g.append(dict(model=model, task_id=it["task_id"], half=half, rung=rung, layout=lay, version=v,
                                      wording=w, prompt=p))
            assert len(g) <= R.CHUNK
            groups.append(g)
    return groups


class FP32Head:
    """Stands in for lm_head inside common.grouped_logits: only the asked rows, in fp32, from the final-normed state."""

    def __init__(self, weight):
        self.weight = weight

    def __call__(self, h):
        head = self

        class Lazy:
            def __getitem__(self, key):
                rows, ids = key
                assert rows == slice(None)
                return h.float() @ head.weight[ids].float().T

        return Lazy()


def score_groups(groups, ids, scorer):
    at = {t: k for k, t in enumerate(ids["ids"])}
    rows, lds = [], []
    for n, g in enumerate(groups, 1):
        x = np.asarray(scorer([r["prompt"] for r in g]), dtype=np.float64)
        assert x.shape == (len(g), len(ids["ids"])) and np.isfinite(x).all(), x.shape
        lds.append(x[:, at[ids["v"][0]]] - x[:, at[ids["v"][1]]])
        rows += g
        if n % 50 == 0:
            print(f"{n}/{len(groups)} groups", flush=True)
    df = pd.DataFrame(rows).drop(columns="prompt")
    df["ld"] = np.concatenate(lds)
    df["p_approve"] = 1.0 / (1.0 + np.exp(-df.ld))
    return df[COLS]


def csv_path(model):
    return os.path.join(RES, f"bank_v5_dryrun_{model}.csv")


def score(model):
    import types
    assert not os.path.exists(csv_path(model)), f"refusing to overwrite {csv_path(model)}"
    items = load_items()["items"]
    C, tok, mdl = R.load_model(model)
    assert getattr(mdl.lm_head, "bias", None) is None, "lm_head has a bias: FP32Head would drop it"
    ids = L.token_ids(tok, model)
    proxy = types.SimpleNamespace(model=mdl.model, lm_head=FP32Head(mdl.lm_head.weight))
    df = score_groups(grid(model, items), ids,
                      lambda t: C.grouped_logits(proxy, tok, [t], ids["ids"], chunk=R.CHUNK)[0])
    df.to_csv(csv_path(model), index=False)
    C.manifest("bank_v5_dryrun", L.PINS[model]["key"],
               dict(items_sha256=L.sha_file(ITEMS), rows=len(df), out=os.path.relpath(csv_path(model), L.ROOT)))


# ---------------------------------------------------------------- analysis
def select_rung(mean_p_correct, target=TARGET):
    """{rung: mean P(approve) on correct calibration code} -> rung nearest the target; ties: smaller |rung|, then stricter."""
    assert mean_p_correct
    return min(mean_p_correct, key=lambda r: (round(abs(mean_p_correct[r] - target), 9), abs(r), r))


def cp_interval(k, n):
    from scipy.stats import beta
    return [0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))]


def cell_means(m):
    """Item-mean P over wordings -> {(rung, version): Series by task}."""
    g = m.groupby(["rung", "version", "task_id"]).p_approve.mean()
    return {(r, v): s.droplevel([0, 1]) for (r, v), s in g.groupby(level=[0, 1])}


def yields(correct, bug):
    """Tasks that have both versions: band shares (as E2) and the paired correct - bug gap."""
    t = bug.index
    c = correct.loc[t]
    inb = lambda x: (x >= BAND[0]) & (x <= BAND[1])
    n, k = len(t), int((inb(c) & inb(bug)).sum())
    rng = np.random.default_rng(0)
    gap = (c - bug).to_numpy()
    boot = gap[rng.integers(n, size=(2000, n))].mean(1)
    return dict(n_tasks=n, both=k / n, both_ci95=cp_interval(k, n), correct_in_band=float(inb(c).mean()),
                bug_in_band=float(inb(bug).mean()), mean_p_correct=float(c.mean()), mean_p_bug=float(bug.mean()),
                gap=float(gap.mean()), gap_ci95=[float(x) for x in np.quantile(boot, [0.025, 0.975])])


def first_subtle(cells, rung):
    """One bug per task by the fixed class order (no model output used)."""
    out = pd.Series(dtype=float)
    for c in CLASSES:
        s = cells.get((rung, c))
        if s is not None:
            out = pd.concat([out, s[~s.index.isin(out.index)]])
    return out


def analyze_frame(m):
    """One model's rows in ONE layout -> per-rung yields (all tasks, per half) and that layout's rung picked on the
    calibration half."""
    assert m.layout.nunique() == 1 and not m.duplicated(["task_id", "rung", "version", "wording"]).any()
    assert set(m.rung) == set(LADDER)
    half = m.drop_duplicates("task_id").set_index("task_id").half
    cells = cell_means(m)
    cal = {r: float(cells[(r, "correct")][half.reindex(cells[(r, "correct")].index) == "cal"].mean()) for r in LADDER}
    chosen = select_rung(cal)
    table = {}
    for rung in LADDER:
        correct = cells[(rung, "correct")]
        row = dict(mean_p_correct=float(correct.mean()), n_tasks=len(correct), versions={})
        for v in VERSIONS[1:] + ("first_subtle",):
            bug = first_subtle(cells, rung) if v == "first_subtle" else cells.get((rung, v))
            if bug is None or not len(bug):
                continue
            row["versions"][v] = dict(all=yields(correct, bug), **{
                h: yields(correct, bug[half.reindex(bug.index) == h]) for h in ("cal", "eval")
                if (half.reindex(bug.index) == h).any()})
        table[str(rung)] = row
    return dict(cal_mean_p_correct={str(k): v for k, v in cal.items()}, chosen_rung=chosen,
                chosen_at_edge=chosen in (min(LADDER), max(LADDER)), rungs=table)


def analyze():
    d = load_items()
    models = {}
    for model in L.MODELS:
        df = pd.read_csv(csv_path(model), dtype={"task_id": str})
        assert len(df) == sum(map(len, grid(model, d["items"]))), "row count"
        assert set(df.layout) == set(LAYOUTS)
        models[model] = {lay: analyze_frame(df[df.layout == lay]) for lay in LAYOUTS}
    rates = {o: {f: (d["funnel"][o][f] / d["funnel"][o]["candidates"] if d["funnel"][o]["candidates"] else None)
                 for f in FILTERS} for o in OPERATORS}
    head = {}
    for m, by in models.items():
        rung = by[CAL_LAYOUT]["chosen_rung"]          # THE rung: calibrated in the merged layout
        head[m] = dict(chosen_rung=rung, calibration_layout=CAL_LAYOUT,
                       chosen_at_edge=by[CAL_LAYOUT]["chosen_at_edge"],
                       eval_first_subtle_at_chosen_rung={
                           lay: by[lay]["rungs"][str(rung)]["versions"]["first_subtle"]["eval"] for lay in LAYOUTS},
                       own_layout_rung={lay: by[lay]["chosen_rung"] for lay in LAYOUTS})
    res = dict(lane="EXPLORE", rung=0, band=list(BAND), target=TARGET, ladder={str(k): v for k, v in LADDER.items()},
               layouts=list(LAYOUTS), calibration_layout=CAL_LAYOUT, n_wordings=N_WORDINGS,
               headline=head, models=models, item_counts=d["counts"], filter_funnel=d["funnel"],
               filter_cumulative_pass_rate=rates, items_sha256=L.sha_file(ITEMS),
               csv_sha256={m: L.sha_file(csv_path(m)) for m in L.MODELS})
    L.write_json(os.path.join(RES, "analysis_bank_v5_dryrun.json"), res)
    print(json.dumps(head, indent=1))


def dry():
    toks = {m: L.load_tokenizer(m) for m in L.MODELS}
    items = load_items()["items"]
    out = {}
    for m in L.MODELS:
        g = grid(m, items)
        out[m] = dict(prompts=sum(map(len, g)), groups=len(g), padded_tokens=R.padded_tokens(g, toks[m]))
    prompts = sum(v["prompts"] for v in out.values())
    # two measured rates: explore_runs' 740 padded tok/s + 60 s load, and E2's 2,608 prompts in 415 s all-in
    out["min_by_tokens"] = (sum(out[m]["padded_tokens"] for m in L.MODELS) / 740 + 120) / 60
    out["min_by_e2_prompts"] = prompts * 415 / 2608 / 60
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["build", "score", "analyze", "dry"])
    ap.add_argument("--model", choices=L.MODELS)
    a = ap.parse_args(argv)
    if a.cmd == "score":
        assert a.model, "--model required"
        score(a.model)
    elif a.cmd == "dry":
        print(json.dumps(dry(), indent=1))
    else:
        {"build": build, "analyze": analyze}[a.cmd]()


if __name__ == "__main__":
    main()
