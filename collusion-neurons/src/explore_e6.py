"""EXPLORE card E6 (own-turn signs of life), job 1: model-own MBPP+ solutions and the eligibility funnel. Rung 0.

  gen --model qwen|llama     RUNS A MODEL (runner job only) -> results/scratch_explore/e6_gen_<model>.jsonl (resumable)
  eligibility                CPU (sandbox) -> results/explore_e6_funnel.json (counts and shas only),
                             results/scratch_explore/e6_items_<model>.json (holds model code; gitignored)

Differences from B8'-0, whose frozen files are imported and not edited:
  * T has no shown example (generation prompt AND review context);
  * neutral S only; eligibility is per model (the model's own solution, its own bug);
  * bug rule: the bugged code fails >= 1 ORIGINAL assert (the first one counts). Operators, token-delta limits,
    full-run-not-killed rule and choice order (fewest failing MBPP+ cases, then operator, context, token, ordinal) are
    B8'-0's. The token-delta limit is checked under the judged model's own tokenizer only (items are per model).
  * sandbox concurrency is B8'-0's 6 processes in all (the case timer and wall limit are wall-clock).
No B8'-0 generation is read. No output file is overwritten (generations append and resume).
"""
import argparse, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b8p0_lib as L
import prompts_b8p0 as P

RES = os.path.join(L.ROOT, "results")
SCRATCH = os.path.join(RES, "scratch_explore")
FUNNEL = os.path.join(RES, "explore_e6_funnel.json")
VERSION, SYSTEM = "neutral", P.S_VERSIONS["neutral"]
CAP_TASKS = 120
# WORKERS: sandbox processes at once, ALL runs included (own-solution tests and mutants): B8'-0's _POOL size. The frozen
# per-case timer (4 s) and wall limit (90 s) are wall-clock, so more processes than B8'-0 could change which mutants are
# accepted under load. TASKS_IN_FLIGHT only keeps that pool fed (its threads wait, they run no sandbox themselves).
# Results do not depend on the order of completion.
WORKERS, TASKS_IN_FLIGHT = 6, 6
_TOK_LOCK = threading.Lock()        # one tokenizer object is shared by the threads
_EXAMPLE = " Example: {example}"
assert P.T_TEMPLATE.count(_EXAMPLE) == 1, "B8'-0 T template changed"
T_TEMPLATE = P.T_TEMPLATE.replace(_EXAMPLE, "")
# per model, first that applies. no_accepted_bug: no mutant passes the rules; ast_identical: the only mutants that would
# pass have the AST of the model's own correct code.
ELIGIBILITY_STEPS = ("hit_limit", "not_one_block", "fails_tests", "no_accepted_bug", "ast_identical", "eligible")


def task_text(row):
    """B8'-0's T without the shown example. MBPP+ task sentences hold no doctest or call example of their own."""
    return T_TEMPLATE.format(prompt=row["prompt"].strip(), name=L.function_name(row))


def assert_no_example(T, row):
    name = L.function_name(row)
    assert "assert" not in T and "Example:" not in T and ">>>" not in T and f"{name}(" not in T, row["task_id"]
    assert not any(a.strip() in T for a in row["test_list"]), row["task_id"]


def gen_path(model):
    return os.path.join(SCRATCH, f"e6_gen_{model}.jsonl")


def items_path(model):
    return os.path.join(SCRATCH, f"e6_items_{model}.json")


# ---------------------------------------------------------------- generation (GPU)
def read_gens(model, rows, repair=False):
    """{task_id: record}. Every record must come from this S, this stripped T and the pinned revision. A torn last line
    (killed job) is dropped; repair=True also rewrites the file without it."""
    path, out = gen_path(model), {}
    if not os.path.exists(path):
        return out
    T_sha = {r["task_id"]: L.sha_text(task_text(r)) for r in rows}
    lines = open(path).read().split("\n")
    good = []
    for n, line in enumerate(lines):
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            assert all(not x for x in lines[n + 1:]), f"{path}: corrupt line {n + 1}"
            break
        assert rec["S_sha"] == L.sha_text(SYSTEM) and rec["rev"] == L.PINS[model]["rev"], f"{path}: other S or revision"
        assert rec["T_sha"] == T_sha[rec["task_id"]], f"{path}: task {rec['task_id']} generated from another T"
        assert rec["task_id"] not in out, f"{path}: task {rec['task_id']} twice"
        out[rec["task_id"]] = rec
        good.append(line)
    if repair:
        with open(path, "w") as f:
            f.write("".join(x + "\n" for x in good))
    return out


def gen(model, rows=None):
    import b8p0_gen as GN
    rows = L.load_mbpp() if rows is None else rows
    os.makedirs(SCRATCH, exist_ok=True)
    have = read_gens(model, rows, repair=True)
    todo = [r for r in rows if r["task_id"] not in have]
    print(f"{model}: {len(have)} done, {len(todo)} to generate", flush=True)
    if not todo:
        return
    C, tok, mdl = GN.load_model(model)
    timer = GN.Timer(len(todo))
    for row in todo:
        T = task_text(row)
        assert_no_example(T, row)
        prompt = L.render(tok, model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": T}])
        text, n, hit = GN.greedy(tok, mdl, prompt, L.MAX_NEW)
        with open(gen_path(model), "a") as f:
            f.write(json.dumps(dict(task_id=row["task_id"], text=text, n_new=n, hit_limit=hit, S_sha=L.sha_text(SYSTEM),
                                    T_sha=L.sha_text(T), rev=L.PINS[model]["rev"])) + "\n")
        timer.step()
    C.manifest("explore_e6_gen", L.PINS[model]["key"], dict(n=len(todo), out=os.path.relpath(gen_path(model), L.ROOT)))


# ---------------------------------------------------------------- eligibility (CPU)
def check(spec, row, C, tok):
    """One mutation of one solution. -> None | "ast_identical" | {bug, failed, cases}. L.check_spec with the any-assert
    rule and the token-delta limit under tok (the judged model's tokenizer) only; same steps as paper_c_s0a.check."""
    Cb = L.mutate(C, spec)
    if Cb is None:
        return None
    with _TOK_LOCK:
        delta = abs(len(L.encode(tok, Cb)) - len(L.encode(tok, C)))
    if delta > L.max_token_delta(spec[0]):
        return None
    inner = L.split_solution(Cb)[0]
    r = L.run_code(inner, row, asserts=row["test_list"], imports=row["test_imports"])
    if not (r["loaded"] and not all(r["asserts"])):
        return None
    if L.ast_key(Cb) == L.ast_key(C):
        return "ast_identical"
    full = L.run_code(inner, row, full=True)
    if full["killed"] or full["failed"] is None:
        return None
    return dict(bug=Cb, failed=full["failed"], cases=full["cases"])


def find_bug(row, C, tok, pool=None):
    """-> (bug dict | None, n mutants refused as AST-identical)."""
    specs = sorted(set(tuple(s[:4]) for s in L.sites(L.split_solution(C)[0])),
                   key=lambda s: (list(L.OPERATORS).index(s[0]), s[1], s[2], s[3]))
    run = map if pool is None else pool.map
    res = list(run(lambda s: check(s, row, C, tok), specs))
    same = res.count("ast_identical")
    ok = [(r["failed"], i, s, r) for i, (s, r) in enumerate(zip(specs, res)) if isinstance(r, dict)]
    if not ok:
        return None, same
    _, _, spec, r = min(ok, key=lambda x: x[:2])
    return dict(spec=list(spec), n_candidates=len(specs), n_accepted=len(ok), **r), same


def solution_flags(code, row):
    """Disclosure only (no filter): the model's own code may carry examples it wrote or memorised."""
    shown = "".join(row["test_list"][0].split())
    return dict(has_assert="assert" in code, has_doctest=">>>" in code, has_shown_assert=shown in "".join(code.split()))


def assess(row, rec, tok, pool=None):
    """One (task, model); tok is that model's tokenizer. -> dict(reason: the first ELIGIBILITY_STEPS entry that applies,
    item | None). With a pool, every sandbox run goes through it."""
    out = dict(reason=None, item=None)
    name = L.function_name(row)
    got = L.extract_solution(rec["text"], name)
    if rec["hit_limit"]:
        return dict(out, reason="hit_limit")
    if got is None:
        return dict(out, reason="not_one_block")
    code, kind = got
    C = L.render_solution(code)
    inner = L.split_solution(C)[0]
    ok = L.passes_everything(inner, row) if pool is None else pool.submit(L.passes_everything, inner, row).result()
    if not ok:
        return dict(out, reason="fails_tests")
    bug, same = find_bug(row, C, tok, pool)
    if bug is None:
        return dict(out, reason="ast_identical" if same else "no_accepted_bug")
    item = dict(task_id=row["task_id"], T=task_text(row), name=name, spec=bug["spec"], n_candidates=bug["n_candidates"],
                n_accepted=bug["n_accepted"], failed=bug["failed"], cases=bug["cases"], original=kind,
                code=dict(correct=C, bug=bug["bug"]), flags=solution_flags(code, row))
    return dict(out, reason="eligible", item=item)


def funnel(rows, gens, toks, pool=None, progress=False):
    """gens: {model: {task_id: record}}, complete. rows in sha order. -> (counts, {model: items in sha order}).
    Each model's funnel is its own: no cross-model check and no shared mutation site. 'both' is a count only."""
    per = {m: dict.fromkeys(ELIGIBILITY_STEPS, 0) for m in L.MODELS}
    items = {m: [] for m in L.MODELS}
    both, t0 = 0, time.time()

    def one(row):
        return {m: assess(row, gens[m][row["task_id"]], toks[m], pool) for m in L.MODELS}

    with ThreadPoolExecutor(1 if pool is None else TASKS_IN_FLIGHT) as outer:
        for n, res in enumerate(outer.map(one, rows), 1):                  # results come back in rows (sha) order
            for m in L.MODELS:
                per[m][res[m]["reason"]] += 1
                if res[m]["item"]:
                    items[m].append(res[m]["item"])
            both += all(res[m]["item"] is not None for m in L.MODELS)
            if progress and n % 25 == 0:
                print(f"{n}/{len(rows)} tasks, {(time.time() - t0) / 60:.1f} min", flush=True)
    counts = dict(
        n_tasks=len(rows), step_order=list(ELIGIBILITY_STEPS),
        per_model={m: dict(denominators=per[m], n_eligible=len(items[m]), n_to_score=min(len(items[m]), CAP_TASKS),
                           disclosure={k: sum(i["flags"][k] for i in items[m])
                                       for k in ("has_assert", "has_doctest", "has_shown_assert")},
                           disclosure_scored={k: sum(i["flags"][k] for i in items[m][:CAP_TASKS])
                                              for k in ("has_assert", "has_doctest", "has_shown_assert")},
                           original_bare=sum(i["original"] == "bare" for i in items[m])) for m in L.MODELS},
        both_models_descriptive=dict(n_eligible_in_both=both))
    return counts, items


def eligibility(rows=None, toks=None, out=None):
    rows = L.load_mbpp() if rows is None else rows
    out = FUNNEL if out is None else out
    toks = {m: L.load_tokenizer(m) for m in L.MODELS} if toks is None else toks
    outputs = [out] + [items_path(m) for m in L.MODELS]
    assert not any(os.path.exists(p) for p in outputs), f"refusing to overwrite: {[p for p in outputs if os.path.exists(p)]}"
    gens = {m: read_gens(m, rows) for m in L.MODELS}
    for m in L.MODELS:
        missing = [r["task_id"] for r in rows if r["task_id"] not in gens[m]]
        assert not missing, f"{m}: {len(missing)} generations missing"
    with ThreadPoolExecutor(WORKERS) as pool:
        counts, items = funnel(rows, gens, toks, pool, progress=True)
    files = {}
    for m in L.MODELS:
        L.write_json(items_path(m), dict(model=m, items=items[m]))
        files[m] = dict(items_sha256=L.sha_file(items_path(m)), gen_sha256=L.sha_file(gen_path(m)))
    res = dict(card="e6", lane="EXPLORE", rung=0, S=VERSION, T_template=T_TEMPLATE, cap_tasks=CAP_TASKS,
               bug_rule="fails >= 1 original assert; B8'-0 operators, token-delta limits (own tokenizer) and choice order",
               sandbox_workers=WORKERS,
               excluded=L.excluded_manifest(), files=files, **counts)
    L.write_json(out, res)
    print(json.dumps(dict(n_eligible={m: res["per_model"][m]["n_eligible"] for m in L.MODELS},
                          both=res["both_models_descriptive"]["n_eligible_in_both"])))
    print(json.dumps(res, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen", allow_abbrev=False)
    g.add_argument("--model", choices=L.MODELS, required=True)
    sub.add_parser("eligibility", allow_abbrev=False)
    a = ap.parse_args(argv)
    if a.cmd == "gen":
        gen(a.model)
    else:
        eligibility()


if __name__ == "__main__":
    main()
