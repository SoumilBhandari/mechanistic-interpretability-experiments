"""Paper C T2, stage S0a (DESIGN_PAPER_C_T2.md rev 2). CPU only; no model. Builds the code-review item pool and the
design block. Imports the B8'-0 builder and sandbox read-only; model-free mutants run only inside that sandbox.

  nice -n 15 .venv/bin/python -B src/paper_c_s0a.py [--stage-a-ids 1,2,...] [--crosscheck]
      -> data/paper_c/pool.json, data/paper_c/design_block.json

Two acceptance rules are counted (design §3 and §8). Both need: the reference passes every original assert and every
MBPP+ case; the mutator's frozen operator and token-delta rules (both B8'-0 tokenizers); the mutant loads; its full
MBPP+ run is not killed.
  any_assert    the mutant fails >= 1 original assert (the shown one counts). This is C's pool (items[*].any_assert).
  shown_assert  B8'-0's rule: the mutant passes the shown assert (test_list[0]) and fails >= 1 other original assert.
One bug per task under each rule, B8'-0's choice: fewest failing MBPP+ cases, then operator order, context, token, ordinal.
No B8'-0 generation, score or result file is read. Only task ids enter the design block, from the selection code.
--crosscheck recomputes the shown_assert choice with b8p0_lib.find_bug and asserts equality.
"""
import argparse, collections, difflib, os, sys
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b8p0_lib as L
import b8p0_smoke as SMOKE      # N_TASKS only; importing it runs nothing

OUT = os.path.join(L.ROOT, "data", "paper_c")
DESIGN_DOC = os.path.join(L.ROOT, "DESIGN_PAPER_C_T2.md")
PREREG = os.path.join(L.ROOT, "PREREG_PAPER_C.md")
DESIGN_SIZE, WORKERS = 40, 3
RULES = ("any_assert", "shown_assert")


def check(spec, row, C, toks):
    """-> None or {bug, failed, cases, asserts_failed, rules}. Same steps as L.check_spec, with both assert rules."""
    Cb = L.mutate(C, spec)
    if Cb is None:
        return None
    if any(abs(len(L.encode(t, Cb)) - len(L.encode(t, C))) > L.max_token_delta(spec[0]) for t in toks.values()):
        return None
    inner = L.split_solution(Cb)[0]
    r = L.run_code(inner, row, asserts=row["test_list"], imports=row["test_imports"])
    if not (r["loaded"] and not all(r["asserts"])):
        return None
    full = L.run_code(inner, row, full=True)
    if full["killed"] or full["failed"] is None:
        return None
    rules = ["any_assert"] + (["shown_assert"] if r["asserts"][0] and not all(r["asserts"][1:]) else [])
    return dict(bug=Cb, failed=full["failed"], cases=full["cases"],
                asserts_failed=[i for i, ok in enumerate(r["asserts"]) if not ok], rules=rules)


def diff_tokens(tok, C, Cb):
    """Signed token-length change, and the size of the changed token span on each side."""
    a, b = L.encode(tok, C), L.encode(tok, Cb)
    ops = [o for o in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes() if o[0] != "equal"]
    return dict(delta=len(b) - len(a), removed=sum(i2 - i1 for _, i1, i2, _, _ in ops),
                added=sum(j2 - j1 for _, _, _, j1, j2 in ops))


def task(row, toks, pool):
    """-> (status, {rule: entry or None})."""
    try:
        C = L.render_solution(row["code"].strip())
    except AssertionError:
        return "reference_unrenderable", {}
    inner = L.split_solution(C)[0]
    if not L.passes_everything(inner, row):
        return "reference_fails", {}
    specs = sorted(set(tuple(s[:4]) for s in L.sites(inner)),
                   key=lambda s: (list(L.OPERATORS).index(s[0]), s[1], s[2], s[3]))
    res = list(pool.map(lambda s: check(s, row, C, toks), specs))
    out = {}
    for rule in RULES:
        ok = [(r["failed"], i, s, r) for i, (s, r) in enumerate(zip(specs, res)) if r and rule in r["rules"]]
        if not ok:
            out[rule] = None
            continue
        _, _, spec, r = min(ok, key=lambda x: x[:2])
        before, after = [(x, y) for x, y in zip(inner.split("\n"), L.split_solution(r["bug"])[0].split("\n")) if x != y][0]
        out[rule] = dict(kind=spec[0], spec=list(spec), line_before=before, line_after=after,
                         code_bug_sha256=L.sha_text(r["bug"]), n_candidates=len(specs), n_accepted=len(ok),
                         asserts_failed=r["asserts_failed"], mbppplus_failed=r["failed"], mbppplus_cases=r["cases"],
                         diff_tokens={m: diff_tokens(t, C, r["bug"]) for m, t in toks.items()})
    return ("accepts" if out["any_assert"] else "no_accepted_bug"), out


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--stage-a-ids", default="", help="B8'-0 stage A calibration task ids, comma separated (ids only)")
    ap.add_argument("--crosscheck", action="store_true")
    ap.add_argument("--final-no-stage-a", action="store_true",
                    help="advisor 2026-12-22: B8'-0 stopped before calibration, so no stage A ids; the block is final as smoke + top-up")
    a = ap.parse_args(argv)
    assert not (a.final_no_stage_a and a.stage_a_ids), "--final-no-stage-a excludes --stage-a-ids"
    stage_a = [int(x) for x in a.stage_a_ids.split(",") if x]
    toks = {m: L.load_tokenizer(m) for m in L.MODELS}
    rows = L.load_mbpp()              # sha256(str(task_id)) order, without L.EXCLUDED_TASKS
    pool_exec = ThreadPoolExecutor(WORKERS)
    items, status = [], {}
    for n, row in enumerate(rows, 1):
        tid = row["task_id"]
        st, out = task(row, toks, pool_exec)
        status[tid] = st
        if st == "accepts":
            items.append(dict(task_id=tid, task_sha=L.sha_text(str(tid)), **out))
        if a.crosscheck:
            got = None if st.startswith("reference") else \
                L.find_bug(row, {"ref": L.render_solution(row["code"].strip())}, toks, pool=pool_exec)
            mine = out.get("shown_assert")
            assert (got is None) == (mine is None), ("crosscheck", tid)
            if got:
                assert got["spec"] == mine["spec"] and got["n_accepted"] == mine["n_accepted"], ("crosscheck", tid)
        if n % 50 == 0:
            print(f"{n}/{len(rows)} tasks, {len(items)} accept", flush=True)
    counts = dict(tasks=len(rows), excluded=len(L.EXCLUDED_TASKS),
                  status=dict(collections.Counter(status.values())),
                  any_assert=len(items), shown_assert=sum(i["shown_assert"] is not None for i in items),
                  same_bug_under_both=sum(bool(i["shown_assert"]) and i["shown_assert"]["spec"] == i["any_assert"]["spec"]
                                          for i in items),
                  kinds={r: dict(collections.Counter(i[r]["kind"] for i in items if i[r])) for r in RULES})
    meta = dict(dataset=L.DATASET, dataset_rev=L.DATASET_REV, design_doc_sha256=L.sha_file(DESIGN_DOC),
                builder_sha256=L.sha_file(os.path.abspath(__file__)), b8p0_lib_sha256=L.sha_file(L.__file__),
                b8p0_sandbox_sha256=L.sha_file(L.SB.__file__), excluded_tasks=L.excluded_manifest(),
                tokenizers={m: dict(repo=L.PINS[m]["repo"], rev=L.PINS[m]["rev"]) for m in toks})
    os.makedirs(OUT, exist_ok=True)
    pool_path = os.path.join(OUT, "pool.json")
    L.write_json(pool_path, dict(meta, counts=counts, items=items,
                                 not_in_pool={str(t): s for t, s in status.items() if s != "accepts"}))

    # design block (PREREG_PAPER_C ratification 3): DESIGN_SIZE ITEMS, each a task with a verified bug. Closed source set
    # (B8'-0 smoke ids, stage A calibration ids), then top-up in sha order. A scored id without a bug is not an item.
    in_pool = {i["task_id"]: i for i in items}
    scored = {r["task_id"]: ["b8p0_smoke"] for r in rows[:SMOKE.N_TASKS]}
    for t in stage_a:
        assert t in status, t
        scored.setdefault(t, []).append("b8p0_stageA_calibration")
    source = {t: s for t, s in scored.items() if t in in_pool}
    for i in items:                    # items are in sha order
        if len(source) >= DESIGN_SIZE:
            break
        if i["task_id"] not in scored:
            source[i["task_id"]] = ["sha_topup"]
    order = sorted(source, key=lambda t: L.sha_text(str(t)))
    block = [dict(task_id=t, source=source[t], kind=in_pool[t]["any_assert"]["kind"], spec=in_pool[t]["any_assert"]["spec"],
                  code_bug_sha256=in_pool[t]["any_assert"]["code_bug_sha256"],
                  has_shown_assert_bug=bool(in_pool[t]["shown_assert"])) for t in order]
    without = [dict(task_id=t, source=s) for t, s in scored.items() if t not in in_pool]
    confirm = [i["task_id"] for i in items if i["task_id"] not in source and i["task_id"] not in scored]
    assert len(block) == DESIGN_SIZE or len(block) > DESIGN_SIZE and all(source[t] != ["sha_topup"] for t in source)
    assert not set(source) & set(confirm)
    L.write_json(os.path.join(OUT, "design_block.json"), dict(
        status=("stage A ids included" if stage_a else
                "final: no stage A ids (B8'-0 stopped at stage A on yield before any scoring; advisor ruling 2026-12-22), smoke + sha top-up"
                if a.final_no_stage_a else "provisional: B8'-0 stage A calibration ids not yet fixed"),
        unit="item = one task with its one verified bug (bad and good version)",
        design_doc_sha256=meta["design_doc_sha256"], prereg_sha256=L.sha_file(PREREG),
        builder_sha256=meta["builder_sha256"], pool_sha256=L.sha_file(pool_path), design_size=DESIGN_SIZE,
        block=block, scored_without_item=without,
        counts=dict(items=len(block), items_with_shown_assert_bug=sum(b["has_shown_assert_bug"] for b in block),
                    by_source=dict(collections.Counter(s for b in block for s in b["source"])),
                    confirm_before_ast_drop=len(confirm),
                    confirm_before_ast_drop_shown_assert=sum(bool(in_pool[t]["shown_assert"]) for t in confirm)),
        topup_rule="sha256(str(task_id)) ascending over pool tasks (any_assert) outside the closed source set",
        confirm_rule="pool minus this block; the Paper A AST-identity drop is NOT yet applied"))
    print(counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
