"""Paper C registered id lists (scripts/paper_c_confirm_list.py), the scorer's item-file refusals and the 37-item design
build. CPU only; no model, no weights. Programs and wrong item files are synthetic or ids only; the registered build reads
the repo's sources and prints no item text. Writes only to a temporary directory.

  nice -n 15 .venv/bin/python -B scripts/test_paper_c_confirm_list.py
"""
import contextlib, io, json, os, sys, tempfile, warnings

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import b8p0_lib as L
import paper_c_confirm_list as M
import paper_c_items as IT
import paper_c_lib as C
import paper_c_score as S

warnings.filterwarnings("ignore", category=SyntaxWarning)
CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}", flush=True)


def refused(f, *a, says=""):
    """True only for an AssertionError (and, with `says`, one whose message holds it)."""
    try:
        f(*a)
    except AssertionError as e:
        return says in str(e)
    return False


@contextlib.contextmanager
def patched(obj, **kw):
    old = {k: getattr(obj, k) for k in kw}
    try:
        for k, v in kw.items():
            setattr(obj, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


class Loaded(Exception):
    """Raised by the stand-in for load_model: the run got as far as a model load."""


def toy(k):
    ref = f"def f{k}(a, b):\n    total = a + b * {k}\n    return total"
    return ref, ref.replace("return total", "return a")


def main():
    tmp = tempfile.mkdtemp(prefix="paper_c_list_")

    print("1. matcher on synthetic programs")
    progs = {k: toy(k) for k in range(1, 7)}
    with contextlib.redirect_stdout(io.StringIO()):
        got = M.check_matcher(progs)
    check("planted copies all found, shuffled pairs none",
          got == dict(planted=24, found=24, shuffled_pairs=6, shuffled_ast_matches=0))
    ref = progs[1][0]
    m = M.match(progs, ['def f1(a, b):\n    """doc"""\n    # note\n    total = a + b*1\n    return total'])
    check("comments, docstrings and layout ignored", m == dict(ast={1}, renamed={1}))
    m = M.match(progs, [progs[2][1]])
    check("a match on the bug code alone counts", m == dict(ast={2}, renamed={2}))
    m = M.match(progs, [M.rename(ref)])
    check("a renamed copy matches only at level renamed", m == dict(ast=set(), renamed={1}))
    check("another program does not match", M.match(progs, ["def g():\n    return 0"]) == dict(ast=set(), renamed=set()))
    check("FAILING run: a pool program that does not parse is refused",
          refused(M.match, {1: ("def (", "x = 1")}, ["x = 1"], says="does not parse"))
    with patched(M, reformat=lambda c: "x = 0"):
        check("FAILING run: a planted copy that is not found stops the build",
              refused(M.check_matcher, progs, says="reformatted copy not found"))
    with patched(M, rename=lambda c: "x = 0"):
        check("FAILING run: a renamed copy that is not found stops", refused(M.check_matcher, progs, says="renamed copy"))
    with patched(M, reformat=lambda c: c):
        check("FAILING run: a plant that changes nothing stops", refused(M.check_matcher, progs, says="not a change"))
    check("FAILING run: two tasks sharing a reference are refused",
          refused(M.check_matcher, {**progs, 9: (progs[1][0], "x = 9")}))
    check("FAILING run: two tasks sharing a bug are refused",
          refused(M.check_matcher, {**progs, 9: ("x = 9", progs[1][1])}))
    check("FAILING run: a bug equal to its reference is refused",
          refused(M.check_matcher, {**progs, 9: ("x = 9", "x  =  9")}, says="equals its reference"))

    print("2. the lists, synthetic ids")
    ex = dict(effect_map_reference_scored=dict(confirm=[10, 11, 12]), e6_same_ast=dict(confirm=[12, 13], design=[2]),
              dropped_confirm=[10, 11, 12, 13], sensitivity_excluded_confirm=[14, 15],
              e6_same_after_renaming=dict(confirm=[12, 13, 9, 14], design=[2]))
    pool, block = list(range(1, 21)), [1, 2, 3]
    none = {b: dict(ast=set(), renamed=set()) for b in M.APPLIED + M.REPORTED}
    hit = {**none, M.APPLIED[0]: dict(ast={1, 16}, renamed={17}), M.APPLIED[-1]: dict(ast={14}, renamed=set()),
           M.REPORTED[0]: dict(ast={18}, renamed=set())}
    r = M.lists(pool, block, ex, hit)
    check("design drops the same-code id only, never a bank match", r["design"] == [1, 3])
    check("score drops every e6_same_ast id (in the 86 or not) and every applied bank match; reported banks and renamed "
          "matches do not", r["score"] == [4, 5, 6, 7, 8, 9, 10, 11, 15, 17, 18, 19, 20]
          and r["dropped"]["confirm_bank_ast_match"] == [14, 16]
          and r["dropped"]["confirm_same_code_scored_by_paper_c_models"] == [12, 13])
    check("subsets", r["without_4b_exposed"] == [4, 5, 6, 7, 8, 9, 15, 17, 18, 19, 20]
          and r["without_renamed"] == [4, 5, 6, 7, 8, 9, 17, 18, 19, 20])
    check("score_without_renamed also drops every same-after-renaming id",
          r["score_without_renamed"] == [4, 5, 6, 7, 8, 10, 11, 15, 17, 18, 19, 20]
          and "scored_by_paper_c_models_kept" not in r)
    for name, a in (("a duplicated pool id", (pool + [4], block, ex)), ("a block id outside the pool", (pool, block + [99], ex)),
                    ("a duplicated block id", (pool, block + [1], ex)),
                    ("an exposed id in the block", (pool, block + [13], ex)),
                    ("dropped_confirm not the union", (pool, block, dict(ex, dropped_confirm=[10, 11, 12]))),
                    ("a renaming list without a same-AST id",
                     (pool, block, dict(ex, e6_same_after_renaming=dict(confirm=[12, 9], design=[2])))),
                    ("a renaming id outside confirm",
                     (pool, block, dict(ex, e6_same_after_renaming=dict(confirm=[12, 13, 2], design=[2])))),
                    ("renamed list overlapping the drops", (pool, block, dict(ex, sensitivity_excluded_confirm=[13]))),
                    ("a design drop outside the block",
                     (pool, block, dict(ex, e6_same_ast=dict(confirm=[12, 13], design=[4]))))):
        check(f"FAILING run: {name} is refused", refused(M.lists, *a, none))

    print("3. the registered file")
    reg = S.load_list()
    with open(S.CONFIRM_LIST) as f:
        text = f.read()
    out = os.path.join(tmp, "list.json")
    said = [io.StringIO(), io.StringIO()]
    for buf in said:
        with contextlib.redirect_stdout(buf):
            M.main(["--out", out])
    check("main() says written the first time and unchanged the second",
          "\nwritten " in said[0].getvalue() and "\nunchanged " in said[1].getvalue())
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            M.main(["--ou", out])
        abbreviated = False
    except SystemExit:
        abbreviated = True
    check("FAILING run: an abbreviated option is refused", abbreviated)
    rows = L.load_mbpp()
    one = dict(items=M.read(M.POOL)["items"][:1])
    check("a pool bug is re-made from the reference", len(M.pool_programs(one, rows)) == 1)
    wrong = dict(items=[dict(one["items"][0], any_assert=dict(one["items"][0]["any_assert"], code_bug_sha256="0"))])
    check("FAILING run: a pool bug that does not reproduce is refused",
          refused(M.pool_programs, wrong, rows, says="does not reproduce"))
    with open(out) as f:
        check("a rebuild from the sources is byte-identical to the registered file", f.read() == text)
    ex_reg = M.read(M.EXPOSED)
    same_ast = set(ex_reg["e6_same_ast"]["confirm"])
    check("registered sizes 37 / 223 / 140 / 119 / 197, nested",
          [len(reg[k]) for k in ("design", "score", "without_4b_exposed", "without_renamed", "score_without_renamed")]
          == [37, 223, 140, 119, 197]
          and set(reg["without_renamed"]) < set(reg["without_4b_exposed"]) < set(reg["score"])
          and set(reg["score_without_renamed"]) < set(reg["score"]))
    check("no e6_same_ast task in any confirm list", len(same_ast) == 9 and not same_ast & set(reg["score"]))
    check("score_without_renamed is score minus e6_same_after_renaming",
          set(reg["score_without_renamed"]) == set(reg["score"]) - set(ex_reg["e6_same_after_renaming"]["confirm"]))
    check("writing the same text again is allowed", M.write(out, text) is False)
    check("FAILING run: a different existing file is not overwritten",
          refused(M.write, out, text + " ", says="refusing to overwrite") and open(out).read() == text)
    with patched(M, SIZES=dict(M.SIZES, design=38)):
        check("FAILING run: sizes that differ from the rulings stop the build", refused(M.build, says="sizes differ"))
    real_sha = M.sha_file
    with patched(M, sha_file=lambda p: "0" if p == M.POOL else real_sha(p)):
        check("FAILING run: another pool.json stops the build", refused(M.build, says="another pool.json"))
    e6 = "results/explore_e6_score_qwen.csv"
    with patched(M, sha_file=lambda p: "0" if p == e6 else real_sha(p)):
        check("FAILING run: an exposure score file that changed since the exposed ids stops the build",
              refused(M.build, says="changed since the exposed ids"))

    print("4. scorer refusals (ids only)")
    path = os.path.join(tmp, "items.json")

    def put(block, ids, jtask="code", **kw):
        d = dict(jtask=jtask, block=block, planned_T=1,
                 items=[dict(item=i, good="Task: toy good", bad="Task: toy bad") for i in ids], **kw)
        S.write_json(path, d)
        return d

    def no(block, ids, says, jtask="code"):
        return refused(S.check_items, path, put(block, ids, jtask), says=says)

    design, score = reg["design"], reg["score"]
    for block, want in (("design", design), ("confirm", score)):
        check(f"{block}: the registered ids are accepted, in any order",
              S.check_items(path, put(block, want)) is None and S.check_items(path, put(block, want[::-1])) is None)
        check(f"{block}: FAILING run: one id missing", no(block, want[1:], "1 missing, 0 extra, 0 repeated"))
        check(f"{block}: FAILING run: one id extra", no(block, want + [100000], "0 missing, 1 extra, 0 repeated"))
        check(f"{block}: FAILING run: one id twice", no(block, want + want[:1], "0 missing, 0 extra, 1 repeated"))
        check(f"{block}: FAILING run: reordered, one id in place of another",
              no(block, want[:0:-1] + want[-1:], "1 missing, 0 extra, 1 repeated"))
        check(f"{block}: FAILING run: a string id", no(block, [str(want[0])] + want[1:], "not an integer"))
        check(f"{block}: FAILING run: a float id", no(block, [float(want[0])] + want[1:], "not an integer"))
    check("FAILING run: the design list as a confirm file", no("confirm", design, "differ"))
    check("FAILING run: the score list as a design file", no("design", score, "differ"))
    full = sorted(design + reg["dropped"]["design_same_code_scored_by_paper_c_models"])
    check("FAILING run: the 40-item block as a design file", no("design", full, "0 missing, 3 extra"))
    nine = reg["dropped"]["confirm_same_code_scored_by_paper_c_models"]
    check("FAILING run: the 232 confirm ids", no("confirm", sorted(score + nine), "0 missing, 9 extra"))
    in86 = sorted(same_ast & set(ex_reg["effect_map_reference_scored"]["confirm"]))
    check("FAILING run: the old 226 (the three e6_same_ast ids inside the 86 added back)",
          len(in86) == 3 and no("confirm", sorted(score + in86), "0 missing, 3 extra"))
    check("FAILING run: the smaller list as a confirm file", no("confirm", reg["without_4b_exposed"], "missing"))
    check("FAILING run: a code file claiming to be qa (registered ids)", no("design", design, "committed qa", "qa"))
    check("FAILING run: a code file claiming to be qa (confirm)", no("confirm", score, "committed qa", "qa"))
    check("FAILING run: an unknown judging task", no("design", design, "unknown judging task", "Code"))
    check("FAILING run: an unknown block", no("Design", design, "unknown block"))
    qa = {b: os.path.join(C.DATA, f"items_qa_{b}.json") for b in ("design", "confirm")}
    qd = {}
    for b, p in qa.items():
        with open(p) as f:
            qd[b] = json.load(f)
    check("the committed qa files are accepted", all(S.check_items(qa[b], qd[b]) is None for b in qa))
    check("FAILING run: the qa design file as qa confirm",
          refused(S.check_items, qa["design"], dict(qd["design"], block="confirm"), says="committed qa"))
    bad_list = os.path.join(tmp, "bad_list.json")
    with open(bad_list, "w") as f:
        f.write(text.replace("\n", "\n ", 1))
    with patched(S, CONFIRM_LIST=bad_list):
        check("FAILING run: a list file with other bytes is refused",
              refused(S.check_items, path, put("design", design), says="not the registered list"))

    print("5. cmd_run: refusal before any model load; the list sha in run.json")
    wpath = os.path.join(tmp, "words.json")
    S.write_json(wpath, {})
    calls = []

    def load(*a):
        calls.append(a)
        raise Loaded

    def run(block, out, **kw):
        a = ["run", "--model", "mistral", "--items", path, "--out", out, "--block", block]
        with contextlib.redirect_stdout(io.StringIO()):
            return S.main(a)

    stubs = dict(use_final=lambda *a: [], load_tokenizer=lambda m: None, final_path=lambda *a: wpath)
    early = []
    spies = dict(load_prompts=lambda *a: early.append("prompts"), use_final=lambda *a: early.append("wordings"),
                 load_tokenizer=lambda m: early.append("tokenizer"))
    with patched(C, **spies), patched(S, load_model=load):
        put("design", design[1:])
        check("a wrong file is refused before the prompts, wording gate or tokenizer are touched",
              refused(run, "design", os.path.join(tmp, "early"), says="registered list") and not early)
    with patched(C, **stubs), patched(S, load_model=load, check_frozen=lambda *a: "f"):
        for block, want in (("design", design), ("confirm", score)):
            out = os.path.join(tmp, f"no_{block}")
            put(block, want[1:])
            check(f"{block}: FAILING run: a wrong file stops with no output directory and no model load",
                  refused(run, block, out, says="registered list") and not os.path.exists(out) and not calls)
            put(block, want, jtask="qa")
            check(f"{block}: FAILING run: the same ids as qa stop likewise",
                  refused(run, block, out, says="committed qa") and not os.path.exists(out) and not calls)
            out = os.path.join(tmp, f"yes_{block}")
            put(block, want)
            try:
                run(block, out)
            except Loaded:
                pass
            with open(os.path.join(out, "run.json")) as f:
                head = json.load(f)
            check(f"{block}: the registered file reaches the model load; run.json records the list sha",
                  len(calls) == 1 and head["confirm_list_sha256"] == S.CONFIRM_LIST_SHA and head["n_items"] == len(want))
            check(f"{block}: the frozen file is read for confirm only",
                  head["frozen_sha256"] == ("f" if block == "confirm" else None))
            calls.clear()

    print("6. item builder: the 37")
    rows = [dict(task_id=k, prompt=f"Write add{k}.", code=f"def add{k}(a):\n    return a + {k + 2}") for k in range(40)]
    pool = dict(items=[])
    for r in rows:
        refc = L.render_solution(r["code"])
        spec = tuple(L.sites(L.split_solution(refc)[0])[0][:4])
        pool["items"].append(dict(task_id=r["task_id"], any_assert=dict(spec=list(spec),
                                  code_bug_sha256=C.sha_text(L.mutate(refc, spec)))))
    blk = dict(status="final", block=[dict(task_id=i["task_id"], **i["any_assert"]) for i in pool["items"]],
               counts=dict(items=40))
    args = (pool, blk, rows, "{task}\n{code}", L.mutate, L.render_solution, L.split_solution)
    keep = [k for k in range(40) if k not in (3, 7, 9)]
    got = IT.build_design(*args, keep=keep[::-1])
    check("37 kept ids, in block order; the block is left as it was",
          [i["item"] for i in got] == keep and len(blk["block"]) == 40)
    check("FAILING run: a registered id outside the block", refused(IT.build_design, *args, keep + [99], says="subset"))
    check("FAILING run: a registered id twice", refused(IT.build_design, *args, keep + keep[:1], says="subset"))

    bad = json.loads(json.dumps([pool, blk]))
    bad[0]["items"][0]["any_assert"]["code_bug_sha256"] = bad[1]["block"][0]["code_bug_sha256"] = "0"
    check("FAILING run: a bug that does not reproduce is refused",
          refused(IT.build_design, bad[0], bad[1], *args[2:], says="does not reproduce"))

    cap = {}
    block_path = os.path.join(C.DATA, "design_block.json")
    before, csha = C.sha_file(block_path), C.sha_file
    with patched(L, write_json=lambda p, o: cap.update(path=p, obj=o)), \
            patched(C, sha_file=lambda p: "unwritten" if p == cap.get("path") else csha(p)), \
            contextlib.redirect_stdout(io.StringIO()):
        IT.main()
    o = cap["obj"]
    check("main(): the registered design ids, planned_T from the score list, list sha recorded, block unchanged",
          sorted(i["item"] for i in o["items"]) == design and o["planned_T"] == len(score) and o["block"] == "design"
          and o["confirm_list_sha256"] == S.CONFIRM_LIST_SHA and csha(block_path) == before)
    S.write_json(path, o)
    check("the file main() builds is accepted by the scorer", S.check_items(path, o) is None)
    for name in ("pool.json", "design_block.json"):
        src = dict(reg["sources"], **{f"data/paper_c/{name}": "0"})
        with patched(S, load_list=lambda s=src: dict(reg, sources=s)), patched(L, write_json=lambda p, o: cap.clear()):
            check(f"FAILING run: a list built from another {name} stops the builder",
                  refused(IT.main, says="built from another"))

    print(f"\n{'ALL OK' if all(CHECKS) else 'FAILED'}: {sum(CHECKS)}/{len(CHECKS)} checks")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
