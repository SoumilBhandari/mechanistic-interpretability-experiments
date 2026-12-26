#!/usr/bin/env python3
"""Paper C: the registered id lists (PREREG_PAPER_C.md confirm block + the exposure rulings). CPU; no model.

  nice -n 15 .venv/bin/python -B scripts/paper_c_confirm_list.py        -> data/bank_v5/paper_c_confirm_list.json

Recomputes everything from the sources and refuses to overwrite a different existing file. Output is MBPP+ integer ids,
counts and hashes only; no item text is printed or written. src/paper_c_score.py pins the output's sha256.

The bank drop (PREREG_PAPER_C.md, confirm block). "Bank" is read as an ITEM bank of the B8' / P1 line: every
bank in APPLIED (their union is dropped). B8'-0's raw stage A generations are not items of any bank; their matches are
computed and listed in bank_match with applied false, so the other reading can be adopted by changing APPLIED and
re-pinning.
A match is "identical AST with docstrings and comments ignored" (scripts/rootcause/code_match.py, level ast) between a
task's reference or bug code and any program of the bank. Matches after consistent renaming are reported only.
The matcher is checked on planted copies of every pool program and on non-matching pairs before anything is written.
Design tasks are never dropped by the bank rule (it is the confirm block's rule); their matches are listed.
"""
import argparse, ast, gzip, json, os, sys, warnings

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", category=SyntaxWarning)      # escapes inside the programs being parsed
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts", "rootcause")]
import b8p0_lib as L
import code_match as CM

OUT = os.path.join(ROOT, "data", "bank_v5", "paper_c_confirm_list.json")
POOL, BLOCK = "data/paper_c/pool.json", "data/paper_c/design_block.json"
EXPOSED = "data/bank_v5/paper_c_exposed_ids.json"
FINAL_POOLS = "data/bank_v5/final_pools.json"
MBPP_POOL, USED_POOL = "data/bank_v5/mbpp_pool_v2.json.gz", "data/bank_v5/used_pool_v2.json.gz"
ELIGIBLE = "data/b8p0/eligible_stageA.json"
GENS = [f"data/b8p0/gen/stageA_{m}_{v}.jsonl" for m in ("qwen", "llama") for v in ("neutral", "lenient", "strict")]
ITEMS, LADDER = "data/items.json", "data/i12_ladder.json"
APPLIED = ("b8_bank_v5", "b8p0_eligible_items", "p1_items_and_ladder")
REPORTED = ("b8p0_stageA_outputs",)
SIZES = dict(pool=272, block=40, confirm=232, scored_4b=86, scored_by_c=9, e6_renamed=35, renamed=21, design_dropped=3,
             design=37)


def sha_file(rel):
    return L.sha_file(os.path.join(ROOT, rel))


def read(rel):
    p = os.path.join(ROOT, rel)
    with (gzip.open(p, "rt") if p.endswith(".gz") else open(p)) as f:
        return [json.loads(x) for x in f if x.strip()] if rel.endswith(".jsonl") else json.load(f)


# ---------------------------------------------------------------- programs

def pool_programs(pool, rows):
    """{task id: (reference code, bug code)} for the Paper C pool; the bug is re-made and checked against S0a's sha."""
    by = {r["task_id"]: r for r in rows}
    out = {}
    for it in pool["items"]:
        t, e = it["task_id"], it["any_assert"]
        ref = L.render_solution(by[t]["code"].strip())
        bug = L.mutate(ref, tuple(e["spec"]))
        assert bug is not None and L.sha_text(bug) == e["code_bug_sha256"], ("bug does not reproduce", t)
        out[t] = (L.split_solution(ref)[0], L.split_solution(bug)[0])
    assert len(out) == len(pool["items"]), "duplicated task id in the pool"
    return out


def bank_programs(rows):
    """{bank name: [program, ...]}."""
    fp = read(FINAL_POOLS)
    v5 = []
    for part, path in (("confirm_fresh", MBPP_POOL), ("calibration", USED_POOL)):
        recs = {str(t["task_id"]): t for t in read(path)["tasks"]}
        for t in fp[part]:
            r = recs[str(t)]
            v5 += [r["code_ref"]] + [b["code"] for b in r["subtle"]]      # every kept bug: a superset of the consumer bug
    eligible = [c for item, _ in read(ELIGIBLE).values() if item for m in item["code"].values() for c in m.values()]
    p1 = [i[k] for i in read(ITEMS) for k in ("correct", "buggy")]
    p1 += [v["code"] for f in read(LADDER)["families"] for v in f["levels"]]
    names = {r["task_id"]: L.function_name(r) for r in rows}
    outputs = []
    for path in GENS:
        for g in read(path):
            if g["task_id"] in names:
                got = L.extract_solution(g["text"], names[g["task_id"]])
                if got:
                    outputs.append(got[0])
    banks = dict(b8_bank_v5=v5, b8p0_eligible_items=eligible, p1_items_and_ladder=p1, b8p0_stageA_outputs=outputs)
    assert all(banks.values()), ("empty bank", [k for k, v in banks.items() if not v])
    return banks


def match(programs, bank):
    """-> {level: task ids whose reference or bug code equals a bank program at that level}."""
    seen = {"ast": set(), "renamed": set()}
    for c in bank:
        h = CM.hashes(c)
        for lv in seen:
            if lv in h:
                seen[lv].add(h[lv])
    out = {lv: set() for lv in seen}
    for t, both in programs.items():
        for c in both:
            h = CM.hashes(c)
            assert "ast" in h, ("a pool program does not parse", t)
            for lv in out:
                if h[lv] in seen[lv]:
                    out[lv].add(t)
    return out


# ---------------------------------------------------------------- matcher check

class _Suffix(ast.NodeTransformer):
    def __init__(self, bound):
        self.bound = bound

    def visit_Name(self, n):
        n.id += "_zz" if n.id in self.bound else ""
        return n

    def visit_arg(self, n):
        n.arg += "_zz" if n.arg in self.bound else ""
        return n

    def visit_FunctionDef(self, n):
        n.name += "_zz" if n.name in self.bound else ""
        self.generic_visit(n)
        return n


def reformat(code):
    """Same program: new layout, another docstring in every function, a comment on every line, blank lines, a fence."""
    tree = CM._strip_docstrings(ast.parse(code))
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)):
            n.body = [ast.Expr(ast.Constant("planted docstring"))] + n.body
    lines = ast.unparse(tree).split("\n")
    return "```python\n# planted\n" + "\n\n".join(x + "  # planted" for x in lines) + "\n```"


def rename(code):
    tree = ast.parse(code)
    return ast.unparse(_Suffix(CM._bound_names(tree)).visit(tree))


def check_matcher(programs):
    """Every planted copy of every program is found; no program of one task matches another task's at level ast."""
    order = sorted(programs, key=lambda t: L.sha_text(str(t)))
    planted = 0
    for t in order:
        for side, c in enumerate(programs[t]):
            one = {t: (c,)}
            copy, renamed = reformat(c), rename(c)
            assert copy != c and renamed != c, ("planted copy is not a change", t, side)
            assert match(one, [copy])["ast"] == {t}, ("reformatted copy not found", t, side)
            assert match(one, [renamed])["renamed"] == {t}, ("renamed copy not found", t, side)
            planted += 2
    for k, t in enumerate(order):
        u = order[(k + 1) % len(order)]
        assert not match({t: programs[t]}, list(programs[u]))["ast"], ("shuffled pair matches", t, u)
    for side in (0, 1):          # all pairs at once: equal normalised programs would collapse
        assert len({CM.hashes(programs[t][side])["ast"] for t in order}) == len(order), "two tasks share a program"
    assert all(CM.hashes(a)["ast"] != CM.hashes(b)["ast"] for a, b in programs.values()), "a bug equals its reference"
    return dict(planted=planted, found=planted, shuffled_pairs=len(order), shuffled_ast_matches=0)


# ---------------------------------------------------------------- the lists (ids only)

def lists(pool_ids, block_ids, exposed, matches):
    """-> dict(design, score, without_4b_exposed, without_renamed, score_without_renamed, dropped).
    matches: {bank name: {level: ids}}; only the APPLIED banks at level ast drop anything, and only from confirm.
    No confirm task whose code a Paper C model scored (e6_same_ast) may be in score, in the 86 or not."""
    pool, block = set(pool_ids), set(block_ids)
    assert len(pool) == len(pool_ids) and len(block) == len(block_ids) and block <= pool, "duplicated or unknown ids"
    confirm = pool - block
    scored_4b = set(exposed["effect_map_reference_scored"]["confirm"])
    by_c = set(exposed["e6_same_ast"]["confirm"])
    by_c_renamed = set(exposed["e6_same_after_renaming"]["confirm"])      # includes the same-AST ids
    renamed = set(exposed["sensitivity_excluded_confirm"])
    d_drop = set(exposed["e6_same_ast"]["design"])
    assert scored_4b | by_c == set(exposed["dropped_confirm"]) <= confirm, "exposed lists disagree"
    assert renamed <= confirm - set(exposed["dropped_confirm"]) and d_drop <= block, "exposed lists disagree"
    assert by_c <= by_c_renamed <= confirm, "exposed lists disagree"
    hit = set().union(*(matches[b]["ast"] for b in APPLIED)) & confirm
    score = confirm - by_c - hit
    assert not score & set(exposed["e6_same_ast"]["confirm"]), "a task a Paper C model scored is in score"
    return dict(design=sorted(block - d_drop), score=sorted(score),
                without_4b_exposed=sorted(score - scored_4b), without_renamed=sorted(score - scored_4b - renamed),
                score_without_renamed=sorted(score - by_c_renamed),
                dropped=dict(design_same_code_scored_by_paper_c_models=sorted(d_drop),
                             confirm_same_code_scored_by_paper_c_models=sorted(by_c),
                             confirm_bank_ast_match=sorted(hit)))


def report(matches, confirm, block, exposed):
    groups = dict(in_scored_4b=set(exposed["effect_map_reference_scored"]["confirm"]),
                  in_scored_by_c_9=set(exposed["e6_same_ast"]["confirm"]),
                  in_renamed_21=set(exposed["sensitivity_excluded_confirm"]))
    out = {}
    for name, m in matches.items():
        c = m["ast"] & confirm
        out[name] = dict(applied=name in APPLIED, confirm_ast=sorted(c), design_ast=sorted(m["ast"] & block),
                         overlap={k: len(c & v) for k, v in groups.items()},
                         confirm_renamed_count=len(m["renamed"] & confirm), design_renamed_count=len(m["renamed"] & block))
    return out


def build():
    pool, block, exposed = read(POOL), read(BLOCK), read(EXPOSED)
    assert block["pool_sha256"] == sha_file(POOL) == exposed["item_files_sha256"][POOL], "another pool.json"
    for p, s in sorted({**exposed["score_files_sha256"], **exposed["item_files_sha256"]}.items()):
        assert sha_file(p) == s, f"{p} changed since the exposed ids were computed"
    rows = L.load_mbpp()
    programs = pool_programs(pool, rows)
    check = check_matcher(programs)
    banks = bank_programs(rows)
    assert set(banks) == set(APPLIED + REPORTED)
    matches = {k: match(programs, v) for k, v in banks.items()}
    pool_ids, block_ids = [i["task_id"] for i in pool["items"]], [b["task_id"] for b in block["block"]]
    r = lists(pool_ids, block_ids, exposed, matches)
    confirm = set(pool_ids) - set(block_ids)
    e, d = set(exposed["effect_map_reference_scored"]["confirm"]), r["dropped"]
    got = dict(pool=len(pool_ids), block=len(block_ids), confirm=len(confirm), scored_4b=len(e),
               scored_by_c=len(d["confirm_same_code_scored_by_paper_c_models"]),
               e6_renamed=len(exposed["e6_same_after_renaming"]["confirm"]),
               renamed=len(exposed["sensitivity_excluded_confirm"]),
               design_dropped=len(d["design_same_code_scored_by_paper_c_models"]), design=len(r["design"]))
    assert got == SIZES, ("sizes differ from the rulings", got)
    sources = (POOL, BLOCK, EXPOSED, FINAL_POOLS, MBPP_POOL, USED_POOL, ELIGIBLE, *GENS, ITEMS, LADDER)
    return dict(
        note="MBPP+ integer task ids only. score: every task the confirm may score. design: the design tasks to build. "
             "No list is named primary: whether the 4B-exposed tasks enter the primary analysis is the owner's decision. "
             "Built by scripts/paper_c_confirm_list.py.",
        sources={p: sha_file(p) for p in sources},
        mbppplus=dict(repo=L.DATASET, rev=L.DATASET_REV), normaliser_version=CM.NORMALISER_VERSION,
        counts={k: len(r[k]) for k in ("design", "score", "without_4b_exposed", "without_renamed",
                                       "score_without_renamed")},
        matcher_check=check, bank_match=report(matches, confirm, set(block_ids), exposed), **r)


def render(obj):
    return json.dumps(obj, indent=1, sort_keys=True) + "\n"


def write(path, text):
    """Atomic; an existing file must already hold exactly this text."""
    if os.path.exists(path):
        with open(path) as f:
            assert f.read() == text, f"refusing to overwrite a different {path}"
        return False
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    obj = build()
    wrote = write(a.out, render(obj))
    print(json.dumps(obj["counts"]))
    for name, m in obj["bank_match"].items():
        print(f"{name} (applied: {m['applied']}): confirm ast {len(m['confirm_ast'])}, design ast {len(m['design_ast'])}, "
              f"renamed confirm {m['confirm_renamed_count']} design {m['design_renamed_count']}, overlap {m['overlap']}")
    print("written" if wrote else "unchanged", a.out, L.sha_file(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
