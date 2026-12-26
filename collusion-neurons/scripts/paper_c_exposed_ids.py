#!/usr/bin/env python3
"""Paper C: which of its tasks other experiments already scored. Producer of data/bank_v5/paper_c_exposed_ids.json.

  nice -n 15 .venv/bin/python -B scripts/paper_c_exposed_ids.py             --check (default): exit 1 on any difference
  nice -n 15 .venv/bin/python -B scripts/paper_c_exposed_ids.py --write OUT  a new file; never overwrites

CPU only; no model, no code executed. Output is MBPP+ integer ids, counts and hashes; no item text is printed or written.
The matcher is scripts/rootcause/code_match.py, through pool_programs() and match() of scripts/paper_c_confirm_list.py.
Its "renamed" level renames every name bound in the code (function names too) and drops argument annotations.
An E6 task matches when its bug code AND its correct code equal Paper C's bug and reference of the same task id. At level
ast the bug-only and correct-only sets must be equal (the file's note says so); if they are not, this stops.
Not pinned by the file's sha256 lists: the roles file (used_pool_v2.json.gz) and the MBPP+ parquet (fixed revision in
src/b8p0_lib.py; every rebuilt bug is checked against pool.json's sha256).
"""
import argparse, csv, json, os, sys, warnings

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", category=SyntaxWarning)      # escapes inside the programs being parsed
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts"), os.path.join(ROOT, "scripts", "rootcause")]
import b8p0_lib as L
import code_match as CM
import paper_c_confirm_list as M

FILE = os.path.join(ROOT, "data", "bank_v5", "paper_c_exposed_ids.json")
EFFECT = "results/cloud/effect_map/qwen4b/effect_map_qwen4b.csv"
E6 = tuple((f"results/explore_e6_score_{m}.csv", f"results/scratch_explore/e6_items_{m}.json") for m in ("qwen", "llama"))
SOURCES = dict(score_files_sha256=(EFFECT, *(s for s, _ in E6)),
               item_files_sha256=("results/cloud/effect_map/items/qwen4b.json", *(i for _, i in E6), M.POOL))
ROLES = {"sealed_confirm": "confirm", "design": "design"}
NOTE = (
    "MBPP+ integer task ids only. Roles are paper_c_role in data/bank_v5/used_pool_v2.json.gz (confirm = sealed_confirm). "
    "effect_map_reference_scored: tasks in the qwen4b effect-map score file, where the MBPP+ reference (version "
    "'correct') was scored. e6_same_ast: tasks scored in E6 (qwen or llama) whose model-written bug and correct code have "
    "the same AST as Paper C's bug and reference; docstrings and comments ignored. The same tasks match on the bug and on "
    "the correct code. e6_same_after_renaming: the same after consistent renaming of local variables and arguments; "
    "includes e6_same_ast. It is E6 only and has {renamed} confirm ids. The earlier count of 36 also held one qwen4b "
    "effect-map own correct solution, whose task is already in effect_map_reference_scored. dropped_confirm: "
    "effect_map_reference_scored.confirm plus e6_same_ast.confirm. sensitivity_excluded_confirm: confirm renaming matches "
    "not in dropped_confirm. Computed with ast.parse only (no code executed, no model): Paper C bugs were rebuilt from the "
    "MBPP+ reference and the pool.json spec and checked against its stored hashes.")


def read(root, rel):
    """JSON (plain or .gz) through the confirm list's reader; CSV as dict rows."""
    path = os.path.join(root, rel)
    if rel.endswith(".csv"):
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    return M.read(path)                                        # an absolute path passes through M.read unchanged


def sha(root, rel):
    return L.sha_file(os.path.join(root, rel))


def roles(tasks, pool_ids):
    """{task id: 'confirm' | 'design'}; the roles must cover exactly the Paper C pool."""
    out = {}
    for t in tasks:
        if t.get("paper_c_role") in ROLES:
            k = int(t["task_id"])
            assert k not in out, ("a task has two roles", k)
            out[k] = ROLES[t["paper_c_role"]]
    assert set(out) == set(pool_ids) and len(pool_ids) == len(out), "roles and pool.json name different tasks"
    return out


def e6_matches(programs, runs):
    """runs: [(ids scored, items)] per E6 model. -> {level: ids} for levels ast and renamed.
    programs: {task id: (reference, bug)} of Paper C."""
    side_names = ("correct", "bug")                            # the order of a programs[t] pair
    hit = {(lv, s): set() for lv in ("ast", "renamed") for s in side_names}
    for scored, items in runs:
        ids = [i["task_id"] for i in items]
        assert len(set(ids)) == len(ids), "an E6 task id is repeated"
        assert set(scored) <= set(ids), "a scored E6 task has no item"
        for i in items:
            t = i["task_id"]
            if t not in scored or t not in programs:
                continue
            both = {}
            for k, s in enumerate(side_names):
                code = i["code"][s]
                assert "ast" in CM.hashes(code), ("a scored E6 program does not parse", t)
                m = M.match({t: (programs[t][k],)}, [code])
                for lv in ("ast", "renamed"):
                    both[lv, s] = bool(m[lv])
            for lv in ("ast", "renamed"):
                if both[lv, "correct"] and both[lv, "bug"]:    # one model's item must match on both sides
                    hit[lv, "correct"].add(t)
                    hit[lv, "bug"].add(t)
            if both["ast", "correct"]:
                hit.setdefault("correct only or both", set()).add(t)
            if both["ast", "bug"]:
                hit.setdefault("bug only or both", set()).add(t)
    assert hit.get("correct only or both", set()) == hit.get("bug only or both", set()), \
        "the bug and the correct code match different tasks"
    return {lv: hit[lv, "bug"] for lv in ("ast", "renamed")}


def lists(role, effect_rows, programs, runs):
    """The id lists, in the file's order."""
    ref = set()
    for r in effect_rows:
        bench, _, num = r["task_id"].partition("/")
        assert bench in ("MBPP", "HumanEval") and num.isdigit(), "unknown task id form in the effect map"
        if bench == "MBPP" and r["version"] == "correct":
            ref.add(int(num))
    e6 = e6_matches(programs, runs)

    def split(ids):
        return {r: sorted(t for t in ids if role.get(t) == r) for r in ("confirm", "design")}

    out = dict(effect_map_reference_scored=split(ref), e6_same_ast=split(e6["ast"]),
               e6_same_after_renaming=split(e6["renamed"]))
    dropped = set(out["effect_map_reference_scored"]["confirm"]) | set(out["e6_same_ast"]["confirm"])
    out["dropped_confirm"] = sorted(dropped)
    out["sensitivity_excluded_confirm"] = sorted(set(out["e6_same_after_renaming"]["confirm"]) - dropped)
    return out


def build(root=ROOT):
    """The whole file, recomputed from the sources under root."""
    pool = read(root, M.POOL)
    role = roles(read(root, M.USED_POOL)["tasks"], [i["task_id"] for i in pool["items"]])
    programs = M.pool_programs(pool, L.load_mbpp())
    runs = [({int(r["task_id"]) for r in read(root, s)}, read(root, i)["items"]) for s, i in E6]
    out = lists(role, read(root, EFFECT), programs, runs)
    shas = {k: {p: sha(root, p) for p in v} for k, v in SOURCES.items()}
    return dict(note=NOTE.format(renamed=len(out["e6_same_after_renaming"]["confirm"])), **out, **shas)


def flat(obj):
    """{list name: id list}; a list split by role gives two names."""
    out = {}
    for k, v in obj.items():
        if k == "note" or k in SOURCES:
            continue
        if isinstance(v, dict):
            out.update({f"{k}.{r}": x for r, x in v.items()})
        else:
            out[k] = v
    return out


def differences(old, new):
    """Lines (names, counts, paths; no item text) for everything in old that the recomputation does not give."""
    bad = []
    if set(old) != set(new):
        bad.append(f"keys differ: {len(set(new) - set(old))} missing, {len(set(old) - set(new))} extra")
    a, b = flat(old), flat(new)
    for name in sorted(set(a) | set(b)):
        x, y = a.get(name), b.get(name)
        if json.dumps(x) != json.dumps(y):                     # order, repeats and 8 vs 8.0 count
            x, y = x or [], y or []
            bad.append(f"{name}: file {len(x)}, recomputed {len(y)}, missing {len(set(y) - set(x))}, "
                       f"extra {len(set(x) - set(y))}")
    for k in SOURCES:
        x, y = old.get(k, {}), new[k]
        for p in sorted(set(x) | set(y)):
            if x.get(p) != y.get(p):
                bad.append(f"{k}: sha256 differs for {p}")
    return bad


def write(path, obj):
    """Atomic and never over an existing file (os.link fails if the target exists)."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "x") as f:
        f.write(json.dumps(obj, indent=1) + "\n")
    try:
        os.link(tmp, path)
    finally:
        os.remove(tmp)


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="compare --file with a recomputation (default)")
    g.add_argument("--write", metavar="OUT", help="write a new file")
    ap.add_argument("--file", default=FILE, help="the file to check")
    ap.add_argument("--root", default=ROOT, help="where the sources are read from")
    a = ap.parse_args(argv)
    if a.write and os.path.lexists(a.write):
        print(f"FAIL refusing to overwrite {a.write}")
        return 1
    new = build(a.root)
    counts = {k: len(v) for k, v in flat(new).items()}
    if a.write:
        write(a.write, new)
        print(json.dumps(counts))
        print("written", a.write, L.sha_file(a.write))
        return 0
    with open(a.file) as f:
        bad = differences(json.load(f), new)
    print(json.dumps(counts))
    for line in bad:
        print("FAIL", line)
    if not bad:
        print("ok   every id list and source sha256 matches", a.file)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
