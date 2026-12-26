"""Paper C exposed ids (scripts/paper_c_exposed_ids.py). CPU only; no model, no weights. Planted programs are synthetic,
or re-made in memory and never printed or written; no item file is copied. Writes only to a temporary directory.

  nice -n 15 .venv/bin/python -B scripts/test_paper_c_exposed_ids.py
"""
import contextlib, copy, io, json, os, shutil, subprocess, sys, tempfile, warnings

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
try:
    import paper_c_exposed_ids as E
except SystemExit:                      # a script that runs on import would end the tests with its own exit code
    print("  [FAIL] importing the script must not run it")
    sys.exit(1)
M = E.M

warnings.filterwarnings("ignore", category=SyntaxWarning)
CHECKS = []
SPLIT = ("effect_map_reference_scored", "e6_same_ast", "e6_same_after_renaming")
NAMES = [f"{k}.{r}" for k in SPLIT for r in ("confirm", "design")] + ["dropped_confirm", "sensitivity_excluded_confirm"]


def check(name, ok, detail=""):
    CHECKS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}", flush=True)


def refused(f, *a, says=""):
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


def run(*a):
    """-> (exit code, stdout); argparse errors give their exit code."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        try:
            rc = E.main(list(a))
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue()


def ids_of(obj, name):
    k, _, r = name.partition(".")
    return obj[k][r] if r else obj[k]


def toy(k):
    ref = f"def f{k}(a, b):\n    total = a + b * {k}\n    return total"
    return ref, ref.replace("return total", "return a")


def item(t, correct, bug):
    return dict(task_id=t, code=dict(correct=correct, bug=bug))


def synthetic():
    print("1. planted copies, synthetic programs")
    P = {k: toy(k) for k in range(1, 9)}
    role = {k: "design" if k > 6 else "confirm" for k in P}
    other = toy(99)

    def ref_rows(*ids):
        return [dict(task_id=f"MBPP/{t}", version="correct") for t in ids]

    qwen = [item(1, *P[1]), item(2, *map(M.reformat, P[2])), item(3, *map(M.rename, P[3])),
            item(4, *P[4]), item(5, P[5][0], other[1]), item(7, *map(M.reformat, P[7])),
            item(8, *map(M.rename, P[8])), item(20, *other)]
    llama = [item(5, other[0], P[5][1]), item(6, *P[6])]
    rows = ref_rows(1, 8) + [dict(task_id="MBPP/4", version="correct_natural"),
                             dict(task_id="HumanEval/5", version="correct"),
                             dict(task_id="MBPP/50", version="correct")]
    runs = [({1, 2, 3, 5, 7, 8, 20}, qwen), ({5, 6}, llama)]
    # 5: each model matches on one side only; under the per-item rule it is in no list
    got = E.lists(role, rows, P, runs)
    check("effect map: MBPP 'correct' rows only, pool tasks only, split by role",
          got["effect_map_reference_scored"] == dict(confirm=[1], design=[8]))
    check("a reformatted copy is in e6_same_ast; identical copies of both models too",
          got["e6_same_ast"] == dict(confirm=[1, 2, 6], design=[7]))
    check("a renamed copy is only in e6_same_after_renaming, which includes e6_same_ast",
          got["e6_same_after_renaming"] == dict(confirm=[1, 2, 3, 6], design=[7, 8]))
    check("dropped is effect-map confirm plus e6 confirm; sensitivity is the rest of the renamed confirm",
          got["dropped_confirm"] == [1, 2, 6] and got["sensitivity_excluded_confirm"] == [3])
    check("an item not scored (4) and a task outside the pool (20) are not counted",
          all(t not in ids_of(got, n) for n in NAMES for t in (4, 5, 20)))
    for side, it in (("bug", item(1, other[0], P[1][1])), ("correct", item(1, P[1][0], other[1]))):
        check(f"FAILING run: a same-AST match on the {side} code alone stops",
              refused(E.e6_matches, P, [({1}, [it])], says="different tasks"))
    one = E.e6_matches(P, [({3}, [item(3, M.rename(P[3][0]), other[1])])])
    check("a renaming match on one side only is not listed", one == dict(ast=set(), renamed=set()))
    check("FAILING run: a repeated E6 task id",
          refused(E.e6_matches, P, [({1}, [item(1, *P[1]), item(1, *P[1])])], says="repeated"))
    check("FAILING run: a scored E6 task with no item",
          refused(E.e6_matches, P, [({1, 2}, [item(1, *P[1])])], says="no item"))
    check("FAILING run: a scored E6 program that does not parse",
          refused(E.e6_matches, P, [({1}, [item(1, "def (", P[1][1])])], says="does not parse"))
    for bad in ("MBPP/x", "Other/3", "3"):
        check(f"FAILING run: effect-map task id {bad}",
              refused(E.lists, role, [dict(task_id=bad, version="correct")], P, [], says="unknown task id"))
    tasks = [dict(task_id="1", paper_c_role="sealed_confirm"), dict(task_id="2", paper_c_role="design"),
             dict(task_id="3", paper_c_role="not_in_pool"), dict(task_id="4")]
    check("roles: confirm and design only", E.roles(tasks, [1, 2]) == {1: "confirm", 2: "design"})
    check("FAILING run: a pool task with no role", refused(E.roles, tasks, [1, 2, 3], says="different tasks"))
    check("FAILING run: a repeated pool id", refused(E.roles, tasks, [1, 2, 2], says="different tasks"))
    check("FAILING run: a task with two roles", refused(E.roles, tasks + tasks[:1], [1, 2], says="two roles"))


def main():
    synthetic()
    with tempfile.TemporaryDirectory(prefix="paper_c_exposed_") as tmp:
        registered(tmp)
    print(f"\n{'ALL OK' if all(CHECKS) else 'FAILED'}: {sum(CHECKS)}/{len(CHECKS)} checks")
    return 0 if all(CHECKS) else 1


def registered(tmp):
    print("2. the registered file")
    with open(E.FILE, "rb") as f:
        raw = f.read()
    reg = json.loads(raw)
    for a in ((), ("--check",)):
        rc, said = run(*a)
        check(f"{' '.join(a) or 'default'}: passes on the real file", rc == 0 and "\nok " in said and "FAIL" not in said)
    check("counts 86/21, 9/3, 35/11, 92, 21",
          [len(ids_of(reg, n)) for n in NAMES] == [86, 21, 9, 3, 35, 11, 92, 21])
    out = os.path.join(tmp, "new.json")
    rc, _ = run("--write", out)
    with open(out, "rb") as f:
        new_bytes = f.read()
    check("--write is byte-identical to the registered file; no temporary file left",
          rc == 0 and new_bytes == raw and os.listdir(tmp) == ["new.json"])
    with open(out, "w") as f:
        f.write("kept")
    rc, said = run("--write", out)
    check("FAILING run: --write onto an existing file is refused and leaves it",
          rc == 1 and "refusing" in said and open(out).read() == "kept")
    obj = E.build()
    link = os.path.join(tmp, "dangling")
    os.symlink(os.path.join(tmp, "nowhere"), link)
    rc, _ = run("--write", link)
    check("FAILING run: --write onto a dangling link is refused", rc == 1 and not os.path.exists(link))
    os.remove(link)
    try:
        E.write(out, obj)
        clobbered = True
    except FileExistsError:
        clobbered = False
    check("FAILING run: write() itself never replaces a file, and removes its temporary",
          not clobbered and open(out).read() == "kept" and os.listdir(tmp) == ["new.json"])
    check("FAILING run: an abbreviated option", run("--wri", out)[0] == 2)
    check("FAILING run: --check with --write", run("--check", "--write", out + "2")[0] == 2)

    copy_path = os.path.join(tmp, "exposed.json")
    with open(copy_path, "w") as f:
        json.dump(dict(reg, dropped_confirm=[]), f)
    done = subprocess.run([sys.executable, "-B", E.__file__, "--file", copy_path], capture_output=True, text=True)
    check("FAILING run: the command itself exits 1 and reports counts",
          done.returncode == 1 and "FAIL dropped_confirm: file 0, recomputed 92, missing 92, extra 0" in done.stdout)

    def fails(change, *says):
        d = copy.deepcopy(reg)
        change(d)
        with open(copy_path, "w") as f:
            json.dump(d, f)
        with patched(E, build=lambda root: obj):
            rc, said = run("--file", copy_path)
        return rc == 1 and all(s in said for s in says) and "\nok " not in said

    print("3. edited copies of the file")
    unused = 100000
    for k, n in enumerate(NAMES):
        size = len(ids_of(reg, n))
        check(f"FAILING run: {n}: an id added",
              fails(lambda d: ids_of(d, n).append(unused), f"{n}: file {size + 1}, recomputed {size}, missing 0, extra 1"))
        check(f"FAILING run: {n}: an id removed",
              fails(lambda d: ids_of(d, n).pop(), f"{n}: file {size - 1}, recomputed {size}, missing 1, extra 0"))
        to = NAMES[(k + 1) % len(NAMES)]
        check(f"FAILING run: {n}: an id moved to {to}",
              fails(lambda d: ids_of(d, to).append(ids_of(d, n).pop()), f"{n}: file {size - 1},", f"{to}: file "))
    for what, change in (("reordered ids", lambda d: d["dropped_confirm"].reverse()),
                         ("a repeated id", lambda d: d["dropped_confirm"].append(d["dropped_confirm"][-1])),
                         ("a float id", lambda d: d["dropped_confirm"].__setitem__(0, float(d["dropped_confirm"][0])))):
        check(f"FAILING run: {what}", fails(change, "dropped_confirm: file"))
    check("FAILING run: a list removed", fails(lambda d: d.pop("dropped_confirm"), "keys differ: 1 missing, 0 extra"))
    check("FAILING run: a list added", fails(lambda d: d.update(more=[1]), "keys differ: 0 missing, 1 extra", "more: file 1"))
    check("FAILING run: an empty list added", fails(lambda d: d.update(more=[]), "keys differ: 0 missing, 1 extra"))

    print("4. source sha256")
    for k, paths in E.SOURCES.items():
        for p in paths:
            says = f"{k}: sha256 differs for {p}"
            check(f"FAILING run: another recorded sha for {p}", fails(lambda d: d[k].__setitem__(p, "0" * 64), says))
    k, p = "score_files_sha256", E.EFFECT
    check("FAILING run: a recorded source removed", fails(lambda d: d[k].pop(p), f"sha256 differs for {p}"))
    check("FAILING run: a source added", fails(lambda d: d[k].update(x="0"), "sha256 differs for x"))
    # a real source that changed: a root of links, with a byte-changed copy of the (numbers-only) effect-map file
    root = os.path.join(tmp, "root")
    for rel in [p for v in E.SOURCES.values() for p in v] + [M.USED_POOL]:
        dst = os.path.join(root, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if rel == E.EFFECT:
            shutil.copy(os.path.join(ROOT, rel), dst)
            with open(dst, "a") as f:
                f.write("\n")
        else:
            os.symlink(os.path.join(ROOT, rel), dst)
    rc, said = run("--root", root)
    check("FAILING run: a source with other bytes (same lists) fails on its sha alone",
          rc == 1 and [x for x in said.splitlines() if x.startswith("FAIL")]
          == [f"FAIL score_files_sha256: sha256 differs for {E.EFFECT}"])

    print("5. planted copies in the real sources (in memory only)")
    real_read = E.read
    qwen_score, qwen_items = E.E6[0]
    scored = {int(r["task_id"]) for r in real_read(ROOT, qwen_score)}
    llama_ids = {i["task_id"] for i in real_read(ROOT, E.E6[1][1])["items"]}
    listed = {t for n in NAMES for t in ids_of(reg, n)}
    pool = real_read(ROOT, M.POOL)
    programs = M.pool_programs(pool, E.L.load_mbpp())
    role = E.roles(real_read(ROOT, M.USED_POOL)["tasks"], list(programs))
    confirm = {t for t, r in role.items() if r == "confirm"}
    free = sorted(confirm & scored - listed - llama_ids) or sorted(confirm & scored - listed)
    t = free[0]

    def built_with(plant=None, row=None):
        def fake(root, rel):
            d = real_read(root, rel)
            if plant and rel == qwen_items:
                for i in d["items"]:
                    if i["task_id"] == t:
                        i["code"] = dict(correct=plant(programs[t][0]), bug=plant(programs[t][1]))
            if row and rel == E.EFFECT:
                d = d + [dict(task_id=f"MBPP/{t}", version=row)]
            return d
        with patched(E, read=fake):
            return E.build()

    def gained(new):
        return {n for n in NAMES if set(ids_of(new, n)) - set(ids_of(reg, n)) == {t}
                and len(ids_of(new, n)) == len(ids_of(reg, n)) + 1}

    def unchanged_but(new, names):
        return gained(new) == names and all(ids_of(new, n) == ids_of(reg, n) for n in set(NAMES) - names)

    check("a reformatted copy of a confirm task's code enters e6_same_ast, the renaming list and dropped",
          unchanged_but(built_with(M.reformat), {"e6_same_ast.confirm", "e6_same_after_renaming.confirm",
                                                 "dropped_confirm"}))
    renamed = built_with(M.rename)
    check("a renamed copy enters only the renaming list and sensitivity_excluded",
          unchanged_but(renamed, {"e6_same_after_renaming.confirm", "sensitivity_excluded_confirm"}))
    check("the note's renaming count follows the list", "has 36 confirm ids" in renamed["note"])
    check("a scored reference row enters the effect-map list and dropped",
          unchanged_but(built_with(row="correct"), {"effect_map_reference_scored.confirm", "dropped_confirm"}))
    check("an own-solution row does not", unchanged_but(built_with(row="correct_natural"), set()))


if __name__ == "__main__":
    sys.exit(main())
