"""Takes the MBPP+ tasks reserved for Paper C out of the effect map (advisor, 2026-12-25). src/effect_map.py is pinned and stays
unchanged. The pool file is the record of what is reserved; scripts/rootcause/sealed_check.py must agree before anything is written.

  items --src FILE --out FILE                       an items file without the reserved tasks
  run   --model KEY --src ROOT --out ROOT           a finished run without them: csv lines copied byte for byte, meta, items
  verify --items FILE                               exit 1 if an items file still holds a reserved task (run before scoring)
  gen   --model KEY --out DIR [--reuse PARTS] [--max-minutes M]   effect_map.gen on the other tasks only (Delta)
Counts only are printed."""
import argparse, csv, json, os, shutil, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts", "rootcause")]
import sealed_check
import effect_map as M
import b8p0_lib as L


def split(ids):
    """-> (kept, removed) of effect-map ids ('MBPP/12' or 'HumanEval/3'). Refuses if the reserved list is in doubt."""
    mine = {i: int(i[5:]) if i.startswith("MBPP/") else i for i in ids}
    assert all(i.startswith("MBPP/") or i.startswith("HumanEval/") for i in mine), "an id that is neither MBPP nor HumanEval"
    reserved = sealed_check.sealed_ids(sealed_check.load_pool())
    kept = [i for i in mine if mine[i] not in reserved]
    ok, lines = sealed_check.check([mine[i] for i in kept], other_source="effect map")
    if not ok:
        raise SystemExit("sealed_check refuses the tasks that are left:\n" + "\n".join(lines))
    return kept, [i for i in mine if mine[i] in reserved]


def filtered_items(nat, src_sha):
    assert "without_reserved" not in nat, "already filtered"
    keep, gone = split([t["id"] for t in nat["tasks"]])
    tasks = [t for t in nat["tasks"] if t["id"] in set(keep)]
    counts = dict(nat["counts"], natural=len(tasks), own_correct=sum(bool(t["correct_own"]) for t in tasks),
                  hep=sum(not t["id"].startswith("MBPP/") for t in tasks), removed_reserved=len(gone))
    return dict(nat, tasks=tasks, counts=counts, without_reserved=dict(removed=len(gone), source_sha256=src_sha))


def write_new(path, text):
    if os.path.exists(path):
        raise SystemExit(f"refusing to overwrite {path}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        f.write(text)
    os.replace(tmp, path)


def items(src, out):
    new = filtered_items(json.load(open(src)), L.sha_file(src))
    write_new(out, json.dumps(new, indent=1))
    print(json.dumps(new["counts"]))


def verify(path):
    keep, gone = split([t["id"] for t in json.load(open(path))["tasks"]])
    print(f"{path}: {len(keep) + len(gone)} tasks, {len(gone)} reserved")
    if gone:
        raise SystemExit(1)


def run(key, src, out):
    d = os.path.join(src, key, f"effect_map_{key}")
    meta = json.load(open(d + ".meta.json"))
    assert L.sha_file(d + ".csv") == meta["csv_sha256"] and "without_reserved" not in meta, "not the original finished run"
    nat_path = os.path.join(src, "items", f"{key}.json")
    assert L.sha_file(nat_path) == meta["natural"]["file_sha256"], "not the items the run was scored on"
    raw = open(d + ".csv", newline="").read().splitlines(keepends=True)
    rows = list(csv.reader(raw))
    assert len(rows) == len(raw), "a csv row spans lines"
    at = rows[0].index("task_id")
    ids = list(dict.fromkeys(r[at] for r in rows[1:]))
    keep, gone = split(ids)
    text = raw[0] + "".join(line for line, r in zip(raw[1:], rows[1:]) if r[at] in set(keep))
    new = os.path.join(out, key, f"effect_map_{key}")
    items(nat_path, os.path.join(out, "items", f"{key}.json"))
    write_new(new + ".csv", text)
    nat = json.load(open(os.path.join(out, "items", f"{key}.json")))
    meta = dict(meta, csv_sha256=L.sha_file(new + ".csv"), n_tasks=len(keep),
                natural=dict(meta["natural"], counts=nat["counts"], file_sha256=L.sha_file(os.path.join(out, "items", f"{key}.json"))),
                without_reserved=dict(removed_tasks=len(gone), removed_rows=len(raw) - text.count("\n"),
                                      source_csv_sha256=meta["csv_sha256"],
                                      note="scored on all tasks; reserved tasks taken out afterwards; grid_sha256 is the original's"))
    write_new(new + ".meta.json", json.dumps(meta, indent=1))
    print(json.dumps(meta["without_reserved"]), "tasks left", len(keep))


def gen(key, out, reuse=None, max_minutes=None, call=None):
    every = M.gen_tasks(key)
    keep, gone = split([t[0] for t in every])
    tasks = [t for t in every if t[0] in set(keep)]
    print(f"gen {key}: {len(tasks)} tasks, {len(gone)} reserved tasks left out", flush=True)
    parts = os.path.join(out, f"parts_{key}")
    if reuse and not os.path.exists(parts):                    # generations already made, renumbered; the reserved ones stay behind
        old = {}
        for f in sorted(os.listdir(reuse)):
            if f.startswith("g") and f.endswith(".json"):
                r = json.load(open(os.path.join(reuse, f)))
                old[r["task_id"]] = (f, r)
        os.makedirs(parts + ".tmp")
        shutil.copyfile(os.path.join(reuse, "head.json"), os.path.join(parts + ".tmp", "head.json"))
        n = 0
        for i, (tid, T, name) in enumerate(tasks):
            if tid in old:
                f, r = old[tid]
                assert r["T_sha"] == L.sha_text(T) and r["name"] == name and r["model"] == key, "a part of another task text"
                shutil.copyfile(os.path.join(reuse, f), os.path.join(parts + ".tmp", f"g{i:05d}.json"))
                n += 1
        os.replace(parts + ".tmp", parts)
        print(f"reused {n} of {len(old)} finished generations", flush=True)
    check_parts(parts, tasks, key)                             # a resumed folder must be numbered by THIS list (QR G3)
    M.gen_tasks = lambda k: tasks if k == key else (_ for _ in ()).throw(AssertionError(k))
    (call or M.gen)(key, out, max_minutes=max_minutes)
    done = os.path.join(out, f"{key}.jsonl")
    if os.path.exists(done):
        got = [json.loads(line)["task_id"] for line in open(done)]
        assert got == [t[0] for t in tasks], f"{done}: not the {len(tasks)} tasks left after the reserved ones"


def check_parts(parts, tasks, key):
    """effect_map.gen resumes by part number only: every part already there must hold task i of `tasks`."""
    if not os.path.isdir(parts):
        return
    for f in sorted(os.listdir(parts)):
        if f.startswith("g") and f.endswith(".json"):
            i, r = int(f[1:-5]), json.load(open(os.path.join(parts, f)))
            assert i < len(tasks) and r["task_id"] == tasks[i][0] and r["T_sha"] == L.sha_text(tasks[i][1]) \
                and r["name"] == tasks[i][2] and r["model"] == key, f"{parts}/{f} is not task {i} of the list without reserved tasks"


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("items"); p.add_argument("--src", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("run"); p.add_argument("--model", required=True); p.add_argument("--src", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("verify"); p.add_argument("--items", required=True)
    p = sub.add_parser("gen"); p.add_argument("--model", required=True); p.add_argument("--out", required=True)
    p.add_argument("--reuse"); p.add_argument("--max-minutes", type=float)
    a = ap.parse_args(argv)
    if a.cmd == "items":
        items(a.src, a.out)
    elif a.cmd == "verify":
        verify(a.items)
    elif a.cmd == "run":
        run(a.model, a.src, a.out)
    else:
        gen(a.model, a.out, a.reuse, a.max_minutes)


if __name__ == "__main__":
    main()
