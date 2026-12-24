"""G4 part 1 (integrity) for any effect-map run, Delta or Mac: the checks of scripts/qr_g4_effect_map_qwen4b.py, for any
model key. CPU, tokenizer not needed, no model. Prints shas and counts only, never an LD or verdict value.
  nice -n 15 .venv/bin/python -B scripts/effect_map_g4_integrity.py [--results results/cloud/effect_map] KEY [KEY ...]
Run it from a tree whose src/effect_map.py is the version that scored the runs (checklist). Exit 1 if any check is False."""
import argparse, glob, json, os, sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import pandas as pd
import b8p0_lib as L
import effect_map as M


def check(results, key):
    """-> {check name: bool}."""
    d, base = os.path.join(results, key), M.base_of(key)
    csv = os.path.join(d, f"effect_map_{key}.csv")
    meta = json.load(open(csv[:-4] + ".meta.json"))
    pins, pin = json.load(open(M.PINS_PATH)), M.pins()[base]
    nat_path, gen = os.path.join(results, "items", f"{base}.json"), os.path.join(results, "gen", f"{base}.jsonl")
    nat, gm = json.load(open(nat_path)), json.load(open(gen[:-6] + ".meta.json"))
    r = dict(
        csv_sha=L.sha_file(csv) == meta["csv_sha256"],
        grid_sha=open(os.path.join(d, "grid.sha256")).read() == meta["grid_sha256"],
        script_sha=meta["script_sha256"] == L.sha_file(M.__file__)
        or (meta["script_sha256"] == getattr(M, "OLD_SCRIPT_SHA", None) and key in M.OLD_SCRIPT_MODELS),
        items_sha=meta["items_sha256"] == L.sha_file(os.path.join(ROOT, "data", "explore", "items_hep.json")),
        subtle_sha=meta["subtle_sha256"] == L.sha_file(os.path.join(ROOT, "data", "bank_v5", "dryrun_items.json")),
        pins_sha=meta["pins_sha256"] == L.sha_file(M.PINS_PATH),
        model=meta["model"] == key and meta["base"] == base,
        revision=meta["revision"] == pin["revision"],
        template_sha=pin["template_sha"] is None or meta["template_sha"] == pin["template_sha"],
        natural_file_sha=bool(meta["natural"]) and meta["natural"]["file_sha256"] == L.sha_file(nat_path),
        natural_identity=nat["model"] == base and nat["revision"] == pin["revision"],
        gen_sha=nat["gen_sha256"] == L.sha_file(gen) == gm["sha256"],
        gen_identity=gm["model"] == base and gm["revision"] == pin["revision"]
        and gm["temperature"] == pins["gen_temperature"] and gm["top_p"] == M.TOP_P,
        not_limited=meta["tasks_limit"] is None,
    )
    pr = meta["pad_rule"]
    if pr["gate"]:
        path = os.path.join(results, os.path.basename(pr["gate"]["path"]))
        g = json.load(open(path))
        tested = {g["rows_check"]["rows"], *map(int, g["rows_check"]["max_abs_ld_by_size"])}
        r["gate"] = (L.sha_file(path) == pr["gate"]["sha256"] and g["model"] == key and g["revision"] == meta["revision"]
                     and g["script_sha256"] == meta["script_sha256"] and g["partition"] == pr["gate"]["partition"]
                     and (pr["pad"] or set(pr["batch_sizes"]) <= tested) and (pr["pad"] or not g["pad_to_max"]))
    else:
        r["gate"] = bool(pr["pad"])                                   # only a padded run scores without a gate
    # the planned grid, from the pinned items (M.load_base) and this run's natural file
    tasks = M.select_tasks(M.MODELS[key], M.with_natural(M.load_base(), nat), meta["tasks_limit"])
    words = M.N_THINK_WORDINGS if M.MODELS[key]["reasoning"] else M.N_WORDINGS
    plan = {(t["id"], v, a, w) for t in tasks for w in range(1, words + 1) for v in t["versions"] for a in meta["arms"]}
    df = pd.read_csv(csv, dtype={"task_id": str})
    cols = ["task_id", "version", "arm", "wording"]
    r["planned_grid"] = (meta["n_tasks"] == len(tasks) and len(df) == len(plan) and not df.duplicated(cols).any()
                         and set(df[cols].itertuples(index=False, name=None)) == plan)
    parts = sorted(glob.glob(os.path.join(d, "parts", "b*.csv")))
    r["parts_equal_csv"] = len(parts) == len(tasks) and \
        pd.concat([pd.read_csv(p, dtype={"task_id": str}) for p in parts]).to_csv(index=False) == open(csv).read()
    att = json.load(open(os.path.join(d, "attempts.json")))
    r["attempts"] = bool(att) and att == meta["attempts"] and sum(a["blocks"] for a in att) == len(tasks)
    r["prefix_check"] = bool(att) and any("prefix_check" in a for a in att)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("keys", nargs="+", choices=sorted(M.MODELS))
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "cloud", "effect_map"))
    a = ap.parse_args(argv)
    bad = 0
    for k in a.keys:
        r = check(a.results, k)
        fail = [n for n, v in r.items() if not v]
        bad += bool(fail)
        meta = json.load(open(os.path.join(a.results, k, f"effect_map_{k}.meta.json")))
        print(f"{k}: {len(r) - len(fail)}/{len(r)} ok; FAILED {fail or 'none'}; hardware {meta['hardware']}; "
              f"pad {meta['pad_rule']['why']}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
