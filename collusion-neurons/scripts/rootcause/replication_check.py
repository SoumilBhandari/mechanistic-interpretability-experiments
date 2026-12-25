#!/usr/bin/env python3
"""Catch pseudo-replication: an n that counts repeats as independent cases.

Each raw output file (csv or jsonl) has a side file `<file>.units.json`:
  {"decoding": "greedy" | "sampled",
   "prompt_cols": [...],      # columns that together fix the prompt (or one hash column)
   "unit_col": "task",        # the independent unit the interval resamples
   "reply_col": "gen"}        # optional
A claim is the n an interval was computed over:  --claim-n N.

FAIL when
  * the side file is missing or names a column the data lacks;
  * N > distinct units;
  * decoding is greedy and N > distinct prompts (a repeated greedy prompt
    gives the same reply, so it adds no information).
Without --claim-n it reports the counts and fails only on declaration errors.
Exit 0 pass, 1 fail.  Usage:
  replication_check.py FILE [--claim-n N] [--where COL=VALUE ...]
  replication_check.py --dir DIR      # every csv/jsonl in DIR, counts only
"""
import argparse, csv, json, os, sys

DATA_EXT = (".csv", ".jsonl")


def load_rows(path, keep):
    """Rows holding only the columns in `keep` (blinding: nothing else is kept),
    and the set of column names the file has."""
    keep, rows, cols = set(keep), [], set()
    if path.endswith(".jsonl"):
        with open(path) as f:
            for l in f:
                if l.strip():
                    d = json.loads(l)
                    cols.update(d)
                    rows.append({k: d[k] for k in keep if k in d})
        return rows, cols
    csv.field_size_limit(sys.maxsize)
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        cols.update(rd.fieldnames or [])
        for r in rd:
            rows.append({k: r[k] for k in keep if k in r})
    return rows, cols


def side_path(path):
    return path + ".units.json"


def load_decl(path):
    sp = side_path(path)
    if not os.path.exists(sp):
        return None, f"no side file {os.path.basename(sp)}"
    with open(sp) as f:
        d = json.load(f)
    if d.get("decoding") not in ("greedy", "sampled"):
        return None, "decoding must be 'greedy' or 'sampled'"
    if not d.get("prompt_cols") or not d.get("unit_col"):
        return None, "prompt_cols and unit_col are required"
    return d, None


def _v(r, c):
    v = r.get(c)
    return "" if v is None else str(v)


def needed(decl):
    return list(decl["prompt_cols"]) + [decl["unit_col"]] + ([decl["reply_col"]] if decl.get("reply_col") else [])


def counts(rows, decl, cols):
    need = needed(decl)
    missing = [c for c in need if c not in cols]
    if missing:
        return None, f"columns not in data: {', '.join(missing)}"
    c = {"rows": len(rows),
         "prompts": len({tuple(_v(r, k) for k in decl["prompt_cols"]) for r in rows}),
         "units": len({_v(r, decl["unit_col"]) for r in rows})}
    if decl.get("reply_col"):
        c["replies"] = len({_v(r, decl["reply_col"]) for r in rows})
    return c, None


def parse_where(items):
    w = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"--where needs COL=VALUE, got {it!r}")
        k, v = it.split("=", 1)
        w.setdefault(k, set()).add(v)
    return w


def check(path, claim_n=None, where=None):
    """Return (ok, lines). where: {col: {allowed values}} keeps only matching rows."""
    name = os.path.basename(path)
    decl, err = load_decl(path)
    if err:
        return False, [f"FAIL {name}: {err}"]
    rows, cols = load_rows(path, needed(decl) + list(where or {}))
    if where:
        bad = [k for k in where if k not in cols]
        if bad:
            return False, [f"FAIL {name}: --where columns not in data: {', '.join(bad)}"]
        rows = [r for r in rows if all(_v(r, k) in vs for k, vs in where.items())]
        name += " [" + "; ".join(f"{k} in {sorted(vs)}" for k, vs in sorted(where.items())) + "]"
    if not rows:
        return False, [f"FAIL {name}: no rows"]
    c, err = counts(rows, decl, cols)
    if err:
        return False, [f"FAIL {name}: {err}"]
    desc = ", ".join(f"{k} {v}" for k, v in c.items())
    head = f"{name}: {desc} (unit {decl['unit_col']}, {decl['decoding']})"
    fails = []
    if claim_n is not None:
        if claim_n > c["units"]:
            fails.append(f"n {claim_n} > {c['units']} distinct {decl['unit_col']}")
        if decl["decoding"] == "greedy" and claim_n > c["prompts"]:
            fails.append(f"n {claim_n} > {c['prompts']} distinct prompts under greedy decoding")
    warn = []
    if decl["decoding"] == "greedy" and c.get("replies", 0) > c["prompts"]:
        warn.append(f"  WARN {c['replies']} distinct replies > {c['prompts']} prompts under greedy:"
                    " usually batch composition or padding (Mac MPS); else an undeclared prompt column"
                    " or other non-determinism. Repeats still count once.")
    if fails:
        return False, [f"FAIL {head}"] + [f"  {f}" for f in fails] + warn
    return True, [f"ok   {head}"] + warn


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--claim-n", type=int)
    ap.add_argument("--dir")
    ap.add_argument("--where", action="append", metavar="COL=VALUE",
                    help="keep rows with COL=VALUE; repeat (same COL = any of)")
    a = ap.parse_args(argv)
    if bool(a.file) == bool(a.dir):
        ap.error("give FILE or --dir")
    if a.dir:
        files = sorted(os.path.join(a.dir, f) for f in os.listdir(a.dir) if f.endswith(DATA_EXT))
        if not files:
            print(f"FAIL no csv/jsonl files in {a.dir}")
            return 1
        ok = True
        for f in files:
            r, lines = check(f)
            ok &= r
            print("\n".join(lines))
        return 0 if ok else 1
    try:
        where = parse_where(a.where)
    except ValueError as e:
        ap.error(str(e))
    r, lines = check(a.file, a.claim_n, where)
    print("\n".join(lines))
    return 0 if r else 1


if __name__ == "__main__":
    sys.exit(main())
