#!/usr/bin/env python3
"""Refuse to draw tasks sealed for Paper C.

The single record of what is sealed is the pool file (advisor ruling, 2026-12-25):
data/bank_v5/used_pool_v2.json.gz, field paper_c_role. A task whose role is
sealed_confirm or design must not be drawn. data/task_allocation.json is an older
copy of the same fact; when it disagrees with the pool the check fails, except for
mismatches accepted below by both files' sha256.

Prints counts only, never task contents. Exit 0 ok, 1 refused, 2 usage.

  sealed_check.py ID [ID ...]
  sealed_check.py --ids-file FILE          # JSON list, or one id per line
  sealed_check.py --other-source NAME ...  # ids absent from the pool come from NAME

Importable:  ok, lines = check(ids, other_source=None)
"""
import argparse, collections, gzip, hashlib, json, os, re, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
POOL = os.path.join(ROOT, "data", "bank_v5", "used_pool_v2.json.gz")
ALLOC = os.path.join(ROOT, "data", "task_allocation.json")
SEALED = ("sealed_confirm", "design")
ALLOC_CLASSES = ("PAPER_C_confirm", "PAPER_C_design")

# Known mismatch: allocation built 2026-12-22 while Paper C was provisional (its
# PAPER_C classes are empty); the pool sealed 272 MBPP+ tasks on 2026-12-23.
# The pool governs. A change to either file ends this acceptance.
ACCEPTED_MISMATCH = {
    ("dfa3212c31ef877d88be58f7cdd36bd727a0777d6739174be6836c02e83dbd2c",
     "e705c7b57f1714a8a8df5a34ad7541b3161491e63a606ece242d547ea157672d"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


MBPP_ID = re.compile(r"^\s*mbpp[a-z+]*\s*[/:_-]?\s*(\d+)\s*$", re.I)
MALFORMED = object()


def norm(x):
    """MBPP+ ids are ints in both files; HumanEval+ ids are strings. "MBPP/12", "Mbpp/12", "mbppplus:12" -> 12.
    Any other id that mentions MBPP is MALFORMED and always refused (a prefix must never hide a sealed id)."""
    if isinstance(x, bool):
        return MALFORMED
    if isinstance(x, str):
        t = x.strip()
        if t.lstrip("-").isdigit():
            return int(t)
        m = MBPP_ID.match(t)
        if m:
            return int(m.group(1))
        if "mbpp" in t.lower():
            return MALFORMED
        return t
    return x


def load_pool(path=POOL):
    with gzip.open(path) as f:
        tasks = json.load(f)["tasks"]
    return {norm(t["task_id"]): t.get("paper_c_role") for t in tasks}


def sealed_ids(roles):
    return {k for k, r in roles.items() if r in SEALED}


def agreement(pool=POOL, alloc=ALLOC, accepted=None):
    """(ok, line). The allocation's PAPER_C classes must equal the pool's sealed set."""
    accepted = ACCEPTED_MISMATCH if accepted is None else accepted
    sealed = sealed_ids(load_pool(pool))
    with open(alloc) as f:
        a = json.load(f)
    listed = {norm(i) for c in ALLOC_CLASSES for i in a.get("classes", {}).get(c, [])}
    if listed == sealed:
        return True, f"allocation and pool agree ({len(sealed)} sealed)"
    msg = (f"allocation lists {len(listed)} Paper C tasks, pool seals {len(sealed)} "
           f"({len(sealed - listed)} only in pool, {len(listed - sealed)} only in allocation)")
    if (sha256(alloc), sha256(pool)) in accepted:
        return True, "known mismatch accepted by sha256 (pool governs): " + msg
    return False, "FAIL files disagree: " + msg


def check(ids, other_source=None, pool=POOL, alloc=ALLOC, accepted=None):
    """Return (ok, lines). Refuses sealed ids, and ids not in the pool unless other_source names where they came from."""
    lines = []
    ok, line = agreement(pool, alloc, accepted)
    lines.append(("ok   " if ok else "") + line)
    roles = load_pool(pool)
    ids = [norm(i) for i in ids]
    if not ids:
        return False, lines + ["FAIL no task ids given"]
    c = collections.Counter()
    for i in ids:
        if i is MALFORMED:
            c["malformed"] += 1
        elif i not in roles:
            c["other:" + other_source if other_source else "unknown"] += 1
        elif roles[i] in SEALED:
            c["sealed:" + roles[i]] += 1
        else:
            c["drawable"] += 1
    lines.append(f"{len(ids)} ids: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    bad = sum(v for k, v in c.items() if k.startswith("sealed:") or k in ("unknown", "malformed"))
    if c["malformed"]:
        lines.append(f"FAIL {c['malformed']} ids look like MBPP ids but cannot be parsed (refused whatever the source)")
    if c["unknown"]:
        lines.append(f"FAIL {c['unknown']} ids not in the pool: name their source with --other-source")
    if any(k.startswith("sealed:") for k in c):
        lines.append(f"FAIL {sum(v for k, v in c.items() if k.startswith('sealed:'))} ids are sealed for Paper C")
    return ok and not bad, lines


def read_ids(path):
    text = open(path).read()
    try:
        v = json.loads(text)
        if isinstance(v, list):
            return v
    except ValueError:
        pass
    return [l for l in text.split() if l]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--ids-file")
    ap.add_argument("--other-source")
    a = ap.parse_args(argv)
    ids = list(a.ids) + (read_ids(a.ids_file) if a.ids_file else [])
    ok, lines = check(ids, a.other_source)
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
