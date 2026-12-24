#!/usr/bin/env python3
"""Facts by generation, not by discipline (ROOTCAUSE class C4: the same fact in several files goes stale).

The registry (results/TEST_REGISTRY.md) and INSTRUMENTS.md are the ONLY sources of a result's facts: rung, status,
estimate, primary file + sha, and whether it is PROVISIONAL. Every other file either shows a view GENERATED from them, or
cites them and is CHECKED against them.

  facts.py render [--ids id,id | --cited FILE]   the generated fact line for each row (stdout), e.g. for HIGHLIGHTS:
        [rung 0] PROVISIONAL (R4) explore-e7c-8B · descriptive (no bar) · <estimate> · results/x.json 3b3cfb86
  facts.py sync FILE [--write]                    GENERATE the fact header of every bullet that names rows: the leading
        "[rung N]" is set to the registry rung (lowest of the rows it names) and a missing "PROVISIONAL (<inst>)" is inserted
        after it. Hand prose is never removed or reworded. Prints a unified diff; --write applies it (atomic). Exit 1 if
        a change is due, so it doubles as the divergence check for HIGHLIGHTS.md.
  facts.py check FILE...                          divergence check; exit 1 on any FAIL
        K1 a cited row id that is not in the registry (renamed, dropped, or a typo)
        K2 "[rung N]" on a line that names rows whose registry rung is lower (a claim above its warrant)
        K3 PROVISIONAL: a line that REPORTS a row (quotes a decimal from its estimate, or carries [rung N]) lacks
           "PROVISIONAL (<inst>" for an UNVALIDATED instrument the row depends on; or a label names an instrument that is
           no longer UNVALIDATED (stale). INSTRUMENTS.md's "report no estimate" sentence exempts rows.
        K4 `path 8hex` where the file exists: the hex must be the sha256 prefix of the current file or of SOME committed
           version of it (pins are "as it was then" by design; a pin matching no version is a typo or a fabrication)
        K5 the stale-fact detector: a number written as `<number> [row: id]` (the X3 convention) must occur in that
           row's estimate cell, after normalising signs (−/-/+) and trailing zeros
        K6 if INSTRUMENTS.md carries a second "registry id | instruments" table, it must agree with the dependents column
           (the table was retired 2026-12-23; with no table, K6 has nothing to compare)
        K7 registry <-> INSTRUMENTS: a row's estimate cell must carry "PROVISIONAL (<inst>)" for exactly the UNVALIDATED
           instruments whose dependents column names it (minus the "report no estimate" exemptions), and vice versa
        K8 INSTRUMENTS.md's "**Count:**" line and its "N rows with a reported result cite..." sentence must equal the
           values recomputed from its own table and the registry
  A line names a row by `[row: id]`, `registry <id>[, <id>...]`, `registry rows <id> ...`, or a backticked known id
  (`id`, as EXPERIMENTS.md writes them; globs such as `i0-*` expand). "rung N" right after a backticked id counts as a
  rung claim for K2/K3.
  --info also lists, per legacy `registry <id>` line, numbers that do not occur in the row (not a failure: prose cites
  derived numbers; switch a line to `[row: id]` to make its numbers checked).
Never reads papers/ or data/paper_c/private/.
"""
import argparse, hashlib, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import registry as R

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PRIVATE = ("papers/", "data/paper_c/private/")
ROWTAG = re.compile(rf"\[row:\s*({R.ID_RE})\s*\]")
REGREF = re.compile(rf"\b[Rr]egistry(?: rows?| ids?)?:?\s+((?:{R.ID_RE})(?:\s*(?:,|and|/)\s*{R.ID_RE})*)")
TRAIL = ".,;:'′"
RUNG = re.compile(r"\[rung\s+(\d)\]|`\s*,\s*rung\s+(\d)\b")
PROV_START = re.compile(r"PROVISIONAL\s*\(")
GLOBID = re.compile(r"[a-z0-9][a-z0-9_.′'{},*-]*-[A-Za-z0-9_.′'{},*-]*[A-Za-z0-9_*}]")


def label_ids(line):
    """Instrument ids in every 'PROVISIONAL (...)' label, at paren depth 1 only: in
    'PROVISIONAL (B8: blind reads had no catches (D1, D1b); B7: ...)' they are B8 and B7, not D1."""
    out = set()
    for m in PROV_START.finditer(line):
        depth, i, buf = 1, m.end(), []
        while i < len(line) and depth:
            c = line[i]
            depth += (c == "(") - (c == ")")
            buf.append(c if depth == 1 else " ")
            i += 1
        out |= set(re.findall(r"\b[A-Z][0-9]+\b", "".join(buf)))
    return out


def expand(token, rows):
    """'i12-H{1,2}-8B' / 'd3-s0-{fact,grade}-*-8B' / 'explore-f1r-*' -> the matching row ids (fnmatch)."""
    import fnmatch
    pats = [token]
    while any("{" in p for p in pats):
        nxt = []
        for p in pats:
            m = re.search(r"\{([^{}]*)\}", p)
            nxt += [p[:m.start()] + alt + p[m.end():] for alt in m.group(1).split(",")] if m else [p]
        pats = nxt
    return sorted({r for p in pats for r in rows if fnmatch.fnmatchcase(r, p)})
PIN = re.compile(r"((?:results|src|scripts|data|cloud|tests)/[\w./{},*-]+?\.\w+)\s+([0-9a-f]{8})\b")
NUM_RAW = re.compile(r"[+−-]?\d+(?:\.\d+)?")
NAMEISH = re.compile(r"\b[A-Za-z][\w.′']*[-_]\d[\w.′'-]*|\b[A-Za-z]+\d[\w.′'-]*|\b\d+[A-Za-z][\w.-]*")  # Llama-3.1-8B, Qwen3, E4d, 8B


class _Num:
    """Numbers in prose, ignoring the digits inside names: Llama-3.1-8B, Qwen3-8B, E4d, block19, 8B, 2603.04582."""
    @staticmethod
    def findall(text):
        text = NAMEISH.sub(" ", text)
        text = re.sub(r"\b\d{4}\.\d{4,5}\b", " ", text)      # arXiv ids
        return NUM_RAW.findall(text)


NUM = _Num()


def norm_num(x):
    x = x.replace("−", "-").lstrip("+")
    neg = x.startswith("-"); x = x.lstrip("-")
    if "." in x:
        x = x.rstrip("0").rstrip(".")
    return ("-" if neg and x not in ("0", "") else "") + (x or "0")


def nums(text):
    return {norm_num(n) for n in NUM.findall(text)}


IDG = r"[a-z0-9](?:[a-z0-9_.′'*-]|\{[^{}\s]*\})*-(?:[A-Za-z0-9_.′'*-]|\{[^{}\s]*\})*"
REGREF_G = re.compile(rf"\b[Rr]egistry(?: rows?| ids?)?:?\s+((?:{IDG})(?:\s*(?:,|and|/)\s*(?:{IDG}))*)")


def clean_id(t):
    t = t.rstrip(TRAIL)
    while t.endswith(".*") or t.endswith("*.") or (t.endswith("*") and "-" in t and not t.endswith("-*")):
        t = t[:-1].rstrip(TRAIL) if not t.endswith(".*") else t[:-2].rstrip(TRAIL)
    return t


def cited(line, rows=None):
    """Row ids a line names; brace/glob shorthands are expanded against the registry when rows are given."""
    ids = ROWTAG.findall(line)
    for m in REGREF_G.finditer(line):
        ids += re.findall(IDG, m.group(1))
    if rows is not None:
        for t in re.findall(r"`(" + IDG + r")`", line):
            t = clean_id(t)
            if t in rows or (any(c in t for c in "{*") and expand(t, rows)):
                ids.append(t)
    out = []
    for i in dict.fromkeys(clean_id(x) for x in ids):
        if rows is not None and any(c in i for c in "{*"):
            out += expand(i, rows) or [i]
        else:
            out.append(i)
    return list(dict.fromkeys(out))


EXEMPT = set()


def needs_label(row, insts):
    return R.provisional(row["test_id"], insts, EXEMPT)


def reports(row, line):
    """True if the line quotes a decimal from the row's estimate: it REPORTS the result, not just mentions the row."""
    have = {n for n in nums(row["estimate"]) if "." in n}
    return bool(have & {norm_num(n) for n in NUM.findall(line) if "." in n})


def render_line(row, insts):
    prov = needs_label(row, insts)
    head = f"[rung {row['rung']}]" + (f" PROVISIONAL ({', '.join(prov)})" if prov else "")
    return f"{head} {row['test_id']} · {row['status']} · {row['estimate']} · {row['file']}"


def sha8(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:8]


_HIST = {}


def history_sha8s(rel):
    """sha256 prefixes of every committed version of a file (INSTRUMENTS pins are 'as it was then', by design)."""
    if rel not in _HIST:
        import subprocess
        revs = subprocess.run(["git", "log", "--format=%H", "--", rel], cwd=ROOT, capture_output=True, text=True).stdout.split()
        got = set()
        for c in revs:
            b = subprocess.run(["git", "show", f"{c}:./{rel}"], cwd=ROOT, capture_output=True).stdout
            if b:
                got.add(hashlib.sha256(b).hexdigest()[:8])
        _HIST[rel] = got
    return _HIST[rel]


def check_line(fname, no, ln, rows, insts, info):
    out = []
    ids = cited(ln, rows)
    for i in ids:
        if i not in rows:
            out.append(("FAIL", "K1", f"row '{i}' is not in the registry"))
    known = [rows[i] for i in ids if i in rows]
    m = RUNG.search(ln)
    claimed = int(m.group(1) or m.group(2)) if m else None
    if m and known and claimed > max((r["rung"] or 0) for r in known):
        out.append(("FAIL", "K2", f"rung {claimed} claimed but registry rung is {max(r['rung'] or 0 for r in known)}"))
    labels = label_ids(ln)
    for r in known:
        need = needs_label(r, insts) if (reports(r, ln) or RUNG.search(ln)) else []
        miss = [x for x in (need or []) if x not in labels]
        if miss:
            out.append(("FAIL", "K3", f"{r['test_id']} needs PROVISIONAL ({', '.join(miss)})"))
    for x in sorted(labels):
        if x in insts and insts[x]["status"] != "UNVALIDATED" and known:
            out.append(("FAIL", "K3", f"stale label: {x} is now {insts[x]['status']}"))
    for p, h in PIN.findall(ln):
        if any(c in p for c in "{},*") or p.startswith(PRIVATE):
            continue
        fp = os.path.join(ROOT, p)
        if os.path.isfile(fp) and sha8(fp) != h and h not in history_sha8s(p):
            out.append(("FAIL", "K4", f"{p} {h} matches no committed version of the file (now {sha8(fp)})"))
    for m in ROWTAG.finditer(ln):
        rid = m.group(1)
        if rid not in rows:
            continue
        clause = re.split(r"[;.](?:\s|$)|\]\s*,", ln[:m.start()])[-1]
        have = nums(rows[rid]["estimate"])
        bad = [n for n in NUM.findall(clause) if norm_num(n) not in have and not re.fullmatch(r"\d", n.lstrip("+−-"))]
        if bad:
            out.append(("FAIL", "K5", f"{', '.join(bad)} [row: {rid}] not in its estimate '{rows[rid]['estimate'][:80]}'"))
    if info and known and not ROWTAG.search(ln):
        have = set().union(*(nums(r["estimate"]) for r in known))
        loose = [n for n in NUM.findall(ln) if "." in n and norm_num(n) not in have]
        if loose:
            out.append(("INFO", "K5", f"{len(loose)} decimal(s) not in the cited rows' estimates, e.g. {', '.join(loose[:4])}"))
    return [(fname, no, *o) for o in out]


def sync_line(ln, rows, insts):
    if not ln.lstrip().startswith("- "):
        return ln
    known = [rows[i] for i in cited(ln, rows) if i in rows]
    if not known:
        return ln
    rung = min((r["rung"] or 0) for r in known)
    m = RUNG.search(ln)
    if m and m.start() < 8:
        ln = ln[:m.start()] + f"[rung {rung}]" + ln[m.end():]
    elif not m:
        ln = ln.replace("- ", f"- [rung {rung}] ", 1)
    reporting = [r for r in known if reports(r, ln) or RUNG.search(ln)]
    need = sorted({x for r in reporting for x in needs_label(r, insts)} - label_ids(ln))
    if need:
        m = RUNG.search(ln)
        ln = ln[:m.end()] + f" PROVISIONAL ({', '.join(need)}: generated from INSTRUMENTS.md)." + ln[m.end():]
    return ln


def sync(path, rows, insts, write):
    import difflib, tempfile
    old = open(path, encoding="utf-8").read().split("\n")
    new = [sync_line(ln, rows, insts) for ln in old]
    if new == old:
        return 0
    sys.stdout.writelines(difflib.unified_diff([l + "\n" for l in old], [l + "\n" for l in new], path, path + " (generated)"))
    if write:
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)))
        with os.fdopen(fd, "w", encoding="utf-8") as h:
            h.write("\n".join(new))
        os.replace(tmp, path)
    return 1


def check_registry_labels(rows, insts, path):
    """K7: the label at the end of each registry row's estimate cell vs the instruments' dependents columns."""
    out = []
    for rid, r in rows.items():
        need = set(needs_label(r, insts))
        have = label_ids(r["estimate"]) | label_ids(r["status"])
        have_unval = {x for x in have if insts.get(x, {}).get("status") == "UNVALIDATED"}
        if need - have_unval:
            out.append((path, r["line"], "FAIL", "K7", f"{rid}: INSTRUMENTS lists it under {sorted(need - have_unval)}, "
                                                       f"but its estimate cell carries no PROVISIONAL label for them"))
        if have_unval - need:
            out.append((path, r["line"], "FAIL", "K7", f"{rid}: labelled PROVISIONAL ({', '.join(sorted(have_unval - need))}) "
                                                       f"but no such instrument lists it as a dependent"))
        for x in sorted(have - set(insts)):
            out.append((path, r["line"], "FAIL", "K7", f"{rid}: label names unknown instrument {x}"))
        for x in sorted(have & set(insts) - have_unval):
            out.append((path, r["line"], "FAIL", "K7", f"{rid}: stale label {x} (now {insts[x]['status']})"))
    return out


def check_counts(rows, insts, path):
    """K8: INSTRUMENTS' own summary numbers recomputed from its table and the registry."""
    import collections
    text = open(path, encoding="utf-8").read()
    out, c = [], collections.Counter(v["status"] for v in insts.values())
    m = re.search(r"\*\*Count:\*\*\s*(\d+) instruments:\s*(\d+) VALIDATED,\s*(\d+) APPROXIMATE,\s*(\d+) UNVALIDATED,"
                  r"\s*(\d+) PROVISIONAL", text)
    if not m:
        out.append((path, 0, "FAIL", "K8", "no '**Count:** N instruments: a VALIDATED, b APPROXIMATE, c UNVALIDATED, d PROVISIONAL' line"))
    else:
        want = (len(insts), c["VALIDATED"], c["APPROXIMATE"], c["UNVALIDATED"], c["PROVISIONAL"])
        got = tuple(int(x) for x in m.groups())
        if got != want:
            no = text[:m.start()].count("\n") + 1
            out.append((path, no, "FAIL", "K8", f"count line says {got} (total, V, A, U, P); the table gives {want}"))
    m = re.search(r"(\d+) rows with a reported result cite at least one UNVALIDATED instrument", text)
    nprov = sum(1 for r in rows.values() if needs_label(r, insts))
    if m and int(m.group(1)) != nprov:
        no = text[:m.start()].count("\n") + 1
        out.append((path, no, "FAIL", "K8", f"says {m.group(1)} PROVISIONAL rows; recomputed {nprov}"))
    return out


def check_instruments(insts, path):
    table = R.provisional_table(path)
    if not table:                         # no second copy to disagree with
        return []
    rows_ = R.rows(os.path.join(ROOT, "results/TEST_REGISTRY.md"))
    out = []
    for rid, r in rows_.items():
        fwd = needs_label(r, insts)
        if sorted(fwd) != sorted(table.get(rid, [])):
            out.append((path, 0, "FAIL", "K6", f"{rid}: dependents column says {fwd or 'none'}, row table says "
                                                f"{table.get(rid) or 'none'}"))
    for rid in table:
        if rid not in rows_:
            out.append((path, 0, "FAIL", "K6", f"row table names '{rid}', which is not in the registry"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("render"); rp.add_argument("--ids", default=""); rp.add_argument("--cited", default="")
    cp = sub.add_parser("check"); cp.add_argument("files", nargs="+"); cp.add_argument("--info", action="store_true")
    sp = sub.add_parser("sync"); sp.add_argument("file"); sp.add_argument("--write", action="store_true")
    for p in (rp, cp, sp):
        p.add_argument("--registry", default=os.path.join(ROOT, "results/TEST_REGISTRY.md"))
        p.add_argument("--instruments", default=os.path.join(ROOT, "INSTRUMENTS.md"))
    a = ap.parse_args(argv)
    rows, insts = R.rows(a.registry), R.instruments(a.instruments)
    EXEMPT.update(R.label_exemptions(a.instruments))
    if a.cmd == "sync":
        return sync(a.file, rows, insts, a.write)
    if a.cmd == "render":
        ids = [x for x in a.ids.split(",") if x]
        if a.cited:
            ids += [i for ln in open(a.cited, encoding="utf-8") for i in cited(ln, rows)]
        for i in dict.fromkeys(ids or rows):
            print(render_line(rows[i], insts) if i in rows else f"[missing] {i} · not in the registry")
        return 0
    res, nlines, nrows = [], 0, set()
    for f in a.files:
        rel = os.path.relpath(os.path.abspath(f), ROOT)
        if rel.startswith(PRIVATE):
            continue
        for no, ln in enumerate(open(f, encoding="utf-8"), 1):
            ids = cited(ln, rows)
            if ids:
                nlines += 1; nrows.update(i for i in ids if i in rows)
            res += check_line(rel, no, ln, rows, insts, a.info)
        if os.path.basename(f) == "INSTRUMENTS.md":
            res += check_instruments(insts, f) + check_counts(rows, insts, f)
        if os.path.basename(f) == "TEST_REGISTRY.md":
            res += check_registry_labels(rows, insts, rel)
    for f, no, lvl, k, msg in res:
        print(f"{lvl} {k} {f}:{no} {msg}")
    nfail = sum(1 for r in res if r[2] == "FAIL")
    print(f"{nfail} FAIL, {sum(1 for r in res if r[2] == 'INFO')} INFO; checked {nlines} lines citing {len(nrows)} of "
          f"{len(rows)} registry rows")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
