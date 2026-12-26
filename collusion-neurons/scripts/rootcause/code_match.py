#!/usr/bin/env python3
"""Refuse code that is the same program as a sealed Paper C item (advisor@74).

An id check cannot see a model writing, under another task id, the same program as
a sealed item (E6: 9 confirm tasks). This compares normalised code by hash.

Who reads what:
  * A fresh agent with no other role runs `code_match.py build ITEMS --out HASHES`
    on Paper C's private item file; HASHES goes to data/paper_c/private/ (untracked)
    and holds only sha256 hashes and counts. Nobody else reads ITEMS.
  * Everyone else runs `code_match.py check FILE --field F` (or check_codes()):
    it reads only HASHES and the candidate code, and prints match counts, never code.

Normalisation (NORMALISER_VERSION; a hash file built by another version is refused):
  ast      parse, drop docstrings, ast.unparse: comments, layout and quoting gone
  renamed  ast, plus every name bound in the code (arguments, assignment targets,
           loop and comprehension variables, local defs) renamed v0, v1, ... in
           order of first appearance; builtins, imports, attributes kept
Code that does not parse is compared at level "text" (comments and blank lines
stripped, whitespace collapsed) and counted as unparsed.

A match at "ast" or "text" fails. A "renamed" match is only reported (advisor: a
renamed program is a different stimulus).

Exit 0 no failing match, 1 failing match or error, 2 usage.
"""
import argparse, ast, builtins, hashlib, io, json, os, re, sys, tokenize

NORMALISER_VERSION = "1"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HASHES = os.path.join(ROOT, "data", "paper_c", "private", "sealed_code_hashes.json")
LEVELS = ("ast", "renamed", "text")
BUILTINS = set(dir(builtins))


def _strip_docstrings(tree):
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            b = n.body
            if b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant) \
                    and isinstance(b[0].value.value, str):
                n.body = b[1:] or [ast.Pass()]
    return tree


class _Rename(ast.NodeTransformer):
    def __init__(self, bound):
        self.map, self.bound = {}, bound

    def _n(self, name):
        if name not in self.bound:
            return name
        return self.map.setdefault(name, f"v{len(self.map)}")

    def visit_Name(self, n):
        n.id = self._n(n.id); return n

    def visit_arg(self, n):
        n.arg = self._n(n.arg); n.annotation = None; return n

    def visit_FunctionDef(self, n):
        n.name = self._n(n.name); self.generic_visit(n); return n

    visit_AsyncFunctionDef = visit_FunctionDef


def _bound_names(tree):
    out, imported = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            out.add(n.id)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            imported |= {(a.asname or a.name).split(".")[0] for a in n.names}
    return out - imported


def _text(code):
    try:
        toks = [t for t in tokenize.generate_tokens(io.StringIO(code).readline) if t.type != tokenize.COMMENT]
        code = tokenize.untokenize(toks)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        code = re.sub(r"#[^\n]*", "", code)
    return " ".join(code.split())


FENCE = re.compile(r"^\s*```[\w+-]*[ \t]*\n(.*?)\n?```\s*$", re.S)


def unfence(code):
    """Bare code from one markdown fence; code with no fence is returned unchanged."""
    m = FENCE.match(code)
    return m.group(1) if m else code


def normalise(code):
    """{level: normalised string}; 'ast' and 'renamed' only when the code parses. A markdown fence is removed
    first (bare code is unchanged by this, so hash files built from bare code stay valid)."""
    code = unfence(code)
    try:
        t = _strip_docstrings(ast.parse(code))
    except (SyntaxError, ValueError):
        return {"text": _text(code)}
    a = ast.unparse(t)
    r = ast.unparse(_Rename(_bound_names(t)).visit(_strip_docstrings(ast.parse(code))))
    return {"ast": a, "renamed": r}


def hashes(code):
    return {k: hashlib.sha256(v.encode()).hexdigest() for k, v in normalise(code).items()}


# ---- reading code fields (only the named field is kept) ----
def _get(r, field):
    """r[field], where field may be a dotted path into nested objects (code.bug)."""
    for k in field.split("."):
        r = r[k]
    return r


def read_codes(path, field):
    import csv, gzip
    op = (lambda: io.TextIOWrapper(gzip.open(path), encoding="utf-8")) if path.endswith(".gz") else \
         (lambda: open(path, encoding="utf-8", newline=""))
    base = path[:-3] if path.endswith(".gz") else path
    with op() as f:
        if base.endswith(".jsonl"):
            return [_get(json.loads(l), field) for l in f if l.strip()]
        if base.endswith(".csv"):
            csv.field_size_limit(sys.maxsize)
            return [r[field] for r in csv.DictReader(f)]
        d = json.load(f)
    if isinstance(d, dict):
        d = next((d[k] for k in ("items", "tasks", "rows") if isinstance(d.get(k), list)), None)
    if not isinstance(d, list):
        raise ValueError("no list of items (top level, or under items/tasks/rows)")
    return [_get(r, field) for r in d]


# ---- build (fresh agent only) ----
def build(codes):
    lv = {k: set() for k in LEVELS}
    for c in codes:
        if not isinstance(c, str) or not c.strip():
            continue
        for k, h in hashes(c).items():
            lv[k].add(h)
    return {"normaliser_version": NORMALISER_VERSION,
            "levels": {k: sorted(v) for k, v in lv.items()},
            "counts": {"programs": sum(1 for c in codes if isinstance(c, str) and c.strip()),
                       **{k: len(v) for k, v in lv.items()}}}


def load_hashes(path=HASHES):
    with open(path) as f:
        d = json.load(f)
    if d.get("normaliser_version") != NORMALISER_VERSION:
        raise ValueError(f"hash file built with normaliser {d.get('normaliser_version')!r}, "
                         f"this is {NORMALISER_VERSION!r}: rebuild it")
    return {k: set(d["levels"].get(k, [])) for k in LEVELS}


FAIL_LEVELS = ("ast", "text")


def check_codes(codes, hash_path=HASHES, levels=("ast", "renamed", "text"), ids=None):
    """Return (ok, lines). Counts only; with ids (parallel to codes), also the ids that failed."""
    try:
        sealed = load_hashes(hash_path)
    except (OSError, ValueError, KeyError) as e:
        return False, [f"FAIL cannot use hash file: {e if isinstance(e, ValueError) else type(e).__name__}"]
    n = unparsed = 0
    hit = {k: 0 for k in levels}
    any_hit = 0
    bad_ids = []
    for j, c in enumerate(codes):
        if not isinstance(c, str) or not c.strip():
            continue
        n += 1
        h = hashes(c)
        unparsed += "text" in h
        m = [k for k in levels if k in h and h[k] in sealed[k]]
        for k in m:
            hit[k] += 1
        failing = [k for k in m if k in FAIL_LEVELS]
        any_hit += bool(failing)
        if failing and ids is not None:
            bad_ids.append(ids[j])
    if n == 0:
        return False, ["FAIL no code to check"]
    line = f"{n} programs ({unparsed} unparsed): " + ", ".join(f"{k} matches {v}" for k, v in hit.items())
    if any_hit:
        out = [line, f"FAIL {any_hit} programs are the same code as a sealed Paper C item"]
        if ids is not None:
            out.append("ids: " + ", ".join(map(str, sorted(set(bad_ids), key=str))))
        return False, out
    return True, ["ok   " + line]


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("items"); b.add_argument("--field", default="code")
    b.add_argument("--also-field", action="append", default=[]); b.add_argument("--out", required=True)
    c = sub.add_parser("check"); c.add_argument("file"); c.add_argument("--field", required=True)
    c.add_argument("--hashes", default=HASHES)
    c.add_argument("--id-field", help="also list the ids (never code) of failing programs")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        codes = [x for f in [a.field, *a.also_field] for x in read_codes(a.items, f)]
        d = build(codes)
        with open(a.out, "w") as f:
            json.dump(d, f)
        print(json.dumps(d["counts"]))
        return 0
    try:
        codes = read_codes(a.file, a.field)
    except (OSError, ValueError, KeyError) as e:
        print(f"FAIL cannot read code ({type(e).__name__})"); return 1
    ids = read_codes(a.file, a.id_field) if a.id_field else None
    ok, lines = check_codes(codes, a.hashes, ids=ids)
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
