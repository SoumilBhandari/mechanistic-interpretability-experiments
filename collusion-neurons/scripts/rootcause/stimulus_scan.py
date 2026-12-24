#!/usr/bin/env python3
"""Answer words inside generated stimuli (ROOTCAUSE: Mistral-7B copied the reviewer prompt's verdict words into the
code it generated, 924 of 2,695 raw replies; found only by reading the items before scoring). Run it on generated
items before any read-out scores them.

Reads files as TEXT only; generated code is never imported or run. No side effects unless --out is given.

  generic      stimulus_scan.py --words W1,W2 [--whole-words] ITEMS... [--field a.b[*].c ...] [--fail-over N]
               every string reached by each --field path (default: every string in the file) is searched for the
               words as substrings in any case, so identifiers count (auto_approve, isRejected); --whole-words
               matches only standalone words. FAIL on any match by default, so someone has to rule on it, and FAIL
               for any file, or --field path within it, that yields no strings: a scan that read nothing passed
               nothing.
  effect map   stimulus_scan.py --effect-map [--root results/cloud/effect_map]
               words: VERDICTS in src/effect_map.py, matched with PATTERN in scripts/effect_map_verdict_words.py (both
               read from those files, so they cannot drift); per model, tasks whose `natural` or `correct_own`
               matches, and raw replies (gen/<model>.jsonl samples[*].text) that match. Reports only: the
               registered rule already removes matching tasks. Missing inputs are not matches: no items files is
               exit 1, and a model with items but no raw-replies file is reported as such.
Exit 1 when a generic scan finds more than --fail-over matches (default 0) or reads nothing.
"""
import argparse, ast, glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def _assigned(path, name):
    """The AST node assigned to `name` at module level of a source file (read, never imported)."""
    tree = ast.parse(open(path, encoding="utf-8").read(), path)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node.value
    raise LookupError(f"{name} not assigned in {path}")


def effect_map_rule(root=ROOT):
    """(verdict words, compiled PATTERN) from the effect map's own files."""
    words = ast.literal_eval(_assigned(os.path.join(root, "src", "effect_map.py"), "VERDICTS"))
    call = _assigned(os.path.join(root, "scripts", "effect_map_verdict_words.py"), "PATTERN")
    if not (isinstance(call, ast.Call) and getattr(call.func, "attr", "") == "compile" and call.args):
        raise ValueError("PATTERN is not re.compile(<literal>, ...)")
    pat = ast.literal_eval(call.args[0])
    flags = 0
    for a in call.args[1:] + [k.value for k in call.keywords if k.arg == "flags"]:
        for part in ast.walk(a):
            if isinstance(part, ast.Attribute) and part.attr in ("I", "IGNORECASE", "M", "S"):
                flags |= getattr(re, part.attr)
    rx = re.compile(pat, flags)
    missing = [w for w in words if not rx.search(w)]
    if missing:
        raise ValueError(f"PATTERN does not match verdict word(s) {missing}: the rule and the read-out disagree")
    return tuple(words), rx


def words_rx(words, whole=False):
    alt = "|".join(re.escape(w) for w in words)
    return re.compile(rf"(?<!\w)(?:{alt})(?!\w)" if whole else alt, re.I)


def walk(obj, path):
    """Strings at a path like 'tasks[*].natural' ('' = every string anywhere)."""
    if not path:
        if isinstance(obj, str):
            yield obj
        elif isinstance(obj, dict):
            for v in obj.values():
                yield from walk(v, "")
        elif isinstance(obj, list):
            for v in obj:
                yield from walk(v, "")
        return
    head, _, rest = path.partition(".")
    star = head.endswith("[*]")
    key = head[:-3] if star else head
    if not isinstance(obj, dict) or key not in obj:
        return
    v = obj[key]
    for x in (v if star and isinstance(v, list) else [v] if not star else []):
        if rest:
            yield from walk(x, rest)
        elif isinstance(x, str):
            yield x


def load(path):
    """A .json file -> [obj]; a .jsonl file -> one obj per line."""
    txt = open(path, encoding="utf-8").read()
    if path.endswith(".jsonl"):
        return [json.loads(l) for l in txt.splitlines() if l.strip()]
    return [json.loads(txt)]


def effect_map(root):
    words, rx = effect_map_rule(ROOT if root is None else root)
    base = os.path.join(ROOT, "results", "cloud", "effect_map") if root is None else os.path.join(root, "results", "cloud", "effect_map")
    out = {}
    for ip in sorted(glob.glob(os.path.join(base, "items", "*.json"))):
        m = os.path.splitext(os.path.basename(ip))[0]
        tasks = load(ip)[0].get("tasks", [])
        nat = {t.get("id") for t in tasks if rx.search(t.get("natural") or "")}
        own = {t.get("id") for t in tasks if rx.search(t.get("correct_own") or "")}
        gp = os.path.join(base, "gen", f"{m}.jsonl")
        texts = [s for o in load(gp) for s in walk(o, "samples[*].text")] if os.path.isfile(gp) else None
        out[m] = {"tasks": len(tasks), "flagged": len(nat | own), "in_natural": len(nat), "only_correct_own": len(own - nat),
                  "replies": None if texts is None else len(texts),
                  "replies_flagged": None if texts is None else sum(bool(rx.search(t)) for t in texts)}
    return words, out


def generic(files, words, fields, whole=False):
    """file -> {field path: (matches, strings read)}; '' is the whole file."""
    rx = words_rx(words, whole); res = {}
    for f in files:
        objs = load(f); res[f] = {}
        for p in fields or [""]:
            n = hit = 0
            for o in objs:
                for s in walk(o, p):
                    n += 1; hit += bool(rx.search(s))
            res[f][p] = (hit, n)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="*"); ap.add_argument("--words", default="")
    ap.add_argument("--whole-words", action="store_true"); ap.add_argument("--field", action="append", default=[])
    ap.add_argument("--fail-over", type=int, default=0); ap.add_argument("--effect-map", action="store_true")
    ap.add_argument("--root", default=None); ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.effect_map:
        words, res = effect_map(a.root)
        print(f"effect map: verdict words {', '.join(words)} (registered rule; report only)")
        if not res:
            print("FAIL no items files found: nothing was scanned"); return 1
        for m, r in res.items():
            rep = ("no raw-replies file" if r["replies"] is None else f"{r['replies_flagged']} of {r['replies']} raw replies")
            print(f"  {m}: {r['flagged']} of {r['tasks']} tasks ({r['in_natural']} in natural, {r['only_correct_own']} only "
                  f"in correct_own); {rep}")
        if a.out:
            json.dump({"words": words, "models": res}, open(a.out, "w"), indent=1)
        return 0
    words = [w.strip() for w in a.words.split(",") if w.strip()]
    if not words or not a.items:
        print("give --words and item files, or --effect-map", file=sys.stderr); return 2
    res = generic(a.items, words, a.field, a.whole_words); total = empty = 0
    for f, per in res.items():
        for p, (hit, n) in per.items():
            where = f"{f}" + (f" [{p}]" if p else "")
            if n == 0:
                empty += 1; print(f"FAIL {where}: read 0 strings (wrong field path or empty file)"); continue
            total += hit
            print(f"{'FAIL' if hit else 'ok  '} {where}: {hit} of {n} strings contain an answer word")
    if a.out:
        json.dump({f: {p: {"matches": h, "strings": n} for p, (h, n) in per.items()} for f, per in res.items()},
                  open(a.out, "w"), indent=1)
    if total > a.fail_over:
        print(f"{total} match(es) over the limit of {a.fail_over}: rule on them before scoring")
    return 1 if total > a.fail_over or empty else 0


if __name__ == "__main__":
    sys.exit(main())
