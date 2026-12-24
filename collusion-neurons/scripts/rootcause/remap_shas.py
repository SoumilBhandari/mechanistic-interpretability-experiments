#!/usr/bin/env python3
"""Remap commit ids after a history rewrite (ROOTCAUSE C4: the same fact, a sha, typed into many files).
Replaces every hex token (7-40 chars) in the given files that is a UNIQUE prefix of an old_sha in the map with the new
sha at the same length. Tokens matching no old commit (e.g. sha256 file pins such as 15d07901) are left alone; an ambiguous
prefix is reported and left alone. Dry run by default; --write applies (atomic rename).
Usage: remap_shas.py docs/COMMIT_MAP_2026-12-23.tsv FILE... [--write]   Exit 1 if anything was ambiguous."""
import argparse, bisect, os, re, sys, tempfile

TOK = re.compile(r"(?<![0-9a-zA-Z])[0-9a-f]{7,40}(?![0-9a-zA-Z])")


def load(path):
    m = {}
    for i, ln in enumerate(open(path, encoding="utf-8")):
        f = ln.rstrip("\n").split("\t")
        if i == 0 and f[0] == "old_sha":
            continue
        if len(f) >= 2 and re.fullmatch(r"[0-9a-f]{40}", f[0]):
            m[f[0]] = f[1]
    return m


def lookup(keys, tok):
    i = bisect.bisect_left(keys, tok)
    hits = []
    while i < len(keys) and keys[i].startswith(tok) and len(hits) < 2:
        hits.append(keys[i]); i += 1
    return hits


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("map"); ap.add_argument("files", nargs="+")
    ap.add_argument("--write", action="store_true"); a = ap.parse_args(argv)
    m = load(a.map); keys = sorted(m); amb = 0
    for f in a.files:
        text = open(f, encoding="utf-8").read(); seen = {}

        def rep(mo):
            nonlocal amb
            t = mo.group(0); hits = lookup(keys, t)
            if len(hits) == 1:
                new = m[hits[0]][:len(t)]; seen[t] = new; return new
            if len(hits) > 1:
                amb += 1; seen[t] = "AMBIGUOUS"
            return t
        out = TOK.sub(rep, text)
        for old, new in sorted(seen.items()):
            print(f"{f}: {old} -> {new}")
        if a.write and out != text:
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(f)))
            with os.fdopen(fd, "w", encoding="utf-8") as h:
                h.write(out)
            os.replace(tmp, f)
    return 1 if amb else 0


if __name__ == "__main__":
    sys.exit(main())
