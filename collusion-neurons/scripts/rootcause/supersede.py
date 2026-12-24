#!/usr/bin/env python3
"""Close a correction everywhere (ROOTCAUSE.md class C4, "a correction stays where it was logged").

Given the OLD text (a phrase or number) that a correction retires, list every tracked file:line that still carries it
and is not struck (~~...~~) or marked superseded on the same line. Exit 1 while any live hit remains, so the
correction entry can only be closed by a run that exits 0, pasted with its file:line list.
Usage: supersede.py "38/326" ["necessary and sufficient" ...] [--ignore ADVISOR.md]
Never searches papers/ or data/paper_c/.
"""
import argparse, re, subprocess, sys, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEAD = re.compile(r"~~.*~~|superseded|\bcorrect(?:ion|ed)\b|\bretract|\bwas wrong|\bError \d+", re.I)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("old", nargs="+")
    ap.add_argument("--ignore", action="append", default=[])
    a = ap.parse_args(argv)
    files = subprocess.run(["git", "ls-files", "--", "*.md"], cwd=ROOT, capture_output=True, text=True,
                           check=True).stdout.split()
    live = 0
    for f in files:
        if f.startswith(("papers/", "data/paper_c/")) or f in a.ignore or f.startswith("scripts/rootcause/"):
            continue
        try:
            text = open(os.path.join(ROOT, f), encoding="utf-8").read().splitlines()
        except OSError:
            continue
        for i, ln in enumerate(text, 1):
            for old in a.old:
                if old.lower() in ln.lower():
                    tag = "dead" if DEAD.search(ln) else "LIVE"
                    live += tag == "LIVE"
                    print(f"{tag} {f}:{i} {ln.strip()[:140]}")
    print(f"{live} live hit(s)")
    return 1 if live else 0


if __name__ == "__main__":
    sys.exit(main())
