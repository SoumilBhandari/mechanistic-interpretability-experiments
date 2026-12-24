#!/usr/bin/env python3
"""Private-path guard (ROOTCAUSE C11, X7b). One checker, shared by the pre-commit hook and sync_main.sh, so the two cannot drift.

Rule (advisor, 2026-12-23: privacy by PATH): nothing under papers/ or data/paper_c/private/ is ever tracked or staged,
whatever the file names. The rest of data/paper_c/ is public (Delta jobs read it). No name matching, no allow-list.
Paths are compared relative to the collusion-neurons/ project folder; a repo-root prefix "collusion-neurons/" is stripped.
Modes: --staged (index adds/changes/renames; untracking is fine), --tracked (git ls-files), --tree REV (every path in a
commit's tree, e.g. origin/<branch> before sync_main pushes), or explicit paths on the command line. Exit 0 = clean, 1 = refused (prints each path), 2 = cannot check.
Lists names only; never opens a private file.
"""
import argparse, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = "collusion-neurons/"


def norm(p):
    return p[len(PROJ):] if p.startswith(PROJ) else p


PRIVATE = ("papers/", "data/paper_c/private/")


def refused(paths):
    return [(raw, f"{d} is never tracked") for raw in paths for d in PRIVATE if norm(raw).startswith(d)]


def git_lines(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(2)
    return [l for l in r.stdout.splitlines() if l]


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--staged", action="store_true"); g.add_argument("--tracked", action="store_true")
    g.add_argument("--tree", metavar="REV", help="every path in REV's tree (sync_main.sh: origin/<branch>)")
    ap.add_argument("paths", nargs="*")
    a = ap.parse_args(argv)
    top = git_lines("rev-parse", "--show-toplevel")[0] if (a.staged or a.tracked or a.tree) else None
    if a.staged:
        paths = git_lines("-C", top, "diff", "--cached", "--name-only", "--diff-filter=ACMR")
    elif a.tree:
        paths = git_lines("-C", top, "ls-tree", "-r", "--name-only", a.tree)
    elif a.tracked:
        paths = git_lines("-C", top, "ls-files")
    else:
        paths = a.paths
    bad = refused(paths)
    for p, why in bad:
        print(f"REFUSE {p}: {why}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
