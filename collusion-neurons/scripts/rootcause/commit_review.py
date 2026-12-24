#!/usr/bin/env python3
"""Commit review: flag commits below the bar in docs/COMMIT_GUIDELINES.md.

Two checks per commit: the message rules in commit_msg.py, and follow-up clusters (two or more commits that touch a
shared file within WINDOW minutes of each other; they should be one commit).

  commit_review.py --range A..B     # list problems in a range (pre-push uses this; warn only)
  commit_review.py --since 1.day    # daily review of pushed commits on origin/main, with the session that made each
Exit 0 always: this warns, it does not block.
"""
import argparse, os, re, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import commit_msg  # noqa: E402

WINDOW = 90 * 60
# Session inferred from the files a commit touches (author is always Soumil). First match wins.
AREAS = [("root-cause", r"scripts/rootcause/|ROOTCAUSE"), ("repo-cleaner", r"docs/COMMIT|DOCS\.md|\.gitignore$"),
         ("advisor", r"ADVISOR|PORTFOLIO|BETS|BACKLOG|docs/(literature|cycles|audits)/"),
         ("main loop", r"LEDGER|ledger_|BUDGET_DAILY|stream_tick"), ("builder", r".")]


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout


def commits(rng=None, since=None):
    args = ["log", "--reverse", "--no-merges", "--format=\x1e%H\x1f%ct\x1f%B\x1d", "--name-only"]
    args += [rng] if rng else [f"--since={since}", "origin/main"]
    out = []
    for rec in git(*args).split("\x1e")[1:]:
        head, _, files = rec.partition("\x1d")
        sha, ct, msg = head.split("\x1f", 2)
        out.append({"sha": sha, "t": int(ct), "msg": msg, "files": {f for f in files.split("\n") if f}})
    return out


def session(files):
    for name, pat in AREAS:
        if any(re.search(pat, f) for f in files):
            return name
    return "unknown"


def review(cs, window=WINDOW):
    """Return {sha: [problems]} plus clusters (lists of shas) of likely follow-ups."""
    probs = {c["sha"]: [m for lvl, _, m in commit_msg.check(c["msg"], set()) if lvl == "BLOCK"] for c in cs}
    clusters, seen = [], set()
    for i, a in enumerate(cs):
        if a["sha"] in seen:
            continue
        grp, files, last = [a], set(a["files"]), a["t"]
        for b in cs[i + 1:]:
            if b["t"] - last > window:
                break
            if b["files"] & files:
                grp.append(b); files |= b["files"]; last = b["t"]
        if len(grp) > 1:
            clusters.append([c["sha"] for c in grp]); seen.update(c["sha"] for c in grp)
    return {k: v for k, v in probs.items() if v}, clusters


def report(cs, probs, clusters, daily):
    by = {c["sha"]: c for c in cs}
    subj = lambda s: by[s]["msg"].splitlines()[0]
    lines = []
    for s, ps in probs.items():
        who = f" [{session(by[s]['files'])}]" if daily else ""
        lines.append(f"  {s[:7]} {subj(s)}{who}: {'; '.join(ps)}")
    for g in clusters:
        who = f" [{session(set().union(*(by[s]['files'] for s in g)))}]" if daily else ""
        lines.append(f"  follow-ups{who}: " + ", ".join(f"{s[:7]} {subj(s)}" for s in g))
        if not daily:
            lines.append(f"    squash: git reset --soft {g[0][:7]}^ && git commit   (only if nothing else is in between)")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--range"); ap.add_argument("--since")
    a = ap.parse_args(argv)
    if not (a.range or a.since):
        print(__doc__); return 0
    cs = commits(a.range, a.since)
    probs, clusters = review(cs)
    lines = report(cs, probs, clusters, daily=bool(a.since))
    if lines:
        head = "commit review" if a.since else "pre-push WARNING: commits below the bar (docs/COMMIT_GUIDELINES.md)"
        print(head + f" ({len(cs)} commits):", *lines, sep="\n", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
