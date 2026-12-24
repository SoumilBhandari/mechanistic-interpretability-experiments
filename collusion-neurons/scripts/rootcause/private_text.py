#!/usr/bin/env python3
"""Private TEXT in public files (ROOTCAUSE C11; main's feed 42). private_paths.py stops private FILES; this stops private
REFERENCES arriving in public files through relayed text (a ruling quoted into a design doc, a commit message pasted).

Scans only lines ADDED in the staged diff of public files (not under papers/ or data/paper_c/private/), so legacy rule text
such as "never open papers/ledger_test" does not block. Per added line:
  BLOCK  papers@<hex>                 a commit of the private papers repo
  BLOCK  papers/<name>.<ext>          a specific private file (e.g. a plan or a draft)
  BLOCK  a term from the private label list (one per line, '#' comments). The list lives in a PRIVATE file, by default
         LABELS.txt in the private papers folder (never tracked), or $ROOTCAUSE_PRIVATE_LABELS. A hit is reported as "private label #n", never
         echoed, so the hook's own output cannot leak it. With no list, label checks are skipped (said once).
  WARN   papers/<dir>                 a private directory named in public text (rule text is usually fine)
Generic paper names ("Paper X": a list term of the form Paper + one letter or digit) are EXEMPT in the append-only logs
(queue/events.jsonl, results/manifest.jsonl, results/quality_log.md), per the advisor's label-sweep ruling: those lines
quote pinned history. Titles, venue/submission plans, private-repo commits and private paths still block there.
Runs on every commit, results/queue-only ones included (it sits before the hook's runner-style skip).
Files under scripts/rootcause/tests/ are exempt (planted fixtures). Exit 1 if any BLOCK.
Usage: private_text.py --staged | FILE...
"""
import argparse, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PRIVATE = ("papers/", "data/paper_c/private/")
EXEMPT = ("scripts/rootcause/tests/",)
APPEND_ONLY = ("queue/events.jsonl", "results/manifest.jsonl", "results/quality_log.md")
GENERIC = re.compile(r"paper\s+[a-z0-9]", re.I)
SHA = re.compile(r"\bpapers@[0-9a-f]{6,40}\b")
FILE = re.compile(r"(?<![\w/])papers/(?:[\w.-]+/)*[\w-]+\.[A-Za-z0-9]{1,6}\b")
DIR = re.compile(r"(?<![\w/])papers/[\w-]+/?(?![\w.])")


def norm(p):
    return p[len("collusion-neurons/"):] if p.startswith("collusion-neurons/") else p


def load_labels(path):
    if not path or not os.path.isfile(path):
        return None
    out = []
    for ln in open(path, encoding="utf-8"):
        t = ln.split("#", 1)[0].strip()
        if t:
            out.append((re.compile(r"(?<!\w)" + re.escape(t) + r"(?!\w)", re.I), bool(GENERIC.fullmatch(t))))
    return out


def scan(fname, lines, labels):
    out = []
    for no, ln in lines:
        for m in SHA.finditer(ln):
            out.append(("BLOCK", fname, no, f"private repo commit {m.group(0)}"))
        for m in FILE.finditer(ln):
            out.append(("BLOCK", fname, no, f"private file path {m.group(0)}"))
        if not FILE.search(ln):
            for m in DIR.finditer(ln):
                out.append(("WARN", fname, no, f"private directory named: {m.group(0)}"))
        for k, (rx, generic) in enumerate(labels or [], 1):
            if generic and fname in APPEND_ONLY:
                continue
            if rx.search(ln):
                out.append(("BLOCK", fname, no, f"private label #{k} (from the private list; not shown)"))
    return out


def staged_added():
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip()
    diff = subprocess.run(["git", "-C", top, "diff", "--cached", "-U0", "--diff-filter=ACMR"], capture_output=True,
                          text=True, check=True).stdout
    files, cur, no = {}, None, 0
    for ln in diff.splitlines():
        if ln.startswith("+++ "):
            cur = ln[6:] if ln.startswith("+++ b/") else None
            continue
        m = re.match(r"@@ -\S+ \+(\d+)", ln)
        if m:
            no = int(m.group(1)); continue
        if cur and ln.startswith("+") and not ln.startswith("+++"):
            files.setdefault(cur, []).append((no, ln[1:])); no += 1
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--staged", action="store_true"); ap.add_argument("files", nargs="*")
    ap.add_argument("--labels", default=os.environ.get("ROOTCAUSE_PRIVATE_LABELS", os.path.join(ROOT, "papers", "LABELS.txt")))
    a = ap.parse_args(argv)
    labels = load_labels(a.labels)
    if a.staged:
        src = staged_added()
    else:
        src = {}
        for f in a.files:
            try:
                src[f] = list(enumerate(open(f, encoding="utf-8").read().splitlines(), 1))
            except (UnicodeDecodeError, IsADirectoryError, FileNotFoundError):
                continue                                   # binary or missing: no text to leak through

    res = []
    for f, lines in src.items():
        r = norm(f)
        if r.startswith(PRIVATE) or r.startswith(EXEMPT):
            continue
        res += scan(r, lines, labels)
    for lvl, f, no, msg in res:
        print(f"{lvl} {f}:{no} {msg}")
    if labels is None and res is not None:
        print("note: no private label list found; label checks skipped", file=sys.stderr)
    return 1 if any(r[0] == "BLOCK" for r in res) else 0


if __name__ == "__main__":
    sys.exit(main())
