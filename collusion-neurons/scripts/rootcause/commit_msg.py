#!/usr/bin/env python3
"""Commit-message check (ROOTCAUSE C11 + commit style). The pre-commit hook scans staged FILES; the message itself went
unchecked, so subjects naming private labels reached public history. This runs as the commit-msg hook.

BLOCK (exit 1):
  - anything private_text.py blocks (private-repo commits, private file paths, private label terms, reported by number)
  - a subject over 60 characters
  - a "prefix:" tag on the subject (feat:, rootcause:, fix(x):, ...)
  - gate / review codes (G3, QR2, X4, C11, F1, K7, ...): uppercase letters fused to digits
  - commit ids (hex tokens of 7-40 chars with a digit and a letter), except git's own "This reverts commit" line
Git comment lines ('#') and trailer lines (Co-Authored-By:, Signed-off-by:) are ignored. Merge/fixup/squash subjects
skip the style rules (git writes them) but still get the private-text check.
Usage: commit_msg.py MSGFILE
"""
import os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import private_text  # noqa: E402

MAX = 60
PREFIX = re.compile(r"^[\w./-]+(\([^)]*\))?!?:\s")
CODE = re.compile(r"(?<![\w-])[A-Z]{1,3}\d+[a-z]?(?![\w-])")
HEX = re.compile(r"(?<![\w/@])(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}(?![\w])")
TRAILER = re.compile(r"^[A-Z][\w-]+: .+")
GITWRITTEN = re.compile(r"^(Merge |Revert \"|fixup! |squash! |amend! )")


def check(text, labels):
    lines = [ln for ln in text.splitlines() if not ln.startswith("#")]
    while lines and not lines[0].strip():
        lines.pop(0)
    out = [(lvl, no, msg) for lvl, _, no, msg in private_text.scan("COMMIT_MSG", list(enumerate(lines, 1)), labels)]
    if not lines:
        return out
    subj = lines[0]
    if GITWRITTEN.match(subj):
        return out
    if len(subj) > MAX:
        out.append(("BLOCK", 1, f"subject is {len(subj)} characters (max {MAX})"))
    if PREFIX.match(subj):
        out.append(("BLOCK", 1, "subject starts with a 'prefix:' tag; write a plain imperative subject"))
    for no, ln in enumerate(lines, 1):
        if no > 1 and TRAILER.match(ln):
            continue
        for m in CODE.finditer(ln):
            out.append(("BLOCK", no, f"gate/review code {m.group(0)}; say what changed in plain words"))
        if not ln.startswith("This reverts commit"):
            for m in HEX.finditer(ln):
                out.append(("BLOCK", no, f"commit id {m.group(0)}; leave ids out of messages"))
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__); return 2
    text = open(argv[0], encoding="utf-8").read()
    labels = private_text.load_labels(os.environ.get("ROOTCAUSE_PRIVATE_LABELS",
                                                     os.path.join(private_text.ROOT, "papers", "LABELS.txt")))
    res = check(text, labels)
    for lvl, no, msg in res:
        print(f"commit-msg {lvl} line {no}: {msg}", file=sys.stderr)
    if any(r[0] == "BLOCK" for r in res):
        print("commit-msg: message rejected (message kept in .git/COMMIT_EDITMSG)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
