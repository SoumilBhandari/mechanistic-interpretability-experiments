#!/usr/bin/env python3
"""Claim lint (ROOTCAUSE.md class C3, "claim words exceed the test"). Mechanical, so it runs where the claim is written.

Flags in the given text (a file, a git diff's added lines, or stdin, e.g. a ruling before it is sent):
  W  a categorical word (necessary, sufficient, causes, comparable, robust, generic, clean, any/every/all/only ...)
     on a line that does not also carry a licence: a registry row id `[row: <id>]` or `(licensed: <test>)`;
  N  a result number (a signed decimal or a [lo, hi] interval) on a line with no registry id or UNREGISTERED tag;
  A  "vs" / "than random" / "close to" with two numbers but no arm names written as `a − b` / `a - b`.
Exit 1 if anything flagged. --added REV: lint only lines added since git REV in the given files.
"""
import argparse, re, subprocess, sys

WORDS = r"necessary|sufficient|causes?|caused by|comparable|robust(?:ly)?|generic|clean|confirms?|generali[sz]es?|" \
        r"replicates?|represents?|the one|no effect"
QUANT = r"any|every|each|all|only|most|zero"   # flagged only on a line that also carries a result number (replay: 12-23)
CAT = re.compile(rf"\b(?:{WORDS})\b", re.I)
CATQ = re.compile(rf"\b(?:{QUANT})\b", re.I)
LICENCE = re.compile(r"\[row:\s*[\w.-]+\]|\(licensed:|UNREGISTERED|PROVISIONAL \(", re.I)
NUM = re.compile(r"(?<![\w.])[+−-]\d+\.\d+|\[\s*[+−-]?\d+\.?\d*\s*,\s*[+−-]?\d+\.?\d*\s*\]")
ROWID = re.compile(r"\[row:\s*[\w.-]+\]|UNREGISTERED|\b[a-z0-9]+(?:-[a-z0-9]+){2,}\b")
COMPARE = re.compile(r"\bvs\.?\b|than random|close to", re.I)
ARMS = re.compile(r"\w\s*[−-]\s*\w+\b.*[−-]?\d")
SKIP_LINE = re.compile(r"^\s*(?:#|```|\|\s*-)")  # headings, fences, table rules


def lint_lines(lines):
    out = []
    for no, ln in lines:
        if SKIP_LINE.match(ln) or not ln.strip():
            continue
        lic = LICENCE.search(ln)
        nums = NUM.findall(ln)
        if nums and not ROWID.search(ln):
            out.append((no, "N", f"number without registry id: {nums[0]}"))
        hits = list(CAT.finditer(ln)) + (list(CATQ.finditer(ln)) if nums else [])
        for m in hits:
            if not lic:
                out.append((no, "W", f"'{m.group(0)}' without licence"))
        if COMPARE.search(ln) and len(re.findall(r"\d+\.\d+", ln)) >= 2 and not re.search(r"\w+\s*[−-]\s*\w+\s*[+−-]?\d", ln):
            out.append((no, "A", "comparison of two numbers with no arms named (a − b)"))
    return out


def added_lines(rev, path):
    diff = subprocess.run(["git", "diff", "-U0", rev, "--", path], capture_output=True, text=True, check=True).stdout
    no, res = 0, []
    for ln in diff.splitlines():
        m = re.match(r"@@ -\S+ \+(\d+)", ln)
        if m:
            no = int(m.group(1)); continue
        if ln.startswith("+") and not ln.startswith("+++"):
            res.append((no, ln[1:])); no += 1
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--added", metavar="REV")
    ap.add_argument("--only", default="WNA", help="codes to report (default WNA)")
    a = ap.parse_args(argv)
    n = 0
    sources = a.files or ["-"]
    for f in sources:
        if any(s in f for s in ("papers/", "paper_c")):
            continue
        if f == "-":
            lines = list(enumerate(sys.stdin.read().splitlines(), 1))
        elif a.added:
            lines = added_lines(a.added, f)
        else:
            lines = list(enumerate(open(f, encoding="utf-8").read().splitlines(), 1))
        for no, code, msg in lint_lines(lines):
            if code in a.only:
                print(f"{f}:{no} {code} {msg}"); n += 1
    return 1 if n else 0


if __name__ == "__main__":
    sys.exit(main())
