#!/usr/bin/env python3
"""Fail-open pipelines in shell code (ROOTCAUSE.md class C2, "a check that cannot fail").

A pipeline's exit status is its LAST command's unless pipefail is on, so `check | tail` passes a failing check.
pipefail is NOT inherited by `bash -c '...'` / `sh -c` children or by a script run as `bash file`.

Flags, per file:
  F1  a script (shebang bash/sh, or .sh/.slurm) that never turns pipefail on;
  F2  a `bash -c` / `sh -c` string that contains a pipe and does not set pipefail inside the string;
  F3  `$(... | tail|head|grep -q ...)` whose status is used (`if`, `&&`, `||`, `chk`) in a file without pipefail.
Exit 1 if any finding, 0 if none. Stdout: path:line code text.
Usage: shell_lint.py [paths...]   (default: cloud/delta scripts/ ; never descends into papers/ or data/paper_c/)
"""
import os, re, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SKIP = ("papers", "paper_c", ".git", "__pycache__")
PIPEFAIL = re.compile(r"set\s+-[a-z]*o\s*pipefail|set\s+-o\s+pipefail|-o\s+pipefail")
BASHC = re.compile(r"""\b(?:bash|sh)\s+-c\s+(['"])(.*?)(?<!\\)\1""", re.S)
PIPE = re.compile(r"(?<![|])\|(?![|])")
SUBST_USED = re.compile(r"(?:\bif\b|&&|\|\||\bchk\b)[^\n]*\$\([^)]*(?<![|])\|(?![|])\s*(?:tail|head|grep|sed|awk|tr)\b")


def is_shell(path, text):
    if path.endswith((".sh", ".slurm", ".bash")):
        return True
    first = text.split("\n", 1)[0]
    return first.startswith("#!") and re.search(r"\b(ba)?sh\b", first) is not None


def lint_text(path, text):
    out = []
    has_pf = PIPEFAIL.search(text) is not None
    if not has_pf and PIPE.search(re.sub(r"#.*", "", text)):
        out.append((1, "F1", "script uses pipes but never sets -o pipefail"))
    for m in BASHC.finditer(text):
        body = re.sub(r"\bcase\b.*?\besac\b", " ", m.group(2), flags=re.S)
        if PIPE.search(body) and not PIPEFAIL.search(body):
            line = text.count("\n", 0, m.start()) + 1
            out.append((line, "F2", "bash -c string pipes without its own pipefail: " + body.strip()[:90]))
    if not has_pf:
        for i, ln in enumerate(text.splitlines(), 1):
            if not ln.lstrip().startswith("#") and SUBST_USED.search(ln):
                out.append((i, "F3", ln.strip()[:110]))
    return out


def walk(paths):
    for p in paths:
        if os.path.isfile(p):
            yield p
            continue
        for d, dirs, files in os.walk(p):
            dirs[:] = [x for x in dirs if x not in SKIP]
            for f in files:
                yield os.path.join(d, f)


def main(argv):
    paths = argv or [os.path.join(ROOT, "cloud", "delta"), os.path.join(ROOT, "scripts")]
    n = 0
    for p in walk(paths):
        try:
            text = open(p, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        if not is_shell(p, text):
            continue
        for line, code, msg in lint_text(p, text):
            print(f"{os.path.relpath(p, ROOT)}:{line} {code} {msg}")
            n += 1
    return 1 if n else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
