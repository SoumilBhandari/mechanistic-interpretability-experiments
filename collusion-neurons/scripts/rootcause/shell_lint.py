#!/usr/bin/env python3
"""Fail-open pipelines in shell code (ROOTCAUSE.md class C2, "a check that cannot fail").

A pipeline's exit status is its LAST command's unless pipefail is on, so `check | tail` passes a failing check.
pipefail is NOT inherited by `bash -c '...'` / `sh -c` children or by a script run as `bash file`.

Flags, per file:
  F1  a script (shebang bash/sh, or .sh/.slurm) that never turns pipefail on;
  F2  a `bash -c` / `sh -c` string that contains a pipe and does not set pipefail inside the string;
  F3  `$(... | tail|head|grep -q ...)` whose status is used (`if`, `&&`, `||`, `chk`) in a file without pipefail.
  F4  the OPPOSITE trap, with pipefail ON: an early-exit reader (`| grep -q`, `| head`) in a condition. The reader exits on
      the first match, the writer gets SIGPIPE, the pipeline returns 141, and `if` reads a MATCH as "no match" once the
      output exceeds the pipe buffer (main's feed 41: sync_main's private-path guard could never refuse). Capture first:
      `L=$(cmd); grep -q pat <<< "$L"`.
  F5  a wait loop on `pgrep -f PATTERN` where PATTERN is in a waiting process's command line. -f matches full command
      lines. macOS pgrep leaves out itself and its own ancestors, so one such loop ends; but two waiters on one
      pattern match each other and neither ever ends (main's agent left eleven such shells on the Mac, running up to
      23 h). A one-liner (`bash -c '...'`, an agent's shell command) carries the loop text, and a script carries its own
      path, so: in a file F5 fires for a loop inside a `bash -c` string, or one whose pattern matches the script's own
      name; other file loops are safe (`bash x.sh` does not show the loop). `--cmd STRING` lints one command line.
      Wait on a pid (`while kill -0 "$pid"`) or on an output file instead.
Exit 1 if any finding, 0 if none. Stdout: path:line code text.
Usage: shell_lint.py [paths...] | --cmd COMMAND   (default: cloud/delta scripts/ ; never descends into papers/ or data/paper_c/)
"""
import os, re, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SKIP = ("papers", "paper_c", ".git", "__pycache__")
PIPEFAIL = re.compile(r"set\s+-[a-z]*o\s*pipefail|set\s+-o\s+pipefail|-o\s+pipefail")
BASHC = re.compile(r"""\b(?:bash|sh)\s+-c\s+(['"])(.*?)(?<!\\)\1""", re.S)
PIPE = re.compile(r"(?<![|])\|(?![|])")
EARLY_EXIT_COND = re.compile(r"(?:^\s*(?:if|elif|while|until)\b|&&|\|\|)[^\n#]*?(?<![|])\|(?![|])\s*(?:grep\s+(?:-[A-Za-z]*q[A-Za-z]*|--quiet|--silent)\b|head\b)")
PGREP_WAIT = re.compile(r"(?:^\s*|[;&|({]\s*|\bdo\s+)(?:while|until)\b[^\n#]*?\bpgrep\s+(?:-\w+\s+)*-[A-Za-z]*f[A-Za-z]*\s+"
                        r"(?:\"([^\"]*)\"|'([^']*)'|(\S+))")


def pgrep_waits(text):
    """(line, pattern) for each while/until loop on pgrep -f."""
    out = []
    for i, ln in enumerate(text.splitlines(), 1):
        if ln.lstrip().startswith("#"):
            continue
        for m in PGREP_WAIT.finditer(ln):
            out.append((i, next(g for g in m.groups() if g is not None), ln.strip()))
    return out


def _self_matches(pat, name):
    try:
        return re.search(pat, name) is not None
    except re.error:
        return pat in name


def lint_cmd(cmd):
    """One command line (an agent's shell command): every pgrep -f wait loop sees its own text."""
    return [(i, "F5", "wait loop on pgrep -f: a second waiter on this pattern matches it and neither ends: " + t[:90])
            for i, _, t in pgrep_waits(cmd)]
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
    if has_pf:
        for i, ln in enumerate(text.splitlines(), 1):
            if not ln.lstrip().startswith("#") and EARLY_EXIT_COND.search(ln):
                out.append((i, "F4", "early-exit reader in a condition under pipefail (141 = no match): " + ln.strip()[:90]))
    for m in BASHC.finditer(text):
        base = text.count("\n", 0, m.start())
        out += [(base + i, c, msg) for i, c, msg in lint_cmd(m.group(2))]
    name = os.path.basename(path)
    for i, pat, t in pgrep_waits(text):
        if _self_matches(pat, name) and not any(x[0] == i and x[1] == "F5" for x in out):
            out.append((i, "F5", f"wait loop on pgrep -f matches this script's own name ({name}); a second copy never ends: " + t[:70]))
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
    if argv[:1] == ["--cmd"]:
        res = lint_cmd(" ".join(argv[1:]))
        for line, code, msg in res:
            print(f"cmd:{line} {code} {msg}")
        return 1 if res else 0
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
