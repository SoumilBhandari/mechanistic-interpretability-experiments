#!/usr/bin/env python3
"""Automated mutation check (ROOTCAUSE fix X1: a test suite is trusted only after it is seen to fail).
Replaces the hand-run BUILDER_BRIEF mutation check. For each decision-relevant line of TARGET (comparisons,
thresholds, signs, boolean gates), applies ONE mutation in a temp copy of the repo file, runs TEST_CMD, restores.
A mutant the tests do not kill is a SURVIVOR: the line can be wrong and the tests still pass.
Usage: mutate.py src/foo.py -- python3 -m pytest -q tests/test_foo.py   [--lines 10-200] [--max 60]
       mutate.py src/foo.py --auto-tests [--py python3]   runs EVERY tests/*.py that imports the target module (default
       scope since 2026-12-23: one named test file left 2 real and 3 false survivors in f1_stage0_run.py).
Exit 0 if no survivor; 1 otherwise. The target is restored byte-for-byte even on Ctrl-C (atomic rename).
Never point it at a frozen (sha-pinned) file in a checkout a job is running from: it rewrites the file temporarily.
"""
import argparse, io, os, re, shutil, subprocess, sys, tempfile, tokenize
SWAPS = [(r"<=", ">"), (r">=", "<"), (r"(?<![<>=!])<(?![<=])", ">="), (r"(?<![<>=!-])>(?![>=])", "<="),
         (r"==", "!="), (r"!=", "=="), (r"\band\b", "or"), (r"\bor\b", "and"), (r"\bTrue\b", "False"),
         (r"\bFalse\b", "True"), (r"(?<![\w.])(\d+\.\d+)", lambda m: repr(float(m.group(1)) * 1.5)),
         (r"\s-\s", " + "), (r"\s\+\s", " - ")]


def dead_spans(text):
    """(row, col_start, col_end) of strings, f-strings and comments: never mutated (noise, not decisions)."""
    spans = {}
    try:
        for t in tokenize.generate_tokens(io.StringIO(text).readline):
            if t.type in (tokenize.STRING, tokenize.COMMENT) or t.type == getattr(tokenize, "FSTRING_START", -1) \
                    or t.type == getattr(tokenize, "FSTRING_MIDDLE", -1) or t.type == getattr(tokenize, "FSTRING_END", -1):
                for r in range(t.start[0], t.end[0] + 1):
                    a = t.start[1] if r == t.start[0] else 0
                    b = t.end[1] if r == t.end[0] else 10 ** 6
                    spans.setdefault(r, []).append((a, b))
    except (tokenize.TokenError, SyntaxError):
        pass
    return spans


def mutants(line, dead=()):
    if line.lstrip().startswith(("#", "import", "from", "def ", "class ", "print(", "@")) or '"""' in line:
        return
    for pat, rep in SWAPS:
        for m in re.finditer(pat, line):
            if any(a <= m.start() < b for a, b in dead):
                continue
            if re.search(r"\b(?:flush|verbose|exist_ok|check|capture_output|text)=\s*$", line[:m.start()]):
                continue
            new = line[:m.start()] + (rep(m) if callable(rep) else rep) + line[m.end():]
            if new != line:
                yield new
            break  # first live match of each operator


def covering_tests(target, tests_dir=None):
    """Every test file that imports the target's module, directly or through another test module (transitive:
    test_f1_runner_decisions.py reaches f1_stage0_run only via `import test_f1_stage0_runner`)."""
    files = {}
    own = os.path.join(os.path.dirname(target), "tests")             # a tool's own tests sit beside it
    dirs = [tests_dir] if tests_dir else ["tests"] + ([own] if os.path.isdir(own) else [])
    for d, _, fs in (w for t in dirs for w in os.walk(t)):
        for f in fs:
            if f.endswith(".py"):
                files[os.path.join(d, f)] = open(os.path.join(d, f), encoding="utf-8", errors="replace").read()
    # an import statement, or a module loaded by name/path (import_module("m"), "path/m.py"); a bare word in a
    # string ("replay" as a mode name) is NOT an import
    imp = lambda m: re.compile(rf"^\s*(?:import|from)\s+(?:[\w.]+\.)?{re.escape(m)}\b"
                               rf"|import_module\(\s*[\"'](?:[\w.]+\.)?{re.escape(m)}[\"']"
                               rf"|[\"'/]{re.escape(m)}\.py[\"']", re.M)
    mods, hit = {os.path.splitext(os.path.basename(target))[0]}, set()
    while True:
        new = {p for p, t in files.items() if p not in hit and any(imp(m).search(t) for m in mods)}
        if not new:
            break
        hit |= new
        mods |= {os.path.splitext(os.path.basename(p))[0] for p in new}
    return sorted(p for p in hit if os.path.basename(p).startswith("test"))


def restore(backup, target):
    """Put the original back by hard link + rename: needs no free data blocks."""
    tmp = target + ".mut_rst"
    if os.path.lexists(tmp): os.remove(tmp)
    os.link(backup, tmp); os.replace(tmp, target)


def main():
    argv = sys.argv[1:]
    i = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("target"); ap.add_argument("--lines", default=""); ap.add_argument("--max", type=int, default=60)
    ap.add_argument("--auto-tests", action="store_true"); ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--min-free-gb", type=float, default=5.0)
    a = ap.parse_args(argv[:i]); cmd = argv[i + 1:]
    if a.auto_tests:
        tests = covering_tests(a.target)
        if not tests: sys.exit(f"no tests/*.py imports {a.target}")
        print("tests:", " ".join(tests)); cmd = [a.py, "-m", "pytest", "-q", "-x", *tests]
    if not cmd: sys.exit(__doc__)
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(a.target))).free / 2**30
    if free < a.min_free_gb:
        sys.exit(f"only {free:.1f} GB free (< {a.min_free_gb}): free space first; do not copy the repo to mutate")
    text = open(a.target).read(); src = text.split("\n"); dead = dead_spans(text)
    lo, hi = (map(int, a.lines.split("-")) if a.lines else (1, len(src)))
    backup = tempfile.mktemp(dir=os.path.dirname(os.path.abspath(a.target)), prefix=".mut_orig_")
    shutil.copy2(a.target, backup)
    if subprocess.run(cmd, capture_output=True).returncode != 0:
        os.remove(backup); sys.exit("tests fail on the unmutated code: fix first")
    killed = surv = 0
    try:
        for n in range(lo - 1, min(hi, len(src))):
            for new in mutants(src[n], dead.get(n + 1, [])):
                if killed + surv >= a.max: break
                tmp = a.target + ".mut_tmp"
                open(tmp, "w").write("\n".join(src[:n] + [new] + src[n + 1:])); os.replace(tmp, a.target)
                r = subprocess.run(cmd, capture_output=True, timeout=600)
                restore(backup, a.target)
                if r.returncode == 0:
                    surv += 1; print(f"SURVIVOR {a.target}:{n + 1}: {src[n].strip()}  ->  {new.strip()}")
                else:
                    killed += 1
    finally:
        os.replace(backup, a.target)
    print(f"killed {killed} / {killed + surv}")
    sys.exit(1 if surv else 0)


if __name__ == "__main__":
    main()
