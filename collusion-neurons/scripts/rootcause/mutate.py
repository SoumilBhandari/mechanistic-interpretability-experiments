#!/usr/bin/env python3
"""Automated mutation check (ROOTCAUSE fix X1: a test suite is trusted only after it is seen to fail).
Replaces the hand-run BUILDER_BRIEF mutation check. For each decision-relevant line of TARGET (comparisons,
thresholds, signs, boolean gates), applies ONE mutation in a temp copy of the repo file, runs TEST_CMD, restores.
A mutant the tests do not kill is a SURVIVOR: the line can be wrong and the tests still pass.
Usage: mutate.py src/foo.py -- python3 -m pytest -q tests/test_foo.py   [--lines 10-200] [--max 60]
       mutate.py src/foo.py --auto-tests [--py python3]   runs EVERY tests/*.py that imports the target module (default
       scope since 2026-12-23: one named test file left 2 real and 3 false survivors in f1_stage0_run.py).
Exit 0 if no survivor; 1 otherwise. The target is restored byte-for-byte even on Ctrl-C (atomic rename).
Without --sandbox it rewrites the file in place for a moment: in a shared checkout (other sessions, the runner) use\n--sandbox. Each test run gets its own TMPDIR, deleted afterwards; free space is checked before every mutant.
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


LINK_OVER = 1 << 20   # sandbox: tracked files above 1 MB are symlinked, not copied


def free_gb(path):
    return shutil.disk_usage(path).free / 2**30


def run_tests(cmd, cwd, base, timeout=600):
    """Run cmd with its own TMPDIR under base; delete it afterwards whatever the tests left there."""
    t = tempfile.mkdtemp(prefix="mut_run_", dir=base)
    env = dict(os.environ, TMPDIR=t, TEMP=t, TMP=t)
    try:
        return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, timeout=timeout)
    finally:
        shutil.rmtree(t, ignore_errors=True)


def git_root(path):
    r = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(path)), "rev-parse", "--show-toplevel"],
                       capture_output=True, text=True)
    if r.returncode != 0: sys.exit("--sandbox needs the target inside a git checkout")
    return r.stdout.strip()


def build_sandbox(root, dest, links=(), extra=()):
    """Tracked files of root copied into dest (large ones symlinked); each `links` dir (abs path) symlinked whole;
    each `extra` path (untracked files the tests need) copied. Returns dest."""
    links = [os.path.abspath(l) for l in links if os.path.exists(l)]
    under = lambda p: any(p == l or p.startswith(l + os.sep) for l in links)
    files = subprocess.run(["git", "-C", root, "ls-files", "-z"], capture_output=True).stdout.decode().split("\0")
    for rel in filter(None, files):
        src = os.path.join(root, rel)
        if under(src) or not os.path.isfile(src): continue
        dst = os.path.join(dest, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.getsize(src) > LINK_OVER: os.symlink(src, dst)
        else: shutil.copy2(src, dst)
    for l in links:
        dst = os.path.join(dest, os.path.relpath(l, root)); os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.lexists(dst): os.symlink(l, dst)
    for e in extra:
        src = os.path.abspath(e); dst = os.path.join(dest, os.path.relpath(src, root))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.lexists(dst): os.remove(dst) if not os.path.isdir(dst) or os.path.islink(dst) else shutil.rmtree(dst)
        (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, dst)
    return dest


def main():
    argv = sys.argv[1:]
    i = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("target"); ap.add_argument("--lines", default=""); ap.add_argument("--max", type=int, default=60)
    ap.add_argument("--auto-tests", action="store_true"); ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--min-free-gb", type=float, default=5.0)
    ap.add_argument("--timeout", type=float, default=600, help="seconds per test run; a hang counts as killed")
    ap.add_argument("--sandbox", action="store_true",
                    help="mutate a lean copy (tracked files; large files and --link dirs symlinked), not the checkout")
    ap.add_argument("--link", action="append", default=None, help="dir to symlink into the sandbox (default: data)")
    ap.add_argument("--include", action="append", default=[], help="untracked file/dir to copy into the sandbox")
    a = ap.parse_args(argv[:i]); cmd = argv[i + 1:]
    if a.auto_tests:
        tests = covering_tests(a.target)
        if not tests: sys.exit(f"no tests/*.py imports {a.target}")
        print("tests:", " ".join(tests)); cmd = [a.py, "-m", "pytest", "-q", "-x", *tests]
    if not cmd: sys.exit(__doc__)
    if free_gb(os.path.dirname(os.path.abspath(a.target))) < a.min_free_gb:
        sys.exit(f"only {free_gb(os.path.dirname(os.path.abspath(a.target))):.1f} GB free (< {a.min_free_gb}): "
                 "free space first; do not copy the repo to mutate (use --sandbox)")
    base = tempfile.mkdtemp(prefix="mutate_")
    cwd, target = os.getcwd(), os.path.abspath(a.target)
    try:
        if a.sandbox:
            root = git_root(target)
            links = a.link if a.link is not None else ["data"]
            extra = [target] + a.include + [t for t in (cmd if a.auto_tests else []) if t.endswith(".py")]
            sb = build_sandbox(root, os.path.join(base, "sb"), links, extra)
            mp = lambda p: os.path.join(sb, os.path.relpath(os.path.abspath(p), root))
            inside = lambda p: os.path.abspath(p) == root or os.path.abspath(p).startswith(root + os.sep)
            cwd = mp(cwd) if inside(cwd) else cwd
            cmd = [mp(c) if os.path.isabs(c) and inside(c) else c for c in cmd]
            target = mp(target); print("sandbox:", sb)
        killed, surv = mutate_loop(a, cmd, cwd, target, base)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    print(f"killed {killed} / {killed + surv}")
    sys.exit(1 if surv else 0)


def mutate_loop(a, cmd, cwd, target, base):
    text = open(target).read(); src = text.split("\n"); dead = dead_spans(text)
    lo, hi = (map(int, a.lines.split("-")) if a.lines else (1, len(src)))
    backup = tempfile.mktemp(dir=os.path.dirname(target), prefix=".mut_orig_")
    shutil.copy2(target, backup)
    r0 = run_tests(cmd, cwd, base)
    if r0.returncode != 0:
        os.remove(backup)
        tail = (r0.stdout + r0.stderr).decode(errors="replace").strip().splitlines()[-15:]
        hint = ("\n(in --sandbox: there is no git history, and untracked files need --include)"
                if a.sandbox else "")
        sys.exit("tests fail on the unmutated code: fix first" + hint + "\n" + "\n".join(tail))
    killed = surv = 0
    try:
        for n in range(lo - 1, min(hi, len(src))):
            for new in mutants(src[n], dead.get(n + 1, [])):
                if killed + surv >= a.max: break
                if free_gb(base) < a.min_free_gb:
                    sys.exit(f"stopped: free space fell below {a.min_free_gb} GB after {killed + surv} mutants")
                tmp = target + ".mut_tmp"
                open(tmp, "w").write("\n".join(src[:n] + [new] + src[n + 1:])); os.replace(tmp, target)
                try:
                    rc = run_tests(cmd, cwd, base, a.timeout).returncode
                except subprocess.TimeoutExpired:
                    rc = "timeout"          # a hang is a detected mutant, not a crash of the tool
                restore(backup, target)
                if rc == 0:
                    surv += 1; print(f"SURVIVOR {a.target}:{n + 1}: {src[n].strip()}  ->  {new.strip()}")
                else:
                    killed += 1
    finally:
        # after restore() backup and target are hard links to one file, where rename is a no-op: remove instead
        if os.path.exists(target) and os.path.samefile(backup, target): os.remove(backup)
        else: os.replace(backup, target)
    return killed, surv

if __name__ == "__main__":
    main()
