#!/usr/bin/env python3
"""Print the first READY item of queue/BACKLOG.md (INEFFICIENCIES E8). Read-only: it never moves or edits a spec;
releasing a held spec into queue/pending/ is main's decision.

An item is READY only if ALL of: its row says READY (that is main's statement that G3 passed; not checked here); the
spec is in queue/held/; every dep is in queue/done/; no unfilled __PLACEHOLDER__ is left; it has at least one sha pin and
every pin matches the current file; its git gates (committed and clean / last changed by commit) hold.

runner.py has no pin check of its own: the pins are shell lines inside the spec's cmd,
`echo "<sha256>  <path>" | shasum -a 256 -c` (the sha is a literal or a VAR='<sha>' of the same cmd). This reads those
lines and hashes with runner.sha256. A shasum check it cannot parse makes the item BLOCKED. Other preconditions inside
cmd (test -f, grep, python -c checks, "output already exists") are NOT evaluated.

Usage: backlog_check.py [--all] [--root DIR]
  default: print the first READY spec name (exit 0), or "none READY" (exit 1); any error exits 2.
  --all:   one line per listed spec: name, row status, the result of the checks.
"""
import argparse, json, os, re, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runner

ROW = re.compile(r"^\|\s*\d+\s*\|\s*([A-Za-z0-9_.-]+?)(?:\.json)?\s*\|\s*(READY|BLOCKED)\b")
PIN = re.compile(r"""echo\s+(["'])(\$\{?\w+\}?|[0-9a-f]{64})\s+(\S+?)\1\s*\|\s*shasum\s+-a\s+256\s+-c""")
PLACEHOLDER = re.compile(r"__[A-Z0-9][A-Z0-9_]*__")
TRACKED = re.compile(r"git ls-files --error-unmatch (\S+) >/dev/null && git diff --quiet HEAD -- (\S+)")
LASTLOG = re.compile(r'test "\$\(git log -1 --format=%H -- (\S+)\)" = ([0-9a-f]{40})')


def rows(text):
    """[(name, status)] in file order = rank order."""
    return [m.groups() for m in map(ROW.match, text.splitlines()) if m]


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def check(root, name):
    """-> list of reasons; empty means all checks pass."""
    spec = os.path.join(root, "queue", "held", name + ".json")
    if not os.path.isfile(spec):
        return ["not in queue/held"]
    try:
        with open(spec) as f:
            j = json.load(f)
        cmd = j["cmd"]
    except (ValueError, KeyError) as e:
        return [f"bad spec: {e}"]
    bad = []
    waiting = [d for d in j.get("deps", []) if not os.path.isfile(os.path.join(root, "queue", "done", d + ".json"))]
    if waiting:
        bad.append("deps not done: " + ",".join(waiting))
    holes = sorted(set(PLACEHOLDER.findall(cmd)))
    if holes:
        bad.append("unfilled pins: " + ",".join(holes))
    pins = PIN.findall(cmd)
    if not pins:
        bad.append("no sha pins to verify")
    if len(pins) != len(re.findall(r"shasum\s+-a\s+256\s+-c", cmd)):
        bad.append("a shasum check could not be parsed")
    wrong = []
    for _, sha, path in pins:
        if sha.startswith("$"):
            var = sha.strip("${}")
            m = re.search(r"\b%s='([^']*)'" % re.escape(var), cmd)
            sha = m.group(1) if m else ""
            if PLACEHOLDER.fullmatch(sha):
                continue   # already listed as unfilled
        p = os.path.join(root, path)
        if not os.path.isfile(p):
            wrong.append(path + " (missing)")
        elif runner.sha256(p) != sha:
            wrong.append(path)
    if wrong:
        bad.append("pin mismatch: " + ", ".join(wrong))
    for a, b in TRACKED.findall(cmd):
        if git(root, "ls-files", "--error-unmatch", a).returncode or git(root, "diff", "--quiet", "HEAD", "--", b).returncode:
            bad.append(f"git gate: {a} not committed and clean")
    for path, commit in LASTLOG.findall(cmd):
        if git(root, "log", "-1", "--format=%H", "--", path).stdout.strip() != commit:
            bad.append(f"git gate: {path} last commit differs from {commit[:7]}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--root", default=runner.ROOT)
    a = ap.parse_args()
    with open(os.path.join(a.root, "queue", "BACKLOG.md")) as f:
        listed = rows(f.read())
    for name, status in listed:
        if a.all:
            print(f"{name}\t{status}\t{'; '.join(check(a.root, name)) or 'checks pass'}")
        elif status == "READY" and not check(a.root, name):
            print(name)
            return 0
    if a.all:
        return 0
    print("none READY")
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"backlog_check: {e}", file=sys.stderr)
        sys.exit(2)
