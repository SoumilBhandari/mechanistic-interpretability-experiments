"""Stage A commit gate (PREREG stage A item 5). S and N come ONLY from the log as committed at the given sha."""
import json, os, re, subprocess
from collections import namedtuple

LOG_REL = "results/b8p0_stage_a_log.json"
FORBIDDEN_ENV = ("B8P0_S", "B8P0_N", "B8P0_VERSION", "B8P0_N_TARGET")
StageA = namedtuple("StageA", "commit version n_target log")


class GateError(RuntimeError):
    pass


def _git(root, *args, check=True):
    r = subprocess.run(["git", "-C", root, *args], capture_output=True)
    if check and r.returncode != 0:
        raise GateError(f"git {' '.join(args)} failed: {r.stderr.decode(errors='replace').strip()}")
    return r


def committed_clean(root, rel, commit="HEAD"):
    """rel is in `commit`, is clean in the working tree and index, and the disk bytes are the committed bytes."""
    prefix = _git(root, "rev-parse", "--show-prefix").stdout.decode().strip()
    spec = f"{commit}:{prefix}{rel}"
    if _git(root, "cat-file", "-e", spec, check=False).returncode != 0:
        raise GateError(f"{rel} is not in commit {commit} (missing or never committed)")
    path = os.path.join(root, rel)
    if not os.path.exists(path):
        raise GateError(f"{rel} is missing from the working tree")
    if _git(root, "status", "--porcelain", "--untracked-files=all", "--", rel).stdout.strip():
        raise GateError(f"{rel} is dirty or uncommitted")
    blob = _git(root, "show", spec).stdout
    with open(path, "rb") as f:
        if f.read() != blob:
            raise GateError(f"{rel} on disk differs from the copy at {commit}")
    return blob


def read_stage_a(commit, root):
    bad = [v for v in FORBIDDEN_ENV if v in os.environ]
    if bad:
        raise GateError(f"S/N may not be passed by environment: {bad}")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{7,40}", commit):
        raise GateError(f"--stage-a-commit needs a commit sha, got {commit!r}")
    if _git(root, "cat-file", "-e", f"{commit}^{{commit}}", check=False).returncode != 0:
        raise GateError(f"commit {commit} does not exist")
    if _git(root, "merge-base", "--is-ancestor", commit, "HEAD", check=False).returncode != 0:
        raise GateError(f"commit {commit} is not an ancestor of HEAD")
    log = json.loads(committed_clean(root, LOG_REL, commit))
    for k in ("go", "version", "H", "s", "n_target"):
        if k not in log:
            raise GateError(f"stage A log lacks {k!r}")
    if log["go"] is not True:
        raise GateError("stage A is a no-go: the main grid is not built (outcome 'unreadable')")
    if log["version"] not in ("neutral", "lenient", "strict"):
        raise GateError(f"unknown S version {log['version']!r}")
    n = log["n_target"]
    if not isinstance(n, int) or not 60 <= n <= 120:
        raise GateError(f"n_target {n!r} outside [60, 120]")
    full = _git(root, "rev-parse", commit).stdout.decode().strip()
    return StageA(full, log["version"], n, log)
