#!/usr/bin/env python3
"""Push the shared checkout's main once origin/main may have moved (squash-merged PRs). Called by stream_tick_mac.sh.

  up to date / ahead   push main as it is
  behind               fast-forward the checkout
  diverged             join the two in a TEMPORARY worktree, push the result, then move the checkout to it:
                         - rebase (no merge commit) when nothing refers to the unpushed commits
                         - one merge commit when a job record, tracked file or other ref cites one of their ids (a rebase
                           would change the ids), or when they contain a merge
A conflict, or a refused push, changes nothing anywhere.
The checkout is usually dirty and shared, so it is only ever moved the way `git checkout` moves between commits: never a
stash, uncommitted and staged changes stay as they are, and if an incoming change touches a file with local changes (or
would overwrite an untracked or ignored file) it is left where it was. The index lock is held meanwhile, so another
session cannot commit halfway. After a rebase the old tip stays at refs/main-sync/<id> (local, never pushed).

Exit 0 = pushed and the checkout is on it; 3 = pushed, checkout NOT moved (reason printed; a later run retries it);
1 = nothing pushed or changed.
"""
import contextlib, glob, os, shutil, signal, subprocess, sys, tempfile

MAIN, UP = "refs/heads/main", "refs/remotes/origin/main"
WHO = {f"GIT_{r}_{k}": v for r in ("AUTHOR", "COMMITTER") for k, v in (("NAME", "Soumil Bhandari"), ("EMAIL", "soumil.bhandari@gmail.com"))}
RECORDS = ["queue/*/*.json", "queue/events.jsonl", "results/manifest.jsonl"]      # below collusion-neurons/


class Stop(Exception):
    pass


def git(*a, cwd, ok=(0,), env=None):
    r = subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                       env=dict(os.environ, **(env or {})))
    if r.returncode not in ok:
        raise Stop(f"git {a[0]} failed: {(r.stderr or r.stdout).strip()[-400:]}")
    return r


def out(*a, cwd):
    return git(*a, cwd=cwd).stdout.strip()


def ancestor(a, b, top):
    return git("merge-base", "--is-ancestor", a, b, cwd=top, ok=(0, 1)).returncode == 0


def cited(shas, top):
    """Why the unpushed commits must keep their ids, or None."""
    for ref in out("for-each-ref", "--format=%(refname)", "--contains", shas[-1], cwd=top).split():
        if ref != MAIN and not ref.startswith("refs/main-sync/"):
            return f"{ref} contains them"
    short = [s[:7] for s in shas]
    r = git("grep", "-l", "-I", "-F", *(x for s in short for x in ("-e", s)), cwd=top, ok=(0, 1))
    if r.stdout.strip():
        return "cited in " + r.stdout.split("\n")[0]
    for base in (top, os.path.join(top, "collusion-neurons")):
        for path in (p for g in RECORDS for p in glob.glob(os.path.join(base, g))):
            with open(path, errors="replace") as f:
                text = f.read()
            if any(s in text for s in short):
                return "cited in " + os.path.relpath(path, top)
    return None


def join(old, up, top):
    """-> (new tip, how), built in a temporary worktree that is always removed."""
    shas = out("rev-list", f"{up}..{old}", cwd=top).split()                       # newest first
    why = "they contain a merge" if out("rev-list", "--merges", f"{up}..{old}", cwd=top) else cited(shas, top)
    tmp = tempfile.mkdtemp(prefix="main-sync.")
    wt = os.path.join(tmp, "wt")
    try:
        git("worktree", "add", "-q", "--detach", wt, old, cwd=top)
        try:
            if why:
                git("merge", "-q", "--no-ff", "-m", "Merge pull requests from origin", up, cwd=wt, env=WHO)
            else:
                git("rebase", "-q", "--no-autostash", up, cwd=wt, env=WHO)     # keeps each commit's own author
        except Stop as e:
            raise Stop(f"local and origin main conflict, needs a hand merge: {e}")
        new = out("rev-parse", "HEAD", cwd=wt)
    finally:
        git("worktree", "remove", "--force", wt, cwd=top, ok=range(256))
        shutil.rmtree(tmp, ignore_errors=True)
        git("worktree", "prune", cwd=top, ok=range(256))
    if not why:
        git("update-ref", f"refs/main-sync/{old[:12]}", old, cwd=top)
    return new, f"merged ({why})" if why else "rebased"


@contextlib.contextmanager
def index_lock(top):
    """Hold git's own index lock, with a copy of the index in it. -> path of the copy; renamed into place on success."""
    index = os.path.join(out("rev-parse", "--absolute-git-dir", cwd=top), "index")
    lock = index + ".lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise Stop("another git command holds the index lock")
    sigs = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        with os.fdopen(fd, "wb") as f, open(index, "rb") as src:
            shutil.copyfileobj(src, f)
        yield lock
        os.replace(lock, index)
    finally:
        if os.path.exists(lock):
            os.remove(lock)
        for s, h in sigs.items():
            signal.signal(s, h)


def advance(old, new, top):
    """Move main and the checkout from old to new, keeping every local change; Stop (nothing changed) if one is in the way."""
    gd = out("rev-parse", "--absolute-git-dir", cwd=top)
    for n in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD"):
        if os.path.exists(os.path.join(gd, n)):
            raise Stop(f"a {n.split('_HEAD')[0].lower()} is in progress in the shared checkout")
    with index_lock(top) as idx:
        env = dict(GIT_INDEX_FILE=idx)
        for p in filter(None, git("diff", "--name-only", "--no-renames", "--diff-filter=A", "-z", old, new, cwd=top).stdout.split("\0")):
            if os.path.lexists(os.path.join(top, p)):
                raise Stop(f"{p} arrives from origin but already exists untracked")
        git("update-index", "-q", "--refresh", cwd=top, ok=(0, 1), env=env)
        git("read-tree", "-m", "-u", "-n", old, new, cwd=top, env=env)            # dry run: a local change in the way stops here
        git("update-ref", "-m", "main_sync: follow origin", MAIN, new, old, cwd=top)     # only if main is still at old
        try:
            git("read-tree", "-m", "-u", old, new, cwd=top, env=env)
        except Stop:
            git("update-ref", MAIN, old, new, cwd=top)
            raise


def sync(top):
    if git("symbolic-ref", "-q", "HEAD", cwd=top, ok=(0, 1)).stdout.strip() != MAIN:
        raise Stop("the shared checkout is not on main")
    git("fetch", "-q", "origin", f"+{MAIN}:{UP}", cwd=top)
    old, up = out("rev-parse", MAIN, cwd=top), out("rev-parse", UP, cwd=top)
    if old == up:
        return 0, "already in step with origin"
    new, how = old, "pushed"
    if ancestor(old, up, top):
        new, how = up, "fast-forwarded"
    elif not ancestor(up, old, top):
        new, how = join(old, up, top)
    if new != up:
        r = git("push", "-q", "origin", f"{new}:{MAIN}", cwd=top)
        if r.stderr.strip():
            print(r.stderr.strip())
    if new != old:
        try:
            advance(old, new, top)
        except Stop as e:
            return 3, f"{how}; origin is up to date but the shared checkout stays at {old[:7]}: {e}"
    return 0, how


def main():
    try:
        top = out("rev-parse", "--show-toplevel", cwd=os.path.dirname(os.path.abspath(__file__)))
        rc, msg = sync(top)
    except Stop as e:
        rc, msg = 1, f"nothing pushed: {e}"
    print("MAIN_SYNC " + " ".join(msg.split()), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
