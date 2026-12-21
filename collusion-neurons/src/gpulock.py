"""GPU lock (advisor 2026-12-21): every process that loads a real model onto the GPU (common.load, src/mlx_score.py) takes this lock;
CPU-only tests do not. scripts/runner.py waits only on a live lock holder (or a model-sized foreign python process), never on test
suites. Torch-free, so the MLX venv can import it.

Lock file: <repo>/queue/gpu.lock, content "pid cmd". O_EXCL create; a lock whose pid is dead is stale and removed; released at exit.
"""
import atexit, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCK = os.path.join(ROOT, "queue", "gpu.lock")


def pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True


def holder(path=None):
    """(pid, cmd) of a live holder, else None (a stale lock is removed)."""
    path = path or LOCK
    try:
        txt = open(path).read().strip()
    except FileNotFoundError:
        return None
    pid, _, cmd = txt.partition(" ")
    if pid.isdigit() and pid_alive(pid):
        return int(pid), cmd
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    return None


def acquire(path=None):
    """Take the lock for this process. Raises if another live process holds it."""
    path = path or LOCK
    for _ in range(3):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            h = holder(path)
            if h is None:
                continue                          # stale lock was removed; retry
            if h[0] == os.getpid():
                return                            # already ours
            raise RuntimeError(f"GPU lock {path} is held by live pid {h[0]} ({h[1][:80]}); refusing a second model process")
        with os.fdopen(fd, "w") as f:
            f.write(f"{os.getpid()} {' '.join(sys.argv)[:200]}")
        atexit.register(release, path)
        return
    raise RuntimeError(f"could not take the GPU lock {path}")


def release(path=None):
    path = path or LOCK
    h = holder(path)
    if h is not None and h[0] == os.getpid():
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
