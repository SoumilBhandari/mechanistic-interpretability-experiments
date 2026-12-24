#!/usr/bin/env python3
"""Runner ownership (ROOTCAUSE C12: another session restarted the runner, so its owner lost failure notices).
runner.pid stops a second LIVE runner; this stops a different session silently restarting one that DIED.

queue/runner.owner holds {"owner", "pid", "started"} only. On start:
  no file              -> start, write it
  same owner           -> start, rewrite it (new pid/time)
  different owner      -> refuse with one line naming the owner, unless takeover
  unreadable file      -> refuse, unless takeover (which clears it)
  takeover             -> rewrite the file, post one status-board item (best-effort: on failure warn and still start)
Writes are atomic (temp file + os.replace in the same folder).
Library: claim(queue_dir, owner, takeover=False, pid=None, post=board_post) -> (ok: bool, message: str)
CLI:     runner_owner.py --owner NAME [--takeover] [--queue DIR]   exit 0 = start, 1 = refuse
"""
import argparse, datetime, json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FNAME = "runner.owner"


def _read(path):
    if not os.path.exists(path):
        return None, False
    try:
        d = json.load(open(path, encoding="utf-8"))
        if not isinstance(d, dict) or not isinstance(d.get("owner"), str) or not d["owner"]:
            raise ValueError("no owner")
        return d, False
    except (ValueError, OSError):
        return None, True


def _write(path, owner, pid):
    rec = {"owner": owner, "pid": int(pid),
           "started": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".runner.owner.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(rec, f); f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return rec


def board_post(owner, previous):
    """One status-board item under the new owner's session. Raises on failure (claim() turns that into a warning)."""
    prev = previous or "an unreadable owner file"
    subprocess.run([sys.executable, os.path.join(HERE, "swarm.py"), "set", owner, "runner-owner", "decision",
                    f"Took over the Mac runner from {prev}; failure notices now go to {owner}"],
                   check=True, capture_output=True, text=True, timeout=30)


def claim(queue_dir, owner, takeover=False, pid=None, post=board_post):
    if not owner:
        return False, "runner_owner: --owner is required"
    path = os.path.join(queue_dir, FNAME)
    pid = os.getpid() if pid is None else pid
    cur, bad = _read(path)
    if bad and not takeover:
        return False, "runner_owner: owner file unreadable; refusing to start (pass --takeover to clear it)"
    if cur and cur["owner"] != owner and not takeover:
        return False, f"runner_owner: runner is owned by {cur['owner']}; refusing to start (pass --takeover to take it)"
    taking = takeover and (bad or (cur is not None and cur["owner"] != owner))
    _write(path, owner, pid)
    if not taking:
        return True, f"runner_owner: started as {owner}"
    msg = f"runner_owner: took over from {cur['owner'] if cur else 'an unreadable owner file'}"
    try:
        post(owner, cur["owner"] if cur else None)
    except Exception as e:  # best-effort by design
        msg += f"; warning: board post failed ({type(e).__name__}), starting anyway"
    return True, msg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", required=True); ap.add_argument("--takeover", action="store_true")
    ap.add_argument("--queue", default=os.path.join(ROOT, "queue"))
    a = ap.parse_args(argv)
    ok, msg = claim(a.queue, a.owner, a.takeover)
    print(msg, file=sys.stderr if not ok else sys.stdout)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
