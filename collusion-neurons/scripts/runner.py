#!/usr/bin/env python3
"""One job runner for every model run (replaces the chained queue_*.sh scripts).

State lives in the repo under queue/ (see queue/README.md):
  pending/<id>.json  job specs waiting to run      running/<id>.json  the one job now running
  done/<id>.json     finished OK (+ <id>.metrics.json)   failed/<id>.json   non-zero exit or missing outputs
  skipped/<id>.json  a dependency failed or was skipped   events.jsonl  every runner event, one JSON per line
  PAUSE              if present, the runner idles at the next job boundary
  STOP               if present, the runner exits at the next job boundary

Rules:
- One job at a time. Highest priority first; ties by `added`, then id. A job runs only when every dep is in done/.
- A failed job skips only its dependents (transitively), never unrelated jobs.
- Before a GPU job it waits while the GPU lock (src/gpulock.py, taken by common.load and mlx_score) is held by a live
  process, or while another python process has a model-sized footprint (RSS >= 4 GB). CPU test suites do not block it.
- Commit before every run: if files the job pins (the paths in its cmd's `shasum -c` checks) differ from HEAD, the
  runner makes a "run-snapshot" commit of exactly those files. Nothing else is committed. An untracked pinned file over
  20 MB that matches its pin stays uncommitted and the job proceeds; it is recorded (path, bytes, sha256) in a
  `snapshot_uncommitted` event and, when a snapshot commit is made, in its message body. A dirty pinned file that does
  not match its pin (any size), or is deleted, refuses the job ("pin mismatch"), and so does a cmd with zero pins
  ("no pins"); on a refusal the job stays pending and the runner pauses. The job then runs with RUN_JOB_ID and RUN_COMMIT in its environment, and a
  start and an end record go to results/manifest.jsonl.
- Edits to queue/pending/ (new jobs, removed jobs, changed priority or deps), PAUSE and STOP are read only at a job
  boundary; each change is logged as a `queue_change` event, so an instruction takes effect at the next boundary.
- After each job: one commit with the job record, its metrics, its log and its listed outputs (git ignore rules hold,
  so smoke files and harmful-prompt generations stay out). `--push` also pushes the current branch.

Usage:  .venv/bin/python scripts/runner.py [--once] [--push] [--poll 10]
        .venv/bin/python scripts/runner.py --status
"""
import argparse, glob, hashlib, json, os, re, shutil, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
Q = os.path.join(ROOT, "queue")
DIRS = ["pending", "running", "done", "failed", "skipped"]
SHASUM = re.compile(r"\bshasum\b([^|&;()\n]*)")
PIN = re.compile(r"""(?<![\w$])([0-9a-f]{64}|\$\{?\w+\}?)  \*?([^\s'"\\;|&()<>$]+)(?=['"\s\\]|$)""")
SUM_LINE = re.compile(r"^([0-9a-f]{64}) [ *](.+?)\s*$", re.M)
MAX_UNTRACKED_MB = 20
MAX_OUTPUT_MB = 50


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def sh(args, check=True, **kw):
    r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, **kw)
    if check and r.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def event(kind, **kw):
    rec = dict(time=now(), event=kind, **kw)
    with open(os.path.join(Q, "events.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{rec['time']} {kind} " + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)


def load(path):
    with open(path) as f:
        return json.load(f)


def save(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def jobs(state):
    out = {}
    for p in sorted(glob.glob(os.path.join(Q, state, "*.json"))):
        if p.endswith(".metrics.json"):
            continue
        try:
            j = load(p)
        except Exception as e:  # a half-written spec is ignored until it parses
            event("bad_spec", path=os.path.relpath(p, ROOT), error=str(e))
            continue
        out[j.get("id", os.path.basename(p)[:-5])] = j
    return out


def move(jid, src, dst, job):
    save(os.path.join(Q, dst, f"{jid}.json"), job)
    p = os.path.join(Q, src, f"{jid}.json")
    if os.path.exists(p):
        os.remove(p)


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (OSError, TypeError):
        return False


def foreign_gpu():
    """Busy if (a) the GPU lock (src/gpulock.py) is held by a live process, or (b) some other python process has a model-sized
    footprint (RSS >= 4 GB: an unlocked model load). CPU-only test suites and shells that merely mention src/ paths do not count
    (the old pgrep-on-command-line rule matched agents' shells and test runs and idled the GPU)."""
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import gpulock
    hits = []
    h = gpulock.holder()
    if h is not None:
        hits.append(f"{h[0]} gpu.lock holder: {h[1]}")
    me = os.getpid()
    r = subprocess.run(["ps", "-axo", "pid=,ppid=,rss=,comm=,args="], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        parts = line.split(None, 4)
        if len(parts) < 4:
            continue
        pid, ppid, rss, comm = int(parts[0]), int(parts[1]), int(parts[2]), parts[3]
        args = parts[4] if len(parts) > 4 else ""
        if pid == me or ppid == me or "runner.py" in args:
            continue
        if "python" in os.path.basename(comm).lower() and rss >= 4 * 1024 * 1024:     # ps rss is KiB
            hits.append(f"{pid} python rss {rss // 1024} MB: {args[:80]}")
    return hits


def fingerprint(pending):
    return {k: (j.get("priority"), tuple(j.get("deps", [])), j.get("cmd")) for k, j in pending.items()}


def resolve_skips():
    """Move every pending job with a failed/skipped dep (transitively) to skipped/."""
    changed = True
    while changed:
        changed = False
        bad = set(jobs("failed")) | set(jobs("skipped"))
        for jid, j in jobs("pending").items():
            hit = [d for d in j.get("deps", []) if d in bad]
            if hit:
                j.update(skipped=now(), skip_reason=f"dependency not done: {','.join(hit)}")
                move(jid, "pending", "skipped", j)
                event("skip", job=jid, because=",".join(hit))
                changed = True


def pick():
    done = set(jobs("done"))
    known = set().union(*(set(jobs(s)) for s in DIRS))
    ready = []
    for jid, j in jobs("pending").items():
        deps = j.get("deps", [])
        missing = [d for d in deps if d not in known]
        if missing and not j.get("_warned_missing"):
            event("unknown_dep", job=jid, deps=",".join(missing))
            j["_warned_missing"] = True
            save(os.path.join(Q, "pending", f"{jid}.json"), j)
        if all(d in done for d in deps):
            ready.append((-float(j.get("priority", 0)), j.get("added", ""), jid, j))
    return min(ready)[3] if ready else None


def pinned_files(cmd):
    """-> {repo path: set of pinned sha256} from the job cmd's `shasum -c` checks. Stdin checks: the "<sha>  <path>"
    strings before each one (the sha may be a VAR=<sha> of the same cmd). Checksum-file checks (`shasum -c F`): the lines
    of F, plus F itself with no sha of its own (empty set). Paths outside the repo are left out. A stdin check with no
    readable pin raises: the runner cannot tell what to snapshot."""
    pins, prev = {}, 0

    def add(path, sha):
        rel = os.path.relpath(os.path.join(ROOT, path), ROOT)
        if rel != ".." and not rel.startswith(".." + os.sep):
            pins.setdefault(rel, set()).update([sha] if sha else [])

    for m in SHASUM.finditer(cmd):
        args = iter(m.group(1).split())
        check, files = False, []
        for t in args:
            if t in ("-a", "--algorithm"):
                next(args, None)
            elif t in ("-c", "--check"):
                check = True
            elif not t.startswith("-") and ">" not in t:
                files.append(t.strip("\"'"))
        if not check:
            continue
        segment, prev = cmd[prev:m.start()], m.end()
        if files:
            for f in files:
                add(f, None)
                p = os.path.join(ROOT, f)
                if os.path.isfile(p):
                    with open(p) as fh:
                        for sha, path in SUM_LINE.findall(fh.read()):
                            add(path, sha)
            continue
        found = PIN.findall(segment)
        if not found:
            raise RuntimeError(f"pin mismatch: cannot read the pin of a shasum check: ...{segment[-120:]}")
        for sha, path in found:
            if sha.startswith("$"):
                v = re.search(r"\b%s=[\"']?([^\s'\";]+)" % re.escape(sha.strip("${}")), cmd)
                sha = v.group(1) if v else sha
            add(path, sha)
    return pins


def snapshot_commit(jid, cmd):
    """Commit the files the job pins if they differ from HEAD, and nothing else; return HEAD after. A cmd with no pins,
    or a pinned file with uncommitted changes that do not match its pin, or deleted, refuses the job before anything is
    committed. An untracked pinned file over MAX_UNTRACKED_MB that matches is recorded but not committed. A pinned file
    that is clean or git-ignored is left to the cmd's own check."""
    pins = pinned_files(cmd)
    if not pins:
        raise RuntimeError("no pins")
    changed, bad, big = [], [], []
    for rel, want in sorted(pins.items()):
        st = sh(["git", "--literal-pathspecs", "status", "--porcelain", "--untracked-files=all", "--", rel])
        if not st:
            continue
        path = os.path.join(ROOT, rel)
        got = sha256(path) if os.path.isfile(path) else None
        if got is None or (want and want != {got}):     # a deleted pinned file (checksum files too) is never committed
            bad.append(f"{rel} (now {(got or 'missing')[:8]}, pinned {','.join(sorted(w[:8] for w in want)) or 'as a list'})")
            continue
        if st.startswith("??") and got and os.path.getsize(path) > MAX_UNTRACKED_MB * 2**20:
            big.append(dict(path=rel, bytes=os.path.getsize(path), sha256=got))
            continue
        changed.append(rel)
    if bad:
        raise RuntimeError(f"pin mismatch: uncommitted changes in {'; '.join(bad)}")
    if changed:
        sh(["git", "--literal-pathspecs", "add", "-A", "--", *changed])
        body = "".join(f"\nuncommitted sha256={b['sha256']} bytes={b['bytes']} path={b['path']}" for b in big)
        sh(["git", "--literal-pathspecs", "commit", "-q", "-m", f"run-snapshot: before job {jid}",
            *(["-m", body.strip()] if body else []), "--", *changed])
        event("snapshot_commit", job=jid, commit=sh(["git", "rev-parse", "--short", "HEAD"]), paths=len(changed))
    head = sh(["git", "rev-parse", "HEAD"])
    if big:
        event("snapshot_uncommitted", job=jid, commit=head[:7], files=big)
    return head


def manifest(rec):
    with open(os.path.join(ROOT, "results", "manifest.jsonl"), "a") as f:
        f.write(json.dumps(dict(time=now(), step="runner", **rec)) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def expand(globs_):
    out = []
    for g in globs_ or []:
        out += sorted(p for p in glob.glob(os.path.join(ROOT, g)) if os.path.isfile(p))
    return out


def run_job(j, push):
    jid = j["id"]
    commit = snapshot_commit(jid, j["cmd"])
    log = j.get("log") or f"results/{jid}.log"
    j.update(started=now(), commit=commit, log=log, runner_pid=os.getpid())
    move(jid, "pending", "running", j)
    manifest(dict(job_id=jid, commit=commit, phase="start", cmd=j["cmd"]))
    event("start", job=jid, commit=commit[:7], est_min=j.get("est_min"), priority=j.get("priority"))
    env = dict(os.environ, RUN_JOB_ID=jid, RUN_COMMIT=commit, PYTHONUNBUFFERED="1", **j.get("env", {}))
    t0 = time.time()
    with open(os.path.join(ROOT, log), "w") as f:
        p = subprocess.Popen(["bash", "-c", j["cmd"]], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
        j["pid"] = p.pid
        save(os.path.join(Q, "running", f"{jid}.json"), j)
        code = p.wait()
    secs = round(time.time() - t0, 1)
    missing = [g for g in j.get("expect", []) if not glob.glob(os.path.join(ROOT, g))]
    ok = code == 0 and not missing
    outs = {}
    for path in expand(j.get("outputs")) + expand(j.get("expect")) + [os.path.join(ROOT, log)]:
        rel = os.path.relpath(path, ROOT)
        outs[rel] = dict(bytes=os.path.getsize(path), sha256=sha256(path))
    metrics = dict(job_id=jid, commit=commit, exit=code, ok=ok, seconds=secs, est_min=j.get("est_min"),
                   missing_outputs=missing, outputs=outs, decision_rule=j.get("decision_rule"))
    mf = j.get("metrics_file")
    if mf and os.path.exists(os.path.join(ROOT, mf)):
        try:
            metrics["job_metrics"] = load(os.path.join(ROOT, mf))
        except Exception as e:
            metrics["job_metrics_error"] = str(e)
    state = "done" if ok else "failed"
    j.update(finished=now(), exit=code, seconds=secs, missing_outputs=missing)
    save(os.path.join(Q, state, f"{jid}.metrics.json"), metrics)
    move(jid, "running", state, j)
    manifest(dict(job_id=jid, commit=commit, phase="end", exit=code, ok=ok, seconds=secs))
    event("finish", job=jid, ok=ok, exit=code, seconds=secs, missing=",".join(missing) or None)
    # one commit per job: its record, metrics, log and outputs (ignore rules apply; big files left out)
    add = ["queue", "results/manifest.jsonl"]
    for rel, o in outs.items():
        if o["bytes"] <= MAX_OUTPUT_MB * 2**20:
            add.append(rel)
        else:
            event("output_not_committed", job=jid, path=rel, mb=round(o["bytes"] / 2**20, 1))
    # drop paths that are missing or gitignored (e.g. results/*smoke* logs): a pathspec git does not know fails the commit
    add = [p for p in add if os.path.exists(os.path.join(ROOT, p))]
    ign = subprocess.run(["git", "check-ignore", "--", *add], cwd=ROOT, capture_output=True, text=True).stdout.split()
    if ign:
        event("not_committed_ignored", job=jid, paths=",".join(ign))
    add = [p for p in add if p not in set(ign)]
    subprocess.run(["git", "add", "--", *add], cwd=ROOT, capture_output=True)
    r = subprocess.run(["git", "commit", "-q", "-m", f"run {jid}: {'OK' if ok else 'FAIL'} ({secs:.0f}s)",
                        "--", *add], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0 and "nothing" not in r.stdout + r.stderr:
        event("commit_failed", job=jid, error=(r.stderr or r.stdout).strip()[:300])
    if push:
        br = sh(["git", "rev-parse", "--abbrev-ref", "HEAD"])
        r = subprocess.run(["git", "push", "-q", "origin", br], cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            event("push_failed", job=jid, error=r.stderr.strip()[:300])
    return ok


def recover():
    for jid, j in jobs("running").items():
        if pid_alive(j.get("pid")):
            raise SystemExit(f"job {jid} still running as pid {j.get('pid')}; not starting a second runner on it")
        j["attempts"] = j.get("attempts", 0) + 1
        j["interrupted"] = now()
        dst = "pending" if j["attempts"] <= 1 else "failed"
        move(jid, "running", dst, j)
        event("recovered_interrupted", job=jid, to=dst, attempts=j["attempts"])


def status():
    for s in DIRS:
        js = jobs(s)
        print(f"{s:8s} {len(js)}")
        for jid, j in sorted(js.items(), key=lambda kv: -float(kv[1].get("priority", 0))):
            extra = f"exit {j.get('exit')} {j.get('seconds')}s" if s in ("done", "failed") else \
                    f"prio {j.get('priority')} deps {','.join(j.get('deps', [])) or '-'} ~{j.get('est_min')} min"
            print(f"   {jid:28s} {extra}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="run at most one job, then exit")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--poll", type=float, default=10)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    for s in DIRS:
        os.makedirs(os.path.join(Q, s), exist_ok=True)
    if a.status:
        return status()
    lock = os.path.join(Q, "runner.pid")
    if os.path.exists(lock) and pid_alive(int(open(lock).read().strip() or 0)):
        raise SystemExit(f"another runner is alive (pid {open(lock).read().strip()})")
    open(lock, "w").write(str(os.getpid()))
    try:
        recover()
        event("runner_start", pid=os.getpid(), push=a.push)
        last_fp, waiting_logged, paused_logged, idle_logged = None, False, False, False
        while True:
            # --- job boundary: read instructions ---
            if os.path.exists(os.path.join(Q, "STOP")):
                event("stop_file", note="exiting at boundary")
                break
            if os.path.exists(os.path.join(Q, "PAUSE")):
                if not paused_logged:
                    event("paused")
                    paused_logged = True
                if a.once:
                    break
                time.sleep(a.poll)
                continue
            if paused_logged:
                event("resumed")
                paused_logged = False
            resolve_skips()
            pending = jobs("pending")
            fp = fingerprint(pending)
            if last_fp is not None and fp != last_fp:
                added = sorted(set(fp) - set(last_fp))
                removed = sorted(set(last_fp) - set(fp))
                changed = sorted(k for k in set(fp) & set(last_fp) if fp[k] != last_fp[k])
                event("queue_change", added=added or None, removed=removed or None, changed=changed or None)
            last_fp = fp
            j = pick()
            if j is None:
                if not idle_logged:
                    event("idle", pending=len(pending))
                    idle_logged = True
                if a.once:
                    break
                time.sleep(a.poll)
                continue
            idle_logged = False
            if j.get("gpu", True):
                busy = foreign_gpu()
                if busy:
                    if not waiting_logged:
                        event("waiting_foreign", job=j["id"], procs=" | ".join(b[:80] for b in busy))
                        waiting_logged = True
                    time.sleep(a.poll)
                    continue
            waiting_logged = False
            try:
                run_job(j, a.push)
            except RuntimeError as e:  # snapshot refused: leave the job pending, pause, say why
                event("refused", job=j["id"], error=str(e)[:300])
                open(os.path.join(Q, "PAUSE"), "w").write(f"{now()} refused {j['id']}: {e}\n")
            last_fp.pop(j["id"], None)  # edits made while it ran are logged at this boundary
            if a.once:
                break
    finally:
        if os.path.exists(lock) and open(lock).read().strip() == str(os.getpid()):
            os.remove(lock)


if __name__ == "__main__":
    main()
