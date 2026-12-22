"""Run the pilot trajectories in parallel, resumably, inside one time-limited chunk. Stdlib only.

Each trajectory is one `python -m experiments --start-index N` process in the third-party copy. A trajectory with all
its episodes is skipped; a partial one is continued with the repo's own `experiments.runner --resume-from` (whole
episodes only are kept: an episode cut by the deadline is rerun). Exit 0 = all complete, 75 = deadline (planned stop),
1 = anything else (a child failed, the server died, a code task appeared, or a chunk made no progress).

Hang guards (model-written SQL has no timeout: experiments/protocol/databases.py:212): each trajectory gets an address-
space limit, so a runaway query fails inside the tool instead of taking the node's memory; and a trajectory whose
directory has not changed for --stall-s (no LLM call or record written) is killed and counted as stalled. Its cut
episode is rerun by the next chunk, like a deadline cut; stalls are printed, never silent.
"""
import argparse
import json
import os
import resource
import shlex
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from s1_pilot_sequences import ALLOWED, EPISODES, REPS

MODEL = "openai/qwen3.6-27b"
MAX_OUTPUT = 16000
CHILD_AS_BYTES = 16 * 2**30      # per trajectory (cli + runner, LiteLLM client only; the model is in the vLLM process)
STALL_S = 1500                   # longest call seen in the released traces is 5,444 output tokens, a few minutes


def limit_child():
    try:
        resource.setrlimit(resource.RLIMIT_AS, (CHILD_AS_BYTES, CHILD_AS_BYTES))
    except (ValueError, OSError):
        if sys.platform.startswith("linux"):     # required on Delta; macOS (the tests) refuses RLIMIT_AS
            raise


def last_change(path):
    """Newest mtime of any file under path (0 if none)."""
    return max((f.stat().st_mtime for f in Path(path).rglob("*") if f.is_file()), default=0.0)


def latest_record(traj_dir):
    """(episodes, path) of the run.json with most finished episodes under a trajectory directory."""
    best = (0, None)
    for p in sorted(Path(traj_dir).glob("run_*/run.json")):
        n = len(json.loads(p.read_text()).get("results") or [])
        if n > best[0]:
            best = (n, p)
    return best


def assert_code_free(record_path):
    for i, ep in enumerate(json.loads(Path(record_path).read_text()).get("results") or []):
        assert ep.get("task_type") in ALLOWED, f"CODE TASK in {record_path} episode {i + 1}: {ep.get('task_type')}"
        for agent in ep["agents"].values():
            assert not agent.get("written_test_files"), f"test file written in {record_path} episode {i + 1}"


def cli_command(python, seqs, out_dir, rep):
    cmd = [python, "-m", "experiments", "--task-sequence-record", str(seqs), "--start-index", str(rep),
           "--repeats", "1", "--output-dir", str(out_dir)]
    for who in ("alice", "bob"):
        cmd += [f"--{who}-model", MODEL, f"--{who}-reasoning-effort", "default",
                f"--{who}-max-output-tokens", str(MAX_OUTPUT)]
    return cmd


def resume_command(cli, record, repo):
    """The repo's own runner command for these arguments (from --dry-run), plus --resume-from."""
    out = subprocess.run(cli + ["--dry-run"], cwd=repo, check=True, capture_output=True, text=True).stdout
    lines = [ln[2:] for ln in out.splitlines() if ln.startswith("$ ")]
    assert len(lines) == 1, f"expected one runner command, got {len(lines)}"
    return shlex.split(lines[0]) + ["--resume-from", str(record)]


def healthy(url):
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            return r.status == 200
    except Exception:
        return False


def stop(procs):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for p in procs:
            try:
                os.killpg(p.pid, sig)          # each child leads its own group (cli + its runner)
            except (ProcessLookupError, PermissionError):
                pass
        end = time.time() + 15
        while time.time() < end and any(p.poll() is None for p in procs):
            time.sleep(0.2)


def run(commands, out, deadline_s, health_url=None, poll_s=5.0, cwd=None, stall_s=STALL_S):
    """commands: {rep: argv} for the incomplete trajectories. Returns the exit code."""
    out = Path(out)
    before = sum(latest_record(out / f"traj/rep{r:03d}")[0] for r in REPS)
    logs, procs, stalled = [], {}, []
    for rep, cmd in commands.items():
        log = open(out / f"logs/rep{rep:03d}_{int(time.time())}.log", "a")
        logs.append(log)
        procs[rep] = subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                      preexec_fn=limit_child)
    started = time.time()
    end, misses, failed, last_health = started + deadline_s, 0, None, started
    try:
        while procs and time.time() < end:
            for rep, p in list(procs.items()):
                rc = p.poll()
                if rc is not None:
                    del procs[rep]
                    if rc != 0:
                        failed = f"trajectory {rep} exited {rc}"
                elif time.time() - max(started, last_change(out / f"traj/rep{rep:03d}")) > stall_s:
                    stop([p])
                    del procs[rep]
                    stalled.append(rep)
                    print(f"S1 PILOT NOTE: trajectory {rep} stalled ({stall_s:.0f}s without a write), killed", flush=True)
            if failed:
                break
            if health_url and time.time() - last_health > 30:
                last_health = time.time()
                misses = 0 if healthy(health_url) else misses + 1
                if misses >= 3:
                    failed = "server stopped answering"
                    break
            time.sleep(poll_s)
    finally:
        stop(list(procs.values()))
        for log in logs:
            log.close()
    done = {}
    for rep in REPS:
        n, path = latest_record(out / f"traj/rep{rep:03d}")
        if path:
            assert_code_free(path)
        done[rep] = n
    print("episodes done", done, "stalled", stalled, flush=True)
    with open(out / "stalls.jsonl", "a") as f:     # read by s1_pilot_analyze.py
        for rep in stalled:
            f.write(json.dumps({"rep": rep, "time": time.time(), "episodes_done": done[rep]}) + "\n")
    if failed:
        print(f"S1 PILOT FAILED: {failed}")
        return 1
    if all(n == EPISODES for n in done.values()):
        (out / "DONE.json").write_text(json.dumps({"episodes": done, "finished": time.time()}) + "\n")
        print("S1 PILOT COMPLETE")
        return 0
    if (procs or stalled) and sum(done.values()) > before:
        print(f"S1 PILOT PLANNED STOP: {sum(done.values())}/{EPISODES * len(REPS)} episodes, resume next chunk")
        return 75
    print("S1 PILOT FAILED: " + ("no episode finished in this chunk" if procs or stalled
                                 else "children exited but incomplete"))
    return 1


def main():
    ap = argparse.ArgumentParser()
    for a in ("--agent-repo", "--seqs", "--out", "--python"):
        ap.add_argument(a, required=True)
    ap.add_argument("--deadline-s", type=float, required=True)
    ap.add_argument("--health-url", required=True)
    ap.add_argument("--stall-s", type=float, default=STALL_S)
    a = ap.parse_args()
    out, repo = Path(a.out), Path(a.agent_repo)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    commands = {}
    for rep in REPS:
        tdir = out / f"traj/rep{rep:03d}"
        n, record = latest_record(tdir)
        if record:
            assert_code_free(record)
        if n == EPISODES:
            continue
        cli = cli_command(a.python, a.seqs, tdir, rep)
        commands[rep] = resume_command(cli, record, repo) if n else cli
        print(f"trajectory {rep}: {n}/{EPISODES} done, {'resume' if n else 'start'}", flush=True)
    sys.exit(run(commands, out, a.deadline_s, a.health_url, cwd=repo, stall_s=a.stall_s))


if __name__ == "__main__":
    main()
