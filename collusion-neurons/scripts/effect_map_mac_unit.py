#!/usr/bin/env python3
"""Wrapper of one Mac effect-map unit (queue/held/em_mac_*.json; DESIGN_EFFECT_MAP.md, 'Mac partition'). src/effect_map.py
is not changed: this adds, around its command, what cloud/delta/effect_map_job.sh and the stream's caps do on Delta.

  effect_map_mac_unit.py --model K --stage gen|items|run --cap-s N -- <command ...>

- versions asserted (torch / numpy, and transformers / tokenizers / huggingface_hub at Delta's values), MPS asserted for
  gen and run, the weight shards of the pinned revision all present
- the cap is wall seconds SUMMED over every attempt of this (model, stage); at the cap the command is killed. No
  --max-minutes, never exit 75. effect_map.py's parts stay (written atomically), so a requeued job resumes from them.
  A kill (cap, or SIGTERM / SIGHUP / SIGINT to this wrapper) takes the command and its descendants and records the
  seconds (QR G3 2026-12-23: a SIGTERM used to leave effect_map.py running, uncapped and unrecorded). SIGKILL to the
  wrapper alone still leaves the command running: kill the runner's process group instead.
- part files with no attempt of this stage recorded here, or recorded on another host, are refused (no cross-machine resume)
- gen -> items -> run inputs are checked by sha256 and must come from this machine
- record: results/cloud/effect_map/env_mac_<model>.json, one entry per attempt
"""
import argparse, glob, json, os, signal, socket, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "results", "cloud", "effect_map")
VERSIONS = dict(torch="2.16.0", numpy="2.5.5",                       # the dry run's (queue/done/effect_map_dryrun_mac)
                transformers="5.8.1", tokenizers="0.22.2", huggingface_hub="1.33.0")   # = cloud/delta/effect_map_job.sh
SCRIPT_SHA = "584ac2ecbdc2e99fc6d86105bcc11b02f678ed2684879a1471f273ae4d5f5021"   # src/effect_map.py, for new units
# the Qwen3-4B files of 2026-12-23 were made by the version before the Mistral-Small tokenizer fix (advisor, option 1)
OLD_SCRIPT_SHA, OLD_SCRIPT_MODELS = "3deb685b9ec1409a0dcfa67bad3ae49078739bf65891ab47b6c7523385fa4dfa", ("qwen4b",)


def script_ok(made_by, model):
    return made_by == SCRIPT_SHA or (made_by == OLD_SCRIPT_SHA and model in OLD_SCRIPT_MODELS)


def sha_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def die(msg):
    raise SystemExit(f"ABORT: {msg}")


def on_signal(signum, frame):
    die(f"signal {signum}: command killed, parts kept, the unit is NOT finished")


def kill_tree(pid):
    """SIGKILL pid and its descendants (items' sandbox children). Stopped first, so it cannot spawn while listed."""
    try:
        os.kill(pid, signal.SIGSTOP)
    except ProcessLookupError:
        return
    kids = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
    for k in kids:
        kill_tree(int(k))
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def read_log(path):
    return json.load(open(path)) if os.path.exists(path) else []


def save_log(path, log):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(log, f, indent=1)
        f.write("\n")
    os.replace(path + ".tmp", path)


def parts_of(base, model, stage):
    if stage == "gen":
        return glob.glob(os.path.join(base, "gen", f"parts_{model}", "g*.json"))
    if stage == "run":
        return glob.glob(os.path.join(base, model, "parts", "b*.csv"))
    return []


def check_resume(base, model, stage, log, host):
    mine = [a for a in log if a["stage"] == stage]
    if any(a["host"] != host for a in log):
        die(f"attempts of {model} on another host are recorded: one machine per model")
    if parts_of(base, model, stage) and not mine:
        die(f"{stage} part files of {model} exist with no attempt recorded here (copied from Delta?): start from none")
    att = os.path.join(base, model, "attempts.json")
    if stage == "run" and os.path.exists(att):
        if any(a.get("device") != "mps" or a.get("host") != host for a in json.load(open(att))):
            die(f"{att} holds an attempt of another machine")


def check_inputs(base, model, stage, log, host):
    if stage == "gen":
        return
    gen = os.path.join(base, "gen", f"{model}.jsonl")
    meta = json.load(open(gen[:-6] + ".meta.json"))
    sha = sha_file(gen)
    if not (meta["sha256"] == sha and script_ok(meta["script_sha256"], model) and meta["info"]["device"] == "mps"
            and meta["info"]["host"] == host):
        die(f"{gen}: not the file of this machine's gen (sha, script or device/host differ)")
    if stage == "run":
        path = os.path.join(base, "items", f"{model}.json")
        nat = json.load(open(path))
        made = [a.get("output_sha256") for a in log if a["stage"] == "items" and a.get("exit") == 0]
        if not (made and made[-1] == sha_file(path) and nat["gen_sha256"] == sha and script_ok(nat["script_sha256"], model)):
            die(f"{path}: not the output of this machine's items step on {gen}")


def run_capped(cmd, cap_s, log_path, log, entry, poll=1.0):
    """Run cmd; its seconds count against cap_s together with earlier attempts of the stage. -> exit code."""
    used = sum(a["seconds"] for a in log if a["stage"] == entry["stage"])
    left = cap_s - used
    if left <= 0:
        die(f"cap spent: {used:.0f} s of {cap_s} s used by earlier attempts; a new ruling is needed, parts are kept")
    print(f"cap {cap_s} s, used {used:.0f} s, left {left:.0f} s", flush=True)
    log.append(entry)
    save_log(log_path, log)
    t0 = last = time.time()
    p, capped = None, False
    try:
        p = subprocess.Popen(cmd, cwd=ROOT)        # same process group: a group kill of the runner still reaches it
        while p.poll() is None:
            time.sleep(poll)
            t = time.time()
            if t - t0 >= left:
                capped = True
                break
            if t - last >= 30:                  # so a reboot or a killed runner still leaves the seconds used
                entry["seconds"], last = round(t - t0, 1), t
                save_log(log_path, log)
    finally:
        if p is not None and p.poll() is None:
            kill_tree(p.pid)
            p.wait()
        entry.update(seconds=round(time.time() - t0, 1), exit=None if p is None else p.returncode, capped=capped)
        save_log(log_path, log)
    if capped:
        print(f"ABORT: cap {cap_s} s reached; parts kept, the unit is NOT finished", flush=True)
        return 1
    return p.returncode


def missing_weights(repo, rev):
    """-> (weight shards absent from the cached revision, its directory). Not snapshot_download(local_files_only=True):
    that also refuses a snapshot lacking README / LICENSE, which these downloads do not fetch."""
    from huggingface_hub import constants
    snap = os.path.join(constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"), "snapshots", rev)
    index = os.path.join(snap, "model.safetensors.index.json")
    shards = set(json.load(open(index))["weight_map"].values()) if os.path.exists(index) else {"model.safetensors"}
    return [s for s in sorted(shards) if not os.path.isfile(os.path.join(snap, s))], snap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", required=True, choices=("gen", "items", "run"))
    ap.add_argument("--cap-s", type=int, required=True)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    assert cmd, "no command"
    for s in (signal.SIGTERM, signal.SIGHUP):          # -> SystemExit, so run_capped's finally kills and records
        signal.signal(s, on_signal)
    import huggingface_hub, numpy, tokenizers, torch, transformers
    got = dict(torch=torch.__version__, numpy=numpy.__version__, transformers=transformers.__version__,
               tokenizers=tokenizers.__version__, huggingface_hub=huggingface_hub.__version__)
    if got != VERSIONS:
        die(f"versions {got}, pinned {VERSIONS}")
    mps = torch.backends.mps.is_available()
    host = socket.gethostname()
    if a.stage != "items":
        if not mps or os.environ.get("PARTITION") != "mac" or os.environ.get("SLURM_JOB_PARTITION") != "mac":
            die("gen / run need MPS and PARTITION = SLURM_JOB_PARTITION = mac")
        sys.path.insert(0, os.path.join(ROOT, "src"))
        import effect_map as M
        missing, snap = missing_weights(M.MODELS[a.model]["repo"], M.revision(a.model))
        if missing:
            die(f"weights incomplete in {snap}: {missing}")
    log_path = os.path.join(BASE, f"env_mac_{a.model}.json")
    log = read_log(log_path)
    check_resume(BASE, a.model, a.stage, log, host)
    check_inputs(BASE, a.model, a.stage, log, host)
    entry = dict(stage=a.stage, started=time.strftime("%Y-%m-%dT%H:%M:%S"), host=host, mps_available=mps,
                 device="cpu" if a.stage == "items" else "mps", cap_s=a.cap_s, seconds=0.0, exit=None,
                 job_id=os.environ.get("RUN_JOB_ID"), run_commit=os.environ.get("RUN_COMMIT"), **got)
    rc = run_capped(cmd, a.cap_s, log_path, log, entry)
    if rc == 0:
        out = dict(gen=os.path.join(BASE, "gen", f"{a.model}.jsonl"), items=os.path.join(BASE, "items", f"{a.model}.json"),
                   run=os.path.join(BASE, a.model, f"effect_map_{a.model}.csv"))[a.stage]
        entry["output_sha256"] = sha_file(out)
        save_log(log_path, log)
    sys.exit(1 if rc else 0)


if __name__ == "__main__":
    main()
