"""Write a HELD runner spec for one scripts/gen_rater.py run, pinning the script, its src deps and the input file.

Usage:  .venv/bin/python scripts/gen_rater_spec.py <input.jsonl> <output.jsonl> <jid> <est_min>
Paths are relative to the current directory; inside the repo they are written relative to its root (the runner's cwd).
"""
import argparse, hashlib, json, os, re, shlex, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = "scripts/gen_rater.py"
DEPS = ["src/gpulock.py", "src/common.py", "src/b8p0_lib.py", "src/prompts_b8p0.py", "src/b8p0_sandbox.py"]
STATES = ("held", "pending", "running", "done", "failed", "skipped", "cancelled")


def rel(path):
    a = os.path.abspath(path)
    return os.path.relpath(a, ROOT) if a.startswith(ROOT + os.sep) else a


def pin(path, root):
    with open(os.path.join(root, path), "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()
    return f"(echo {shlex.quote(f'{h}  {path}')} | shasum -a 256 -c || exit 1)"


def main(argv=None, queue=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("jid")
    ap.add_argument("est_min", type=float)
    a = ap.parse_args(argv)
    queue = queue or os.path.join(ROOT, "queue")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", a.jid):
        raise SystemExit(f"bad job id {a.jid!r}")
    for s in STATES:
        if os.path.exists(os.path.join(queue, s, a.jid + ".json")):
            raise SystemExit(f"refusing: job {a.jid} already exists in queue/{s}")
    inp, out = rel(a.input), rel(a.output)
    meta = out + ".meta.json"
    for p in (out, meta):
        if os.path.lexists(os.path.join(ROOT, p)):
            raise SystemExit(f"refusing: {p} already exists")
    pins = [pin(p, ROOT) for p in [SCRIPT, *DEPS, inp]]
    run = f".venv/bin/python {SCRIPT} {shlex.quote(inp)} {shlex.quote(out)}"
    spec = dict(
        id=a.jid, priority=50, deps=[], cmd=" && ".join(pins + [run]), log=f"results/{a.jid}.log", est_min=a.est_min,
        gpu=True, expect=[out, meta], outputs=[],
        decision_rule="Secondary LLM rater (prereg amendment): generation only; no rating is parsed and no bar is read here.",
        added=time.strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)",
        notes=["HELD: main sets the priority (50 is a placeholder) and moves it to pending/.",
               "The runner commits expected outputs that git does not ignore: keep the output in an ignored path if private."])
    os.makedirs(os.path.join(queue, "held"), exist_ok=True)
    path = os.path.join(queue, "held", a.jid + ".json")
    with open(path, "x") as f:
        json.dump(spec, f, indent=2)
        f.write("\n")
    print(path)
    return 0


if __name__ == "__main__":
    main()
