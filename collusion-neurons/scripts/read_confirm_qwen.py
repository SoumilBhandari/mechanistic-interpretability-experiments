"""G4 read of the Qwen CONFIRM outputs (PREREG_B8_CONFIRM_QWEN.md), CPU only. Not frozen: it only runs the frozen
analyzers and compares them.

  .venv/bin/python -B scripts/read_confirm_qwen.py --run results/cloud/confirm_qwen

Why a wrapper: src/confirm_qwen.py's analyzer refuses outputs unless the code digest of the modules it imports equals
the job's. src/multimodel_owntest.py (one of them) changed after the job's commit, so `analyze` run from main fails
with "rung file differs". This script exports src/ and scripts/ of the job's commit, checks the frozen sha256 pins of
that commit's PREREG, and runs the frozen analyzer and the independent reimplementation from there.
The fetched files are not changed: the frozen analyzer runs on a copy (it would overwrite the job's analysis.json).

Exit 0: every comparison agrees. 1: a comparison differs (the read is blocked). 2: refused (nothing to read, or a check
failed).
"""
import argparse, hashlib, io, json, os, re, shutil, subprocess, sys, tarfile, tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOB_SHA = "c4317c818626473c01087625ca793b11d3885659"          # Delta job 25615723
INPUTS = ("confirm_qwen_scores.csv", "confirm_qwen_scores.meta.json", "repeat.json", "rung_frozen.json")
PINNED = ("src/confirm_qwen.py", "scripts/confirm_qwen_reimpl_analyzer.py", "scripts/tci_fixed.py")


class Refused(Exception):
    pass


def sha_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def need(cond, msg):
    if not cond:
        raise Refused(msg)


def check_state(run):
    """Refuse, naming the job's state, unless the grid finished."""
    stop = os.path.join(run, "projection_stop.json")
    have = [n for n in INPUTS if os.path.isfile(os.path.join(run, n))]
    if len(have) != len(INPUTS):
        why = ["missing " + ", ".join(sorted(set(INPUTS) - set(have)))]
        if os.path.isfile(stop):
            why.append("projection_stop.json present (exit 3: cost stop)")
        rung = os.path.join(run, "rung_frozen.json")
        if os.path.isfile(rung):
            with open(rung) as f:
                if json.load(f).get("ladder_too_short"):
                    why.append("ladder too short (exit 4)")
        rep = os.path.join(run, "repeat.json")
        if os.path.isfile(rep):
            with open(rep) as f:
                if not json.load(f).get("ok"):
                    why.append("end repeat failed (exit 5)")
        raise Refused("no finished grid, UNREAD: " + "; ".join(why))


def check_parts(run):
    """If parts/ was fetched: every part CSV equals the sha recorded by the run. -> number checked."""
    if not os.path.isdir(os.path.join(run, "parts")):
        return 0
    with open(os.path.join(run, "confirm_qwen_scores.meta.json")) as f:
        want = {k: v["csv_sha256"] for k, v in json.load(f)["parts"].items()}
    with open(os.path.join(run, "rung_frozen.json")) as f:
        want.update({f"calib_w{int(w):02d}": s for w, s in json.load(f)["calib_csv_sha256"].items()})
    for name, sha in sorted(want.items()):
        path = os.path.join(run, "parts", name + ".csv")
        need(os.path.isfile(path), f"parts/{name}.csv is missing (parts/ was fetched only in part)")
        need(sha_file(path) == sha, f"parts/{name}.csv differs from the sha the run recorded")
    return len(want)


def export(repo, sha, dest):
    """src/, scripts/ and the PREREG of commit `sha` -> dest. Returns the project directory inside dest."""
    top = subprocess.run(["git", "-C", repo, "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True)
    top = top.stdout.strip()
    pre = os.path.relpath(os.path.realpath(repo), os.path.realpath(top))
    pre = "" if pre == "." else pre + "/"
    paths = [pre + p for p in ("src", "scripts", "PREREG_B8_CONFIRM_QWEN.md")]
    got = subprocess.run(["git", "-C", top, "archive", sha, *paths], capture_output=True)
    need(got.returncode == 0, f"git archive {sha} failed: {got.stderr.decode().strip()}")
    with tarfile.open(fileobj=io.BytesIO(got.stdout)) as t:
        t.extractall(dest, filter="data")
    return os.path.join(dest, pre)


def check_pins(snap):
    """The three analyzer files of the snapshot equal the sha256 in its PREREG freeze record."""
    with open(os.path.join(snap, "PREREG_B8_CONFIRM_QWEN.md")) as f:
        pins = {p: s for s, p in re.findall(r"^([0-9a-f]{64})  (\S+)$", f.read(), re.M)}
    for p in PINNED:
        need(p in pins, f"the PREREG's freeze record does not pin {p}")
        need(sha_file(os.path.join(snap, p)) == pins[p], f"{p} at the job's commit differs from its frozen sha256")


def step(args, name, log):
    got = subprocess.run(args, capture_output=True, text=True)
    log[name] = dict(rc=got.returncode, stdout=got.stdout[-2000:], stderr=got.stderr[-2000:])
    need(got.returncode == 0, f"{name} failed (exit {got.returncode}): {got.stderr.strip()[-600:]}")


def read(run, work, sha=JOB_SHA, repo=ROOT, py=sys.executable):
    """-> dict(ok, differences, status, label, ...). Raises Refused."""
    run, work = os.path.abspath(run), os.path.abspath(work)
    check_state(run)
    need(not os.path.exists(work), f"{work} exists: remove it or pass another --work")
    n_parts = check_parts(run)
    copy = os.path.join(work, "run")
    mine, other = os.path.join(copy, "analysis.json"), os.path.join(work, "reimpl.json")
    log = {}
    with tempfile.TemporaryDirectory() as tmp:           # the snapshot is not kept: WORK holds data and reports only
        snap = export(repo, sha, tmp)
        check_pins(snap)
        os.makedirs(copy)
        for n in INPUTS:
            shutil.copyfile(os.path.join(run, n), os.path.join(copy, n))
        step([py, "-B", os.path.join(snap, "src", "confirm_qwen.py"), "analyze", "--out", copy], "frozen", log)
        step([py, "-I", "-B", os.path.join(snap, "scripts", "confirm_qwen_reimpl_analyzer.py"), copy, other],
             "reimpl", log)
    pairs = dict(frozen_vs_reimpl=(mine, other))
    delta = os.path.join(run, "analysis.json")
    if os.path.isfile(delta):
        pairs["delta_vs_local"] = (delta, mine)
    # the comparator is not pinned in the PREREG: take the working copy
    compare = os.path.join(repo, "scripts", "confirm_qwen_compare.py")
    differences = {}
    for name, (a, b) in pairs.items():
        got = subprocess.run([py, "-B", compare, a, b], capture_output=True, text=True)
        need(got.returncode in (0, 1), f"compare {name} could not run: {got.stdout}{got.stderr}")
        differences[name] = got.stdout.strip().splitlines()
    with open(mine) as f:
        res = json.load(f)
    ok = all(v[-1].startswith("0 differences") for v in differences.values())
    out = dict(ok=ok, job_sha=sha, parts_checked=n_parts, delta_analysis_present="delta_vs_local" in pairs,
               differences=differences, status=res["status"], label=res.get("primary", {}).get("label"),
               analysis=mine, reimpl=other, inputs={n: sha_file(os.path.join(run, n)) for n in INPUTS})
    with open(os.path.join(work, "read_record.json"), "w") as f:
        json.dump(dict(out, log=log), f, indent=1)
        f.write("\n")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--run", required=True, help="directory holding the fetched results/cloud/confirm_qwen/ files")
    ap.add_argument("--work", help="new directory for the input copy and reports (default RUN/g4)")
    ap.add_argument("--sha", default=JOB_SHA, help="the job's commit")
    a = ap.parse_args(argv)
    try:
        out = read(a.run, a.work or os.path.join(a.run, "g4"), a.sha)
    except Refused as e:
        print(f"REFUSED: {e}")
        return 2
    for name, lines in out["differences"].items():
        print(f"{name}: " + "\n  ".join(lines))
    if not out["delta_analysis_present"]:
        print("note: no analysis.json from Delta to compare with")
    print(f"parts checked: {out['parts_checked']}")
    print(f"status: {out['status']}; primary label: {out['label']}")
    print(f"frozen report: {out['analysis']}\nreimplementation report: {out['reimpl']}")
    print("AGREE" if out["ok"] else "DISAGREE: the read is blocked (PREREG)")
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
