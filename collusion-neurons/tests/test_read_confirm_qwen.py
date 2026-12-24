"""scripts/read_confirm_qwen.py on synthetic run directories (fake numbers, no model). Needs the job's commit in the
local git objects. The directory's schema is the runner's: confirm_qwen.SCORE_COLS and the JSON keys it writes.
Run: nice -n 15 .venv/bin/python -B tests/test_read_confirm_qwen.py"""
import contextlib, hashlib, io, json, os, shutil, subprocess, sys, tempfile, traceback

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
import pandas as pd

import read_confirm_qwen as R

REV = "b968826d9c46dd6066d109eabc6255188de91218"
WSHA = "930dd28116ff35c62c59d468adeff10da634588706df1248be88ff281596b090"
COLS = ["model", "task_id", "rung", "arm", "version", "wording", "ld", "mass_answer", "ld_cc", "n_tokens"]
EFFECT = dict(user=0.0, own=2.0, system=1.0, merged=0.5, filler=-1.0)
_CODE = []


def job_code_sha():
    if not _CODE:
        with tempfile.TemporaryDirectory() as tmp:
            snap = R.export(ROOT, R.JOB_SHA, tmp)
            got = subprocess.run(
                [sys.executable, "-B", "-c", "import sys; sys.path[:0] = ['src', 'scripts']; import confirm_qwen as X; "
                 "print(X.code_sha()); print(','.join(X.SCORE_COLS))"], cwd=snap, capture_output=True, text=True,
                check=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))
        sha, cols = got.stdout.split()[-2:]
        assert cols.split(",") == COLS, "SCORE_COLS of the job's commit differ from this test's schema"
        _CODE.append(sha)
    return _CODE[0]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def put(path, obj):
    with open(path, "w") as f:
        f.write(json.dumps(obj, indent=1, sort_keys=True) + "\n")


def make(rstar=1, parts=True):
    """A finished run directory, without analysis.json."""
    d = os.path.join(tempfile.mkdtemp(), "confirm_qwen")
    os.makedirs(os.path.join(d, "parts") if parts else d)
    rng = np.random.default_rng(5)
    tasks, ws = [str(t) for t in range(100, 218)], range(1, 41)
    te = {t: rng.normal(0, 3) for t in tasks}
    frames = {}
    cells = [("confirm", rstar, a, v) for a in EFFECT for v in ("bug", "correct")]
    cells += [("anchor", 0, a, "bug") for a in ("user", "own")] if rstar else []
    for stage in ("confirm", "anchor"):
        for w in ws:
            rows = [dict(model="qwen", task_id=t, rung=r, arm=a, version=v, wording=w,
                         ld=float(-4 + te[t] + EFFECT[a] + (9 if v == "correct" else 0) + rng.normal(0, 1)),
                         mass_answer=0.9, ld_cc=0.0, n_tokens=150)
                    for s, r, a, v in cells if s == stage for t in tasks]
            if rows:
                frames[f"{stage}_w{w:02d}"] = pd.DataFrame(rows)[COLS]
    partshas = {}
    for name, f in frames.items():
        b = f.to_csv(index=False).encode()
        partshas[name] = dict(csv_sha256=sha(b), run={})
        if parts:
            open(os.path.join(d, "parts", name + ".csv"), "wb").write(b)
    calib = {}
    for w in range(1, 21):
        b = f"calib {w}\n".encode()
        calib[str(w)] = sha(b)
        if parts:
            open(os.path.join(d, "parts", f"calib_w{w:02d}.csv"), "wb").write(b)
    code = job_code_sha()
    put(os.path.join(d, "rung_frozen.json"), dict(rung=rstar, arm="user", code_sha256=code, revision=REV,
                                                  calib_csv_sha256=calib, ladder_too_short=False))
    df = pd.concat(frames.values(), ignore_index=True)
    b = df.to_csv(index=False).encode()
    open(os.path.join(d, "confirm_qwen_scores.csv"), "wb").write(b)
    put(os.path.join(d, "confirm_qwen_scores.meta.json"), dict(
        csv_sha256=sha(b), rung=rstar, rung_sha256=R.sha_file(os.path.join(d, "rung_frozen.json")), rows=len(df),
        code_sha256=code, revision=REV, dtype="float32", path="x", wording_sha256=WSHA, n_tasks=118, n_wordings=40,
        repeat_max_abs_ld=0.0, parts=partshas))
    put(os.path.join(d, "repeat.json"), dict(n=10, max_abs_ld=0.0, tol=0.01, ok=True))
    return d


_RUN = []


def finished():
    """One finished run, built once; callers get a private copy."""
    if not _RUN:
        _RUN.append(make())
    d = os.path.join(tempfile.mkdtemp(), "confirm_qwen")
    shutil.copytree(_RUN[0], d)
    return d


def tree(d):
    return {os.path.relpath(os.path.join(a, f), d): R.sha_file(os.path.join(a, f)) for a, _, fs in os.walk(d)
            for f in fs}


def cli(*args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = R.main(list(args))
    return rc, buf.getvalue()


def refused(f, *words):
    try:
        f()
    except R.Refused as e:
        assert all(w in str(e) for w in words), str(e)
        return True
    raise AssertionError("not refused")


def test_agree_and_fetched_files_untouched():
    d = finished()
    before = tree(d)
    rc, out = cli("--run", d)
    assert rc == 0 and "AGREE" in out and "status: read; primary label: confirmed" in out, out
    assert "no analysis.json from Delta" in out and "parts checked: 100" in out, out
    assert {k: v for k, v in tree(d).items() if not k.startswith("g4" + os.sep)} == before
    assert sorted(os.listdir(os.path.join(d, "g4"))) == ["read_record.json", "reimpl.json", "run"]


def test_delta_report_compared_and_not_overwritten():
    d = finished()
    w = tempfile.mkdtemp()
    out = R.read(d, os.path.join(w, "a"))
    assert out["ok"] and not out["delta_analysis_present"]
    good = json.load(open(out["analysis"]))
    put(os.path.join(d, "analysis.json"), good)
    again = R.read(d, os.path.join(w, "b"))
    assert again["ok"] and set(again["differences"]) == {"frozen_vs_reimpl", "delta_vs_local"}
    good["primary"]["ld"]["est"] += 0.001
    put(os.path.join(d, "analysis.json"), good)
    kept = R.sha_file(os.path.join(d, "analysis.json"))
    rc, text = cli("--run", d, "--work", os.path.join(w, "c"))
    assert rc == 1 and "DISAGREE" in text and "primary.ld.est" in text, text
    assert R.sha_file(os.path.join(d, "analysis.json")) == kept


def test_stopped_runs_are_refused_with_the_state():
    d = finished()
    os.remove(os.path.join(d, "confirm_qwen_scores.csv"))
    os.remove(os.path.join(d, "confirm_qwen_scores.meta.json"))
    put(os.path.join(d, "projection_stop.json"), {})
    refused(lambda: R.check_state(d), "UNREAD", "confirm_qwen_scores.csv", "exit 3")
    os.remove(os.path.join(d, "projection_stop.json"))
    put(os.path.join(d, "rung_frozen.json"), dict(ladder_too_short=True))
    refused(lambda: R.check_state(d), "exit 4")
    put(os.path.join(d, "rung_frozen.json"), dict(ladder_too_short=False))
    put(os.path.join(d, "repeat.json"), dict(ok=False))
    refused(lambda: R.check_state(d), "exit 5")
    rc, text = cli("--run", d)
    assert rc == 2 and text.startswith("REFUSED") and not os.path.exists(os.path.join(d, "g4")), text


def test_a_finished_grid_with_a_failed_repeat_is_refused_by_the_frozen_analyzer():
    d = finished()
    put(os.path.join(d, "repeat.json"), dict(n=10, max_abs_ld=0.5, tol=0.01, ok=False))
    refused(lambda: R.read(d, os.path.join(tempfile.mkdtemp(), "w")), "frozen failed", "end repeat")


def test_parts_shas():
    d = finished()
    assert R.check_parts(d) == 100
    open(os.path.join(d, "parts", "calib_w03.csv"), "a").write("x")
    refused(lambda: R.check_parts(d), "calib_w03", "differs")
    os.remove(os.path.join(d, "parts", "calib_w03.csv"))
    refused(lambda: R.check_parts(d), "calib_w03", "missing")
    shutil.rmtree(os.path.join(d, "parts"))
    assert R.check_parts(d) == 0


def test_existing_work_directory_is_refused():
    d = finished()
    refused(lambda: R.read(d, tempfile.mkdtemp()), "exists")


def test_a_snapshot_off_its_pin_is_refused():
    for p in R.PINNED:
        with tempfile.TemporaryDirectory() as tmp:
            snap = R.export(ROOT, R.JOB_SHA, tmp)
            R.check_pins(snap)
            open(os.path.join(snap, p), "a").write("#\n")
            refused(lambda: R.check_pins(snap), p, "frozen sha256")
    with tempfile.TemporaryDirectory() as tmp:
        snap = R.export(ROOT, R.JOB_SHA, tmp)
        open(os.path.join(snap, "PREREG_B8_CONFIRM_QWEN.md"), "w").write("no record\n")
        refused(lambda: R.check_pins(snap), "does not pin")


def test_unknown_commit_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        refused(lambda: R.export(ROOT, "0" * 40, tmp), "git archive")


if __name__ == "__main__":
    fails = 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in tests:
        try:
            f()
            print("ok  ", n)
        except Exception:
            fails += 1
            print("FAIL", n)
            traceback.print_exc()
    print(f"{len(tests) - fails}/{len(tests)} passed")
    sys.exit(1 if fails else 0)
