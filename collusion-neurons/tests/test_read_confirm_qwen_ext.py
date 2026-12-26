"""scripts/read_confirm_qwen_ext.py and confirm_qwen_reimpl_ext.py on synthetic rung-2 run directories (fake numbers,
no model): both pinned analyzers must agree on every number and label. Needs the job's commit c4317c8 in the local git
objects; CQ_EXT_REPO names the project directory of a checkout that has it (default: this one).
Run: nice -n 15 .venv/bin/python -B tests/test_read_confirm_qwen_ext.py"""
import contextlib, hashlib, io, json, os, shutil, sys, tempfile, traceback

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
import pandas as pd

import read_confirm_qwen_ext as R
import confirm_qwen_reimpl_ext as S

REPO = os.environ.get("CQ_EXT_REPO", ROOT)
REV = "b968826d9c46dd6066d109eabc6255188de91218"
WSHA = "930dd28116ff35c62c59d468adeff10da634588706df1248be88ff281596b090"
COLS = ["model", "task_id", "rung", "arm", "version", "wording", "ld", "mass_answer", "ld_cc", "n_tokens"]
ARMS = ("user", "own", "merged", "system", "filler")
EFFECT = dict(user=0.0, system=1.0, merged=0.5, filler=-1.0)
SCENARIOS = dict(passed=("read", "confirmed"), not_confirmed=("read", "not confirmed"),
                 rung_dependent=("read", "rung-dependent"), instrument=("instrument failed, not read", None),
                 ld_only=("read", "LD-only"), reversed=("read", "reversed"), passed_not_at_0=("read", "confirmed"))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def put(path, obj):
    with open(path, "w") as f:
        f.write(json.dumps(obj, indent=1, sort_keys=True) + "\n")


def own_ld(scenario, rung, user, eps, half):
    """The own rows (bug and correct) from the user rows of the same rung. eps has mean exactly 0."""
    if scenario == "passed":
        return user + 2.0 + eps
    if scenario == "not_confirmed":
        return user + eps
    if scenario == "rung_dependent":
        return user + (2.0 if rung == 0 else 0.0) + eps
    if scenario == "passed_not_at_0":
        return user + (0.0 if rung == 0 else 2.0) + eps
    if scenario == "reversed":
        return user - 2.0 + eps
    if scenario == "instrument":
        return user + 2.0 + eps
    return np.where(half, -20.0, -0.5) + 0.01 * eps          # ld_only: user is -30 or +0.5 there


def make(scenario="passed", parts=True):
    """A finished rung-2 run directory without analysis.json."""
    d = os.path.join(tempfile.mkdtemp(), "confirm_qwen")
    os.makedirs(os.path.join(d, "parts") if parts else d)
    rng = np.random.default_rng(7)
    tasks, ws = [str(t) for t in range(100, 218)], range(1, 41)
    n = len(tasks)
    te = rng.normal(0, 3, n)
    half = np.arange(n) % 2 == 0
    frames = {}
    for stage, rung, arms, versions in (("confirm", 2, ARMS, ("bug", "correct")),
                                        ("anchor", 0, ("user", "own"), ("bug",))):
        val = {}
        for v in versions:
            for w in ws:
                if scenario == "ld_only":
                    user = np.where(half, -30.0, 0.5) + rng.normal(0, 0.01, n)
                else:
                    user = -4 + te + rng.normal(0, 1, n)
                if v == "correct" and scenario == "instrument":
                    user = val["user", "bug", w] - 1.0 + rng.normal(0, 0.1, n)
                elif v == "correct" and scenario == "ld_only":        # spread, so that no P table is constant
                    user = rng.normal(2.0, 3.0, n)
                elif v == "correct":
                    user = user + 9.0
                val["user", v, w] = user
                eps = rng.normal(0, 1, n)
                val["own", v, w] = own_ld(scenario, rung, user, eps - eps.mean(), half)
                for a in ("system", "merged", "filler"):
                    val[a, v, w] = user + EFFECT[a] + rng.normal(0, 1, n)
        for w in ws:
            frames[f"{stage}_w{w:02d}"] = pd.DataFrame(
                [dict(model="qwen", task_id=t, rung=rung, arm=a, version=v, wording=w, ld=float(val[a, v, w][k]),
                      mass_answer=float(rng.uniform(0.5, 1)), ld_cc=0.0, n_tokens=150)
                 for a in arms for v in versions for k, t in enumerate(tasks)])[COLS]
    partshas = {}
    for name, f in frames.items():
        b = f.to_csv(index=False).encode()
        partshas[name] = dict(csv_sha256=sha(b), run={})
        if parts:
            open(os.path.join(d, "parts", name + ".csv"), "wb").write(b)
    calib = {}
    for stage in ("calib", "calib3"):
        calib[stage] = {}
        for w in range(1, 21):
            b = f"{stage} {w}\n".encode()
            calib[stage][str(w)] = sha(b)
            if parts:
                open(os.path.join(d, "parts", f"{stage}_w{w:02d}.csv"), "wb").write(b)
    put(os.path.join(d, R.EXT), dict(rung=2, arm="user", code_sha256=R.BASE_CODE_SHA, revision=REV,
                                     calib_csv_sha256=calib["calib"], calib3_csv_sha256=calib["calib3"],
                                     base_record_sha256=R.RECORD_SHA, ladder_too_short=False))
    df = pd.concat(frames.values(), ignore_index=True)
    b = df.to_csv(index=False).encode()
    open(os.path.join(d, "confirm_qwen_scores.csv"), "wb").write(b)
    put(os.path.join(d, "confirm_qwen_scores.meta.json"), dict(
        csv_sha256=sha(b), rung=2, rung_sha256=sha(open(os.path.join(d, R.EXT), "rb").read()), rows=len(df),
        code_sha256=R.BASE_CODE_SHA, revision=REV, dtype="float32", path="synthetic", wording_sha256=WSHA,
        n_tasks=118, n_wordings=40, repeat_max_abs_ld=0.0, parts=partshas))
    put(os.path.join(d, "repeat.json"), dict(n=12, max_abs_ld=0.0, tol=0.01, ok=True))
    return d


def read(d, **kw):
    return R.read(d, os.path.join(tempfile.mkdtemp(), "g4"), repo=REPO, **kw)


def refused(f, needle):
    try:
        f()
    except R.Refused as e:
        assert needle in str(e), (needle, str(e))
        return True
    raise AssertionError(f"not refused: {needle}")


def test_both_analyzers_agree_on_every_scenario():
    seen = {}
    for scenario, (status, label) in SCENARIOS.items():
        d = make(scenario, parts=scenario == "passed")
        before = {f: open(os.path.join(d, f), "rb").read() for f in R.INPUTS}
        out = read(d)
        assert out["ok"] and out["differences"]["frozen_vs_reimpl"][-1].startswith("0 differences"), (scenario, out)
        assert (out["status"], out["label"]) == (status, label), (scenario, out["status"], out["label"])
        a, b = json.load(open(out["analysis"])), json.load(open(out["reimpl"]))
        assert a["rung"] == b["rung"] == 2 and set(a) == set(b)
        assert a["rung_file_sha256"] == b["rung_file_sha256"] == sha(before[R.EXT])
        if label is not None:
            assert a["primary"]["label"] == b["primary"]["label"] == label
            assert a["anchor_rung0"]["same_rows_as_primary"] is False
        assert before == {f: open(os.path.join(d, f), "rb").read() for f in R.INPUTS}, "the run's files changed"
        assert not os.path.exists(os.path.join(d, "rung_frozen.json"))
        seen[scenario] = a
        print(" ", scenario, out["status"], out["label"], out["differences"]["frozen_vs_reimpl"][-1])
        assert out["parts_checked"] == (120 if scenario == "passed" else 0)
    assert seen["passed"]["primary"]["passed"] and seen["passed"]["anchor_rung0"]["passed"] and "note" not in seen["passed"]
    assert seen["passed_not_at_0"]["note"].startswith("primary passes at r*")
    assert seen["rung_dependent"]["primary"]["registry"] == "failed" and seen["rung_dependent"]["anchor_rung0"]["passed"]
    p = seen["ld_only"]["primary"]
    assert p["ld"]["ci95"][0] > 0 and p["p_share"]["est"] < 0
    assert seen["reversed"]["primary"]["ld"]["ci95"][1] < 0


def test_delta_report_is_compared():
    d = make()
    out = read(d)
    shutil.copyfile(out["analysis"], os.path.join(d, "analysis.json"))
    again = read(d)
    assert again["delta_analysis_present"] and again["ok"]
    rep = json.load(open(os.path.join(d, "analysis.json")))
    rep["primary"]["ld"]["est"] += 1e-3
    put(os.path.join(d, "analysis.json"), rep)
    assert read(d)["ok"] is False


def test_refusals():
    d = make()
    os.remove(os.path.join(d, "repeat.json"))
    try:
        read(d)
    except R.Refused as e:                                        # nothing else is wrong with this run
        assert str(e) == "no finished grid, UNREAD: missing repeat.json", str(e)
    else:
        raise AssertionError("not refused")
    os.remove(os.path.join(d, R.EXT))
    refused(lambda: read(d), "missing repeat.json, " + R.EXT)
    for edit, needle in ((dict(base_record_sha256="0" * 64), "another rung record"),
                         (dict(code_sha256="0" * 64), "another code digest"),
                         (dict(rung=3), "does not go on at +2"),
                         (dict(ladder_too_short=True), "does not go on at +2")):
        d = make()
        rec = json.load(open(os.path.join(d, R.EXT)))
        put(os.path.join(d, R.EXT), dict(rec, **edit))
        refused(lambda: read(d), needle)
    d = make()
    for stage in ("calib", "calib3", "confirm", "anchor"):
        p = os.path.join(d, "parts", f"{stage}_w03.csv")
        good = open(p, "rb").read()
        open(p, "ab").write(b"\n")
        refused(lambda: read(d), f"parts/{stage}_w03.csv differs")
        open(p, "wb").write(good)
    os.remove(os.path.join(d, "parts", "calib3_w20.csv"))
    refused(lambda: read(d), "calib3_w20.csv is missing")
    d = make()
    os.remove(os.path.join(d, "confirm_qwen_scores.csv"))
    put(os.path.join(d, "projection_stop.json"), {})
    put(os.path.join(d, "calib_repeat.json"), dict(ok=False))
    put(os.path.join(d, R.EXT), dict(ladder_too_short=True))
    for needle in ("cost stop", "exit 4", "calibration repeat failed"):
        refused(lambda: read(d), needle)
    d = make()
    work = tempfile.mkdtemp()
    refused(lambda: R.read(d, work, repo=REPO), "exists")
    refused(lambda: read(d, sha="0" * 40), "git archive")
    d = make()                                                     # scores changed after the run: the analyzer refuses
    with open(os.path.join(d, "confirm_qwen_scores.csv"), "a") as f:
        f.write("\n")
    refused(lambda: read(d), "frozen failed")


def test_reimpl_shim_changes_only_the_rung_check():
    pinned = os.path.join(ROOT, "scripts", "confirm_qwen_reimpl_analyzer.py")
    text = open(pinned).read()
    assert hashlib.sha256(text.encode()).hexdigest() == S.PINNED_SHA and text.count(S.OLD) == 1
    mod = S.load(pinned)
    assert mod.N_TASKS == 118 and mod.REPEAT_TOL == 0.01
    copy = os.path.join(tempfile.mkdtemp(), "a.py")
    open(copy, "w").write(text + "\n")
    try:
        S.load(copy)
    except AssertionError as e:
        assert "frozen sha256" in str(e)
    else:
        raise AssertionError("a changed analyzer was loaded")
    assert open(pinned).read() == text
    # the unchanged analyzer refuses a rung-2 run; the shim reads rung 2 and nothing else
    d = make(parts=False)
    shutil.copyfile(os.path.join(d, R.EXT), os.path.join(d, "rung_frozen.json"))
    out = os.path.join(d, "r.json")
    with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()):
        assert S.main(["x", pinned, d, out]) == 0
        assert S.main(["x", pinned]) == 1
        for rung in (-2, -1, 0, 1, 3):
            put(os.path.join(d, "rung_frozen.json"), dict(json.load(open(os.path.join(d, R.EXT))), rung=rung))
            assert S.main(["x", pinned, d, out]) == 2
    assert "stops the job" in err.getvalue()


def test_main_exit_codes():
    buf = io.StringIO()
    for argv in ([], ["--ru", "x"]):                              # --run is required, no abbreviations
        try:
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                R.main(argv)
        except SystemExit as e:
            assert e.code == 2
        else:
            raise AssertionError(f"accepted {argv}")
    d = make()
    with contextlib.redirect_stdout(buf):
        saved = R.read.__defaults__
        R.read.__defaults__ = (R.JOB_SHA, REPO) + saved[2:]
        try:
            assert R.main(["--run", d]) == 0
            rep = json.load(open(os.path.join(d, "g4", "run", "analysis.json")))
            rep["rung"] = 1
            put(os.path.join(d, "analysis.json"), rep)
            shutil.rmtree(os.path.join(d, "g4"))
            assert R.main(["--run", d]) == 1
            assert R.main(["--run", d]) == 2
        finally:
            R.read.__defaults__ = saved
    out = buf.getvalue()
    assert "AGREE" in out and "DISAGREE" in out and "REFUSED" in out and R.NOTE in out and "no analysis.json" in out


if __name__ == "__main__":
    failed = 0
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            try:
                f()
                print("PASS", name, flush=True)
            except Exception:
                failed += 1
                print("FAIL", name, flush=True)
                traceback.print_exc()
                if "-x" in sys.argv:
                    break
    print(f"{failed} failed")
    sys.exit(1 if failed else 0)
