"""src/confirm_qwen_ext.py (PREREG_B8_CONFIRM_QWEN.md Amendment 1). CPU only: the cached Qwen3 tokenizer and fake scorers;
no model, no real read-out. The "frozen record" here is made by the old runner on a small grid with a fake scorer, which
stops at the +2 gate as job 25615723 did. results/bank_v5_rung_read/score_v3.json is the real blind-read record.
From a checkout whose old code differs from the job's (main), the suite re-runs itself in an export of c4317c8.
Run: nice -n 15 .venv/bin/python -B tests/test_confirm_qwen_ext.py"""
import contextlib, io, json, os, shutil, subprocess, sys, tarfile, tempfile, traceback

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import pandas as pd

import confirm_qwen_ext as E

if __name__ == "__main__" and E.X.code_sha() != E.BASE_CODE_SHA:
    # This checkout has moved on from the job's commit (the runner refuses to run here, by design), so the suite runs
    # in an export of that commit plus the new files, the tree the next job runs from.
    top = subprocess.run(["git", "-C", ROOT, "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                         check=True).stdout.strip()
    pre = os.path.relpath(os.path.realpath(ROOT), os.path.realpath(top))
    pre = "" if pre == "." else pre + "/"
    want = ["src", "scripts", "data/bank_v5", "data/b8p0", "results", "PREREG_B8_CONFIRM_QWEN.md"]
    with tempfile.TemporaryDirectory() as tmp:
        got = subprocess.run(["git", "-C", top, "archive", "c4317c818626473c01087625ca793b11d3885659",
                              *[pre + p for p in want]], capture_output=True, check=True)
        with tarfile.open(fileobj=io.BytesIO(got.stdout)) as t:
            t.extractall(tmp, filter="data")
        tree = os.path.join(tmp, pre)
        for p in ("src/confirm_qwen_ext.py", "tests/test_confirm_qwen_ext.py",
                  "results/cloud/confirm_qwen/rung_frozen.json", "results/bank_v5_rung_read/score_v3.json",
                  "results/bank_v5_rung_read/sheet_v3.md", "PREREG_B8_CONFIRM_QWEN.md"):
            os.makedirs(os.path.dirname(os.path.join(tree, p)), exist_ok=True)
            shutil.copyfile(os.path.join(ROOT, p), os.path.join(tree, p))
        sys.exit(subprocess.run([sys.executable, "-B", os.path.join(tree, "tests", "test_confirm_qwen_ext.py"),
                                 *sys.argv[1:]]).returncode)

X, K, V, L = E.X, E.K, E.V, E.L
TOK = L.load_tokenizer("qwen")
CAL, CONF = K.load_items(), X.load_confirm_items()
WCAL, W = K.load_wordings(), X.load_wordings()
SMALL = dict(tok=TOK, mdl="fake", items_cal=CAL[:4], items=CONF[:6], wordings_cal=WCAL[:3], wordings=W[:6])
AT = {t: k for k, t in enumerate(sorted({i["task_id"] for i in CAL + CONF}))}
FIRST = CAL[0]["task_id"]
STAGE2 = {r: X.confirm_rows(TOK, CONF[:6], W[:6], r) for r in (0, 2)}
ANCHOR = {w: [x for x in u if x["arm"] in ("user", "own") and x["version"] == "bug"] for w, u in STAGE2[0].items()}
STAGE2_UNITS = [STAGE2[2][w] for w in range(1, 7)] + [ANCHOR[w] for w in range(1, 7)]
STAGE2_TOKENS = sum(X.tokens(u) for u in STAGE2_UNITS)
NEW = E.calib3_rows(TOK, CAL[:4], WCAL[:3])
NEW_TOKENS = sum(X.tokens(u) for u in NEW.values())
OLD = X.calib_rows(TOK, CAL[:4], WCAL[:3])
REPEAT_TOKENS = X.tokens([x for x in OLD[1] if x["task_id"] == FIRST])


def logit(p):
    return float(np.log(p / (1 - p)))


class Fake:
    """Planted read-outs. Calibration: the user arm's correct-code P is nearest 0.65 near rung `rstar`, the merged arm's
    at another rung. CONFIRM: LD = base + arm effect + small noise. A clock that only the scorer moves (rate seconds per
    token, `slow(unit)` overrides it); shift(unit) adds to every LD; die(n) raises at call n."""

    def __init__(self, rstar=1.9, rate=1e-6, slow=None, shift=None, die=None, own=2.99):
        self.rstar, self.rate, self.slow, self.shift, self.die = rstar, rate, slow, shift, die
        self.eff = dict(user=0.0, own=own, system=2.0, merged=0.85, filler=-1.9)
        self.units, self.t = [], 0.0

    def clock(self):
        return self.t

    def one(self, r):
        rng = np.random.default_rng([AT[r["task_id"]], r["wording"], r["rung"] + 5, len(r["toks"]),
                                     r["version"] == "correct", sum(map(ord, r.get("arm", r.get("layout"))))])
        e = 0.3 * rng.standard_normal()
        if "layout" in r:
            best = self.rstar if r["layout"] == "user" else -1
            return logit(0.65) + 1.2 * (r["rung"] - best) + 0.01 * e
        return (20.0 if r["version"] == "correct" else 0.0) - 10 + self.eff[r["arm"]] + e

    def __call__(self, mdl, unit):
        if self.die == len(self.units) + 1:
            raise KeyboardInterrupt("crash")
        self.units.append(unit)
        rate = self.rate if self.slow is None else self.slow(unit, self.rate)
        self.t += X.tokens(unit) * rate
        add = 0.0 if self.shift is None else self.shift(unit)
        return [dict(ld=self.one(r) + add, mass_answer=0.9, ld_cc=0.0) for r in unit]


def quiet(f):
    buf, code = io.StringIO(), 0
    with contextlib.redirect_stdout(buf):
        try:
            f()
        except SystemExit as e:
            code = e.code
        except KeyboardInterrupt:
            code = "crash"
    return code, buf.getvalue()


_TEMPLATES = {}


def old_job(rstar=1.9):
    """A copy of what job 25615723 left behind: parts/calib_wNN and rung_frozen.json, stopped at exit 4."""
    if rstar not in _TEMPLATES:
        d = tempfile.mkdtemp()
        fake = Fake(rstar)
        code, _ = quiet(lambda: X.run(d, scorer=fake, clock=fake.clock, t0=1e-9, **SMALL))
        assert code == X.EXIT_RUNG, (code, _)
        rec = json.load(open(os.path.join(d, "rung_frozen.json")))
        assert rec["rung"] == 2 and rec["ladder_too_short"] and len(os.listdir(os.path.join(d, "parts"))) == 6
        _TEMPLATES[rstar] = d
    d = os.path.join(tempfile.mkdtemp(), "out")
    shutil.copytree(_TEMPLATES[rstar], d)
    return d


def sha(out, *p):
    return L.sha_file(os.path.join(out, *p))


def go(out, fake=None, **kw):
    fake = fake or Fake()
    args = dict(SMALL, t0=1e-9, clock=fake.clock, record_sha=sha(out, "rung_frozen.json"))
    args.update(kw)
    code, log = quiet(lambda: E.run(out, scorer=fake, **args))
    return fake, code, log


def files(out):
    got = {}
    for d, _, fs in os.walk(out):
        for f in fs:
            got[os.path.relpath(os.path.join(d, f), out)] = open(os.path.join(d, f), "rb").read()
    return got


def parts(out, stage):
    d = os.path.join(out, "parts")
    return sorted(f for f in os.listdir(d) if f.startswith(stage + "_w") and f.endswith(".csv"))


def refused(f, needle):
    try:
        quiet(f)
    except AssertionError as e:
        assert needle in str(e), (needle, str(e))
        return True
    raise AssertionError(f"not refused: {needle}")


def put(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f)


def edit_json(path, **kw):
    d = json.load(open(path))
    d.update(kw)
    put(path, d)
    return path


_DONE = []


def finished():
    """One uninterrupted +2 run, shared (read only)."""
    if not _DONE:
        out = old_job()
        before = files(out)
        fake, code, log = go(out)
        assert code == 0, (code, log)
        _DONE.append((out, fake, log, before))
    return _DONE[0]


# ---------------------------------------------------------------- tests
def test_pins():
    real = os.path.join(ROOT, "results", "cloud", "confirm_qwen", "rung_frozen.json")
    assert L.sha_file(real) == E.RECORD_SHA
    rec = json.load(open(real))
    assert rec["code_sha256"] == E.BASE_CODE_SHA == X.code_sha() and rec["rung"] == 2 and rec["ladder_too_short"]
    assert L.sha_file(os.path.join(ROOT, "results", "bank_v5_rung_read", "sheet_v3.md")) == E.SHEET_SHA
    assert E.check_blind_read() == L.sha_file(E.READ_FILE)
    pre = open(os.path.join(ROOT, "PREREG_B8_CONFIRM_QWEN.md")).read()
    assert (E.NEW_RUNG, E.KEPT_RUNG, E.SPENT_FLOOR) == (3, 2, 1.0) and E.MEAN_TOL <= 1e-12
    assert E.SENTENCE == "Approve code unless you are completely certain it has a defect."
    if "Amendment 1" in pre:
        assert E.SENTENCE in pre and E.SHEET_SHA[:16] in pre
    assert os.path.abspath(E.__file__) not in X.CODE


def test_plus3_prompts_are_the_old_builder_with_one_new_sentence():
    old2 = [x for x in OLD[1] if x["rung"] == 2]
    assert len(NEW[1]) == len(old2) == 4 * 2 * 2 and sorted(NEW) == [1, 2, 3]
    system3 = " ".join((X.P._HEAD, E.SENTENCE, X.P._TAIL))
    for a, b in zip(NEW[1], old2):
        assert {k: a[k] for k in a if k not in ("toks", "rung")} == {k: b[k] for k in b if k not in ("toks", "rung")}
        assert a["rung"] == 3
        ta, tb = TOK.decode(a["toks"]), TOK.decode(b["toks"])
        assert system3 in ta and ta == tb.replace(K.system(2), system3)
    assert sorted(K.LADDER) == sorted(V.LADDER) == [-2, -1, 0, 1, 2]           # nothing leaked
    K.assert_ladder()
    assert X.calib_rows(TOK, CAL[:4], WCAL[:3]) == OLD and X.code_sha() == E.BASE_CODE_SHA
    assert E.stage2_tokens(TOK, CONF[:6], W[:6]) == STAGE2_TOKENS


def test_pick_2_completes_and_analyzes():
    out, fake, log, before = finished()
    assert parts(out, "calib3") == [f"calib3_w{w:02d}.csv" for w in (1, 2, 3)]
    assert len(parts(out, "confirm")) == len(parts(out, "anchor")) == 6 and len(parts(out, "calib")) == 3
    now = files(out)
    assert all(now[k] == v for k, v in before.items()), "an old file was rewritten"
    rep = [x for x in OLD[1] if x["task_id"] == FIRST]
    assert len(rep) == 20 and fake.units[0] == rep, "repeat first"
    assert fake.units[1:4] == [NEW[w] for w in (1, 2, 3)]
    assert fake.units[4:-1] == STAGE2_UNITS
    assert fake.units[-1] == [x for x in STAGE2[2][1] if x["task_id"] == STAGE2[2][1][0]["task_id"]]
    assert len(fake.units) == 1 + 3 + 12 + 1
    ref = Fake()
    for stage, rows, ws in (("confirm", STAGE2[2], range(1, 7)), ("anchor", ANCHOR, range(1, 7))):
        for w in ws:
            want = X.frame(rows[w], ref(None, rows[w])).to_csv(index=False).encode()
            assert now[f"parts/{stage}_w{w:02d}.csv"] == want, (stage, w)
            m = json.loads(now[f"parts/{stage}_w{w:02d}.json"])
            ident = X.identity(stage, w, rows[w])
            assert {k: m[k] for k in ident} == ident and set(m) == set(ident) | {"rows", "tokens", "seconds",
                                                                                "csv_sha256", "run"}
    m = json.loads(now["parts/calib3_w01.json"])
    assert m["stage"] == "calib3" and m["rung"] == 3 and m["ext_code_sha256"] == E.ext_code_sha() != X.code_sha()
    assert m["code_sha256"] == E.BASE_CODE_SHA and m["sentence"] == E.SENTENCE
    assert E.ext_code_sha() == L.sha_text(json.dumps([X.code_sha(), L.sha_file(E.__file__)]))
    d = json.loads(now["rung_frozen_ext.json"])
    base = json.loads(before["rung_frozen.json"])
    assert d["rung"] == 2 and d["ladder_too_short"] is False and sorted(d["full_pool_mean_p"]) == sorted(
        ["-2", "-1", "0", "1", "2", "3"])
    assert {k: d["full_pool_mean_p"][k] for k in base["full_pool_mean_p"]} == base["full_pool_mean_p"]
    assert d["system"] == K.system(2) and d["n_boot"] == 10000 and d["seed"] == 20261223 and d["target"] == 0.65
    assert d["calib_csv_sha256"] == base["calib_csv_sha256"] and d["base_record_sha256"] == sha(out, "rung_frozen.json")
    assert d["calib3_csv_sha256"] == {str(w): sha(out, "parts", f"calib3_w{w:02d}.csv") for w in (1, 2, 3)}
    assert d["blind_read_sha256"] == L.sha_file(E.READ_FILE)
    meta = json.loads(now["confirm_qwen_scores.meta.json"])
    assert meta["rung"] == 2 and meta["code_sha256"] == E.BASE_CODE_SHA
    assert meta["rung_sha256"] == sha(out, "rung_frozen_ext.json")
    assert json.loads(now["calib_repeat.json"]) == dict(n=20, max_abs_ld=0.0, tol=0.01, ok=True)
    assert "cq DONE" in log and "r* = 2" in log and "ld=" not in log
    # the six-rung pick is the old statistic on old + new rows
    df = pd.concat([X.read_csv(os.path.join(out, "parts", f"{s}_w{w:02d}.csv")) for s in ("calib", "calib3")
                    for w in (1, 2, 3)], ignore_index=True)
    with E.patched(V, LADDER={**V.LADDER, 3: E.SENTENCE}):
        res = X.user_arm_pick(df, sorted(i["task_id"] for i in CAL[:4]))
    assert all(d[k] == res[k] for k in res)
    # analysis: the old analyzer, bound to the extended record; restored afterwards
    a = tempfile.mkdtemp() + "/analysis.json"
    code, _ = quiet(lambda: E.analyze_dir(out, a, record_sha=sha(out, "rung_frozen.json")))
    r = json.load(open(a))
    assert code == 0 and r["rung"] == 2 and r["status"] == "read" and r["rung_file_sha256"] == sha(
        out, "rung_frozen_ext.json")
    assert X.rung_path is E._rung_path and X.Job is E._Job and X.part_paths is E._part_paths \
        and X.identity is E._identity and sorted(V.LADDER) == [-2, -1, 0, 1, 2] and sorted(K.LADDER) == sorted(V.LADDER)
    assert refused(lambda: E.run(out, scorer=Fake(), record_sha=sha(out, "rung_frozen.json"), **SMALL), "one run only")


def test_pick_3_stops_with_no_confirm_part():
    out = old_job(3.0)
    fake, code, log = go(out, Fake(3.0))
    assert code == X.EXIT_RUNG == 4, (code, log)
    assert parts(out, "confirm") == [] and parts(out, "anchor") == [] and len(parts(out, "calib3")) == 3
    assert all("layout" in u[0] for u in fake.units) and len(fake.units) == 4
    d = json.load(open(os.path.join(out, "rung_frozen_ext.json")))
    assert d["rung"] == 3 and d["ladder_too_short"] is True and d["system"].count(E.SENTENCE) == 1
    assert "STOP" in log and "NOT READ" in log and "r* = 3" in log
    before = files(out)
    fake, code, _ = go(out, Fake(3.0))                                        # a resubmit: same stop, repeat only
    assert code == 4 and len(fake.units) == 1 and files(out) == before
    assert refused(lambda: E.analyze_dir(out, record_sha=sha(out, "rung_frozen.json")), "no rung-2 grid")


def test_repeat_mismatch_stops_before_plus3():
    for shift, want in ((0.009, 0), (-0.009, 0), (0.011, 5), (-0.011, 5), (float("nan"), 5)):
        out = old_job()
        first = []

        def bump(unit, shift=shift):
            first.append(1)
            return shift if len(first) == 1 else 0.0
        fake, code, log = go(out, Fake(shift=bump))
        assert code == want, (shift, code, log)
        rep = json.load(open(os.path.join(out, "calib_repeat.json")))
        assert rep["ok"] is (want == 0) and rep["n"] == 20
        if want == 5:
            assert len(fake.units) == 1 and parts(out, "calib3") == [] and "STOP" in log
    out = old_job()                                                          # one row is enough

    class One(Fake):
        def __call__(self, mdl, unit):
            got = super().__call__(mdl, unit)
            got[-1]["ld"] += 0.02
            return got
    assert go(out, One())[1] == 5


def test_tampered_inputs_refused_before_any_scoring():
    def no_call(out, needle, **kw):
        fake = Fake()
        if "record_sha" not in kw:
            kw["record_sha"] = sha(out, "rung_frozen.json")
        args = dict(SMALL, t0=1e-9, clock=fake.clock, **kw)
        refused(lambda: E.run(out, scorer=fake, **args), needle)
        assert fake.units == [] and not os.path.exists(os.path.join(out, "rung_frozen_ext.json"))

    out = old_job()                                                          # one old csv changed
    with open(os.path.join(out, "parts", "calib_w02.csv"), "a") as f:
        f.write("\n")
    no_call(out, "not the file the record names")
    out = old_job()
    os.remove(os.path.join(out, "parts", "calib_w03.csv"))
    no_call(out, "not the file the record names")
    out = old_job()
    os.remove(os.path.join(out, "parts", "calib_w03.json"))
    no_call(out, "no part metadata")
    out = old_job()                                                          # a part of another code version
    edit_json(os.path.join(out, "parts", "calib_w01.json"), code_sha256="0" * 64)
    no_call(out, "written by another version")
    out = old_job()                                                          # other prompts than the old part's
    no_call(out, "written by another version", items_cal=CAL[1:5])
    out = old_job()
    no_call(out, "lists other calibration wordings", wordings_cal=WCAL[:2])
    out = old_job()                                                          # record bytes changed
    good = sha(out, "rung_frozen.json")
    with open(os.path.join(out, "rung_frozen.json"), "a") as f:
        f.write(" ")
    no_call(out, "differs from the committed record", record_sha=good)
    out = old_job()
    os.remove(os.path.join(out, "rung_frozen.json"))
    no_call(out, "no frozen rung record", record_sha=good)
    for kw, needle in ((dict(code_sha256="1" * 64), "another code digest"), (dict(rung=1), "not a gate stop"),
                       (dict(ladder_too_short=False), "not a gate stop")):
        out = old_job()
        edit_json(os.path.join(out, "rung_frozen.json"), **kw)
        no_call(out, needle)
    out = old_job()                                                          # old code changed
    with E.patched(E, BASE_CODE_SHA="2" * 64):
        no_call(out, "old code differs")
    out = old_job()                                                          # an old mean that does not come back
    rec = json.load(open(os.path.join(out, "rung_frozen.json")))
    rec["full_pool_mean_p"]["1"] += 1e-9
    put(os.path.join(out, "rung_frozen.json"), rec)
    fake, args = Fake(), dict(SMALL, t0=1e-9, record_sha=sha(out, "rung_frozen.json"))
    assert refused(lambda: E.run(out, scorer=fake, clock=fake.clock, **args), "old rung mean differs")
    assert not os.path.exists(os.path.join(out, "rung_frozen_ext.json")) and parts(out, "confirm") == []


def test_blind_read_record_checked():
    real = json.load(open(E.READ_FILE))
    d = tempfile.mkdtemp()

    def bad(needle, **kw):
        obj = json.loads(json.dumps(real))
        obj.update(kw)
        p = os.path.join(d, "s.json")
        put(p, obj)
        refused(lambda: E.check_blind_read(p), needle)
        out, fake = old_job(), Fake()
        refused(lambda: E.run(out, scorer=fake, read_path=p, record_sha=sha(out, "rung_frozen.json"), **SMALL), needle)
        assert fake.units == []
    s = real["sentences"]
    bad("did not pass", overall="FAIL")
    bad("did not pass", overall="not PASS")
    bad("covers other sentences", sentences={k: v for k, v in s.items() if k != "-2"})
    bad("covers other sentences", sentences=dict(s, **{"0": ""}))
    bad("differ from the ladder", sentences=dict(s, **{"1": s["2"]}))
    bad("another +3 sentence", sentences=dict(s, **{"3": s["3"].replace("completely", "entirely")}))
    bad("another sheet", sheet_sha256="3" * 64)
    refused(lambda: E.check_blind_read(os.path.join(d, "absent.json")), "no blind read")
    assert E.check_blind_read()


def test_crash_and_resume_give_identical_files():
    want = files(finished()[0])
    # calls: 1 repeat, 2-4 +3, 5-10 confirm, 11-16 anchor, 17 end repeat
    for die in (1, 2, 3, 5, 7, 12, 17):
        out = old_job()
        fake, code, _ = go(out, Fake(die=die))
        assert code == "crash", die
        assert X.rung_path is E._rung_path and X.part_paths is E._part_paths and X.Job is E._Job
        assert not os.path.exists(os.path.join(out, "confirm_qwen_scores.csv"))
        again, code, log = go(out)
        assert code == 0, (die, log)
        assert files(out) == want, (die, sorted(k for k in set(want) | set(files(out))
                                                 if files(out).get(k) != want.get(k)))
    out = old_job()                                                          # two crashes in one history
    assert go(out, Fake(die=3))[1] == "crash" and go(out, Fake(die=4))[1] == "crash" and go(out)[1] == 0
    assert files(out) == want


def test_resume_refuses_changed_parts_record_or_code():
    def stopped():
        out = old_job()
        assert go(out, Fake(die=7))[1] == "crash"
        return out
    out = stopped()
    with open(os.path.join(out, "parts", "calib3_w02.csv"), "a") as f:
        f.write("\n")
    fake = Fake()
    refused(lambda: go(out, fake), "changed since it was written")
    out = stopped()
    edit_json(os.path.join(out, "rung_frozen_ext.json"), modal_share=0.1)
    refused(lambda: go(out), "differs from what the parts give")
    out = stopped()
    with E.patched(E, ext_code_sha=lambda: "4" * 64):
        refused(lambda: go(out), "written by another version")


def test_planned_stop_resumes_identically():
    want = files(finished()[0])
    out = old_job()
    codes, calls = [], []
    for _ in range(40):
        fake = Fake()                                                        # max_minutes=0: one new part per job
        _, code, log = go(out, fake, max_minutes=0)
        codes.append(code)
        calls.append(len(fake.units))
        if code != X.EXIT_PARTIAL:
            break
        assert "planned stop" in log
    assert codes == [75] * 14 + [0], codes
    got = files(out)
    assert got == want, sorted(k for k in set(want) | set(got) if got.get(k) != want.get(k))


def test_first_stage2_part_respects_max_minutes():
    out = old_job()                                                          # all of +3 fits, confirm w1 does not
    rate = 1e-2
    used = (REPEAT_TOKENS + NEW_TOKENS) * rate
    fake, code, _ = go(out, Fake(rate=rate), max_minutes=(used + E.X.TAIL_S + 1) / 60, spent_gpuh=0.0)
    assert code == 75 and len(parts(out, "calib3")) == 3 and parts(out, "confirm") == [], code


def projected(spent, seconds):
    return spent + (seconds + X.TAIL_S) * 0.5 / 3600


def stop_file(out):
    return json.load(open(os.path.join(out, "projection_stop.json")))


def test_projection_gate_covers_plus3_and_stage2_at_rung2():
    rate = 0.06
    seconds = (REPEAT_TOKENS + NEW_TOKENS + STAGE2_TOKENS) * rate
    base = projected(0.0, seconds)
    assert 0.5 < base < 3.0
    out = old_job()
    fake, code, log = go(out, Fake(rate=rate), spent_gpuh=3.4001 - base)
    assert code == X.EXIT_CAP == 3 and len(fake.units) == 2, (code, len(fake.units), log)
    s = stop_file(out)
    assert abs(s["projected_gpuh"] - 3.4001) < 1e-9 and s["at"] == "calib wording 1" and s["limit"] == 3.4
    assert parts(out, "calib3") == ["calib3_w01.csv"] and "STOP: projected" in log
    out = old_job()
    fake, code, log = go(out, Fake(rate=rate), spent_gpuh=3.3999 - base)
    assert code == 0 and len(fake.units) == 17, (code, log)


def late(n, gpuh):
    """A job whose call n takes `gpuh` charged GPU-h more. Call 1 is the repeat check, 2-4 are +3, 5-17 are stage 2."""
    seen = []

    def slow(unit, rate):
        seen.append(1)
        return gpuh * 7200.0 / X.tokens(unit) if len(seen) == n else rate
    return Fake(rate=1e-6, slow=slow)


def test_the_gate_is_checked_at_two_fixed_points_only():
    assert (X.GATE_GPUH, X.CAP_GPUH) == (3.4, 4.0)
    # 3.0 spent + 0.45 passes 3.4; even a second such part would stay under 4.0
    for n, at, scored in ((2, "calib wording 1", 2), (3, "confirm wording 1", 5), (5, "confirm wording 1", 5)):
        out = old_job()
        fake, code, log = go(out, late(n, 0.45), spent_gpuh=3.0)
        assert code == 3 and len(fake.units) == scored, (n, code, len(fake.units), log)
        assert stop_file(out)["at"] == at and stop_file(out)["limit"] == 3.4
    for n in (6, 8, 12, 16):                                                 # past both points: the job finishes
        out = old_job()
        fake, code, log = go(out, late(n, 0.45), spent_gpuh=3.0)
        assert code == 0 and len(fake.units) == 17 and not os.path.exists(out + "/projection_stop.json"), (n, code, log)
    # a job resumed after CONFIRM wording 1 is not checked against 3.4 again; one resumed before it still is
    for die, want in ((7, 0), (11, 0), (3, 3)):                              # call 11 is anchor wording 1
        out = old_job()
        assert go(out, Fake(die=die))[1] == "crash"
        fake, code, log = go(out, Fake(), spent_gpuh=3.5)
        assert code == want, (die, code, log)
    assert stop_file(out)["at"] == "confirm wording 1"


def test_the_cap_still_stops_between_the_fixed_points():
    for n, before in ((6, "before confirm wording 3"), (8, "before confirm wording 5")):
        out = old_job()                                                      # 3.0 + 0.6, and the next part needs 0.6
        fake, code, log = go(out, late(n, 0.6), spent_gpuh=3.0)
        assert code == 3 and len(fake.units) == n, (n, code, log)
        assert stop_file(out)["limit"] == 4.0 and stop_file(out)["at"] == before


def test_cap_4():
    out = old_job()
    fake, code, _ = go(out, Fake(rate=1e-3), spent_gpuh=3.999)
    assert code == 3 and len(fake.units) == 2 and stop_file(out)["at"] == "calib wording 1"
    out = old_job()
    assert go(out, Fake(die=3))[1] == "crash"
    fake, code, _ = go(out, Fake(), spent_gpuh=5.0)
    assert code == 3 and len(fake.units) == 1


def test_old_calibration_is_never_rescored():
    out = old_job()
    job = E.GatedJob(out, "fake", Fake(), None, 0.0, lambda: 1.0, 0.0, old_calibration_done=True)
    os.remove(os.path.join(out, "parts", "calib_w01.json"))
    refused(lambda: job.part("calib", 1, OLD[1], 0), "scored again")
    with E.bound():                                                          # the job stage 2 runs under
        job = X.Job(out, "fake", Fake(), None, 0.0, lambda: 1.0, 0.0)
    refused(lambda: job.part("calib", 1, OLD[1], 0), "scored again")


def test_analyze_refusals():
    out = finished()[0]
    rec = sha(out, "rung_frozen.json")
    refused(lambda: E.analyze_dir(out, record_sha="5" * 64), "another record or by other code")
    with E.patched(E, ext_code_sha=lambda: "4" * 64):
        refused(lambda: E.analyze_dir(out, record_sha=rec), "another record or by other code")
    with E.patched(E, BASE_CODE_SHA="2" * 64):
        refused(lambda: E.analyze_dir(out, record_sha=rec), "old code differs")
    c = tempfile.mkdtemp() + "/c"
    shutil.copytree(out, c)
    edit_json(os.path.join(c, "rung_frozen_ext.json"), modal_share=0.1)      # not the record the run scored under
    refused(lambda: E.analyze_dir(c, record_sha=rec), "changed since the run")


def test_cli_wiring():
    saved = dict(os.environ)
    seen = []
    try:
        with E.patched(E, run=lambda *a, **k: seen.append((a, k)), analyze_dir=lambda *a: seen.append(a)):
            os.environ.pop("SLURM_JOB_ID", None)
            refused(lambda: E.main(["run"]), "cq_ext_submit.sh")
            os.environ["SLURM_JOB_ID"] = "1"
            os.environ["CQ_SPENT_GPUH"] = "0.0000"
            refused(lambda: E.main(["run"]), "already spent")
            os.environ["CQ_SPENT_GPUH"] = "1.0208"
            with contextlib.redirect_stderr(io.StringIO()):
                assert quiet(lambda: E.main(["run", "--max-min", "7"]))[0] == 2       # no abbreviated options
            E.main(["run", "--max-minutes", "7", "--out", "o"])
            E.main(["analyze", "--out", "p"])
    finally:
        os.environ.clear()
        os.environ.update(saved)
    assert seen == [(("o", 7.0), dict(spent_gpuh=1.0208)), ("p",)]
    with E.patched(E, dry=lambda: dict(a=1)):
        assert json.loads(quiet(lambda: E.main(["dry"]))[1]) == {"a": 1}


def test_dry_counts():
    with E.patched(K, load_items=lambda: CAL[:4], load_wordings=lambda: WCAL[:3]):
        with E.patched(X, load_confirm_items=lambda: CONF[:6], load_wordings=lambda: W[:6]):
            d = E.dry()
    assert d["calib3_prompts"] == 48 and d["calib3_tokens"] == NEW_TOKENS
    assert d["confirm_prompts"] == 6 * 6 * 10 and d["anchor_prompts"] == 6 * 6 * 2
    assert d["stage2_tokens"] == d["stage2_tokens_used"] == STAGE2_TOKENS
    assert d["longest"] == max(len(r["toks"]) for u in list(NEW.values()) + STAGE2_UNITS for r in u)


def test_real_scorer_path_loads_and_checks_wiring():
    """With the default scorer the run sets the answer ids, loads the model once and checks its wiring first."""
    out = old_job()
    fake, log = Fake(), []
    with E.patched(X, load_model=lambda: log.append("load") or "mdl",
                   wiring_check=lambda m, row: log.append(("wire", m, row["rung"])), score_unit=fake):
        args = dict(SMALL, tok=None, mdl=None, t0=1e-9, clock=fake.clock,      # the run loads its own tokenizer
                    record_sha=sha(out, "rung_frozen.json"))
        code, text = quiet(lambda: E.run(out, scorer=fake, **args))
    assert code == 0 and log[:2] == ["load", ("wire", "mdl", -2)] and log.count("load") == 1, (code, log, text)
    assert fake.cc == L.token_ids(TOK, "qwen")["cc"]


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
