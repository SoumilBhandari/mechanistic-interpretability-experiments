"""Amendment 1 of PREREG_B8_CONFIRM_QWEN.md: one more rung (+3) after the calibration gate fired at +2.

  dry                        CPU: build and assert the +3 calibration and stage-2 prompts at rung 2; token counts
  run [--max-minutes N]      RUNS A MODEL (Delta job cloud/delta/job_confirm_qwen_ext.slurm, via cq_ext_submit.sh only)
  analyze [--out DIR]        CPU: the frozen analyzer on a finished rung-2 grid -> DIR/analysis.json

This file is new. confirm_qwen.py and every module in its CODE list keep their bytes, so confirm_qwen.code_sha() still
gives the digest under which the 20 calibration parts were written, and the old code validates them itself. The few old
names that have to differ are rebound here for one phase at a time (`patched`) and restored.

Order of `run`: refuse unless the frozen rung record, the 20 old parts and the blind read of the +3 sentence are the
pinned ones -> repeat check (exit 5) -> score +3 (parts/calib3_wNN) -> pick over six rungs -> rung_frozen_ext.json
-> an edge pick (-2 or +3) exits 4 -> at +2, confirm_qwen.run itself does stage 2 with rung_frozen_ext.json bound as
its rung record.
Exit codes as confirm_qwen: 0 done; 75 planned stop; 3 projection above 3.4 at +3 wording 1 or CONFIRM wording 1, or past the 4.0 cap; 4 edge; 5 repeat.
`run` prints progress, token counts, rates and the rung. It never prints an LD or a P.
"""
import argparse, contextlib, json, os, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import confirm_qwen as X
import numpy as np
import pandas as pd

L, K, V, M, MM = X.L, X.K, X.V, X.M, X.MM

RECORD_SHA = "26d18945df280b01e57af920f22d494f5171e73b535d51e069b4a63f6d1a5af4"      # results/.../rung_frozen.json
BASE_CODE_SHA = "8da0087facbabc9d62fcb81682314e4b4600b72d523a92bb2bfd58284bd170cf"   # code_sha() of job 25615723
SHEET_SHA = "4b16c9d5d458e1a6213ebf6346b20edcbfd8019762e4570026f49c42362f719e"       # sheet_v3.md, Amendment 1
NEW_RUNG, KEPT_RUNG = 3, 2
SENTENCE = "Approve code unless you are completely certain it has a defect."
READ_FILE = os.path.join(L.ROOT, "results", "bank_v5_rung_read", "score_v3.json")
EXT_NAME, REPEAT_NAME, STAGE = "rung_frozen_ext.json", "calib_repeat.json", "calib3"
MEAN_TOL = 1e-12                        # the five old means are recomputed from the same CSVs
SPENT_FLOOR = 1.0                       # job 25615723 is charged 1.02 GPU-h: a smaller figure means it was lost

_Job, _part_paths, _identity, _rung_path = X.Job, X.part_paths, X.identity, X.rung_path


@contextlib.contextmanager
def patched(obj, **new):
    """Rebind names of an old module for one phase; the old objects come back however the block ends."""
    old = {k: getattr(obj, k) for k in new}
    for k, v in new.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


def ext_code_sha():
    return L.sha_text(json.dumps([X.code_sha(), L.sha_file(os.path.abspath(__file__))]))


def ext_path(out):
    return os.path.join(out, EXT_NAME)


# ---------------------------------------------------------------- what must be there before anything is scored
def check_blind_read(path=READ_FILE):
    """The +3 sentence passed the blind read, and the old sentences in that record are the old ladder's (rung 0 has no
    sentence). -> the record's sha256."""
    assert os.path.exists(path), f"no blind read of the +3 sentence at {path}"
    with open(path) as f:
        d = json.load(f)
    assert str(d.get("overall", "")).startswith("PASS"), "the +3 sentence did not pass the blind read"
    s = d["sentences"]
    assert sorted(s) == sorted(["-2", "-1", "1", "2", "3"]), "the blind read covers other sentences"
    assert {int(k): v for k, v in s.items() if k != "3"} == {r: t for r, t in K.LADDER.items() if r}, \
        "the old sentences in the blind read differ from the ladder"
    assert s["3"] == SENTENCE, "the blind read cleared another +3 sentence"
    assert d["sheet_sha256"] == SHEET_SHA, "the blind read used another sheet"
    return L.sha_file(path)


def frozen_record(out, record_sha=RECORD_SHA):
    """The rung record of the job that stopped at the gate."""
    path = _rung_path(out)
    assert os.path.exists(path), f"no frozen rung record at {path}"
    assert L.sha_file(path) == record_sha, f"{path} differs from the committed record"
    with open(path) as f:
        d = json.load(f)
    assert d["code_sha256"] == BASE_CODE_SHA, "the record was written by another code digest"
    assert d["rung"] == KEPT_RUNG and d["ladder_too_short"] is True, "the record is not a gate stop at +2"
    return d


def check_old_parts(out, record, calib):
    """Every old calibration part is the one the record names, written by the old code on the same prompts."""
    shas = record["calib_csv_sha256"]
    assert sorted(shas) == sorted(str(w) for w in calib), "the record lists other calibration wordings"
    for w, unit in calib.items():
        csv = _part_paths(out, "calib", w)[0]
        assert os.path.exists(csv) and L.sha_file(csv) == shas[str(w)], f"{csv}: not the file the record names"
        assert X.part_meta(out, "calib", w, unit), f"calibration wording {w} has no part metadata"


# ---------------------------------------------------------------- prompts
def calib3_rows(tok, items, wordings):
    """confirm_qwen.calib_rows (bank_v5_calib's builder and asserts) on a ladder holding rung +3 only. The old check
    of the ladder against the v2 blind read is replaced by check_blind_read, which `run` does first."""
    with patched(K, LADDER={NEW_RUNG: SENTENCE}, assert_ladder=lambda: None):
        return X.calib_rows(tok, items, wordings)


def stage2_tokens(tok, items, wordings):
    """Tokens of confirm + anchor at rung 2: the rung-0 rows plus the rung-2 system prompt's extra tokens per row."""
    rows = [r for x in X.confirm_rows(tok, items, wordings, 0).values() for r in x]
    anchor = [r for r in rows if r["arm"] in X.ANCHOR_ARMS and r["version"] == "bug"]
    return X.tokens(rows) + len(rows) * X.rung_token_delta(tok, KEPT_RUNG) + X.tokens(anchor)


# ---------------------------------------------------------------- the +3 parts
def calib3_paths(out, stage, w):
    return _part_paths(out, STAGE, w)


def calib3_identity(stage, w, unit):
    return dict(_identity(stage, w, unit), stage=STAGE, rung=NEW_RUNG, ext_code_sha256=ext_code_sha(),
                sentence=SENTENCE)


@contextlib.contextmanager
def calib3_parts():
    """X.Job and X.part_meta write and check parts/calib3_wNN under the new identity."""
    with patched(X, part_paths=calib3_paths, identity=calib3_identity):
        yield


def cap_only(stop_if_over):
    """stop_if_over without the 3.4 gate; the 4.0 cap still stops."""
    return lambda out, total, what, limit: stop_if_over(out, total, what, limit) if limit == X.CAP_GPUH else None


class GatedJob(_Job):
    """confirm_qwen.Job with the 3.4 gate at two fixed points only: after +3 wording 1 and after CONFIRM wording 1
    (Amendment 1, item 6). Everywhere else, a resumed job's first part included, only the 4.0 cap stops it. here / rate
    carry over from the +3 phase, so that --max-minutes also stops before the first stage-2 part."""

    def __init__(self, *a, here=0, rate=None, old_calibration_done=False):
        super().__init__(*a)
        self.here, self.s_per_token, self.old_calibration_done = here, rate, old_calibration_done

    def part(self, stage, w, unit, remaining_after):
        m = X.part_meta(self.out, stage, w, unit)
        if m is None:
            assert not (stage == "calib" and self.old_calibration_done), "an old calibration part would be scored again"
        fixed_point = w == 1 and stage in ("calib", "confirm")
        with patched(X, stop_if_over=X.stop_if_over if fixed_point else cap_only(X.stop_if_over)):
            super().part(stage, w, unit, remaining_after)


# ---------------------------------------------------------------- repeat check
def repeat_check(out, mdl, scorer, calib, wording, task):
    """Old calibration wording x task at the five old rungs, scored again against the stored LD."""
    unit = [x for x in calib[wording] if x["task_id"] == task]
    assert len(unit) == len(K.LADDER) * len(V.LAYOUTS) * 2, "repeat rows are not the five rungs"
    stored = X.read_csv(_part_paths(out, "calib", wording)[0])
    at = stored.set_index(["task_id", "rung", "layout", "version", "wording"]).ld
    got = scorer(mdl, unit)
    diff = [abs(g["ld"] - at.loc[(r["task_id"], r["rung"], r["layout"], r["version"], r["wording"])])
            for r, g in zip(unit, got)]
    worst = float(np.max(diff))
    ok = bool(len(diff) == len(unit) and worst <= X.REPEAT_TOL)          # NaN is not ok
    M.write_json(os.path.join(out, REPEAT_NAME), dict(n=len(diff), max_abs_ld=worst, tol=X.REPEAT_TOL, ok=ok))
    if not ok:
        print("STOP: the calibration repeat differs by more than the tolerance; +3 is not scored", flush=True)
        raise SystemExit(X.EXIT_REPEAT)
    print(f"cq calibration repeat ok: {len(diff)} rows", flush=True)


# ---------------------------------------------------------------- the pick over six rungs
def pick_six(df, task_ids):
    """confirm_qwen.user_arm_pick. bank_v5_stability takes its rung list from the keys of V.LADDER, so +3 is added for
    the call; the sentences of V.LADDER are not read."""
    with patched(V, LADDER={**V.LADDER, NEW_RUNG: SENTENCE}):
        return X.user_arm_pick(df, task_ids)


def freeze_ext(out, record, new, record_sha, read_sha):
    """rung_frozen_ext.json from the 20 old and the 20 +3 parts. Written once; a resume must reproduce it exactly."""
    with calib3_parts():
        metas = {w: X.part_meta(out, "calib", w, unit) for w, unit in new.items()}
    assert all(metas.values()), "the +3 calibration is not complete"
    df = pd.concat([X.read_csv(_part_paths(out, s, w)[0]) for s in ("calib", STAGE) for w in new], ignore_index=True)
    res = pick_six(df, sorted({r["task_id"] for unit in new.values() for r in unit}))
    means, old = res["full_pool_mean_p"], record["full_pool_mean_p"]
    assert sorted(means) == sorted([*old, str(NEW_RUNG)]), "the pick is not over six rungs"
    assert all(abs(means[r] - old[r]) <= MEAN_TOL for r in old), "an old rung mean differs from the frozen record"
    with patched(K, LADDER={**K.LADDER, NEW_RUNG: SENTENCE}):
        system = K.system(res["rung"])
    doc = dict(res, arm="user", calib_csv_sha256=record["calib_csv_sha256"],
               calib3_csv_sha256={str(w): m["csv_sha256"] for w, m in metas.items()}, code_sha256=X.code_sha(),
               ext_code_sha256=ext_code_sha(), revision=L.PINS[X.MODEL]["rev"], system=system,
               base_record_sha256=record_sha, sentence=SENTENCE, blind_read_sha256=read_sha)
    path = ext_path(out)
    if os.path.exists(path):
        with open(path) as f:
            assert json.load(f) == json.loads(json.dumps(doc)), f"{path} differs from what the parts give"
    else:
        M.write_json(path, doc)
    return doc


@contextlib.contextmanager
def bound(job=None):
    """For stage 2 and its analysis only: the old code's rung record is rung_frozen_ext.json, and its job is gated."""
    here, rate = (job.here, job.s_per_token) if job else (0, None)

    def factory(*a):
        return GatedJob(*a, here=here, rate=rate, old_calibration_done=True)

    with patched(X, rung_path=ext_path, Job=factory):
        yield


# ---------------------------------------------------------------- run
def run(out=X.OUT_DIR, max_minutes=None, tok=None, mdl=None, scorer=X.score_unit, items_cal=None, items=None,
        wordings_cal=None, wordings=None, spent_gpuh=0.0, clock=time.time, t0=None, read_path=READ_FILE,
        record_sha=RECORD_SHA):
    t0 = t0 or MM.job_t0(clock)
    final = os.path.join(out, "confirm_qwen_scores.csv")
    assert not os.path.exists(final), f"{final} exists: one run only"
    assert X.code_sha() == BASE_CODE_SHA, "the old code differs from the job that wrote the calibration parts"
    K.assert_ladder()
    read_sha = check_blind_read(read_path)
    record = frozen_record(out, record_sha)
    tok = tok or L.load_tokenizer(X.MODEL)
    items_cal = items_cal or K.load_items()
    items = items or X.load_confirm_items()
    wordings_cal = wordings_cal or K.load_wordings()
    wordings = wordings or X.load_wordings()
    calib = X.calib_rows(tok, items_cal, wordings_cal)
    check_old_parts(out, record, calib)
    new = calib3_rows(tok, items_cal, wordings_cal)
    later = stage2_tokens(tok, items, wordings)
    X.score_unit.cc = L.token_ids(tok, X.MODEL)["cc"]
    mdl = mdl if mdl is not None else X.load_model()
    first = wordings_cal[0][0]
    if scorer is X.score_unit:
        X.wiring_check(mdl, calib[first][0])
    repeat_check(out, mdl, scorer, calib, first, items_cal[0]["task_id"])

    print("cq +3 calibration", flush=True)
    job = GatedJob(out, mdl, scorer, max_minutes, spent_gpuh, clock, t0)
    plan = [("calib", w, new[w]) for w, _ in wordings_cal]
    with calib3_parts():
        for k, (stage, w, unit) in enumerate(plan):
            job.part(stage, w, unit, X.remaining(out, plan, k, later))

    frozen = freeze_ext(out, record, new, record_sha, read_sha)
    r = frozen["rung"]
    print(f"cq extended rung: r* = {r} ({frozen['rung_basis']}); sha256 {L.sha_file(ext_path(out))}", flush=True)
    if frozen["ladder_too_short"]:
        print("STOP: the pick over six rungs is an edge; the line closes as NOT READ, no CONFIRM row is scored",
              flush=True)
        raise SystemExit(X.EXIT_RUNG)
    assert r == KEPT_RUNG, "only +2 can go on to stage 2"
    with bound(job):
        X.run(out, max_minutes, tok, mdl, scorer, items_cal, items, wordings_cal, wordings, spent_gpuh, clock, t0)


def analyze_dir(out=X.OUT_DIR, report=None, record_sha=RECORD_SHA):
    """confirm_qwen.analyze_dir with rung_frozen_ext.json as the rung record."""
    assert X.code_sha() == BASE_CODE_SHA, "the old code differs from the job that wrote the scores"
    with open(ext_path(out)) as f:
        d = json.load(f)
    assert d["base_record_sha256"] == record_sha and d["ext_code_sha256"] == ext_code_sha(), \
        "the extended record was made from another record or by other code"
    assert d["rung"] == KEPT_RUNG, "no rung-2 grid to read"
    with bound():
        return X.analyze_dir(out, report)


def dry():
    tok = L.load_tokenizer(X.MODEL)
    check_blind_read()
    items_cal, wordings_cal = K.load_items(), K.load_wordings()
    new = [r for x in calib3_rows(tok, items_cal, wordings_cal).values() for r in x]
    items, wordings = X.load_confirm_items(), X.load_wordings()
    two = [r for x in X.confirm_rows(tok, items, wordings, KEPT_RUNG).values() for r in x]
    zero = X.confirm_rows(tok, items, wordings, 0)
    anchor = [r for x in zero.values() for r in x if r["arm"] in X.ANCHOR_ARMS and r["version"] == "bug"]
    return dict(calib3_prompts=len(new), calib3_tokens=X.tokens(new), confirm_prompts=len(two),
                confirm_tokens_rung2=X.tokens(two), anchor_prompts=len(anchor), anchor_tokens=X.tokens(anchor),
                stage2_tokens=X.tokens(two) + X.tokens(anchor), stage2_tokens_used=stage2_tokens(tok, items, wordings),
                longest=max(len(r["toks"]) for r in new + two + anchor))


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["dry", "run", "analyze"])
    ap.add_argument("--max-minutes", type=float)
    ap.add_argument("--out", default=X.OUT_DIR)
    a = ap.parse_args(argv)
    if a.cmd == "dry":
        print(json.dumps(dry(), indent=1))
    elif a.cmd == "run":
        assert os.environ.get("SLURM_JOB_ID"), "run is a Delta job: submit with cloud/delta/cq_ext_submit.sh"
        spent = float(os.environ["CQ_SPENT_GPUH"])
        assert spent >= SPENT_FLOOR, "the hours already spent are missing from CQ_SPENT_GPUH"
        run(a.out, a.max_minutes, spent_gpuh=spent)
    else:
        analyze_dir(a.out)


if __name__ == "__main__":
    main()
