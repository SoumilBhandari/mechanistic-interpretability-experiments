"""src/confirm_qwen.py. CPU only: the cached Qwen3 tokenizer, a tiny RANDOM Qwen3 model and fake scorers; no weights,
no GPU, no real read-out. cloud/delta/cq_submit.sh is tested by scripts/test_cq_submit.sh.
Run: nice -n 15 .venv/bin/python -B tests/test_confirm_qwen.py"""
import contextlib, io, json, os, sys, tempfile, traceback

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import pandas as pd
import torch
import transformers

import confirm_qwen as X

torch.set_num_threads(1)
TOK = X.L.load_tokenizer("qwen")
IDS = X.L.token_ids(TOK, "qwen")
CAL, CONF = X.K.load_items(), X.load_confirm_items()
WCAL, W = X.K.load_wordings(), X.load_wordings()
SMALL = dict(tok=TOK, mdl="fake", items_cal=CAL[:4], items=CONF[:6], wordings_cal=WCAL[:3], wordings=W[:6])
AT = {t: k for k, t in enumerate(sorted({i["task_id"] for i in CAL + CONF}))}


def logit(p):
    return float(np.log(p / (1 - p)))


class Fake:
    """Planted read-outs. Calibration: the user arm's correct-code P is nearest 0.65 at rung `rstar`, the merged arm's at
    another rung. CONFIRM: LD = base + arm effect + small noise."""

    def __init__(self, rstar=1, own=2.99, system=2.0, merged=0.85, filler=-1.9, anchor_own=None, instrument=20.0,
                 noise=0.3):
        self.rstar, self.noise, self.anchor_own, self.instrument = rstar, noise, anchor_own, instrument
        self.eff = dict(user=0.0, own=own, system=system, merged=merged, filler=filler)
        self.calls = []

    def one(self, r):
        rng = np.random.default_rng([AT[r["task_id"]], r["wording"], r["rung"] + 5, len(r["toks"]),
                                     r["version"] == "correct", sum(map(ord, r.get("arm", r.get("layout"))))])
        e = self.noise * rng.standard_normal()
        if "layout" in r:
            best = self.rstar if r["layout"] == "user" else (-1 if self.rstar >= 0 else 1)
            return logit(0.65) + 1.2 * (r["rung"] - best) + 0.01 * e
        eff = dict(self.eff)
        if r["rung"] == 0 and self.rstar != 0 and self.anchor_own is not None:
            eff["own"] = self.anchor_own
        return (self.instrument if r["version"] == "correct" else 0.0) - 10 + eff[r["arm"]] + e

    def __call__(self, mdl, unit):
        self.calls.append((len(unit), "layout" in unit[0]))
        return [dict(ld=self.one(r), mass_answer=0.9, ld_cc=0.0) for r in unit]


def clock(step):
    t = [0.0]

    def f():
        t[0] += step
        return t[0]
    return f


def go(out=None, fake=None, **kw):
    out = out or tempfile.mkdtemp()
    fake = fake or Fake()
    buf = io.StringIO()
    code = 0
    args = dict(SMALL, t0=1e-9, clock=clock(0.001))
    args.update(kw)
    with contextlib.redirect_stdout(buf):
        try:
            X.run(out, scorer=fake, **args)
        except SystemExit as e:
            code = e.code
    return out, fake, code, buf.getvalue()


def parts(out, stage):
    d = os.path.join(out, "parts")
    return sorted(f for f in os.listdir(d) if f.startswith(stage) and f.endswith(".csv")) if os.path.isdir(d) else []


def raises(f):
    try:
        f()
    except AssertionError:
        return True
    return False


def test_inputs_pinned_and_disjoint():
    assert len(W) == 40 and [i for i, _ in W] == list(range(1, 41)) and len(CONF) == 118 and len(CAL) == 66
    assert not {i["task_id"] for i in CONF} & {i["task_id"] for i in CAL}
    assert not {t for _, t in W} & {t for _, t in WCAL}
    d = tempfile.mkdtemp()
    p = os.path.join(d, "w.json")
    open(p, "w").write(open(X.WORDING_FILE).read().replace("code above", "code below", 1))
    assert raises(lambda: X.load_wordings(p))


def test_renderers_rung_aware_and_one_token_swaps():
    T_, code, w = "Task:\n```python\nx\n```", "```python\ny = 1\n```", W[0][1]
    for arm, f in (("system", X.C.system_messages), ("filler", X.C.filler_messages)):
        assert X.arm_messages(arm, X.K.system(0), T_, code, w) == f(T_, code, w)
        m = X.arm_messages(arm, X.K.system(1), T_, code, w)
        assert m[0]["content"] == X.K.system(1) != X.K.system(0) and m[1:] == f(T_, code, w)[1:]
    for rung in (-1, 0, 1):
        rows = X.confirm_rows(TOK, CONF[:2], W[:2], rung)          # the swap and differ-only-in-code asserts run inside
        assert sorted(rows) == [1, 2] and len(rows[1]) == 2 * 5 * 2
        sys_ids = X.L.encode(TOK, X.K.system(rung))
        for r in rows[1]:
            assert any(r["toks"][k:k + len(sys_ids) - 1] == sys_ids[:-1] for k in range(8)), "rung sentence missing"


def test_scorer_is_batch1_and_matches_the_model():
    torch.manual_seed(1)
    cfg = transformers.Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                   max_position_embeddings=4096, tie_word_embeddings=False, initializer_range=0.3)
    mdl = transformers.Qwen3ForCausalLM(cfg).eval()
    shapes = []
    h = mdl.model.register_forward_pre_hook(
        lambda m, a, kw: shapes.append((tuple(kw["input_ids"].shape), kw.get("attention_mask"))), with_kwargs=True)
    X.score_unit.cc = IDS["cc"]
    rows = X.confirm_rows(TOK, CONF[:1], W[:1], 1)[1]
    got = X.score_unit(mdl, rows)
    h.remove()
    assert shapes == [((1, len(r["toks"])), None) for r in rows]
    X.wiring_check(mdl, rows[0])
    df = X.frame(rows, got)
    assert set(X.SCORE_COLS) == set(df.columns) and ((df.mass_answer > 0) & (df.mass_answer <= 1)).all()


def test_end_to_end_user_arm_rung_anchor_and_no_values_printed():
    out, fake, code, log = go(fake=Fake(own=12.0, noise=3.0))
    assert code == 0, log
    r = json.load(open(X.rung_path(out)))
    assert r["rung"] == 1 and r["arm"] == "user", r["rung"]          # the merged arm would have picked -1
    assert len(parts(out, "calib")) == 3 and len(parts(out, "confirm")) == 6 and len(parts(out, "anchor")) == 6
    df = X.read_csv(os.path.join(out, "confirm_qwen_scores.csv"))
    assert list(df.columns) == X.SCORE_COLS and len(df) == 6 * 6 * (5 * 2 + 2)
    assert set(df[df.rung == 0].arm) == {"user", "own"} and set(df[df.rung == 0].version) == {"bug"}
    for v in df.ld.head(200):
        assert f"{v:.3f}" not in log
    assert json.load(open(os.path.join(out, "repeat.json")))["ok"]
    assert raises(lambda: X.run(out, scorer=fake, **SMALL))          # one run only
    with contextlib.redirect_stdout(io.StringIO()):
        res = X.analyze_dir(out)
    assert res["status"] == "read" and res["primary"]["label"] == "confirmed"


def test_rung_zero_has_no_anchor_stage():
    out, _, code, _ = go(fake=Fake(rstar=0))
    assert code == 0 and parts(out, "anchor") == []
    with contextlib.redirect_stdout(io.StringIO()):
        res = X.analyze_dir(out)
    assert res["anchor_rung0"]["same_rows_as_primary"] and res["rung"] == 0


def test_no_confirm_row_before_the_rung_file():
    out = tempfile.mkdtemp()
    job = X.Job(out, "fake", Fake(), None, 0.0, clock(0.001), 1e-9)
    unit = X.confirm_rows(TOK, CONF[:1], W[:1], 0)[1]
    for stage in ("confirm", "anchor"):
        assert raises(lambda: job.part(stage, 1, unit, 0))
    assert not job.scorer.calls and parts(out, "confirm") == []


def test_ladder_too_short_stops_before_confirm():
    for rstar in (-2, 2):
        out, fake, code, log = go(fake=Fake(rstar=rstar))
        assert code == X.EXIT_RUNG and parts(out, "confirm") == [] and all(cal for _, cal in fake.calls), log
        assert json.load(open(X.rung_path(out)))["ladder_too_short"]


def test_projection_stops_on_the_first_wording():
    out, fake, code, log = go(clock=clock(4000.0))                 # very slow scoring
    assert code == X.EXIT_CAP and len(fake.calls) == 1 and "STOP: projected" in log
    assert os.path.exists(os.path.join(out, "projection_stop.json"))
    out, fake, code, _ = go(spent_gpuh=3.99)                       # earlier attempts used the cap
    assert code == X.EXIT_CAP and len(fake.calls) == 1
    assert X.projected_gpuh(0, 0, 18.83e6, 1 / 1000) < 4 < X.projected_gpuh(0, 0, 18.83e6, 1 / 600)


def test_first_wording_gate_is_3_4_not_the_cap():
    tail = X.TAIL_S * X.CHARGE_PER_WALL_H / 3600          # scoring time is negligible under the 0.001 s clock
    out, fake, code, log = go(spent_gpuh=3.39 - tail)
    assert code == 0 and "3.39 charged GPU-h, limit 3.4" in log, (code, log)
    out, fake, code, log = go(spent_gpuh=3.41 - tail)
    assert code == X.EXIT_CAP and len(fake.calls) == 1 and "STOP: projected" in log, (code, log)
    d = json.load(open(os.path.join(out, "projection_stop.json")))
    assert d["limit"] == 3.4 and d["cap"] == 4.0 and abs(d["projected_gpuh"] - 3.41) < 1e-3


def test_projection_repeats_at_the_first_confirm_wording():
    class Slow(Fake):                                              # calibration fast, CONFIRM slow
        def __call__(self, mdl, unit):
            t[0] += 0.0 if "layout" in unit[0] else 6000.0
            return super().__call__(mdl, unit)

    t = [0.0]
    out, fake, code, log = go(fake=Slow(), clock=lambda: t[0])
    assert code == X.EXIT_CAP and len(parts(out, "calib")) == 3 and len(parts(out, "confirm")) == 1, log
    assert json.load(open(os.path.join(out, "projection_stop.json")))["at"] == "confirm wording 1"


def test_other_code_or_rung_is_refused():
    assert {os.path.basename(p) for p in X.CODE} >= {"confirm_qwen.py", "multimodel_owntest.py", "bank_v5_stability.py",
                                                     "bank_v5_calib.py", "prompts_b8p0.py", "tci_fixed.py"}
    out, fake, code, _ = go()
    assert code == 0
    job = X.Job(out, "fake", Fake(), None, 0.0, clock(0.001), 1e-9)
    for stage, rung in (("confirm", 0), ("anchor", 1)):            # frozen at +1
        assert raises(lambda: job.part(stage, 40, X.confirm_rows(TOK, CONF[:1], W[39:], rung)[40], 0))
    assert not job.scorer.calls
    final = os.path.join(out, "confirm_qwen_scores.csv")
    text = open(final).read()
    open(final, "w").write(text.replace("0.9,", "0.8,", 1))
    assert raises(lambda: X.analyze_dir(out))                      # scores edited after the run
    open(final, "w").write(text)
    keep = X.CODE
    try:
        X.CODE = keep[:1] + keep[2:]                               # stands for a changed scorer
        assert raises(lambda: X.analyze_dir(out)) and raises(lambda: X.load_rung(out))
        os.remove(final)
        assert raises(lambda: X.run(out, scorer=fake, **SMALL))
    finally:
        X.CODE = keep


def test_planned_stop_resume_and_identity():
    ref, _, _, _ = go()
    out, fake, code, _ = go(clock=clock(100.0), max_minutes=8)
    assert code == X.EXIT_PARTIAL and not os.path.exists(os.path.join(out, "confirm_qwen_scores.csv"))
    n = 0
    while code == X.EXIT_PARTIAL:
        out, fake, code, _ = go(out, clock=clock(100.0), max_minutes=8)
        n += 1
        assert n < 40
    assert code == 0
    a, b = (open(os.path.join(d, "confirm_qwen_scores.csv")).read() for d in (ref, out))
    assert a == b
    os.remove(os.path.join(out, "confirm_qwen_scores.csv"))
    assert raises(lambda: X.run(out, scorer=fake, **dict(SMALL, items=CONF[1:7])))     # other prompts: refused


def test_end_repeat_failure_blocks_the_read():
    class Drift(Fake):
        def __call__(self, mdl, unit):
            got = super().__call__(mdl, unit)
            if unit[0].get("arm") and len({r["task_id"] for r in unit}) == 1:
                got = [dict(g, ld=g["ld"] + 0.02) for g in got]
            return got

    out, _, code, _ = go(fake=Drift())
    assert code == X.EXIT_REPEAT and not os.path.exists(os.path.join(out, "confirm_qwen_scores.csv"))


def sim(rstar=1, **kw):
    """A score frame of 40 tasks x 12 wordings straight from the fake scorer (no prompts needed)."""
    f = Fake(rstar=rstar, **kw)
    rows = []
    for t in sorted(AT)[:40]:
        for w in range(1, 13):
            for arm in X.ARMS:
                for v in X.VERSIONS:
                    rows.append(dict(task_id=t, rung=rstar, arm=arm, version=v, wording=w, toks=[0] * 5))
            if rstar:
                rows += [dict(task_id=t, rung=0, arm=a, version="bug", wording=w, toks=[0] * 6) for a in X.ANCHOR_ARMS]
    return pd.DataFrame([dict({k: r[k] for k in ("task_id", "rung", "arm", "version", "wording")}, ld=f.one(r),
                              mass_answer=0.9) for r in rows])


def test_reading_planted_and_null():
    # base LD is -10: with these effects P is near 0, so give the P scales something to see via noise
    kw = dict(noise=8.0)
    res = X.analyze(sim(own=4, system=3, merged=1, filler=-2, **kw), 1)
    assert res["primary"]["label"] == "confirmed" and res["planted_control"]["ok"]
    assert all(c["carries_claim"] for c in res["secondaries"].values()) and "note" not in res
    res = X.analyze(sim(own=0, system=0, merged=0, filler=0, **kw), 1)
    assert res["primary"]["label"] == "not confirmed" and res["primary"]["registry"] == "failed"
    assert not any(c["carries_claim"] for c in res["secondaries"].values())
    res = X.analyze(sim(own=0, system=0, merged=-4, filler=-4, anchor_own=4, **kw), 1)
    assert res["primary"]["label"] == "rung-dependent" and res["anchor_rung0"]["passed"]
    # secondaries pass on their own numbers but carry nothing once the primary has failed (gatekeeping)
    assert res["secondaries"]["own_minus_merged"]["passed"] and not res["secondaries"]["own_minus_merged"]["carries_claim"]
    res = X.analyze(sim(own=4, anchor_own=0, **kw), 1)
    assert res["primary"]["label"] == "confirmed" and res["note"] == "primary passes at r* but was not confirmed at the neutral prompt (rung 0)"
    assert X.analyze(sim(own=-4, **kw), 1)["primary"]["label"] == "reversed"
    res = X.analyze(sim(own=4, noise=0.3), 1)                      # every P is 0: LD without P
    assert res["primary"]["label"] == "LD-only" and not res["primary"]["passed"]


def test_each_contrast_reads_its_own_arms_and_holm_is_applied():
    df = sim(own=4, system=3, merged=1, filler=-2, noise=8.0)
    res = X.analyze(df, 1)
    mean = df[(df.rung == 1) & (df.version == "bug")].groupby("arm").ld.mean()
    for n, (a, b) in dict(system_minus_user=("system", "user"), own_minus_merged=("own", "merged"),
                          own_minus_filler=("own", "filler")).items():
        assert abs(res["secondaries"][n]["ld"]["est"] - (mean[a] - mean[b])) < 1e-9, n
    assert abs(res["primary"]["ld"]["est"] - (mean["own"] - mean["user"])) < 1e-9
    raw = {n: c["ld"]["p"] for n, c in res["secondaries"].items()}
    assert {n: c["p_holm"] for n, c in res["secondaries"].items()} == X.holm(raw)
    keep = X.holm
    try:                                                           # the label reads the adjusted p, not the raw one
        X.holm = lambda ps: {n: 0.051 for n in ps}
        assert not any(c["passed"] for c in X.analyze(df, 1)["secondaries"].values())
    finally:
        X.holm = keep


def test_instrument_gate_reports_no_contrast():
    res = X.analyze(sim(instrument=-3.0, noise=8.0), 1)
    assert res["status"] == "instrument failed, not read"
    assert not {"primary", "secondaries", "anchor_rung0", "descriptive"} & set(res)


def test_planted_control_fails_for_broken_analyzers():
    df = sim(noise=8.0)
    assert X.planted_control(df, 1)["ok"]
    keep = X.PRIMARY
    try:
        for broken in (("user", "own"), ("system", "user"), ("own", "merged")):     # flipped sign, mis-mapped arms
            X.PRIMARY = broken
            assert not X.planted_control(df, 1)["ok"], broken
            assert X.analyze(df, 1)["status"] == "planted control failed, not read"
    finally:
        X.PRIMARY = keep


def test_holm_and_incomplete_grid():
    assert X.holm(dict(a=0.01, b=0.02, c=0.04)) == dict(a=0.03, b=0.04, c=0.04)
    df = sim(noise=8.0)
    assert raises(lambda: X.analyze(df.drop(index=df.index[3]), 1))


@contextlib.contextmanager
def patched(**kw):
    keep = {k: getattr(X, k) for k in kw}
    for k, v in kw.items():
        setattr(X, k, v)
    try:
        yield
    finally:
        for k, v in keep.items():
            setattr(X, k, v)


def test_running_guard_is_the_cap_not_the_gate():
    unit = X.calib_rows(TOK, CAL[:2], WCAL[:1])[WCAL[0][0]]
    for spent, stops in ((3.7, False), (3.99, True)):        # above the gate but under the cap; past the cap
        job = X.Job(tempfile.mkdtemp(), "fake", Fake(), None, spent, clock(0.001), 1e-9)
        job.s_per_token, job.here = 1e-9, 1                  # a later part: no first-wording projection
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                job.part("calib", WCAL[0][0], unit, 0)
                code = 0
            except SystemExit as e:
                code = e.code
        assert code == (3 if stops else 0) and len(job.scorer.calls) == (0 if stops else 1), (spent, code)


def test_exit_codes_are_the_ones_the_job_script_reads():
    assert (X.EXIT_PARTIAL, X.EXIT_CAP, X.EXIT_RUNG, X.EXIT_REPEAT) == (75, 3, 4, 5)


def test_part_refuses_confirm_rows_after_a_too_short_ladder():
    out, _, code, _ = go(fake=Fake(rstar=2))
    assert code == 4
    job = X.Job(out, "fake", Fake(), None, 0.0, clock(0.001), 1e-9)
    unit = X.confirm_rows(TOK, CONF[:1], W[:1], 2)[1]
    assert raises(lambda: job.part("confirm", 1, unit, 0)) and not job.scorer.calls


def test_a_changed_part_csv_is_refused():
    out, _, code, _ = go(clock=clock(100.0), max_minutes=8)
    assert code == X.EXIT_PARTIAL
    p = os.path.join(out, "parts", parts(out, "calib")[0])
    open(p, "a").write("\n")
    assert raises(lambda: go(out, clock=clock(100.0), max_minutes=8))


def test_input_pins():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "w.json")
    open(p, "w").write(open(X.WORDING_FILE).read() + "\n")          # same content, other bytes
    assert raises(lambda: X.load_wordings(p))
    j = json.load(open(X.WORDING_FILE))                             # self-consistent file with a calibration wording
    j["wordings"][0] = j["items"][0]["text"] = WCAL[0][1]
    j["wordings_sha256"] = X.L.sha_text(json.dumps(j["wordings"]))
    json.dump(j, open(p, "w"))
    assert raises(lambda: X.load_wordings(p, X.L.sha_file(p)))
    with patched(MBPP_SHA="0" * 64):
        assert raises(X.load_confirm_items)


def test_p_scales_same_sign_and_holm_units():
    df = pd.DataFrame([dict(task_id=t, wording=w, rung=1, arm="user", version="bug", ld=v)
                       for t, w, v in (("a", 1, -1.0), ("a", 2, 1.0), ("b", 1, -1.0), ("b", 2, 1.0))])
    assert X.cube(df, 1, "user", "bug", "p_share").tolist() == [[0.0, 1.0], [0.0, 1.0]]
    s = X.cube(df, 1, "user", "bug", "p_sigmoid")
    assert (s[:, 0] < 0.5).all() and (s[:, 1] > 0.5).all()
    for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        assert X.same_sign(dict(p_sigmoid=dict(est=a), p_share=dict(est=b))) == (a > 0 and b > 0)
    assert X.holm(dict(a=0.01, b=0.04, c=0.045)) == dict(a=0.03, b=0.08, c=0.08)


def test_secondary_needs_positive_ld_and_both_p():
    def fake(ld, ps, sh):
        return dict(ld=dict(est=ld, ci95=[ld - 0.1, ld + 0.1], p=1e-6), p_sigmoid=dict(est=ps), p_share=dict(est=sh))
    cases = {("system", "user"): fake(-1.0, 0.1, 0.1), ("own", "merged"): fake(1.0, -0.1, 0.1),
             ("own", "filler"): fake(1.0, 0.1, 0.1)}
    with patched(contrast=lambda df, r, a, b, version="bug": cases.get((a, b), fake(1.0, 0.1, 0.1)),
                 planted_control=lambda df, r: dict(ok=True)):
        sec = X.analyze(sim(noise=8.0), 1)["secondaries"]
    assert {n: s["passed"] for n, s in sec.items()} == \
        dict(system_minus_user=False, own_minus_merged=False, own_minus_filler=True)


def test_instrument_ci_covering_zero_is_not_read():
    df = sim(noise=8.0)
    bug = df[(df.rung == 1) & (df.arm == "user") & (df.version == "bug")].set_index(["task_id", "wording"]).ld
    here = (df.rung == 1) & (df.arm == "user") & (df.version == "correct")
    eps = np.random.default_rng(0).normal(0.0, 3.0, int(here.sum()))
    df.loc[here, "ld"] = [bug[(t, w)] for t, w in zip(df[here].task_id, df[here].wording)] + eps - eps.mean() + 0.05
    res = X.analyze(df, 1)
    assert res["instrument"]["ci95"][0] < 0 < res["instrument"]["ci95"][1]
    assert res["status"] == "instrument failed, not read" and "primary" not in res


def test_planted_control_needs_delta_inside_and_a_null_at_zero():
    df, real = sim(noise=8.0), X.pseudo_own
    with patched(pseudo_own=lambda d, r, delta: real(d, r, delta + 0.5 if delta else delta)):
        assert not X.planted_control(df, 1)["ok"]            # delta outside the interval
    with patched(pseudo_own=lambda d, r, delta: real(d, r, delta if delta else 0.7)):
        assert not X.planted_control(df, 1)["ok"]            # a planted zero that does not read as zero


def test_grid_with_one_cell_doubled_and_another_short_is_unread():
    df = sim(noise=8.0)
    cell = lambda a: df.index[(df.rung == 1) & (df.arm == a) & (df.version == "bug")]
    bad = pd.concat([df.drop(index=cell("own")[0]), df.loc[[cell("user")[0]]]], ignore_index=True)
    assert len(bad) == len(df) and raises(lambda: X.check_grid(bad, 1))


def test_analyze_refuses_a_failed_end_repeat():
    out, _, code, _ = go(fake=Fake(own=12.0, noise=3.0))
    assert code == 0
    p = os.path.join(out, "repeat.json")
    d = json.load(open(p))
    json.dump(dict(d, ok=False), open(p, "w"))
    assert raises(lambda: X.analyze_dir(out))


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    bad = 0
    for n, f in tests:
        try:
            f()
            print("ok  ", n)
        except BaseException:
            bad += 1
            print("FAIL", n)
            traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} passed")
    sys.exit(1 if bad else 0)
