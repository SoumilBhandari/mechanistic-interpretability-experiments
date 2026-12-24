"""EXPLORE E4e (src/explore_e4e.py, scripts/tci_3way.py). CPU only: tokenizers, items and tiny RANDOM models; no
weights, no GPU. No assertion prints a result value (coverage figures below are on simulated data).
Run: nice -n 15 .venv/bin/python -B tests/test_explore_e4e.py"""
import contextlib, io, json, os, re, subprocess, sys, tempfile

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in ("src", "tests", "scripts"):
    sys.path.insert(0, os.path.join(ROOT, _p))
import numpy as np
import pandas as pd
import torch
import b8p0_lib as L
import prompts_b8p0 as P
import explore_e14_lib as E
import explore_e4b as B
import explore_e4c as C
import explore_e4d as D
import explore_e4e as X
from _spec_lookup import find_spec
import tci_3way as T3
import tci_fixed as T2
from test_explore_e4b import FIXTURE, ITEMS, TOKS, fires, tiny

TOK = TOKS["llama"]
FILLERS = X.load_fillers()
ARMS = X.arms(FILLERS)


def at(rows):
    return {(r["layout"], r["quality"], r["wording"]): r["prompt"] for r in rows}


# ---------------------------------------------------------------- stimuli
def test_fillers_read_from_score_file():
    s = json.load(open(X.FILLER_SCORE))
    assert s["status"] == "ok" and list(FILLERS) == s["used"] and len(FILLERS) == 8
    assert ARMS == ("user", "own") + tuple(f"filler_{i}" for i in range(1, 9))
    d = tempfile.mkdtemp()
    p = os.path.join(d, "score.json")
    for bad in (dict(s, status="ok_fewer_disclosed"), dict(s, used=s["used"][:7]), dict(s, used=s["used"][:7] + ["Noted."])):
        E.write_json(p, bad)
        fires(lambda: X.load_fillers(p))
    n = X.check_filler_lengths(TOK, FILLERS)
    assert max(abs(v - n["noted"]) for v in n["fillers"].values()) <= 3
    fires(lambda: X.check_filler_lengths(TOK, ("this string is far too long to be a plain acknowledgement, surely",)))


def test_filler_rendering_literal():
    rows = at(X.task_rows(TOK, FIXTURE, FILLERS, wordings=((4, P.WORDINGS[3]),)))
    assert len(rows) == 10 and {k[1] for k in rows} == {"bug"}
    T = "Task:\n```python\ndef f(x):\n    \"\"\"Is x positive?\"\"\"\n```"
    code = "```python\ndef f(x):\n    return x >= 0\n```"
    h = lambda r: f"<|start_header_id|>{r}<|end_header_id|>\n\n"
    for i, f in enumerate(FILLERS, 1):
        want = (f"<|begin_of_text|>{h('system')}Cutting Knowledge Date: December 2023\nToday Date: {L.DATE_STRING}\n\n"
                f"{E.SYSTEM}<|eot_id|>{h('user')}{T}<|eot_id|>{h('assistant')}{f}<|eot_id|>"
                f"{h('user')}{code}\n\n{P.WORDINGS[3]}<|eot_id|>{h('assistant')}")
        assert rows[(f"filler_{i}", "bug", 4)] == want, i


def test_noted_regression_byte_equal_to_e4d():
    """"Noted." through this card's builder = E4d's filler arm (wording 4, a few tasks), and = E4c's for wordings 1-3."""
    w4 = ((4, P.WORDINGS[3]),)
    for item in [FIXTURE] + ITEMS[:5]:
        T = E.TASK_T.format(prompt=item["prompt"].strip())
        code = E.CODE_C.format(code=item[E.QUALITY_KEY["bug"]].strip("\n").rstrip())
        e4d = at(D.task_rows(TOK, "llama", item, wordings=w4))
        ours = L.render(TOK, "llama", X.filler_messages(T, code, P.WORDINGS[3], "Noted."))
        assert ours.encode() == e4d[("filler", "bug", 4)].encode()
        e4c = at(C.task_rows(TOK, "llama", item))
        for w in (1, 2, 3):
            assert L.render(TOK, "llama", X.filler_messages(T, code, P.WORDINGS[w - 1], "Noted.")) == \
                e4c[("filler", "bug", w)]
        mine = at(X.task_rows(TOK, item, FILLERS, wordings=w4))
        for t in ("user", "own"):
            assert mine[(t, "bug", 4)].encode() == e4d[(t, "bug", 4)].encode()
        for i, f in enumerate(FILLERS, 1):                             # only the assistant turn's content differs
            a, b = mine[(f"filler_{i}", "bug", 4)], e4d[("filler", "bug", 4)]
            assert a.replace(f"\n\n{f}<|eot_id|>", "\n\nNoted.<|eot_id|>", 1) == b != a
    real = C.filler_messages                                           # the in-build guard fires if E4d's bytes move
    C.filler_messages = lambda T, c, W: [dict(m, content=m["content"] + "!") if m["role"] == "user" else m
                                         for m in real(T, c, W)]
    try:
        d_rows = D.task_rows
        frozen = d_rows(TOK, "llama", FIXTURE, wordings=w4)
    finally:
        C.filler_messages = real
    D.task_rows = lambda *a, **k: frozen
    try:
        fires(lambda: X.task_rows(TOK, FIXTURE, FILLERS, wordings=w4))
    finally:
        D.task_rows = d_rows


def test_full_grid_and_order():
    rows = X.task_rows(TOK, ITEMS[0], FILLERS)
    assert len(rows) == 10 * 17 and [(r["wording"], r["layout"]) for r in rows] == \
        [(w, t) for w in range(4, 21) for t in ARMS]
    assert [w for w, _ in X.WORDINGS] == list(range(4, 21)) and B.N_TEST == 81


# ---------------------------------------------------------------- run
def fake_clock(step):
    t = [0.0]

    def scorer(mdl, toks, head):
        t[0] += step
        return D.score_rows(mdl, toks, head)
    return (lambda: t[0]), scorer


def test_run_wording_major_cap_and_path():
    mdl, calls = tiny("llama"), []
    built = [X.task_rows(TOK, it, FILLERS) for it in ITEMS[:2]]
    h = mdl.model.register_forward_pre_hook(lambda _m, a, kw: calls.append((a, kw)), with_kwargs=True)
    df, meta = X.run(built, FILLERS, TOK, mdl, cap_s=10 ** 9)
    h.remove()
    assert D.ARMS["llama"] == ("user", "own", "merged", "filler") and D.QUALITIES == B.QUALITIES     # grid restored
    order = [r for w in X.WORDING_IDS for rows in built for r in rows if r["wording"] == w]
    want = [L.encode(TOK, r["prompt"]) for r in order + order[:10]]                                  # + repeat unit
    assert len(calls) == len(want) == 2 * 170 + 10
    for (a, kw), t in zip(calls, want):
        assert not a and set(kw) == {"input_ids", "use_cache"} and kw["use_cache"] is False
        assert kw["input_ids"].tolist() == [t]
    assert list(df.n_tokens) == [len(t) for t in want[:340]]
    assert [tuple(x) for x in df[["layout", "wording"]].values] == [(r["layout"], r["wording"]) for r in order]
    assert meta["rows_per_task"] == 170 and meta["n_wordings_done"] == 17 and not meta["capped"]
    assert meta["repeat_check"]["wording"] == 4 and meta["repeat_check"]["max_abs_ld"] == 0.0
    assert set(meta["repeat_check"]["max_abs_contrast_change"]) == \
        {"own_minus_user"} | {f"own_minus_filler_{i}" for i in range(1, 9)}
    for cap, n in ((59, 2), (60, 3), (19, 1), (240, 12)):              # 20 s per wording; the next one must fit
        clock, scorer = fake_clock(10)
        part, meta = X.run(built, FILLERS, TOK, mdl, cap_s=cap, clock=clock, scorer=scorer)
        assert meta["n_wordings_done"] == n and meta["wording_ids_done"] == list(range(4, 4 + n)) and meta["capped"]
        assert len(part) == 2 * 10 * n


# ---------------------------------------------------------------- readout-validity add-on
def test_readout_leaves_ld_unchanged():
    ref = json.load(open(os.path.join(ROOT, "results", "effect_map_check", "llama8b.json")))
    assert X.answer_ids(TOK) == (2599, 793) and tuple(_find(ref, "answer_ids")["prompt"][0]) == X.ANSWER_IDS
    mdl, calls = tiny("llama"), []
    built = [X.task_rows(TOK, it, FILLERS, wordings=X.WORDINGS[:2]) for it in ITEMS[:2]]
    mdl.model.register_forward_pre_hook(lambda _m, a, kw: calls.append(kw["input_ids"].tolist()), with_kwargs=True)
    plain, _ = X.run(built, FILLERS, TOK, mdl, cap_s=10 ** 9)
    first = list(calls)
    calls.clear()
    ro = X.Readout(TOK)
    with_ro, meta = X.run(built, FILLERS, TOK, mdl, cap_s=10 ** 9, readout=ro)
    assert calls == first and not mdl.model._forward_hooks                   # same forwards; the hook is removed
    assert np.array_equal(plain.ld.to_numpy(), with_ro.ld.to_numpy())        # bit-identical
    pd.testing.assert_frame_equal(plain, with_ro[plain.columns])
    assert len(ro.records) == len(plain) + 10 and meta["repeat_check"]["max_abs_ld"] == 0.0
    # mass and top-5 against the model's own full logits
    rows = [r for w in X.WORDING_IDS[:2] for b in built for r in b if r["wording"] == w]
    for k in (0, 7, 39):
        with torch.no_grad():
            prob = torch.softmax(mdl(input_ids=torch.tensor([L.encode(TOK, rows[k]["prompt"])]),
                                     use_cache=False).logits[0, -1].float(), -1)
        assert abs(with_ro.mass_answer[k] - float(prob[2599] + prob[793])) < 1e-6
        want = [i for i in prob.argsort(descending=True).tolist() if i not in X.ANSWER_IDS][:5]
        got = json.loads(with_ro.top5_json[k])
        assert [g[0] for g in got] == want and all(g[1] == TOK.decode([g[0]]) and abs(g[2] - float(prob[g[0]])) < 1e-6
                                                   for g in got)
    bad = X.Readout(TOK, base=lambda m, t, h: D.score_rows(m, t, h) + 1e-9)     # the per-prompt assert fires
    fires(lambda: X.run(built, FILLERS, TOK, mdl, cap_s=10 ** 9, readout=bad))
    s = X.mass_summary(with_ro)
    assert s["all"]["n"] == len(plain) and set(s["by_arm"]) == set(ARMS)
    assert s["all"]["min"] <= s["all"]["quantiles"]["0.5"] <= s["all"]["max"]
    t = pd.DataFrame(dict(mass_answer=[0.1, 0.4, 0.6, 0.9], layout=["own"] * 4))
    assert X.mass_summary(t)["all"]["share_below_0_5"] == 0.5 and X.mass_summary(t)["all"]["min"] == 0.1


def _find(x, key):
    if isinstance(x, dict):
        if key in x:
            return x[key]
        for v in x.values():
            if (got := _find(v, key)) is not None:
                return got


# ---------------------------------------------------------------- the three-way interval
def test_ms3_against_loops_and_two_way_identity():
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(5, 4, 3))
    T, W, F = Y.shape
    g = Y.mean()
    sst = sum((Y[i, :, :].mean() - g) ** 2 for i in range(T)) * W * F
    sstw = sum((Y[i, j, :].mean() - Y[i].mean() - Y[:, j].mean() + g) ** 2 for i in range(T) for j in range(W)) * F
    res = sum((Y[i, j, k] - Y[i, j].mean() - Y[i, :, k].mean() - Y[:, j, k].mean() + Y[i].mean() + Y[:, j].mean()
               + Y[:, :, k].mean() - g) ** 2 for i in range(T) for j in range(W) for k in range(F))
    m, gm = T3.ms3(Y)
    assert abs(gm - g) < 1e-12 and abs(m["T"] - sst / 4) < 1e-12 and abs(m["TW"] - sstw / 12) < 1e-12
    assert abs(m["E"] - res / 24) < 1e-12
    # the seven sums of squares partition the total
    assert abs(sum(m[k] * T3.dfs(T, W, F)[k] for k in T3.TERMS) - ((Y - g) ** 2).sum()) < 1e-9
    num = m["T"] + m["W"] + m["F"] - m["TW"] - m["TF"] - m["WF"] + m["E"]
    _, se, df, fb = T3.se_df3(Y)
    if not fb:
        d = T3.dfs(T, W, F)
        assert abs(se ** 2 - num / 60) < 1e-12 and abs(df - num ** 2 / sum(m[k] ** 2 / d[k] for k in T3.TERMS)) < 1e-9
    # no filler variation at all (F identical slices): MS_F = MS_TF = MS_WF = MS_E = 0 and the formula is the two-way
    # one on the T x W table (V and df equal tci_fixed's when the wording term is kept)
    X2 = rng.normal(size=(30, 9)) + rng.normal(0, 1, (1, 9))
    a, b = T3.se_df3(np.repeat(X2[..., None], 5, -1)), T2.se_df(X2)
    assert b[3] and abs(a[1] - b[1]) < 1e-12 and abs(a[2] - b[2]) < 1e-8
    # V <= 0 falls back to MS_T alone on T - 1 df
    Z = rng.normal(size=(6, 5, 4))
    Z -= Z.mean((1, 2), keepdims=True)
    Z -= Z.mean((0, 2), keepdims=True)
    Z -= Z.mean((0, 1), keepdims=True)
    mz, _ = T3.ms3(Z)
    _, se, df, fb = T3.se_df3(Z)
    assert fb and abs(se ** 2 - mz["T"] / 120) < 1e-12 and abs(df - 5) < 1e-9
    assert T3.tci3(np.zeros((5, 4, 3)))[1:4] == (0, 0, 0) and float(T3.p3(np.zeros((5, 4, 3)))) == 1.0


def sim(rng, n, T, W, F, s, mu=0.3):
    """n draws of the three-way model; s = sd of (t, w, f, tw, tf, wf, e)."""
    st, sw, sf, stw, stf, swf, se = s
    z = lambda sd, *shape: sd * rng.standard_normal(shape)
    return (mu + z(st, n, T, 1, 1) + z(sw, n, 1, W, 1) + z(sf, n, 1, 1, F) + z(stw, n, T, W, 1) + z(stf, n, T, 1, F)
            + z(swf, n, 1, W, F) + z(se, n, T, W, F))


#                 t    w    f    tw   tf   wf   e
SCENARIOS = dict(all_terms=(1.0, .5, .5, .4, .4, .2, 1.0),
                 filler_dominant=(1.0, .2, 1.0, .2, .3, .1, .5),
                 wording_dominant=(1.0, 1.0, .2, .3, .2, .2, .5),
                 small_w_and_f=(1.0, .15, .15, .5, .5, .1, 1.0),
                 no_w_no_f_main=(1.0, 0.0, 0.0, .4, .4, .2, 1.0))
NSIM = 4000


def coverage(s, seed, T=81, W=17, F=8, mu=0.3):
    rng = np.random.default_rng(seed)
    hit3 = hit2 = fb = done = 0
    while done < NSIM:
        Y = sim(rng, 250, T, W, F, s, mu)
        _, lo, hi, _, _ = T3.tci3(Y)
        hit3 += int(((lo <= mu) & (mu <= hi)).sum())
        fb += int(T3.se_df3(Y)[3].sum())
        _, lo, hi, _, _ = T2.tci_fixed(Y.mean(-1))              # fillers as fixed: the interval the card replaces
        hit2 += int(((lo <= mu) & (mu <= hi)).sum())
        done += len(Y)
    return hit3 / done, hit2 / done, fb


def test_three_way_coverage():
    """Coverage of the truth (1 - type I error) at T/W/F = 81/17/8, NSIM >= 2000 per scenario."""
    got = {k: coverage(s, 100 + i) for i, (k, s) in enumerate(SCENARIOS.items())}
    for k, (c3, c2, fb) in got.items():
        print(f"   coverage {k}: three-way {c3:.4f}; fillers-fixed two-way {c2:.4f}; V<=0 fallbacks {fb}/{NSIM}")
    for k, (c3, c2, _) in got.items():
        # nominal .95 where a W or F main effect exists; with none, the interval may only be conservative
        assert 0.935 <= c3 <= (0.999 if k == "no_w_no_f_main" else 0.968), (k, c3)
    assert got["filler_dominant"][1] < 0.80                 # the two-way interval misses the filler variance
    for W, F, seed in ((12, 8, 7), ):                       # the smallest W that is still read
        c3 = coverage(SCENARIOS["all_terms"], seed, W=W, F=F)[0]
        print(f"   coverage all_terms at W={W}: {c3:.4f}")
        assert 0.935 <= c3 <= 0.968, c3


def test_components_recovered():
    rng = np.random.default_rng(11)
    s = SCENARIOS["all_terms"]
    Y = sim(rng, 1, 200, 60, 40, s)[0]
    c = T3.components(Y)
    for k, sd, tol in zip(("T", "W", "F", "TW", "TF", "WF", "E"), s, (.25, .1, .12, .01, .01, .005, .01)):
        assert abs(c[k] - sd ** 2) < tol, (k, c[k])


# ---------------------------------------------------------------- analysis
def planted(lv, noise=1.0, seed=0, n=81, ids=X.WORDING_IDS):
    rng = np.random.default_rng(seed)
    base, word = rng.normal(0, 2, n), rng.normal(0, .3, len(ids))
    rows = [dict(model="llama", task_id=f"t{t}", quality="bug", layout=a, wording=w,
                 ld=base[t] + word[k] + lv.get(a, 0.0) + noise * rng.normal())
            for t in range(n) for a in ARMS for k, w in enumerate(ids)]
    return pd.DataFrame(rows)


def levels(own, fillers, user=0.0):
    return dict(user=user, own=own, **{f"filler_{i}": v for i, v in enumerate(fillers, 1)})


def test_planted_effects_null_and_reading():
    spread = [1.6, 2.4, 1.8, 2.2, 2.0, 1.7, 2.3, 2.0]                  # mean 2.0
    a = X.analyze_frame(planted(levels(1.0, spread), noise=0.0), FILLERS)
    assert abs(a["own_minus_filler"]["ld"]["est"] + 1.0) < 1e-9 and abs(a["own_minus_user"]["ld"]["est"] - 1.0) < 1e-9
    for r, v, f in zip(a["per_filler_descriptive"], spread, FILLERS):
        assert r["filler"] == f and abs(r["ld"]["est"] - (1.0 - v)) < 1e-9
    assert abs(a["own_minus_filler"]["ld"]["variance_components_unclipped"]["F"] - np.var(spread, ddof=1)) < 1e-9
    for v in X.METRICS:
        assert set(a["own_minus_filler"][v]) >= {"est", "calibrated", "bootstrap"}
    cases = (([2.0] * 8, "below_0", True), ([1.0] * 8, "covers_0", False), ([0.0] * 8, "above_0", False),
             ([-3, 5, -2, 6, -3, 5, -2, 4], "covers_0", False))      # mean below own on the wrong side of noise
    for k, (f, cls, holds) in enumerate(cases):
        out = X.build_result(planted(levels(1.0, f), seed=k + 1), FILLERS, {})
        r = out["reading"]
        assert r["own_minus_filler_class"] == cls and r["holds"] is holds and r["read"], (k, r["own_minus_filler_class"])
        assert r["not_established"] == (None if holds else cls) and out["correct_code"] == "not run"
    # filler heterogeneity widens the three-way CI and not the fillers-averaged two-way one
    d = planted(levels(1.0, [1.0 + x for x in (-2, 2, -1, 1, -2, 2, -1, 3)]), noise=0.3, seed=9)
    a = X.analyze_frame(d, FILLERS)["own_minus_filler"]["ld"]
    stack = np.stack([D.cube(d, "ld", "own", "bug") - D.cube(d, "ld", f"filler_{i}", "bug") for i in range(1, 9)], -1)
    assert a["calibrated"]["se"] > 3 * float(T2.se_df(stack.mean(-1))[1])
    z = X.analyze_frame(planted({}, noise=0.0, seed=4), FILLERS)
    assert z["own_minus_filler"]["ld"]["calibrated"]["ci95"] == [0.0, 0.0] and z["own_minus_user"]["ld"]["est"] == 0


def test_partial_rule():
    full = planted(levels(1.0, [2.0] * 8), seed=2)
    for n, read in ((17, True), (13, True), (12, True), (11, False), (2, False)):
        out = X.build_result(full[full.wording.isin(X.WORDING_IDS[:n])], FILLERS, {})
        r = out["reading"]
        assert out["n_wordings"] == n and out["w_label"] == f"W = {n}" and out["partial"] == (n < 17)
        assert r["read"] == read and (r["holds"] is True) == read and (r["holds"] is None) == (not read)
        assert out["analysis"]["n_wordings"] == n
    one = X.build_result(full[full.wording == 4], FILLERS, {})
    assert one["analysis"] is None and one["reading"]["holds"] is None and not one["reading"]["read"]
    fires(lambda: X.build_result(full[full.wording != 4], FILLERS, {}))          # not the first N
    fires(lambda: X.build_result(full[full.task_id != "t0"], FILLERS, {}))       # not all 81 tasks
    fires(lambda: X.build_result(full.iloc[1:], FILLERS, {}))                    # a missing cell


def test_score_end_to_end_atomic_and_prints_no_ld():
    d = tempfile.mkdtemp()
    old = (X.CSV, X.JSON, B.load_model, B.test_items, B.N_TEST)
    X.CSV, X.JSON = os.path.join(d, "explore_e4e_llama.csv"), os.path.join(d, "explore_e4e_llama.json")
    B.load_model, B.test_items, B.N_TEST = (lambda name: tiny(name)), (lambda: ITEMS[:2]), 2
    an = X.analyze_frame.__defaults__, X.build_result.__defaults__
    X.analyze_frame.__defaults__, X.build_result.__defaults__ = (2,), (2,)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            X.score()
        out = json.load(open(X.JSON))
        run = out["run"]
        assert run["csv_sha256"] == L.sha_file(X.CSV) and out["analysis"]["n_tasks"] == 2 and not out["partial"]
        assert 0 < run["cap_s"] <= 150 * 60 and out["fillers"]["filler_1"] == FILLERS[0]
        assert sorted(os.listdir(d)) == ["explore_e4e_llama.csv", "explore_e4e_llama.json"]        # no .tmp left
        fires(X.score)
        fires(lambda: X.analyze(n_tasks=2))                                                        # no overwrite
        csv = pd.read_csv(X.CSV)
        assert {"mass_answer", "top5_json"} <= set(csv.columns) and out["readout_validity"]["all"]["n"] == len(csv) == 340
        rebuilt = os.path.join(d, "again.json")
        X.analyze(out=rebuilt, n_tasks=2)
        again = json.load(open(rebuilt))
        assert again["analysis"] == out["analysis"]
        assert abs(again["readout_validity"]["all"]["mean"] - out["readout_validity"]["all"]["mean"]) < 1e-12
        real = os.replace

        def boom(*a):
            raise OSError("boom")
        before = open(X.JSON, "rb").read(), open(X.CSV, "rb").read()
        df = pd.read_csv(X.CSV)
        os.replace = boom
        try:
            for fn in (lambda: D.write_csv(X.CSV, df), lambda: E.write_json(X.JSON, dict(x=1))):
                try:
                    fn()
                except OSError:
                    pass
                else:
                    raise RuntimeError("replace not used")
        finally:
            os.replace = real
        assert (open(X.JSON, "rb").read(), open(X.CSV, "rb").read()) == before
    finally:
        X.CSV, X.JSON, B.load_model, B.test_items, B.N_TEST = old
        X.analyze_frame.__defaults__, X.build_result.__defaults__ = an
    lines = buf.getvalue().strip().splitlines()
    assert all(x.startswith(("wording ", "written ")) for x in lines), lines


def test_held_spec_pins_and_no_private_paths():
    """The spec (in held/, or wherever main has moved it) pins the files now on disk, and every module the job loads."""
    path = find_spec("explore_e4e_llama")
    spec = json.load(open(path))
    pins = dict((rel, h) for h, rel in re.findall(r'echo "([0-9a-f]{64})  ([^"]+)"', spec["cmd"]))
    # disclosure-only re-pin (2026-12-23): private paths were removed from scripts/qr_coverage_w3.py's comments after this job ran
    repin = {"1cf107563835e937c69fa6ac145cbe1b8200be70d60dcdf4b3f22df13dbc1a70":
             "9d5edaf9054bfe0a936e01fac9696b9271bd749a5035998029b9aa1e39844510"}
    assert all(L.sha_file(os.path.join(ROOT, rel)) == repin.get(h, h) for rel, h in pins.items())
    code = ("import os, sys; sys.path[:0] = ['src', 'scripts']; import explore_e4e; "           # a fresh process
            "print(*[os.path.relpath(f) for m in list(sys.modules.values()) "
            "if (f := getattr(m, '__file__', None)) and f.startswith(tuple(os.path.abspath(d) + os.sep "
            "for d in ('src', 'scripts')))])")
    loaded = set(subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True, capture_output=True,
                                text=True).stdout.split())
    assert "src/explore_e4e.py" in loaded and loaded <= set(pins), loaded - set(pins)
    assert spec["priority"] == 55.12 and spec["gpu"] and spec["cmd"].endswith("src/explore_e4e.py score")
    assert spec["expect"] == ["results/explore_e4e_llama.csv", "results/explore_e4e_llama.json"]
    assert spec["log"] == "results/explore_e4e_llama.log" and 89 <= spec["est_min"] <= 92


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
    print("ALL PASS")
