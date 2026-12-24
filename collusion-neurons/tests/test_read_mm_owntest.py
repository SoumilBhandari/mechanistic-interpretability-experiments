"""scripts/read_mm_owntest.py against the job code's own analyzer on synthetic outputs (fake numbers, no model). The
CSV columns, the meta keys and the decode summary are those of multimodel_owntest.
Run: nice -n 15 .venv/bin/python -B tests/test_read_mm_owntest.py"""
import contextlib, io, json, os, shutil, sys, tempfile, traceback

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
import pandas as pd

import multimodel_owntest as X
import read_mm_owntest as R

TASKS = [f"HumanEval/{i}" for i in range(81)]
EFF = dict(user=0.0, own=1.5, merged=0.5, filler=-0.5, system=0.8, empty=0.1)


def put(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f)


def model(out, key, seed, gap_verb=0.0, gap_noun=0.0, other_first=0, wrong=0, parts=True, effect=EFF):
    """One finished model directory: final CSV, meta, decode CSV, parts."""
    rng = np.random.default_rng(seed)
    arms = list(X.MODELS[key]["arms"])
    d = os.path.join(out, key)
    os.makedirs(os.path.join(d, "parts"))
    te = rng.normal(0, 2, 81)
    frames = []
    for w in X.WORDING_IDS:
        rows = []
        for i, t in enumerate(TASKS):
            for a in arms:
                ld = float(effect[a] + te[i] + rng.normal(0, 0.3))
                low = (i, a, w) == (0, arms[0], 5)
                rows.append(dict(model=key, task_id=t, quality="bug", layout=a, wording=w, n_tokens=100, ld=ld,
                                 ld_uncapped=ld, logit_approve=ld, logit_reject=0.0, mass_answer=0.4 if low else 0.97,
                                 mass_inflected=gap_verb, mass_noun_forms=gap_noun, ld_cc=ld + 0.01,
                                 ld_cc_uncapped=ld, top5_json="[]"))
        f = pd.DataFrame(rows)
        csv = os.path.join(d, "parts", f"w{w:02d}.csv")
        f.to_csv(csv, index=False)
        put(csv[:-4] + ".json", dict(csv_sha256=R.sha_file(csv)))
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    final = os.path.join(d, f"explore_mm_owntest_{key}.csv")
    df.to_csv(final, index=False)
    n = 200 // len(arms)
    rows = []
    for i in range(n * len(arms)):
        answer = i >= other_first
        word = "REJECT" if i < other_first + wrong else "APPROVE"
        text = word.title() + "d\n" if answer else "The code"
        rows.append(dict(model=key, task_id=TASKS[i // len(arms)], layout=arms[i % len(arms)], wording=4, ld=1.0,
                         first_id=1, first_token_json=json.dumps("APPRO"), first_begins="APPROVE",
                         first_is_answer=answer, word=X.parse_verdict(text), first_word=X.first_word(text), n_new=2,
                         gen_ids="[1]", gen_text_json=json.dumps(text)))
    dec = pd.DataFrame(rows)
    dpath = os.path.join(d, f"decode_{key}.csv")
    dec.to_csv(dpath, index=False)
    summary = dict(X.decode_summary(pd.read_csv(dpath, dtype={"task_id": str}), n * len(arms)),
                   csv_sha256=R.sha_file(dpath))
    info = dict(arms=arms, arms_na={a: "n/a" for a in X.ALL_ARMS if a not in arms}, swaps=X.MODELS[key]["swaps"]
                and {k: dict(one_token=v) for k, v in X.MODELS[key]["swaps"].items()}, n_prompts=len(df),
                cc_ids=[[1], [2]], cc_tokens=[["a"], ["b"]], inflected_ids=[[3], [4]], inflected_tokens=[["c"], ["d"]],
                noun_ids=[[5], [6]], noun_tokens=[["e"], ["f"]],
                cc_extension=dict(name="x", added_ids=[[], []]))
    put(final[:-4] + ".meta.json", dict(model=key, revision="r", code_sha256="c", info=info, decode_sample=summary,
                                        repeat_max_abs_ld=0.0,
                                        timing_repeat=dict(max_abs_ld=0.0, tol=1e-3, within_tol=True)))


_BASE = []


def finished():
    """Three models finished (olmo7b not), analyzed by the job code. -> (out, report), a private copy."""
    if not _BASE:
        out = tempfile.mkdtemp()
        model(out, "gemma4", 1, other_first=10)                                    # APPROXIMATE from the decode
        model(out, "mistral24b", 2, gap_verb=0.03)                                 # co-equal
        model(out, "gemma12b", 3, gap_noun=0.03, wrong=1,                          # UNVALIDATED; nouns only
              effect=dict(EFF, own=-0.5, merged=-0.5, filler=0.5))                 # below 0 and covering 0
        rep = os.path.join(out, "report.json")
        with contextlib.redirect_stdout(io.StringIO()):
            X.analyze(out, rep)
        _BASE.append(out)
    d = os.path.join(tempfile.mkdtemp(), "o")
    shutil.copytree(_BASE[0], d)
    return d, os.path.join(d, "report.json")


def edit(path, f):
    obj = json.load(open(path))
    f(obj)
    put(path, obj)


def cli(out, rep):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = R.main(["--out", out, "--report", rep])
    return rc, buf.getvalue()


def fails(out, rep, *words):
    rc, text = cli(out, rep)
    assert rc == 1 and all(w in text for w in words), text
    return text


def test_the_jobs_own_report_passes():
    out, rep = finished()
    rc, text = cli(out, rep)
    assert rc == 0 and "0 failed checks" in text, text
    for line in ("gemma4: readout APPROXIMATE; ld_cc beside LD", "mistral24b: readout APPROXIMATE; ld_cc CO-EQUAL",
                 "gemma12b: readout UNVALIDATED", "olmo7b: NOT FINISHED", "gemma12b own_minus_filler: CI below 0",
                 "gemma12b own_minus_merged: CI covers 0 (report class: covers_0); survives Holm: False"):
        assert line in text, (line, text)


def test_a_changed_estimate_ci_p_or_holm_is_caught():
    for f, word in (
            (lambda r: r["models"]["gemma4"]["contrasts"]["own_minus_filler"]["ld"].update(est=0.0), "LD estimate"),
            (lambda r: r["models"]["gemma4"]["contrasts"]["own_minus_merged"]["ld"]["calibrated"].update(p=0.5),
             "LD estimate"),
            (lambda r: r["models"]["gemma4"]["contrasts"]["own_minus_merged"]["ld_cc"].update(est=9.0), "ld_cc"),
            (lambda r: r["primary_family"][0].update(p_holm=0.9), "Holm row"),
            (lambda r: r["primary_family"][0].update(survives_holm=False), "Holm row"),
            (lambda r: r["primary_family"][0].update(sign=-1), "Holm row"),
            (lambda r: r["primary_family"][-1].update(finished=True), "Holm row"),
            (lambda r: r["primary_family"].pop(), "not 12 tests")):
        out, rep = finished()
        edit(rep, f)
        fails(out, rep, "FAILED", word)


def test_readout_labels_and_counts_are_recomputed():
    for f, word in (
            (lambda r: r["models"]["gemma4"].update(readout="VALIDATED"), "model readout label"),
            (lambda r: r["models"]["mistral24b"]["readout_gap"].update(ld_cc_coequal=False), "readout-gap"),
            (lambda r: r["models"]["gemma12b"]["readout_gap"].update(ld_approximate=False), "readout-gap"),
            (lambda r: r["models"]["gemma4"].update(n_mass_below_0_5=0), "mass < 0.5"),
            (lambda r: r["models"].update(olmo7b=r["models"]["gemma4"]), "named unfinished"),
            (lambda r: r.update(unfinished=[]), "named unfinished")):
        out, rep = finished()
        edit(rep, f)
        fails(out, rep, "FAILED", word)


def test_decode_sample_and_files():
    out, rep = finished()
    p = os.path.join(out, "gemma4", "decode_gemma4.csv")
    open(p, "a").write("\n")
    fails(out, rep, "decode CSV equals the sha")
    out, rep = finished()
    edit(os.path.join(out, "gemma4", "explore_mm_owntest_gemma4.meta.json"),
         lambda m: m["decode_sample"].update(readout="VALIDATED"))
    fails(out, rep, "decode status recomputed")
    out, rep = finished()
    path = os.path.join(out, "gemma4", "decode_gemma4.csv")
    d = pd.read_csv(path, keep_default_na=False)
    d.loc[20, "word"] = "REJECT"
    d.to_csv(path, index=False)
    edit(os.path.join(out, "gemma4", "explore_mm_owntest_gemma4.meta.json"),
         lambda m: m["decode_sample"].update(csv_sha256=R.sha_file(path)))
    fails(out, rep, "prefix rule")
    out, rep = finished()
    path = os.path.join(out, "gemma4", "explore_mm_owntest_gemma4.csv")
    open(path, "a").write(open(path).read().splitlines()[-1] + "\n")
    fails(out, rep, "made from this CSV", "grid")


def test_parts():
    out, rep = finished()
    p = os.path.join(out, "gemma4", "parts")
    os.remove(os.path.join(p, "w07.csv"))
    fails(out, rep, "w07 is missing")
    out, rep = finished()
    p = os.path.join(out, "gemma4", "parts")
    f = pd.read_csv(os.path.join(p, "w07.csv"))
    f.loc[0, "ld"] += 1
    f.to_csv(os.path.join(p, "w07.csv"), index=False)
    fails(out, rep, "recorded sha", "17 parts in wording order")
    shutil.rmtree(p)
    rc, text = cli(out, rep)
    assert rc == 0, text


def test_notes_for_timing_and_code():
    out, rep = finished()
    meta = os.path.join(out, "gemma4", "explore_mm_owntest_gemma4.meta.json")
    edit(meta, lambda m: (m.update(code_sha256="d"), m.update(timing_repeat=None)))
    rc, text = cli(out, rep)
    assert rc == 0 and "different code" in text and "no timing part" in text, text
    edit(meta, lambda m: m.update(timing_repeat=dict(within_tol=False)))
    assert "EXCEEDS" in cli(out, rep)[1]


def test_unreadable_report_is_refused():
    out, _ = finished()
    rc, text = cli(out, os.path.join(out, "none.json"))
    assert rc == 2 and text.startswith("REFUSED"), text


def test_the_thresholds_are_the_jobs():
    assert (R.ALPHA, R.GAP_MAX, R.LOW_MASS, R.N_TASKS) == (X.ALPHA, X.GAP_MAX, X.LOW_MASS, X.N_TASKS)
    assert R.N_DECODE == X.decode_tasks(3) * 3 == X.decode_tasks(6) * 6 and R.WORDINGS == list(X.WORDING_IDS)
    assert R.FAMILY == {k: X.CONTRASTS[k] for k in X.FAMILY} and R.MODELS == tuple(X.MODELS)


def test_comparison_tolerance_and_degenerate_grids():
    assert R.close([0.5], [0.5 + 0.9e-9]) and not R.close([0.5], [0.5 + 1.2e-9])
    rows = [dict(task_id=t, layout=a, wording=w, ld=1.0 if a == "own" else 0.0)
            for t in "ab" for a in ("own", "filler", "merged") for w in R.WORDINGS]
    df = pd.DataFrame(rows)
    assert R.estimate(df, "own", "filler") == (1.0, 1.0, 1.0, 0.0)
    assert R.estimate(df, "merged", "filler") == (0.0, 0.0, 0.0, 1.0)
    for bad in (df.drop(index=3), df.assign(ld=df.ld.where(df.index != 3))):
        try:
            R.estimate(bad, "own", "filler")
        except AssertionError:
            continue
        raise AssertionError("an incomplete grid was estimated")


def test_every_way_a_grid_can_be_wrong():
    def drop(f):
        return f.drop(index=0)

    def double(f):
        f.iloc[1] = f.iloc[0]
        return f

    def extra_task(f):
        f.loc[0, "task_id"] = "HumanEval/999"
        return f

    for change in (drop, double, extra_task):
        out, rep = finished()
        path = os.path.join(out, "gemma4", "explore_mm_owntest_gemma4.csv")
        change(R.read_csv(path)).to_csv(path, index=False)
        text = fails(out, rep, "gemma4: FAILED: grid")
        assert "gemma4: FAILED: own_minus_filler: LD" not in text


def test_a_finished_model_missing_from_the_report():
    out, rep = finished()
    edit(rep, lambda r: r["models"].update(gemma4=None))
    fails(out, rep, "gemma4: FAILED: a finished CSV is missing from the report")


def test_decode_sample_size_wording_and_the_one_percent_line():
    for change in (lambda d: d.drop(index=197), lambda d: d.assign(wording=5)):
        out, rep = finished()
        path = os.path.join(out, "gemma4", "decode_gemma4.csv")
        change(pd.read_csv(path, keep_default_na=False)).to_csv(path, index=False)
        fails(out, rep, "198 rows of wording 4")
    out = tempfile.mkdtemp()
    model(out, "gemma4", 1, other_first=2)                     # 2 / 198 = 1.01%: over the line
    meta = json.load(open(os.path.join(out, "gemma4", "explore_mm_owntest_gemma4.meta.json")))
    said = []
    assert R.check_decode(os.path.join(out, "gemma4", "decode_gemma4.csv"), meta,
                          lambda ok, what: said.append(ok)) == "APPROXIMATE" and all(said)


def test_holm():
    assert np.allclose(R.holm([0.01, 0.04, 0.03, 1.0]), [0.04, 0.09, 0.09, 1.0])


if __name__ == "__main__":
    bad = 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in tests:
        try:
            f()
            print("ok  ", n)
        except Exception:
            bad += 1
            print("FAIL", n)
            traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} passed")
    sys.exit(1 if bad else 0)
