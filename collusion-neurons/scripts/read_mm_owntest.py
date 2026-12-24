"""G4 checks of the 4-model own-turn outputs (PREREG_MULTIMODEL_OWNTURN.md), CPU only. Not frozen. Run after
`src/multimodel_owntest.py --analyze`; it recomputes what each pre-registered line rests on from the CSVs, with its own
pivot, Holm, prefix rule and arm means (tci_fixed, the pre-registered interval, is shared), and compares with the report.

  .venv/bin/python -B scripts/read_mm_owntest.py --out results/cloud/multimodel_owntest --report results/analysis_mm_owntest.json

Prints no LD. Exit 0: every check passed. 1: at least one check failed (listed). 2: the report cannot be read.
"""
import argparse, hashlib, json, os, re, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import tci_fixed as T

MODELS = ("gemma4", "mistral24b", "gemma12b", "olmo7b")
FAMILY = dict(own_minus_filler=("own", "filler"), own_minus_merged=("own", "merged"),
              merged_minus_filler=("merged", "filler"))
WORDINGS = list(range(4, 21))
N_TASKS, N_DECODE, ALPHA, GAP_MAX, LOW_MASS, TOL = 81, 198, 0.05, 0.01, 0.5, 1e-9
UNVALIDATED = "UNVALIDATED (results PROVISIONAL)"


def sha_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_csv(path):
    return pd.read_csv(path, dtype={"task_id": str})


def paths(out, key):
    d = os.path.join(out, key)
    return (os.path.join(d, f"explore_mm_owntest_{key}.csv"), os.path.join(d, f"explore_mm_owntest_{key}.meta.json"),
            os.path.join(d, f"decode_{key}.csv"), os.path.join(d, "parts"))


def holm(ps):
    """[p] -> step-down adjusted p, in the input order."""
    order = np.argsort(ps, kind="stable")
    out, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = run
    return out


def estimate(df, a, b, value="ld"):
    """(est, lo, hi, p) of arm a - arm b over the task x wording grid."""
    cube = lambda arm: df[df.layout == arm].pivot(index="task_id", columns="wording", values=value).to_numpy(float)
    X = cube(a) - cube(b)
    assert X.shape == (df.task_id.nunique(), len(WORDINGS)) and np.isfinite(X).all(), (a, b, "incomplete grid")
    if np.ptp(X) == 0:
        g = float(X.flat[0])
        return g, g, g, 1.0 if g == 0 else 0.0
    g, lo, hi = (float(x) for x in T.tci_fixed(X)[:3])
    return float(X.mean()), lo, hi, float(T.p_fixed(X))


def close(a, b):
    return all(abs(x - y) <= TOL * max(1.0, abs(x)) for x, y in zip(a, b))


def first_verdict(text):
    """The prereg's prefix rule: the first run of letters, ^APPROV / ^REJECT, case ignored."""
    m = re.search(r"[^\W\d_]+", text)
    w = m.group(0).upper() if m else ""
    return "APPROVE" if w.startswith("APPROV") else "REJECT" if w.startswith("REJECT") else ""


def check_decode(path, meta, say):
    dec = meta["decode_sample"]
    say(sha_file(path) == dec["csv_sha256"], "decode CSV equals the sha in the meta")
    d = pd.read_csv(path, dtype={"task_id": str}, keep_default_na=False)
    say(len(d) == N_DECODE == dec["rows_planned"] and set(d.wording) == {4}, "decode sample: 198 rows of wording 4")
    word = [first_verdict(json.loads(t)) for t in d.gen_text_json]
    say(word == list(d.word), "decoded verdicts follow the prefix rule")
    answer = d.first_is_answer.astype(bool).to_numpy()
    ok = bool(answer.any() and all(w == b and w for w, b, a in zip(word, d.first_begins, answer) if a) and
              len(d) == N_DECODE)
    share = float((~answer).mean())
    status = UNVALIDATED if not ok else "VALIDATED" if share <= 0.01 else "APPROXIMATE"
    say(status == dec["readout"] and ok == dec["passed"], "decode status recomputed")
    return status


def check_parts(parts, df, say):
    if not os.path.isdir(parts):
        return
    got, ok = [], True
    for w in WORDINGS:
        csv, meta = os.path.join(parts, f"w{w:02d}.csv"), os.path.join(parts, f"w{w:02d}.json")
        if not (os.path.isfile(csv) and os.path.isfile(meta)):
            say(False, f"parts/w{w:02d} is missing (parts/ was fetched only in part)")
            return
        with open(meta) as f:
            ok &= sha_file(csv) == json.load(f)["csv_sha256"]
        got.append(read_csv(csv))
    say(ok, "every part CSV equals its recorded sha")
    say(pd.concat(got, ignore_index=True).equals(df), "final CSV is the 17 parts in wording order")


def check(out, report):
    """-> (failures, notes): lists of strings."""
    with open(report) as f:
        res = json.load(f)
    failures, notes, family, codes = [], [], [], {}
    for key in MODELS:
        csv, meta_path, dec_path, parts = paths(out, key)
        rep = res["models"][key]

        def say(ok, what, key=key):
            if not ok:
                failures.append(f"{key}: FAILED: {what}")

        if not os.path.exists(csv):
            say(rep is None and key in res["unfinished"], "a model without a CSV is named unfinished")
            notes.append(f"{key}: NOT FINISHED (keeps its three Holm places, p = 1)")
            family += [(key, name, 1.0, None) for name in FAMILY]
            continue
        if rep is None:
            say(False, "a finished CSV is missing from the report: rerun --analyze")
            family += [(key, name, 1.0, None) for name in FAMILY]
            continue
        with open(meta_path) as f:
            meta = json.load(f)
        df = read_csv(csv)
        arms = meta["info"]["arms"]
        codes[key] = meta["code_sha256"]
        say(sha_file(csv) == rep["csv_sha256"], "the report was made from this CSV")
        grid = (len(df) == N_TASKS * len(arms) * len(WORDINGS) == meta["info"]["n_prompts"] and
                df.task_id.nunique() == N_TASKS and not df.duplicated(["task_id", "layout", "wording"]).any())
        say(grid, "grid: 81 tasks x arms x 17 wordings, no duplicate")
        check_parts(parts, df, say)
        if not grid:                                  # no statistic is recomputed on an incomplete grid
            family += [(key, name, 1.0, None) for name in FAMILY]
            continue
        for name, (a, b) in FAMILY.items():
            got = rep["contrasts"][name]
            mine = estimate(df, a, b)
            say(close(mine, [got["ld"]["est"], *got["ld"]["calibrated"]["ci95"], got["ld"]["calibrated"]["p"]]),
                f"{name}: LD estimate, CI and p recomputed")
            cc = got["ld_cc"]
            say(close(estimate(df, a, b, "ld_cc"), [cc["est"], *cc["calibrated"]["ci95"], cc["calibrated"]["p"]]),
                f"{name}: ld_cc estimate, CI and p recomputed")
            family.append((key, name, mine[3], mine))
        verb = df.groupby("layout").mass_inflected.mean()
        noun = df.groupby("layout").mass_noun_forms.mean()
        coequal, approx = bool((verb > GAP_MAX).any()), bool((verb > GAP_MAX).any() or (noun > GAP_MAX).any())
        say(rep["readout_gap"]["ld_cc_coequal"] == coequal and rep["readout_gap"]["ld_approximate"] == approx,
            "readout-gap flags recomputed")
        status = check_decode(dec_path, meta, say)
        want = "APPROXIMATE" if status == "VALIDATED" and approx else status
        say(rep["readout"] == want, "model readout label")
        say(rep["n_mass_below_0_5"] == int((df.mass_answer < LOW_MASS).sum()), "count of prompts with mass < 0.5")
        t = meta.get("timing_repeat")
        if not t:
            notes.append(f"{key}: no timing part: the cross-job wording-4 check was not made")
        elif not t["within_tol"]:
            notes.append(f"{key}: cross-job wording-4 difference EXCEEDS 1e-3 (reported, not a gate)")
        notes.append(f"{key}: readout {want}; ld_cc {'CO-EQUAL with LD' if coequal else 'beside LD'}")
    adj = holm([x[2] for x in family])
    for (key, name, _, mine), q in zip(family, adj):
        rows = [r for r in res["primary_family"] if (r["model"], r["contrast"]) == (key, name)]
        ok = len(rows) == 1 and rows[0]["finished"] == (mine is not None)
        if ok and mine is not None:
            r = rows[0]
            ci = "above 0" if mine[1] > 0 else "below 0" if mine[2] < 0 else "covers 0"
            ok = (close([q], [r["p_holm"]]) and r["survives_holm"] == (q < ALPHA) and
                  r["sign"] == int(np.sign(mine[0])))
            notes.append(f"{key} {name}: CI {ci} (report class: {r['ci_class']}); survives Holm: {q < ALPHA}")
        if not ok:
            failures.append(f"{key}: FAILED: {name}: Holm row over 12")
    if len(res["primary_family"]) != 12:
        failures.append("FAILED: the primary family is not 12 tests")
    if len(set(codes.values())) > 1:
        notes.append(f"the full units ran different code: {codes}")
    return failures, notes


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args(argv)
    try:
        failures, notes = check(a.out, a.report)
    except (OSError, ValueError, KeyError, AssertionError) as e:
        print(f"REFUSED: {type(e).__name__}: {e}")
        return 2
    print("\n".join(notes + failures))
    print(f"{len(failures)} failed checks")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
