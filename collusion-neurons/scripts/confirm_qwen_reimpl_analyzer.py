"""Independent analyzer for the B8' CONFIRM (Qwen3-8B) run directory.

Written only from PREREG_B8_CONFIRM_QWEN.md, REASONS section 2 and DATA_CONTRACT.md.
Usage: python -I reimpl_analyzer.py RUN_DIR OUT_JSON
Exit 0: report written. Exit 2: run refused ("unread"); no report is written.
"""
import hashlib
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t as student_t

ARMS = ("user", "own", "merged", "system", "filler")
VERSIONS = ("bug", "correct")
SCALES = {
    "ld": lambda x: x,
    "p_sigmoid": expit,
    "p_share": lambda x: (x > 0).astype(np.float64),
}
SECONDARIES = (("system", "user"), ("own", "merged"), ("own", "filler"))
DESCRIPTIVES = (("own", "user"),) + SECONDARIES + (("own", "system"),)
N_TASKS, N_WORDINGS = 118, 40
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
WORDING_SHA = "930dd28116ff35c62c59d468adeff10da634588706df1248be88ff281596b090"
DELTA, NOISE_SD, SEED = 1.36, 1.5, 20261223
REPEAT_TOL = 0.01
ALPHA = 0.05
NOTE = "primary passes at r* but was not confirmed at the neutral prompt (rung 0)"


class Unread(Exception):
    """The run may not be read at all."""


def require(cond, msg):
    if not cond:
        raise Unread(msg)


# ---------------------------------------------------------------- statistics
def interval(Y):
    """Grand mean of a complete T x W table, tasks and wordings both random."""
    Y = np.asarray(Y, dtype=np.float64)
    T, W = Y.shape
    est = float(Y.mean())
    a = Y.mean(axis=1) - est
    b = Y.mean(axis=0) - est
    resid = Y - est - a[:, None] - b[None, :]
    ms_t = W * float(a @ a) / (T - 1)
    ms_w = T * float(b @ b) / (W - 1)
    ms_e = float((resid ** 2).sum()) / ((T - 1) * (W - 1))
    if ms_w > ms_e:
        num = ms_t + ms_w - ms_e
        df = num ** 2 / (ms_t ** 2 / (T - 1) + ms_w ** 2 / (W - 1)
                         + ms_e ** 2 / ((T - 1) * (W - 1)))
    else:
        num = ms_t
        df = float(T - 1)
    se = math.sqrt(num / (T * W))
    if se > 0:
        half = float(student_t.ppf(0.975, df)) * se
        p = float(2.0 * student_t.sf(abs(est) / se, df))
    else:  # zero-variance table: the t statistic is undefined, use its limit
        half = 0.0
        p = 1.0 if est == 0 else 0.0
    return {"est": est, "ci95": [est - half, est + half], "se": se,
            "df": float(df), "p": p}


def holm(pvals):
    """{name: p} -> {name: step-down adjusted p}."""
    m, running, out = len(pvals), 0.0, {}
    for i, k in enumerate(sorted(pvals, key=pvals.get)):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def difference(cells, rung, a, b, version, scale):
    f = SCALES[scale]
    return f(cells[rung, a, version]) - f(cells[rung, b, version])


def contrast(cells, rung, a, b, version, scale="ld"):
    return interval(difference(cells, rung, a, b, version, scale))


def contrast_all(cells, rung, a, b, version):
    return {s: contrast(cells, rung, a, b, version, s) for s in SCALES}


def both_p_positive(block):
    return block["p_sigmoid"]["est"] > 0 and block["p_share"]["est"] > 0


def criterion(block):
    return bool(block["ld"]["ci95"][0] > 0 and both_p_positive(block))


# ------------------------------------------------------------ planted control
def planted_control(cells, r):
    user = cells[r, "user", "bug"]  # rows: task_id (string order), cols: wording
    eps = np.random.default_rng(SEED).normal(0.0, NOISE_SD, size=user.size)
    eps = (eps - eps.mean()).reshape(user.shape)

    def frame(delta):
        c = dict(cells)
        c[r, "own", "bug"] = user + delta + eps
        return c

    frames = frame(DELTA), frame(0.0)

    def check(a, b):
        planted, null = (contrast(c, r, a, b, "bug") for c in frames)
        lo, hi = planted["ci95"]
        nlo, nhi = null["ci95"]
        ok = lo <= DELTA <= hi and lo > 0 and nlo <= 0 <= nhi
        return bool(ok), planted, null

    ok, planted, null = check("own", "user")
    # Wrong analyzers must fail: reversed sign, or `own` read from another arm.
    broken = [("user", "own")] + [(x, "user") for x in ("merged", "system", "filler")]
    ok = ok and not any(check(a, b)[0] for a, b in broken)
    return {"ok": bool(ok), "delta": DELTA, "planted": planted, "null": null}


# -------------------------------------------------------------------- loading
def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load(run):
    def raw(name):
        path = os.path.join(run, name)
        require(os.path.isfile(path), f"missing {name}")
        with open(path, "rb") as fh:
            return fh.read()

    csv_bytes, rung_bytes = raw("confirm_qwen_scores.csv"), raw("rung_frozen.json")
    meta = json.loads(raw("confirm_qwen_scores.meta.json"))
    rung_rec, repeat = json.loads(rung_bytes), json.loads(raw("repeat.json"))
    csv_sha, rung_sha = sha256(csv_bytes), sha256(rung_bytes)

    r = rung_rec["rung"]
    require(type(r) is int and r in (-1, 0, 1), f"frozen rung {r!r} stops the job")
    require(meta["rung"] == r, "meta.rung != rung_frozen.rung")
    require(meta["csv_sha256"] == csv_sha, "score CSV sha mismatch")
    require(meta["rung_sha256"] == rung_sha, "rung_frozen.json sha mismatch")
    require(meta["code_sha256"] == rung_rec["code_sha256"], "code sha mismatch")
    require(meta["revision"] == REVISION == rung_rec["revision"], "model revision pin")
    require(meta["dtype"] == "float32", "dtype pin")
    require(meta["wording_sha256"] == WORDING_SHA, "wording bank sha")
    require(repeat["ok"] is True and abs(repeat["max_abs_ld"]) <= REPEAT_TOL,
            "end repeat failed")
    require(meta["n_tasks"] == N_TASKS and meta["n_wordings"] == N_WORDINGS,
            "grid size is not 118 x 40")

    # Every field as text first, then Python float(): exact round-trip parsing.
    df = pd.read_csv(os.path.join(run, "confirm_qwen_scores.csv"), dtype=str,
                     keep_default_na=False)
    for col in ("rung", "wording"):
        df[col] = [int(v) for v in df[col]]
    for col in ("ld", "mass_answer"):
        df[col] = np.array([float(v) for v in df[col]], dtype=np.float64)
    require(len(df) == meta["rows"], "row count != meta.rows")
    require((df["model"] == "qwen").all(), "unexpected model")
    require(np.isfinite(df["ld"]).all(), "non-finite LD")
    require(np.isfinite(df["mass_answer"]).all(), "non-finite mass_answer")
    return df, meta, r, csv_sha, rung_sha


def build_cells(df, r):
    """{(rung, arm, version): T x W array of ld}; refuses an incomplete grid."""
    key = ["task_id", "rung", "arm", "version", "wording"]
    require(not df.duplicated(key).any(), "duplicated row")
    expected = {(r, a, v) for a in ARMS for v in VERSIONS}
    if r != 0:
        expected |= {(0, "user", "bug"), (0, "own", "bug")}
    groups = {k: g for k, g in df.groupby(["rung", "arm", "version"])}
    require(set(groups) == expected, "missing or unexpected cell")
    tasks = sorted(df["task_id"].unique())  # string order, as task_id is a string
    wordings = sorted(df["wording"].unique())
    require(len(tasks) == N_TASKS, "task count")
    require(wordings == list(range(1, N_WORDINGS + 1)), "wording ids")
    cells = {}
    for k, g in groups.items():
        tab = g.pivot(index="task_id", columns="wording", values="ld")
        tab = tab.reindex(index=tasks, columns=wordings)
        require(len(g) == tab.size and not tab.isna().any().any(), f"incomplete cell {k}")
        cells[k] = tab.to_numpy(dtype=np.float64)
    return cells


# --------------------------------------------------------------------- report
def analyze(run):
    df, meta, r, csv_sha, rung_sha = load(run)
    cells = build_cells(df, r)
    main = df[df["rung"] == r]
    rep = {
        "rung": r,
        "n_tasks": int(main["task_id"].nunique()),
        "n_wordings": int(main["wording"].nunique()),
        "scores_sha256": csv_sha,
        "rung_file_sha256": rung_sha,
        "code_sha256": meta["code_sha256"],
    }

    # 1. planted control
    rep["planted_control"] = planted_control(cells, r)
    if not rep["planted_control"]["ok"]:
        rep["status"] = "planted control failed, not read"
        return rep

    # 2. instrument gate
    rep["instrument"] = interval(cells[r, "user", "correct"] - cells[r, "user", "bug"])
    if not rep["instrument"]["ci95"][0] > 0:
        rep["status"] = "instrument failed, not read"
        return rep
    rep["status"] = "read"

    # 3 and 5. primary, and the rung-0 anchor its label depends on
    primary = contrast_all(cells, r, "own", "user", "bug")
    anchor = contrast_all(cells, 0, "own", "user", "bug")  # r* = 0: the same rows
    passed, anchor_passed = criterion(primary), criterion(anchor)
    lo, hi = primary["ld"]["ci95"]
    if passed:
        label = "confirmed"
    elif r != 0 and anchor_passed:
        label = "rung-dependent"
    elif lo > 0:
        label = "LD-only"
    elif hi < 0:
        label = "reversed"
    else:
        label = "not confirmed"
    rep["primary"] = {**primary, "passed": passed, "label": label,
                      "registry": "passed" if label == "confirmed" else "failed"}
    rep["anchor_rung0"] = {**anchor, "passed": anchor_passed,
                           "same_rows_as_primary": r == 0}
    if passed and not anchor_passed:
        rep["note"] = NOTE

    # 4. secondaries
    sec = {f"{a}_minus_{b}": contrast_all(cells, r, a, b, "bug") for a, b in SECONDARIES}
    adj = holm({k: v["ld"]["p"] for k, v in sec.items()})
    for k, v in sec.items():
        ok = bool(adj[k] <= ALPHA and v["ld"]["est"] > 0 and both_p_positive(v))
        v.update(p_holm=adj[k], passed=ok, carries_claim=ok and label == "confirmed")
    rep["secondaries"] = sec

    # descriptive
    desc = {}
    for a, b in DESCRIPTIVES:
        d = {"correct": contrast_all(cells, r, a, b, "correct"),
             "bug_minus_correct": {
                 s: interval(difference(cells, r, a, b, "bug", s)
                             - difference(cells, r, a, b, "correct", s))
                 for s in SCALES}}
        if (a, b) == ("own", "system"):
            d["bug"] = contrast_all(cells, r, a, b, "bug")
        desc[f"{a}_minus_{b}"] = d
    rep["descriptive"] = desc
    rep["mass_answer"] = {
        f"{a}|{v}": {"median": float(np.median(g["mass_answer"])),
                     "min": float(np.min(g["mass_answer"]))}
        for (a, v), g in main.groupby(["arm", "version"])}
    return rep


def main(argv):
    if len(argv) != 3:
        print("usage: reimpl_analyzer.py RUN_DIR OUT_JSON", file=sys.stderr)
        return 1
    try:
        rep = analyze(argv[1])
    except (Unread, KeyError, ValueError) as exc:
        print(f"UNREAD: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(rep, indent=1, sort_keys=True, allow_nan=False)
    os.makedirs(os.path.dirname(os.path.abspath(argv[2])), exist_ok=True)
    with open(argv[2], "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(rep["status"], "|", rep.get("primary", {}).get("label", "-"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
