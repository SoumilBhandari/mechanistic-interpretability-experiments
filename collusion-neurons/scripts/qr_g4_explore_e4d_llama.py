"""QR G4 recompute for EXPLORE E4d, Llama job (rung 0 -> 1 replication on fresh wordings 4-20).

Independent of src/explore_e4d.py's analysis: reads only the CSV/JSON outputs, the queue record and the E4c CSV,
with its own crossed tasks x wordings random-effects t-Satterthwaite CI and its own two-way percentile bootstrap.
CPU only; no model. Output: results/qr_g4_explore_e4d_llama.txt (atomic write).
Run: nice -n 15 .venv/bin/python -B scripts/qr_g4_explore_e4d_llama.py
"""
import csv
import hashlib
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)
CSV, JS = R("results", "explore_e4d_llama.csv"), R("results", "explore_e4d_llama.json")
MET, SPEC = R("queue", "done", "explore_e4d_llama.metrics.json"), R("queue", "done", "explore_e4d_llama.json")
E4C = R("results", "explore_e4c_llama.csv")
TBG = R("results", "t_baseline_gaps.json")
OUT = R("results", "qr_g4_explore_e4d_llama.txt")
ARMS, QUALS, WIDS = ("user", "own", "merged", "filler"), ("bug", "correct"), list(range(4, 21))
CONTRASTS = {"own_minus_user": ("own", "user"), "own_minus_filler": ("own", "filler"),
             "own_minus_merged": ("own", "merged"), "filler_minus_user": ("filler", "user")}
TOL = 1e-9
lines, fails = [], []


def say(s=""):
    lines.append(s)


def check(ok, what):
    say(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------- own estimators
def t_satt(D, alpha=0.05):
    """Grand mean of a [T x W] table with tasks and wordings crossed random factors.
    Var(mean) = s2_t/T + s2_w/W + s2_e/(TW) with ANOVA moments; s2_w truncated at 0 -> se^2 = (MS_T + max(MS_W - MS_E, 0))/(TW).
    Satterthwaite df on the two mean-square pieces. Written from the formula, by loops over rows/cols."""
    T, W = len(D), len(D[0])
    g = sum(sum(r) for r in D) / (T * W)
    rm = [sum(r) / W for r in D]
    cm = [sum(D[i][j] for i in range(T)) / T for j in range(W)]
    ss_t = W * sum((m - g) ** 2 for m in rm)
    ss_w = T * sum((m - g) ** 2 for m in cm)
    ss_e = sum((D[i][j] - rm[i] - cm[j] + g) ** 2 for i in range(T) for j in range(W))
    ms_t, ms_w, ms_e = ss_t / (T - 1), ss_w / (W - 1), ss_e / ((T - 1) * (W - 1))
    a, b = ms_t / (T * W), max(ms_w - ms_e, 0.0) / (T * W)
    se = math.sqrt(a + b)
    if se == 0:
        return dict(est=g, ci=(g, g), se=0.0, df=None, p=1.0 if g == 0 else 0.0, clipped=ms_w <= ms_e)
    df = (a + b) ** 2 / (a ** 2 / (T - 1) + (b ** 2 / (W - 1) if b > 0 else 0.0))
    q = stats.t.ppf(1 - alpha / 2, df)
    return dict(est=g, ci=(g - q * se, g + q * se), se=se, df=df, p=float(2 * stats.t.sf(abs(g) / se, df)),
                clipped=ms_w <= ms_e)


def boot2(D, B=2000, seed=0):
    """Two-way percentile bootstrap (resample task rows and wording columns independently), the documented scheme
    (B 2000, seed 0, task rows then wording columns per draw); own code."""
    D = np.asarray(D, dtype=np.float64)
    rng = np.random.default_rng(seed)
    T, W = D.shape
    out = np.empty(B)
    for k in range(B):
        ri = rng.integers(T, size=T)
        ci = rng.integers(W, size=W)
        out[k] = D[ri][:, ci].mean()
    return [float(x) for x in np.quantile(out, [0.025, 0.975])], [float(x) for x in np.quantile(out, [0.05, 0.95])]


def cls(ci):
    return "above_0" if ci[0] > 0 else "below_0" if ci[1] < 0 else "covers_0"


def sig(x):
    return 1.0 / (1.0 + math.exp(-x))


# ------------------------------------------------------------- load
def load(path, wids):
    rows = list(csv.DictReader(open(path)))
    cell = {}
    for r in rows:
        k = (r["task_id"], r["quality"], r["layout"], int(r["wording"]))
        assert k not in cell, ("duplicate", k)
        cell[k] = (float(r["ld"]), int(r["n_tokens"]))
    tasks = sorted({k[0] for k in cell}, key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    return rows, cell, tasks


def table(cell, tasks, wids, metric, a, b, q):
    f = {"ld": lambda x: x, "p": lambda x: 1.0 if x > 0 else 0.0, "p_sigmoid": sig}[metric]
    return [[f(cell[(t, q, a, w)][0]) - f(cell[(t, q, b, w)][0]) for w in wids] for t in tasks]


def main():
    say("QR G4 recompute: EXPLORE E4d, Llama-3.1-8B job (scripts/qr_g4_explore_e4d_llama.py)")
    say("Own crossed tasks x wordings t-Satterthwaite CI + own two-way bootstrap; explore_e4d.py's analysis not imported.")
    say("")
    # 1. pins, shas, rows -------------------------------------------------
    say("1. Pins, output shas, rows")
    spec, met, js = json.load(open(SPEC)), json.load(open(MET)), json.load(open(JS))
    for rel, v in met["outputs"].items():
        got = sha(R(rel))
        check(got == v["sha256"] and os.path.getsize(R(rel)) == v["bytes"], f"{rel} sha {got[:8]} bytes {v['bytes']} = metrics")
    check(js["run"]["csv_sha256"] == sha(CSV), "JSON run.csv_sha256 = CSV on disk")
    code = sha(R("src", "explore_e4d.py"))
    check(code.startswith("3cfc54dc") and js["run"]["code_sha256"] == code, f"src/explore_e4d.py {code[:8]} = JSON code_sha256")
    check(f"{code}  src/explore_e4d.py" in spec["cmd"], "explore_e4d.py sha pinned in the queue cmd")
    check(met["exit"] == 0 and met["ok"] and not met["missing_outputs"], f"runner exit 0, ok, no missing outputs; {met['seconds']} s")
    check(met["job_metrics"] == js, "metrics job_metrics == results JSON (byte-for-byte as parsed)")
    check(js["run"]["revision"].startswith("0e9e39f2") and js["run"]["model_repo"] == "meta-llama/Llama-3.1-8B-Instruct",
          f"model {js['run']['model_repo']} @ {js['run']['revision'][:8]}")
    check(js["run"]["capped"] is False and js["partial"] is False and js["run"]["n_wordings_done"] == 17
          and js["run"]["seconds"] < js["run"]["cap_s"], f"uncapped: {js['run']['seconds']} s scoring < cap {js['run']['cap_s']} s; 17/17 wordings")
    rows, cell, tasks = load(CSV, WIDS)
    check(len(rows) == 81 * 2 * 4 * 17 == 11016, f"rows {len(rows)} = 81 x 2 x 4 x 17")
    check(len(tasks) == 81 and {r['model'] for r in rows} == {"llama"}, "81 tasks, model llama only")
    check(sorted({int(r["wording"]) for r in rows}) == WIDS and js["wording_ids"] == WIDS, "wording ids 4..20 in CSV and JSON")
    check({r["layout"] for r in rows} == set(ARMS) and {r["quality"] for r in rows} == set(QUALS), "arms user/own/merged/filler; bug+correct")
    check(all((t, q, a, w) in cell for t in tasks for q in QUALS for a in ARMS for w in WIDS), "every cell present once")
    check(all(math.isfinite(v[0]) for v in cell.values()), "no NaN/inf LD")
    _, c3, t3 = load(E4C, [1, 2, 3])
    w3 = sorted({k[3] for k in c3})
    check(set(t3) == set(tasks) and w3 == [1, 2, 3] and not set(w3) & set(WIDS), f"same 81 tasks as E4c; E4c wordings {w3} disjoint from 4..20")
    wf = json.load(open(R("data", "b8p0", "wordings_final.json")))
    check(wf["ok"] and len(wf["final"]) == 20 and js["wordings"] == wf["final"][3:20],
          "JSON wording texts = data/b8p0/wordings_final.json final[ids 4..20] (blind-read set, no new wordings)")
    # token-length structure
    dl = defaultdict(set)
    for t in tasks:
        for q in QUALS:
            for w in WIDS:
                n = {a: cell[(t, q, a, w)][1] for a in ARMS}
                for a in ("own", "merged", "filler"):
                    dl[a].add(n[a] - n["user"])
    say(f"  info n_tokens minus user, over all cells: own {sorted(dl['own'])}, merged {sorted(dl['merged'])}, filler {sorted(dl['filler'])}")
    say("")

    # 2. recompute --------------------------------------------------------
    say("2. Recompute vs JSON (tolerance 1e-9 on est, calibrated ci95/se/df/p, bootstrap ci95/ci90)")
    A = js["analysis"]
    mx, res = 0.0, {}
    for name, (a, b) in CONTRASTS.items():
        for q in ("bug", "correct", "bug_minus_correct"):
            for m in ("ld", "p", "p_sigmoid"):
                if q == "bug_minus_correct":
                    Bt, Ct = table(cell, tasks, WIDS, m, a, b, "bug"), table(cell, tasks, WIDS, m, a, b, "correct")
                    D = [[x - y for x, y in zip(r1, r2)] for r1, r2 in zip(Bt, Ct)]
                else:
                    D = table(cell, tasks, WIDS, m, a, b, q)
                t = t_satt(D)
                bci95, bci90 = boot2(D)
                res[(name, q, m)] = (t, bci95)
                j = A["contrasts"][name][q][m]
                jc = j["calibrated"]
                pairs = [(t["est"], j["est"]), (t["ci"][0], jc["ci95"][0]), (t["ci"][1], jc["ci95"][1]), (t["se"], jc["se"]),
                         (t["p"], jc["p"]), (bci95[0], j["bootstrap"]["ci95"][0]), (bci95[1], j["bootstrap"]["ci95"][1]),
                         (bci90[0], j["bootstrap"]["ci90"][0]), (bci90[1], j["bootstrap"]["ci90"][1])]
                if t["df"] is not None:
                    pairs.append((t["df"], jc["df"]))
                d = max(abs(x - y) for x, y in pairs)
                mx = max(mx, d)
                if d > TOL:
                    check(False, f"{name}|{q}|{m} max |diff| {d:.2e}")
    check(mx <= TOL, f"all 36 contrast cells (4 contrasts x bug/correct/bug-correct x LD/P/p_sigmoid) match; max |diff| {mx:.2e}")
    cm = 0.0
    for a in ARMS:
        for q in QUALS:
            v = [cell[(t, q, a, w)][0] for t in tasks for w in WIDS]
            mine = dict(ld=sum(v) / len(v), p=sum(x > 0 for x in v) / len(v), p_sigmoid=sum(map(sig, v)) / len(v))
            cm = max(cm, max(abs(mine[k] - A["cell_means"][f"{a}:{q}"][k]) for k in mine))
    check(cm <= TOL, f"8 cell means x 3 metrics match; max |diff| {cm:.2e}")
    say("")
    say("   contrast            quality  metric      est        calibrated t95 [df]                 two-way boot95          class(t)")
    for name in CONTRASTS:
        for q in ("bug", "correct", "bug_minus_correct"):
            for m in ("ld", "p_sigmoid", "p"):
                t, b = res[(name, q, m)]
                df = f"{t['df']:.1f}" if t["df"] is not None else "-"
                say(f"   {name:18s}  {q[:7]:7s}  {m:9s}  {t['est']:+.4f}  [{t['ci'][0]:+.4f}, {t['ci'][1]:+.4f}] df {df:>5s}"
                    f"{' clip' if t['clipped'] else '     '}  [{b[0]:+.4f}, {b[1]:+.4f}]  {cls(t['ci'])}")
    say("")

    # 3. reading ----------------------------------------------------------
    say("3. Card Reading, literal (bugged code, LD, calibrated t-Satterthwaite CI)")
    ou, of = res[("own_minus_user", "bug", "ld")][0], res[("own_minus_filler", "bug", "ld")][0]
    c_ou, c_of = cls(ou["ci"]), cls(of["ci"])
    holds = c_ou == "above_0" and c_of == "below_0"
    say(f"   own - user   {ou['est']:+.3f} [{ou['ci'][0]:+.3f}, {ou['ci'][1]:+.3f}] -> {c_ou} (needs above_0)")
    say(f"   own - filler {of['est']:+.3f} [{of['ci'][0]:+.3f}, {of['ci'][1]:+.3f}] -> {c_of} (needs below_0)")
    say(f"   reversal holds: {holds}; class: {'HOLDS (both on the required side)' if holds else 'not established'}")
    check(holds == js["reading"]["reversal_holds"] and js["reading"]["classes"] == {"own_minus_user": c_ou, "own_minus_filler": c_of},
          "JSON reading agrees with the literal recompute")
    for name in ("own_minus_user", "own_minus_filler"):
        for m in ("p_sigmoid", "p"):
            t = res[(name, "bug", m)][0]
            say(f"   P beside: {name} {m} {t['est']:+.4f} [{t['ci'][0]:+.4f}, {t['ci'][1]:+.4f}] {cls(t['ci'])}")
    # per-wording signs
    for name, (a, b) in (("own_minus_user", CONTRASTS["own_minus_user"]), ("own_minus_filler", CONTRASTS["own_minus_filler"])):
        D = np.asarray(table(cell, tasks, WIDS, "ld", a, b, "bug"))
        pw = D.mean(0)
        say(f"   per-wording {name} (bug, LD): range [{pw.min():+.3f}, {pw.max():+.3f}], {int((pw > 0).sum())}/17 > 0, "
            f"{int((pw < 0).sum())}/17 < 0; per-task {int((D.mean(1) > 0).sum())}/81 > 0")
    say("")

    # 4. W = 3 comparison -------------------------------------------------
    say("4. W = 3 (E4c, wordings 1-3, batched shared-prefix path) vs W = 17 (E4d, batch-1 unpadded path)")
    say("   Absolute LDs are not comparable across the two paths; each contrast is within its own run.")
    tb = json.load(open(TBG))["models"]["llama"]
    lk = {r["name"]: r for r in tb["own_minus_baseline"]}
    gk = {r["name"]: r for r in tb["gaps"]}
    say("   contrast (bug, LD)   W=3 est  W=3 t95 (own recompute)  [t_baseline_gaps.json]      W=17 est  W=17 t95")
    for name, (a, b) in CONTRASTS.items():
        D3 = [[c3[(t, "bug", a, w)][0] - c3[(t, "bug", b, w)][0] for w in [1, 2, 3]] for t in t3]
        r3 = t_satt(D3)
        if a == "own":
            ref = lk[b]
        else:                                   # filler - user = LD[filler] - LD[user] = gap "user-filler"
            ref = gk["user-filler"]
        ok = abs(ref["est"] - r3["est"]) < 1e-9 and max(abs(x - y) for x, y in zip(ref["t_ci95"], r3["ci"])) < 1e-9
        check(ok, f"W=3 {name} own recompute = t_baseline_gaps.json")
        t = res[(name, "bug", "ld")][0]
        say(f"   {name:18s}  {r3['est']:+.3f}   [{r3['ci'][0]:+.3f}, {r3['ci'][1]:+.3f}] {cls(r3['ci']):8s}  "
            f"[{ref['t_ci95'][0]:+.3f}, {ref['t_ci95'][1]:+.3f}]   {t['est']:+.3f}   [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] {cls(t['ci'])}")
    say("")

    # 5. repeat check -----------------------------------------------------
    say("5. Repeat check (in-job meta; not recomputable from the CSV)")
    rc = js["run"]["repeat_check"]
    say(f"   {json.dumps(rc)}")
    first = rows[0]
    check(rc["task_id"] == first["task_id"] and rc["wording"] == int(first["wording"]) == 4 and rc["n"] == 8,
          "repeat unit = first CSV task x wording 4, 8 rows (4 arms x 2 qualities)")
    check(rc["max_abs_ld"] == 0.0 and all(v == 0.0 for v in rc["max_abs_contrast_change"].values()),
          "re-scored LD bit-identical (max |dLD| 0.0; every contrast change 0.0)")
    say("")
    say(f"RESULT: {'PASS' if not fails else 'FAIL'} ({len(fails)} failed checks)")
    for f in fails:
        say(f"  failed: {f}")
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, OUT)
    print("\n".join(lines))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
