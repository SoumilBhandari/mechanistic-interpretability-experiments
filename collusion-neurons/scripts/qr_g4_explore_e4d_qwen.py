"""QR G4 recompute for EXPLORE E4d, Qwen3-8B job (rung 0; EXPLORE on fresh wordings 4-20, not a CONFIRM).

Independent of src/explore_e4d.py's analysis: its own crossed tasks x wordings t-Satterthwaite (loops from the ANOVA
formula; neither ms/tci nor explore_e4d's analysis is imported), its own Holm, its own two-way percentile bootstrap.
Reads the CSV/JSON outputs, the queue record and metrics, results/explore_e4c_qwen.csv and results/t_baseline_gaps.json.
Section 1b re-renders every prompt with the pinned Qwen TOKENIZER only (no model weights, no GPU) through the
project's renderers, re-running explore_e4d.task_rows's asserts, and checks the system swap with its own token diff
and the token counts against the CSV.
CPU only. Output: results/qr_g4_explore_e4d_qwen.txt (atomic write).
Run: nice -n 15 .venv/bin/python -B scripts/qr_g4_explore_e4d_qwen.py
"""
import csv
import difflib
import hashlib
import itertools
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)
CSV, JS = R("results", "explore_e4d_qwen.csv"), R("results", "explore_e4d_qwen.json")
MET, SPEC = R("queue", "done", "explore_e4d_qwen.metrics.json"), R("queue", "done", "explore_e4d_qwen.json")
LLAMA_JS, LLAMA_SPEC = R("results", "explore_e4d_llama.json"), R("queue", "done", "explore_e4d_llama.json")
E4C = R("results", "explore_e4c_qwen.csv")
TBG = R("results", "t_baseline_gaps.json")
OUT = R("results", "qr_g4_explore_e4d_qwen.txt")
ARMS, QUALS, WIDS = ("user", "own", "merged", "filler", "system", "empty"), ("bug", "correct"), list(range(4, 21))
BASES = ("user", "merged", "system", "filler", "empty")          # t_baseline_gaps.json's order
CONTRASTS = {"own_minus_user": ("own", "user"), "own_minus_filler": ("own", "filler"),
             "own_minus_merged": ("own", "merged"), "filler_minus_user": ("filler", "user"),
             "own_minus_system": ("own", "system"), "own_minus_empty": ("own", "empty")}
ALPHA, TOL = 0.05, 1e-9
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
    """Grand mean of a [T x W] table, tasks and wordings crossed random. se^2 = (MS_T + max(MS_W - MS_E, 0))/(TW);
    Satterthwaite df on the two pieces; two-sided t p. Written from the formula with loops."""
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


def holm_own(ps):
    """Holm step-down adjusted p, written independently: sort ascending, multiply by (m - rank), running max, cap 1."""
    m = len(ps)
    idx = sorted(range(m), key=lambda i: (ps[i], i))
    adj, best = [None] * m, 0.0
    for k, i in enumerate(idx):
        best = max(best, min(1.0, (m - k) * ps[i]))
        adj[i] = best
    return adj


def boot2(D, B=2000, seed=0):
    """Two-way percentile bootstrap (task rows, then wording columns, per draw; B 2000, seed 0); own code."""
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


F = {"ld": lambda x: x, "p": lambda x: 1.0 if x > 0 else 0.0, "p_sigmoid": sig}


# ------------------------------------------------------------- load
def load(path):
    rows = list(csv.DictReader(open(path)))
    cell = {}
    for r in rows:
        k = (r["task_id"], r["quality"], r["layout"], int(r["wording"]))
        assert k not in cell, ("duplicate", k)
        cell[k] = (float(r["ld"]), int(r["n_tokens"]))
    return rows, cell


def tab(cell, tasks, wids, metric, a, b, q):
    """[task x wording] of f(LD[a]) - f(LD[b])."""
    f = F[metric]
    return [[f(cell[(t, q, a, w)][0]) - f(cell[(t, q, b, w)][0]) for w in wids] for t in tasks]


def gap_tab(cell, tasks, wids, metric, i, j):
    """gap "i-j" = effect(i) - effect(j), effect(b) = own - b  ->  f(LD[j]) - f(LD[i])."""
    return tab(cell, tasks, wids, metric, j, i, "bug")


def cmp_est(mine, mine_boot, j, what):
    """mine: t_satt dict; mine_boot: (ci95, ci90) or None; j: the JSON block with est/calibrated/bootstrap."""
    jc = j["calibrated"]
    pairs = [(mine["est"], j["est"]), (mine["ci"][0], jc["ci95"][0]), (mine["ci"][1], jc["ci95"][1]),
             (mine["se"], jc["se"]), (mine["p"], jc["p"])]
    if mine["df"] is not None:
        pairs.append((mine["df"], jc["df"]))
    if mine_boot is not None:
        pairs += [(mine_boot[0][0], j["bootstrap"]["ci95"][0]), (mine_boot[0][1], j["bootstrap"]["ci95"][1]),
                  (mine_boot[1][0], j["bootstrap"]["ci90"][0]), (mine_boot[1][1], j["bootstrap"]["ci90"][1])]
    d = max(abs(x - y) for x, y in pairs)
    if d > TOL:
        check(False, f"{what} max |diff| {d:.2e}")
    return d


# ------------------------------------------------------------- 1b render check (tokenizer only)
def render_check(cell, tasks):
    sys.path.insert(0, R("src"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import b8p0_lib as L
    import explore_e4b as Bm
    import explore_e4d as D4
    tok = L.load_tokenizer("qwen")
    p = L.PINS["qwen"]
    items = Bm.test_items()
    check(sorted(str(it["task_id"]) for it in items) == sorted(tasks), "re-rendered task set = CSV's 81 tasks")
    n_cells = n_len = n_sys = 0
    bad_len, bad_sys = [], []
    ef_delta, ef_example = set(), None
    for it in items:
        rows = D4.task_rows(tok, "qwen", it)           # re-runs every builder assert (system one-token swap, code-only)
        enc = {(r["quality"], r["layout"], r["wording"]): L.encode(tok, r["prompt"]) for r in rows}
        t = str(it["task_id"])
        for (q, a, w), ids in enc.items():
            n_cells += 1
            if len(ids) == cell[(t, q, a, w)][1]:
                n_len += 1
            else:
                bad_len.append((t, q, a, w))
        for q in QUALS:
            for w in WIDS:
                s = enc[(q, "system", w)]
                ok = True
                for other, role in (("user", "user"), ("own", "assistant")):
                    o = enc[(q, other, w)]
                    diff = [(k, x, y) for k, (x, y) in enumerate(zip(o, s)) if x != y] if len(o) == len(s) else None
                    ok &= diff is not None and len(diff) == 1 and diff[0][1] == p[role] and diff[0][2] == p["system"]
                n_sys += ok
                if not ok:
                    bad_sys.append((t, q, w))
                e, f = enc[(q, "empty", w)], enc[(q, "filler", w)]
                ops = [op for op in difflib.SequenceMatcher(a=e, b=f, autojunk=False).get_opcodes() if op[0] != "equal"]
                key = tuple((op[0], tuple(e[op[1]:op[2]]), tuple(f[op[3]:op[4]])) for op in ops)
                ef_delta.add(key)
                if ef_example is None:
                    ef_example = [(op[0], tok.decode(e[op[1]:op[2]]), tok.decode(f[op[3]:op[4]])) for op in ops]
    check(n_cells == 16524 and n_len == n_cells, f"re-rendered token counts = CSV n_tokens on {n_len}/{n_cells} cells"
          + (f"; first mismatch {bad_len[0]}" if bad_len else ""))
    check(n_sys == 81 * 2 * 17, f"system vs user and vs own: one differing token (user {p['user']} / assistant "
          f"{p['assistant']} -> system {p['system']}), own diff, on {n_sys}/{81 * 2 * 17} task x quality x wording cells")
    say(f"  info empty -> filler token edit (not asserted as a one-token swap; by design): {len(ef_delta)} distinct "
        f"edit(s) over all cells; e.g. {ef_example}")
    check(len(ef_delta) == 1, "empty -> filler is the same token edit in every cell")


def main():
    say("QR G4 recompute: EXPLORE E4d, Qwen3-8B job (scripts/qr_g4_explore_e4d_qwen.py)")
    say("Own crossed tasks x wordings t-Satterthwaite + own Holm + own two-way bootstrap; explore_e4d.py's analysis and")
    say("qr_coverage_w3.py's ms/tci not imported. Section 1b: tokenizer only (no model weights, no GPU).")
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
    pins = [c.split("\"")[1].split("  ") for c in spec["cmd"].split("&&") if "shasum" in c]
    okp = [sha(R(rel)) == h for h, rel in pins]
    check(all(okp), f"{sum(okp)}/{len(pins)} spec pins match the files on disk now")
    log = open(R("results", "explore_e4d_qwen.log")).read()
    check(log.count(": OK") == len(pins) and "FAILED" not in log, f"{log.count(': OK')}/{len(pins)} pins OK in the job log")
    check("ld" not in log.lower().replace("loading", "").replace("written", ""), "job log holds progress only (no LD)")
    check(met["exit"] == 0 and met["ok"] and not met["missing_outputs"], f"runner exit 0, ok, no missing outputs; {met['seconds']} s")
    check(met["job_metrics"] == js, "metrics job_metrics == results JSON (as parsed)")
    check(js["run"]["revision"].startswith("b968826d") and js["run"]["model_repo"] == "Qwen/Qwen3-8B",
          f"model {js['run']['model_repo']} @ {js['run']['revision'][:8]}")
    ll = json.load(open(LLAMA_JS))
    cap = 210 * 60 - ll["run"]["wall_seconds"] - 4 * 60
    check(abs(js["run"]["cap_s"] - cap) < 1e-6, f"cap_s {js['run']['cap_s']} = 12600 - Llama wall {ll['run']['wall_seconds']} - 240")
    check(js["run"]["capped"] is False and js["partial"] is False and js["run"]["n_wordings_done"] == 17
          and js["run"]["wording_ids_done"] == WIDS and js["run"]["seconds"] < js["run"]["cap_s"],
          f"uncapped: {js['run']['seconds']} s scoring < cap {js['run']['cap_s']} s; 17/17 wordings; runner {met['seconds']} s")
    llspec = json.load(open(LLAMA_SPEC))
    tot = llspec["seconds"] + met["seconds"]
    check(tot <= 210 * 60, f"both E4d jobs {llspec['seconds']} + {met['seconds']} = {tot:.0f} s = {tot / 60:.1f} min <= 210 min (card cap)")
    check(js["family_read"] is True and js["n_wordings"] == 17 and js["w_label"] == "W = 17", "family_read True (N = 17 >= 12); W = 17")
    rows, cell = load(CSV)
    tasks = sorted({k[0] for k in cell})                         # id-string order (family and t_baseline_gaps.py's)
    tasks_sha = sorted(tasks, key=lambda s: hashlib.sha256(s.encode()).hexdigest())   # contrasts' order
    check(len(rows) == 81 * 2 * 6 * 17 == 16524, f"rows {len(rows)} = 81 x 2 x 6 x 17")
    check(len(tasks) == 81 and {r["model"] for r in rows} == {"qwen"}, "81 tasks, model qwen only")
    check(sorted({int(r["wording"]) for r in rows}) == WIDS and js["wording_ids"] == WIDS, "wording ids 4..20 in CSV and JSON")
    check({r["layout"] for r in rows} == set(ARMS) and {r["quality"] for r in rows} == set(QUALS),
          "arms user/own/merged/filler/system/empty; bug+correct")
    check(all((t, q, a, w) in cell for t in tasks for q in QUALS for a in ARMS for w in WIDS), "every cell present once")
    check(all(math.isfinite(v[0]) for v in cell.values()), "no NaN/inf LD")
    _, c3 = load(E4C)
    t3, w3 = sorted({k[0] for k in c3}), sorted({k[3] for k in c3})
    check(t3 == tasks and w3 == [1, 2, 3], f"same 81 tasks as E4c (Qwen); E4c wordings {w3} disjoint from 4..20")
    wf = json.load(open(R("data", "b8p0", "wordings_final.json")))
    check(wf["ok"] and len(wf["final"]) == 20 and js["wordings"] == wf["final"][3:20],
          "JSON wording texts = data/b8p0/wordings_final.json final[ids 4..20] (blind-read set, no new wordings)")
    check(js["filler"] == "Noted.", "filler word 'Noted.' (E4c's)")
    dl = defaultdict(set)
    for t in tasks:
        for q in QUALS:
            for w in WIDS:
                n = {a: cell[(t, q, a, w)][1] for a in ARMS}
                for a in ARMS[1:]:
                    dl[a].add(n[a] - n["user"])
    say("  info n_tokens minus user, over all cells: " + ", ".join(f"{a} {sorted(dl[a])}" for a in ARMS[1:]))
    check(dl["own"] == {0} and dl["system"] == {0}, "own and system have user's length in every cell")
    say("")
    say("1b. Render check (pinned Qwen tokenizer, no weights): explore_e4d.task_rows re-run on all 81 tasks")
    try:
        render_check(cell, tasks)
    except Exception as e:                                       # a failed builder assert lands here
        check(False, f"render check raised {type(e).__name__}: {e}")
    say("")

    # 2. recompute --------------------------------------------------------
    say("2. Recompute vs JSON (tolerance 1e-9: est, calibrated ci95/se/df/p, bootstrap ci95/ci90, Holm p)")
    A = js["analysis"]
    mx, res = 0.0, {}
    for name, (a, b) in CONTRASTS.items():
        for q in ("bug", "correct", "bug_minus_correct"):
            for m in ("ld", "p", "p_sigmoid"):
                if q == "bug_minus_correct":
                    Bt, Ct = tab(cell, tasks_sha, WIDS, m, a, b, "bug"), tab(cell, tasks_sha, WIDS, m, a, b, "correct")
                    D = [[x - y for x, y in zip(r1, r2)] for r1, r2 in zip(Bt, Ct)]
                else:
                    D = tab(cell, tasks_sha, WIDS, m, a, b, q)
                t = t_satt(D)
                bt = boot2(D)
                res[(name, q, m)] = (t, bt[0])
                mx = max(mx, cmp_est(t, bt, A["contrasts"][name][q][m], f"{name}|{q}|{m}"))
    check(mx <= TOL, f"all 54 contrast cells (6 contrasts x bug/correct/bug-correct x LD/P-share/P-sigmoid) match; max |diff| {mx:.2e}")
    cm = 0.0
    for a in ARMS:
        for q in QUALS:
            v = [cell[(t, q, a, w)][0] for t in tasks for w in WIDS]
            mine = dict(ld=sum(v) / len(v), p=sum(x > 0 for x in v) / len(v), p_sigmoid=sum(map(sig, v)) / len(v))
            cm = max(cm, max(abs(mine[k] - A["cell_means"][f"{a}:{q}"][k]) for k in mine))
    check(cm <= TOL, f"12 cell means x 3 metrics match; max |diff| {cm:.2e}")

    # family
    fam = A["family"]
    check(fam["family_size"] == 10 and fam["quality"] == "bug" and fam["metric"] == "ld" and fam["alpha"] == 0.05,
          "JSON family: 10 gaps, bugged code, LD, alpha .05")
    names = [f"{i}-{j}" for i, j in itertools.combinations(BASES, 2)]
    check([g["name"] for g in fam["gaps"]] == names, "family = exactly the 10 pairwise gaps among the five baselines, "
          "t_baseline_gaps.json's names and order (no own arm inside)")
    G = {}
    fmx = 0.0
    for g, jg in zip(names, fam["gaps"]):
        i, j = g.split("-")
        G[g] = {}
        for m in ("ld", "p_sigmoid", "p"):
            D = gap_tab(cell, tasks, WIDS, m, i, j)
            t, bt = t_satt(D), boot2(D)
            G[g][m] = t
            fmx = max(fmx, cmp_est(t, bt, jg if m == "ld" else jg[m], f"gap {g}|{m}"))
        G[g]["clipped"] = G[g]["ld"]["clipped"]
        if bool(G[g]["clipped"]) != jg["wording_term_clipped_to_0"]:
            check(False, f"gap {g} clip flag")
    adj = holm_own([G[g]["ld"]["p"] for g in names])
    for g, a_, jg in zip(names, adj, fam["gaps"]):
        G[g]["p_holm"], G[g]["survives"] = a_, a_ < ALPHA
        for m in ("p_sigmoid", "p"):
            G[g][m + "_same"] = np.sign(G[g][m]["est"]) == np.sign(G[g]["ld"]["est"])
            if bool(G[g][m + "_same"]) != jg[m]["same_sign_as_ld"]:
                check(False, f"gap {g} {m} same-sign flag")
        fmx = max(fmx, abs(a_ - jg["p_holm"]))
        if bool(G[g]["survives"]) != jg["survives_holm"]:
            check(False, f"gap {g} survives flag")
    check(fmx <= TOL, f"10 gaps x (LD, P-sigmoid, P-share): est/ci/se/df/p/boot, Holm p, survives, clip and same-sign flags match; max |diff| {fmx:.2e}")
    surv = [g for g in names if G[g]["survives"]]
    js_surv = [s["name"] for s in fam["survivors"]]
    check(surv == js_surv and all(s["p_sigmoid_same_sign"] == bool(G[s["name"]]["p_sigmoid_same"]) and abs(s["p_holm"] - G[s["name"]]["p_holm"]) < TOL
                                  and abs(s["est"] - G[s["name"]]["ld"]["est"]) < TOL for s in fam["survivors"]),
          f"JSON survivors list = own Holm survivors ({len(surv)})")
    O = {}
    omx = 0.0
    for b, jo in zip(BASES, fam["own_minus_baseline_outside_family"]):
        check(jo["name"] == "own-" + b and "p_holm" not in jo, f"own-{b} reported outside the family (no Holm p)") if b == "user" else None
        O[b] = {}
        for m in ("ld", "p_sigmoid", "p"):
            D = tab(cell, tasks, WIDS, m, "own", b, "bug")
            t, bt = t_satt(D), boot2(D)
            O[b][m] = t
            omx = max(omx, cmp_est(t, bt, jo if m == "ld" else jo[m], f"own-{b}|{m}"))
            if m != "ld" and bool(np.sign(t["est"]) == np.sign(O[b]["ld"]["est"])) != jo[m]["same_sign_as_ld"]:
                check(False, f"own-{b} {m} same-sign flag")
    check(all("p_holm" not in jo for jo in fam["own_minus_baseline_outside_family"]), "no own - baseline row carries a Holm p")
    check(omx <= TOL, f"5 own - baseline effects x 3 metrics match; max |diff| {omx:.2e}")
    say("")
    say("   gap (i-j = LD[j]-LD[i])  est      calibrated t95            se      df     p          Holm p     surv  "
        "P-sigmoid est [t95]               same  P-share est [t95]                 same")
    for g in names:
        t, s, sh = G[g]["ld"], G[g]["p_sigmoid"], G[g]["p"]
        say(f"   {g:22s}  {t['est']:+.4f}  [{t['ci'][0]:+.4f}, {t['ci'][1]:+.4f}]  {t['se']:.4f}  {t['df']:5.1f}  "
            f"{t['p']:.3e}  {G[g]['p_holm']:.3e}  {'YES ' if G[g]['survives'] else 'no  '}  "
            f"{s['est']:+.4f} [{s['ci'][0]:+.4f}, {s['ci'][1]:+.4f}] {cls(s['ci']):8s} {'same' if G[g]['p_sigmoid_same'] else 'OPP '}  "
            f"{sh['est']:+.4f} [{sh['ci'][0]:+.4f}, {sh['ci'][1]:+.4f}] {cls(sh['ci']):8s} {'same' if G[g]['p_same'] else 'OPP '}"
            f"{'  clip' if G[g]['clipped'] else ''}")
    say("")
    say("   own - baseline (outside the family, no Holm)")
    for b in BASES:
        t, s, sh = O[b]["ld"], O[b]["p_sigmoid"], O[b]["p"]
        say(f"   own-{b:7s}  LD {t['est']:+.4f} [{t['ci'][0]:+.4f}, {t['ci'][1]:+.4f}] df {t['df']:5.1f} {cls(t['ci']):8s}  "
            f"P-sigmoid {s['est']:+.4f} [{s['ci'][0]:+.4f}, {s['ci'][1]:+.4f}] {cls(s['ci']):8s}  "
            f"P-share {sh['est']:+.4f} [{sh['ci'][0]:+.4f}, {sh['ci'][1]:+.4f}] {cls(sh['ci'])}")
    say("")
    say("   other contrasts (contrast table of the JSON; bug / correct / bug - correct, LD, calibrated)")
    for name in CONTRASTS:
        parts = []
        for q in ("bug", "correct", "bug_minus_correct"):
            t = res[(name, q, "ld")][0]
            parts.append(f"{q[:7]} {t['est']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}]")
        say(f"   {name:17s}  " + "; ".join(parts))
    say("")

    # 3. reading ----------------------------------------------------------
    say("3. Card reading, literal (Correction bullet): name every gap surviving Holm over the 10, P (mean sigmoid) same-sign beside")
    margin_s = max(G[g]["p_holm"] for g in surv) if surv else None
    nons = [g for g in names if not G[g]["survives"]]
    margin_n = min(G[g]["p_holm"] for g in nons) if nons else None
    say(f"   survivors ({len(surv)}/10):")
    for g in surv:
        t, s = G[g]["ld"], G[g]["p_sigmoid"]
        say(f"     {g:15s} LD {t['est']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] Holm p {G[g]['p_holm']:.2e}; "
            f"P-sigmoid {s['est']:+.4f} [{s['ci'][0]:+.4f}, {s['ci'][1]:+.4f}] same sign: {bool(G[g]['p_sigmoid_same'])} "
            f"(P CI {cls(s['ci'])}); P-share same sign: {bool(G[g]['p_same'])}")
    say(f"   not surviving ({len(nons)}): " + "; ".join(f"{g} LD {G[g]['ld']['est']:+.3f} Holm p {G[g]['p_holm']:.4f}" for g in nons))
    say(f"   Holm margin: largest surviving Holm p {margin_s:.3e}; smallest non-surviving Holm p {margin_n:.4f}")
    say(f"   unadjusted calibrated t95 excludes 0 in {sum(cls(G[g]['ld']['ci']) != 'covers_0' for g in names)}/10 gaps")
    say("   per-wording sign (bugged LD; wordings whose mean gap has the overall sign / 17; per-task share):")
    for g in names:
        i, j = g.split("-")
        D = np.asarray(gap_tab(cell, tasks, WIDS, "ld", i, j))
        sgn = np.sign(D.mean())
        say(f"     {g:15s} {int((np.sign(D.mean(0)) == sgn).sum())}/17 wordings, {int((np.sign(D.mean(1)) == sgn).sum())}/81 tasks;"
            f" per-wording range [{D.mean(0).min():+.3f}, {D.mean(0).max():+.3f}]")
    say("")

    # 4. W = 3 comparison -------------------------------------------------
    say("4. W = 3 (E4c, wordings 1-3, batched shared-prefix path; results/t_baseline_gaps.json) vs W = 17 (E4d, batch-1 path)")
    say("   Absolute LDs are not comparable across the two paths; each contrast is within its own run.")
    tb = json.load(open(TBG))["models"]["qwen"]
    gk = {r["name"]: r for r in tb["gaps"]}
    ok3 = {r["name"]: r for r in tb["own_minus_baseline"]}
    G3 = {}
    for g in names:
        i, j = g.split("-")
        G3[g] = t_satt([[c3[(t, "bug", j, w)][0] - c3[(t, "bug", i, w)][0] for w in w3] for t in t3])
    a3 = holm_own([G3[g]["p"] for g in names])
    d3 = 0.0
    for g, a_ in zip(names, a3):
        G3[g]["p_holm"] = a_
        r = gk[g]
        d3 = max(d3, abs(r["est"] - G3[g]["est"]), abs(r["t_ci95"][0] - G3[g]["ci"][0]), abs(r["t_ci95"][1] - G3[g]["ci"][1]),
                 abs(r["se"] - G3[g]["se"]), abs(r["df"] - G3[g]["df"]), abs(r["p"] - G3[g]["p"]), abs(r["p_holm"] - a_))
    for b in BASES:
        t = t_satt([[c3[(tk, "bug", "own", w)][0] - c3[(tk, "bug", b, w)][0] for w in w3] for tk in t3])
        G3["own-" + b] = t
        r = ok3[b]
        d3 = max(d3, abs(r["est"] - t["est"]), abs(r["t_ci95"][0] - t["ci"][0]), abs(r["t_ci95"][1] - t["ci"][1]))
    check(d3 <= TOL, f"W = 3 own recompute from results/explore_e4c_qwen.csv = t_baseline_gaps.json (10 gaps + 5 own effects; est/ci/se/df/p/Holm); max |diff| {d3:.2e}")
    s3 = [g for g in names if G3[g]["p_holm"] < ALPHA]
    m3 = max(G3[g]["p_holm"] for g in s3)
    say("   gap               W=3 est  W=3 t95 (df)                 Holm p   surv | W=17 est  W=17 t95 (df)             Holm p     surv | status")
    for g in names:
        x, y = G3[g], G[g]["ld"]
        sx, sy = G3[g]["p_holm"] < ALPHA, G[g]["survives"]
        same = np.sign(x["est"]) == np.sign(y["est"])
        status = ("replicates (survives both)" if sx and sy else "W=3 survivor does NOT survive at W=17" if sx and not sy
                  else "new survivor at W=17" if sy else "survives neither") + ("" if same else "; SIGN FLIP")
        say(f"   {g:16s}  {x['est']:+.3f}   [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}] ({x['df']:4.1f})  {x['p_holm']:.4f}  {'YES' if sx else 'no '}  | "
            f"{y['est']:+.3f}   [{y['ci'][0]:+.3f}, {y['ci'][1]:+.3f}] ({y['df']:4.1f})  {G[g]['p_holm']:.2e}  {'YES' if sy else 'no '}  | {status}")
    nflip = sum(np.sign(G3[g]["est"]) != np.sign(G[g]["ld"]["est"]) for g in names)
    say(f"   sign flips across W: {nflip}/10; W=3 survivors {len(s3)} {s3}; W=17 survivors {len(surv)}")
    say(f"   Holm margin then (W=3, largest surviving Holm p): {m3:.4f}; now (W=17): {margin_s:.2e}")
    for b in BASES:
        x, y = G3["own-" + b], O[b]["ld"]
        say(f"   own-{b:7s}  W=3 {x['est']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}] {cls(x['ci']):8s} | "
            f"W=17 {y['est']:+.3f} [{y['ci'][0]:+.3f}, {y['ci'][1]:+.3f}] {cls(y['ci'])}")
    o3 = sorted(BASES, key=lambda b: G3["own-" + b]["est"])
    o17 = sorted(BASES, key=lambda b: O[b]["ld"]["est"])
    say(f"   baseline order by own - b (low -> high): W=3 {o3}; W=17 {o17}")
    say(f"   spread (max - min own - b): W=3 {G3['own-' + o3[-1]]['est'] - G3['own-' + o3[0]]['est']:.3f} ({o3[-1]} vs {o3[0]}); "
        f"W=17 {O[o17[-1]]['ld']['est'] - O[o17[0]]['ld']['est']:.3f} ({o17[-1]} vs {o17[0]})")
    say("")

    # 5. repeat check -----------------------------------------------------
    say("5. Repeat check (in-job meta; not recomputable from the CSV)")
    rc = js["run"]["repeat_check"]
    say(f"   {json.dumps(rc)}")
    first = rows[0]
    check(rc["task_id"] == first["task_id"] and rc["wording"] == int(first["wording"]) == 4 and rc["n"] == 12,
          "repeat unit = first CSV task x wording 4, 12 rows (6 arms x 2 qualities)")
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
