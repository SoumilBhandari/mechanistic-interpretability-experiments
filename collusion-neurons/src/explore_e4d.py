"""EXPLORE card E4d (EXPLORE_CARDS.md, with its pre-data addition and Qwen family bullet). Rung 0, no prereg.
EXPLORE on fresh wordings (rung 0 -> 1 replication), not a CONFIRM.

  score --model llama|qwen     RUNS A MODEL (runner job only) -> results/explore_e4d_<model>.csv, then .json
  analyze --model llama|qwen [--wall-seconds S]
                               CPU: rebuilds the .json from the CSV if the job scored but did not write it
  dry --model llama|qwen       CPU: builds and asserts every prompt, token counts

E4b's 81 HumanEval+ test tasks, bugged and correct, neutral S. Arms:
  user, own, merged   E4b's renderers (L.prompt_pair, L.render of P.messages("merged"))
  filler              E4c's (explore_e4c.filler_messages)
  system              Qwen only: E4c's (explore_e4c.system_messages), a one-token role swap from user and own (asserted)
  empty               Qwen only: E4c's (explore_e4c.empty_messages), an empty user turn where filler has its turn
so for any one wording the bytes are E4b's / E4c's.

W = 17, NOT the card's 20: the card says 20; 17 disjoint available; advisor 2026-12-23. They are E4's 20 wordings
(prompts_b8p0.WORDINGS, blind-read, data/b8p0/wordings_final.json) minus E4b/E4c's wordings 1-3; ids 4..20 are E4's.

SCORING PATH: every row is its own full forward: batch 1, no padding, no attention mask, no prefix KV, no cache. All
rows of a task (arms x 2 qualities x 17 wordings) therefore share one unpadded path; no batch composition exists that
could differ by arm (QUALITY.md path rule, Correction 3). Absolute LDs are not comparable to E4b/E4c's batched path. LD = fp32 (W[APPROVE] - W[REJECT]) . final-normed last
state of a bf16 forward. The run log holds progress only, never LD. One model per process.

ORDER AND CAP (card, Cap bullet): wording-major. Outer loop over wordings 4..20; inside it all 81 tasks x arms x 2
qualities. The cap is checked only between wordings: the next one starts only if the longest so far still fits, so a
stop leaves N whole wordings, analysed as W = N. Llama: fixed 100 min of scoring; a capped run makes no reading. Qwen:
210 min minus Llama's measured wall time minus 4 min for its load; the family is read only if N >= 12.

CI: the t-Satterthwaite interval with wording as a random factor (QUALITY.md, Calibrated inference at few wordings)
governs; `ms` and `tci` are executed from scripts/qr_coverage_w3.py's own source, as scripts/t_baseline_gaps.py does.
The two-way percentile bootstrap (analyze_b8p0.boot) is reported beside it.
"""
import argparse, ast, itertools, json, os, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy import stats
import analyze_b8p0 as AN
import b8p0_lib as L
import explore_e14_lib as E
import explore_e4b as B
import explore_e4c as C
import explore_items
import prompts_b8p0 as P

MODELS = ("llama", "qwen")
ARMS = {"llama": ("user", "own", "merged", "filler"), "qwen": ("user", "own", "merged", "filler", "system", "empty")}
QUALITIES = B.QUALITIES
WORDING_IDS = tuple(range(4, 21))                    # 1-based ids in prompts_b8p0.WORDINGS; 1-3 are E4b/E4c's
WORDINGS = tuple((i, P.WORDINGS[i - 1]) for i in WORDING_IDS)
W_NOTE = "the card says 20; 17 disjoint available; advisor 2026-12-23"
LABEL = "EXPLORE on fresh wordings (rung 0 → 1 replication), not a CONFIRM"
CONTRASTS = {"own_minus_user": ("own", "user"), "own_minus_filler": ("own", "filler"),
             "own_minus_merged": ("own", "merged"), "filler_minus_user": ("filler", "user")}
QWEN_EXTRA = {"own_minus_system": ("own", "system"), "own_minus_empty": ("own", "empty")}
BASES = ("user", "merged", "system", "filler", "empty")          # t_baseline_gaps.py's five, in its order
PATH_NOTE = ("batch-1 unpadded per-row path; absolute LDs not comparable to E4b/E4c's batched path; contrasts are "
             "within E4d")
ALPHA = 0.05
METRICS = ("ld", "p", "p_sigmoid")                   # p = share of LD > 0; p_sigmoid = mean sigmoid(LD)
KEY = ["task_id", "quality", "layout", "wording"]
BUDGET_S, QWEN_LOAD_S = 210 * 60, 4 * 60             # the card's cap for both jobs; reserved for Qwen's load
LLAMA_CAP_S, QWEN_CAP_ALONE_S = 100 * 60, 105 * 60   # scoring loop; Qwen gets what Llama (which runs first) left
MIN_FAMILY_W = 12                                    # the Qwen family is read only on >= 12 complete wordings
QUEUE = os.path.join(L.ROOT, "queue")
FINAL_WORDINGS = os.path.join(L.DATA, "wordings_final.json")
QR_SRC = os.path.join(L.ROOT, "scripts", "qr_coverage_w3.py")


def contrasts_of(model):
    return dict(CONTRASTS, **(QWEN_EXTRA if model == "qwen" else {}))


def rows_per_task(model):
    return len(ARMS[model]) * len(QUALITIES) * len(WORDINGS)


def csv_path(model, res=E.RES):
    return os.path.join(res, f"explore_e4d_{model}.csv")


def json_path(model, res=E.RES):
    return os.path.join(res, f"explore_e4d_{model}.json")


def check_wordings():
    """The 17 are blind-read (in the committed final 20, which had no failure) and disjoint from wordings 1-3."""
    final = json.load(open(FINAL_WORDINGS))
    texts = [t for _, t in WORDINGS]
    assert final["ok"] and not final["failed"] and set(final["final"]) == set(P.WORDINGS)
    assert len(set(texts)) == 17 and set(texts) <= set(final["final"]) and not set(texts) & set(P.WORDINGS[:3])


def check_system_swap(tok, model, got, q_w):
    """system vs user and vs own: the same length, ONE differing token, the role tag."""
    p = L.PINS[model]
    for other, role in (("user", "user"), ("own", "assistant")):
        d = C.token_diff(tok, got[other], got["system"])
        assert d is not None and len(d) == 1 and d[0][1:] == (p[role], p["system"]), (model, other, q_w, "not one token")


def task_rows(tok, model, item, wordings=WORDINGS):
    """The rows of one task. Asserted on every cell: own/user differ at one role token (L.prompt_pair); system (Qwen)
    is a one-token swap from both; bug/correct differ only in the code."""
    rows, code = [], {}
    T = E.TASK_T.format(prompt=item["prompt"].strip())
    for q in QUALITIES:
        code[q] = E.CODE_C.format(code=item[E.QUALITY_KEY[q]].strip("\n").rstrip())
    assert code["bug"] != code["correct"]
    for w, text in wordings:
        got = {}
        for q in QUALITIES:
            own, user = L.prompt_pair(tok, model, E.SYSTEM, T, code[q], text)
            got[q] = dict(user=user, own=own,
                          merged=L.render(tok, model, P.messages("merged", E.SYSTEM, T, code[q], text)),
                          filler=L.render(tok, model, C.filler_messages(T, code[q], text)))
            if "system" in ARMS[model]:
                got[q]["system"] = L.render(tok, model, C.system_messages(T, code[q], text))
                check_system_swap(tok, model, got[q], (q, w))
            if "empty" in ARMS[model]:
                got[q]["empty"] = L.render(tok, model, C.empty_messages(T, code[q], text))
        for t in ARMS[model]:
            L.differ_only_in_code(got["correct"][t], got["bug"][t], code["correct"], code["bug"])
            rows += [dict(model=model, task_id=str(item["task_id"]), quality=q, layout=t, wording=w, prompt=got[q][t])
                     for q in QUALITIES]
    assert len(rows) == len(ARMS[model]) * len(QUALITIES) * len(wordings)
    return rows


def score_rows(model, toks, head):
    """One full forward per row: batch 1, unpadded, no mask, no cache. -> LD [len(toks)], fp32 read."""
    import torch
    dev = next(model.parameters()).device
    ld = np.empty(len(toks))
    with torch.no_grad():
        for i, t in enumerate(toks):
            h = model.model(input_ids=torch.tensor([t], device=dev), use_cache=False).last_hidden_state
            ld[i] = float(h[0, -1].float() @ head)
    assert np.isfinite(ld).all()
    return ld


def repeat_check(rows, main, again):
    """Run-to-run repeat of one fixed unit, the first wording x first task (wording 4, task 1): max |dLD| and max
    change of any contrast cell. Reported, not a gate."""
    key = {(r["layout"], r["quality"], r["wording"]): i for i, r in enumerate(rows)}
    d = again - main
    out = dict(task_id=rows[0]["task_id"], wording=rows[0]["wording"], n=len(rows), max_abs_ld=float(np.abs(d).max()),
               max_abs_contrast_change={})
    for c, (a, b) in contrasts_of(rows[0]["model"]).items():
        out["max_abs_contrast_change"][c] = float(max(abs(d[key[(a, q, w)]] - d[key[(b, q, w)]])
                                                      for (t, q, w) in key if t == a))
    return out


def scoring_cap(model, res=E.RES):
    """(seconds, basis). Llama: fixed. Qwen: 210 min minus Llama's measured wall time (run.wall_seconds in its .json)
    minus 4 min for Qwen's load; without that, a fixed cap."""
    if model == "llama":
        return LLAMA_CAP_S, "fixed"
    path = json_path("llama", res)
    if not os.path.exists(path):
        return QWEN_CAP_ALONE_S, "fixed: no llama json"
    wall = json.load(open(path))["run"].get("wall_seconds")
    if wall is None:
        return QWEN_CAP_ALONE_S, "fixed: llama json has no wall_seconds"
    return BUDGET_S - wall - QWEN_LOAD_S, "210 min minus llama wall time minus 4 min load"


def run(built, model_name, tok, mdl, cap_s=None, clock=time.time, scorer=score_rows):
    """built: [rows of one task]. Wording-major. -> (DataFrame of complete wordings, meta incl. the repeat check)."""
    cap_s = scoring_cap(model_name)[0] if cap_s is None else cap_s
    head = B.head_diff(mdl, model_name)
    ids = list(dict.fromkeys(r["wording"] for r in built[0]))
    t0, out, done, first, longest = clock(), [], [], None, 0.0
    for w in ids:
        start = clock()
        if start - t0 + longest > cap_s:                  # checked between wordings only
            break
        for rows in built:
            unit = [r for r in rows if r["wording"] == w]
            toks = [L.encode(tok, r["prompt"]) for r in unit]
            ld = np.asarray(scorer(mdl, toks, head))
            out += [dict({k: r[k] for k in ["model"] + KEY}, ld=v, n_tokens=len(t)) for r, v, t in zip(unit, ld, toks)]
            first = first or (unit, toks, ld)
        done.append(w)
        now = clock()
        longest = max(longest, now - start)
        print(f"wording {len(done)}/{len(ids)} {now - t0:.0f}s", flush=True)
    assert done, "no complete wording before the time cap"
    meta = dict(model=model_name, n_tasks=len(built), n_wordings_planned=len(ids), n_wordings_done=len(done),
                wording_ids_done=done, capped=len(done) < len(ids), cap_s=cap_s, seconds=round(clock() - t0, 1),
                rows_per_task=rows_per_task(model_name))
    unit, toks, ld = first
    meta["repeat_check"] = repeat_check(unit, ld, np.asarray(scorer(mdl, toks, head)))
    return pd.DataFrame(out), meta


# ---------------------------------------------------------------- analysis
def load_ms_tci(path=QR_SRC):
    """`ms` and `tci` executed from qr_coverage_w3.py's own source, without importing it (t_baseline_gaps.py's way)."""
    tree = ast.parse(open(path).read())
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("ms", "tci")]
    assert [f.name for f in fns] == ["ms", "tci"]
    ns = {"np": np, "stats": stats}
    exec(compile(ast.Module(body=fns, type_ignores=[]), path, "exec"), ns)
    return ns["ms"], ns["tci"]


MS, TCI = load_ms_tci()


def calibrated(D):
    """Calibrated CI and two-sided p for the grand mean of [task x wording], both factors random:
    se^2 = [MS_T + max(MS_W - MS_E, 0)] / (T W), Satterthwaite df (scripts/qr_coverage_w3.py tci)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        g, lo, hi, se, df = (float(x) for x in TCI(D))
    if se == 0:                                      # identical cells: a point interval, no df
        return dict(ci95=[g, g], se=0.0, df=None, p=1.0 if g == 0 else 0.0)
    return dict(ci95=[lo, hi], se=se, df=df, p=float(2 * stats.t.sf(abs(g) / se, df)))


def cube(d, value, arm, quality, wording_ids=WORDING_IDS, order=L.sha_text):
    """[task x wording], tasks sorted by `order` (sha; the family uses the id string, as t_baseline_gaps.py does)."""
    x = d[(d.layout == arm) & (d.quality == quality)].pivot(index="task_id", columns="wording", values=value)
    x = x.reindex(index=sorted(set(d.task_id), key=order), columns=list(wording_ids))
    assert not x.isna().any().any(), (arm, quality, "missing cells")
    return x.to_numpy(dtype=np.float64)


def estimate(diffs):
    b = AN.boot(diffs)
    return dict(est=b["est"], calibrated=calibrated(diffs), bootstrap=dict(ci95=b["ci95"], ci90=b["ci90"]))


def holm(ps):
    order = np.argsort(ps, kind="stable")
    m, adj, run_ = len(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run_ = max(run_, min(1.0, (m - rank) * ps[i]))
        adj[i] = run_
    return adj


def row(cubes, name, diff):
    """diff(cube_by_arm) -> [task x wording]. LD with its calibrated CI and p; the same contrast on both P metrics."""
    D = diff(cubes["ld"])
    r = dict(name=name, **estimate(D))
    mt, mw, me, _ = (float(x) for x in MS(D))
    r["wording_term_clipped_to_0"] = bool(mw <= me)
    for v in ("p_sigmoid", "p"):
        r[v] = estimate(diff(cubes[v]))
        r[v]["same_sign_as_ld"] = bool(np.sign(r[v]["est"]) == np.sign(r["est"]))
    return r


def gap_rows(cubes):
    """The family: the 10 pairwise gaps among the five BASELINES, "i-j" = effect(i) - effect(j) = (own - i) - (own - j)
    = LD[j] - LD[i], in t_baseline_gaps.py's order; Holm over these 10 on the LD p."""
    rows = [row(cubes, f"{i}-{j}", lambda c, i=i, j=j: (c["own"] - c[i]) - (c["own"] - c[j]))
            for i, j in itertools.combinations(BASES, 2)]
    for r, adj in zip(rows, holm([r["calibrated"]["p"] for r in rows])):
        r["p_holm"] = adj
        r["survives_holm"] = bool(adj < ALPHA)
    return rows


def own_rows(cubes):
    """own - baseline for each of the five: reported beside the family, outside it (no Holm)."""
    return [row(cubes, "own-" + b, lambda c, b=b: c["own"] - c[b]) for b in BASES]


def with_p(df):
    return df.assign(p=(df.ld > 0).astype(float), p_sigmoid=E.p_approve(df.ld))


def done_ids(df):
    """The wordings present: always the first N of the fixed order."""
    ids = sorted(int(w) for w in set(df.wording))
    assert ids == list(WORDING_IDS[:len(ids)]), ("not the first N wordings", ids)
    return tuple(ids)


def qwen_family(d, wording_ids=WORDING_IDS):
    cubes = {v: {a: cube(d, v, a, "bug", wording_ids, order=str) for a in ARMS["qwen"]} for v in METRICS}
    rows = gap_rows(cubes)
    return dict(label=LABEL, path_note=PATH_NOTE, quality="bug", metric="ld", family_size=len(rows), alpha=ALPHA,
                correction="Holm over the 10 between-baseline gaps, two-sided calibrated p",
                sign='"i-j" = effect(i) - effect(j) = LD[j] - LD[i], effect(b) = own - b',
                survivors=[dict(name=r["name"], est=r["est"], p_holm=r["p_holm"],
                                p_sigmoid_same_sign=r["p_sigmoid"]["same_sign_as_ld"]) for r in rows if r["survives_holm"]],
                gaps=rows, own_minus_baseline_outside_family=own_rows(cubes))


def analyze_frame(df):
    model = df.model.iloc[0]
    n = df.task_id.nunique()
    assert df.model.nunique() == 1 and set(df.layout) == set(ARMS[model])
    ids = done_ids(df)
    assert len(df) == n * len(ARMS[model]) * len(QUALITIES) * len(ids) and len(ids) >= 2
    assert not df.duplicated(KEY).any() and np.isfinite(df.ld).all()
    d = with_p(df)
    res = {}
    for name, (a, b) in contrasts_of(model).items():
        diff = {q: {v: cube(d, v, a, q, ids) - cube(d, v, b, q, ids) for v in METRICS} for q in QUALITIES}
        diff["bug_minus_correct"] = {v: diff["bug"][v] - diff["correct"][v] for v in METRICS}
        res[name] = {q: {v: estimate(x[v]) for v in METRICS} for q, x in diff.items()}
    cells = {f"{t}:{q}": {v: float(g[v].mean()) for v in METRICS} for (t, q), g in d.groupby(["layout", "quality"])}
    out = dict(n_tasks=n, n_wordings=len(ids), wording_ids=list(ids), contrasts=res, cell_means=cells)
    if model == "qwen":
        out["family"] = qwen_family(d, ids)
    return out


def reading(res, partial=False, n_wordings=len(WORDING_IDS)):
    """Llama. The card's Reading, literally, on bugged-code LD with the calibrated CI: the reversal holds if own - user
    is above 0 AND own - filler is below 0. `not_established` names each of the two that does not meet its side."""
    cls = {k: B.ci_class(res["contrasts"][k]["bug"]["ld"]["calibrated"]) for k in ("own_minus_user", "own_minus_filler")}
    want = dict(own_minus_user="above_0", own_minus_filler="below_0")
    missed = [k for k in want if cls[k] != want[k]]
    out = dict(metric="ld", quality="bug", ci="calibrated", n_wordings=n_wordings, w_note=W_NOTE, classes=cls,
               reversal_holds=None if partial else not missed, not_established=None if partial else missed,
               partial=partial)
    if partial:
        out["note"] = "partial run (time cap): the card's reading is not made"
    return out


def build_result(df, run_meta):
    model, ids = df.model.iloc[0], done_ids(df)
    n_w, partial = len(ids), bool(run_meta.get("capped")) or len(ids) < len(WORDING_IDS)
    a = analyze_frame(df) if n_w >= 2 else None          # one wording has no wording variance: nothing to estimate
    note = W_NOTE + (f"; time cap: the first {n_w} complete wordings only (W = {n_w})" if n_w < len(WORDING_IDS) else "")
    out = dict(card="E4d", rung=0, lane="EXPLORE", label=LABEL, path_note=PATH_NOTE, model=model, n_wordings=n_w,
               w_label=f"W = {n_w}", w_note=note, wording_ids=list(ids), wordings=[P.WORDINGS[i - 1] for i in ids],
               filler=C.FILLER, partial=partial, analysis=a, run=run_meta,
               ci=dict(governs="t-Satterthwaite, wording random", beside="two-way task x wording percentile bootstrap",
                       B=AN.B, seed=AN.SEED))
    if model == "llama":                                  # a capped Llama run makes no reading (card)
        out["reading"] = reading(a, partial, n_w) if a else dict(partial=True, reversal_holds=None,
                                                                not_established=None, n_wordings=n_w)
    else:                                                 # Qwen: the family is read on N >= 12 complete wordings
        out["family_read"] = n_w >= MIN_FAMILY_W
        if a and not out["family_read"]:
            a["family"].update(survivors=None, note=f"W = {n_w} < {MIN_FAMILY_W}: the family is not read")
            for r in a["family"]["gaps"]:
                r["survives_holm"] = None
    return out


def write_csv(path, df):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def score(model):
    started = time.time()
    B.refuse_existing(csv_path(model), json_path(model))
    check_wordings()
    tok = L.load_tokenizer(model)
    built = [task_rows(tok, model, it) for it in B.test_items()]         # every assert runs before any forward
    cap, basis = scoring_cap(model)
    assert cap > 0, (model, "no time left under the cap", cap)
    df, meta = run(built, model, tok, B.load_model(model), cap_s=cap)
    meta.update(cap_basis=basis, model_repo=L.PINS[model]["repo"], revision=L.PINS[model]["rev"], system_sha256=L.sha_text(E.SYSTEM),
                items_sha256=L.sha_file(explore_items.OUT), code_sha256=L.sha_file(os.path.abspath(__file__)),
                job_id=os.environ.get("RUN_JOB_ID"), run_commit=os.environ.get("RUN_COMMIT"),
                written=time.strftime("%Y-%m-%dT%H:%M:%S"))
    write_csv(csv_path(model), df)
    meta["csv_sha256"] = L.sha_file(csv_path(model))
    result = build_result(df, meta)
    ended = time.time()
    meta.update(started=iso(started), ended=iso(ended), wall_seconds=round(ended - started, 1))    # result["run"] is meta
    E.write_json(json_path(model), result)
    print("written", os.path.basename(csv_path(model)), os.path.basename(json_path(model)), flush=True)


def iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t))


def runner_wall(model, csv, queue_dir=QUEUE):
    """Wall time of the job that wrote the CSV, from the runner's record; only a record whose run spans the CSV's
    write time counts (a later refused re-run must not be used). -> (seconds, started, ended) or None."""
    written = os.path.getmtime(csv)
    for state in ("failed", "done"):
        path = os.path.join(queue_dir, state, f"explore_e4d_{model}.json")
        if not os.path.exists(path):
            continue
        j = json.load(open(path))
        if not all(k in j for k in ("started", "finished", "seconds")):
            continue
        lo, hi = (time.mktime(time.strptime(j[k], "%Y-%m-%dT%H:%M:%S")) for k in ("started", "finished"))
        if lo - 2 <= written <= hi + 2:
            return float(j["seconds"]), j["started"], j["finished"]
    return None


def analyze(model, res_dir=E.RES, wall_seconds=None, queue_dir=QUEUE):
    """Only when the .json is missing (the job died after the CSV). Run meta is rebuilt from the CSV; the job's wall
    time comes from the runner's record, or from --wall-seconds."""
    B.refuse_existing(json_path(model, res_dir))
    df = pd.read_csv(csv_path(model, res_dir), dtype={"task_id": str})
    n, ids = df.task_id.nunique(), done_ids(df)
    meta = dict(csv_sha256=L.sha_file(csv_path(model, res_dir)), n_tasks=n, n_wordings_done=len(ids),
                wording_ids_done=list(ids), capped=len(ids) < len(WORDING_IDS) or n < B.N_TEST,
                note="rebuilt from the CSV by analyze; no in-job meta, no repeat check")
    if wall_seconds is not None:
        meta.update(wall_seconds=float(wall_seconds), wall_basis="--wall-seconds")
    else:
        got = runner_wall(model, csv_path(model, res_dir), queue_dir)
        assert got, "no runner record spans the CSV: pass --wall-seconds (the job's wall time)"
        meta.update(wall_seconds=got[0], started=got[1], ended=got[2], wall_basis="runner record")
    E.write_json(json_path(model, res_dir), build_result(df, meta))


def dry(model):
    check_wordings()
    tok = L.load_tokenizer(model)
    n = [len(L.encode(tok, r["prompt"])) for it in B.test_items() for r in task_rows(tok, model, it)]
    return dict(model=model, prompts=len(n), tokens=int(sum(n)), mean_tokens=round(float(np.mean(n)), 2),
                max_tokens=max(n))


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["score", "analyze", "dry"])
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--wall-seconds", type=float)
    a = ap.parse_args(argv)
    if a.cmd == "score":
        score(a.model)
    elif a.cmd == "analyze":
        analyze(a.model, wall_seconds=a.wall_seconds)
    else:
        print(json.dumps(dry(a.model), indent=1))


if __name__ == "__main__":
    main()
