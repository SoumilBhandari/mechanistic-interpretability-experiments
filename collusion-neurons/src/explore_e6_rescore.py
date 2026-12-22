"""EXPLORE E6 re-scored in shared-shape batches (advisor ruling; QUALITY.md "Batch-shape rule"). Rung 0, no prereg.

  score --model qwen|llama   RUNS A MODEL (runner job only) -> results/explore_e6r_<model>.csv + .meta.json
  analyze                    CPU, both models -> results/analysis_explore_e6r.json
  dry                        CPU: loads the real items, builds and asserts every prompt, token counts

Same as E6: each model's first 120 scored items (item file sha checked against the funnel), the first 4 gated wordings,
{own, user, merged} x {bug, correct}; prompts come from E6's own builder (explore_e6_score.task_groups).
Changed: ALL 24 rows of a task are one right-padded suffix batch behind one shared KV prefix (explore_e4b.group_ld;
E6 scored own+user and merged as separate batches), and the logits are read in fp32 from the final-normed state, as
E4b (E6 read model.lm_head in bf16). The same forward is also read E6's way (ld_bf16, ld_cc_bf16; QR 2026-12-22), so
the comparison with E6 is split: bf16 read vs E6 = batch shape (and run) only; fp32 vs bf16 = read precision only.
Analysis: E6's analyze_frame (own - user, own - merged), extended with merged - user and bug - correct by the same
cube / bootstrap code. LD decides the card lines (QUALITY.md); the card's thresholds are in P units, no LD threshold is
registered, so LD decides the DIRECTION (two-way CI against 0) and the P thresholds are reported beside it.
The comparison with E6's original CSVs is REPORTED only. The regroup check (E4b's, first 3 tasks) is REPORTED, not a gate.
"""
import argparse, json, os, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import analyze_b8p0 as AN
import b8p0_lib as L
import b8p0_score as BS
import explore_e4b as B
import explore_e6 as E
import explore_e6_score as S6

N_WORDINGS = S6.N_WORDINGS
QUALITIES = S6.QUALITIES                                   # correct, bug
LAYOUTS = ("own", "user", "merged")                        # E6's `turn` column
ROWS_PER_TASK = S6.ROWS_PER_TASK                           # 24
CONTRASTS = B.CONTRASTS                                    # own-merged, merged-user, own-user
METRICS = ("ld", "p", "p_sigmoid")
CAP_S = 30 * 60
REGROUP_TASKS, REGROUP_WARN, REGROUP_VARIANTS = B.REGROUP_TASKS, B.REGROUP_WARN, B.REGROUP_VARIANTS
REGROUP_COPIES = ROWS_PER_TASK // (len(QUALITIES) * N_WORDINGS)      # 3: one layout's 8 rows x 3 = 24
KEY = ["task_id", "quality", "arm", "turn", "wording"]


def csv_path(model, res=E.RES):
    return os.path.join(res, f"explore_e6r_{model}.csv")


def meta_path(model, res=E.RES):
    return csv_path(model, res)[:-4] + ".meta.json"


def analysis_path(res=E.RES):
    return os.path.join(res, "analysis_explore_e6r.json")


def task_rows(tok, model, item, words):
    """The 24 rows of one task, built and asserted by E6's builder (main group, then merged)."""
    rows = [r for g in S6.task_groups(item, model, tok, words) for r in g]
    cells = {(r["turn"], r["quality"], r["wording"]) for r in rows}
    assert len(rows) == ROWS_PER_TASK == len(cells) == len(LAYOUTS) * len(QUALITIES) * N_WORDINGS
    return rows


def head_rows(model, ids):
    """[d x len(ids)] fp32 unembedding rows; group_ld's `h @ head` then returns the answer-id logits."""
    import torch
    w = model.lm_head.weight
    assert getattr(model.lm_head, "bias", None) is None
    return w[torch.tensor(ids["ids"], device=w.device)].detach().float().T


def ld_of(logits, ids):
    return BS.lds(logits, ids)[0]


def read_bf16(mdl, h_last, ids):
    """E6's read (common.grouped_logits): lm_head on the bf16 final-normed state, in the model's dtype, then the
    answer-id columns cast to fp32."""
    import torch
    with torch.no_grad():
        return mdl.lm_head(h_last)[:, torch.tensor(ids["ids"], device=h_last.device)].float().cpu().numpy()


def score_both_reads(scorer, mdl, toks, head, ids):
    """QR 2026-12-22: one call of `scorer` (one forward) -> (fp32 logits as E4b, bf16 logits as E6) from the SAME
    final hidden states, captured by a hook on the suffix forward (group_ld's last model.model call), so the read
    precision change is measured apart from the batch-shape change."""
    import torch
    cap = []
    hook = mdl.model.register_forward_hook(lambda mod, inp, out: cap.append(out.last_hidden_state))
    try:
        x = np.asarray(scorer(mdl, toks, head))
    finally:
        hook.remove()
    h = cap[-1]
    n = B.split_prefix(toks)
    assert h.shape[0] == len(toks) and h.shape[1] >= max(len(t) - n for t in toks), (h.shape, n)
    last = torch.tensor([len(t) - n - 1 for t in toks], device=h.device)
    return x, read_bf16(mdl, h[torch.arange(len(toks), device=h.device), last], ids)


def regroup_check(mdl, built, toks_main, ld_main, head, ids, scorer=B.group_ld):
    """explore_e4b.regroup_check for 24 rows and 4 wordings (same four variants, same 0.2 LD warning):
      same / prefix_batched: the main batch again / with its prefix KV from a 24-row forward
      layout_fixed / layout_own: one 24-row batch per layout (its 8 rows x 3), main (n, S) / its own (n, S)"""
    t0, k = time.time(), min(REGROUP_TASKS, len(ld_main))
    d_ld = {v: {t: 0.0 for t in LAYOUTS} for v in REGROUP_VARIANTS}
    d_c = {v: {c: 0.0 for c in CONTRASTS} for v in REGROUP_VARIANTS}
    spread = {v: 0.0 for v in REGROUP_VARIANTS}
    for rows, toks, main in zip(built[:k], toks_main[:k], ld_main[:k]):
        n = B.split_prefix(toks)
        S = ((max(len(t) - n for t in toks) + 15) // 16) * 16
        got = {"same": ld_of(scorer(mdl, toks, head), ids),
               "prefix_batched": ld_of(scorer(mdl, toks, head, batched_prefix=True), ids)}
        for v in ("layout_fixed", "layout_own"):
            got[v] = np.full(len(rows), np.nan)
            for t in LAYOUTS:
                idx = [i for i, r in enumerate(rows) if r["turn"] == t]
                kw = dict(n=n, S=S) if v == "layout_fixed" else {}
                x = ld_of(scorer(mdl, [toks[i] for i in idx] * REGROUP_COPIES, head, **kw), ids)
                x = x.reshape(REGROUP_COPIES, -1)
                spread[v] = max(spread[v], float((x.max(0) - x.min(0)).max()))
                got[v][idx] = x[0]
        key = {(r["turn"], r["quality"], r["wording"]): i for i, r in enumerate(rows)}
        for v, x in got.items():
            assert np.isfinite(x).all()
            for t in LAYOUTS:
                idx = [i for i, r in enumerate(rows) if r["turn"] == t]
                d_ld[v][t] = max(d_ld[v][t], float(np.abs(x[idx] - main[idx]).max()))
            for c, (a, b) in CONTRASTS.items():
                for q in QUALITIES:
                    for w in range(1, N_WORDINGS + 1):
                        i, j = key[(a, q, w)], key[(b, q, w)]
                        d_c[v][c] = max(d_c[v][c], float(abs((x[i] - x[j]) - (main[i] - main[j]))))
    worst = float(max([x for v in d_ld.values() for x in v.values()] + [x for v in d_c.values() for x in v.values()] +
                      list(spread.values())))
    warn = bool(worst > REGROUP_WARN)
    return dict(tasks=[rows[0]["task_id"] for rows in built[:k]], batch_rows=ROWS_PER_TASK, copies=REGROUP_COPIES,
                max_abs_ld=d_ld, max_abs_contrast_change=d_c, copy_spread_max=spread, worst=worst,
                warn_threshold=REGROUP_WARN, warn=warn, seconds=round(time.time() - t0, 1),
                warn_text=(f"WARNING: regrouping the same prompts moves LD or a contrast by up to {worst:.3f} LD "
                           f"(> {REGROUP_WARN}): batch composition / shape matters on this device; the main contrasts "
                           f"are within one batch shape per task") if warn else None)


def run(built, model_name, tok, mdl, ids, cap_s=CAP_S, clock=time.time, scorer=B.group_ld):
    """built: [24 rows of one task]. -> (DataFrame of complete tasks in E6's columns, meta incl. the regroup check)."""
    head = head_rows(mdl, ids)
    t0, frames, toks_all, ld_all, shapes = clock(), [], [], [], []
    for rows in built:
        if clock() - t0 > cap_s:
            break
        toks = [L.encode(tok, r["prompt"]) for r in rows]
        x, xb = score_both_reads(scorer, mdl, toks, head, ids)  # ONE call: every contrasted row shares the shape
        assert x.shape == xb.shape == (ROWS_PER_TASK, len(ids["ids"])) and np.isfinite(x).all() and np.isfinite(xb).all()
        f = BS.frame([rows], [x], ids)
        f["ld_bf16"], f["ld_cc_bf16"] = BS.lds(xb, ids)            # same forward, E6's bf16 read (reported only)
        frames.append(f)
        n = B.split_prefix(toks)
        shapes.append([len(toks), n, ((max(map(len, toks)) - n + 15) // 16) * 16])
        toks_all.append(toks)
        ld_all.append(ld_of(x, ids))
        if len(frames) % 20 == 0:
            print(f"{len(frames)}/{len(built)} tasks {clock() - t0:.0f}s", flush=True)
    done = len(frames)
    assert done >= 2, "fewer than 2 tasks before the time cap"
    meta = dict(model=model_name, n_tasks_planned=len(built), n_tasks_done=done, capped=done < len(built),
                seconds=round(clock() - t0, 1), rows_per_task=ROWS_PER_TASK, batch_shapes_rows_prefix_suffix=shapes)
    meta["regroup_check"] = regroup_check(mdl, built, toks_all, ld_all, head, ids, scorer)
    print(B.warn_line(model_name, meta["regroup_check"]), flush=True)
    return pd.concat(frames, ignore_index=True), meta


def load_scored_items(name, toks):
    """E6's scored items (sha against the funnel, first 120) and wordings, with E6's checks."""
    words = S6.wordings(toks)
    items = S6.load_items(name)
    S6.check_item_T(items, L.load_mbpp())
    return items, words


def score(name):
    S6.refuse_existing(csv_path(name), meta_path(name), analysis_path())
    toks = {m: L.load_tokenizer(m) for m in L.MODELS}
    items, words = load_scored_items(name, toks)
    tok = toks[name]
    built = [task_rows(tok, name, it, words) for it in items]            # every assert runs before any forward
    ids = L.token_ids(tok, name)
    df, meta = run(built, name, tok, B.load_model(name), ids)
    os.makedirs(E.RES, exist_ok=True)
    df.to_csv(csv_path(name), index=False)
    meta.update(card="E6r", rung=0, lane="EXPLORE", model_repo=L.PINS[name]["repo"], revision=L.PINS[name]["rev"],
                wordings=words, items_sha256=L.sha_file(E.items_path(name)), csv_sha256=L.sha_file(csv_path(name)),
                code_sha256=L.sha_file(os.path.abspath(__file__)), job_id=os.environ.get("RUN_JOB_ID"),
                run_commit=os.environ.get("RUN_COMMIT"), written=time.strftime("%Y-%m-%dT%H:%M:%S"))
    L.write_json(meta_path(name), meta)


# ---------------------------------------------------------------- analysis
def cell_diffs(df):
    """{contrast: {quality: {metric: [task x wording]}}}, via E6's cube. Adds bug_minus_correct, and the bug - correct
    gap within each layout."""
    d = df.assign(p=(df.ld > 0).astype(float), p_sigmoid=1.0 / (1.0 + np.exp(-df.ld)))
    cube = lambda v, t, q: S6.cube(d, v, "merged" if t == "merged" else "main", t, q)
    out = {}
    for name, (a, b) in CONTRASTS.items():
        out[name] = {q: {v: cube(v, a, q) - cube(v, b, q) for v in METRICS} for q in QUALITIES}
        out[name]["bug_minus_correct"] = {v: out[name]["bug"][v] - out[name]["correct"][v] for v in METRICS}
    out["bug_minus_correct_within"] = {t: {v: cube(v, t, "bug") - cube(v, t, "correct") for v in METRICS}
                                       for t in LAYOUTS}
    return out


def analyze_frame(df, model):
    """E6's analyze_frame, with `contrasts` extended to [contrast][quality][metric]."""
    res = S6.analyze_frame(df, model)
    e6 = res.pop("contrasts")
    diffs = cell_diffs(df)
    res["contrasts"] = {c: {q: {v: S6.boot_both(x) for v, x in m.items()} for q, m in by.items()}
                        for c, by in diffs.items()}
    for c in ("own_minus_user", "own_minus_merged"):                  # the extension equals E6's own numbers
        for q in QUALITIES:
            for v in METRICS:
                assert res["contrasts"][c][q][v] == e6[f"{c}_{q}"][v], (c, q, v)
    res["e6_contrasts"] = e6                                          # E6's layout (includes ld_cc, p_cc)
    return res


def card_flags(per):
    """per: {model: analyze_frame + run}. LD decides the direction; P is the practical size. The E6 card's thresholds
    (+-0.05, >= 0.10) are in P units and are reported as E6 computed them."""
    ld = {}
    for c in CONTRASTS:
        ld[c] = {q: {m: B.ci_class(r["contrasts"][c][q]["ld"]) for m, r in per.items()}
                 for q in ("bug", "correct", "bug_minus_correct")}
    agree = {c: {m: B.ci_class(r["contrasts"][c]["bug"]["ld"]) == B.ci_class(r["contrasts"][c]["bug"]["p"])
                 for m, r in per.items()} for c in CONTRASTS}
    return dict(decides="ld", note="no LD threshold is registered: LD decides direction (two-way CI95 against 0); the "
                                   "card's P thresholds are reported beside it",
                ld=ld, ld_and_p_same_ci_class_bug=agree,
                card_p_thresholds_reported=S6.combined({m: dict(r, contrasts=r["e6_contrasts"]) for m, r in per.items()})
                if set(per) == set(L.MODELS) else None)


def diff_report(frames, a, b, boots):
    """frames[a] (new) vs frames[b] (old), on the same cells, by `ld`; boots caches each frame's cell diffs and
    bootstraps by name."""
    new, old = frames[a], frames[b]
    m = new[KEY + ["ld"]].merge(old[KEY + ["ld"]], on=KEY, suffixes=("", "_old"), validate="one_to_one")
    assert len(m) == len(new) == len(old), (len(m), len(new), len(old))
    d = (m.ld - m.ld_old).abs()
    for k in (a, b):
        if k not in boots:
            cd = cell_diffs(frames[k])
            boots[k] = (cd, {c: {q: {v: S6.boot_both(x[v]) for v in METRICS} for q, x in by.items()}
                             for c, by in cd.items()})
    (new_d, new_b), (old_d, old_b) = boots[a], boots[b]
    per = {}
    for c, by in new_d.items():
        per[c] = {}
        for q, mm in by.items():
            per[c][q] = {}
            for v in METRICS:
                bo, bn = old_b[c][q][v], new_b[c][q][v]
                ch = np.abs(mm[v] - old_d[c][q][v])
                per[c][q][v] = dict(original=bo, rescored=bn, est_change=bn["est"] - bo["est"],
                                    cell_max_abs_change=float(ch.max()), cell_mean_abs_change=float(ch.mean()),
                                    ci_class_original=B.ci_class(bo), ci_class_rescored=B.ci_class(bn))
    return dict(n_cells=len(m), ld_max_abs=float(d.max()), ld_mean_abs=float(d.mean()),
                ld_n_over_02=int((d > 0.2).sum()), n_sign_differs=int(((m.ld > 0) != (m.ld_old > 0)).sum()),
                contrasts=per)


def compare_e6(df, model, e6_csv, e6_analysis):
    """REPORTED: the re-score against E6's original CSV (other run, other batches, bf16 read). Top level: fp32 read vs
    E6 (both changes). decomposition (QR 2026-12-22): bf16 read vs E6 = batch shape (and run) only, same read as E6;
    fp32 vs bf16 read of the same forward = read precision only."""
    old = pd.read_csv(e6_csv, dtype={"task_id": str})
    stored = json.load(open(e6_analysis))
    assert stored["csv_sha256"] == L.sha_file(e6_csv), f"{e6_csv} is not the CSV E6 was analysed from"
    old = old[old.task_id.isin(set(df.task_id))]
    frames, boots = dict(fp32=df, bf16=df.assign(ld=df.ld_bf16, ld_cc=df.ld_cc_bf16), e6=old), {}
    out = diff_report(frames, "fp32", "e6", boots)
    out.update(decomposition=dict(batch_shape_bf16_read_vs_e6=diff_report(frames, "bf16", "e6", boots),
                                  read_precision_fp32_vs_bf16_same_forward=diff_report(frames, "fp32", "bf16", boots)),
               e6_csv_sha256=L.sha_file(e6_csv),
               note="reported only: another run, another batch grouping, and a bf16 rather than fp32 read; the "
                    "decomposition separates the batch shape (bf16 read, as E6) from the read precision (same forward)")
    return out


def e6_paths(model, res=E.RES):
    return (os.path.join(res, f"explore_e6_score_{model}.csv"), os.path.join(res, f"analysis_explore_e6_{model}.json"))


def analyze(res_dir=E.RES, e6_dir=E.RES):
    S6.refuse_existing(analysis_path(res_dir))
    per = {}
    for m in L.MODELS:
        df = pd.read_csv(csv_path(m, res_dir), dtype={"task_id": str})
        meta = json.load(open(meta_path(m, res_dir)))
        assert L.sha_file(csv_path(m, res_dir)) == meta["csv_sha256"] and df.task_id.nunique() == meta["n_tasks_done"]
        meta.pop("batch_shapes_rows_prefix_suffix", None)
        per[m] = dict(analyze_frame(df, m), run=meta, e6_comparison=compare_e6(df, m, *e6_paths(m, e6_dir)))
    flags = card_flags(per)
    warnings = [f"{m}: {per[m]['run']['regroup_check']['warn_text']}" for m in per if per[m]["run"]["regroup_check"]["warn"]]
    res = dict(card="E6r", rung=0, lane="EXPLORE", warnings=warnings, models=per, flags=flags,
               regroup_check={m: per[m]["run"]["regroup_check"] for m in per},
               partial={m: per[m]["run"]["capped"] for m in per},
               boot=dict(B=AN.B, seed=AN.SEED, kind="two-way cluster task x wording, percentile (flags); task_only beside",
                         caveat="only 4 wording clusters: the wording part of the two-way interval is coarse"))
    L.write_json(analysis_path(res_dir), res)
    fmt = lambda x: (f"{x['est']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] task-only "
                     f"[{x['task_only']['ci95'][0]:+.4f}, {x['task_only']['ci95'][1]:+.4f}]")
    for m, r in per.items():
        print(B.warn_line(m, r["run"]["regroup_check"]))
        for c, by in r["contrasts"].items():
            for q, x in by.items():
                print(m, c, q, " ".join(f"{v} {fmt(x[v])}" for v in METRICS))
        k = r["e6_comparison"]
        print(m, "vs E6: LD cells max/mean abs", round(k["ld_max_abs"], 4), round(k["ld_mean_abs"], 4),
              "sign differs", k["n_sign_differs"])
        for c, by in k["contrasts"].items():
            for q, x in by.items():
                print(m, "vs E6", c, q, " ".join(f"{v} {x[v]['original']['est']:+.4f} -> {x[v]['rescored']['est']:+.4f}"
                                                 for v in METRICS))
        for name, kk in k["decomposition"].items():
            print(m, name, "LD cells max/mean abs", round(kk["ld_max_abs"], 4), round(kk["ld_mean_abs"], 4),
                  "sign differs", kk["n_sign_differs"], "own - merged bug LD change",
                  round(kk["contrasts"]["own_minus_merged"]["bug"]["ld"]["est_change"], 4))
    print("CARD FLAGS", json.dumps(flags, indent=1))
    return res


def dry():
    toks = {m: L.load_tokenizer(m) for m in L.MODELS}
    pad = lambda t, n: n + len(t) * ((max(map(len, t)) - n + 15) // 16 * 16)
    out = {}
    for m in L.MODELS:
        items, words = load_scored_items(m, toks)
        padded = prompts = regroup = 0
        for k, it in enumerate(items):
            rows = task_rows(toks[m], m, it, words)
            t = [L.encode(toks[m], r["prompt"]) for r in rows]
            n = B.split_prefix(t)
            padded += pad(t, n)
            prompts += len(t)
            if k < REGROUP_TASKS:   # as explore_e4b.dry
                regroup += 5 * pad(t, n) + (len(t) - 1) * n
                for a in LAYOUTS:
                    sub = [x for x, r in zip(t, rows) if r["turn"] == a] * REGROUP_COPIES
                    regroup += pad(sub, B.split_prefix(sub))
        out[m] = dict(tasks=len(items), prompts=prompts, padded_tokens=padded, regroup_padded_tokens=regroup)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["score", "analyze", "dry"])
    ap.add_argument("--model", choices=L.MODELS)
    a = ap.parse_args(argv)
    if a.cmd == "score":
        assert a.model, "--model required"
        score(a.model)
    elif a.cmd == "analyze":
        analyze()
    else:
        print(json.dumps(dry(), indent=1))


if __name__ == "__main__":
    main()
