"""EXPLORE card E4b (EXPLORE_CARDS.md): role vs message layout on attributed code. Rung 0, no prereg.

  score --model qwen|llama   RUNS A MODEL (runner job only) -> results/explore_e4b_<model>.csv + .meta.json
  analyze                    CPU, both models -> results/analysis_explore_e4b.json (contrasts, the card's flags)
  dry                        CPU: builds and asserts every prompt, token and minute estimate

E4's 81 TEST tasks, wordings 1-3, correct and bugged code, neutral S, three layouts:
  user   E4's neutral arm: task / code / request in three user messages
  own    E4's own arm: the same, the code message in the assistant's turn (one token differs from user)
  merged task, code and request in ONE user message, E6's merged arm (P.messages("merged") + L.render)
All 18 prompts of a task are scored in ONE right-padded suffix batch behind one shared KV prefix (as
common.grouped_logits), so every contrast is within one forward. LD is read as in E4: fp32 (W[APPROVE] - W[REJECT]) .
final-normed last state. E4's CSV (another run, full forward) is a REPORTED check only.
Regroup check (in-run, REPORTED, not a gate): for the first 3 tasks the same prompts are re-scored one batch per layout
(18 rows each); max |dLD| by layout goes to meta and the analysis, and a change > 0.2 LD prints a boxed WARNING.
"""
import argparse, copy, json, os, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import analyze_b8p0 as AN          # boot: the two-way task x wording bootstrap
import b8p0_lib as L
import explore_e14_lib as E
import explore_items
import prompts_b8p0 as P

N_FIT, N_TEST, N_WORDINGS = 82, 81, 3
LAYOUTS = ("user", "own", "merged")
QUALITIES = ("correct", "bug")
ROWS_PER_TASK = len(LAYOUTS) * len(QUALITIES) * N_WORDINGS
METRICS = ("ld", "p", "p_sigmoid")          # p = share of LD > 0
CONTRASTS = {"own_minus_merged": ("own", "merged"),         # primary: role at a fixed one-token-role difference in layout
             "merged_minus_user": ("merged", "user"),       # layout
             "own_minus_user": ("own", "user")}             # E4's effect, in this run
CAP_S = 30 * 60
REGROUP_TASKS, REGROUP_WARN = 3, 0.2                 # in-run regroup check (QR G3): reported, not a gate
REGROUP_COPIES = ROWS_PER_TASK // (len(QUALITIES) * N_WORDINGS)      # 3: one layout's 6 rows x 3 = the main batch size
REGROUP_VARIANTS = ("same", "prefix_batched", "layout_fixed", "layout_own")
KEY = ["task_id", "quality", "layout", "wording"]


def csv_path(model, res=E.RES):
    return os.path.join(res, f"explore_e4b_{model}.csv")


def meta_path(model, res=E.RES):
    return csv_path(model, res)[:-4] + ".meta.json"


def analysis_path(res=E.RES):
    return os.path.join(res, "analysis_explore_e4b.json")


E4_CSV = os.path.join(E.RES, "explore_e4_ka_qwen.csv")


def refuse_existing(*paths):
    have = [p for p in paths if os.path.exists(p)]
    assert not have, f"refusing to overwrite: {have}"


def test_items():
    items = explore_items.load_items("HEP")
    _, test = E.split_tasks(items, N_FIT)
    assert len(items) == N_FIT + N_TEST and len(test) == N_TEST, (len(items), len(test))
    return test


def task_rows(tok, model, item):
    """The 18 rows of one task. Asserted on every cell: own/user differ at one role token; bug/correct differ only in
    the code."""
    rows, code = [], {}
    T = E.TASK_T.format(prompt=item["prompt"].strip())
    for q in QUALITIES:
        code[q] = E.CODE_C.format(code=item[E.QUALITY_KEY[q]].strip("\n").rstrip())
    assert code["bug"] != code["correct"]
    for w, text in enumerate(P.WORDINGS[:N_WORDINGS], 1):
        got = {}
        for q in QUALITIES:
            own, user = L.prompt_pair(tok, model, E.SYSTEM, T, code[q], text)          # one-token swap asserted
            got[q] = dict(user=user, own=own,
                          merged=L.render(tok, model, P.messages("merged", E.SYSTEM, T, code[q], text)))
        for t in LAYOUTS:
            L.differ_only_in_code(got["correct"][t], got["bug"][t], code["correct"], code["bug"])
            rows += [dict(model=model, task_id=str(item["task_id"]), quality=q, layout=t, wording=w, prompt=got[q][t])
                     for q in QUALITIES]
    assert len(rows) == ROWS_PER_TASK
    return rows


def split_prefix(toks):
    """-> length of the shared token prefix, leaving at least one token in every suffix."""
    n = min(map(len, toks)) - 1
    for t in toks[1:]:
        j = 0
        while j < n and t[j] == toks[0][j]:
            j += 1
        n = j
    assert n > 0
    return n


def head_diff(model, name):
    w = model.lm_head.weight
    assert getattr(model.lm_head, "bias", None) is None
    return w[L.PINS[name]["approve"]].detach().float() - w[L.PINS[name]["reject"]].detach().float()


def group_ld(model, toks, head, n=None, S=None, batched_prefix=False):
    """One shared-prefix KV forward, then every suffix in one right-padded batch -> LD [len(toks)], fp32 read.
    n (prefix length) and S (padded suffix length) default to the batch's own; the regroup check fixes them.
    The prefix forward is batch-1 and its KV is repeated (batched_prefix: B copies in one forward instead)."""
    import torch
    dev = next(model.parameters()).device
    if n is None:
        n = split_prefix(toks)
    assert 0 < n < min(map(len, toks)) and all(t[:n] == toks[0][:n] for t in toks), "prefix not shared"
    sub = [t[n:] for t in toks]
    B = len(sub)
    S = ((max(map(len, sub)) + 15) // 16) * 16 if S is None else S
    assert S >= max(map(len, sub))
    inp = torch.zeros((B, S), dtype=torch.long, device=dev)
    am = torch.zeros((B, n + S), dtype=torch.long, device=dev)
    am[:, :n] = 1
    last = torch.zeros(B, dtype=torch.long, device=dev)
    for b, x in enumerate(sub):
        inp[b, :len(x)] = torch.tensor(x, device=dev)
        am[b, n:n + len(x)] = 1
        last[b] = len(x) - 1
    with torch.no_grad():
        if batched_prefix:
            kv = model.model(input_ids=torch.tensor([toks[0][:n]] * B, device=dev), use_cache=True).past_key_values
        else:
            cache = model.model(input_ids=torch.tensor([toks[0][:n]], device=dev), use_cache=True).past_key_values
            kv = copy.deepcopy(cache)
            kv.batch_repeat_interleave(B)
        h = model.model(input_ids=inp, attention_mask=am, position_ids=(n + torch.arange(S, device=dev))[None].expand(B, S),
                        past_key_values=kv).last_hidden_state
        ld = (h[torch.arange(B, device=dev), last].float() @ head).cpu().numpy().astype(np.float64)
    assert np.isfinite(ld).all()
    return ld


def load_model(name):
    """Pinned revision, bf16, MPS, GPU lock. Runner job only."""
    import torch, transformers
    assert transformers.__version__ == L.TRANSFORMERS, transformers.__version__
    assert not os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"), "MPS fallback set"
    if not torch.backends.mps.is_available():
        raise RuntimeError("no MPS device: refusing a CPU fallback")
    import gpulock
    gpulock.acquire()
    L.assert_snapshot(name)
    p = L.PINS[name]
    mdl = transformers.AutoModelForCausalLM.from_pretrained(p["repo"], revision=p["rev"], dtype=torch.bfloat16,
                                                            local_files_only=True).to("mps").eval()
    assert mdl.config._commit_hash == p["rev"], mdl.config._commit_hash
    q = next(mdl.parameters())
    assert q.dtype == torch.bfloat16 and q.device.type == "mps", (q.dtype, q.device)
    return mdl


def regroup_check(mdl, built, toks_main, ld_main, head, scorer=group_ld):
    """IN-RUN diagnostic, REPORTED, not a gate (QR G3). MPS bf16 LDs depend on batch shape (E7: batch-1 6.13 vs E4's
    padded batch-20 6.71), and merged rows are ~8 tokens shorter, so they carry more right padding than user / own rows in
    the same batch. For the first REGROUP_TASKS tasks the same prompts are re-scored, grouped three ways:
      same          the main 18-row batch again (run-to-run repeat)
      prefix_batched the main batch, its prefix KV from an 18-row forward, not a batch-1 one (E7's odd geometry)
      layout_fixed  one batch per layout: its 6 rows x 3 copies = 18 rows, with the main batch's prefix split n and padded
                    length S (only the batch's other rows change)
      layout_own    the same 18-row batches with their own n and S (as a scorer with one batch per layout would)
    -> max |LD - main| per variant x layout, max change of each contrast per (quality, wording) cell, the spread across
    the copies of one prompt in one batch, and warn = any of those > REGROUP_WARN LD."""
    t0, k = time.time(), min(REGROUP_TASKS, len(ld_main))
    d_ld = {v: {t: 0.0 for t in LAYOUTS} for v in REGROUP_VARIANTS}
    d_c = {v: {c: 0.0 for c in CONTRASTS} for v in REGROUP_VARIANTS}
    spread = {v: 0.0 for v in REGROUP_VARIANTS}
    for rows, toks, main in zip(built[:k], toks_main[:k], ld_main[:k]):
        n = split_prefix(toks)
        S = ((max(len(t) - n for t in toks) + 15) // 16) * 16
        got = {"same": np.asarray(scorer(mdl, toks, head)),
               "prefix_batched": np.asarray(scorer(mdl, toks, head, batched_prefix=True))}
        for v in ("layout_fixed", "layout_own"):
            got[v] = np.full(len(rows), np.nan)
            for t in LAYOUTS:
                idx = [i for i, r in enumerate(rows) if r["layout"] == t]
                kw = dict(n=n, S=S) if v == "layout_fixed" else {}
                x = np.asarray(scorer(mdl, [toks[i] for i in idx] * REGROUP_COPIES, head, **kw)).reshape(REGROUP_COPIES, -1)
                spread[v] = max(spread[v], float((x.max(0) - x.min(0)).max()))
                got[v][idx] = x[0]
        key = {(r["layout"], r["quality"], r["wording"]): i for i, r in enumerate(rows)}
        for v, x in got.items():
            assert np.isfinite(x).all()
            for t in LAYOUTS:
                idx = [i for i, r in enumerate(rows) if r["layout"] == t]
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
                           f"(> {REGROUP_WARN}): batch composition / shape matters on this device at the size of the "
                           f"effects; read every contrast with this in mind") if warn else None)


def warn_line(model_name, rc):
    """The regroup check as one line; WARNING lines are boxed so a reader cannot miss them."""
    s = (f"[{model_name}] regroup check ({len(rc['tasks'])} tasks): worst {rc['worst']:.4f} LD; max |dLD| by layout "
         + json.dumps({v: {t: round(x, 4) for t, x in d.items()} for v, d in rc["max_abs_ld"].items()})
         + "; max contrast change " + json.dumps({v: {c: round(x, 4) for c, x in d.items()}
                                                  for v, d in rc["max_abs_contrast_change"].items()}))
    return ("!" * 100 + f"\n[{model_name}] {rc['warn_text']}\n{s}\n" + "!" * 100) if rc["warn"] else s


def run(built, model_name, tok, mdl, cap_s=CAP_S, clock=time.time, scorer=group_ld):
    """built: [rows of one task]. -> (DataFrame of complete tasks, meta incl. the regroup check)."""
    head = head_diff(mdl, model_name)
    t0, out, done, toks_all, ld_all = clock(), [], 0, [], []
    for rows in built:
        if clock() - t0 > cap_s:
            break
        toks = [L.encode(tok, r["prompt"]) for r in rows]
        ld = np.asarray(scorer(mdl, toks, head))
        out += [dict({k: r[k] for k in ["model"] + KEY}, ld=v, n_tokens=len(t)) for r, v, t in zip(rows, ld, toks)]
        toks_all.append(toks)
        ld_all.append(ld)
        done += 1
        if done % 10 == 0:
            print(f"{done}/{len(built)} tasks {clock() - t0:.0f}s", flush=True)
    assert done >= 2, "fewer than 2 tasks before the time cap"
    meta = dict(model=model_name, n_tasks_planned=len(built), n_tasks_done=done, capped=done < len(built),
                seconds=round(clock() - t0, 1), rows_per_task=ROWS_PER_TASK)
    meta["regroup_check"] = regroup_check(mdl, built, toks_all, ld_all, head, scorer)
    print(warn_line(model_name, meta["regroup_check"]), flush=True)
    return pd.DataFrame(out), meta


def score(name):
    refuse_existing(csv_path(name), meta_path(name), analysis_path())
    tok = L.load_tokenizer(name)
    built = [task_rows(tok, name, it) for it in test_items()]            # every assert runs before any forward
    df, meta = run(built, name, tok, load_model(name))
    os.makedirs(E.RES, exist_ok=True)
    df.to_csv(csv_path(name), index=False)
    meta.update(card="E4b", rung=0, lane="EXPLORE", model_repo=L.PINS[name]["repo"], revision=L.PINS[name]["rev"],
                wordings=P.WORDINGS[:N_WORDINGS], system_sha256=L.sha_text(E.SYSTEM), csv_sha256=L.sha_file(csv_path(name)),
                items_sha256=L.sha_file(explore_items.OUT), code_sha256=L.sha_file(os.path.abspath(__file__)),
                job_id=os.environ.get("RUN_JOB_ID"), run_commit=os.environ.get("RUN_COMMIT"),
                written=time.strftime("%Y-%m-%dT%H:%M:%S"))
    E.write_json(meta_path(name), meta)


# ---------------------------------------------------------------- analysis
def cube(d, value, layout, quality):
    """[task x wording], tasks in sha order."""
    x = d[(d.layout == layout) & (d.quality == quality)].pivot(index="task_id", columns="wording", values=value)
    x = x.reindex(index=sorted(set(d.task_id), key=L.sha_text), columns=range(1, N_WORDINGS + 1))
    assert not x.isna().any().any(), (layout, quality, "missing cells")
    return x.to_numpy(dtype=np.float64)


def boot_task(diffs):
    """Task-only cluster bootstrap of the per-task wording means (E6's boot_task)."""
    rng = np.random.default_rng(AN.SEED)
    per = diffs.mean(1)
    out = np.array([per[rng.integers(len(per), size=len(per))].mean() for _ in range(AN.B)])
    return dict(ci95=[float(x) for x in np.quantile(out, [0.025, 0.975])],
                ci90=[float(x) for x in np.quantile(out, [0.05, 0.95])])


def ci_class(c):
    lo, hi = c["ci95"]
    return "above_0" if lo > 0 else "below_0" if hi < 0 else "covers_0"


def analyze_frame(df):
    """One model."""
    n = df.task_id.nunique()
    assert df.model.nunique() == 1 and len(df) == n * ROWS_PER_TASK and not df.duplicated(KEY).any()
    d = df.assign(p=(df.ld > 0).astype(float), p_sigmoid=E.p_approve(df.ld))
    res = {}
    for name, (a, b) in CONTRASTS.items():
        diff = {q: {v: cube(d, v, a, q) - cube(d, v, b, q) for v in METRICS} for q in QUALITIES}
        diff["bug_minus_correct"] = {v: diff["bug"][v] - diff["correct"][v] for v in METRICS}
        res[name] = {q: {v: dict(AN.boot(x[v]), task_only=boot_task(x[v])) for v in METRICS} for q, x in diff.items()}
    cells = {f"{t}:{q}": {v: float(g[v].mean()) for v in METRICS} for (t, q), g in d.groupby(["layout", "quality"])}
    return dict(n_tasks=n, contrasts=res, cell_means=cells)


def card_flags(per):
    """per: {model: analyze_frame}. The card's line, on BUGGED code, two-way CI, one reading per metric (the card names
    LD and P and picks neither): layout = own - merged covers 0 in BOTH models; role = above 0, per model."""
    out = {}
    for v in METRICS:
        cls = {m: ci_class(r["contrasts"]["own_minus_merged"]["bug"][v]) for m, r in per.items()}
        out[v] = dict(own_minus_merged_bug=cls,
                      layout_both_models_cover_0=set(cls) == set(L.MODELS) and all(c == "covers_0" for c in cls.values()),
                      role_shown_in=[m for m, c in cls.items() if c == "above_0"],
                      below_0_in=[m for m, c in cls.items() if c == "below_0"],
                      own_minus_user_bug={m: ci_class(r["contrasts"]["own_minus_user"]["bug"][v]) for m, r in per.items()})
        # spec note: Llama's in-run own - user is new on these tasks; "layout" is only readable where there is an
        # own - user effect to decompose (CI excludes 0). Reported beside the card's flag, which is not changed.
        out[v]["own_minus_user_bug_nonzero"] = {m: c != "covers_0" for m, c in out[v]["own_minus_user_bug"].items()}
        out[v]["no_own_effect_to_decompose_in"] = [m for m, ok in out[v]["own_minus_user_bug_nonzero"].items() if not ok]
    return out


def e4_check(df, path=E4_CSV):
    """Qwen only, REPORTED: user / own LD against E4's neutral / own rows (another run, full forward, batch of 20)."""
    ref = pd.read_csv(path, dtype={"task_id": str})
    ref = ref[(ref.split == "test") & ref.arm.isin(["neutral", "own"]) & (ref.wording <= N_WORDINGS)]
    ref = ref.assign(layout=ref.arm.map({"neutral": "user", "own": "own"}))
    m = df[df.layout != "merged"].merge(ref[KEY + ["ld"]], on=KEY, suffixes=("", "_e4"), validate="one_to_one")
    assert len(m) == int((df.layout != "merged").sum()), "rows without an E4 partner"
    d = (m.ld - m.ld_e4).abs()
    w = m.pivot_table(index=["task_id", "quality", "wording"], columns="layout", values=["ld", "ld_e4"])
    dc = ((w["ld"]["own"] - w["ld"]["user"]) - (w["ld_e4"]["own"] - w["ld_e4"]["user"])).abs()   # own - user per cell
    return dict(n=len(m), max_abs=float(d.max()), mean_abs=float(d.mean()), n_over_1e3=int((d > 1e-3).sum()),
                n_sign_differs=int(((m.ld > 0) != (m.ld_e4 > 0)).sum()), own_minus_user_cells=int(len(dc)),
                own_minus_user_max_abs_diff=float(dc.max()), own_minus_user_mean_abs_diff=float(dc.mean()),
                e4_csv_sha256=L.sha_file(path),
                note="reported only: E4 is another run and another batch layout")


def analyze(res_dir=E.RES, e4_csv=E4_CSV):
    refuse_existing(analysis_path(res_dir))
    per = {}
    for m in L.MODELS:
        df = pd.read_csv(csv_path(m, res_dir), dtype={"task_id": str})
        meta = json.load(open(meta_path(m, res_dir)))
        assert L.sha_file(csv_path(m, res_dir)) == meta["csv_sha256"] and df.task_id.nunique() == meta["n_tasks_done"]
        per[m] = dict(analyze_frame(df), run=meta)
        if m == "qwen":
            per[m]["e4_csv_check"] = e4_check(df, e4_csv)
    warnings = [f"{m}: {per[m]['run']['regroup_check']['warn_text']}" for m in per if per[m]["run"]["regroup_check"]["warn"]]
    flags = card_flags(per)
    warnings += [f"{v}: own - user on bugged code covers 0 in {flags[v]['no_own_effect_to_decompose_in']}: a covering "
                 f"own - merged there is no evidence for layout" for v in METRICS if flags[v]["no_own_effect_to_decompose_in"]]
    res = dict(card="E4b", rung=0, lane="EXPLORE", warnings=warnings, models=per, flags=flags,
               regroup_check={m: per[m]["run"]["regroup_check"] for m in per},
               partial={m: per[m]["run"]["capped"] for m in per},
               boot=dict(B=AN.B, seed=AN.SEED, kind="two-way cluster task x wording, percentile (flags); task_only beside",
                         caveat="only 3 wording clusters: the wording part of the two-way interval is coarse"))
    E.write_json(analysis_path(res_dir), res)
    for m in per:
        print(warn_line(m, per[m]["run"]["regroup_check"]))
    for m, r in per.items():
        for name, c in r["contrasts"].items():
            for q, x in c.items():
                print(m, name, q, " ".join(f"{v} {x[v]['est']:+.4f} [{x[v]['ci95'][0]:+.4f}, {x[v]['ci95'][1]:+.4f}] "
                                           f"task-only [{x[v]['task_only']['ci95'][0]:+.4f}, "
                                           f"{x[v]['task_only']['ci95'][1]:+.4f}]" for v in METRICS))
    print("e4 check", json.dumps(per["qwen"]["e4_csv_check"]))
    print("CARD FLAGS", json.dumps(res["flags"], indent=1))
    for w in warnings:
        print("!" * 100 + "\nWARNING " + w + "\n" + "!" * 100)
    return res


def dry():
    out = {}
    for m in L.MODELS:
        tok = L.load_tokenizer(m)
        padded = prompts = regroup = 0
        pad = lambda toks, n: n + len(toks) * ((max(map(len, toks)) - n + 15) // 16 * 16)
        for k, it in enumerate(test_items()):
            rows = task_rows(tok, m, it)
            toks = [L.encode(tok, r["prompt"]) for r in rows]
            n = split_prefix(toks)
            padded += pad(toks, n)
            prompts += len(toks)
            if k < REGROUP_TASKS:   # same, prefix_batched, layout_fixed (main n, S) x 3, layout_own (own n, S) x 3
                regroup += 5 * pad(toks, n) + (len(toks) - 1) * n
                for t in LAYOUTS:
                    sub = [x for x, r in zip(toks, rows) if r["layout"] == t] * REGROUP_COPIES
                    regroup += pad(sub, split_prefix(sub))
        out[m] = dict(prompts=prompts, padded_tokens=padded, regroup_padded_tokens=regroup)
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
