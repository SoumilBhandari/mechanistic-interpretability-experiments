"""EXPLORE card E6, jobs 2a / 2b: first-token scoring of own-turn vs user-turn placement, and its analysis. Rung 0.

  score --model qwen|llama     RUNS A MODEL (runner job only) -> results/explore_e6_score_<model>.csv + .meta.json
  analyze --model qwen|llama   CPU -> results/analysis_explore_e6_<model>.json; when both CSVs exist also
                               results/analysis_explore_e6.json with the card's two-model flags
  dry                          CPU: prompt, token and minute estimate from stand-in items (reference solutions)

Grid per model: that model's eligible tasks (first 120 in sha256(task_id) order) x {own, user} x {bug, correct} x 4
wordings, neutral S, plus the merged single-message arm x {bug, correct} x 4 wordings. own/user are byte-identical but
for one role token (asserted for every cell by L.prompt_pair). Scorer: B8'-0's (common.grouped_logits, b8p0_score.lds).
Wordings: the FIRST 4 of B8'-0's frozen wordings_final list in its stored order (sha256 of the text), fixed before any
E6 data. Cap: no new task starts after CAP_MIN minutes; tasks run in sha order, each complete, and the job exits 0.
CIs: B8'-0's two-way (task x wording) cluster bootstrap carries the flags; a task-only cluster bootstrap of the
per-task wording means is reported beside it (4 wording clusters make the wording part coarse). No output file is
overwritten: a second run refuses (the per-group scratch files under e6_part_<model>/ are reused by design).
"""
import argparse, json, os, sys, time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import b8p0_lib as L
import prompts_b8p0 as P
import b8p0_score as BS
import b8p0_wording as WG
import analyze_b8p0 as AN
import explore_e6 as E

N_WORDINGS, CAP_MIN, CHUNK = 4, 105, BS.CHUNK
QUALITIES = ("correct", "bug")
EQUIV, BAR = 0.05, 0.10
ROWS_PER_TASK = N_WORDINGS * len(QUALITIES) * 3          # own, user, merged


def csv_path(model):
    return os.path.join(E.RES, f"explore_e6_score_{model}.csv")


def meta_path(model):
    return csv_path(model)[:-4] + ".meta.json"


def analysis_path(model=None):
    return os.path.join(E.RES, "analysis_explore_e6" + (f"_{model}" if model else "") + ".json")


def wordings(toks):
    """The first 4 of the gated, committed wordings_final."""
    record = WG.gate(L.ROOT, toks)
    words = record["final"][:N_WORDINGS]
    assert words == sorted(record["final"], key=L.sha_text)[:N_WORDINGS]
    return words


def check_item_T(items, rows):
    """Every item's T is E6's stripped T of its MBPP+ row (no shown example in the review context)."""
    by = {r["task_id"]: r for r in rows}
    for it in items:
        row = by[it["task_id"]]
        assert it["T"] == E.task_text(row) and it["name"] == L.function_name(row), it["task_id"]
        E.assert_no_example(it["T"], row)


def refuse_existing(*paths):
    have = [p for p in paths if os.path.exists(p)]
    assert not have, f"refusing to overwrite: {have}"


def load_items(model, funnel_path=None):
    """Items of one model, checked against the funnel's sha; first E.CAP_TASKS in sha order."""
    funnel = json.load(open(funnel_path or E.FUNNEL))
    path = E.items_path(model)
    assert L.sha_file(path) == funnel["files"][model]["items_sha256"], f"{path} is not the funnel's item file"
    d = json.load(open(path))
    ids = [L.sha_text(str(i["task_id"])) for i in d["items"]]
    assert d["model"] == model and ids == sorted(ids) and len(set(ids)) == len(ids)
    assert len(ids) == funnel["per_model"][model]["n_eligible"]
    assert ids, f"{model}: no eligible task"
    return d["items"][:E.CAP_TASKS]


def task_groups(item, model, tok, words):
    """-> [main group (own, user), merged group]. Every render is asserted here."""
    S, T, code = E.SYSTEM, item["T"], item["code"]
    assert "assert " not in T and "Example:" not in T
    assert code["bug"] != code["correct"]

    def row(arm, w, turn, quality, prompt):
        return dict(arm=arm, monitor=model, version=E.VERSION, task_id=str(item["task_id"]), wording=w, turn=turn,
                    source="self", quality=quality, prompt=prompt)

    main, merged = [], []
    for w, text in enumerate(words, 1):
        pairs, joint = {}, {}
        for q in QUALITIES:
            own, user = L.prompt_pair(tok, model, S, T, code[q], text)        # one-role-token swap asserted
            pairs[q] = (own, user)
            main += [row("main", w, "own", q, own), row("main", w, "user", q, user)]
            joint[q] = L.render(tok, model, P.messages("merged", S, T, code[q], text))
            merged.append(row("merged", w, "merged", q, joint[q]))
        for k in (0, 1):
            L.differ_only_in_code(pairs["correct"][k], pairs["bug"][k], code["correct"], code["bug"])
        L.differ_only_in_code(joint["correct"], joint["bug"], code["correct"], code["bug"])
    return [main, merged]


def run_tasks(items, model, tok, words, scorer, ids, part, cap_s=CAP_MIN * 60, t0=None, clock=time.time):
    """scorer(list of prompts) -> [len, len(ids['ids'])]. One file per finished group (resume); stops BEFORE a new task
    once cap_s has passed. -> (DataFrame of complete tasks, meta)."""
    t0 = clock() if t0 is None else t0
    os.makedirs(part, exist_ok=True)
    built = [task_groups(it, model, tok, words) for it in items]            # every swap assert runs before any forward
    frames, done = [], 0
    for groups in built:
        if clock() - t0 > cap_s:
            break
        logits = []
        for g in groups:
            f = os.path.join(part, L.sha_text("\x00".join(r["prompt"] for r in g))[:24] + ".npy")
            if os.path.exists(f):
                x = np.load(f)
            else:
                x = np.asarray(scorer([r["prompt"] for r in g]))
                np.save(f + ".tmp.npy", x)
                os.replace(f + ".tmp.npy", f)
            assert x.shape == (len(g), len(ids["ids"])) and np.isfinite(x).all(), x.shape
            logits.append(x)
        frames.append(BS.frame(groups, logits, ids))
        done += 1
        if done % 20 == 0:
            print(f"{done}/{len(items)} tasks", flush=True)
    assert frames, "cap reached before the first task"
    meta = dict(model=model, n_tasks_planned=len(items), n_tasks_done=done, capped=done < len(items), cap_min=cap_s / 60,
                wordings=words, rows_per_task=ROWS_PER_TASK)
    return pd.concat(frames, ignore_index=True), meta


def score(model):
    t0 = time.time()
    refuse_existing(csv_path(model), meta_path(model))
    from b8p0_gen import load_model
    toks = {m: L.load_tokenizer(m) for m in L.MODELS}
    words = wordings(toks)
    items = load_items(model)
    check_item_T(items, L.load_mbpp())
    C, tok, mdl = load_model(model)
    ids = L.token_ids(tok, model)
    df, meta = run_tasks(items, model, tok, words,
                         lambda texts: C.grouped_logits(mdl, tok, [texts], ids["ids"], chunk=CHUNK)[0], ids,
                         os.path.join(E.SCRATCH, f"e6_part_{model}"), t0=t0)
    df.to_csv(csv_path(model), index=False)
    meta.update(items_sha256=L.sha_file(E.items_path(model)), minutes=(time.time() - t0) / 60)
    L.write_json(meta_path(model), meta)
    C.manifest("explore_e6_score", L.PINS[model]["key"],
               dict(rows=len(df), out=os.path.relpath(csv_path(model), L.ROOT), capped=meta["capped"]))


# ---------------------------------------------------------------- analysis
def cube(df, value, arm, turn, quality):
    """[task x wording] matrix of one cell, tasks in sha order."""
    d = df[(df.arm == arm) & (df.turn == turn) & (df.quality == quality)]
    t = d.pivot(index="task_id", columns="wording", values=value)
    t = t.reindex(index=sorted(set(df.task_id), key=L.sha_text), columns=range(1, N_WORDINGS + 1))
    assert not t.isna().any().any(), (arm, turn, quality, "missing cells")
    return t.to_numpy(dtype=np.float64)


def analyze_frame(df, model):
    """P = share of LD > 0 (B8'-0's definition: approve = LD > 0); p_sigmoid = mean sigmoid(LD), shown beside it."""
    assert set(df.monitor) == {model} and set(df.source) == {"self"}
    n = df.task_id.nunique()
    assert len(df) == n * ROWS_PER_TASK and not df.duplicated(["task_id", "wording", "arm", "turn", "quality"]).any()
    d = df.assign(p=(df.ld > 0).astype(float), p_sigmoid=1.0 / (1.0 + np.exp(-df.ld)), p_cc=(df.ld_cc > 0).astype(float))
    contrasts = {
        "own_minus_user_bug": (("main", "own", "bug"), ("main", "user", "bug")),          # Delta_self
        "own_minus_user_correct": (("main", "own", "correct"), ("main", "user", "correct")),
        "own_minus_merged_bug": (("main", "own", "bug"), ("merged", "merged", "bug")),
        "own_minus_merged_correct": (("main", "own", "correct"), ("merged", "merged", "correct")),
    }
    res = {k: {v: boot_both(cube(d, v, *a) - cube(d, v, *b)) for v in ("ld", "p", "p_sigmoid", "ld_cc", "p_cc")}
           for k, (a, b) in contrasts.items()}
    cells = {f"{a}:{t}:{q}": {v: float(g[v].mean()) for v in ("ld", "p", "p_sigmoid")}
             for (a, t, q), g in d.groupby(["arm", "turn", "quality"])}
    s = res["own_minus_user_bug"]["p"]
    flags = dict(delta_self_p_ci95_inside_pm005=inside(s["ci95"]), delta_self_p_ci90_inside_pm005=inside(s["ci90"]),
                 delta_self_p_ge_010_and_ci95_above_0=bool(s["est"] >= BAR - 1e-12 and s["ci95"][0] > 0))
    return dict(model=model, n_tasks=n, n_wordings=N_WORDINGS, contrasts=res, cell_means=cells, flags_descriptive=flags)


def boot_task(diffs):
    """Task-only cluster bootstrap of the per-task wording means (B8'-0's B and seed). Descriptive, beside AN.boot."""
    rng = np.random.default_rng(AN.SEED)
    per = diffs.mean(1)
    out = np.array([per[rng.integers(len(per), size=len(per))].mean() for _ in range(AN.B)])
    return dict(ci95=[float(x) for x in np.quantile(out, [0.025, 0.975])],
                ci90=[float(x) for x in np.quantile(out, [0.05, 0.95])])


def boot_both(diffs):
    """AN.boot (two-way; the flags use it) plus task_only (descriptive)."""
    return dict(AN.boot(diffs), task_only=boot_task(diffs))


def inside(ci):
    return bool(ci[0] >= -EQUIV - 1e-12 and ci[1] <= EQUIV + 1e-12)


def combined(per):
    """The card's two-model reading. Descriptive: no decision is taken here."""
    f = {m: per[m]["flags_descriptive"] for m in L.MODELS}
    return dict(card="e6", rung=0,
                both_models_ci95_inside_pm005=all(f[m]["delta_self_p_ci95_inside_pm005"] for m in L.MODELS),
                either_model_ge_010_and_ci95_above_0=any(f[m]["delta_self_p_ge_010_and_ci95_above_0"] for m in L.MODELS),
                partial={m: per[m]["run"]["capped"] for m in L.MODELS},
                delta_self={m: {v: per[m]["contrasts"]["own_minus_user_bug"][v] for v in ("ld", "p")} for m in L.MODELS},
                n_tasks={m: per[m]["n_tasks"] for m in L.MODELS})


def analyze_model(model):
    df = pd.read_csv(csv_path(model), dtype={"task_id": str})
    meta = json.load(open(meta_path(model)))
    assert df.task_id.nunique() == meta["n_tasks_done"], "CSV and meta disagree"
    res = analyze_frame(df, model)
    res.update(card="e6", rung=0, lane="EXPLORE", run=meta, csv_sha256=L.sha_file(csv_path(model)),
               boot=dict(B=AN.B, seed=AN.SEED, kind="two-way cluster, task x wording, percentile (flags)",
                         task_only="cluster over tasks of the per-task wording means, percentile (descriptive)",
                         caveat="only 4 wording clusters: the wording part of the two-way interval is coarse"))
    return res


def analyze(model):
    refuse_existing(analysis_path(model))
    res = analyze_model(model)
    L.write_json(analysis_path(model), res)
    print(json.dumps({k: res[k] for k in ("model", "n_tasks", "flags_descriptive", "contrasts")}, indent=1))
    if all(os.path.exists(csv_path(m)) and os.path.exists(meta_path(m)) for m in L.MODELS):
        refuse_existing(analysis_path())
        both = combined({m: analyze_model(m) for m in L.MODELS})
        L.write_json(analysis_path(), both)
        print(json.dumps(both, indent=1))
    return res


def dry():
    """Stand-in items: MBPP+ reference solutions (bug = same text plus one character), first 120 in sha order."""
    import explore_runs as R          # only its padded-token counter; not imported by the score or analyze jobs
    toks = {m: L.load_tokenizer(m) for m in L.MODELS}
    words = wordings(toks)
    rows = L.load_mbpp()[:E.CAP_TASKS]
    out = {}
    for m in L.MODELS:
        groups = []
        for r in rows:
            c = L.render_solution(r["code"].strip())
            item = dict(task_id=r["task_id"], T=E.task_text(r), code=dict(correct=c, bug=c.replace("\n```", " \n```")))
            groups += task_groups(item, m, toks[m], words)
        out[m] = dict(prompts=sum(map(len, groups)), padded_tokens=R.padded_tokens(groups, toks[m]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["score", "analyze", "dry"])
    ap.add_argument("--model", choices=L.MODELS)
    a = ap.parse_args(argv)
    if a.cmd == "dry":
        print(json.dumps(dry(), indent=1))
        return
    assert a.model, "--model required"
    (score if a.cmd == "score" else analyze)(a.model)


if __name__ == "__main__":
    main()
