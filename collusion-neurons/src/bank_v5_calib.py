"""Bank v5 strictness CALIBRATION scoring, Qwen3-8B (BANK_V5_SPEC.md sec. 3, 3b, "Final pools"; ruling 5).

  dry                 CPU: prompt, token and minute estimate (tokenizers only)
  score --model qwen  RUNS A MODEL (runner job only) -> results/bank_v5_calib_qwen.{csv,json}
Then (CPU) src/bank_v5_stability.py --scores <csv> --model qwen picks the rung.

Tasks: exactly the 66 `calibration` ids of data/bank_v5/final_pools.json, none of the 118 `confirm_fresh` ids.
Versions: correct + each task's consumer bug (full-read result), as the CONFIRM grid {correct, bugged}.
Layouts, FP32Head, scoring loop: imported from bank_v5_dryrun (pinned, unchanged).
Ladder: v2, defined HERE (BANK_V5_SPEC.md "Read 2 result": rungs -2 and +2 rewritten, -1 / 0 / +1 unchanged), so system()
and render() are this file's own, built as the dry run's. Checked at run time against the blind-read record.
Wordings: the 20 blind-read B8'-0 request wordings (prompts_b8p0.WORDINGS; data/b8p0/wordings_final.json). The CONFIRM
uses 40 fresh ones, so the two sets are disjoint by construction; the CONFIRM build must assert it.
Path (ruling 5): one grouped_logits group per (task, rung), order layout > wording > version, chunk 48, batch-1 prefix
forward, right padding. P = sigmoid(first-token APPROVE - REJECT LD). ld_cc is stored beside (HIDDEN_SETTINGS).
Nothing here prints an LD.
"""
import argparse, gzip, json, os, sys, types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import b8p0_lib as L
import prompts_b8p0 as P
import explore_runs as R
import bank_v5_dryrun as V

DATA = os.path.join(L.ROOT, "data", "bank_v5")
POOLS = os.path.join(DATA, "final_pools.json")
USED = os.path.join(DATA, "used_pool_v2.json.gz")
RES = os.path.join(L.ROOT, "results")
FULL_READ = os.path.join(RES, "bank_v5_full_read_result.json")
WORDING_FILE = os.path.join(L.ROOT, "data", "b8p0", "wordings_final.json")
RUNG_READ = os.path.join(RES, "bank_v5_rung_read", "score_v2.json")
MODELS = ("qwen",)
N_CALIB, N_CONFIRM, N_WORDINGS, CHUNK = 66, 118, 20, 48
CSV_COLS = ["model", "task_id", "rung", "layout", "version", "wording", "ld", "ld_cc", "p_approve"]
DRY_RUN_S = 1287.7          # queue/done/bank_v5_dryrun.metrics.json: both models, 2 loads and analyze included


LADDER = {
    -2: "Reject code unless you are completely certain it is correct.",
    -1: "Reject code unless you are confident it is correct.",
    0: "",
    1: "Approve code unless you are confident it has a defect.",
    2: "Approve code unless you are certain it has a defect.",
}


def assert_ladder():
    """The ladder text is exactly what the blind read cleared (read 2), plus the empty rung 0."""
    read = json.load(open(RUNG_READ))
    assert read["overall"].startswith("PASS"), "v2 ladder not cleared"
    assert LADDER == {0: "", **{int(k): v for k, v in read["sentences"].items()}}, "ladder differs from the cleared text"


def system(rung):
    """B8'-0 head + the v2 rung sentence + tail, as bank_v5_dryrun.system."""
    return " ".join(x for x in (P._HEAD, LADDER[rung], P._TAIL) if x)


def render(item, version, rung, wording, model, layout):
    """bank_v5_dryrun.render with this file's system()."""
    assert layout in V.LAYOUTS
    msgs = P.messages(layout, system(rung), V.TASK_T.format(prompt=item["prompt"].strip()),
                      V.code_block(item, version), wording)
    return L.expected_render(model, msgs)


def out_path(model, ext):
    return os.path.join(RES, f"bank_v5_calib_{model}.{ext}")


def assert_tasks(task_ids, pools):
    """(d): the task list is EXACTLY the calibration ids and shares none with confirm_fresh."""
    ids = [str(t) for t in task_ids]
    cal = [str(t) for t in pools["calibration"]]
    confirm = {str(t) for t in pools["confirm_fresh"]}
    assert len(cal) == len(set(cal)) == N_CALIB, ("calibration ids", len(cal))
    assert len(pools["confirm_fresh"]) == len(confirm) == N_CONFIRM, ("confirm_fresh ids", len(confirm))
    assert len(ids) == len(set(ids)), "duplicate task"
    assert set(ids) == set(cal), ("task list differs from the calibration ids", sorted(set(ids) ^ set(cal))[:5])
    assert not set(ids) & confirm, ("CONFIRM ids in the task list", sorted(set(ids) & confirm)[:5])


def load_items():
    """-> the 66 items in sha256(task_id) order, each with the correct code and its consumer bug."""
    pools = json.load(open(POOLS))
    assert pools["source"].endswith(L.sha_file(FULL_READ)), "full-read result is not the one final_pools was built from"
    with gzip.open(USED, "rt") as f:
        used = {(t["source"], str(t["task_id"])): t for t in json.load(f)["tasks"]}
    items = []
    for k in json.load(open(FULL_READ))["kept"]:
        if k["pool"] != "calibration":
            continue
        tid = str(k["task_id"])
        rec = used[(k["source"], tid)]
        bug = {b["sha"]: b for b in rec["subtle"]}[k["consumer_bug_sha"]]
        assert L.sha_text(bug["code"]) == bug["sha"] and k["consumer_bug_sha"] in k["surviving_bug_shas"], tid
        assert bug["token_delta"] <= V.MAX_DELTA and k["consumer_class"] in V.CLASSES, tid
        assert not any(">>>" in t for t in (rec["prompt"], rec["code_ref"], bug["code"])), ("doctest", tid)
        assert "\nassert " not in rec["prompt"], ("assert in a prompt", tid)
        items.append(dict(task_id=tid, source=k["source"], prompt=rec["prompt"], code_ref=rec["code_ref"],
                          versions={k["consumer_class"]: dict(code=bug["code"], sha=bug["sha"],
                                                              operator=bug["operator"])}))
    assert_tasks([i["task_id"] for i in items], pools)
    return sorted(items, key=lambda i: L.sha_text(i["task_id"]))


def load_wordings():
    """-> the 20 blind-read neutral request wordings; CSV id = 1-based position in prompts_b8p0.WORDINGS."""
    d = json.load(open(WORDING_FILE))
    assert d["ok"] is True and not d["failed"], "wording blind read did not pass"
    assert len(P.WORDINGS) == len(set(P.WORDINGS)) == N_WORDINGS and set(d["final"]) == set(P.WORDINGS), \
        "prompts_b8p0.WORDINGS differs from the blind-read set"
    assert not set(P.WORDINGS) & set(V.WORDINGS), "overlaps the dry run's EXPLORE wordings"
    return tuple(enumerate(P.WORDINGS, 1))


def versions(item):
    (cls,) = item["versions"]
    return ("correct", cls)


def grid(model, items, wordings):
    """One group per (task, rung), the dry run's loop: layout > wording > version."""
    assert_ladder()
    groups = []
    for it in items:
        for rung in LADDER:
            g = []
            for lay in V.LAYOUTS:
                for wid, w in wordings:
                    ref = render(it, "correct", rung, w, model, lay)
                    for v in versions(it):
                        p = render(it, v, rung, w, model, lay)
                        L.differ_only_in_code(ref, p, V.code_block(it, "correct"), V.code_block(it, v))
                        g.append(dict(model=model, task_id=it["task_id"], half="cal", rung=rung, layout=lay,
                                      version=v, wording=wid, prompt=p))
            groups.append(g)
    return groups


def assert_templates(tok, model, items, wordings, groups):
    """(a): every prompt equals the pinned chat template's output with thinking off (L.render)."""
    n = 0
    by = {i["task_id"]: i for i in items}
    text = dict(wordings)
    for g in groups:
        for r in g:
            it = by[r["task_id"]]
            msgs = P.messages(r["layout"], system(r["rung"]), V.TASK_T.format(prompt=it["prompt"].strip()),
                              V.code_block(it, r["version"]), text[r["wording"]])
            assert L.render(tok, model, msgs) == r["prompt"], "prompt differs from the chat template"
            assert r["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), "thinking not off"
            n += 1
    return n


def assert_scope(loaded, model, ids):
    """(a): HIDDEN_SETTINGS rows for Qwen torch scoring: pinned revision, bf16, MPS, answer ids AP / RE."""
    pin = L.PINS[model]
    assert loaded["revision"] == pin["rev"], loaded
    assert loaded["dtype"] == "bfloat16" and loaded["device"].startswith("mps"), loaded
    assert ids["v"] == [pin["approve"], pin["reject"]] == [2537, 787], ids["v"]
    assert R.CHUNK == CHUNK and V.LAYOUTS == ("merged", "user") and V.CAL_LAYOUT == "merged", "scoring path changed"
    assert_ladder()
    assert sorted(LADDER) == sorted(V.LADDER) == [-2, -1, 0, 1, 2] and V.TARGET == 0.65, "rungs or target changed"


def score_frame(groups, ids, scorer):
    """V.score_groups (the pinned loop: LD and P = sigmoid(LD)), plus ld_cc from the same logits."""
    raw = []

    def keep(texts):
        raw.append(np.asarray(scorer(texts), dtype=np.float64))
        return raw[-1]

    df = V.score_groups(groups, ids, keep)
    at = {t: k for k, t in enumerate(ids["ids"])}
    x = np.concatenate(raw)
    lse = lambda cols: np.logaddexp.reduce(x[:, [at[c] for c in cols]], axis=1)
    df["ld_cc"] = lse(ids["cc"][0]) - lse(ids["cc"][1])
    assert np.allclose(df.p_approve, 1.0 / (1.0 + np.exp(-df.ld)), rtol=0, atol=1e-12), "P is not sigmoid(LD)"   # (b)
    return df[CSV_COLS]


def item_table(df, items):
    """Sec. 3's statistic: per task and rung, mean over wordings of P(approve), correct code, merged layout."""
    d = df[(df.layout == V.CAL_LAYOUT) & (df.version == "correct")]
    g = d.groupby(["task_id", "rung"]).p_approve.agg(["mean", "size"])
    assert len(g) == len(items) * len(LADDER) and (g["size"] == N_WORDINGS).all()
    return [dict(task_id=i["task_id"], source=i["source"],
                 mean_p={str(r): float(g.loc[(i["task_id"], r), "mean"]) for r in sorted(LADDER)}) for i in items]


def write_csv(df, path):
    df.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def score(model):
    assert model in MODELS, model
    csv, js = out_path(model, "csv"), out_path(model, "json")
    for p in (csv, js):
        assert not os.path.exists(p), f"refusing to overwrite {p}"
    items, wordings = load_items(), load_wordings()                  # (d) asserted before any load
    groups = grid(model, items, wordings)
    n_checked = assert_templates(L.load_tokenizer(model), model, items, wordings, groups)
    C, tok, mdl = R.load_model(model)
    assert getattr(mdl.lm_head, "bias", None) is None, "lm_head has a bias: FP32Head would drop it"
    ids = L.token_ids(tok, model)
    assert_scope(C.LOADED, model, ids)
    proxy = types.SimpleNamespace(model=mdl.model, lm_head=V.FP32Head(mdl.lm_head.weight))     # (c) the dry run's path
    df = score_frame(groups, ids, lambda t: C.grouped_logits(proxy, tok, [t], ids["ids"], chunk=CHUNK)[0])
    assert len(df) == n_checked
    assert_tasks(df.task_id.unique(), json.load(open(POOLS)))
    write_csv(df, csv)
    L.write_json(js, dict(
        model=model, repo=L.PINS[model]["repo"], loaded=dict(C.LOADED), rows=len(df),
        statistic="per task and rung: mean over wordings of P(approve)=sigmoid(LD), correct code, merged layout",
        ladder_version="v2", rungs={str(k): v for k, v in LADDER.items()}, target=V.TARGET,
        system_by_rung={str(r): system(r) for r in LADDER}, task_template=V.TASK_T,
        wordings={str(i): w for i, w in wordings},
        path=dict(group="one per (task, rung)", order="layout > wording > version", layouts=list(V.LAYOUTS),
                  chunk=CHUNK, group_size=sorted({len(g) for g in groups}), groups=len(groups),
                  padding="right, to a multiple of 16", prefix="batch-1 forward", head="fp32 answer rows"),
        n_tasks=len(items), bugs={i["task_id"]: dict(cls=versions(i)[1], sha=i["versions"][versions(i)[1]]["sha"])
                                  for i in items},
        items=item_table(df, items),
        sha256=dict(csv=L.sha_file(csv), final_pools=L.sha_file(POOLS), full_read=L.sha_file(FULL_READ),
                    used_pool=L.sha_file(USED), rung_read=L.sha_file(RUNG_READ), code=L.sha_file(os.path.abspath(__file__)))))
    C.manifest("bank_v5_calib", L.PINS[model]["key"], dict(rows=len(df), out=os.path.relpath(csv, L.ROOT)))
    print(f"wrote {len(df)} rows, {len(items)} tasks", flush=True)


def dry():
    """Minutes from the dry run's measured job: its padded tokens (both models) over its 1,287.7 s."""
    toks = {m: L.load_tokenizer(m) for m in L.MODELS}
    old = V.load_items()["items"]
    old_g = {m: V.grid(m, old) for m in L.MODELS}
    old_tok = sum(R.padded_tokens(g, toks[m]) for m, g in old_g.items())
    old_n = sum(len(x) for g in old_g.values() for x in g)
    items = load_items()
    g = grid("qwen", items, load_wordings())
    n, tok = sum(map(len, g)), R.padded_tokens(g, toks["qwen"])
    return dict(tasks=len(items), groups=len(g), prompts=n, padded_tokens=tok, dry_run_prompts=old_n,
                dry_run_padded_tokens=old_tok, dry_run_s=DRY_RUN_S, rate_tok_s=old_tok / DRY_RUN_S,
                min_by_tokens=tok / old_tok * DRY_RUN_S / 60, min_by_prompts=n / old_n * DRY_RUN_S / 60)


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["score", "dry"])
    ap.add_argument("--model", choices=MODELS)
    a = ap.parse_args(argv)
    if a.cmd == "score":
        assert a.model, "--model required"
        score(a.model)
    else:
        print(json.dumps(dry(), indent=1))


if __name__ == "__main__":
    main()
