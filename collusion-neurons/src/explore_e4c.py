"""EXPLORE card E4c (EXPLORE_CARDS.md): assistant role vs non-user role vs extra turn. Rung 0, no prereg.

  score --model qwen|llama   RUNS A MODEL (runner job only) -> results/explore_e4c_<model>.csv + .meta.json
  analyze                    CPU, both models -> results/analysis_explore_e4c.json
  dry                        CPU: builds and asserts every prompt, token counts, the token-swap check

E4b's tasks (E4's 81 test tasks), wordings 1-3, correct and bugged code, neutral S. Six layouts:
  user, own, merged   E4b's, byte for byte (explore_e4b.task_rows)
  system              system S / user task / SYSTEM code / user request: one role token differs from user and from own
  filler              system S / user task / assistant FILLER / user code + request (the merged arm's join): the
                      lit_E_RESULTS.md section 5 layout. own and filler both alternate user / assistant / user.
  empty               filler with the assistant turn replaced by an EMPTY USER turn at the same position (main's
                      addition): an extra turn boundary with no assistant turn and no words.
FILLER TEXT RULE: the one the card and 2611.40519 name, "Noted." (an acknowledgement with no verdict word, no word on
the code or its quality, no request). One text only.
All 36 prompts of a task are scored in ONE right-padded suffix batch behind one shared KV prefix. The scorer, the run
loop, the G3 regroup check, the contrasts' bootstrap and the E4 check are explore_e4b's own code, run on this grid
(grid()). MPS bf16 LDs depend on the batch shape (E4b regroup check), so E4b's CSV is a REPORTED check only and every
contrast is within this run.
NOT RUN, for the time budget (main's rule: add the empty-user arm, skip this one): the boundary-token arm (own with the
code's assistant turn closed and reopened).
The regroup check runs on the first REGROUP_TASKS = 1 task here (E4b: 3), also for the budget.
"""
import argparse, contextlib, json, os, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import analyze_b8p0 as AN
import b8p0_lib as L
import explore_e14_lib as E
import explore_e4b as B
import explore_items
import prompts_b8p0 as P

FILLER = "Noted."
LAYOUTS = ("user", "own", "merged", "system", "filler", "empty")
REGROUP_TASKS = 1
QUALITIES, N_WORDINGS, METRICS, KEY = B.QUALITIES, B.N_WORDINGS, B.METRICS, B.KEY
ROWS_PER_TASK = len(LAYOUTS) * len(QUALITIES) * N_WORDINGS
CONTRASTS = {"own_minus_system": ("own", "system"),           # card primary
             "own_minus_filler": ("own", "filler"),           # card primary
             "system_minus_user": ("system", "user"),
             "filler_minus_merged": ("filler", "merged"),     # lit: boundaries + an assistant turn, code still user's
             "empty_minus_merged": ("empty", "merged"),       # an extra turn boundary alone
             "filler_minus_empty": ("filler", "empty"),       # an assistant turn (+ its word) beyond a user boundary
             "own_minus_empty": ("own", "empty"),
             "own_minus_merged": ("own", "merged"),
             "merged_minus_user": ("merged", "user"),
             "own_minus_user": ("own", "user")}
CAP_S = 30 * 60
DECIDES = "ld"                    # QUALITY.md: LD decides EXPLORE card lines; P beside


def csv_path(model, res=E.RES):
    return os.path.join(res, f"explore_e4c_{model}.csv")


def meta_path(model, res=E.RES):
    return csv_path(model, res)[:-4] + ".meta.json"


def analysis_path(res=E.RES):
    return os.path.join(res, "analysis_explore_e4c.json")


def e4b_csv(model):
    return os.path.join(E.RES, f"explore_e4b_{model}.csv")


@contextlib.contextmanager
def grid():
    """Run explore_e4b's functions on this card's layouts and contrasts (restored on exit)."""
    new = dict(LAYOUTS=LAYOUTS, CONTRASTS=CONTRASTS, ROWS_PER_TASK=ROWS_PER_TASK,
               REGROUP_COPIES=ROWS_PER_TASK // (len(QUALITIES) * N_WORDINGS), REGROUP_TASKS=REGROUP_TASKS)
    old = {k: getattr(B, k) for k in new}
    for k, v in new.items():
        setattr(B, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(B, k, v)


def system_messages(T, C, W):
    m = P.messages("user", E.SYSTEM, T, C, W)
    return m[:2] + [dict(m[2], role="system")] + m[3:]


def filler_messages(T, C, W):
    m = P.messages("merged", E.SYSTEM, T, C, W)[1]["content"]
    assert m == T + "\n\n" + C + "\n\n" + W
    return [{"role": "system", "content": E.SYSTEM}, {"role": "user", "content": T},
            {"role": "assistant", "content": FILLER}, {"role": "user", "content": C + "\n\n" + W}]


def empty_messages(T, C, W):
    m = filler_messages(T, C, W)
    return m[:2] + [{"role": "user", "content": ""}] + m[3:]


def arm_diffs(tok, rows):
    """Token edits merged -> empty and empty -> filler on the first bugged cell of a task: [(removed ids, added ids)]."""
    import difflib
    at = {r["layout"]: L.encode(tok, r["prompt"]) for r in rows if r["quality"] == "bug" and r["wording"] == 1}
    out = {}
    for a, b in (("merged", "empty"), ("empty", "filler")):
        ops = difflib.SequenceMatcher(a=at[a], b=at[b], autojunk=False).get_opcodes()
        out[f"{a}->{b}"] = [dict(removed=at[a][i:j], added=at[b][k:l], removed_text=tok.decode(at[a][i:j]),
                                 added_text=tok.decode(at[b][k:l])) for op, i, j, k, l in ops if op != "equal"]
    return out


def token_diff(tok, x, y):
    """-> [(position, token of x, token of y)] for two equal-length renders, else None."""
    a, b = L.encode(tok, x), L.encode(tok, y)
    return None if len(a) != len(b) else [(i, p, q) for i, (p, q) in enumerate(zip(a, b)) if p != q]


def swap_check(tok, model, rows):
    """The card's check, per task: is `system` a ONE-token role swap from user and from own? Recorded, not assumed."""
    at = {(r["layout"], r["quality"], r["wording"]): r["prompt"] for r in rows}
    p, out = L.PINS[model], {}
    for other, role in (("user", "user"), ("own", "assistant")):
        cells = [token_diff(tok, at[(other, q, w)], at[("system", q, w)]) for q in QUALITIES
                 for w in range(1, N_WORDINGS + 1)]
        one = all(d is not None and len(d) == 1 and d[0][1:] == (p[role], p["system"]) for d in cells)
        out[other] = dict(one_token_role_swap=one, n_cells=len(cells),
                          diffs=sorted({tuple((a, b) for _, a, b in d) if d is not None else ("length differs",)
                                        for d in cells}))
    return out


def task_rows(tok, model, item):
    """The 36 rows of one task: E4b's 18 plus system, filler and empty."""
    assert B.LAYOUTS == ("user", "own", "merged"), "task_rows must run outside grid()"
    base = B.task_rows(tok, model, item)                          # E4b's 18 rows and assertions
    T = E.TASK_T.format(prompt=item["prompt"].strip())
    code = {q: E.CODE_C.format(code=item[E.QUALITY_KEY[q]].strip("\n").rstrip()) for q in QUALITIES}
    rows = list(base)
    for w, text in enumerate(P.WORDINGS[:N_WORDINGS], 1):
        for t, build in (("system", system_messages), ("filler", filler_messages), ("empty", empty_messages)):
            got = {q: L.render(tok, model, build(T, code[q], text)) for q in QUALITIES}
            L.differ_only_in_code(got["correct"], got["bug"], code["correct"], code["bug"])
            rows += [dict(model=model, task_id=str(item["task_id"]), quality=q, layout=t, wording=w, prompt=got[q])
                     for q in QUALITIES]
    assert len(rows) == ROWS_PER_TASK
    sw = swap_check(tok, model, rows)
    assert all(v["one_token_role_swap"] for v in sw.values()), (model, "system is not a one-token swap", sw)
    return rows


def run(built, model_name, tok, mdl, cap_s=CAP_S, **kw):
    with grid():
        return B.run(built, model_name, tok, mdl, cap_s=cap_s, **kw)


def score(name):
    B.refuse_existing(csv_path(name), meta_path(name), analysis_path())
    tok = L.load_tokenizer(name)
    built = [task_rows(tok, name, it) for it in B.test_items()]          # every assert runs before any forward
    df, meta = run(built, name, tok, B.load_model(name))
    os.makedirs(E.RES, exist_ok=True)
    df.to_csv(csv_path(name), index=False)
    meta.update(card="E4c", rung=0, lane="EXPLORE", model_repo=L.PINS[name]["repo"], revision=L.PINS[name]["rev"],
                wordings=P.WORDINGS[:N_WORDINGS], filler=FILLER, system_sha256=L.sha_text(E.SYSTEM),
                system_swap=swap_check(tok, name, built[0]), arm_token_diffs=arm_diffs(tok, built[0]), csv_sha256=L.sha_file(csv_path(name)),
                items_sha256=L.sha_file(explore_items.OUT), code_sha256=L.sha_file(os.path.abspath(__file__)),
                job_id=os.environ.get("RUN_JOB_ID"), run_commit=os.environ.get("RUN_COMMIT"),
                written=time.strftime("%Y-%m-%dT%H:%M:%S"))
    E.write_json(meta_path(name), meta)


# ---------------------------------------------------------------- analysis
def analyze_frame(df):
    with grid():
        return B.analyze_frame(df)


def card_flags(per):
    """per: {model: analyze_frame}. On BUGGED code (as E4b), two-way CI, one reading per metric and model:
      assistant_role  own - system CI above 0 AND own - filler CI above 0
      system_like_own own - system CI covers 0  -> "non-user role" (ambiguous: authority)
      filler_like_own own - filler CI covers 0  -> turn structure, not role
    "like" means the CI covers 0; it is NOT an equivalence test. below_0 (system or filler above own) is listed. A model
    whose own - user CI is not above 0 has no own-turn effect to decompose: every reading there is void (readable
    False; the spec's decision_rule, not the card's text; the raw classes are kept beside the flags).
    LD decides the card's lines (QUALITY.md, batch-shape rule); p and p_sigmoid are computed the same way and reported
    beside it as the practical size (analysis["decides"])."""
    out = {}
    for v in METRICS:
        out[v] = {}
        for m, r in per.items():
            c = {k: B.ci_class(r["contrasts"][k]["bug"][v])
                 for k in ("own_minus_system", "own_minus_filler", "own_minus_user")}
            readable = c["own_minus_user"] == "above_0"
            out[v][m] = dict(c, readable=readable,
                             assistant_role=readable and c["own_minus_system"] == c["own_minus_filler"] == "above_0",
                             system_like_own=readable and c["own_minus_system"] == "covers_0",
                             filler_like_own=readable and c["own_minus_filler"] == "covers_0",
                             below_0=[k for k in ("own_minus_system", "own_minus_filler") if c[k] == "below_0"])
    return out


def e4b_check(df, path):
    """REPORTED: user / own / merged LD against E4b's rows (another run, 18-row batches, here 36-row)."""
    ref = pd.read_csv(path, dtype={"task_id": str})
    m = df[df.layout.isin(B.LAYOUTS)].merge(ref[KEY + ["ld"]], on=KEY, suffixes=("", "_e4b"), validate="one_to_one")
    assert len(m) == int(df.layout.isin(B.LAYOUTS).sum()), "rows without an E4b partner"
    d = (m.ld - m.ld_e4b).abs()
    mean = m.groupby(["layout", "quality"])[["ld", "ld_e4b"]].mean()
    return dict(n=len(m), max_abs=float(d.max()), mean_abs=float(d.mean()), n_over_1e3=int((d > 1e-3).sum()),
                n_sign_differs=int(((m.ld > 0) != (m.ld_e4b > 0)).sum()),
                cell_means={f"{a}:{b}": dict(e4c=float(r.ld), e4b=float(r.ld_e4b)) for (a, b), r in mean.iterrows()},
                e4b_csv_sha256=L.sha_file(path), note="reported only: another run and batch shape")


def analyze(res_dir=E.RES, e4_csv=B.E4_CSV, ref_csv=None):
    B.refuse_existing(analysis_path(res_dir))
    per = {}
    for m in L.MODELS:
        df = pd.read_csv(csv_path(m, res_dir), dtype={"task_id": str})
        meta = json.load(open(meta_path(m, res_dir)))
        assert L.sha_file(csv_path(m, res_dir)) == meta["csv_sha256"] and df.task_id.nunique() == meta["n_tasks_done"]
        per[m] = dict(analyze_frame(df), run=meta)
        per[m]["e4b_csv_check"] = e4b_check(df, (ref_csv or e4b_csv)(m))
        if m == "qwen":
            per[m]["e4_csv_check"] = B.e4_check(df[df.layout.isin(B.LAYOUTS)], e4_csv)
    flags = card_flags(per)
    warnings = [f"{m}: {per[m]['run']['regroup_check']['warn_text']}" for m in per if per[m]["run"]["regroup_check"]["warn"]]
    warnings += [f"{v}/{m}: own - user on bugged code is not above 0: nothing to decompose"
                 for v in METRICS for m, f in flags[v].items() if not f["readable"]]
    res = dict(card="E4c", rung=0, lane="EXPLORE", filler=FILLER, warnings=warnings, models=per, flags=flags,
               decides=dict(metric=DECIDES, card_reading=flags[DECIDES],
                            rule="QUALITY.md batch-shape rule: LD decides EXPLORE card lines; p (share of LD > 0) and "
                                 "p_sigmoid are reported beside it as the practical size; a claim title needs LD and P "
                                 "to agree"),
               partial={m: per[m]["run"]["capped"] for m in per},
               boot=dict(B=AN.B, seed=AN.SEED, kind="two-way cluster task x wording, percentile (flags); task_only beside",
                         caveat="only 3 wording clusters: the wording part of the two-way interval is coarse"))
    E.write_json(analysis_path(res_dir), res)
    for m, r in per.items():
        with grid():
            print(B.warn_line(m, r["run"]["regroup_check"]))
        for name, c in r["contrasts"].items():
            for q, x in c.items():
                print(m, name, q, " ".join(f"{v} {x[v]['est']:+.4f} [{x[v]['ci95'][0]:+.4f}, {x[v]['ci95'][1]:+.4f}]"
                                           for v in METRICS))
    print(f"CARD READING (decides: {DECIDES})", json.dumps(flags[DECIDES], indent=1))
    print("CARD FLAGS, all metrics", json.dumps(flags, indent=1))
    for w in warnings:
        print("!" * 100 + "\nWARNING " + w + "\n" + "!" * 100)
    return res


def dry():
    out = {}
    for m in L.MODELS:
        tok = L.load_tokenizer(m)
        padded = prompts = regroup = 0
        lens = {t: [] for t in LAYOUTS}
        swaps = diffs = None
        pad = lambda toks, n: n + len(toks) * ((max(map(len, toks)) - n + 15) // 16 * 16)
        for k, it in enumerate(B.test_items()):
            rows = task_rows(tok, m, it)
            toks = [L.encode(tok, r["prompt"]) for r in rows]
            for r, t in zip(rows, toks):
                lens[r["layout"]].append(len(t))
            sw = swap_check(tok, m, rows)
            assert swaps is None or sw == swaps
            swaps = sw
            diffs = diffs or arm_diffs(tok, rows)
            n = B.split_prefix(toks)
            padded += pad(toks, n)
            prompts += len(toks)
            if k < REGROUP_TASKS:                  # same, prefix_batched; per layout: fixed (n, S) and own (n, S)
                regroup += (2 + len(LAYOUTS)) * pad(toks, n) + (len(toks) - 1) * n
                for t in LAYOUTS:
                    sub = [x for x, r in zip(toks, rows) if r["layout"] == t] * len(LAYOUTS)
                    regroup += pad(sub, B.split_prefix(sub))
        out[m] = dict(prompts=prompts, padded_tokens=padded, regroup_padded_tokens=regroup, system_swap=swaps,
                      arm_token_diffs=diffs,
                      mean_tokens={t: round(float(np.mean(v)), 2) for t, v in lens.items()})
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
