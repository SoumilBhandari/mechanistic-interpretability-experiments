"""EXPLORE card "E9: readout decode-check batch" (EXPLORE_CARDS.md; files named explore_e8_*, renamed pre-data). Rung 0,
no prereg, not a CONFIRM.

  score --family e7|e4bc|e6|e4dc --model qwen|llama   RUNS A MODEL (runner job only)
                                        -> results/explore_e8_<family>_<model>.csv, then .json
  analyze --family f --model m          CPU: rebuilds the .json from the CSV if the job scored but did not write it
  dry --family f --model m              CPU: builds the sample, asserts prompts and token counts (tokenizer only)

Does the generated verdict word agree with the first-token readout on the prompts earlier cards scored? Each family is
scored by ITS OWN scorer, imported unchanged, then decoded greedily from that forward's KV cache:
  e7    explore_e7_patch.forward: one unpadded batch of exactly 13 rows, copies of (user, own) as E7 / E7b / E7c, or of
        (user, system, own) as E7d (the system row only). UNPATCHED baselines only.
  e4bc  explore_e4b.group_ld: shared prefix, one right-padded suffix batch per task (E4b: 18 rows; E4c: 36 rows)
  e6    common.grouped_logits: E6's two groups per task (own+user: 16 rows; merged: 8 rows)
  e4dc  explore_e4d's batch-1 path through explore_e4f.Decoder (which re-runs D.score_rows and asserts bit equality)
The scorers return no KV cache, so the batched paths capture the scorer's last inner-model forward with a hook (use_cache
forced on) and continue from it. The LD of the hooked call must be within LD_GATE of an unhooked call on the same batch.
Pass rule: explore_e4f.continuation_check (the decoded word matches the word its own first generated token begins).
The run log holds progress only, never LD or a verdict. Generated text is stored as data and never executed.
"""
import argparse, contextlib, json, os, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(os.path.dirname(HERE), "scripts"))
import numpy as np
import pandas as pd
import b8p0_lib as L
import common as CM
import explore_e14_lib as E
import explore_e4b as B
import explore_e4c as C
import explore_e4d as D
import explore_e4f as F
import explore_e6 as E6
import explore_e6_score as S6
import explore_e7_patch as E7
import explore_e7d as S7d
import explore_items
import prompts_b8p0 as P

FAMILIES = {"e7": ("qwen",), "e4bc": L.MODELS, "e6": L.MODELS, "e4dc": L.MODELS}
CAP_ROWS = 200
# no new unit starts after this many in-job seconds (an incomplete sample cannot pass). e7: 4 thirteen-row forwards per cell
CAP_S = dict(e7=45 * 60, e4bc=20 * 60, e6=20 * 60, e4dc=20 * 60)
LD_GATE = E7.RESTART_TOL        # 1e-3: hooked (decoding) forward against the unhooked scorer call on the same batch
NOT_ANSWER_MAX = 0.01           # card's status rule, not the pass rule
E7_ARMS = ("user", "system", "own")
KEY = ["path", "task_id", "quality", "layout", "wording"]
LABEL = "EXPLORE (rung 0), not a CONFIRM"
E4D_ARMS = {m: D.ARMS[m] for m in L.MODELS}


def path_of(family, model, ext, res=None):
    return os.path.join(res or E.RES, f"explore_e8_{family}_{model}.{ext}")


# ---------------------------------------------------------------- sample
def pick(n_tasks, rows_per_task, n_wordings, cap=CAP_ROWS):
    """The one sampling rule: the first N tasks of the family's task order; task i takes wording index i mod W and every
    arm (and quality) of the family; N = floor(cap / rows per task). -> [(task index, wording index)]."""
    n = cap // rows_per_task
    assert 0 < n <= n_tasks, ("not enough tasks for the sample", n, n_tasks)
    return [(i, i % n_wordings) for i in range(n)]


def key(path, r_task, quality, layout, wording):
    return dict(path=path, task_id=str(r_task), quality=quality, layout=layout, wording=int(wording))


def plan_e4dc(tok, model, items, cap=CAP_ROWS):
    """One unit per sampled row: E4d's correct-code rows, wording ids 4..20."""
    arms, units = E4D_ARMS[model], []
    for i, wi in pick(len(items), len(arms), len(D.WORDINGS), cap):
        rows = [r for r in D.task_rows(tok, model, items[i], wordings=(D.WORDINGS[wi],)) if r["quality"] == "correct"]
        assert [r["layout"] for r in rows] == list(arms)
        units += [dict(kind="batch1", ids=L.encode(tok, r["prompt"]),
                       take=[(0, key("e4d", r["task_id"], "correct", r["layout"], r["wording"]))]) for r in rows]
    return units


def plan_e4bc(tok, model, items, cap=CAP_ROWS):
    """E4b's part and E4c's part. A unit is the task's WHOLE original batch; only the sampled wording is recorded.
    Rows per task: 3 layouts x 2 qualities (E4b), 6 x 2 (E4c). The cap is split 56 / 144 -> 9 and 12 tasks."""
    units = []
    for path, build, layouts, share in (("e4b", B.task_rows, B.LAYOUTS, cap * 28 // 100),
                                        ("e4c", C.task_rows, C.LAYOUTS, cap - cap * 28 // 100)):
        for i, wi in pick(len(items), len(layouts) * len(B.QUALITIES), B.N_WORDINGS, share):
            rows = build(tok, model, items[i])
            take = [(j, key(path, r["task_id"], r["quality"], r["layout"], r["wording"]))
                    for j, r in enumerate(rows) if r["wording"] == wi + 1]
            units.append(dict(kind="group_ld", toks=[L.encode(tok, r["prompt"]) for r in rows], take=take))
    return units


def plan_e6(tok, model, items, words, cap=CAP_ROWS):
    """items: E6's eligible items in its order. Two units per task: E6's main (own, user) and merged groups."""
    units = []
    for i, wi in pick(len(items), 3 * len(S6.QUALITIES), len(words), cap):
        for g in S6.task_groups(items[i], model, tok, words):
            take = [(j, key("e6", r["task_id"], r["quality"], r["turn"], r["wording"]))
                    for j, r in enumerate(g) if r["wording"] == wi + 1]
            units.append(dict(kind="grouped", texts=[r["prompt"] for r in g], take=take))
    return units


def plan_e7(tok, items, cap=CAP_ROWS):
    """Bugged code, wordings 1-3. Two units per task: E7's (user, own) 13-row forward and E7d's (user, system, own) one
    (its system row). `take` gives the prompt index inside the forward."""
    units = []
    for i, wi in pick(len(items), len(E7_ARMS), E7.N_WORDINGS, cap):
        it, text = items[i], E.P.WORDINGS[wi]
        (u, s, o), _ = S7d.triple(tok, it, text)
        k = lambda arm: key("e7", it["task_id"], "bug", arm, wi + 1)
        units.append(dict(kind="e7", prompts=[u, o], take=[(0, k("user")), (1, k("own"))]))
        units.append(dict(kind="e7", prompts=[u, s, o], take=[(1, k("system"))]))
    return units


def planned_rows(units):
    return sum(len(u["take"]) for u in units)


def unit_tokens(unit):
    """{(path, task, quality, layout, wording): prompt tokens} of a unit's sampled rows."""
    out = {}
    for j, k in unit["take"]:
        if unit["kind"] == "batch1":
            n = len(unit["ids"])
        elif unit["kind"] == "group_ld":
            n = len(unit["toks"][j])
        elif unit["kind"] == "grouped":
            n = None
        else:
            n = len(unit["prompts"][j]["ids"])
        out[tuple(k[c] for c in KEY)] = n
    return out


# ---------------------------------------------------------------- forwards and decoding
@contextlib.contextmanager
def captured(mdl):
    """Every call of the inner model, with use_cache forced on: [(kwargs, output)]. The scorer's code is unchanged."""
    calls = []

    def pre(_m, args, kwargs):
        return args, dict(kwargs, use_cache=True)

    def post(_m, args, kwargs, out):
        calls.append((kwargs, out))

    hooks = [mdl.model.register_forward_pre_hook(pre, with_kwargs=True),
             mdl.model.register_forward_hook(post, with_kwargs=True)]
    try:
        yield calls
    finally:
        for h in hooks:
            h.remove()


def read_and_decode(mdl, dec, hidden, cache, mask, rows):
    """hidden [B, S, d] and cache of a scoring forward; mask [B, total] (1 = real token, prefix included); rows: the
    batch rows to record. The WHOLE batch is stepped greedily (the cache has B rows).
    -> {row: record} with the first-token readout and the decoded word, explore_e4f.Decoder.decode's stop rule."""
    import torch
    nb = hidden.shape[0]
    assert cache.get_seq_length() == mask.shape[1], "mask and cache out of step"
    b = torch.arange(nb, device=hidden.device)
    lengths = mask.sum(1)
    # index of each row's last real token within `hidden` (which covers the last S positions of the mask)
    last = mask[:, -hidden.shape[1]:].sum(1) - 1
    assert bool((mask[:, -hidden.shape[1]:][b, last] == 1).all()), "padding is not at the right"
    h = hidden[b, last]
    logits = mdl.lm_head(h[:, None, :])[:, 0].float()                     # what ForCausalLM returns
    prob32 = h.float() @ dec.weight.T
    first = logits.argmax(-1)
    a, r = dec.ids
    ids = [[int(x)] for x in first]
    text = lambda i: dec.tok.decode([t for t in ids[i] if t not in dec.eos])
    done = lambda i: bool(F.parse_verdict(text(i)) or ids[i][-1] in dec.eos or len(ids[i]) >= F.MAX_NEW)
    open_rows = {i for i in rows if not done(i)}
    nxt, step = first, 0
    while open_rows:
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
        out = mdl.model(input_ids=nxt[:, None], attention_mask=mask, position_ids=(lengths + step)[:, None],
                        past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        nxt = mdl.lm_head(out.last_hidden_state[:, -1:])[:, 0].float().argmax(-1)
        step += 1
        for i in list(open_rows):
            ids[i].append(int(nxt[i]))
            if done(i):
                open_rows.remove(i)
    return {i: dict(ld_native=float(logits[i, a] - logits[i, r]), first_id=int(first[i]),
                    first_id_fp32=int(prob32[i].argmax()), word=F.parse_verdict(text(i)), decoded=True,
                    n_new=len(ids[i]), gen_ids=json.dumps(ids[i]), gen_text=json.dumps(text(i))) for i in rows}


def mask_of(kwargs, cache, nb, device):
    """The scoring forward's attention mask, or all ones for an unpadded batch that passed none."""
    import torch
    m = kwargs.get("attention_mask")
    return m.to(device).long() if m is not None else torch.ones((nb, cache.get_seq_length()), dtype=torch.long,
                                                               device=device)


class Scorer:
    """Scores one unit with its family's own scorer and decodes its sampled rows. -> [row dicts]."""

    def __init__(self, tok, model, mdl):
        self.tok, self.model, self.mdl = tok, model, mdl
        self.dec = F.Decoder(tok, model, sample_units=10 ** 9)        # every batch-1 row: full decode and bit check
        self.dec.weight = mdl.lm_head.weight.detach().float()
        assert getattr(mdl.lm_head, "bias", None) is None
        self.head = B.head_diff(mdl, model)
        self.verdict_ids = L.token_ids(tok, model)
        self.max_hook_gap = 0.0

    def __call__(self, unit):
        import torch
        with torch.no_grad():
            return getattr(self, unit["kind"])(unit)

    def batch1(self, unit):
        ld = self.dec(self.mdl, [unit["ids"]], self.head)
        rec = self.dec.records[-1]
        (_, k), = unit["take"]
        cols = ("ld_native", "first_id", "first_id_fp32", "word", "decoded", "n_new", "gen_ids", "gen_text")
        return [dict(k, ld=float(ld[0]), n_tokens=len(unit["ids"]), **{c: rec[c] for c in cols})]

    def _batched(self, unit, score, batch_row):
        """score() -> LD of every row of the unit's scoring forward(s). The reference is the UNHOOKED call."""
        ref = np.asarray(score())
        with captured(self.mdl) as calls:
            again = np.asarray(score())
        gap = float(np.abs(again - ref).max())
        self.max_hook_gap = max(self.max_hook_gap, gap)
        assert gap <= LD_GATE, ("the decoding forward is not the scoring forward", gap)
        kwargs, out = calls[-1]                                  # the last inner-model call scored the suffixes
        nb = out.last_hidden_state.shape[0]
        mask = mask_of(kwargs, out.past_key_values, nb, out.last_hidden_state.device)
        at = {j: batch_row(j) for j, _ in unit["take"]}
        got = read_and_decode(self.mdl, self.dec, out.last_hidden_state, out.past_key_values, mask, list(at.values()))
        return ref, at, got

    def group_ld(self, unit):
        ref, at, got = self._batched(unit, lambda: B.group_ld(self.mdl, unit["toks"], self.head), lambda j: j)
        return [dict(k, ld=float(ref[j]), n_tokens=len(unit["toks"][j]), **got[at[j]]) for j, k in unit["take"]]

    def grouped(self, unit):
        import explore_e6_score as S
        ids = self.verdict_ids
        assert len(unit["texts"]) <= S.CHUNK, "more than one suffix batch"

        def score():
            x = CM.grouped_logits(self.mdl, self.tok, [unit["texts"]], ids["ids"], chunk=S.CHUNK)[0]
            return S.BS.lds(x, ids)[0]

        ref, at, got = self._batched(unit, score, lambda j: j)
        return [dict(k, ld=float(ref[j]), n_tokens=len(L.encode(self.tok, unit["texts"][j])), **got[at[j]])
                for j, k in unit["take"]]

    def e7(self, unit):
        prompts, batch = unit["prompts"], E7.PATCH_BATCH
        which = [i * len(prompts) // batch for i in range(batch)]             # E7.forward's row layout

        def score():
            out, _ = E7.forward(self.mdl, prompts, [], self.head, batch)
            return [ld for ld, _ in out]

        ref, at, got = self._batched(unit, score, which.index)
        return [dict(k, ld=float(ref[j]), n_tokens=len(prompts[j]["ids"]), **got[at[j]]) for j, k in unit["take"]]


def run(units, tok, model, mdl, cap_s, clock=time.time, scorer=None):
    scorer = scorer or Scorer(tok, model, mdl)
    t0, rows, done = clock(), [], 0
    for unit in units:
        if clock() - t0 > cap_s:
            break
        rows += scorer(unit)
        done += 1
        if done % 20 == 0:
            print(f"unit {done}/{len(units)} {clock() - t0:.0f}s", flush=True)
    assert rows, "no unit before the time cap"
    df = pd.DataFrame([dict(model=model, **r) for r in rows])
    assert not df.duplicated(KEY).any() and np.isfinite(df.ld).all()
    meta = dict(n_units=len(units), n_units_done=done, rows_planned=planned_rows(units), capped=done < len(units),
                cap_s=cap_s, seconds=round(clock() - t0, 1), ld_gate=LD_GATE,
                max_abs_hooked_minus_unhooked_ld=scorer.max_hook_gap,
                batch1_rows_bit_checked=scorer.dec.checked)
    return df, meta


# ---------------------------------------------------------------- committed LDs of the earlier runs (reported)
def prior_files(family, model, res=None):
    res = res or E.RES
    names = dict(e7=["explore_e7d_qwen"], e4bc=[f"explore_e4b_{model}", f"explore_e4c_{model}"],
                 e6=[f"explore_e6_score_{model}"], e4dc=[f"explore_e4d_{model}"])[family]
    return [os.path.join(res, f"{n}.csv") for n in names]


def prior_table(family, model, res=None):
    """-> (DataFrame KEY + ld_prior [+ n_tokens_prior])."""
    parts = []
    for p in prior_files(family, model, res):
        d = pd.read_csv(p, dtype={"task_id": str})
        if family == "e7":
            d = d.drop_duplicates(["task_id", "wording"])
            parts += [d[["task_id", "wording"]].assign(path="e7", quality="bug", layout=a, ld_prior=d[f"ld_{a}_full"])
                      for a in E7_ARMS]
            continue
        if family == "e6":
            d = d.assign(layout=d.turn, path="e6")
        else:
            d = d.assign(path="e4d" if family == "e4dc" else os.path.basename(p).split("_")[1])
        d = d.rename(columns={"ld": "ld_prior", "n_tokens": "n_tokens_prior"})
        parts.append(d[KEY + ["ld_prior"] + [c for c in ["n_tokens_prior"] if c in d]])
    return pd.concat(parts, ignore_index=True)


def check_tokens(units, prior):
    """Before any forward: every sampled cell exists in the earlier CSV(s), with the same token count where stored."""
    have = {tuple(r[c] for c in KEY): r.get("n_tokens_prior") for r in prior.to_dict("records")}
    n = 0
    for u in units:
        for k, t in unit_tokens(u).items():
            assert k in have, ("sampled cell is not in the earlier run", k)
            if t is not None and have[k] is not None and not pd.isna(have[k]):
                assert int(have[k]) == t, ("token count differs from the earlier run", k, t, have[k])
                n += 1
    return n


def prior_check(df, prior):
    j = df.merge(prior, on=KEY, how="left", validate="1:1")
    j = j[~j.ld_prior.isna()]
    d = (j.ld - j.ld_prior).abs()
    return dict(n=int(len(j)), n_rows=int(len(df)), n_bit_equal=int((d == 0).sum()),
                max_abs_ld_diff=float(d.max()) if len(j) else None,
                n_over_1e3=int((d > 1e-3).sum()), n_sign_differs=int(((j.ld > 0) != (j.ld_prior > 0)).sum()),
                note="reported only: another run")


# ---------------------------------------------------------------- analysis
def check(df, rows_planned):
    """The pass rule and what is reported beside it, for one family x model sample (or one path / arm of it)."""
    model = df.model.iloc[0]
    a, r = (L.PINS[model][k] for k in ("approve", "reject"))
    cc = F.continuation_check(df)
    complete = len(df) == rows_planned
    not_answer = ~df.first_id.isin([a, r])
    w = df.word.fillna("")
    flip_sign = (np.sign(df.ld_native) != np.sign(df.ld))
    disagree = (w != "") & (df.ld != 0) & ((w == "APPROVE") != (df.ld > 0))
    passed = bool(complete and cc["holds"])
    share = float(not_answer.mean())
    status = "UNVALIDATED" if not passed else "VALIDATED" if share <= NOT_ANSWER_MAX else "APPROXIMATE"
    return dict(passed=passed, complete=bool(complete), rows_planned=int(rows_planned), n=int(len(df)),
                continuation_check=cc, instrument_status=status,
                first_token_not_answer=dict(n=int(not_answer.sum()), share=share,
                                            n_unparsable=int((not_answer & (w == "")).sum()),
                                            n_word_differs_from_ld_sign=int((not_answer & disagree).sum())),
                bf16_fp32=dict(n_first_token_differs=int((df.first_id != df.first_id_fp32).sum()),
                               n_ld_sign_differs=int(flip_sign.sum())),
                word_vs_ld_sign=dict(F.agreement(df), n_disagree_with_bf16_fp32_sign_flip=int((disagree & flip_sign).sum()),
                                     n_disagree_without=int((disagree & ~flip_sign).sum())))


def build(df, meta, family, model, prior):
    out = check(df, meta["rows_planned"])
    by = {c: {str(k): dict(n=int(len(g)), continuation=F.continuation_check(g),
                           n_first_token_not_answer=int((~g.first_id.isin(
                               [L.PINS[model]["approve"], L.PINS[model]["reject"]])).sum()))
              for k, g in df.groupby(c)} for c in ("path", "layout", "quality", "wording")}
    return dict(card="E9 readout decode-check batch (files explore_e8_*)", rung=0, lane="EXPLORE", label=LABEL, family=family, model=model,
                n_tasks=int(df.task_id.nunique()), check=out, by=by, prior_run_check=prior_check(df, prior), run=meta,
                scope="unpatched first-token readout on these prompts only; patched states are not checked")


# ---------------------------------------------------------------- jobs
def build_units(family, model, tok, cap=CAP_ROWS):
    assert model in FAMILIES[family], (family, model)
    if family == "e6":
        words = S6.wordings({m: L.load_tokenizer(m) for m in L.MODELS})
        items = S6.load_items(model)
        S6.check_item_T(items, L.load_mbpp())
        return plan_e6(tok, model, items, words, cap)
    D.check_wordings()
    items = B.test_items()
    if family == "e7":
        return plan_e7(tok, items, cap)
    return (plan_e4bc if family == "e4bc" else plan_e4dc)(tok, model, items, cap)


def load(family, model, tok):
    """-> the family's own model loader's model."""
    if family == "e7":
        return E.load_model()
    if family == "e6":
        import b8p0_gen
        _, tok6, mdl = b8p0_gen.load_model(model)
        assert tok6.pad_token_id == tok.pad_token_id
        return mdl
    return B.load_model(model)


def pad_like_e6(tok):
    """b8p0_gen.load_model's rule: grouped_logits pads with pad_token_id."""
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def meta_common(model, started):
    return dict(model_repo=L.PINS[model]["repo"], revision=L.PINS[model]["rev"],
                code_sha256=L.sha_file(os.path.abspath(__file__)), job_id=os.environ.get("RUN_JOB_ID"),
                run_commit=os.environ.get("RUN_COMMIT"), started=D.iso(started))


def score(family, model):
    started = time.time()
    csv, js = path_of(family, model, "csv"), path_of(family, model, "json")
    B.refuse_existing(csv, js)
    tok = L.load_tokenizer(model)
    if family == "e6":
        pad_like_e6(tok)
    units = build_units(family, model, tok)                            # every prompt assert runs before any forward
    prior = prior_table(family, model)
    n_tok = check_tokens(units, prior)
    mdl = load(family, model, tok)
    cap = CAP_S[family] - (time.time() - started)
    assert cap > 0, ("no time left under the cap", cap)
    df, meta = run(units, tok, model, mdl, cap_s=cap)
    meta.update(meta_common(model, started), token_cells_equal_to_prior=n_tok,
                prior_csv_sha256={os.path.basename(p): L.sha_file(p) for p in prior_files(family, model)})
    D.write_csv(csv, df)
    meta.update(csv_sha256=L.sha_file(csv), wall_seconds_to_csv=round(time.time() - started, 1))
    E.write_json(js, build(df, meta, family, model, prior))
    print("written", os.path.basename(csv), os.path.basename(js), flush=True)


def analyze(family, model, res=None, prior=None, rows_planned=None):
    csv, js = path_of(family, model, "csv", res), path_of(family, model, "json", res)
    B.refuse_existing(js)
    df = pd.read_csv(csv, dtype={"task_id": str})
    if rows_planned is None:
        tok = L.load_tokenizer(model)
        if family == "e6":
            pad_like_e6(tok)
        rows_planned = planned_rows(build_units(family, model, tok))
    prior = prior_table(family, model) if prior is None else prior
    meta = dict(rows_planned=rows_planned, csv_sha256=L.sha_file(csv),
                note="rebuilt from the CSV by analyze; no in-job meta")
    E.write_json(js, build(df, meta, family, model, prior))


def dry(family, model):
    tok = L.load_tokenizer(model)
    if family == "e6":
        pad_like_e6(tok)
    units = build_units(family, model, tok)
    keys = [k for u in units for _, k in u["take"]]
    n_tok = check_tokens(units, prior_table(family, model))
    return dict(family=family, model=model, units=len(units), rows=len(keys),
                tasks=len({k["task_id"] for k in keys}),
                by_path_layout_quality={"|".join(x): n for x, n in sorted(pd.Series(
                    [(k["path"], k["layout"], k["quality"]) for k in keys]).value_counts().items())},
                wordings=sorted({k["wording"] for k in keys}), token_cells_equal_to_prior=n_tok)


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["score", "analyze", "dry"])
    ap.add_argument("--family", choices=sorted(FAMILIES), required=True)
    ap.add_argument("--model", choices=L.MODELS, required=True)
    a = ap.parse_args(argv)
    assert a.model in FAMILIES[a.family], f"{a.family} did not use {a.model}"
    if a.cmd == "score":
        score(a.family, a.model)
    elif a.cmd == "analyze":
        analyze(a.family, a.model)
    else:
        print(json.dumps(dry(a.family, a.model), indent=1))


if __name__ == "__main__":
    main()
