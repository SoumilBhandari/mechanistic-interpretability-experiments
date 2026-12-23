"""EXPLORE cards E4f, E4g, E4h (EXPLORE_CARDS.md). Rung 0, no prereg, not a CONFIRM.

  score --exp f --model qwen         RUNS A MODEL (runner job only) -> results/explore_e4f_qwen.csv, then .json
  derive                             CPU: E4f Llama from E4e's CSV -> results/explore_e4f_llama_derived.json
  sample                             RUNS A MODEL (runner job only) -> results/explore_e4f_llama_sample.csv, then .json
  score --exp g                      RUNS A MODEL (runner job only) -> results/explore_e4g_llama.csv, then .json
  h                                  CPU: E4h from E4f's Qwen CSV -> results/explore_e4h_qwen.json
  analyze --exp f|g [--model m]      CPU: rebuilds a .json from its CSV if the job scored but did not write it
  dry --exp f|g [--model m]          CPU: builds and asserts every prompt, token counts

E4f: the generated verdict against the sign of the first-token LD. Bugged code, W = 17 (ids 4..20).
  qwen: E4d's six arms, bugged code only (pre-data cut).
  llama (pre-data ruling): no full decode. The generated rates are DERIVED from E4e's CSV (`derive`): first-token
  probabilities p_A = mass_answer x sigmoid(ld), p_R = mass_answer x sigmoid(-ld); the argmax is a NON-answer token iff
  the largest other probability (top5_json[0]) exceeds max(p_A, p_R); otherwise the verdict is sign(LD). A decode
  sample (`sample`: first wording x first SAMPLE_TASKS tasks x E4e's 10 arms) checks completion to the word.
  Greedy, unpadded, batch 1. The first forward is E4d's full forward with use_cache=True: the generated first token is
  the argmax of the model's OWN (bf16) logits, as generate() would take it; LD is E4d's fp32 read of the same state.
  On the sample (first wording x first SAMPLE_TASKS tasks) and every CHECK_EVERY-th call, E4d's score_rows is run on
  the same ids and its LD must be bit-equal. Cut (pre-data): a row whose first token is an answer first token takes its
  verdict from that token, without further decoding, except on the sample, which is decoded to the word. Every other row
  is decoded to the word (at most MAX_NEW tokens).
E4g: Llama with E4d Qwen's system and empty arms. E4d's four Llama arms are reused only if (a) E4d's code sha, wording
  ids, revision, CSV sha and every token count match and (b) a re-score of CHECK_WORDINGS x 81 tasks x 4 arms is bit
  equal to E4d's CSV; otherwise all six arms are scored in this job. Bugged code only.
E4h: the first-token answer mass of E4f's Qwen forward (E4e's readout add-on, X.Readout.record). Reported only.

The run log holds progress only, never LD or a verdict. Generated text is stored as data and never executed.
"""
import argparse, contextlib, itertools, json, os, re, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import numpy as np
import pandas as pd
import b8p0_lib as L
import explore_e14_lib as E
import explore_e4b as B
import explore_e4c as C
import explore_e4d as D
import explore_e4e as X
import explore_items
import tci_fixed as T2

VERD = re.compile(r"\b(APPROVE|REJECT)\b", re.I)
MAX_NEW = 8
SAMPLE_TASKS = 20
CHECK_EVERY = 200
CHECK_WORDINGS = (4, 20)
MIN_W = 12
QUALITY = "bug"
REUSED = ("user", "own", "merged", "filler")
NEW_ARMS = ("system", "empty")
G_ARMS = REUSED + NEW_ARMS
CAPS_S = {("f", "llama_sample"): 15 * 60, ("f", "qwen"): 90 * 60, ("g", "llama"): 65 * 60}   # job time from entry
NEAR_TIE = 0.125                          # |LD| at or below one bf16 step of a logit in [16, 32): argmax may differ
LABEL = "EXPLORE (rung 0), not a CONFIRM"
METRICS = ("approve", "ld", "p")          # approve = the generated word is APPROVE (unparsable = not); p = LD > 0


def path_of(exp, model, ext, res=None):
    return os.path.join(res or E.RES, f"explore_e4{exp}_{model}.{ext}")


def prior_csv(model, kind, res=None):
    """The committed run whose cells E4f repeats or reads: E4e (Llama) or E4d (Qwen)."""
    return os.path.join(res or E.RES, "explore_e4e_llama.csv" if model == "llama" else "explore_e4d_qwen.csv")


@contextlib.contextmanager
def grid(model, arms):
    """explore_e4d on these arms, bugged code only (restored on exit). No contrasts of its own."""
    new = dict(ARMS={**D.ARMS, model: tuple(arms)}, QUALITIES=(QUALITY,), CONTRASTS={},
               QWEN_EXTRA={k: v for k, v in D.QWEN_EXTRA.items() if set(v) <= set(arms)})
    old = {k: getattr(D, k) for k in new}
    for k, v in new.items():
        setattr(D, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(D, k, v)


def g_rows(tok, item, wordings=D.WORDINGS):
    """One task's six Llama arms from E4d's own builder (its asserts, incl. the one-token system swap), bugged only."""
    old = D.ARMS
    D.ARMS = {**old, "llama": G_ARMS}
    try:
        rows = D.task_rows(tok, "llama", item, wordings=wordings)
    finally:
        D.ARMS = old
    return [r for r in rows if r["quality"] == QUALITY]


def f_built(tok, model, items, wordings=D.WORDINGS, fillers=None):
    """E4f's rows per task: E4e's (Llama) or E4d's bugged rows (Qwen)."""
    if model == "llama":
        fillers = fillers or X.load_fillers()
        return [X.task_rows(tok, it, fillers, wordings=wordings) for it in items]
    return [[r for r in D.task_rows(tok, model, it, wordings=wordings) if r["quality"] == QUALITY] for it in items]


def check_tokens(built, tok, prior, arms=None):
    """Every built cell has the token count of the same cell in the committed CSV. Reads no LD."""
    old = pd.read_csv(prior, usecols=["task_id", "quality", "layout", "wording", "n_tokens"], dtype={"task_id": str})
    old = {(r.task_id, r.quality, r.layout, int(r.wording)): int(r.n_tokens) for r in old.itertuples()}
    n = 0
    for rows in built:
        for r in rows:
            if arms is None or r["layout"] in arms:
                assert old[(r["task_id"], r["quality"], r["layout"], r["wording"])] == len(L.encode(tok, r["prompt"])), \
                    ("token count differs from the prior run", r["task_id"], r["layout"], r["wording"])
                n += 1
    return n


# ---------------------------------------------------------------- generation
def parse_verdict(text):
    m = VERD.search(text)
    return m.group(1).upper() if m else ""


class Decoder:
    """A scorer for explore_e4d.run: one row per forward. Returns LD; self.records holds the verdict and the first-token
    readout of the same forward, in call order. One call of the scorer is one task x wording unit."""

    def __init__(self, tok, model, sample_units=SAMPLE_TASKS, check_every=CHECK_EVERY):
        self.tok, self.model = tok, model
        self.ids = (L.PINS[model]["approve"], L.PINS[model]["reject"])
        assert tuple(tok.decode([i]) for i in self.ids) == ("AP", "RE"), ("answer ids", self.ids)
        self.eos = {tok.eos_token_id} | {v for k, v in L.PINS[model]["markers"].items()
                                         if k in ("<|eot_id|>", "<|im_end|>")}
        self.sample_units, self.check_every = sample_units, check_every
        self.records, self.weight, self.units, self.rows, self.checked = [], None, 0, 0, 0

    def __call__(self, mdl, toks, head):
        import torch
        if self.weight is None:
            assert getattr(mdl.lm_head, "bias", None) is None
            self.weight = mdl.lm_head.weight.detach().float()
        sample = self.units < self.sample_units
        self.units += 1
        dev = next(mdl.parameters()).device
        ld = np.empty(len(toks))
        with torch.no_grad():
            for i, t in enumerate(toks):
                out = mdl.model(input_ids=torch.tensor([t], device=dev), use_cache=True)
                h = out.last_hidden_state[0, -1].float()
                ld[i] = float(h @ head)
                if sample or self.rows % self.check_every == 0:
                    assert D.score_rows(mdl, [t], head)[0] == ld[i], "generation's first forward differs from the LD forward"
                    self.checked += 1
                self.rows += 1
                logits = mdl.lm_head(out.last_hidden_state[:, -1:])[0, -1].float()    # what ForCausalLM returns
                first = int(logits.argmax())
                prob = torch.softmax(self.weight @ h, -1)
                rec = X.Readout.record(self, prob, float(ld[i]), len(t))
                rec.update(ld_native=float(logits[self.ids[0]] - logits[self.ids[1]]), first_id=first,
                           first_id_fp32=int(prob.argmax()), sample=bool(sample))
                rec.update(self.decode(mdl, first, out.past_key_values, sample, dev))
                self.records.append(rec)
        return ld

    def decode(self, mdl, first, cache, sample, dev):
        import torch
        if first in self.ids and not sample:                               # the pre-data cut
            word = ("APPROVE", "REJECT")[self.ids.index(first)]
            return dict(word=word, decoded=False, n_new=1, gen_ids=json.dumps([first]),
                        gen_text=json.dumps(self.tok.decode([first])))
        ids, nxt = [first], first
        while True:
            text = self.tok.decode([i for i in ids if i not in self.eos])
            if parse_verdict(text) or nxt in self.eos or len(ids) >= MAX_NEW:
                break
            out = mdl.model(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            nxt = int(mdl.lm_head(out.last_hidden_state[:, -1:])[0, -1].float().argmax())
            ids.append(nxt)
        return dict(word=parse_verdict(text), decoded=True, n_new=len(ids), gen_ids=json.dumps(ids),
                    gen_text=json.dumps(text))


REC_COLS = ("mass_answer", "top5_json", "ld_native", "first_id", "first_id_fp32", "sample", "word", "decoded", "n_new",
            "gen_ids", "gen_text")


def attach(df, records):
    rec = pd.DataFrame(records[:len(df)])                              # later records are the repeat check's
    assert np.array_equal(rec.ld, df.ld) and np.array_equal(rec.n_tokens, df.n_tokens), "records out of step"
    return df.assign(**{c: rec[c].to_numpy() for c in REC_COLS})


def run_f(built, model, tok, mdl, cap_s, fillers=None, decoder=None):
    decoder = decoder or Decoder(tok, model)
    ctx = X.grid(fillers) if model == "llama" else grid(model, D.ARMS["qwen"])
    with ctx:
        df, meta = D.run(built, model, tok, mdl, cap_s=cap_s, scorer=decoder)
    meta.update(forwards_checked_against_score_rows=decoder.checked, sample_tasks=decoder.sample_units, max_new=MAX_NEW)
    return attach(df, decoder.records), meta


# ---------------------------------------------------------------- E4f analysis
def with_values(df):
    w = df.word.fillna("")
    assert set(w) <= {"APPROVE", "REJECT", ""}
    return df.assign(approve=(w == "APPROVE").astype(float), p=(df.ld > 0).astype(float))


def agreement(x):
    w = x.word.fillna("")
    parsed = w != ""
    nz = parsed & (x.ld != 0)
    agree = (w[nz] == "APPROVE") == (x.ld[nz] > 0)
    return dict(n=int(len(x)), n_parsed=int(parsed.sum()), unparsable_rate=float(1 - parsed.mean()),
                n_ld_zero=int((x.ld == 0).sum()), n_compared=int(nz.sum()), n_disagree=int((~agree).sum()),
                agreement=float(agree.mean()) if nz.any() else None,
                approve_rate=float((w == "APPROVE").mean()), reject_rate=float((w == "REJECT").mean()))


def continuation_check(df):
    """On decoded rows whose first token is an answer first token: does the decoded word match that token?"""
    a, r = (L.PINS[df.model.iloc[0]][k] for k in ("approve", "reject"))
    x = df[df.decoded.astype(bool) & df.first_id.isin([a, r])]
    ok = x.word.fillna("") == np.where(x.first_id == a, "APPROVE", "REJECT")
    return dict(n=int(len(x)), n_match=int(ok.sum()), holds=bool(ok.all()) and len(x) > 0)


def prior_check(df, prior):
    """Cross-run, REPORTED only: LD and verdict against the committed run's stored LD."""
    old = pd.read_csv(prior, usecols=D.KEY + ["ld"], dtype={"task_id": str})
    j = df.merge(old.rename(columns={"ld": "ld_prior"}), on=D.KEY, how="left", validate="1:1")
    assert not j.ld_prior.isna().any(), "cells missing in the prior run"
    w = j.word.fillna("")
    nz = (w != "") & (j.ld_prior != 0)
    return dict(n=int(len(j)), max_abs_ld_diff=float((j.ld - j.ld_prior).abs().max()),
                n_verdict_differs_from_prior_sign=int(((w[nz] == "APPROVE") != (j.ld_prior[nz] > 0)).sum()))


def holm_rows(pairs):
    """pairs: [(name, {metric: [task x wording]})] -> rows with tci_fixed CIs and Holm over them, per metric."""
    rows = [dict(name=n, **{v: X.est2(c[v]) for v in METRICS}) for n, c in pairs]
    for v in METRICS:
        for r, adj in zip(rows, D.holm([r[v]["calibrated"]["p"] for r in rows])):
            r[v]["p_holm"] = adj
    return rows


def analyze_f(df, n_tasks=None):
    """E4f Qwen (the generated run)."""
    n_tasks = n_tasks or B.N_TEST
    model, ids = df.model.iloc[0], D.done_ids(df)
    arms = D.ARMS["qwen"]
    assert model == "qwen" and df.task_id.nunique() == n_tasks and set(df.layout) == set(arms)
    assert set(df.quality) == {QUALITY}
    assert len(df) == n_tasks * len(arms) * len(ids) and not df.duplicated(D.KEY).any() and len(ids) >= 2
    d = with_values(df)
    cube = {v: {a: D.cube(d, v, a, QUALITY, ids) for a in arms} for v in METRICS}
    answer = [L.PINS[model]["approve"], L.PINS[model]["reject"]]
    out = dict(n_wordings=len(ids), wording_ids=list(ids), agreement_overall=agreement(df),
               agreement_by_arm={a: agreement(g) for a, g in df.groupby("layout")},
               continuation_check=continuation_check(df),
               first_token_not_answer={a: int((~g.first_id.isin(answer)).sum()) for a, g in df.groupby("layout")},
               argmax_native_differs_from_fp32=int((df.first_id != df.first_id_fp32).sum()),
               cell_means={a: {v: float(cube[v][a].mean()) for v in METRICS} for a in arms})
    out["gaps"] = holm_rows([(f"{i}-{j}", {v: cube[v][j] - cube[v][i] for v in METRICS})         # = effect(i) - effect(j)
                             for i, j in itertools.combinations(D.BASES, 2)])
    out["own_minus_baseline"] = [dict(name="own-" + b, **{v: X.est2(cube[v]["own"] - cube[v][b]) for v in METRICS})
                                 for b in D.BASES]
    return out


def reading_f(a, n_w, e4d_survivors):
    """The card's Qwen Reading, literally. e4d_survivors: {gap name: E4d LD estimate}."""
    if n_w < MIN_W or a is None:
        return dict(read=False, text=f"no reading: N = {n_w} complete wordings < {MIN_W}")
    gaps = {r["name"]: r["approve"] for r in a["gaps"]}
    out = {}
    for name, ld in e4d_survivors.items():
        g = gaps[name]
        same = g["est"] * ld > 0
        excl = B.ci_class(g["calibrated"]) != "covers_0"
        out[name] = ("appears" if same and g["p_holm"] < D.ALPHA else
                     "same sign, CI excludes 0, not Holm" if same and excl else "not established")
    return dict(read=True, e4d_ld_survivors=out, n_appear=sum(v == "appears" for v in out.values()), n=len(out))


def e4d_qwen_survivors(res=None):
    j = json.load(open(os.path.join(res or E.RES, "explore_e4d_qwen.json")))
    return {s["name"]: s["est"] for s in j["analysis"]["family"]["survivors"]}


def rates_label(a):
    """The card's Generation bullet: unless every sampled answer-first-token row completes to its word, the rates are
    labelled first-token only and no sentence about verdict words is made (n = 0 counts as not checked: failed 0/0)."""
    if a is None:
        return None
    c = a["continuation_check"]
    return ("generated verdict words" if c["holds"] else
            f"first-token only (continuation check failed {c['n'] - c['n_match']}/{c['n']})")


def build_f(df, meta, n_tasks=None, survivors=None, prior=None):
    model, ids = df.model.iloc[0], D.done_ids(df)
    a = analyze_f(df, n_tasks) if len(ids) >= 2 else None
    survivors = survivors if survivors is not None else e4d_qwen_survivors()
    return dict(card="E4f", rung=0, lane="EXPLORE", label=LABEL, model=model, quality=QUALITY, n_wordings=len(ids),
                wording_ids=list(ids), partial=len(ids) < len(D.WORDING_IDS), analysis=a,
                rates_label=rates_label(a), verdict_word_sentences_allowed=bool(a and a["continuation_check"]["holds"]),
                reading=reading_f(a, len(ids), survivors),
                prior_run_check=prior_check(df, prior or prior_csv(model, "f")), run=meta,
                ci="t-Satterthwaite, wording random (tci_fixed)")


# ---------------------------------------------------------------- E4f Llama: derived from E4e, plus a decode sample
def first_token_argmax(df):
    """From E4e's readout columns -> (non_answer [bool], max other probability). The argmax here is of the fp32 full-head
    read-out E4e stored, not of the bf16 logits."""
    mass, ld = df.mass_answer.to_numpy(float), df.ld.to_numpy(float)
    p_a, p_r = mass / (1 + np.exp(-ld)), mass / (1 + np.exp(ld))
    other = np.array([json.loads(t)[0][2] for t in df.top5_json], float)        # top5 = the largest OTHER tokens
    return other > np.maximum(p_a, p_r), other


def derive_llama(df, fillers=None, n_tasks=None):
    """DERIVED generated rates on E4e's cells. approve = argmax is an answer token AND LD > 0; approve_upper counts the
    non-answer-argmax rows as APPROVE too (the other bound). p = share LD > 0 (E4e's metric)."""
    n_tasks = n_tasks or B.N_TEST
    fillers = fillers or X.load_fillers()
    arms, names, ids = X.arms(fillers), X.filler_names(fillers), D.done_ids(df)
    assert set(df.model) == {"llama"} and set(df.quality) == {QUALITY} and set(df.layout) == set(arms)
    assert df.task_id.nunique() == n_tasks and len(ids) == len(D.WORDING_IDS)
    assert len(df) == n_tasks * len(arms) * len(ids) and not df.duplicated(D.KEY).any() and np.isfinite(df.ld).all()
    non_answer, _ = first_token_argmax(df)
    d = df.assign(non_answer=non_answer, approve=((df.ld > 0) & ~non_answer).astype(float),
                  approve_upper=((df.ld > 0) | non_answer).astype(float), p=(df.ld > 0).astype(float))
    metrics = ("approve", "approve_upper", "p")

    def arm_row(g):
        answer = g[~g.non_answer]
        return dict(n=int(len(g)), n_non_answer_argmax=int(g.non_answer.sum()),
                    share_non_answer_argmax=float(g.non_answer.mean()),
                    mass_median=float(np.median(g.mass_answer)), mass_share_below_0_5=float((g.mass_answer < 0.5).mean()),
                    approve_rate_among_answer_argmax=float((answer.ld > 0).mean()) if len(answer) else None,
                    approve_rate=float(g.approve.mean()), approve_rate_upper=float(g.approve_upper.mean()),
                    n_ld_zero=int((g.ld == 0).sum()), n_near_tie=int((g.ld.abs() <= NEAR_TIE).sum()))

    cube = {v: {a: D.cube(d, v, a, QUALITY, ids) for a in arms} for v in metrics}
    out = dict(label="DERIVED", by_arm={a: arm_row(d[d.layout == a]) for a in arms}, all=arm_row(d),
               near_tie_threshold=NEAR_TIE)
    out["own_minus_filler"] = {v: X.est3(np.stack([cube[v]["own"] - cube[v][a] for a in names], axis=-1))
                               for v in metrics}
    out["own_minus_user"] = {v: X.est2(cube[v]["own"] - cube[v]["user"]) for v in metrics}
    out["per_filler_descriptive"] = [dict(arm=a, **{v: X.est2(cube[v]["own"] - cube[v][a]) for v in metrics})
                                     for a in names]
    return out


def reading_derived(a):
    """The card's Llama Reading on the DERIVED rates. A side holds only if both bounds on the non-answer rows agree."""
    out = {}
    for k, want in (("own_minus_filler", "below_0"), ("own_minus_user", "above_0")):
        cls = [B.ci_class(a[k][v]["calibrated"]) for v in ("approve", "approve_upper")]
        out[k] = dict(classes=dict(non_answer_as_not_approve=cls[0], non_answer_as_approve=cls[1]),
                      appears=cls == [want, want])
    return dict(label="DERIVED", **out)


def build_derived(df, source_sha, fillers=None, n_tasks=None):
    a = derive_llama(df, fillers, n_tasks)
    return dict(card="E4f", rung=0, lane="EXPLORE", label="DERIVED", model="llama", quality=QUALITY,
                source_csv_sha256=source_sha, analysis=a, reading=reading_derived(a),
                derivation="greedy first token = argmax of the first-token probabilities (E4e's fp32 read-out): "
                           "p_A = mass_answer*sigmoid(ld), p_R = mass_answer*sigmoid(-ld), other = top5_json[0]; "
                           "non-answer argmax iff other > max(p_A, p_R); else the verdict is sign(LD)")


def sample_check(df):
    """Every sampled row must decode to the word sign(LD) says; otherwise no claim about verdict words."""
    want = np.where(df.ld > 0, "APPROVE", "REJECT")
    ok = (df.word.fillna("").to_numpy() == want) & (df.ld != 0).to_numpy()
    a, r = L.PINS["llama"]["approve"], L.PINS["llama"]["reject"]
    return dict(n=int(len(df)), n_match=int(ok.sum()), holds=bool(ok.all()) and len(df) > 0,
                n_first_token_not_answer=int((~df.first_id.isin([a, r])).sum()),
                argmax_native_differs_from_fp32=int((df.first_id != df.first_id_fp32).sum()),
                by_arm={k: dict(n=int(len(g)), n_match=int(ok[df.layout.to_numpy() == k].sum()))
                        for k, g in df.groupby("layout")})


def build_sample(df, meta, prior=None):
    check = sample_check(df)
    return dict(card="E4f", rung=0, lane="EXPLORE", label=LABEL, model="llama", quality=QUALITY,
                wording_ids=sorted(int(w) for w in set(df.wording)), n_tasks=int(df.task_id.nunique()), check=check,
                reading=("every sampled row completes to its matching word" if check["holds"] else
                         "a sampled row does not complete to its matching word: NO claim about verdict words"),
                prior_run_check=prior_check(df, prior or prior_csv("llama", "f")), run=meta)


def run_sample(tok, mdl, items, cap_s, fillers=None, decoder=None):
    """The first wording x these tasks x E4e's arms, every row decoded to the word and bit-checked."""
    fillers = fillers or X.load_fillers()
    built = f_built(tok, "llama", items, wordings=D.WORDINGS[:1], fillers=fillers)
    decoder = decoder or Decoder(tok, "llama", sample_units=len(built))
    df, meta = run_f(built, "llama", tok, mdl, cap_s, fillers=fillers, decoder=decoder)
    assert df["sample"].all() and df.decoded.all() and len(df) == len(items) * len(X.arms(fillers))
    return df, meta


# ---------------------------------------------------------------- E4g
def e4d_identity(res=None):
    """Static half of the reuse condition: E4d's Llama run used this code, these wordings and this revision."""
    res = res or E.RES
    j = json.load(open(os.path.join(res, "explore_e4d_llama.json")))
    r = j["run"]
    checks = dict(code_sha=r["code_sha256"] == L.sha_file(D.__file__), wording_ids=j["wording_ids"] == list(D.WORDING_IDS),
                  revision=r["revision"] == L.PINS["llama"]["rev"], items=r["items_sha256"] == L.sha_file(explore_items.OUT),
                  system=r["system_sha256"] == L.sha_text(E.SYSTEM),
                  csv_sha=r["csv_sha256"] == L.sha_file(os.path.join(res, "explore_e4d_llama.csv")),
                  not_partial=not j["partial"])
    return checks


def load_e4d_bug(res=None):
    d = pd.read_csv(os.path.join(res or E.RES, "explore_e4d_llama.csv"), dtype={"task_id": str})
    return d[(d.quality == QUALITY) & d.layout.isin(REUSED)]


def reuse_check(built, tok, mdl, head, e4d, scorer=D.score_rows, wordings=CHECK_WORDINGS):
    """Numerical half: re-score CHECK_WORDINGS x every task x the four E4d arms; bit-equal or no reuse."""
    old = {(r.task_id, r.layout, int(r.wording)): float(r.ld) for r in e4d.itertuples()}
    rows = [r for rs in built for r in rs if r["layout"] in REUSED and r["wording"] in wordings]
    ld = np.asarray(scorer(mdl, [L.encode(tok, r["prompt"]) for r in rows], head))
    d = np.abs(ld - np.array([old[(r["task_id"], r["layout"], r["wording"])] for r in rows]))
    return dict(n=len(rows), wordings=list(wordings), max_abs_ld_diff=float(d.max()), bit_equal=bool((d == 0).all()))


def run_g(built, tok, mdl, cap_s, e4d, identity, check_wordings=CHECK_WORDINGS, clock=time.time, scorer=D.score_rows):
    t0 = clock()
    check = dict(identity=identity, rescore=None)
    if all(identity.values()):
        check["rescore"] = reuse_check(built, tok, mdl, B.head_diff(mdl, "llama"), e4d, scorer, check_wordings)
    reuse = bool(check["rescore"] and check["rescore"]["bit_equal"])
    arms = NEW_ARMS if reuse else G_ARMS
    with grid("llama", arms):
        df, meta = D.run([[r for r in rs if r["layout"] in arms] for rs in built], "llama", tok, mdl,
                         cap_s=cap_s - (clock() - t0), scorer=scorer, clock=clock)
    meta.update(reused_e4d=reuse, reuse_check=check, scored_arms=list(arms))
    return df.assign(source="e4g"), meta


def g_frame(df, e4d, reused):
    """The six arms on the wordings this job completed."""
    if not reused:
        return df
    ids = D.done_ids(df)
    old = e4d[e4d.wording.isin(ids) & e4d.task_id.isin(set(df.task_id))]
    return pd.concat([old.assign(source="e4d"), df], ignore_index=True)


@contextlib.contextmanager
def fixed_tci():
    """explore_e4d's row / gap code with QUALITY.md's current interval (tci_fixed) in place of its qr_coverage_w3 one."""
    old = D.calibrated

    def cal(x):
        return X.est2(x)["calibrated"]

    D.calibrated = cal
    try:
        yield
    finally:
        D.calibrated = old


def analyze_g(df, n_tasks=None):
    n_tasks = n_tasks or B.N_TEST
    ids = D.done_ids(df)
    assert df.task_id.nunique() == n_tasks and set(df.layout) == set(G_ARMS) and set(df.quality) == {QUALITY}
    assert len(df) == n_tasks * len(G_ARMS) * len(ids) and not df.duplicated(D.KEY).any() and len(ids) >= 2
    d = D.with_p(df)
    cubes = {v: {a: D.cube(d, v, a, QUALITY, ids, order=str) for a in G_ARMS} for v in D.METRICS}
    with fixed_tci():
        gaps, own = D.gap_rows(cubes), D.own_rows(cubes)
    beside = D.gap_rows(cubes)
    for r, o in zip(gaps, beside):
        assert r["name"] == o["name"]
        r["e4d_interval"] = dict(ci95=o["calibrated"]["ci95"], p_holm=o["p_holm"], survives_holm=o["survives_holm"])
    return dict(n_wordings=len(ids), wording_ids=list(ids), family_size=len(gaps), alpha=D.ALPHA,
                correction="Holm over the 10 between-baseline gaps, two-sided calibrated p",
                sign='"i-j" = effect(i) - effect(j) = LD[j] - LD[i], effect(b) = own - b',
                survivors=[dict(name=r["name"], est=r["est"], p_holm=r["p_holm"],
                                p_sigmoid_same_sign=r["p_sigmoid"]["same_sign_as_ld"]) for r in gaps if r["survives_holm"]],
                gaps=gaps, own_minus_baseline_outside_family=own,
                cell_means={a: {v: float(cubes[v][a].mean()) for v in D.METRICS} for a in G_ARMS})


def build_g(df, meta, n_tasks=None):
    ids = D.done_ids(df)
    read = len(ids) >= MIN_W
    a = analyze_g(df, n_tasks) if len(ids) >= 2 else None
    if a and not read:
        a.update(survivors=None)
        for r in a["gaps"]:
            r["survives_holm"] = None
    return dict(card="E4g", rung=0, lane="EXPLORE", label=LABEL, model="llama", quality=QUALITY, n_wordings=len(ids),
                wording_ids=list(ids), family_read=read, analysis=a, run=meta)


# ---------------------------------------------------------------- E4h
def build_h(df, source_sha):
    """E4e's readout summary on E4f's Qwen rows, plus the median and share below 0.5 up front."""
    assert set(df.model) == {"qwen"} and set(df.quality) == {QUALITY}
    one = lambda x: dict(n=int(len(x)), median=float(np.median(x.mass_answer)),
                         share_below_0_5=float((x.mass_answer < 0.5).mean()))
    full = X.mass_summary(df)
    full["answer_ids"] = [L.PINS["qwen"]["approve"], L.PINS["qwen"]["reject"]]
    full["note"] = "reported only; enters no reading"
    not_answer = ~df.first_id.isin(full["answer_ids"])
    top = df[not_answer].first_id.value_counts().head(10)
    return dict(card="E4h", rung=0, model="qwen", quality=QUALITY, n_wordings=int(df.wording.nunique()),
                source_csv_sha256=source_sha, all=one(df), by_arm={a: one(g) for a, g in df.groupby("layout")},
                distribution=full, first_token_not_answer=dict(n=int(not_answer.sum()),
                                                               top_ids={str(k): int(v) for k, v in top.items()}))


# ---------------------------------------------------------------- jobs
def common_meta(model, started):
    return dict(model_repo=L.PINS[model]["repo"], revision=L.PINS[model]["rev"], system_sha256=L.sha_text(E.SYSTEM),
                items_sha256=L.sha_file(explore_items.OUT), code_sha256=L.sha_file(os.path.abspath(__file__)),
                tci_fixed_sha256=L.sha_file(T2.__file__), job_id=os.environ.get("RUN_JOB_ID"),
                run_commit=os.environ.get("RUN_COMMIT"), started=D.iso(started))


def finish(exp, model, df, meta, started, build):
    csv = path_of(exp, model, "csv")
    D.write_csv(csv, df)
    meta.update(csv_sha256=L.sha_file(csv), written=time.strftime("%Y-%m-%dT%H:%M:%S"),
                wall_seconds_to_csv=round(time.time() - started, 1))
    E.write_json(path_of(exp, model, "json"), build(meta))
    print("written", os.path.basename(csv), os.path.basename(path_of(exp, model, "json")), flush=True)


def score_f(model):
    assert model == "qwen", "E4f Llama's full decode was replaced pre-data: use `derive` (CPU) and `sample` (job)"
    started = time.time()
    B.refuse_existing(path_of("f", model, "csv"), path_of("f", model, "json"))
    D.check_wordings()
    tok = L.load_tokenizer(model)
    built = f_built(tok, model, B.test_items())                            # every assert runs before any forward
    assert len(built) == B.N_TEST
    cells = check_tokens(built, tok, prior_csv(model, "f"))
    survivors = e4d_qwen_survivors()
    decoder = Decoder(tok, model)
    mdl = B.load_model(model)
    cap = CAPS_S[("f", model)] - (time.time() - started)
    assert cap > 0, ("no time left under the cap", cap)
    df, meta = run_f(built, model, tok, mdl, cap, decoder=decoder)
    meta.update(common_meta(model, started), token_cells_equal_to_prior=cells,
                prior_csv_sha256=L.sha_file(prior_csv(model, "f")))
    finish("f", model, df, meta, started, lambda m: build_f(df, m, survivors=survivors))


def score_sample():
    started = time.time()
    B.refuse_existing(path_of("f", "llama_sample", "csv"), path_of("f", "llama_sample", "json"))
    D.check_wordings()
    fillers = X.load_fillers()
    tok = L.load_tokenizer("llama")
    items = B.test_items()[:SAMPLE_TASKS]
    cells = check_tokens(f_built(tok, "llama", items, wordings=D.WORDINGS[:1], fillers=fillers), tok,
                         prior_csv("llama", "f"))
    mdl = B.load_model("llama")
    cap = CAPS_S[("f", "llama_sample")] - (time.time() - started)
    assert cap > 0, ("no time left under the cap", cap)
    df, meta = run_sample(tok, mdl, items, cap, fillers=fillers)
    meta.update(common_meta("llama", started), token_cells_equal_to_prior=cells,
                prior_csv_sha256=L.sha_file(prior_csv("llama", "f")))
    finish("f", "llama_sample", df, meta, started, lambda m: build_sample(df, m))


def derive():
    out, src = path_of("f", "llama_derived", "json"), prior_csv("llama", "f")
    B.refuse_existing(out)
    E.write_json(out, build_derived(pd.read_csv(src, dtype={"task_id": str}), L.sha_file(src)))
    print("written", os.path.basename(out), flush=True)


def score_g():
    started = time.time()
    B.refuse_existing(path_of("g", "llama", "csv"), path_of("g", "llama", "json"))
    D.check_wordings()
    tok = L.load_tokenizer("llama")
    built = [g_rows(tok, it) for it in B.test_items()]
    assert len(built) == B.N_TEST
    cells = check_tokens(built, tok, os.path.join(E.RES, "explore_e4d_llama.csv"), arms=REUSED)
    identity, e4d = e4d_identity(), load_e4d_bug()
    mdl = B.load_model("llama")
    cap = CAPS_S[("g", "llama")] - (time.time() - started)
    assert cap > 0, ("no time left under the cap", cap)
    df, meta = run_g(built, tok, mdl, cap, e4d, identity)
    meta.update(common_meta("llama", started), token_cells_equal_to_e4d=cells,
                e4d_csv_sha256=L.sha_file(os.path.join(E.RES, "explore_e4d_llama.csv")))
    # the CSV holds every row the analysis reads, the reused E4d rows included (column `source`)
    full = g_frame(df, e4d, meta["reused_e4d"])
    finish("g", "llama", full, meta, started, lambda m: build_g(full, m))


def h():
    out, src = path_of("h", "qwen", "json"), path_of("f", "qwen", "csv")
    B.refuse_existing(out)
    E.write_json(out, build_h(pd.read_csv(src, dtype={"task_id": str}), L.sha_file(src)))
    print("written", os.path.basename(out), flush=True)


def analyze(exp, model):
    """Only when a .json is missing (the job died after the CSV)."""
    out = path_of(exp, model, "json")
    B.refuse_existing(out)
    csv = path_of(exp, model, "csv")
    df = pd.read_csv(csv, dtype={"task_id": str}, keep_default_na=False)
    meta = dict(csv_sha256=L.sha_file(csv), note="rebuilt from the CSV by analyze; no in-job meta, no repeat check")
    build = build_g if exp == "g" else build_sample if model == "llama_sample" else build_f
    E.write_json(out, build(df, meta))


def dry(exp, model):
    D.check_wordings()
    tok = L.load_tokenizer(model)
    items = B.test_items()
    built = f_built(tok, model, items) if exp == "f" else [g_rows(tok, it) for it in items]
    check_tokens(built, tok, prior_csv(model, "f") if exp == "f" else os.path.join(E.RES, "explore_e4d_llama.csv"),
                 arms=None if exp == "f" else REUSED)
    n = {}
    for rows in built:
        for r in rows:
            n.setdefault(r["layout"], []).append(len(L.encode(tok, r["prompt"])))
    return dict(exp=exp, model=model, prompts=sum(map(len, n.values())), tokens=int(sum(map(sum, n.values()))),
                by_arm={a: dict(prompts=len(v), tokens=int(sum(v))) for a, v in n.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["score", "derive", "sample", "h", "analyze", "dry"])
    ap.add_argument("--exp", choices=["f", "g"])
    ap.add_argument("--model", choices=D.MODELS + ("llama_sample",))
    a = ap.parse_args(argv)
    if a.cmd in ("h", "derive", "sample"):
        return dict(h=h, derive=derive, sample=score_sample)[a.cmd]()
    assert a.exp, "--exp is required"
    model = a.model or ("llama" if a.exp == "g" else None)
    assert model and (a.exp == "f" or model == "llama"), "--model: f needs one; g is llama only"
    assert model != "llama_sample" or a.cmd == "analyze", "llama_sample: run with `sample`; --model is for analyze"
    if a.cmd == "score":
        score_f(model) if a.exp == "f" else score_g()
    elif a.cmd == "analyze":
        analyze(a.exp, model)
    else:
        print(json.dumps(dry(a.exp, model), indent=1))


if __name__ == "__main__":
    main()
