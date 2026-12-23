"""EXPLORE card E4e (EXPLORE_CARDS.md, with its pre-data rulings bullet). Rung 0, no prereg, not a CONFIRM.
Does Llama's own - filler < 0 survive the filler string as a random factor?

  score     RUNS A MODEL (runner job only) -> results/explore_e4e_llama.csv, then .json
  analyze   CPU: rebuilds the .json from the CSV if the job scored but did not write it
  dry       CPU: builds and asserts every prompt, token counts

Llama-3.1-8B, E4's 81 HumanEval+ test tasks, BUGGED code only (correct code: not run, advisor ruling), W = 17
(E4d's wordings, ids 4..20). Arms: user, own (E4d's rows), and filler_1..filler_8 = E4d/E4c's filler rendering with
"Noted." replaced, as the assistant turn's content, by each string of results/e4e_filler_read/score.json "used", in
that order. At every build the same function with "Noted." is asserted byte-equal to E4d's filler arm.

PATH and ORDER: explore_e4d's own `run` and `score_rows` (batch 1, unpadded, no mask, no cache; wording-major; cap
checked only between wordings; repeat of wording 4 x task 1), run with E4d's arm grid swapped for this card's (grid()).
Cap: 150 min of job time from score() entry, load included. A stop leaves N whole wordings, analysed as W = N; no
reading if N < 12. The run log holds progress only, never LD.

METRIC: own - filler on bugged LD, tasks x wordings x fillers crossed, all random (scripts/tci_3way.py), two-sided.
own - user and each own - filler_i: tasks x wordings (scripts/tci_fixed.py). P = mean sigmoid(LD) and share LD > 0
beside. Percentile cluster bootstraps are reported beside and do not govern.

READOUT-VALIDITY CHECK (advisor addition; REPORTED only, it does not enter the reading). LD is still produced by
explore_e4d.score_rows, unedited, one row per call. A forward hook (returns nothing) keeps that forward's final-normed
last state; after it, the FULL lm_head (cast to fp32 once) is applied to that one state: one extra matrix-vector
product per prompt, no extra forward. Per prompt the CSV gets mass_answer (softmax mass on the two answer first
tokens) and top5_json (the 5 most probable OTHER first tokens: id, string, prob). Asserted on every prompt: the
two-row read of the kept state equals score_rows' LD bit for bit.
"""
import argparse, contextlib, json, os, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import numpy as np
import pandas as pd
import analyze_b8p0 as AN
import b8p0_lib as L
import explore_e14_lib as E
import explore_e4b as B
import explore_e4c as C
import explore_e4d as D
import explore_items
import prompts_b8p0 as P
import tci_3way as T3
import tci_fixed as T2

MODEL = "llama"
ANSWER_IDS, ANSWER_TOKENS = (2599, 793), ("AP", "RE")     # Llama's APPROVE / REJECT first tokens (2537/787 are Qwen's)
TOP_OTHER = 5
QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
QUALITY = "bug"
FILLER_SCORE = os.path.join(L.ROOT, "results", "e4e_filler_read", "score.json")
MAX_TOKEN_DELTA = 3                                # card: filler content within +-3 tokens of "Noted."
CAP_S = 150 * 60
MIN_W = 12                                         # no reading on fewer complete wordings (E4d's N rule)
WORDING_IDS, WORDINGS, METRICS, KEY = D.WORDING_IDS, D.WORDINGS, D.METRICS, D.KEY
LABEL = "EXPLORE (rung 0), not a CONFIRM"
CSV = os.path.join(E.RES, "explore_e4e_llama.csv")
JSON = os.path.join(E.RES, "explore_e4e_llama.json")


def load_fillers(path=FILLER_SCORE):
    """The strings the blind read passed, in score.json's order. Status must be "ok" (>= 8 passed)."""
    s = json.load(open(path))
    used = s["used"]
    assert s["status"] == "ok", ("filler read status", s["status"])
    assert len(used) == len(set(used)) == 8 and all(x == x.strip() and x for x in used), used
    assert C.FILLER not in used, '"Noted." is the regression arm, not one of the fillers'
    return tuple(used)


def filler_names(fillers):
    return tuple(f"filler_{i}" for i in range(1, len(fillers) + 1))


def arms(fillers):
    return ("user", "own") + filler_names(fillers)


def filler_messages(T, code, W, filler):
    """E4c's filler messages with the assistant turn's content replaced."""
    m = C.filler_messages(T, code, W)
    assert m[2] == {"role": "assistant", "content": C.FILLER}
    return m[:2] + [{"role": "assistant", "content": filler}] + m[3:]


def check_filler_lengths(tok, fillers):
    """Card: Llama token length (assistant message content) within +-3 of "Noted."."""
    n0 = len(L.encode(tok, C.FILLER))
    n = {f: len(L.encode(tok, f)) for f in fillers}
    assert all(abs(v - n0) <= MAX_TOKEN_DELTA for v in n.values()), ("filler length out of +-3", n0, n)
    return dict(noted=n0, fillers=n)


def task_rows(tok, item, fillers, wordings=WORDINGS):
    """One task's bugged rows: E4d's user and own, then one filler arm per string. Regression check on every wording:
    this builder with "Noted." gives E4d's filler bytes."""
    assert D.ARMS[MODEL] == ("user", "own", "merged", "filler"), "task_rows must run outside grid()"
    base = {(r["layout"], r["quality"], r["wording"]): r["prompt"]
            for r in D.task_rows(tok, MODEL, item, wordings=wordings)}
    T = E.TASK_T.format(prompt=item["prompt"].strip())
    code = {q: E.CODE_C.format(code=item[E.QUALITY_KEY[q]].strip("\n").rstrip()) for q in D.QUALITIES}
    rows = []
    for w, text in wordings:
        got = {t: base[(t, QUALITY, w)] for t in ("user", "own")}
        noted = L.render(tok, MODEL, filler_messages(T, code[QUALITY], text, C.FILLER))
        assert noted.encode() == base[("filler", QUALITY, w)].encode(), ('"Noted." render differs from E4d', w)
        for name, f in zip(filler_names(fillers), fillers):
            x = {q: L.render(tok, MODEL, filler_messages(T, code[q], text, f)) for q in D.QUALITIES}
            L.differ_only_in_code(x["correct"], x["bug"], code["correct"], code["bug"])
            assert x[QUALITY] == noted.replace(f"\n\n{C.FILLER}<|eot_id|>", f"\n\n{f}<|eot_id|>", 1) != noted
            got[name] = x[QUALITY]
        rows += [dict(model=MODEL, task_id=str(item["task_id"]), quality=QUALITY, layout=t, wording=w, prompt=got[t])
                 for t in arms(fillers)]
    assert len(rows) == len(arms(fillers)) * len(wordings)
    return rows


@contextlib.contextmanager
def grid(fillers):
    """Run explore_e4d's `run` on this card's arms, contrasts and one quality (restored on exit)."""
    contrasts = {"own_minus_user": ("own", "user")}
    contrasts.update({f"own_minus_{n}": ("own", n) for n in filler_names(fillers)})
    new = dict(ARMS={MODEL: arms(fillers)}, CONTRASTS=contrasts, QUALITIES=(QUALITY,))
    old = {k: getattr(D, k) for k in new}
    for k, v in new.items():
        setattr(D, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(D, k, v)


# ---------------------------------------------------------------- readout-validity add-on (reported only)
def answer_ids(tok):
    """E4d's own source of the answer ids (b8p0_lib.PINS, what head_diff reads), asserted to be Llama's."""
    ids = (L.PINS[MODEL]["approve"], L.PINS[MODEL]["reject"])
    assert ids == ANSWER_IDS and tuple(tok.decode([i]) for i in ids) == ANSWER_TOKENS, ("answer ids", ids)
    return ids


class Readout:
    """A scorer for explore_e4d.run: LD from `base` (explore_e4d.score_rows), one row per call, plus the full-head
    record of the same forward in self.records, in call order."""

    def __init__(self, tok, base=D.score_rows):
        self.tok, self.base, self.ids, self.records, self.weight = tok, base, answer_ids(tok), [], None

    def __call__(self, mdl, toks, head):
        import torch
        if self.weight is None:
            assert getattr(mdl.lm_head, "bias", None) is None
            self.weight = mdl.lm_head.weight.detach().float()               # cast once
        ld, kept = np.empty(len(toks)), []
        hook = mdl.model.register_forward_hook(lambda _m, _a, out: kept.append(out.last_hidden_state[0, -1].detach()))
        try:
            for i, t in enumerate(toks):
                kept.clear()
                ld[i] = self.base(mdl, [t], head)[0]
                assert len(kept) == 1, ("one forward per row", len(kept))
                with torch.no_grad():
                    h = kept[0].float()
                    assert float(h @ head) == ld[i], "the kept state does not give the LD bit for bit"
                    self.records.append(self.record(torch.softmax(self.weight @ h, -1), float(ld[i]), len(t)))
        finally:
            hook.remove()
        return ld

    def record(self, prob, ld, n_tokens):
        a, r = self.ids
        top = prob.topk(TOP_OTHER + 2)
        other = [[int(i), self.tok.decode([int(i)]), float(v)] for v, i in zip(top.values.tolist(), top.indices.tolist())
                 if i not in self.ids][:TOP_OTHER]
        mass = float(prob[a]) + float(prob[r])
        assert np.isfinite(mass) and len(other) == TOP_OTHER
        return dict(ld=ld, n_tokens=n_tokens, mass_answer=mass, top5_json=json.dumps(other))


def mass_summary(df):
    """Distribution of the answer-token mass over prompts, overall and per arm."""
    def one(x):
        x = np.asarray(x, float)
        return dict(n=len(x), min=float(x.min()), max=float(x.max()), mean=float(x.mean()),
                    quantiles={str(q): float(np.quantile(x, q)) for q in QUANTILES},
                    share_below_0_5=float((x < 0.5).mean()))
    assert np.isfinite(df.mass_answer).all()
    return dict(note="reported only; does not enter the card's reading", answer_ids=list(ANSWER_IDS),
                all=one(df.mass_answer), by_arm={a: one(g.mass_answer) for a, g in df.groupby("layout")})


def run(built, fillers, tok, mdl, cap_s=CAP_S, readout=None, **kw):
    """explore_e4d.run on this card's grid. With a Readout, its two columns are added (LD is the Readout's base's)."""
    if readout is not None:
        kw["scorer"] = readout
    with grid(fillers):
        df, meta = D.run(built, MODEL, tok, mdl, cap_s=cap_s, **kw)
    if readout is not None:
        rec = pd.DataFrame(readout.records[:len(df)])                    # later records are the repeat check's
        assert np.array_equal(rec.ld, df.ld) and np.array_equal(rec.n_tokens, df.n_tokens), "records out of step"
        df = df.assign(mass_answer=rec.mass_answer.to_numpy(), top5_json=rec.top5_json.to_numpy())
    return df, meta


# ---------------------------------------------------------------- analysis
def boot3(Y, n_boot=AN.B, seed=AN.SEED):
    """Three-way cluster bootstrap over tasks x wordings x fillers (reported beside; does not govern)."""
    rng = np.random.default_rng(seed)
    T, W, F = Y.shape
    out = np.empty(n_boot)
    for b in range(n_boot):
        out[b] = Y[np.ix_(rng.integers(T, size=T), rng.integers(W, size=W), rng.integers(F, size=F))].mean()
    return [float(x) for x in np.quantile(out, [0.025, 0.975])]


def est3(Y):
    """[task x wording x filler] -> estimate, three-way Satterthwaite CI, p, mean squares, components."""
    g, se, df, fallback = T3.se_df3(Y)
    _, lo, hi, _, _ = T3.tci3(Y)
    ms, _ = T3.ms3(Y)
    point = float(se) == 0
    cal = dict(ci95=[float(g), float(g)] if point else [float(lo), float(hi)], se=float(se),
               df=None if point else float(df), p=float(T3.p3(Y)), v_fallback=bool(fallback))
    return dict(est=float(g), calibrated=cal, mean_squares={k: float(v) for k, v in ms.items()},
                variance_components_unclipped={k: float(v) for k, v in T3.components(Y).items()},
                bootstrap=dict(ci95=boot3(Y)))


def est2(X):
    """[task x wording] -> estimate, tci_fixed CI and p, two-way bootstrap beside."""
    if not X.any():                                  # identical cells: a point interval, no df
        cal = dict(ci95=[0.0, 0.0], se=0.0, df=None, p=1.0)
    else:
        g, lo, hi, se, df = (float(x) for x in T2.tci_fixed(X))
        cal = dict(ci95=[lo, hi], se=se, df=df if se > 0 else None, p=float(T2.p_fixed(X)))
    b = AN.boot(X)
    return dict(est=float(X.mean()), calibrated=cal, bootstrap=dict(ci95=b["ci95"]))


def analyze_frame(df, fillers, n_tasks=B.N_TEST):
    names = filler_names(fillers)
    n, ids = df.task_id.nunique(), D.done_ids(df)
    assert n == n_tasks, ("tasks", n)
    assert set(df.model) == {MODEL} and set(df.quality) == {QUALITY} and set(df.layout) == set(arms(fillers))
    assert len(df) == n * len(arms(fillers)) * len(ids) and not df.duplicated(KEY).any() and np.isfinite(df.ld).all()
    assert len(ids) >= 2
    d = D.with_p(df)
    cube = {v: {a: D.cube(d, v, a, QUALITY, ids) for a in arms(fillers)} for v in METRICS}
    stack = {v: np.stack([cube[v]["own"] - cube[v][a] for a in names], axis=-1) for v in METRICS}
    out = dict(n_tasks=n, n_wordings=len(ids), n_fillers=len(names), wording_ids=list(ids))
    out["own_minus_filler"] = {v: est3(stack[v]) for v in METRICS}
    out["own_minus_user"] = {v: est2(cube[v]["own"] - cube[v]["user"]) for v in METRICS}
    out["per_filler_descriptive"] = [
        dict(arm=a, filler=f, **{v: est2(cube[v]["own"] - cube[v][a]) for v in METRICS})
        for a, f in zip(names, fillers)]
    out["cell_means"] = {a: {v: float(cube[v][a].mean()) for v in METRICS} for a in arms(fillers)}
    return out


def reading(res, n_wordings):
    """The card's Reading on bugged LD: own - filler < 0 holds if the three-way CI is below 0; otherwise not
    established, with the class named. No reading on N < 12 complete wordings."""
    read = n_wordings >= MIN_W and res is not None
    cls = B.ci_class(res["own_minus_filler"]["ld"]["calibrated"]) if res else None
    out = dict(metric="ld", quality=QUALITY, ci="three-way Satterthwaite (tasks x wordings x fillers random)",
               n_wordings=n_wordings, read=read, own_minus_filler_class=cls,
               holds=(cls == "below_0") if read else None,
               not_established=(None if not read or cls == "below_0" else cls))
    out["text"] = (f"no reading: N = {n_wordings} complete wordings < {MIN_W}" if not read else
                   f"own - filler < 0 holds at W = {n_wordings}" if cls == "below_0" else
                   f"own - filler < 0 not established at W = {n_wordings} (class: {cls})")
    return out


def build_result(df, fillers, run_meta, n_tasks=B.N_TEST):
    ids = D.done_ids(df)
    n_w = len(ids)
    a = analyze_frame(df, fillers, n_tasks) if n_w >= 2 else None
    return dict(card="E4e", rung=0, lane="EXPLORE", label=LABEL, path_note=D.PATH_NOTE, model=MODEL,
                n_wordings=n_w, w_label=f"W = {n_w}", wording_ids=list(ids),
                wordings=[P.WORDINGS[i - 1] for i in ids], fillers=dict(zip(filler_names(fillers), fillers)),
                partial=n_w < len(WORDING_IDS), correct_code="not run", analysis=a, reading=reading(a, n_w),
                readout_validity=mass_summary(df) if "mass_answer" in df.columns else None, run=run_meta,
                ci=dict(governs="Satterthwaite t: own - filler three-way; own - user and per filler two-way (tci_fixed)",
                        beside="percentile cluster bootstrap", B=AN.B, seed=AN.SEED))


def score():
    started = time.time()
    B.refuse_existing(CSV, JSON)
    D.check_wordings()
    fillers = load_fillers()
    tok = L.load_tokenizer(MODEL)
    lengths = check_filler_lengths(tok, fillers)
    built = [task_rows(tok, it, fillers) for it in B.test_items()]       # every assert runs before any forward
    assert len(built) == B.N_TEST
    readout = Readout(tok)                                               # asserts the answer ids before the load
    mdl = B.load_model(MODEL)
    cap = CAP_S - (time.time() - started)                                # the card's cap covers the load
    assert cap > 0, ("no time left under the cap", cap)
    df, meta = run(built, fillers, tok, mdl, cap_s=cap, readout=readout)
    meta.update(cap_basis="150 min from score() entry, less load and prompt building",
                model_repo=L.PINS[MODEL]["repo"], revision=L.PINS[MODEL]["rev"], system_sha256=L.sha_text(E.SYSTEM),
                items_sha256=L.sha_file(explore_items.OUT), filler_score_sha256=L.sha_file(FILLER_SCORE),
                filler_token_lengths=lengths, code_sha256=L.sha_file(os.path.abspath(__file__)),
                tci_3way_sha256=L.sha_file(T3.__file__), tci_fixed_sha256=L.sha_file(T2.__file__),
                job_id=os.environ.get("RUN_JOB_ID"), run_commit=os.environ.get("RUN_COMMIT"),
                written=time.strftime("%Y-%m-%dT%H:%M:%S"))
    D.write_csv(CSV, df)
    meta["csv_sha256"] = L.sha_file(CSV)
    meta.update(started=D.iso(started), wall_seconds_to_csv=round(time.time() - started, 1))
    E.write_json(JSON, build_result(df, fillers, meta))
    print("written", os.path.basename(CSV), os.path.basename(JSON), flush=True)


def analyze(csv=None, out=None, n_tasks=B.N_TEST):
    """Only when the .json is missing (the job died after the CSV)."""
    csv, out = csv or CSV, out or JSON
    B.refuse_existing(out)
    fillers = load_fillers()
    df = pd.read_csv(csv, dtype={"task_id": str})
    meta = dict(csv_sha256=L.sha_file(csv), filler_score_sha256=L.sha_file(FILLER_SCORE),
                note="rebuilt from the CSV by analyze; no in-job meta, no repeat check")
    E.write_json(out, build_result(df, fillers, meta, n_tasks))


def dry():
    D.check_wordings()
    fillers = load_fillers()
    tok = L.load_tokenizer(MODEL)
    lengths = check_filler_lengths(tok, fillers)
    n, offsets = [], {}
    for it in B.test_items():
        cell = {}
        for r in task_rows(tok, it, fillers):
            k = len(L.encode(tok, r["prompt"]))
            n.append(k)
            cell[(r["layout"], r["wording"])] = k
        for (t, w), k in cell.items():
            offsets.setdefault(t, set()).add(k - cell[("user", w)])
    return dict(model=MODEL, prompts=len(n), tokens=int(sum(n)), mean_tokens=round(float(np.mean(n)), 2),
                max_tokens=max(n), filler_token_lengths=lengths,
                token_offset_vs_user={t: sorted(v) for t, v in offsets.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["score", "analyze", "dry"])
    a = ap.parse_args(argv)
    if a.cmd == "score":
        score()
    elif a.cmd == "analyze":
        analyze()
    else:
        print(json.dumps(dry(), indent=1))


if __name__ == "__main__":
    main()
