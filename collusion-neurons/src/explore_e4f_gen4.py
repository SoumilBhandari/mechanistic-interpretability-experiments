"""EXPLORE card E4f, "Advisor revision (pre-data)": Llama user / own / merged / "Noted." generated IN FULL. Rung 0.

  score     RUNS A MODEL (runner job only) -> results/explore_e4f_llama_gen4.csv, then .json
  analyze   CPU: rebuilds the .json from the CSV if the job scored but did not write it

The cells are E4d's Llama cells (its four arms, merged included; E4d's own task_rows), bugged code, E4d's 81 tasks and
17 wordings: 5,508 generations. Everything else is explore_e4f unchanged (batch-1 greedy path, bit-equal LD check on
the sample and every 200th row, parsing), except that EVERY row is decoded to the verdict word: no stop at the first
answer token. The run log holds progress only.
"""
import os, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import explore_e4f as F
from explore_e4f import B, D, E, L, X

NAME = "llama_gen4"
ARMS = D.ARMS["llama"]                                   # user, own, merged, filler ("Noted.")
CONTRASTS = {"own_minus_user": ("own", "user"), "own_minus_merged": ("own", "merged"),
             "own_minus_noted": ("own", "filler")}
CAP_S = 120 * 60                                         # job time from score() entry
PRIOR = "explore_e4d_llama.csv"


class FullDecoder(F.Decoder):
    """E4f's Decoder with the pre-data cut off: every row is decoded to the word."""

    def decode(self, mdl, first, cache, sample, dev):
        return super().decode(mdl, first, cache, True, dev)


def built_rows(tok, items, wordings=D.WORDINGS):
    return [[r for r in D.task_rows(tok, "llama", it, wordings=wordings) if r["quality"] == F.QUALITY] for it in items]


def analyze_frame(df, n_tasks=None):
    n_tasks = n_tasks or B.N_TEST
    ids = D.done_ids(df)
    assert set(df.model) == {"llama"} and set(df.quality) == {F.QUALITY} and set(df.layout) == set(ARMS)
    assert df.task_id.nunique() == n_tasks and df.decoded.astype(bool).all()
    assert len(df) == n_tasks * len(ARMS) * len(ids) and not df.duplicated(D.KEY).any() and len(ids) >= 2
    d = F.with_values(df)
    cube = {v: {a: D.cube(d, v, a, F.QUALITY, ids) for a in ARMS} for v in F.METRICS}
    answer = [L.PINS["llama"]["approve"], L.PINS["llama"]["reject"]]
    return dict(n_wordings=len(ids), wording_ids=list(ids), agreement_overall=F.agreement(df),
                agreement_by_arm={a: F.agreement(g) for a, g in df.groupby("layout")},
                first_token_to_word_check=F.continuation_check(df),
                first_token_not_answer={a: int((~g.first_id.isin(answer)).sum()) for a, g in df.groupby("layout")},
                argmax_native_differs_from_fp32=int((df.first_id != df.first_id_fp32).sum()),
                new_tokens={a: float(g.n_new.mean()) for a, g in df.groupby("layout")},
                cell_means={a: {v: float(cube[v][a].mean()) for v in F.METRICS} for a in ARMS},
                contrasts={k: {v: X.est2(cube[v][a] - cube[v][b]) for v in F.METRICS}
                           for k, (a, b) in CONTRASTS.items()})


def reading(a, n_w):
    """The revision's Reading: each rate contrast's calibrated class; E4d's LD signs are + user, + merged, - noted."""
    if n_w < F.MIN_W or a is None:
        return dict(read=False, text=f"no reading: N = {n_w} complete wordings < {F.MIN_W}")
    want = dict(own_minus_user="above_0", own_minus_merged="above_0", own_minus_noted="below_0")
    cls = {k: B.ci_class(a["contrasts"][k]["approve"]["calibrated"]) for k in want}
    return dict(read=True, classes=cls, ld_pattern_appears={k: cls[k] == want[k] for k in want})


def build(df, meta, n_tasks=None):
    ids = D.done_ids(df)
    a = analyze_frame(df, n_tasks) if len(ids) >= 2 else None
    return dict(card="E4f", part="Llama gen4 (advisor revision)", rung=0, lane="EXPLORE", label=F.LABEL, model="llama",
                quality=F.QUALITY, n_wordings=len(ids), wording_ids=list(ids), partial=len(ids) < len(D.WORDING_IDS),
                analysis=a, reading=reading(a, len(ids)),
                prior_run_check=F.prior_check(df, os.path.join(E.RES, PRIOR)), run=meta,
                ci="t-Satterthwaite, wording random (tci_fixed)")


def score():
    started = time.time()
    B.refuse_existing(F.path_of("f", NAME, "csv"), F.path_of("f", NAME, "json"))
    D.check_wordings()
    tok = L.load_tokenizer("llama")
    built = built_rows(tok, B.test_items())                                # every assert runs before any forward
    assert len(built) == B.N_TEST
    cells = F.check_tokens(built, tok, os.path.join(E.RES, PRIOR))
    decoder = FullDecoder(tok, "llama")
    mdl = B.load_model("llama")
    cap = CAP_S - (time.time() - started)
    assert cap > 0, ("no time left under the cap", cap)
    with F.grid("llama", ARMS):
        df, meta = D.run(built, "llama", tok, mdl, cap_s=cap, scorer=decoder)
    df = F.attach(df, decoder.records)
    meta.update(F.common_meta("llama", started), forwards_checked_against_score_rows=decoder.checked,
                max_new=F.MAX_NEW, token_cells_equal_to_prior=cells,
                prior_csv_sha256=L.sha_file(os.path.join(E.RES, PRIOR)), f_code_sha256=L.sha_file(F.__file__))
    meta["code_sha256"] = L.sha_file(os.path.abspath(__file__))
    F.finish("f", NAME, df, meta, started, lambda m: build(df, m))


def analyze():
    out, csv = F.path_of("f", NAME, "json"), F.path_of("f", NAME, "csv")
    B.refuse_existing(out)
    df = pd.read_csv(csv, dtype={"task_id": str}, keep_default_na=False)
    E.write_json(out, build(df, dict(csv_sha256=L.sha_file(csv), note="rebuilt from the CSV by analyze")))


if __name__ == "__main__":
    assert sys.argv[1:] in (["score"], ["analyze"]), "usage: explore_e4f_gen4.py score|analyze"
    score() if sys.argv[1] == "score" else analyze()
