"""EXPLORE card "E9b" (EXPLORE_CARDS.md): E9's decode check on two Llama-3.1-8B prompt sets it did not cover. Rung 0,
no prereg, not a CONFIRM. Bugged code only, E4d's batch-1 unpadded path, wording ids 4..20.

  score      RUNS A MODEL (runner job only) -> results/explore_e9b_llama.csv, then .json
  analyze    CPU: rebuilds the .json from the CSV if the job scored but did not write it
  dry        CPU: builds the sample, asserts prompts and token counts (tokenizer only)

  e4g    E4g's system and empty arms (never decoded): all 81 tasks x 2 arms = 162 rows
  e4e    E4e's 8 fillers (decoded so far at wording 4 only): the first 25 tasks x 8 = 200 rows
Task i takes wording i mod 17 and every arm of its set (E9's sampling rule). Prompts come from the builders the earlier
runs used (explore_e4f.g_rows, explore_e4e.task_rows). Forward, decode, bit-equality check and pass rule are
explore_e8_decode's (batch-1 path) and explore_e4f's, imported unchanged. The log holds progress only.
"""
import argparse, json, os, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import b8p0_lib as L
import explore_e14_lib as E
import explore_e4b as B
import explore_e4d as D
import explore_e4e as X
import explore_e4f as F
import explore_e8_decode as V

MODEL, QUALITY = "llama", "bug"
CAP_S = 20 * 60
CSV, JSON = (os.path.join(E.RES, f"explore_e9b_llama.{x}") for x in ("csv", "json"))
PRIOR = dict(e4g=os.path.join(E.RES, "explore_e4g_llama.csv"), e4e=os.path.join(E.RES, "explore_e4e_llama.csv"))


def arms_of(fillers):
    return dict(e4g=F.NEW_ARMS, e4e=X.filler_names(fillers))


def plan(tok, items, fillers):
    """One batch-1 unit per sampled row, e4g first."""
    arms, units = arms_of(fillers), []
    build = dict(e4g=lambda it, w: F.g_rows(tok, it, wordings=w), e4e=lambda it, w: X.task_rows(tok, it, fillers, wordings=w))
    for path, cap in (("e4g", len(items) * len(arms["e4g"])), ("e4e", V.CAP_ROWS)):
        for i, wi in V.pick(len(items), len(arms[path]), len(D.WORDINGS), cap):
            rows = [r for r in build[path](items[i], (D.WORDINGS[wi],)) if r["layout"] in arms[path]]
            assert [r["layout"] for r in rows] == list(arms[path]) and {r["quality"] for r in rows} == {QUALITY}
            units += [dict(kind="batch1", ids=L.encode(tok, r["prompt"]),
                           take=[(0, V.key(path, r["task_id"], QUALITY, r["layout"], r["wording"]))]) for r in rows]
    return units


def prior_table(fillers, files=PRIOR):
    parts = []
    for path, f in files.items():
        d = pd.read_csv(f, dtype={"task_id": str})
        d = d[d.layout.isin(arms_of(fillers)[path])].assign(path=path)
        parts.append(d.rename(columns={"ld": "ld_prior", "n_tokens": "n_tokens_prior"})[V.KEY + ["ld_prior", "n_tokens_prior"]])
    return pd.concat(parts, ignore_index=True)


def direction(g):
    """Word against sign(LD), with the side of every mismatch and the exact ties of the native logits."""
    w = g.word.fillna("")
    rej_app, app_rej = (w == "APPROVE") & (g.ld < 0), (w == "REJECT") & (g.ld > 0)
    return dict(F.agreement(g), n_ld_reject_word_approve=int(rej_app.sum()), n_ld_approve_word_reject=int(app_rej.sum()),
                n_mismatch_at_native_tie=int(((rej_app | app_rej) & (g.ld_native == 0)).sum()))


def build(df, meta, planned, prior):
    """planned: {path: rows}. The pass rule is applied to each set separately."""
    return dict(card="E9b readout decode check", rung=0, lane="EXPLORE", label=V.LABEL, model=MODEL, quality=QUALITY,
                sets={p: dict(check=V.check(df[df.path == p], n), prior_run_check=V.prior_check(df[df.path == p], prior),
                              by_arm={a: dict(direction(g), continuation=F.continuation_check(g))
                                      for a, g in df[df.path == p].groupby("layout")})
                      if (df.path == p).any() else dict(check=None, rows_planned=n, n=0, passed=False, instrument_status="UNVALIDATED",
                                                    note="no row of this set before the time cap")
                      for p, n in planned.items()},
                run=meta, scope="immediate first-token verdicts on these prompts, bugged code; not reasoned verdicts")


def count(units):
    out = {}
    for u in units:
        out[u["take"][0][1]["path"]] = out.get(u["take"][0][1]["path"], 0) + 1
    return out


def setup():
    D.check_wordings()
    tok, fillers = L.load_tokenizer(MODEL), X.load_fillers()
    units, prior = plan(tok, B.test_items(), fillers), prior_table(fillers)
    return tok, units, prior, V.check_tokens(units, prior)


def score():
    started = time.time()
    B.refuse_existing(CSV, JSON)
    tok, units, prior, n_tok = setup()                                 # every prompt assert runs before any forward
    mdl = B.load_model(MODEL)
    df, meta = V.run(units, tok, MODEL, mdl, cap_s=CAP_S - (time.time() - started))
    meta.update(V.meta_common(MODEL, started), code_sha256=L.sha_file(os.path.abspath(__file__)),
                token_cells_equal_to_prior=n_tok, prior_csv_sha256={os.path.basename(p): L.sha_file(p) for p in PRIOR.values()})
    D.write_csv(CSV, df)
    meta["csv_sha256"] = L.sha_file(CSV)
    E.write_json(JSON, build(df, meta, count(units), prior))
    print("written", os.path.basename(CSV), os.path.basename(JSON), flush=True)


def analyze():
    B.refuse_existing(JSON)
    _, units, prior, _ = setup()
    df = pd.read_csv(CSV, dtype={"task_id": str})
    E.write_json(JSON, build(df, dict(csv_sha256=L.sha_file(CSV), note="rebuilt from the CSV by analyze"), count(units), prior))


def dry():
    _, units, _, n_tok = setup()
    k = pd.DataFrame([u["take"][0][1] for u in units])
    print(json.dumps(dict(rows=count(units), token_cells_equal_to_prior=n_tok, wordings=int(k.wording.nunique()),
                          tasks=k.groupby("path").task_id.nunique().to_dict(),
                          per_arm=k.groupby(["path", "layout"]).size().rename(lambda x: str(x)).to_dict().__repr__(),
                          mean_tokens=round(sum(len(u["ids"]) for u in units) / len(units), 1)), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("cmd", choices=["score", "analyze", "dry"])
    dict(score=score, analyze=analyze, dry=dry)[ap.parse_args().cmd]()
