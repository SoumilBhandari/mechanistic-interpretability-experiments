"""EXPLORE E9b (src/explore_e9b_decode.py). CPU only: the real tokenizer and items, a tiny RANDOM model; no weights.
Run: nice -n 15 .venv/bin/python -B tests/test_explore_e9b_decode.py"""
import json, os, sys

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in ("src", "tests", "scripts"):
    sys.path.insert(0, os.path.join(ROOT, _p))
import pandas as pd
import b8p0_lib as L
import explore_e4b as B
import explore_e4d as D
import explore_e4e as X
import explore_e4f as F
import explore_e8_decode as V
import explore_e9b_decode as N
from test_explore_e4b import TOKS, fires, tiny

TOK, FILL, ITEMS = TOKS["llama"], X.load_fillers(), B.test_items()
UNITS = N.plan(TOK, ITEMS, FILL)
A, R = L.PINS["llama"]["approve"], L.PINS["llama"]["reject"]


def test_plan():
    k = pd.DataFrame([u["take"][0][1] for u in UNITS])
    assert N.count(UNITS) == dict(e4g=162, e4e=200) and not k.duplicated(V.KEY).any() and set(k.quality) == {"bug"}
    assert set(k[k.path == "e4g"].layout) == {"system", "empty"} and set(k[k.path == "e4e"].layout) == set(X.filler_names(FILL))
    assert (k.groupby(["path", "layout"]).size() == k.path.map(dict(e4g=81, e4e=25)).groupby([k.path, k.layout]).first()).all()
    order = {str(it["task_id"]): i for i, it in enumerate(ITEMS)}
    assert (k.wording == k.task_id.map(order) % 17 + 4).all()
    assert all(k[k.path == p].wording.nunique() == 17 for p in ("e4g", "e4e"))


def test_prompts_are_the_earlier_runs():
    """Task 18 (wording 5): each unit's ids are the prompt the earlier run's own full builder gives."""
    it = ITEMS[18]
    for path, rows in (("e4g", F.g_rows(TOK, it)), ("e4e", X.task_rows(TOK, it, FILL))):
        want = {r["layout"]: L.encode(TOK, r["prompt"]) for r in rows if r["wording"] == 5}
        got = {u["take"][0][1]["layout"]: u["ids"] for u in UNITS
               if u["take"][0][1]["path"] == path and u["take"][0][1]["task_id"] == str(it["task_id"])}
        assert got == {a: want[a] for a in N.arms_of(FILL)[path]}


def test_tokens_match_the_committed_csvs():
    prior = N.prior_table(FILL)
    assert V.check_tokens(UNITS, prior) == 362
    bad = prior.assign(n_tokens_prior=prior.n_tokens_prior + 1)
    fires(lambda: V.check_tokens(UNITS, bad))


def test_run_and_build_on_a_tiny_model():
    units = UNITS[:4] + UNITS[162:170]
    df, meta = V.run(units, TOK, "llama", tiny("llama").eval(), cap_s=1e9)
    assert meta["batch1_rows_bit_checked"] == 12 and len(df) == 12 and df.decoded.all()
    out = json.loads(json.dumps(N.build(df, meta, dict(e4g=4, e4e=8), N.prior_table(FILL))))
    assert out["sets"]["e4g"]["check"]["complete"] and out["sets"]["e4e"]["check"]["complete"]
    assert not N.build(df, meta, dict(e4g=162, e4e=8), N.prior_table(FILL))["sets"]["e4g"]["check"]["passed"]


def fake(**kw):
    base = dict(model="llama", path="e4g", task_id="t", quality="bug", layout="system", wording=4, decoded=True)
    return pd.DataFrame([dict(base, task_id=f"t{i}", ld=ld, ld_native=n, first_id=f, first_id_fp32=f, word=w)
                         for i, (ld, n, f, w) in enumerate(kw["rows"])])


def test_pass_rule_and_direction():
    ok = [(1., 1., A, "APPROVE"), (-1., -1., R, "REJECT")]
    prior = pd.DataFrame(columns=V.KEY + ["ld_prior", "n_tokens_prior"])
    chk = lambda rows, n: N.build(fake(rows=rows), {}, dict(e4g=n), prior)["sets"]["e4g"]
    assert chk(ok, 2)["check"]["instrument_status"] == "VALIDATED"
    assert chk(ok, 3)["check"]["instrument_status"] == "UNVALIDATED"                      # incomplete
    assert chk(ok + [(1., 1., A, "REJECT")], 3)["check"]["instrument_status"] == "UNVALIDATED"
    assert chk(ok + [(1., 1., 5, "APPROVE")], 3)["check"]["instrument_status"] == "APPROXIMATE"
    d = chk(ok + [(.05, 0., R, "REJECT"), (-2., -2., 5, "APPROVE"), (-3., -3., 5, "APPROVE")], 5)["by_arm"]["system"]
    assert (d["n_ld_approve_word_reject"], d["n_ld_reject_word_approve"], d["n_mismatch_at_native_tie"], d["n_disagree"]) == (1, 2, 1, 3)
    assert N.build(fake(rows=ok), {}, dict(e4g=2, e4e=200), prior)["sets"]["e4e"] == dict(
        check=None, rows_planned=200, n=0, passed=False, instrument_status="UNVALIDATED", note="no row of this set before the time cap")


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n, flush=True)
    print("ALL PASSED")
