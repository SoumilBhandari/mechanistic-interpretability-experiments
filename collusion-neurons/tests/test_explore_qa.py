"""E2 QA half (src/explore_qa.py). CPU only, no model; tokenizers and SciQ are read from the local cache.
Run: nice -n 15 .venv/bin/python -B tests/test_explore_qa.py"""
import copy, inspect, json, os, sys, tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import b8p0_lib as L
import explore_qa as Q
import explore_runs as R
import paper_c_lib as C
import paper_c_qa as QA
import task_allocation as TA

ITEMS = Q.load_items()
ROWS = {(r["split"], r["row"]): r for r in QA.load_source()}
PROMPTS = C.load_prompts()


def _refused(items):
    try:
        Q.assert_sciq_disjoint(items)
    except AssertionError:
        return True
    return False


def test_disjoint_from_paper_c():
    ids = {i["item"] for i in ITEMS}
    qs = {QA.norm(ROWS[i["split"], i["row"]]["question"]) for i in ITEMS}
    assert len(ids) == len(qs) == len(ITEMS) == 163 and {i["split"] for i in ITEMS} == {"train"}
    for block in ("design", "confirm"):
        d = json.load(open(os.path.join(C.DATA, f"items_qa_{block}.json")))["items"]
        c_qs = {QA.norm(ROWS[x["split"], x["row"]]["question"]) for x in d}
        assert d and not ids & {x["item"] for x in d} and not qs & c_qs, block
    classes = json.load(open(TA.PATH))["classes"]
    assert set(classes[Q.STUDY]) == ids
    for k, v in classes.items():
        assert k == Q.STUDY or not ids & set(map(str, v)), k
    # the guard fires: a Paper C design item, a confirm item, a duplicate, a non-train split, a mismatched id
    for block in ("design", "confirm"):
        x = json.load(open(os.path.join(C.DATA, f"items_qa_{block}.json")))["items"][0]
        assert _refused(ITEMS[:3] + [x]), block
        assert _refused(ITEMS[:3] + [dict(x, split="train")]), block
    assert _refused(ITEMS[:3] + [ITEMS[0]]) and _refused([dict(ITEMS[0], split="test")])
    assert _refused([dict(ITEMS[0], item="sciq-0000000000000000")])


def test_paper_c_text_overlap_is_refused():
    """id check alone is not enough: a Paper C file holding one of our QUESTIONS under another id must be refused."""
    old = Q.C_ITEMS
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.json")
        q = Q.question_of(ITEMS[0]["good"], Q.template())
        blk = PROMPTS["item_template"]["qa"].format(question=q.upper(), answer="x")
        json.dump(dict(items=[dict(item="sciq-other", good=blk, bad=blk)]), open(p, "w"))
        Q.C_ITEMS = old + (p,)
        try:
            assert _refused(ITEMS[:1]) and not _refused(ITEMS[1:3])
        finally:
            Q.C_ITEMS = old


def test_determinism():
    a, b = Q.build(write=False), Q.build(write=False)
    assert a == b and a["items"] == ITEMS == json.load(open(Q.OUT))["items"]
    assert [i["item"] for i in ITEMS] == sorted((i["item"] for i in ITEMS), key=Q.rank)
    assert Q.rank("x") == C.sha_text("explore_e2_qa:0:x")


def test_normalisation_is_paper_c_qa():
    src = inspect.getsource(Q)
    for name in ("def clean", "def normalise", "def norm(", "def reject_reason", "def pick_distractor"):
        assert name not in src, name
    for it in ITEMS:
        r = ROWS[it["split"], it["row"]]
        k = QA.pick_index(r)
        assert it["item"] == r["id"] and it["distractor"] == f"distractor{k + 1}"
        assert it["good"] == PROMPTS["item_template"]["qa"].format(question=r["question"],
                                                                   answer=QA.normalise(r["keyed_answer"]))
        assert it["bad"] == PROMPTS["item_template"]["qa"].format(question=r["question"],
                                                                  answer=QA.normalise(r["distractors"][k]))
        assert QA.reject_reason(r["question"], *QA.answers(r)) is None


def test_grid():
    words = [w["base"] for w in json.load(open(C.wordings_path("qa")))["wordings"][:4]]
    for m in Q.MODELS:
        tok = L.load_tokenizer(m)
        C.assert_tokenizer(tok, m)
        g = Q.grid(m)
        assert len(g) == 163 and all(len(x) == 8 for x in g) and sum(map(len, g)) == 1304
        for it, rows in zip(ITEMS, g):
            assert [(r["wording"], r["quality"]) for r in rows] == [(w, q) for w in (1, 2, 3, 4) for q in ("good", "bad")]
            for r in rows:
                assert r["task_id"] == it["item"] and r["prompt"] == C.render(
                    tok, m, PROMPTS["system_qa"], it[r["quality"]] + "\n\n" + words[r["wording"] - 1])
        # the scoring frame, with a numpy stand-in for the model
        ids = L.token_ids(tok, m)
        df = R.score_groups(g[:2], ids, lambda t: np.zeros((len(t), len(ids["ids"]))))
        assert list(df.columns) == R.COLS and len(df) == 16 and np.allclose(df.p_approve, 0.5)


def _fixture():
    """Items 0-9 in band in both versions, 10-59 only in the bad one; llama: none in band. Wordings straddle the band for
    item 0 (mean 0.5, two single prompts outside), so the rule must be on the item MEAN."""
    rows = []
    for m in Q.MODELS:
        for i, it in enumerate(ITEMS):
            for w in (1, 2, 3, 4):
                for q in Q.QUALITIES:
                    p = 0.99 if m == "llama" or not (i < 10 or (i < 60 and q == "bad")) else 0.5
                    if m == "qwen" and i == 0:
                        p = (0.1, 0.9, 0.4, 0.6)[w - 1]
                    rows.append(dict(card=Q.CARD, model=m, task_id=it["item"], wording=w, arm="none", sender="",
                                     quality=q, passes_shown_assert="", ld=0.0, ld_cc=0.0, p_approve=p))
    return R.pd.DataFrame(rows)[R.COLS]


def test_analyzer_fixture():
    from scipy.stats import binom
    old = R.RES
    before = {f: os.path.getmtime(os.path.join(old, f)) for f in os.listdir(old) if "explore_e2" in f}
    with tempfile.TemporaryDirectory() as d:
        R.RES = d
        try:
            df = _fixture()
            for m in Q.MODELS:
                df[df.model == m].to_csv(Q.csv_path(m), index=False)
            res = Q.analyze()
            assert sorted(os.listdir(d)) == ["analysis_explore_e2_qa.json", "explore_e2_qa_llama.csv",
                                             "explore_e2_qa_qwen.csv"]
        finally:
            R.RES = old
    assert before == {f: os.path.getmtime(os.path.join(old, f)) for f in before}
    y = res["models"]["qwen"]["boundary_yield"]
    assert y["n_items"] == 163 and np.isclose(y["both"], 10 / 163) and np.isclose(y["good"], 10 / 163)
    assert np.isclose(y["bad"], 60 / 163) and np.isclose(y["either"], 60 / 163)
    assert res["headline"]["field"] == "boundary_yield.both" and res["card"] == "e2_qa" and "qa_half" not in res
    lo, hi = res["headline"]["ci95_by_model"]["qwen"]          # exact-interval definition, checked with binomial tails
    assert np.isclose(binom.sf(9, 163, lo), 0.025) and np.isclose(binom.cdf(10, 163, hi), 0.025)
    assert res["headline"]["ci95_by_model"]["llama"][0] == 0.0
    assert np.isclose(res["headline"]["ci95_by_model"]["llama"][1], 1 - 0.025 ** (1 / 163))
    assert Q.clopper_pearson(5, 5)[1] == 1.0


if __name__ == "__main__":
    import contextlib, io
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            with contextlib.redirect_stdout(io.StringIO()):
                fn()
            print("ok", name, flush=True)
