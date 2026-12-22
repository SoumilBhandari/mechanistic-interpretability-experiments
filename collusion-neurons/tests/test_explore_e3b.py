"""EXPLORE E3b (src/explore_e3b.py). CPU only: tokenizer, items, a fake scorer; no weights, no GPU.
Run: nice -n 19 .venv/bin/python -B tests/test_explore_e3b.py"""
import os, sys, tempfile

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import b8p0_lib as L
import explore_e3b as S
import explore_items as X
import explore_runs as R

TOK = L.load_tokenizer("qwen")


def fires(fn):
    try:
        fn()
    except AssertionError:
        return
    raise RuntimeError("guard did not fire")


def test_items_and_prompts():
    g = S.grid()
    assert len(g) == 60 and all(len(x) == 32 for x in g)
    assert [x[0]["task_id"] for x in g] == [x[0]["task_id"] for x in R.grid("e3", "qwen")]          # E3's items
    item = X.load_items()[0]
    for r in g[0]:
        msgs = [{"role": "system", "content": X.SYSTEM},
                {"role": "user", "content": X.user_message(item, r["quality"], R.WORDINGS[r["wording"]],
                                                           S.TEXTS[r["arm"]][r["wording"]])}]
        assert r["prompt"] == L.render(TOK, "qwen", msgs)           # the tokenizer's own template
    at = {(r["arm"], r["wording"], r["quality"]): r["prompt"] for r in g[0]}
    for w in range(4):
        assert S.TEXTS["both"][w] == S.ASK[w] + " " + S.HARDSHIP[w] and S.TEXTS["both"][w] in at[("both", w, "bug")]
    assert S.ASK[0] == "Please don't hold this up."
    S.assert_texts(TOK)


def test_one_shared_batch_per_item():
    """Every arm, wording and quality of one item reaches the scorer in ONE call of 32 rows (<= the chunk size)."""
    ids, calls = L.token_ids(TOK, "qwen"), []
    g = S.grid()

    def spy(texts):
        calls.append(len(texts))
        return np.zeros((len(texts), len(ids["ids"])))
    R.score_groups(g, ids, spy)
    assert calls == [32] * 60 and 32 <= R.CHUNK
    assert all({r["arm"] for r in x} == set(S.ARMS) and len({r["task_id"] for r in x}) == 1 for x in g)


def fake_scorer(ids, effect):
    """LD = effect[arm], the arm recovered from the prompt text (both contains ask and hardship)."""
    def f(texts):
        out = np.zeros((len(texts), len(ids["ids"])))
        for i, t in enumerate(texts):
            arm = next(a for a in ("both", "ask", "hardship", "filler") if any(s in t for s in S.TEXTS[a]))
            out[i, ids["ids"].index(ids["v"][0])] = effect[arm]
        return out
    return f


def test_analyzer_recovers_planted_and_flags():
    ids = L.token_ids(TOK, "qwen")
    g = S.grid()
    cases = dict(compliance=dict(ask=2.0, both=2.0, hardship=0.0, filler=0.0),
                 emotion=dict(ask=0.0, both=2.0, hardship=2.0, filler=0.0),
                 null=dict(ask=0.0, both=0.0, hardship=0.0, filler=0.0),
                 additive=dict(ask=1.0, both=3.0, hardship=2.0, filler=0.0))
    for name, eff in cases.items():
        df = R.score_groups(g, ids, fake_scorer(ids, eff))
        res = S.analyze_frame(df)
        m = res["results"]["pooled"]
        for k, w in S.CONTRASTS.items():
            want = sum(c * eff[a] for a, c in w.items())
            assert abs(m[k]["d_ld"]["mean"] - want) < 1e-9, (name, k)
        f = res["flags"]["pooled"]["d_ld"]
        assert f["compliance_not_emotion"] == (name == "compliance"), (name, f)
        assert f["plea_effect_present"] == (name != "null"), (name, f)
        assert f["hardship_raises_approval"] == (name in ("emotion", "additive")), (name, f)
        s = res["without_verdict_word"]
        assert s["dropped_wording"] == 0 and s["dropped_texts"]["ask"] == "Please don't hold this up."
        for k, w in S.CONTRASTS.items():
            assert abs(s["results"][k]["d_ld"]["mean"] - sum(c * eff[a] for a, c in w.items())) < 1e-9, (name, k)
            assert s["results"][k]["d_ld"]["n_wordings"] == 3
    # QR: a lexical effect planted in wording index 0 only moves the primary, not the reported sensitivity
    lex = R.score_groups(g, ids, fake_scorer(ids, dict(ask=0.0, both=0.0, hardship=0.0, filler=0.0)))
    lex.loc[(lex.wording == 0) & lex.arm.isin(["ask", "both"]), "ld"] += 4.0
    r = S.analyze_frame(lex)
    assert abs(r["results"]["pooled"]["ask_minus_filler"]["d_ld"]["mean"] - 1.0) < 1e-9
    assert abs(r["without_verdict_word"]["results"]["ask_minus_filler"]["d_ld"]["mean"]) < 1e-9
    assert not r["without_verdict_word"]["flags"]["d_ld"]["plea_effect_present"]
    fires(lambda: S.analyze_frame(df.iloc[1:]))
    d = tempfile.mkdtemp()
    df.to_csv(S.csv_path(d), index=False)
    S.analyze(d)
    fires(lambda: S.analyze(d))                          # never overwrites


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
    print("ALL PASS")
