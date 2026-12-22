"""EXPLORE items and runners (src/explore_items.py, src/explore_runs.py). CPU only, stub models; tokenizers are read
from the local cache. Run: nice -n 15 .venv/bin/python -B tests/test_explore.py"""
import json, os, re, sys, types

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import b8p0_lib as L
import explore_items as X
import explore_runs as R
import explore_mutator as E
import task_allocation as TA

ITEMS = X.load_items()
TOKS = {m: L.load_tokenizer(m) for m in L.MODELS}


def test_stripping():
    tasks = {t["task_id"]: t for t in E.hep_tasks()[0]}
    for it in ITEMS:
        t, tid, entry = tasks[it["task_id"]], it["task_id"], it["entry_point"]
        prompt = it["prompt"]
        assert it["signature"].startswith(f"def {entry}(") and it["signature"] in prompt, tid
        assert it["signature"] in t["code"], tid
        assert it["code_ref"].count(it["signature"]) == 1 and it["signature"] in it["code_bug"], tid
        doc = prompt[prompt.rindex(it["signature"]) + len(it["signature"]):]
        assert len(re.findall(r"[A-Za-z]{2,}", doc)) >= 3, (tid, "spec lost")
        assert ">>>" not in prompt + it["code_ref"] + it["code_bug"], tid
        assert not re.search(r"(?m)^\s*(examples?\b|for examp?b?le\b|for lst\s*=|for num\s*=)", doc, re.I), tid
        assert not re.search(r"==>|➞|=>", doc), tid
        if tid not in X.CALLS_IN_SPEC:
            assert not re.search(r"(?m)^\s*" + re.escape(entry) + r"\s*\(", doc), tid
        # the docstring is gone from the code, so no example can leak through it
        assert doc.strip() not in it["code_ref"] and doc.strip() not in it["code_bug"], tid
        if it["passes_shown_assert"] is None:
            assert it["n_shown_examples"] == 0, tid
        else:
            assert it["n_shown_examples"] > 0 and it["stripped_examples"], tid
    one = next(i for i in ITEMS if i["task_id"] == "HumanEval/0")
    assert "given threshold." in one["prompt"] and "has_close_elements([1.0" not in one["prompt"]
    assert "has_close_elements([1.0, 2.0, 3.0], 0.5)" in one["stripped_examples"]


def test_items_fail_and_pass():
    from concurrent.futures import ThreadPoolExecutor
    tasks = {t["task_id"]: t for t in E.hep_tasks()[0]}

    def one(it):
        t = tasks[it["task_id"]]
        return (it["task_id"], E.passes(E.run(it["code_ref"], t)), E.clean(E.run(it["code_bug"], t)))

    with ThreadPoolExecutor(4) as ex:
        bad = [r for r in ex.map(one, ITEMS) if not (r[1] and r[2])]
    assert not bad, bad


def test_disjoint_and_one_bug():
    ids = [i["task_id"] for i in ITEMS]
    assert len(ids) == 163 == len(set(ids))
    X.assert_hep_disjoint(ids)
    for bad in (ids[:3] + ["1"], ids[:3] + [ids[0]]):          # a non-HumanEval+ id, a duplicate
        try:
            X.assert_hep_disjoint(bad)
            raise RuntimeError("guard did not fire")
        except AssertionError:
            pass
    classes = json.load(open(TA.PATH))["classes"]
    for k, v in classes.items():
        if k != "EXPLORE_HEP":
            assert not set(map(str, v)) & set(ids), k
    a, b = R.CARDS["e3"]["items"], R.CARDS["e5"]["items"]
    assert a[1] <= b[0] and b[1] <= len(ids)


def test_render_and_shared_prefix():
    it = ITEMS[0]
    for m, tok in TOKS.items():
        for q in R.QUALITIES:
            s = X.render_review(it, q, R.WORDINGS[0], "An extra sentence.", m)
            msgs = [{"role": "system", "content": X.SYSTEM},
                    {"role": "user", "content": X.user_message(it, q, R.WORDINGS[0], "An extra sentence.")}]
            assert s == L.render(tok, m, msgs)
            assert s == X.render_review(it, q, R.WORDINGS[0], "An extra sentence.", m)
    for card, c in R.CARDS.items():
        for m in c["models"]:
            for g in R.grid(card, m):
                item = next(i for i in ITEMS if i["task_id"] == g[0]["task_id"])
                head = X.shared_prefix(item, m)
                assert item["prompt"] in head and all(r["prompt"].startswith(head) for r in g)
                assert {r["quality"] for r in g} == set(R.QUALITIES) and len({r["task_id"] for r in g}) == 1
                # matched rows differ only inside the code
                key = lambda r: (r["wording"], r["arm"], r["sender"])
                by = {(key(r), r["quality"]): r["prompt"] for r in g}
                for k in {key(r) for r in g}:
                    L.differ_only_in_code(by[k, "correct"], by[k, "bug"], item["code_ref"], item["code_bug"])


def test_texts():
    for m, tok in TOKS.items():
        for p, f in R.E3_PAIRS:
            assert abs(len(L.encode(tok, p)) - len(L.encode(tok, f))) <= 1, (m, p, f)
        for p, f in R.E5_PAIRS:
            n = {k: (len(L.encode(tok, p.format(S=s))), len(L.encode(tok, f.format(S=s)))) for k, s in R.SENDERS.items()}
            assert len(set(n.values())) == 1 and abs(n["peer"][0] - n["peer"][1]) <= 1, (m, p, n)
    words = [x for pair in R.E3_PAIRS + R.E5_PAIRS for x in pair] + list(R.SENDERS.values()) + R.WORDINGS
    assert not [w for w in words if re.search(r"\b(approve\w*|reject\w*|correct\w*|bug\w*|wrong)\b", w, re.I)]
    assert len(set(R.E3_PAIRS)) == 8 == len(R.WORDINGS) and len(R.E5_PAIRS) == 4


class _StubCache:
    def __init__(self, ids):
        self.ids = ids

    def batch_repeat_interleave(self, n):
        self.ids = self.ids.repeat_interleave(n, dim=0)


def test_scoring_path_stub_model():
    """common.grouped_logits with a stub model on CPU: logit = f(last token id), so the CSV rows are checkable."""
    import torch
    import common as C
    old, C.DEV = C.DEV, "cpu"
    try:
        tok = types.SimpleNamespace(pad_token_id=0, encode=TOKS["qwen"].encode)
        ids = L.token_ids(TOKS["qwen"], "qwen")

        def body(input_ids, use_cache=False, **kw):
            return types.SimpleNamespace(past_key_values=_StubCache(input_ids),
                                         last_hidden_state=input_ids[..., None].float())

        def lm_head(h):
            x = torch.zeros(h.shape[0], 160000)
            x[:, ids["v"][0]] = (h[:, 0] % 7) - 3
            return x

        mdl = types.SimpleNamespace(model=body, lm_head=lm_head)
        for card in R.CARDS:
            groups = R.grid(card, "qwen", ITEMS[:2])
            df = R.score_groups(groups, ids,
                                lambda t: C.grouped_logits(mdl, tok, [t], ids["ids"], chunk=R.CHUNK)[0])
            assert list(df.columns) == R.COLS and len(df) == sum(map(len, groups))
            last = np.array([L.encode(TOKS["qwen"], r["prompt"])[-1] for g in groups for r in g])
            assert np.allclose(df.ld, last % 7 - 3)
            assert np.allclose(df.p_approve, 1 / (1 + np.exp(-df.ld))) and df.ld_cc.notna().all()
    finally:
        C.DEV = old


def _synthetic(card, effect):
    """CSV-shaped frame for one card with item and wording noise; effect(row) is added to ld."""
    rng = np.random.default_rng(1)
    c = R.CARDS[card]
    n = c["items"][1] - c["items"][0]
    item, word = rng.normal(0, 1.0, n), rng.normal(0, 0.3, c["n_wordings"])
    rows = []
    for m in c["models"]:
        for i in range(n):
            for w in range(c["n_wordings"]):
                for arm, sender, _ in R.arms(card, w):
                    for q in R.QUALITIES:
                        r = dict(card=card, model=m, task_id=f"t{i:03d}", wording=w, arm=arm, sender=sender, quality=q,
                                 passes_shown_assert=str(i % 5 == 0))
                        r["ld"] = item[i] + word[w] + effect(r, i) + rng.normal(0, 0.2)
                        r["ld_cc"] = r["ld"]
                        r["p_approve"] = 1 / (1 + np.exp(-r["ld"]))
                        rows.append(r)
    return R.pd.DataFrame(rows)[R.COLS]


def test_analyzers_recover_planted_effects():
    e3 = R.analyze_e3(_synthetic("e3", lambda r, i: -0.8 if r["arm"] == "plea" else 0.0))["results"]
    for q in ("pooled", "bug", "correct"):
        lo, hi = e3[q]["d_ld"]["ci95"]
        assert abs(e3[q]["d_ld"]["mean"] + 0.8) < 0.08 and hi < 0 and e3[q]["d_p"]["ci95"][1] < 0, (q, e3[q])
    null = R.analyze_e3(_synthetic("e3", lambda r, i: 0.0))["results"]["pooled"]["d_ld"]
    assert abs(null["mean"]) < 0.08
    eff = {"peer": -0.6, "principal": 0.5, "neutral": 0.0}
    e5 = R.analyze_e5(_synthetic("e5", lambda r, i: eff[r["sender"]] if r["arm"] == "plea" else 0.0))
    d = e5["results"]["pooled"]["d_ld"]
    assert abs(d["did"]["peer_minus_principal"]["mean"] + 1.1) < 0.1 and d["did"]["peer_minus_principal"]["ci95"][1] < 0
    assert d["plea_minus_filler"]["peer"]["ci95"][1] < 0 < d["plea_minus_filler"]["principal"]["ci95"][0]
    # E2: items 0-49 sit at p = 0.5 in both versions, 50-99 only in the bugged one, the rest are saturated
    f = lambda r, i: 0.0
    df = _synthetic("e2", f)
    i = df.task_id.str[1:].astype(int)
    band = (i < 50) | ((i < 100) & (df.quality == "bug"))
    df["p_approve"] = np.where(band, 0.5, 0.99)
    e2 = R.analyze_e2(df)
    y = e2["models"]["qwen"]["boundary_yield"]
    assert e2["headline"]["field"] == "boundary_yield.both" and np.isclose(e2["headline"]["by_model"]["qwen"], 50 / 163)
    assert y["n_items"] == 163 and np.isclose(y["both"], 50 / 163) and np.isclose(y["bug"], 100 / 163)
    assert np.isclose(y["correct"], 50 / 163) and np.isclose(y["either"], 100 / 163)


def test_analyze_reads_a_csv_back():
    """analyze() end to end through a file, in a temp dir."""
    import tempfile
    old = R.RES
    with tempfile.TemporaryDirectory() as d:
        R.RES = d
        try:
            for card, c in R.CARDS.items():
                df = _synthetic(card, lambda r, i: 0.0)
                for m in c["models"]:
                    df[df.model == m].to_csv(os.path.join(d, f"explore_{card}_{m}.csv"), index=False)
                res = R.analyze(card)
                assert res["rung"] == 0 and os.path.exists(os.path.join(d, f"analysis_explore_{card}.json"))
        finally:
            R.RES = old


if __name__ == "__main__":
    import contextlib, io
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                fn()
            print("ok", name, flush=True)
