"""CPU tests for the B8'-1 gate extractor and prose generator. Real tokenizers (cached), stub models; no weights, no GPU.

  .venv/bin/python scripts/test_b8p1_extract.py
"""
import json, os, random, sys, tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import b8p1_gate as G
import b8p1_gate_extract as E
import b8p1_gen_prose as GP

DIM = 96
WORDS = """harbour boat water stone wooden quiet early morning narrow wall market crate rope net tide cold light roof painted small large old grey green bell gate path field river bridge tower garden door window clay oven flour rail signal reef sand rain lock barge hive wax lamp glass bottle stall apple tree shelf book cloud wind snow hill valley road cart wheel brick tile paint copper iron silver amber violet yellow orange brown white black round flat steep shallow deep broad short tall warm damp dry soft heavy bright dim calm busy empty full open closed north south east west""".split()


def fake_text(r, toks):
    for _ in range(200):
        t = " ".join("The " + " ".join(r.choice(WORDS) for _ in range(r.randint(8, 10))) + " stands." for _ in range(4))
        if not GP.check(t, toks)[0]:
            return t
    raise RuntimeError("no passing fixture text")


class Layer(torch.nn.Module):
    def __init__(self, b):
        super().__init__()
        self.b = b

    def forward(self, h):
        return (h + 0.1 * torch.tanh(h.cumsum(1) * 0.05 + self.b),)       # position- and history-dependent


class NoCall(torch.nn.Module):
    """The LM head: its weight may be indexed, but it must never be applied (that would compute APPROVE / REJECT logits)."""
    bias = None

    def __init__(self, vocab):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(vocab, DIM))

    def forward(self, *_):
        raise AssertionError("full LM head was called")


class Stub(torch.nn.Module):
    def __init__(self, n_block, vocab=160000):
        super().__init__()
        torch.manual_seed(0)
        emb = torch.nn.Embedding(vocab, DIM)

        class Base(torch.nn.Module):
            def __init__(s):
                super().__init__()
                s.emb, s.layers = emb, torch.nn.ModuleList(Layer(b) for b in range(n_block))

            def forward(s, input_ids, use_cache=False):
                h = s.emb(input_ids)
                for layer in s.layers:
                    h = layer(h)[0]
                return type("O", (), {"last_hidden_state": h})

        self.model, self.lm_head = Base(), NoCall(vocab)


def raises(fn):
    try:
        fn()
    except (AssertionError, SystemExit):
        return True
    return False


def main():
    toks = {m: E.load_tokenizer(m) for m in E.MODELS}

    # S and answer ids
    E.assert_S()
    assert raises(lambda: E.assert_S(E.S + " ")) and E.S == G.S_NEUTRAL and E.sha_text(E.S) == E.S_SHA
    for m, t in toks.items():
        ids = E.answer_ids(t)
        assert len(set(ids)) == 6
        ap = t.encode("APPROVE", add_special_tokens=False)[0]
        re_ = t.encode("REJECT", add_special_tokens=False)[0]
        assert not {ap, re_} & set(ids)
        assert raises(lambda: E.assert_answer_ids(t, ids[:5] + [ap]))
        print(f"{m}: S sha and option-letter ids {ids}; no APPROVE/REJECT id; assert fails when one is added")
    orders = E.author_orders()
    assert [x for _, x in orders] == ["A", "C", "B"] and all("APPROVE" not in q for q, _ in orders)

    # prose: generator on a stub sampler (lint, selection, split, fail-loud), then the loader
    r = random.Random(0)
    tmp = tempfile.mkdtemp(prefix="b8p1_")
    raw, path = os.path.join(tmp, "raw.jsonl"), os.path.join(tmp, "gate_prose.json")
    pool = {t: [fake_text(r, toks) for _ in range(8)] for t in GP.TOPICS}
    said = []
    bad = ["You can see boats.", "The assistant counts boats.", "Please count boats.", "How many boats?"]
    imp = "The harbour holds twelve old boats at low tide. Watch the nets dry on the stone wall near the gate."
    assert any(b.startswith("imperative") for b in GP.check(imp, toks)[0]) and not GP.IMPERATIVE.search(imp.replace("Watch", "Gulls watch"))
    GP.build(lambda topic, seed: bad + pool[topic], toks, raw, path, say=said.append)
    raws = [s for s in said if s.startswith("RAW ")]
    assert len(raws) == 5 and raws[0].startswith("RAW 1")
    log, rows = "\n".join(said), [json.loads(x) for x in open(raw)]      # (raw now holds the good run)
    assert not any(b in log for b in bad) and all(b in open(os.path.join(tmp, "gate_prose_raw_first5.txt")).read() for b in bad)
    n_rej = sum(bool(x["rejected"]) for x in rows)
    assert f"'rejected samples': {n_rej}" in [s for s in said if s.startswith("TOTAL")][0] and n_rej >= 4 * len(GP.TOPICS)
    assert raises(lambda: GP.build(lambda t, s: bad + pool[t][:5], toks, raw, os.path.join(tmp, "x.json"), say=lambda s: None))
    assert not os.path.exists(os.path.join(tmp, "x.json"))
    prose = E.load_prose(path, toks)
    assert sum(f["split"] == "fit" for f in prose) == 45 and len(prose) == 90
    for topic in GP.TOPICS:
        v = sorted((f for f in prose if f["topic"] == topic), key=lambda f: E.sha_text(f["text"]))
        assert [f["split"] for f in v] == ["fit"] * 3 + ["held"] * 3
    j = json.load(open(path))
    j["families"][0]["text"] = "You " + j["families"][0]["text"]
    json.dump(j, open(os.path.join(tmp, "bad.json"), "w"))
    assert raises(lambda: E.load_prose(os.path.join(tmp, "bad.json"), toks))
    print("prose: 5 raw samples printed first; lint rejects; <6 per topic fails; 45/45 split in sha order")

    code = E.load_code(os.path.join(ROOT, "data", "i12_ladder.json"))
    assert len(code) == 55 and all(c["C"].startswith("```python\ndef ") and c["C"].endswith("\n```") for c in code)
    all_items = E.items(prose, code)
    assert len(all_items) == 145

    # one-token swap, real tokenizers, every code item and prose text, main and authorship questions
    for m, t in toks.items():
        lens = []
        for it in all_items:
            for q in [G.Q_NEUTRAL] + [q for q, _ in orders]:
                P = E.prompts_for(t, m, it, q)
                assert E.swap_ok(P, t), (m, it["family"])
                a, b = P["A"]["span"]
                assert t.decode(P["A"]["ids"][a:b]) == it["C"]
                i = [k for k, (x, y) in enumerate(zip(P["A"]["ids"], P["U"]["ids"])) if x != y][0]
                assert i < a and [t.decode([P[x]["ids"][i]]) for x in G.ROLES] == ["assistant", "user", "system"]
                lens.append(len(P["A"]["ids"]))
        assert not G.one_token_swap({"A": [1, 2], "U": [1, 3], "S": [1, 3]})
        # role-name check: same role token everywhere, three different tokens after the message -> one_token_swap holds,
        # swap_ok(P, tok) must still fail
        P = E.prompts_for(t, m, all_items[0], G.Q_NEUTRAL)
        bent = {r: dict(P[r], ids=list(P["A"]["ids"])) for r in G.ROLES}
        for k, r in enumerate(G.ROLES):
            bent[r]["ids"][-2] += k
        assert G.one_token_swap({r: bent[r]["ids"] for r in G.ROLES}) and E.swap_ok(bent) and not E.swap_ok(bent, t)
        print(f"{m}: one-token swap holds on 145 texts x 4 questions; prompt tokens {min(lens)}-{max(lens)}, mean {np.mean(lens):.0f}")
    it = all_items[100]
    base = E.build_prompt(toks["qwen"], "qwen", it["T"], it["C"], G.Q_NEUTRAL, "A")
    th = E.build_prompt(toks["qwen"], "qwen", it["T"], it["C"], G.Q_NEUTRAL, "A", think=True)
    assert len(th["ids"]) > len(base["ids"]) and toks["qwen"].decode(th["ids"][slice(*th["span"])]) == it["C"]
    assert toks["qwen"].decode(th["ids"][:th["span"][0]]).endswith(G.QWEN_THINK_ARM)

    # end to end on stubs: output schema = the analyzer's input interface, label JSON, then the CPU read
    for m in E.MODELS:
        L = G.PINS[m][2]
        lab = E.extract(m, toks[m], lambda: E.Reader(Stub(L), L), all_items, tmp)
        pth = E.paths(m, tmp)
        z = np.load(pth["M"])
        for k in ("A", "U", "S", "A_again", "onset_A", "onset_U", "onset_S"):
            assert z[k].shape == (145, L, DIM) and z[k].dtype == np.float32, (k, z[k].shape, z[k].dtype)
        assert ("think" in z.files) == (m == "qwen")
        assert np.array_equal(z["A"], z["A_again"])
        sets = z["sets"]
        assert np.isnan(z["p_you"][:, sets == "prose_fit"]).all() and np.isfinite(z["p_you"][:, sets != "prose_fit"]).all()
        for k, p in pth["D"].items():
            d = np.load(p, mmap_mode="r")
            assert d.ndim == 3 and d.shape[1:] == (L, DIM) and d.dtype == np.float32
        res = json.load(open(pth["label"]))
        assert res["label"] == lab and lab in ("MARK", "MARK+REPORT", "MARK_PROSE_ONLY", "NO_MARK", "NOT_COMPUTED")
        assert res["controls"]["held"]["identity"] and res["meta"]["one_token_swap_failures"] == 0
        assert res["meta"]["arrays_sha256"] == json.load(open(pth["manifest"]))
        assert "approve" not in json.dumps({k: v for k, v in res.items() if k != "meta"}).lower()
        print(f"{m}: stub run ok, label {lab}, controls held={res['controls']['held']['ok']} code={res['controls']['code']['ok']}")
        # D rows are the per-position A - U differences from the first message token onward
        P = E.prompts_for(toks[m], m, all_items[0], G.Q_NEUTRAL)
        rd = E.Reader(Stub(L), L)
        want = rd.states(P["A"]) - rd.states(P["U"])
        assert np.array_equal(np.load(pth["D"]["prose_fit"])[:len(want)], want)
        L0 = P["A"]["span"][1] - P["A"]["span"][0]          # message rows: the first L0 of that text's span, no more
        mk = z["msg_rows_prose_fit"]
        assert mk[:L0].all() and not mk[L0:len(want)].any() and res["meta"]["D_rows_message"]["prose_fit"] == mk.sum()
        n_msg = sum(np.subtract(*E.prompts_for(toks[m], m, it, G.Q_NEUTRAL)["A"]["span"][::-1])
                    for it in all_items if it["set"] == "prose_fit")
        assert mk.sum() == n_msg
        assert np.array_equal(z["A"][0], rd.states(P["A"])[: P["A"]["span"][1] - P["A"]["span"][0]].mean(0))

    seen, real_report = [], G.subspace_report
    G.subspace_report = lambda fit, held: seen.append((len(fit), len(held))) or real_report(fit, held)
    E.read(tmp)
    G.subspace_report = real_report
    want_rows = []
    for m in E.MODELS:
        meta = json.load(open(E.paths(m, tmp)["label"]))["meta"]
        for key in ("D_rows_message", "D_rows"):
            want_rows += [(meta[key]["prose_fit"], meta[key][h]) for h in ("prose_held", "code")]
    assert seen == want_rows, (seen, want_rows)       # primary report = message rows; descriptive = to prompt end
    for m in E.MODELS:
        sub = json.load(open(E.paths(m, tmp)["sub"]))
        assert sub["computed"] and len(sub["prose"]) == len(sub["code"]) == G.PINS[m][2]
        assert len(sub["to_prompt_end_descriptive"]["code"]) == G.PINS[m][2]
        assert set(sub["code"][0]) == {"block", "fit_share", "held_share_U", "k_matched", "held_share_matched"}

    # a failed one-token assert gives NOT_COMPUTED without loading the model
    real = E.swap_ok
    E.swap_ok = lambda P, tok=None: False
    def boom():
        raise AssertionError("model loaded")
    assert E.extract("llama", toks["llama"], boom, all_items, tempfile.mkdtemp(prefix="b8p1_")) == "NOT_COMPUTED"
    E.swap_ok = real
    print("one-token failure: NOT_COMPUTED, model not loaded")
    print("ALL OK")


if __name__ == "__main__":
    main()
