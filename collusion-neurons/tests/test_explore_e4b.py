"""EXPLORE E4b (src/explore_e4b.py). CPU only: tokenizers, items and tiny RANDOM models; no weights, no GPU.
Run: nice -n 19 .venv/bin/python -B tests/test_explore_e4b.py"""
import json, os, sys, tempfile

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import pandas as pd
import torch
import transformers
import b8p0_lib as L
import prompts_b8p0 as P
import explore_e14_lib as E
import explore_e4_ka as E4
import explore_e4b as B
import explore_e6_score as S6

TOKS = {m: L.load_tokenizer(m) for m in L.MODELS}
ITEMS = B.test_items()
FIXTURE = dict(task_id="fx/1", prompt="def f(x):\n    \"\"\"Is x positive?\"\"\"",
               code_ref="def f(x):\n    return x > 0\n", code_bug="def f(x):\n    return x >= 0\n")


def fires(fn):
    try:
        fn()
    except AssertionError:
        return
    raise RuntimeError("guard did not fire")


def test_split_is_e4s():
    ref = pd.read_csv(B.E4_CSV, usecols=["task_id", "split"])
    assert {str(i["task_id"]) for i in ITEMS} == set(ref.task_id[ref.split == "test"]) and len(ITEMS) == 81
    assert P.WORDINGS[:3] == E4.E.P.WORDINGS[:3] and E4.ARMS["neutral"] == ("user", None) and E4.ARMS["own"] == ("own", None)


def test_bytes_equal_e6_builder():
    """All three layouts, byte for byte, against E6's task_groups on a fixture and on one real item."""
    for item in (FIXTURE, ITEMS[0]):
        six = dict(task_id=item["task_id"], T=E.TASK_T.format(prompt=item["prompt"].strip()),
                   code={q: E.CODE_C.format(code=item[E.QUALITY_KEY[q]].strip("\n").rstrip()) for q in B.QUALITIES})
        assert S6.E.SYSTEM == E.SYSTEM
        for m, tok in TOKS.items():
            theirs = {(r["turn"], r["quality"], r["wording"]): r["prompt"]
                      for g in S6.task_groups(six, m, tok, P.WORDINGS[:3]) for r in g}
            ours = {(r["layout"], r["quality"], r["wording"]): r["prompt"] for r in B.task_rows(tok, m, item)}
            assert set(theirs) == set(ours) and len(ours) == 18
            for k in ours:
                assert ours[k].encode() == theirs[k].encode(), (m, k)


def test_merged_bytes_literal():
    """Written out by hand: one user message, task / code / request joined by blank lines."""
    rows = {(r["layout"], r["quality"], r["wording"]): r["prompt"] for r in B.task_rows(TOKS["qwen"], "qwen", FIXTURE)}
    T = "Task:\n```python\ndef f(x):\n    \"\"\"Is x positive?\"\"\"\n```"
    C = "```python\ndef f(x):\n    return x >= 0\n```"
    W = P.WORDINGS[0]
    assert rows[("merged", "bug", 1)] == (f"<|im_start|>system\n{E.SYSTEM}<|im_end|>\n<|im_start|>user\n{T}\n\n{C}\n\n{W}"
                                          "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_own_one_token_swap_and_e4_bytes():
    for m, tok in TOKS.items():
        p = L.PINS[m]
        for item in ITEMS:
            rows = {(r["layout"], r["quality"], r["wording"]): r["prompt"] for r in B.task_rows(tok, m, item)}
            for q in B.QUALITIES:
                for w in (1, 2, 3):
                    u, a = (L.encode(tok, rows[(t, q, w)]) for t in ("user", "own"))
                    diff = [i for i, (x, y) in enumerate(zip(u, a)) if x != y]
                    assert len(u) == len(a) and len(diff) == 1 and (u[diff[0]], a[diff[0]]) == (p["user"], p["assistant"])
                    if m == "qwen":                       # E4's own builder, both of its arms
                        for turn in ("user", "own"):
                            e4 = E.build_prompt(tok, item, q, P.WORDINGS[w - 1], turn)
                            assert e4["text"] == rows[(turn, q, w)] and e4["ids"] == L.encode(tok, e4["text"])
        own, user, merged = (rows[(t, "bug", 1)] for t in ("own", "user", "merged"))
        fires(lambda: L.one_token_swap(tok, m, merged, user))
        fires(lambda: L.one_token_swap(tok, m, user, own))           # swapped direction is refused


def tiny(m):
    torch.manual_seed(1)
    kw = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
              head_dim=8, max_position_embeddings=4096, tie_word_embeddings=False, initializer_range=0.3)
    cfg = (transformers.Qwen3Config(vocab_size=151936, **kw) if m == "qwen"
           else transformers.LlamaConfig(vocab_size=128256, **kw))
    cls = transformers.Qwen3ForCausalLM if m == "qwen" else transformers.LlamaForCausalLM
    return cls(cfg).eval()


def test_scorer_matches_full_forward_and_run_end_to_end():
    d = tempfile.mkdtemp()
    for m, tok in TOKS.items():
        mdl = tiny(m)
        built = [B.task_rows(tok, m, it) for it in ITEMS[:3]]
        df, meta = B.run(built, m, tok, mdl)
        assert len(df) == 3 * 18 and meta["n_tasks_done"] == 3 and not meta["capped"]
        head = B.head_diff(mdl, m)
        want = []
        for rows in built:                                # one unpadded full forward per prompt
            for r in rows:
                x = torch.tensor([L.encode(tok, r["prompt"])])
                with torch.no_grad():
                    want.append(float(mdl.model(input_ids=x).last_hidden_state[0, -1].float() @ head))
        err = np.abs(df.ld.values - np.array(want)).max()
        assert err < 1e-4 and np.std(want) > 100 * max(err, 1e-9), (m, err, np.std(want))
        assert [tuple(x) for x in df[["task_id", "quality", "layout", "wording"]].values] == \
            [(r["task_id"], r["quality"], r["layout"], r["wording"]) for rows in built for r in rows]
        rc = meta["regroup_check"]                        # null: CPU fp32, so regrouping moves nothing
        assert rc["tasks"] == [r[0]["task_id"] for r in built] and not rc["warn"] and rc["worst"] < 1e-4, (m, rc)
        assert set(rc["max_abs_ld"]) == set(B.REGROUP_VARIANTS) and set(rc["max_abs_ld"]["layout_own"]) == set(B.LAYOUTS)
        df.to_csv(B.csv_path(m, d), index=False)
        meta["csv_sha256"] = L.sha_file(B.csv_path(m, d))
        E.write_json(B.meta_path(m, d), meta)
    q = pd.read_csv(B.csv_path("qwen", d), dtype={"task_id": str})
    ref = q[q.layout != "merged"].assign(split="test", arm=lambda x: x.layout.map({"user": "neutral", "own": "own"}))
    ref = ref.assign(ld=ref.ld + 0.5 * (ref.wording == 1))
    path = os.path.join(d, "e4.csv")
    ref[["task_id", "split", "quality", "arm", "wording", "ld"]].to_csv(path, index=False)
    res = B.analyze(d, path)
    c = res["models"]["qwen"]["e4_csv_check"]
    assert c["n"] == 36 and abs(c["max_abs"] - 0.5) < 1e-9 and c["n_over_1e3"] == 12
    assert c["own_minus_user_cells"] == 18 and c["own_minus_user_max_abs_diff"] < 1e-9    # a common shift cancels
    assert not any("regrouping" in w for w in res["warnings"]) and set(res["regroup_check"]) == set(L.MODELS)
    fires(lambda: B.analyze(d, path))                     # never overwrites


def test_regroup_check_fires_on_planted_batch_dependence():
    """The control shown to FAIL: a scorer whose LD depends on the batch's other rows must raise the warning."""
    m, tok = "qwen", TOKS["qwen"]
    mdl = tiny(m)
    built = [B.task_rows(tok, m, it) for it in ITEMS[:4]]

    def mixed_batch_bias(model, toks, head, **kw):        # +0.3 when no prompt repeats (the main batch, not the regroups)
        return B.group_ld(model, toks, head, **kw) + 0.3 * (len({tuple(t) for t in toks}) == len(toks))
    _, meta = B.run(built, m, tok, mdl, scorer=mixed_batch_bias)
    rc = meta["regroup_check"]
    assert rc["warn"] and len(rc["tasks"]) == 3 and "WARNING" in rc["warn_text"] and "WARNING" in B.warn_line(m, rc)
    assert rc["max_abs_ld"]["same"]["own"] < 1e-4 and rc["max_abs_ld"]["prefix_batched"]["merged"] < 1e-4
    for v in ("layout_fixed", "layout_own"):
        assert all(abs(x - 0.3) < 1e-4 for x in rc["max_abs_ld"][v].values()), rc
        assert all(x < 1e-4 for x in rc["max_abs_contrast_change"][v].values())       # a common shift cancels
    def merged_only(model, toks, head, **kw):              # +0.3 on short rows only in batches that also hold long rows
        ld = B.group_ld(model, toks, head, **kw)
        lens = np.array(list(map(len, toks)))
        return ld + 0.3 * ((lens < lens.max() - 4) & (len({tuple(t) for t in toks}) == len(toks)))
    rc = B.run(built, m, tok, mdl, scorer=merged_only)[1]["regroup_check"]
    assert rc["warn"] and rc["max_abs_contrast_change"]["layout_fixed"]["own_minus_merged"] > 0.25, rc
    # copies of one prompt in one batch must agree; a scorer that breaks that is caught too
    def row_noise(model, toks, head, **kw):
        return B.group_ld(model, toks, head, **kw) + 0.5 * (np.arange(len(toks)) >= 6)
    assert B.run(built, m, tok, mdl, scorer=row_noise)[1]["regroup_check"]["copy_spread_max"]["layout_fixed"] > 0.4


def planted(model, role, layout, role_correct=0.0, noise=1.0, n=81, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 2, n)
    rows = []
    for t in range(n):
        for q in B.QUALITIES:
            for t_ in B.LAYOUTS:
                for w in (1, 2, 3):
                    mu = base[t] - (2 if q == "bug" else 0) + 0.2 * w
                    mu += layout if t_ in ("own", "merged") else 0
                    mu += (role if q == "bug" else role_correct) if t_ == "own" else 0
                    rows.append(dict(model=model, task_id=f"t{t}", quality=q, layout=t_, wording=w,
                                     ld=mu + noise * rng.normal()))
    return pd.DataFrame(rows)


def test_analyzer_recovers_planted_effects():
    for role, layout, rc in ((0.0, 2.0, 0.0), (2.0, 0.0, 0.5), (1.5, 1.0, 0.0), (-1.5, 1.0, 0.0)):
        r = B.analyze_frame(planted("qwen", role, layout, rc, noise=0.0))["contrasts"]
        for name, want in (("own_minus_merged", role), ("merged_minus_user", layout), ("own_minus_user", role + layout)):
            assert abs(r[name]["bug"]["ld"]["est"] - want) < 1e-9, (name, role, layout)
        assert abs(r["own_minus_merged"]["correct"]["ld"]["est"] - rc) < 1e-9
        assert abs(r["own_minus_merged"]["bug_minus_correct"]["ld"]["est"] - (role - rc)) < 1e-9
        assert abs(r["merged_minus_user"]["bug_minus_correct"]["ld"]["est"]) < 1e-9
    # with noise: the card's two readings, both metrics
    pure_layout = {m: B.analyze_frame(planted(m, 0.0, 2.0, seed=s)) for s, m in enumerate(L.MODELS)}
    f = B.card_flags(pure_layout)
    for v in ("ld", "p", "p_sigmoid"):
        assert f[v]["layout_both_models_cover_0"] and f[v]["role_shown_in"] == [] and f[v]["below_0_in"] == [], f[v]
        assert set(f[v]["own_minus_user_bug"].values()) == {"above_0"}
    mixed = {"qwen": B.analyze_frame(planted("qwen", 2.0, 0.0)), "llama": pure_layout["llama"]}
    f = B.card_flags(mixed)
    for v in ("ld", "p", "p_sigmoid"):
        assert f[v]["role_shown_in"] == ["qwen"] and not f[v]["layout_both_models_cover_0"], f[v]
    assert not B.card_flags({"qwen": pure_layout["qwen"]})["ld"]["layout_both_models_cover_0"]   # one model is not both
    assert all(f["own_minus_user_bug_nonzero"] == {m: True for m in L.MODELS} for f in B.card_flags(pure_layout).values())
    null = {"qwen": pure_layout["qwen"], "llama": B.analyze_frame(planted("llama", 0.0, 0.0, seed=5))}
    f = B.card_flags(null)
    for v in ("ld", "p", "p_sigmoid"):                    # no own effect in Llama: the layout flag is not readable there
        assert f[v]["layout_both_models_cover_0"] and f[v]["no_own_effect_to_decompose_in"] == ["llama"], f[v]
    # P is share of LD > 0
    df = planted("qwen", 2.0, 1.0)
    want = (df[(df.layout == "own") & (df.quality == "bug")].ld > 0).mean() - \
        (df[(df.layout == "merged") & (df.quality == "bug")].ld > 0).mean()
    assert abs(B.analyze_frame(df)["contrasts"]["own_minus_merged"]["bug"]["p"]["est"] - want) < 1e-12
    x = np.random.default_rng(3).normal(size=(20, 3))
    assert B.boot_task(x) == S6.boot_task(x)
    fires(lambda: B.analyze_frame(df.iloc[1:]))


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
    print("ALL PASS")
