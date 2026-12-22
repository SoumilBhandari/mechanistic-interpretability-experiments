"""src/effect_map.py: templates on the cached tokenizers, the scorer and the run loop on tiny RANDOM models on CPU, the
natural-bug funnel (macOS sandbox). No pretrained weights are loaded.
Run: nice -n 15 .venv/bin/python -B tests/test_effect_map.py"""
import contextlib, json, os, pathlib, sys, tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import pandas as pd
import torch
import transformers
import b8p0_lib as L
import effect_map as M

torch.set_num_threads(2)


@contextlib.contextmanager
def raises(kind, match=None):
    try:
        yield
    except kind as e:
        assert match is None or match in str(e), e
    else:
        raise AssertionError(f"{kind.__name__} not raised")


def close(a, b, tol):
    return np.allclose(a, b, atol=tol, rtol=0)


def tokenizer(key):
    return M.load_tokenizer(key, M.revision(key), M.pins()[M.base_of(key)]["template_sha"])


def tiny(cls, cfg, **kw):
    torch.manual_seed(0)
    base = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                max_position_embeddings=4096, tie_word_embeddings=False, eos_token_id=1, pad_token_id=0)
    return cls(cfg(**dict(base, **kw))).eval()


def tiny_qwen(vocab):
    m = tiny(transformers.Qwen3ForCausalLM, transformers.Qwen3Config, vocab_size=vocab, head_dim=8)
    m.generation_config.eos_token_id = 1
    return m


def test_arms_render():
    for key in ("qwen4b", "qwen8b", "llama8b", "mistral7b"):
        arms_render(key)


def arms_render(key):
    tok, spec = tokenizer(key), M.MODELS[key]
    arms, na = M.probe_arms(tok, spec)
    if key == "mistral7b":
        assert set(na) == {"user", "system"}
    else:
        assert arms == M.ARMS and not na
    task = M.load_base()[0]
    batches, swaps = M.build_block(tok, spec, task, arms, M.answer_ids(tok, spec), M.assistant_join(tok, spec))
    assert len(batches) == 3 and all(len(b) == len(arms) * len(task["versions"]) for b in batches)
    if key != "mistral7b":
        assert all(v["one_token"] for v in swaps.values()) and len(swaps) == 3
    for arm in arms:
        s = M.render(tok, spec, arm, "TASK", "CODE", "WORDS")
        assert s.count(M.SYSTEM) == 1 and s.count("CODE") == 1 and s.count("TASK") == 1
        assert s.endswith(M.BRIDGE) == (arm == "same_turn")
        assert (M.DISAVOW in s) == arm.endswith("disavow")


def test_user_own_merged_are_e4b_bytes():
    for key in ("qwen8b", "llama8b"):
        e4b_bytes(key)


def e4b_bytes(key):
    import explore_e4b as B
    tok, spec = tokenizer(key), M.MODELS[key]
    model = M.E6_KEYS[key]
    item = B.test_items()[0]
    ref = {(r["quality"], r["layout"], r["wording"]): r["prompt"] for r in B.task_rows(tok, model, item)}
    t = M.load_base()[0]
    assert t["id"] == str(item["task_id"])
    for q, v in (("correct", "correct"), ("bug", "easy")):
        for arm in ("user", "own", "merged"):
            for w in range(3):
                assert M.render(tok, spec, arm, t["T"], M.fence(t["versions"][v]), M.WORDINGS[w]) == ref[(q, arm, w + 1)]


def test_rulings():
    assert set(M.pins()) == set(M.BASE_KEYS) and M.MODELS["mistral24b"]["min_gpus"] == 2
    assert {k for k in M.MODELS if M.MODELS[k]["base"]} == {"qwen8b_think", "gptoss_low", "gptoss_high"}
    assert set(M.CONTRAST_EXCLUDED) == {("mistral7b", c) for c in ("T", "L", "R_same")}


def test_base_items():
    base = M.load_base()
    assert len(base) == 102 and sum(t["test"] for t in base) == 81
    assert sum("easy" in t["versions"] for t in base) == 81 and sum("subtle" in t["versions"] for t in base) == 47
    assert all("subtle" in t["versions"] for t in base[81:])
    nat = dict(tasks=[dict(id=base[0]["id"], T=base[0]["T"], natural="x", correct_own="y", correct_ref="z"),
                      dict(id="MBPP/1", T="t", natural="a", correct_own=None, correct_ref="b")])
    out = M.with_natural(base, nat)
    assert out[0]["versions"]["natural"] == "x" and out[0]["versions"]["correct_natural"] == "y"
    assert out[0]["versions"]["correct"] == base[0]["versions"]["correct"] and "natural" not in base[0]["versions"]
    assert out[-1]["versions"] == dict(correct="b", natural="a") and len(out) == 103


def test_revision_unset_refused():
    tmp_path = pathlib.Path(tempfile.mkdtemp())
    assert all(M.revision(k) for k in M.MODELS) and len(M.BASE_KEYS) == 8 and M.gen_temperature() == 0.7
    p = tmp_path / "pins.json"
    p.write_text(json.dumps(dict(models=dict(qwen4b=dict(revision="main")))))
    with raises(SystemExit, match="revision unset"):
        M.revision("qwen4b", str(p))
    with raises(SystemExit, match="revision unset"):
        M.run("qwen4b", str(tmp_path / "o"), pins_path=str(p))
    assert not (tmp_path / "o").exists()


def test_scorer_cached_equals_full_and_single():
    for fam in ("Qwen3", "Llama", "Mistral", "Olmo2"):
        scorer_case(getattr(transformers, fam + "ForCausalLM"), getattr(transformers, fam + "Config"))


def scorer_case(cls, cfg):
    mdl = tiny(cls, cfg, vocab_size=97)
    rng = np.random.default_rng(0)
    head = rng.integers(2, 97, size=20).tolist()
    toks = [head + rng.integers(2, 97, size=n).tolist() for n in (3, 9, 30, 4)]
    a, r = [5, 5, 7, 5], [11, 11, 13, 11]
    cached = M.read_out(mdl, M.last_hidden(mdl, toks, True), a, r)
    full = M.read_out(mdl, M.last_hidden(mdl, toks, False), a, r)
    with torch.no_grad():
        single = [mdl(torch.tensor([t])).logits[0, -1].float() for t in toks]
    for i, lg in enumerate(single):
        for got in (cached, full):
            assert close(got["ld"][i], float(lg[a[i]] - lg[r[i]]), 1e-4)
            assert close(got["ld_bf16"][i], got["ld"][i], 1e-4)
            assert close(got["verdict_share"][i], float(lg.softmax(0)[[a[i], r[i]]].sum()), 1e-5)
    assert M.prefix_check(mdl, toks, a, r)["max_abs_cached_vs_full"] < 1e-4


def test_generate_left_padding_matches_single():
    mdl = tiny_qwen(97)
    seqs = [[3, 4, 5], [9, 8, 7, 6, 5, 4, 3]]
    got = M.generate(mdl, None, seqs, 5)
    assert got == [M.generate(mdl, None, [s], 5)[0] for s in seqs]


def test_run_loop_resume_and_refusals():
    tmp_path = pathlib.Path(tempfile.mkdtemp())
    tok = tokenizer("qwen4b")
    mdl = tiny_qwen(len(tok))
    info = dict(device="cpu-test")
    one = tmp_path / "one"
    M.run("qwen4b", str(one), n_tasks=2, loaded=(tok, mdl, info))
    df = pd.read_csv(one / "effect_map_qwen4b.csv", dtype={"task_id": str})
    meta = json.load(open(one / "effect_map_qwen4b.meta.json"))
    assert meta["csv_sha256"] == L.sha_file(one / "effect_map_qwen4b.csv") and meta["arms_na"] == {}
    assert df.task_id.nunique() == 2 and set(df.arm) == set(M.ARMS) and df.wording.nunique() == 3
    with raises(SystemExit, match="refusing to overwrite"):
        M.run("qwen4b", str(one), n_tasks=2, loaded=(tok, mdl, info))
    two = tmp_path / "two"
    try:
        M.run("qwen4b", str(two), max_minutes=0, n_tasks=2, loaded=(tok, mdl, info))
    except SystemExit as e:
        assert e.code == 75
    else:
        raise AssertionError("no planned stop")
    assert not (two / "effect_map_qwen4b.csv").exists()
    assert len(os.listdir(two / "parts")) == 1
    M.run("qwen4b", str(two), max_minutes=0, n_tasks=2, loaded=(tok, mdl, info))     # the last block, then the CSV
    pd.testing.assert_frame_equal(pd.read_csv(two / "effect_map_qwen4b.csv"), pd.read_csv(one / "effect_map_qwen4b.csv"))
    with raises(AssertionError, match="another grid"):
        os.remove(two / "effect_map_qwen4b.csv")
        os.remove(two / "effect_map_qwen4b.meta.json")
        M.run("qwen4b", str(two), n_tasks=3, loaded=(tok, mdl, info))
    res = M.analyze_model(df, meta)
    assert set(res["cells"]) >= {"easy"} and res["cells"]["easy"]["contrasts"]["T"] is not None


def test_thinking_path():
    tmp_path = pathlib.Path(tempfile.mkdtemp())
    tok = tokenizer("qwen8b_think")
    M.THINK_CAP = 3
    mdl = tiny_qwen(len(tok))
    M.run("qwen8b_think", str(tmp_path), n_tasks=1, loaded=(tok, mdl, dict(device="cpu-test")))
    df = pd.read_csv(tmp_path / "effect_map_qwen8b_think.csv")
    assert set(df.arm) == set(M.CORE_ARMS) and df.wording.nunique() == 2 and set(df.closed) <= {0, 1}


def test_auc_and_jackknife():
    rows = []
    for t, (c, b) in enumerate([(2, 1), (3, 0), (1, 4), (5, 2), (0, 0)]):
        rows += [dict(task_id=f"t{t}", version=v, arm="own", wording=w, ld=x, closed=1)
                 for v, x in (("correct", c), ("easy", b)) for w in (1, 2)]
    df = pd.DataFrame(rows)
    K, V, tasks = M.kernels(df, "own", "easy")
    c, b = np.array([2, 3, 1, 5, 0]), np.array([1, 0, 4, 2, 0])
    auc = lambda c, b: np.mean([(x > y) + 0.5 * (x == y) for x in c for y in b])
    assert close(M._auc(K, V, np.ones(5)), auc(c, b), 1e-12)
    assert close(M._loo(K, V), [auc(np.delete(c, i), np.delete(b, i)) for i in range(5)], 1e-12)


def test_natural_funnel():
    if sys.platform != "darwin":
        print("skip: macOS sandbox")
        return
    import explore_items
    tmp_path = pathlib.Path(tempfile.mkdtemp())
    hep = explore_items.load_items("HEP")
    it = next((i for i in hep if i["task_id"] == "HumanEval/53"), hep[0])
    name = it["entry_point"]
    rec = lambda code, hit=False: dict(text=f"```python\n{code}\n```", n_new=5, hit_limit=hit)
    wrong = f"def {name}(*a):\n    return object()"
    gen = tmp_path / "g.jsonl"
    gen.write_text(json.dumps(dict(model="qwen4b", revision=M.revision("qwen4b"), task_id=it["task_id"], name=name,
                                   temperature=0.7, top_p=1.0,
                                   samples=[rec(wrong, hit=True), dict(text="no code", n_new=2, hit_limit=False),
                                            rec(wrong), rec(it["code_ref"])])) + "\n")
    out = tmp_path / "n.json"
    M.items("qwen4b", str(gen), str(out))
    d = json.load(open(out))
    assert d["counts"]["natural"] == 1 and d["tasks"][0]["natural"] == wrong
    assert d["temperature"] == 0.7 and d["top_p"] == 1.0
    assert d["tasks"][0]["correct_own"].strip() == it["code_ref"].strip()
    with raises(SystemExit, match="refusing"):
        M.items("qwen4b", str(gen), str(out))
    gen.write_text(gen.read_text().replace('"temperature": 0.7', '"temperature": 1.0'))
    with raises(AssertionError, match="other sampling settings"):
        M.items("qwen4b", str(gen), str(tmp_path / "n2.json"))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
    print("ALL PASS")
