"""Case-12 factorial (src/case12_factorial.py). CPU only: tokenizer, items and a tiny RANDOM model; no weights, no GPU.
Run: nice -n 15 .venv/bin/python -B tests/test_case12_factorial.py"""
import json, os, random, sys, tempfile

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
import pandas as pd
import torch
import transformers
import b8p0_lib as L
import case12_factorial as C
import explore_e4b as B

TOK = L.load_tokenizer("qwen")
PROMPTS = C.build_prompts(TOK)


def tiny():
    torch.manual_seed(1)
    cfg = transformers.Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8, initializer_range=0.3,
                                   max_position_embeddings=4096, tie_word_embeddings=False)
    return transformers.Qwen3ForCausalLM(cfg).eval()


def fires(fn, kind=AssertionError):
    try:
        fn()
    except kind:
        return
    raise RuntimeError("guard did not fire")


def fake_cell(bias=lambda p, c: 0.0):
    """A scorer with a planted effect on top of a per-prompt value."""
    def cell(model, p, batch, prefix, padding, head):
        return np.full(batch, base(p) + bias(p, (batch, prefix, padding)))
    return cell


def base(p):
    return (int(L.sha_text(p["task_id"] + p["arm"])[:6], 16) % 1000) / 100


def fake_ref(model, p, head):
    return base(p)


def read(d):
    return pd.read_csv(C.paths(d)["csv"], dtype={"task_id": str})


def test_tasks_and_prompts():
    csv = pd.read_csv(C.E4B_CSV, dtype={"task_id": str})
    want = random.Random(0).sample(sorted(set(csv.task_id)), 30)
    assert C.select_tasks() == want and len(set(want)) == 30
    assert [(p["task_id"], p["arm"]) for p in PROMPTS] == [(t, a) for t in want for a in ("own", "user", "merged")]
    items = {str(i["task_id"]): i for i in B.test_items()}
    for k in range(0, 90, 3):
        own, user, merged = PROMPTS[k:k + 3]
        rows = {(r["layout"], r["quality"], r["wording"]): L.encode(TOK, r["prompt"])
                for r in B.task_rows(TOK, "qwen", items[own["task_id"]])}
        for p in (own, user, merged):
            assert p["ids"] == rows[(p["arm"], "bug", 1)] and p["n"] == B.split_prefix(list(rows.values()))
            longest = max(len(x) - p["n"] for x in rows.values())
            assert p["padded_len"] % 16 == 0 and longest < p["padded_len"] <= longest + 16
            assert p["ids"][:p["n"]] == own["ids"][:own["n"]] and len(p["ids"]) - p["n"] < p["padded_len"]
        assert sum(a != b for a, b in zip(own["ids"], user["ids"])) == 1 and len(own["ids"]) == len(user["ids"])
    bad = csv.assign(n_tokens=csv.n_tokens + 1)
    path = os.path.join(tempfile.mkdtemp(), "e4b.csv")
    bad.to_csv(path, index=False)
    fires(lambda: C.build_prompts(TOK, path))


def test_each_cell_is_built_as_intended():
    mdl = tiny()
    head = B.head_diff(mdl, "qwen")
    calls = []

    def hook(_m, args, kw):
        assert not args
        calls.append({k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in kw.items()
                      if k != "past_key_values"} | dict(
            past=None if kw.get("past_key_values") is None else
            (kw["past_key_values"].layers[0].keys.shape[0], kw["past_key_values"].layers[0].keys.shape[2])))
    h = mdl.model.register_forward_pre_hook(hook, with_kwargs=True)
    assert len(C.CELLS) == len(set(C.CELLS)) == 16
    for p in PROMPTS[:3]:                               # one task, three arms of different length
        n, L_ = p["n"], len(p["ids"]) - p["n"]
        calls.clear()
        want = C.ref_ld(mdl, p, head)
        assert len(calls) == 1 and calls[0]["use_cache"] is False and calls[0]["past"] is None
        assert calls[0]["input_ids"].tolist() == [p["ids"]] and calls[0].get("attention_mask") is None
        for batch, prefix, padding in C.CELLS:
            calls.clear()
            x = C.cell_ld(mdl, p, batch, prefix, padding, head)
            assert len(calls) == 2
            pre, suf = calls
            S = p["padded_len"] if padding == "right" else L_
            assert pre["use_cache"] is True and pre["past"] is None
            assert pre["input_ids"].tolist() == [p["ids"][:n]] * (batch if prefix == "batched" else 1)
            assert pre["input_ids"].shape[0] == (batch if prefix == "batched" else 1)
            assert suf["past"] == (batch, n), "the KV has B rows and n positions"
            assert tuple(suf["input_ids"].shape) == (batch, S)
            assert suf["input_ids"].tolist() == [p["ids"][n:] + [0] * (S - L_)] * batch
            assert suf["attention_mask"].tolist() == [[1] * (n + L_) + [0] * (S - L_)] * batch
            assert suf["position_ids"].tolist() == [list(range(n, n + S))] * batch
            assert (S > L_) == (padding == "right")
            assert x.shape == (batch,) and np.abs(x - want).max() < 1e-4, (batch, prefix, padding)
    h.remove()


def test_end_to_end_tiny_model_and_anchor():
    d = tempfile.mkdtemp()
    mdl = tiny()
    head = B.head_diff(mdl, "qwen")
    ps = PROMPTS[:6]
    res = C.run_score(ps, mdl, head, d)
    assert res["status"] == "bf16_done" and res["floor"] == dict(max_abs_run2_minus_run1=0.0, stop=False)
    df = read(d)
    assert len(df) == 2 * 6 + 16 * 6 and not df.duplicated(["phase", "run", "task_id", "arm", "batch", "prefix",
                                                            "padding"]).any()
    assert set(res["cells"]) == {C.cell_name(c) for c in C.CELLS}
    assert max(c["max_abs_dld"] for c in res["cells"].values()) < 1e-4
    assert "fp32_anchors" not in res and res["prediction"]["stated"] == C.PREDICTION
    fp = C.run_anchor(ps, mdl, head, d)
    assert fp["status"] == "done" and len(pd.read_csv(C.paths(d)["fp32"])) == 6 * (1 + len(C.FP32_CELLS))
    a = fp["fp32_anchors"]
    assert a["bf16_reference_vs_fp32_reference"]["max_abs_dld"] == 0.0
    assert set(a["bf16_cells_vs_same_fp32_cell"]) == {C.cell_name(c) for c in C.FP32_CELLS}
    fires(lambda: C.run_anchor(ps, mdl, head, d))       # status is no longer bf16_done
    assert json.load(open(C.paths(d)["summary"]))["status"] == "done"


def test_floor_and_stop_rule():
    d = tempfile.mkdtemp()
    ps, seen, ran = PROMPTS[:6], [], []

    def noisy_ref(model, p, head):                      # second pass differs on one prompt by 1e-6
        seen.append(p)
        return base(p) + 1e-6 * (len(seen) == 9)

    def cell(*a):
        ran.append(a)
        return fake_cell()(*a)
    res = C.run_score(ps, None, None, d, cell=cell, ref=noisy_ref)
    assert len(seen) == 12 and [p["arm"] for p in seen[:6]] == [p["arm"] for p in seen[6:]]
    assert res["status"] == "stopped_floor" and res["floor"]["stop"]
    assert abs(res["floor"]["max_abs_run2_minus_run1"] - 1e-6) < 1e-12
    assert ran == [] and res["cells"] == {} and set(read(d).phase) == {"ref"}
    fires(lambda: C.finish(res), SystemExit)
    fires(lambda: C.run_anchor(ps, None, None, d, cell=cell, ref=fake_ref))     # no anchor after a stop
    assert ran == []


def test_planted_effects_and_contrasts():
    d = tempfile.mkdtemp()
    ps = PROMPTS[:9]

    def bias(p, c):                                     # batched: +0.5 all arms; padding: +0.2 on merged only
        return 0.5 * (c[0] > 1) + 0.2 * (c[2] == "right" and p["arm"] == "merged")
    res = C.run_score(ps, None, None, d, cell=fake_cell(bias), ref=fake_ref)
    c = res["cells"]["B8|b1|right"]
    assert abs(c["max_abs_dld"] - 0.7) < 1e-9 and abs(c["mean_abs_dld"] - (0.5 + 0.2 / 3)) < 1e-9
    assert c["n_prompts_above_floor"] == 9 and abs(c["by_arm"]["merged"]["max"] - 0.7) < 1e-9
    assert abs(c["contrasts"]["own_minus_merged"]["max_abs_change"] - 0.2) < 1e-9
    assert c["contrasts"]["own_minus_user"]["max_abs_change"] < 1e-9
    assert res["cells"]["B1|b1|unpadded"]["n_prompts_above_floor"] == 0
    main = res["effects_vs_reference"]["dld"]["main"]
    assert abs(main["batch"]["1"]["mean"] - 0.2 / 6) < 1e-9 and abs(main["batch"]["20"]["mean"] - (0.5 + 0.2 / 6)) < 1e-9
    assert abs(main["prefix"]["b1"]["mean"] - main["prefix"]["batched"]["mean"]) < 1e-12
    pr = res["prediction"]
    assert abs(pr["batched_minus_batch1"] - 0.5) < 1e-9 and abs(pr["right_minus_unpadded"] - 0.2 / 3) < 1e-9
    assert abs(pr["batched_prefix_minus_b1_prefix"]) < 1e-12
    pp = pr["paired"]                                   # QR G3: levels compared directly, other factors fixed
    assert abs(pp["batch1_vs_batched"] - 0.5) < 1e-9 and abs(pp["right_vs_unpadded"] - 0.2 / 3) < 1e-9
    assert pp["prefix_b1_vs_batched_at_B_gt_1"] < 1e-12 and pp["between_batched_sizes"] < 1e-12
    assert pp["b1_prefix_paths_repeat_max"] == 0.0
    q = res["paired_level_differences"]
    assert abs(q["batch"]["1 vs 8"]["dld"]["max"] - 0.5) < 1e-9 and q["batch"]["8 vs 20"]["dld"]["max"] < 1e-9
    assert abs(q["padding"]["right vs unpadded"]["own_minus_merged"]["max"] - 0.2) < 1e-9
    assert q["prefix"]["b1 vs batched"]["dld"]["max"] < 1e-9
    two = res["effects_vs_reference"]["dld"]["two_way"]
    assert set(two) == {"batch x prefix", "batch x padding", "prefix x padding"}
    assert all(abs(r["interaction_mean"]) < 1e-9 for t in two.values() for r in t)      # additive by construction


def test_planted_interaction_and_copy_spread():
    d = tempfile.mkdtemp()

    def cell(model, p, batch, prefix, padding, head):
        x = fake_cell(lambda p, c: 0.4 * (c[1] == "batched" and c[2] == "right"))(model, p, batch, prefix, padding, head)
        x[1:] += 0.3
        return x
    res = C.run_score(PROMPTS[:3], None, None, d, cell=cell, ref=fake_ref)
    t = res["effects_vs_reference"]["dld"]["two_way"]["prefix x padding"]
    got = {(r["prefix"], r["padding"]): r["interaction_mean"] for r in t}
    assert abs(got[("batched", "right")] - 0.1) < 1e-9 and abs(got[("b1", "right")] + 0.1) < 1e-9
    assert res["cells"]["B1|b1|right"]["max_copy_spread"] == 0.0
    assert abs(res["cells"]["B13|b1|right"]["max_copy_spread"] - 0.3) < 1e-9


def test_time_cap_and_privacy_guard():
    d = tempfile.mkdtemp()
    now = [0.0]

    def cell(*a):
        now[0] += 10.0
        return fake_cell()(*a)
    res = C.run_score(PROMPTS[:3], None, None, d, cell=cell, ref=fake_ref, cap_s=100, clock=lambda: now[0])
    assert res["status"] == "capped" and res["run"]["cells_not_run"] and "prediction" not in res
    assert len(res["cells"]) + len(res["run"]["cells_not_run"]) == 16 and now[0] <= 100
    C.assert_private(C.paths().values())
    fires(lambda: C.assert_private([os.path.join(ROOT, "results", "case12_factorial.json")]))
    for f in (C.score, C.anchor):                       # no model is loaded on CPU by these tests
        assert callable(f)


def test_fp32_memory_guard():
    """QR G3: fp32 is skipped (nothing loaded, summary records it, status stays bf16_done) unless the limit is >= 1.15 x
    the fp32 weights; with this Mac's numbers it always skips."""
    need = C.fp32_weight_bytes()
    assert 32.0e9 < need < 33.5e9, need                 # Qwen3-8B, 8.19 B parameters x 4 bytes
    assert C.fp32_memory(C.MAC_RECOMMENDED_MAX)[0] is False
    assert C.fp32_memory(1.15 * need, need)[0] is True and C.fp32_memory(1.15 * need - 1, need)[0] is False
    d = tempfile.mkdtemp()
    C.run_score(PROMPTS[:3], None, None, d, cell=fake_cell(), ref=fake_ref)
    before = json.load(open(C.paths(d)["summary"]))
    assert C.skip_fp32_if_low_memory(d, C.MAC_RECOMMENDED_MAX) is True
    after = json.load(open(C.paths(d)["summary"]))
    assert after["status"] == "bf16_done" and not os.path.exists(C.paths(d)["fp32"])
    sk = after["run"]["fp32_skipped"]
    assert sk["reason"] == "memory" and sk["ran"] is False and sk["fp32_weight_bytes"] == need
    assert after["cells"] == before["cells"] and after["csv_sha256"] == before["csv_sha256"]
    assert C.skip_fp32_if_low_memory(d, 40e9, need) is False      # enough memory: the anchor goes ahead
    src = open(C.__file__).read()
    body = src[src.index("def anchor():"):src.index("def dry():")]
    assert body.index("skip_fp32_if_low_memory()") < body.index("load_fp32()") < body.index("run_anchor")


def test_spec():
    import case12_factorial_specs as S
    spec, files, dry = S.build()
    assert spec["priority"] == 55.0 and spec["gpu"] and spec["est_min"] == dry["est_min"] <= 120
    assert "metrics_file" not in spec and all(p.startswith("papers/derived/") for p in spec["expect"])
    assert not dry["fp32_runs_on_mac"] and not any("fp32" in p for p in spec["expect"])     # skipped: not expected
    assert spec["est_min"] == int(np.ceil(dry["bf16_min"] + C.LOAD_MIN + 1))
    for p in ("src/case12_factorial.py", "src/explore_e4b.py", "src/b8p0_lib.py", "src/gpulock.py",
              "src/explore_items.py", "results/explore_e4b_qwen.csv", "data/explore/items_hep.json"):
        assert p in files and f"{S.sha(p)}  {p}" in spec["cmd"]
    assert spec["cmd"].index(" score") < spec["cmd"].index(" anchor") and "shasum -a 256 -c" in spec["cmd"]


if __name__ == "__main__":
    torch.set_num_threads(2)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
    print("ALL PASS")
