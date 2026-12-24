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
            total = (max(map(len, rows.values())) // 64 + 1) * 64       # layout_check's multiple of 64, >= 1 pad
            assert p["left_pad"] == total - len(p["ids"]) >= 1 and total % 64 == 0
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
    assert len(C.CELLS) == len(set(C.CELLS)) == 24 and len(C.CELLS_A) == 16 and len(C.CELLS_B) == 8
    assert set(C.CELLS_A) | set(C.CELLS_B) == set(C.CELLS) and {c[2] for c in C.CELLS_B} == {"left"}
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
            rows = batch if prefix == "batched" else 1
            if padding == "left":                       # pads first, then prefix; mask 0 / position 0 on the pads
                k = p["left_pad"]
                assert k >= 1 and pre["use_cache"] is True and pre["past"] is None
                assert pre["input_ids"].tolist() == [[C.PAD_ID] * k + p["ids"][:n]] * rows
                assert pre["attention_mask"].tolist() == [[0] * k + [1] * n] * rows
                assert pre["position_ids"].tolist() == [[0] * k + list(range(n))] * rows
                assert suf["past"] == (batch, k + n), "the KV holds the pads and the prefix"
                assert suf["input_ids"].tolist() == [p["ids"][n:]] * batch
                assert suf["attention_mask"].tolist() == [[0] * k + [1] * (n + L_)] * batch
                assert suf["position_ids"].tolist() == [list(range(n, n + L_))] * batch
                assert x.shape == (batch,) and np.isfinite(x).all() and np.abs(x - want).max() < 1e-4, (batch, prefix)
                continue
            assert pre.get("attention_mask") is None and pre.get("position_ids") is None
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
    assert set(res["cells"]) == {C.cell_name(c) for c in C.CELLS_A} and res["job"] == "A"
    assert max(c["max_abs_dld"] for c in res["cells"].values()) < 1e-4
    assert "fp32_anchors" not in res and res["prediction"]["stated"] == C.PREDICTION
    pp = res["prediction"]["paired"]
    assert pp["decides"] and list(pp["factors"]["padding"]["pairs"]) == ["right vs unpadded"]
    assert "case12_relevant_pair" not in pp and res["prediction"]["padding_levels"] == ["right", "unpadded"]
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
    pr = res["prediction"]["vs_reference_descriptive"]
    assert abs(pr["batched_minus_batch1"] - 0.5) < 1e-9 and abs(pr["padding_minus"]["right - unpadded"] - 0.2 / 3) < 1e-9
    assert abs(pr["batched_prefix_minus_b1_prefix"]) < 1e-12
    fx = res["prediction"]["paired"]                    # Amendment 2: decides, on the contrast change
    e = fx["ordering_by_contrast"]["own_minus_merged"]                                  # +0.5 on all arms: no contrast
    assert abs(e["effects"]["padding"] - 0.2) < 1e-9 and e["effects"]["batch"] < 1e-9 and e["order"][0] == "padding"
    assert fx["clauses"]["i_ordering"] == "fails" and abs(fx["factors"]["batch"]["max_abs_dld"]["effect"] - 0.5) < 1e-9
    pp = res["prediction"]["paired_mean_dld_descriptive"]
    assert "decides" not in pp and abs(pp["batch1_vs_batched"] - 0.5) < 1e-9 and abs(pp["padding"]["right vs unpadded"] - 0.2 / 3) < 1e-9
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


def test_left_job_end_to_end_and_merge():
    """Job B on the tiny model after job A: reference equal bit for bit, 8 left cells, merged summary of all 24."""
    d = tempfile.mkdtemp()
    mdl = tiny()
    head = B.head_diff(mdl, "qwen")
    ps = PROMPTS[:6]
    fires(lambda: C.run_left(ps, mdl, head, d))         # no job A summary yet
    C.run_score(ps, mdl, head, d)
    C.skip_fp32_if_low_memory(d, C.MAC_RECOMMENDED_MAX)
    res = C.run_left(ps, mdl, head, d)
    assert res["status"] == "left_done" and res["job"] == "B" and res["run"]["reference_vs_job_a"]["equal"]
    assert set(res["cells"]) == {C.cell_name(c) for c in C.CELLS_B}
    assert max(c["max_abs_dld"] for c in res["cells"].values()) < 1e-4
    b = pd.read_csv(C.paths(d)["left_csv"])
    assert len(b) == 2 * 6 + 8 * 6 and set(b[b.phase == "cell"].padding) == {"left"}
    assert (b[b.phase == "cell"].left_pad >= 1).all() and (b[b.phase == "ref"].left_pad == 0).all()
    m = json.load(open(C.paths(d)["merged"]))
    assert m["job"] == "A+B" and set(m["cells"]) == {C.cell_name(c) for c in C.CELLS}
    fx = m["prediction"]["paired"]["factors"]
    assert set(fx["padding"]["pairs"]) == {"right vs unpadded", "right vs left", "unpadded vs left"}
    assert [fx[f]["n_pairs"] for f in ("batch", "padding", "prefix")] == [6, 3, 1]
    assert m["status"] == "merged" and "mps_reproducibility_finding" not in m and "prediction" not in res
    assert m["run"]["a"]["fp32_skipped"]["reason"] == "memory"
    assert m["csv_sha256"] == L.sha_file(C.paths(d)["csv"]) and m["left_csv_sha256"] == res["csv_sha256"]
    fires(lambda: C.run_left(ps, mdl, head, d))         # refuses to overwrite job B's CSV


def check_a_alone(d, status):
    """Amendment 2: B stopped -> the merged summary is job A's reading plus the finding."""
    m, a = (json.load(open(C.paths(d)[k])) for k in ("merged", "summary"))
    f = m["mps_reproducibility_finding"]
    assert m["status"] == "merged_job_b_stopped" and m["job"] == "A" and f["job_b_status"] == status
    assert f["reason"] == C.STOPS[status] and m["prediction"] == a["prediction"] and m["cells"] == a["cells"]
    assert m["prediction"]["padding_levels"] == ["right", "unpadded"] and m["prediction"]["paired"]["decides"]
    return f


def test_amendment2_factor_effects():
    """Planted per-level shifts on own only, so the contrast change of a pair is the difference of its two shifts."""
    d = tempfile.mkdtemp()
    B_, P_, Q_ = {1: 0.0, 8: 0.9, 13: 0.9, 20: 1.0}, {"b1": 0.0, "batched": 0.1}, dict(unpadded=0.0, right=0.2, left=0.6)
    bias = lambda p, c: (p["arm"] == "own") * (B_[c[0]] + (P_[c[1]] if c[0] > 1 else 7.0 * (c[1] == "batched")) + Q_[c[2]])
    # the 7.0 (prefix path at B = 1) must reach the batch factor only, never the prefix effect
    C.run_score(PROMPTS[:9], None, None, d, cell=fake_cell(bias), ref=fake_ref)
    C.run_left(PROMPTS[:9], None, None, d, cell=fake_cell(bias), ref=fake_ref)
    fx = json.load(open(C.paths(d)["merged"]))["prediction"]["paired"]
    f, near = fx["factors"], lambda a, b: abs(a - b) < 1e-9
    for n in C.CONTRASTS:                               # own only: both contrasts move alike
        g = {k: f[k]["by_contrast"][n] for k in f}
        assert near(g["prefix"]["effect"], 0.1) and near(g["prefix"]["mean_over_pairs"], 0.1)
        assert near(g["padding"]["effect"], 0.6) and g["padding"]["largest_pair"] == "unpadded vs left"
        assert near(g["padding"]["mean_over_pairs"], (0.2 + 0.4 + 0.6) / 3)
    assert near(f["padding"]["max_abs_dld"]["effect"], 0.6) and near(f["padding"]["mean_abs_dld"]["effect"], 0.2)
    c = fx["case12_relevant_pair"]
    assert near(c["by_contrast"]["own_minus_user"], 0.6) and c["pair"] == "unpadded vs left"
    want = {"1 vs 8": 6.0, "1 vs 13": 6.0, "1 vs 20": 5.9, "8 vs 13": 0.0, "8 vs 20": 0.1, "13 vs 20": 0.1}
    assert all(near(f["batch"]["pairs"][k]["by_contrast"]["own_minus_merged"], v) for k, v in want.items()) and len(want) == 6
    g = f["batch"]["by_contrast"]["own_minus_merged"]
    assert near(g["effect"], 6.0) and near(g["mean_over_pairs"], sum(want.values()) / 6)
    assert fx["clauses"] == dict(i_ordering="holds", ii_batched_sizes_equal="fails") and fx["overall_verdict"] == "partial"
    assert all(near(v, 0.1) for v in fx["batched_sizes"]["max_abs_contrast_change"].values())
    for r in fx["ordering_by_contrast"].values():
        assert r["holds"] and r["order"] == ["batch", "padding", "prefix"]
    d = tempfile.mkdtemp()                              # null: nothing planted
    C.run_score(PROMPTS[:3], None, None, d, cell=fake_cell(), ref=fake_ref)
    fx = json.load(open(C.paths(d)["summary"]))["prediction"]["paired"]
    assert all(v == 0 for r in fx["ordering_by_contrast"].values() for v in r["effects"].values())
    assert fx["batched_sizes"]["ld_bit_equal"] and fx["clauses"] == dict(i_ordering="fails", ii_batched_sizes_equal="holds")
    assert fx["overall_verdict"] == "null" and fx["null_check"]["ld_within_floor"]     # Amendment 5: not "partial"
    assert "contradicts the earlier observations" in fx["null_check"]["note"]


def test_amendment3_verdict_per_contrast():
    """The shift of one arm sets one contrast: merged -> own - merged, user -> own - user."""
    good = lambda c: 0.9 * (c[0] > 1) + 0.4 * (c[2] == "right") + 0.1 * (c[0] > 1 and c[1] == "batched")
    bad = lambda c: 5.0 * (c[2] == "right") + 0.1 * (c[0] > 1)                  # padding > batch > prefix
    for merged, user, verdict in ((good, good, "holds"), (good, bad, "partial"), (bad, good, "partial"), (bad, bad, "fails")):
        d = tempfile.mkdtemp()
        bias = lambda p, c: {"own": lambda c: 0.0, "merged": merged, "user": user}[p["arm"]](c)
        fx = C.run_score(PROMPTS[:6], None, None, d, cell=fake_cell(bias), ref=fake_ref)["prediction"]["paired"]
        r = fx["ordering_by_contrast"]
        assert fx["clauses"]["i_ordering"] == verdict, (fx["clauses"], verdict)
        assert r["own_minus_merged"]["holds"] is (merged is good) and r["own_minus_user"]["holds"] is (user is good)
        assert abs(r["own_minus_merged"]["effects"]["padding"] - (0.4 if merged is good else 5.0)) < 1e-9
        s = fx["summary_max_over_contrasts"]            # a summary only: it never sets the verdict
        assert s["decides"] is False and abs(s["effects"]["padding"] - (0.4 if verdict == "holds" else 5.0)) < 1e-9


def test_amendment4_overall_verdict():
    """All six (i) x (ii) combinations, end to end at floor 0; a size step on one contrast is enough to fail (ii)."""
    good = lambda c: 0.75 * (c[0] > 1) + 0.25 * (c[2] == "right")
    bad = lambda c: 4.0 * (c[2] == "right") + 0.5 * (c[0] > 1)
    want = {("holds", "holds"): "holds", ("holds", "fails"): "partial", ("partial", "holds"): "partial",
            ("partial", "fails"): "partial", ("fails", "holds"): "partial", ("fails", "fails"): "fails"}
    seen = {}
    for one, (merged, user) in dict(holds=(good, good), partial=(good, bad), fails=(bad, bad)).items():
        for two, step in dict(holds=0.0, fails=2.0 ** -10).items():
            d = tempfile.mkdtemp()
            shift = lambda p, c: ({"own": lambda c: 0.0, "merged": merged, "user": user}[p["arm"]](c)
                                  + step * (c[0] == 20 and p["arm"] == "user"))
            fx = C.run_score(PROMPTS[:6], None, None, d, ref=lambda model, p, head: 0.0,
                             cell=lambda model, p, b, x, q, head: np.full(b, shift(p, (b, x, q))))["prediction"]["paired"]
            assert fx["clauses"] == dict(i_ordering=one, ii_batched_sizes_equal=two), (one, two, fx["clauses"])
            seen[(one, two)] = fx["overall_verdict"]
            assert fx["null_check"]["applies"] is False and "note" not in fx["null_check"]
            r = fx["registry_row_233"]
            assert r["pair"] == "13 vs 20" and r["by_contrast"] == dict(own_minus_merged=0.0, own_minus_user=step)
            assert r["contrasts_within_floor"] is r["ld_within_floor"] is (two == "holds") and r["max_abs_dld"] == step
            assert fx["batched_sizes"]["pairs"] == ["8 vs 13", "8 vs 20", "13 vs 20"]
    assert seen == want


def test_amendment4_floor_boundary():
    """Clause (ii) is <= floor: holds at the floor, fails one float above it, on either contrast and any size pair."""
    def pairs(x, name, contrast):
        z = lambda: {n: dict(mean=0.0, max=0.0) for n in ("dld", *C.CONTRASTS)}
        out = dict(batch={f"{a} vs {b}": z() for a, b in ((1, 8), (1, 13), (1, 20), (8, 13), (8, 20), (13, 20))},
                   prefix={"b1 vs batched": z()}, padding={"right vs unpadded": dict(z(), label="padding only")})
        out["batch"][name][contrast] = dict(mean=x, max=x)
        return out
    for contrast in C.CONTRASTS:
        for name in ("8 vs 13", "8 vs 20", "13 vs 20"):
            for x, want in ((0.0, "holds"), (0.25, "holds"), (float(np.nextafter(0.25, 1)), "fails")):
                fx = C.factor_effects(pairs(x, name, contrast), 0.25)
                assert fx["clauses"]["ii_batched_sizes_equal"] == want and fx["batched_sizes"]["floor"] == 0.25
                assert fx["registry_row_233"]["contrasts_within_floor"] is (want == "holds" or name != "13 vs 20")
        assert C.factor_effects(pairs(9.0, "1 vs 8", contrast), 0.25)["clauses"]["ii_batched_sizes_equal"] == "holds"


def test_amendment5_null_is_checked_first():
    """Every factor AT the floor -> null, both clauses still reported; any one factor, on either contrast, one float above
    it -> the clause logic."""
    floor, up = 0.25, float(np.nextafter(0.25, 1))
    first = dict(batch="1 vs 8", padding="right vs unpadded", prefix="b1 vs batched")

    def pairs(above=None, contrast=None, ld=0.0):
        z = lambda: dict({n: dict(mean=floor, max=floor) for n in C.CONTRASTS}, dld=dict(mean=ld, max=ld))
        out = dict(batch={f"{a} vs {b}": z() for a, b in ((1, 8), (1, 13), (1, 20), (8, 13), (8, 20), (13, 20))},
                   padding={"right vs unpadded": dict(z(), label="padding only")}, prefix={"b1 vs batched": z()})
        if above:
            out[above][first[above]][contrast] = dict(mean=up, max=up)
        return out
    fx = C.factor_effects(pairs(), floor)
    assert fx["overall_verdict"] == "null" and fx["null_check"]["applies"] is True
    assert fx["clauses"] == dict(i_ordering="fails", ii_batched_sizes_equal="holds")
    assert "contradicts the earlier observations" in fx["null_check"]["note"]
    fx = C.factor_effects(pairs(ld=0.5), floor)         # a shift common to all arms: null on contrasts, LD shown beside it
    assert fx["overall_verdict"] == "null" and fx["null_check"]["ld_within_floor"] is False
    for f in first:
        for contrast in C.CONTRASTS:
            fx = C.factor_effects(pairs(f, contrast), floor)
            assert fx["null_check"]["applies"] is False and fx["overall_verdict"] == "partial", (f, contrast)
            assert fx["clauses"] == dict(i_ordering="fails", ii_batched_sizes_equal="holds")
    p = pairs()                                         # leaves null through a batched-size pair: both clauses fail
    p["batch"]["13 vs 20"]["own_minus_user"] = dict(mean=up, max=up)
    assert C.factor_effects(p, floor)["overall_verdict"] == "fails"


def test_amendment3_labels():
    d = tempfile.mkdtemp()
    a = C.run_score(PROMPTS[:3], None, None, d, cell=fake_cell(), ref=fake_ref)
    b = C.run_left(PROMPTS[:3], None, None, d, cell=fake_cell(), ref=fake_ref)
    m = json.load(open(C.paths(d)["merged"]))
    assert b["label"] == m["job_b_label"] == "a related, narrower probe of left padding"
    assert "not a replication of layout_check_8b" in b["label_note"] and b["label_note"] == m["job_b_label_note"]
    left = "left padding + attention mask"
    want = {"right vs unpadded": "padding only", "right vs left": left, "unpadded vs left": left}
    fx = m["prediction"]["paired"]
    assert m["prediction"]["padding_pair_labels"] == want
    for ps in (fx["factors"]["padding"]["pairs"], m["paired_level_differences"]["padding"]):
        assert {k: v["label"] for k, v in ps.items()} == want
    assert fx["case12_relevant_pair"]["label"] == left and "no padding-only claim" in fx["padding_note"]
    for x in (fx, a["prediction"]["paired"]):
        assert x["clean_padding_only_pair"]["pair"] == "right vs unpadded"
        assert x["clean_padding_only_pair"]["label"] == "padding only"
    assert "padding_note" not in a["prediction"]["paired"]


def test_padding_only_pair_shares_the_mask_path():
    """Amendment 3 (d): right vs unpadded give SDPA the same None / explicit mask pattern; left does not."""
    mdl, seen, real = tiny(), [], torch.nn.functional.scaled_dot_product_attention

    def spy(*a, **k):
        seen.append(k.get("attn_mask") is not None)
        return real(*a, **k)
    head, got = B.head_diff(mdl, "qwen"), {}
    torch.nn.functional.scaled_dot_product_attention = spy
    try:
        for c in C.CELLS:
            seen.clear()
            C.cell_ld(mdl, PROMPTS[0], *c, head)
            got[c] = list(seen)
    finally:
        torch.nn.functional.scaled_dot_product_attention = real
    for b, x, _ in C.CELLS_B:
        assert got[(b, x, "right")] == got[(b, x, "unpadded")] == [False] * 2 + [True] * 2      # prefix, suffix; 2 layers
        assert got[(b, x, "left")] == [True] * 4


def test_amendment2_nonfinite_and_floor_stops():
    ps = PROMPTS[:3]

    def job_a():
        d = tempfile.mkdtemp()
        C.run_score(ps, None, None, d, cell=fake_cell(), ref=fake_ref)
        return d

    def nan_cell(model, p, batch, prefix, padding, head):       # first left cell fine, second not
        x = fake_cell()(model, p, batch, prefix, padding, head)
        return x * np.nan if prefix == "batched" and p["arm"] == "merged" else x
    d = job_a()
    res = C.run_left(ps, None, None, d, cell=nan_cell, ref=fake_ref)
    assert res["status"] == "stopped_nonfinite" and list(res["cells"]) == ["B1|b1|left"]
    f = check_a_alone(d, "stopped_nonfinite")
    assert f["nonfinite_at"].startswith("B1|batched|left|") and f["reference_vs_job_a"]["equal"]
    fires(lambda: C.finish(res), SystemExit)
    d, seen = job_a(), []

    def bad_ref(model, p, head):
        seen.append(p)
        if len(seen) == 5:
            raise C.NonFinite("reference|x")
        return base(p)
    res = C.run_left(ps, None, None, d, cell=fake_cell(), ref=bad_ref)
    assert res["status"] == "stopped_nonfinite" and "cells" not in res
    assert check_a_alone(d, "stopped_nonfinite")["nonfinite_at"] == "reference|x"
    d, seen2 = job_a(), []

    def noisy(model, p, head):
        seen2.append(p)
        return base(p) + 1e-6 * (len(seen2) == 5)
    assert C.run_left(ps, None, None, d, cell=fake_cell(), ref=noisy)["status"] == "stopped_floor"
    check_a_alone(d, "stopped_floor")
    d, now = job_a(), [0.0]                             # Amendment 3 (b): the cap is a stop, A's reading, no merged file

    def slow(*a):
        now[0] += 10.0
        return fake_cell()(*a)
    res = C.run_left(ps, None, None, d, cell=slow, ref=fake_ref, cap_s=100, clock=lambda: now[0])
    assert res["status"] == "capped" and not os.path.exists(C.paths(d)["merged"])
    q, a = res["partial"], json.load(open(C.paths(d)["summary"]))
    k = 8 - len(res["run"]["cells_not_run"])
    assert 0 < k < 8 and q == dict(descriptive_only=True, n_rows=6 + 3 * k, n_reference_rows=6, n_cell_rows=3 * k,
                                   n_cells_done=k, n_cells_planned=8)
    assert q["n_rows"] == len(pd.read_csv(C.paths(d)["left_csv"])) and "prediction" not in res
    assert res["reading_on_job_a_alone"]["prediction"] == a["prediction"]
    assert res["reading_on_job_a_alone"]["csv_sha256"] == a["csv_sha256"]
    fires(lambda: C.finish(res), SystemExit)
    mdl = tiny()                                        # the real scorers: a NaN weight is caught, not averaged away
    head = B.head_diff(mdl, "qwen") * float("nan")
    fires(lambda: C.ref_ld(mdl, ps[0], head), C.NonFinite)
    fires(lambda: C.run_cells(ps, mdl, head, C.CELLS_B, "bf16", [], os.path.join(d, "x.csv"), 0, 1e9, C.cell_ld,
                              lambda: 0.0), C.NonFinite)


def test_left_padding_equals_layout_check_path():
    """left_masks against the code that wrote results/layout_check_8b.json: common.encode's ids, mask and positions on the
    task's 18 prompts, and common.decision_logits' LD on the tiny model."""
    import common
    old, common.DEV = common.DEV, "cpu"                 # never touch the GPU here
    try:
        tok = L.load_tokenizer("qwen")
        tok.padding_side = "left"                       # as common.load
        items = {str(i["task_id"]): i for i in B.test_items()}
        mdl = tiny()
        ids = [L.PINS["qwen"]["approve"], L.PINS["qwen"]["reject"]]
        n_equal = 0
        for k in (0, 3, 6, 9):
            rows = B.task_rows(tok, "qwen", items[PROMPTS[k]["task_id"]])
            inp, am, pos = common.encode(tok, [r["prompt"] for r in rows])
            for p in PROMPTS[k:k + 3]:
                i = next(i for i, r in enumerate(rows) if (r["layout"], r["quality"], r["wording"]) == (p["arm"], "bug", 1))
                if inp.shape[1] != p["left_pad"] + len(p["ids"]):       # longest is an exact multiple: +64 by design
                    assert p["left_pad"] + len(p["ids"]) == inp.shape[1] + 64
                    continue
                pre, m, q = C.left_masks(p)
                assert inp[i].tolist() == pre + p["ids"][p["n"]:] and am[i].tolist() == m and pos[i].tolist() == q
                n_equal += 1
            lg = common.decision_logits(mdl, tok, [r["prompt"] for r in rows if r["quality"] == "bug" and r["wording"] == 1],
                                        ids, bs=8)
            arms = [r["layout"] for r in rows if r["quality"] == "bug" and r["wording"] == 1]
            for p in PROMPTS[k:k + 3]:
                got = C.cell_ld(mdl, p, 8, "b1", "left", B.head_diff(mdl, "qwen"))[0]
                assert abs(got - (lg[arms.index(p["arm"])][0] - lg[arms.index(p["arm"])][1])) < 1e-4
        assert n_equal >= 6
    finally:
        common.DEV = old


def test_left_job_stops_on_reference_mismatch_and_plants():
    d = tempfile.mkdtemp()
    ps, ran = PROMPTS[:9], []

    def bias(p, c):                                     # batched +0.5; right +0.2 on merged; left +0.3 on own
        return 0.5 * (c[0] > 1) + 0.2 * (c[2] == "right" and p["arm"] == "merged") + 0.3 * (c[2] == "left" and
                                                                                          p["arm"] == "own")
    C.run_score(ps, None, None, d, cell=fake_cell(bias), ref=fake_ref)
    off = lambda model, p, head: base(p) + 1e-12 * (p["arm"] == "user")     # one ulp-scale change: must stop
    d2 = tempfile.mkdtemp()
    for f in ("csv", "summary"):
        open(C.paths(d2)[f], "w").write(open(C.paths(d)[f]).read())

    def cell(*a):
        ran.append(a)
        return fake_cell(bias)(*a)
    res = C.run_left(ps, None, None, d2, cell=cell, ref=off)
    assert res["status"] == "stopped_reference_mismatch" and ran == [] and res["cells"] == {}
    assert res["run"]["reference_vs_job_a"]["run1"]["n_not_equal"] == 3
    fires(lambda: C.finish(res), SystemExit)
    check_a_alone(d2, "stopped_reference_mismatch")
    a = open(C.paths(d)["csv"]).read()                  # job A's CSV changed after its summary: refuse
    d3 = tempfile.mkdtemp()
    open(C.paths(d3)["summary"], "w").write(open(C.paths(d)["summary"]).read())
    open(C.paths(d3)["csv"], "w").write(a + a.splitlines()[-1] + "\n")
    fires(lambda: C.run_left(ps, None, None, d3, cell=cell, ref=fake_ref))
    res = C.run_left(ps, None, None, d, cell=fake_cell(bias), ref=fake_ref)
    assert res["status"] == "left_done"
    m = json.load(open(C.paths(d)["merged"]))
    pp = m["prediction"]["paired_mean_dld_descriptive"]
    assert abs(pp["batch1_vs_batched"] - 0.5) < 1e-9 and pp["between_batched_sizes"] < 1e-12
    assert abs(pp["padding"]["right vs unpadded"] - 0.2 / 3) < 1e-9 and abs(pp["padding"]["unpadded vs left"] - 0.1) < 1e-9
    assert abs(pp["padding"]["right vs left"] - (0.2 + 0.3) / 3) < 1e-9 and pp["prefix_b1_vs_batched_at_B_gt_1"] < 1e-12
    c = m["cells"]["B8|b1|left"]
    assert abs(c["contrasts"]["own_minus_user"]["max_abs_change"] - 0.3) < 1e-9 and abs(c["max_abs_dld"] - 0.8) < 1e-9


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
    (a, b), files, dry = S.build()
    assert a["id"] == "case12_factorial" and b["id"] == "case12_factorial_left" and b["deps"] == ["case12_factorial"]
    assert a["priority"] == b["priority"] == 55.0 and a["gpu"] and b["gpu"]
    assert a["est_min"] == dry["a"]["est_min"] == int(np.ceil(dry["a"]["bf16_min"] + C.LOAD_MIN + 1)) <= 120
    assert b["est_min"] == dry["b"]["est_min"] == int(np.ceil(dry["b"]["bf16_min"] + C.LOAD_MIN)) <= 60
    assert not dry["fp32_runs_on_mac"]
    rel = os.path.relpath(C.OUT, os.path.dirname(os.path.dirname(os.path.abspath(C.__file__))))  # private, git-ignored
    for s_ in (a, b):
        assert "metrics_file" not in s_ and all(p.startswith(rel + "/") for p in s_["expect"])
        assert not any("fp32" in p for p in s_["expect"]) and "shasum -a 256 -c" in s_["cmd"]
        for p in ("src/case12_factorial.py", "src/explore_e4b.py", "src/b8p0_lib.py", "src/gpulock.py",
                  "src/explore_items.py", "results/explore_e4b_qwen.csv", "data/explore/items_hep.json"):
            assert p in files and f"{S.sha(p)}  {p}" in s_["cmd"]
    assert a["cmd"].index(" score") < a["cmd"].index(" anchor") and " left" not in a["cmd"]
    assert b["cmd"].endswith("case12_factorial.py left") and " score" not in b["cmd"]
    assert set(b["expect"]) == {f"{rel}/case12_factorial_{n}" for n in ("left.csv", "left.json", "merged.json")}

if __name__ == "__main__":
    torch.set_num_threads(2)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
    print("ALL PASS")
