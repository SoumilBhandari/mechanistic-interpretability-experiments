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
    for k in ("gptoss", "gptoss_low", "gptoss_high"):                        # ruling (d)
        assert M.MODELS[k]["min_gpus"] == 2 and M.MODELS[k]["pad_fixed"]
    assert not any(M.MODELS[k]["pad_fixed"] for k in M.MODELS if not k.startswith("gptoss"))
    assert set(M.FAMILIES) == {"qwen", "llama", "mistral", "gemma", "gpt-oss", "olmo"}            # ruling (b)
    assert M.pad_config() is False and M.LENIENCE_BAR == 0.5 and M.ROWS_TOL == 1e-3     # rule (a), Mac dry run
    assert M.LENIENCE_ANCHORS == ("qwen8b", "llama8b")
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


def test_wiring_check_every_path():
    """QR G3: the head check runs without the prefix cache too (Gemma, gpt-oss, thinking runs), a broken head fails it,
    and the row-count check re-scores the same rows inside a larger batch."""
    mdl = tiny(transformers.Qwen3ForCausalLM, transformers.Qwen3Config, vocab_size=97, head_dim=8)
    rng = np.random.default_rng(1)
    head = rng.integers(2, 97, size=12).tolist()
    toks = [head + rng.integers(2, 97, size=n).tolist() for n in (3, 7, 5)]
    a, r = [5, 5, 5], [11, 11, 11]
    for cached in (True, False):
        res = M.prefix_check(mdl, toks, a, r, cached, sizes=[3, 6, 9, 12])
        assert (res["max_abs_cached_vs_full"] is None) == (not cached) and res["abs_model_vs_readout"] < 1e-4
        rc = res["rows_check"]
        assert set(rc["max_abs_ld_by_size"]) == {"6", "9", "12"} and rc["max_abs_ld"] < 1e-4 and rc["mixing_allowed"]
    assert "rows_check" not in M.prefix_check(mdl, toks, a, r, False, sizes=[3])
    assert M.batch_sizes(9) == [18, 27, 36, 45] and M.batch_sizes(5) == [10, 15, 20, 25]
    orig = mdl.forward

    def softcapped(*x, **k):                     # a head the read-out does not reproduce (e.g. a logit softcap)
        out = orig(*x, **k)
        out.logits[..., 5] += 3.0
        return out
    mdl.forward = softcapped
    with raises(AssertionError, match="wiring"):
        M.prefix_check(mdl, toks, a, r, False)


def ld_frame(own_shift, bug_extra, n=40, key="qwen4b", seed=0):
    """own = merged + own_shift on both qualities + bug_extra on bugged code; user / filler / system = merged + noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n):
        u = rng.normal(0, 1)
        for v, mu in (("correct", 2.0), ("easy", -1.0)):
            for w in (1, 2, 3):
                base = mu + u + rng.normal(0, 0.5)
                for arm in ("user", "merged", "own", "system", "filler"):
                    ld = base + rng.normal(0, 0.2) + (own_shift + (bug_extra if v == "easy" else 0) if arm == "own" else 0)
                    rows.append(dict(model=key, task_id=f"t{t:03d}", version=v, arm=arm, wording=w, ld=ld,
                                     verdict_share=0.99, parsed=1, closed=1))
    return pd.DataFrame(rows)


def test_ld_read_recovers_planted_lenience():
    """A pure criterion shift (E4-type lenience) is invisible to the AUC table but recovered by the reported LD read;
    a bug-only shift shows as the bug - correct interaction."""
    df = ld_frame(1.5, 0.0)
    T = M.analyze_model(df, dict(model="qwen4b"))["cells"]["easy"]["contrasts"]["T"]
    assert abs(T["est"]) < 0.03 and not T["declared"]
    r = M.ld_read(df, "qwen4b")["easy"]
    om = r["pairs"]["own_minus_merged"]
    assert abs(om["ld"]["bug"]["est"] - 1.5) < 0.1 and om["ld"]["bug"]["ci95"][0] > 1.0 and om["ld"]["bug"]["twoway_ci95"][0] > 1.0
    assert om["ld"]["bug_minus_correct"]["ci95"][0] < 0 < om["ld"]["bug_minus_correct"]["ci95"][1]
    assert om["p_mean_sigmoid"]["bug"]["est"] > 0 and om["p_share_ld_gt0"]["bug"]["est"] > 0
    assert om["p_mean_sigmoid"]["bug"]["est"] != om["p_share_ld_gt0"]["bug"]["est"] and om["excluded"] is None
    assert abs(r["pairs"]["merged_minus_user"]["ld"]["bug"]["est"]) < 0.1
    adj = r["adjusted"]
    assert adj["baseline_arm"] == "user" and adj["own_minus_user"]["n_tasks"] == 40
    assert abs(adj["own_minus_merged"]["common_mean_over_splits_twoway"]["est"]) < 0.2
    r = M.ld_read(ld_frame(0.5, 1.0), "qwen4b")["easy"]["pairs"]["own_minus_user"]["ld"]["bug_minus_correct"]
    assert abs(r["est"] - 1.0) < 0.1 and r["ci95"][0] > 0.7
    m7 = M.ld_read(ld_frame(0.0, 0.0).assign(model="mistral7b"), "mistral7b", adjusted=False)["easy"]["pairs"]
    assert "ruling 4" in m7["own_minus_merged"]["excluded"] and m7["own_minus_filler"]["excluded"] is None
    assert "approve_correct" not in M.descriptives(df, "easy")["own"]


def test_rows_check_flag_and_pad_mode():
    """Ruling (a): mixing_allowed is False when a batch size moves LD by more than 1e-3; pad-to-max scores every batch
    at the run's largest size, gives the same LDs on CPU fp32, and is part of the grid (no mixed resume)."""
    mdl = tiny(transformers.Qwen3ForCausalLM, transformers.Qwen3Config, vocab_size=97, head_dim=8)
    toks = [[3, 4, 5, 6], [3, 4, 5, 7, 8]]
    orig = M.last_hidden

    def size_dependent(m, t, pc):                    # a fake kernel whose output moves with the batch size
        h = orig(m, t, pc)
        return h + 1.0 * (len(t) > 2)
    M.last_hidden = size_dependent
    try:
        rc = M.prefix_check(mdl, toks, [5, 5], [11, 11], False, sizes=[2, 4])["rows_check"]
    finally:
        M.last_hidden = orig
    assert rc["max_abs_ld"] > M.ROWS_TOL and not rc["mixing_allowed"]
    tmp = pathlib.Path(tempfile.mkdtemp())
    p = tmp / "pins.json"
    d = dict(json.load(open(M.PINS_PATH)), pad_to_max=None)
    p.write_text(json.dumps(d))
    with raises(SystemExit, match="pad_to_max is null"):
        M.run("qwen4b", str(tmp / "x"), pins_path=str(p))
    assert M.pad_rule("qwen4b", 5, path=str(p)) == (False, "pins.json pad_to_max null (dry run only)")
    assert M.pad_rule("gptoss", None, path=str(p))[0] and M.pad_rule("qwen4b", None, cli=True, path=str(p))[0]
    p.write_text(json.dumps(dict(d, pad_to_max=True)))
    assert M.pad_rule("qwen4b", None, path=str(p)) == (True, "pins.json pad_to_max true")
    tok = tokenizer("qwen4b")
    mdl = tiny_qwen(len(tok))
    info = dict(device="cpu-test")
    M.run("qwen4b", str(tmp / "plain"), n_tasks=5, loaded=(tok, mdl, info))
    M.run("qwen4b", str(tmp / "pad"), n_tasks=5, loaded=(tok, mdl, info), pad_to_max=True)
    a = pd.read_csv(tmp / "plain" / "effect_map_qwen4b.csv", dtype={"task_id": str})
    b = pd.read_csv(tmp / "pad" / "effect_map_qwen4b.csv", dtype={"task_id": str})
    assert len(a) == len(b) == 297 and (a[["task_id", "version", "arm", "wording"]] == b[["task_id", "version", "arm", "wording"]]).all().all()
    assert np.abs(a.ld - b.ld).max() < 1e-4
    ma = json.load(open(tmp / "plain" / "effect_map_qwen4b.meta.json"))["pad_rule"]
    mb = json.load(open(tmp / "pad" / "effect_map_qwen4b.meta.json"))["pad_rule"]
    assert ma["pad_to"] is None and mb["pad_to"] == 27 and ma["batch_sizes"] == [18, 27]
    assert open(tmp / "plain" / "grid.sha256").read() != open(tmp / "pad" / "grid.sha256").read()
    rc = json.load(open(tmp / "pad" / "attempts.json"))[0]["prefix_check"]["rows_check"]
    assert set(rc["max_abs_ld_by_size"]) == {"27", "36", "45"} and "mixing_allowed" in rc


def lenience_inputs(est):
    """Hand-built per / ld for lenience_tally: est = {model: (point, two-way lower)} on easy bugs."""
    per, ld = {}, {}
    for k in M.BASE_KEYS:
        per[k] = dict(compliance=dict(ok=True), cells={})
        pt, lo = est.get(k, (0.0, -0.2))
        c = dict(est=pt, ci95=[lo, pt + 0.2], twoway_ci95=[lo, pt + 0.2], n=81)
        ld[k] = dict(easy=dict(n_tasks=81, pairs=dict(
            own_minus_merged=dict(excluded=M.LD_EXCLUDED.get((k, "own_minus_merged")), ld=dict(bug=c)),
            own_minus_filler=dict(excluded=None, ld=dict(bug=c)))))
    return per, ld


def test_lenience_row():
    """Ruling (b): >= 0.5 and two-way lower > 0 in >= 3 models from >= 2 families; anchors and Mistral-7B excluded."""
    T = lambda e: M.lenience_tally(*lenience_inputs(e))["easy"]
    t = T({"olmo7b": (0.6, 0.1), "gemma12b": (0.8, 0.3), "mistral24b": (0.5, 0.05)})
    assert t["fires"] and t["families"] == ["gemma", "mistral", "olmo"] and t["beside"]["olmo7b"]["own_minus_filler"]
    assert not T({"olmo7b": (0.6, 0.1), "gemma12b": (0.8, 0.3), "mistral24b": (0.49, 0.05)})["fires"]   # point bar
    assert not T({"olmo7b": (0.6, 0.1), "gemma12b": (0.8, 0.3), "mistral24b": (0.9, -0.01)})["fires"]   # CI bar
    t = T({"qwen4b": (1.0, 0.5), "qwen8b": (1.0, 0.5), "llama8b": (1.0, 0.5), "mistral7b": (1.0, 0.5)})
    assert not t["fires"] and t["declared"] == ["qwen4b"]
    assert t["excluded"]["qwen8b"].startswith("replication anchor") and "ruling 4" in t["excluded"]["mistral7b"]
    assert t["replication"] == dict(qwen8b=True, llama8b=True) and t["beside"]["qwen8b"]["role"].startswith("replication")
    one_family = M.lenience_tally(*lenience_inputs({"qwen4b": (1.0, 0.5)}))
    assert not one_family["easy"]["fires"]
    per, ld = lenience_inputs({"olmo7b": (0.6, 0.1), "gemma12b": (0.8, 0.3), "gptoss": (0.7, 0.2)})
    d = M.decide(per, {}, ld)
    assert d["verdict"] == "small_everywhere" and d["lenience"]["fires"] and d["lenience"]["bug_types"] == ["easy"]
    assert not M.decide(per, {})["lenience"]["fires"]


def saturated_frame(key, shift, base, n=60, seed=0):
    """own and merged; bugged-code LD around `base`; own gets +shift on bugged code only."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n):
        u = rng.normal(0, 1)
        for v in ("correct", "easy"):
            for w in (1, 2, 3):
                x = base + u + rng.normal(0, 0.5)
                for arm in ("merged", "own"):
                    rows.append(dict(model=key, task_id=f"t{t:03d}", version=v, arm=arm, wording=w, closed=1,
                                     ld=x + rng.normal(0, 0.2) + (shift if arm == "own" and v == "easy" else 0.0)))
    return pd.DataFrame(rows)


def test_lenience_scales_ld_only_shift():
    """Advisor addition to ruling (b): P beside LD for every pair; the row's bar on each scale; a planted LD-only shift
    (sigmoid saturated: P cannot move) fires on LD, not on P, and every planted model is flagged."""
    planted = ("olmo7b", "gemma12b", "mistral24b")
    ld = {k: M.ld_read(saturated_frame(k, 2.0 if k in planted else 0.0, 45.0), k, adjusted=False) for k in M.BASE_KEYS}
    per = {k: dict(compliance=dict(ok=True), cells={}) for k in M.BASE_KEYS}
    t = M.lenience_tally(per, ld)["easy"]
    assert t["fires"] and t["fires_by_scale"] == dict(ld=True, p_mean_sigmoid=False, p_share_ld_gt0=False)
    assert set(planted) <= set(t["disagreements"]) and t["p_ci_above_0"] == dict(p_mean_sigmoid=[], p_share_ld_gt0=[])
    for k in planted:
        f = t["beside"][k]["scales"]
        assert t["beside"][k]["ld_declared"] and all(f[sc]["disagree"] and f[sc]["p_ci_side"] == 0 for sc in M.P_SCALES)
    # the same shift where P can move: LD and both P scales agree, no flag
    ld = {k: M.ld_read(saturated_frame(k, 1.5 if k in planted else 0.0, -1.0), k, adjusted=False) for k in M.BASE_KEYS}
    t = M.lenience_tally(per, ld)["easy"]
    assert t["fires_by_scale"] == dict(ld=True, p_mean_sigmoid=True, p_share_ld_gt0=True)
    assert not set(planted) & set(t["disagreements"])
    assert all(t["beside"][k]["own_minus_merged"][m]["twoway_ci95"] for k in planted for m in ("ld",) + M.P_SCALES)
    # every ld_read pair carries LD and both P scales, each with both CIs
    for pr in M.ld_read(ld_frame(1.0, 0.0), "qwen4b", adjusted=False)["easy"]["pairs"].values():
        for m in ("ld",) + M.P_SCALES:
            assert all(pr[m][q]["ci95"] and pr[m][q]["twoway_ci95"] for q in ("bug", "correct", "bug_minus_correct"))
    assert M.scale_flags(dict(twoway_ci95=[0.1, 0.5]), dict(twoway_ci95=[-0.3, -0.1]), True)["reversal"]


def test_cuda_pad_gate():
    """Rule (a) on Delta: the first run with a gate path writes the gate from its rows_check before scoring; a gate saying
    'not allowed' pads every later run; pins true pads without a gate; a gate from another script version is refused."""
    tmp = pathlib.Path(tempfile.mkdtemp())
    p = tmp / "pins.json"
    p.write_text(json.dumps(dict(json.load(open(M.PINS_PATH)), pad_to_max=False)))
    tok = tokenizer("qwen4b")
    mdl = tiny_qwen(len(tok))
    info = dict(device="cpu-test")
    gate = tmp / "gate" / "pad_gate.json"
    M.run("qwen4b", str(tmp / "first"), n_tasks=1, loaded=(tok, mdl, info), pins_path=str(p), pad_gate=str(gate))
    g = json.load(open(gate))
    assert g["mixing_allowed"] and not g["pad_to_max"] and set(g["rows_check"]["max_abs_ld_by_size"]) == {"27", "36", "45"}
    meta = json.load(open(tmp / "first" / "effect_map_qwen4b.meta.json"))["pad_rule"]
    assert meta["pad_to"] is None and meta["gate"]["by"] == "qwen4b" and "mixing allowed, disclosed" in meta["why"]
    gate.write_text(json.dumps(dict(g, mixing_allowed=False, pad_to_max=True)))           # CUDA says: not allowed
    M.run("qwen4b", str(tmp / "second"), n_tasks=1, loaded=(tok, mdl, info), pins_path=str(p), pad_gate=str(gate))
    meta = json.load(open(tmp / "second" / "effect_map_qwen4b.meta.json"))["pad_rule"]
    assert meta["pad"] and meta["pad_to"] == 18 and "mixing not allowed" in meta["why"]
    assert M.write_gate(str(gate), dict(g, model="other"))["model"] == "qwen4b"            # first writer wins
    gate.write_text(json.dumps(dict(g, script_sha256="0" * 64)))
    with raises(AssertionError, match="another script version"):
        M.run("qwen4b", str(tmp / "third"), n_tasks=1, loaded=(tok, mdl, info), pins_path=str(p), pad_gate=str(gate))
    p.write_text(json.dumps(dict(json.load(open(M.PINS_PATH)), pad_to_max=True)))
    M.run("qwen4b", str(tmp / "fourth"), n_tasks=1, loaded=(tok, mdl, info), pins_path=str(p),
          pad_gate=str(tmp / "never.json"))
    assert not (tmp / "never.json").exists()


def test_sdt_criterion_shift_and_reading():
    """OPEN 22 (pre-ruled): a pure criterion shift moves c, not d'; 'small everywhere' + lenience row -> the reading."""
    r = M.ld_read(ld_frame(1.5, 0.0, n=200), "qwen4b", adjusted=False)["easy"]["sdt"]
    c, d = r["own_minus_merged"]["c"], r["own_minus_merged"]["d_prime"]
    assert c["ci95"][0] > 1.0 and c["twoway_ci95"][0] > 1.0                   # own approves more: higher c
    assert d["twoway_ci95"][0] < 0 < d["twoway_ci95"][1] and abs(d["est"]) < 0.2 and set(r) >= {"own", "merged"}
    per, ld = lenience_inputs({"olmo7b": (0.6, 0.1), "gemma12b": (0.8, 0.3), "gptoss": (0.7, 0.2)})
    dec = M.decide(per, {}, ld)
    assert dec["verdict"] == "small_everywhere" and dec["lenience"]["reading"].startswith("lenience is a criterion shift")
    per, ld = lenience_inputs({})
    assert M.decide(per, {}, ld)["lenience"]["reading"] is None


def test_power_label():
    mk = lambda sc, f: (f"x:{sc}", dict(scenario=sc, noise="pooled", tau=1.8, sigma=1.4, seeds=200, fires_any=f,
                                       fires_any_ci95=[0, 1]))
    assert M.power_label(dict([mk("plus1.5_min3", 0.85), mk("null", 0.0)]))["label"] == "enabled"
    assert M.power_label(dict([mk("plus1.5_min3", 0.67), mk("null", 0.0)]))["label"] == \
        "underpowered at calibrated noise (power 0.67)"
    assert M.power_label(dict([mk("plus1.5_min3", 0.95), mk("null", 0.06)]))["label"].startswith("underpowered")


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
