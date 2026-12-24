"""src/effect_map.py: templates on the cached tokenizers, the scorer and the run loop on tiny RANDOM models on CPU, the
natural-bug funnel (macOS sandbox). No pretrained weights are loaded.
Run: nice -n 15 .venv/bin/python -B tests/test_effect_map.py"""
import contextlib, io, json, os, pathlib, sys, tempfile, time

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


def test_mistral24b_date_pin():
    """The template's default system prompt writes today's and yesterday's date (transformers' datetime.now): the pinned
    render is byte-identical under two faked todays; exactly one match without a system message, none with one."""
    import datetime as D
    import transformers.utils.chat_template_utils as C
    tok, spec = tokenizer("mistral24b"), M.MODELS["mistral24b"]
    q = [{"role": "user", "content": "Q1"}]
    sysq = [{"role": "system", "content": M.SYSTEM}] + q
    real_dt, real_strftime, got = C.datetime, time.strftime, {}
    for day in ((2031, 3, 1), (2040, 1, 1)):
        class Fake(D.datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(*day)
        C.datetime = Fake
        time.strftime = lambda fmt, *a: real_strftime(fmt, D.datetime(*day).timetuple())
        try:
            got[day] = (M._apply(tok, spec, q, gen=True), M.gen_prompt(tok, spec, q), M.gen_prompt(tok, spec, sysq),
                        M.assistant_join(tok, spec), M.answer_ids(tok, spec))
        finally:
            C.datetime, time.strftime = real_dt, real_strftime
    a, b = got.values()
    assert a[0] != b[0] and f"{D.date(*day)}" in b[0]                       # the fake reaches the template
    assert a[1:] == b[1:]
    assert "The current date is 2024-07-26." in a[1] and '"yesterday" is 2024-07-25' in a[1]
    assert "current date" not in a[2]
    with raises(AssertionError, match="date pin: 0 matches"):
        M._fix_date(spec, "no date here", q)
    with raises(AssertionError, match="date pin: 1 matches"):
        M._fix_date(spec, a[0], sysq)


def test_olmo_swap_recorded_and_contrasts_na():
    """OLMo-2 appends EOS to assistant turns: the swap is recorded, not asserted, and disclosed by check; every USER- or
    SYSTEM-based LD contrast is N/A, own - merged and own - filler stay."""
    assert not M.MODELS["olmo7b"]["swap"]
    with contextlib.redirect_stdout(io.StringIO()):
        res = M.check("olmo7b")
    assert not res["swap_asserted"] and not res["swap_check"]["user|own"]["one_token"]
    ops = res["swap_token_diff"]["pairs"]["user|own"]
    assert any("<|endoftext|>" in o["second"] for o in ops), ops
    na = {"own_minus_user", "own_minus_system", "merged_minus_user"}
    assert set(M.swap_na("olmo7b", res["swap_check"])) == na | {"user_minus_own"}
    ld = M.ld_read(ld_frame(1.0, 0.0, key="olmo7b"), "olmo7b", swap=res["swap_check"])["easy"]
    for n, p in ld["pairs"].items():
        assert (set(p) == {"na"}) == (n in na), n
    assert set(ld["adjusted"]["own_minus_user"]) == {"na"} and "common_mean_over_splits_twoway" in ld["adjusted"]["own_minus_merged"]
    per = {k: dict(compliance=dict(ok=True), cells={}) for k in M.BASE_KEYS}
    b = M.lenience_tally(per, {"olmo7b": {"easy": ld}})["easy"]["beside"]["olmo7b"]
    assert set(b["na"]) == {"own_minus_system"} and b["own_minus_system"]["ld"] is None
    assert b["own_minus_filler"]["ld"] and b["own_minus_merged"]["ld"] and b["ld_declared"]
    assert "adjusted_user_baseline" not in b


def test_na_follows_the_swap_record():
    """The rule is read from the swap record, not from a model list, for LD and AUC alike: gpt-oss (user / own not one
    token), mistral24b (own / system), records both ways, an asserted model (never) and a missing record (all N/A)."""
    rec = lambda **kw: {k.replace("_", "|"): dict(one_token=v, diff=None) for k, v in kw.items()}
    uo = {"own_minus_user", "merged_minus_user", "user_minus_own"}
    assert set(M.swap_na("gptoss", rec(user_own=False))) == uo == set(M.swap_na("gptoss_low", rec(user_own=False)))
    assert set(M.swap_na("mistral24b", rec(own_system=False))) == {"own_minus_system"}
    assert M.swap_na("gptoss", rec(user_own=True, user_system=False, own_system=True)) == {}
    assert M.swap_na("qwen4b", rec(user_own=False)) == {} and set(M.swap_na("olmo7b", None)) == set(M.SWAP_RELIES)
    one, two = rec(user_own=True), rec(user_own=False)
    assert M.merge_swaps(one, two) == M.merge_swaps(two, one) == two and M.merge_swaps(None, one) == one
    with contextlib.redirect_stdout(io.StringIO()):
        res = M.check("gptoss")
    assert not res["swap_asserted"] and set(M.swap_na("gptoss", res["swap_check"])) == uo
    df = ld_frame(1.0, 0.0, key="gptoss").query("arm != 'system'")
    ld = M.ld_read(df, "gptoss", swap=res["swap_check"])["easy"]
    assert {n for n, p in ld["pairs"].items() if p and "na" in p} == {"own_minus_user", "merged_minus_user"}
    assert ld["pairs"]["own_minus_system"] is None and ld["pairs"]["own_minus_merged"]["ld"]
    assert set(ld["adjusted"]["own_minus_user"]) == {"na"} and "n_tasks" in ld["adjusted"]["own_minus_merged"]
    meta = dict(model="gptoss", swap_check=res["swap_check"])
    c = M.analyze_model(df, meta)["cells"]["easy"]["contrasts"]
    assert set(c["user_minus_own"]) == {"na"} and c["own_minus_system"] is None and "est" in c["T"]
    # the AUC side of an own / system failure, and no record at all
    full = ld_frame(1.0, 0.0, key="olmo7b")
    c = M.analyze_model(full, dict(model="olmo7b", swap_check=rec(user_own=True, own_system=False)))["cells"]["easy"]["contrasts"]
    assert set(c["own_minus_system"]) == {"na"} and "est" in c["user_minus_own"]
    c = M.analyze_model(full, dict(model="olmo7b"))["cells"]["easy"]["contrasts"]
    assert set(c["own_minus_system"]) == set(c["user_minus_own"]) == {"na"} and "est" in c["T"]


def test_role_row_is_descriptive():
    """Advisor amendment: a planted role effect reaching the tally yields no 'role' verdict; the row carries its label and
    the anchors only."""
    frames = {k: ld_frame(-1.5, -1.0, key=k) for k in M.BASE_KEYS}
    per = {k: M.analyze_model(f, dict(model=k)) for k, f in frames.items()}
    d = M.decide(per, {})
    assert "role" not in d["rows"] and d["verdict"] != "role"
    row = d["role_row"]
    assert row["label"] == "not decidable for generalisation; reported for anchors" and not row["enters_verdict"]
    assert tuple(row["anchors"]) == M.LENIENCE_ANCHORS
    assert "est" in row["anchors"]["qwen8b"]["cells"]["easy"]["own_minus_system"]
    for k in M.BASE_KEYS:                                   # the system arm's value cannot move the verdict
        for c in per[k]["cells"].values():
            c["contrasts"]["own_minus_system"] = None
    assert M.decide(per, {})["verdict"] == d["verdict"]


def test_adjusted_term_baselines_and_g4_call_shape():
    """Every model: merged-arm baseline. Anchors also: the user-baseline term, equal to calling G4's run() exactly as its
    main() does (run(c, idx) and run(c, idx, "merged") on {user, own, merged}, idx from default_rng(0))."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import qr_g4_adjusted_interaction as Q
    df = ld_frame(1.0, 0.5, key="qwen8b")
    cubes = {a: M.cube(df, a, "easy")[0] for a in ("user", "own", "merged")}
    calls, orig = [], Q.run

    def spy(c, idx, ref="user"):
        calls.append((c, idx, ref))
        return orig(c, idx, ref)
    Q.run = spy
    try:
        adj = M.ld_read(df, "qwen8b")["easy"]["adjusted"]
    finally:
        Q.run = orig
    assert adj["baseline_arm"] == "merged"
    assert [r for _, _, r in calls] == ["ref", "ref", "user", "merged"]
    assert all(np.array_equal(c["user"], cubes["merged"]) for c, _, _ in calls[:2])             # merged baseline
    idx = np.random.default_rng(0).integers(40, size=(Q.B, 40))
    for c, i, _ in calls[2:]:
        assert set(c) == {"user", "own", "merged"} and all(np.array_equal(c[a], cubes[a]) for a in c)
        assert np.array_equal(i, idx)
    g4 = dict(own_minus_user=orig(cubes, idx), own_minus_merged=orig(cubes, idx, "merged"))
    for n, want in g4.items():
        assert adj["user_baseline"][n] == want, n
    other = M.ld_read(ld_frame(1.0, 0.5), "qwen4b")["easy"]["adjusted"]
    assert other["baseline_arm"] == "merged" and "user_baseline" not in other
    per = {k: dict(compliance=dict(ok=True), cells={}) for k in M.BASE_KEYS}
    b = M.lenience_tally(per, {"qwen8b": {"easy": M.ld_read(df, "qwen8b")["easy"]}})["easy"]["beside"]["qwen8b"]
    assert set(b["adjusted_user_baseline"]) == {"own_minus_user", "own_minus_merged"}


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
    assert adj["baseline_arm"] == "merged" and adj["own_minus_user"]["n_tasks"] == 40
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
    part = "gpuA100x4-interactive"
    old_env = {k: os.environ.pop(k, None) for k in ("SLURM_JOB_PARTITION", "PARTITION")}
    os.environ["SLURM_JOB_PARTITION"] = part
    gate = tmp / "gate" / f"pad_gate_{part}_qwen4b.json"
    M.run("qwen4b", str(tmp / "first"), n_tasks=1, loaded=(tok, mdl, info), pins_path=str(p), pad_gate=str(gate))
    g = json.load(open(gate))
    assert g["mixing_allowed"] and not g["pad_to_max"] and set(g["rows_check"]["max_abs_ld_by_size"]) == {"27", "36", "45"}
    meta = json.load(open(tmp / "first" / "effect_map_qwen4b.meta.json"))["pad_rule"]
    assert meta["pad_to"] is None and meta["gate"]["by"] == "qwen4b" and "mixing allowed, disclosed" in meta["why"]
    gate.write_text(json.dumps(dict(g, mixing_allowed=False, pad_to_max=True)))           # CUDA says: not allowed
    M.run("qwen4b", str(tmp / "second"), n_tasks=1, loaded=(tok, mdl, info), pins_path=str(p), pad_gate=str(gate))
    meta = json.load(open(tmp / "second" / "effect_map_qwen4b.meta.json"))["pad_rule"]
    assert meta["pad"] and meta["pad_to"] == 18 and "mixing not allowed" in meta["why"]
    assert M.write_gate(str(gate), dict(g, job_id="other"))["job_id"] == g["job_id"]        # first writer wins
    gate.write_text(json.dumps(dict(g, script_sha256="0" * 64)))
    with raises(AssertionError, match="another script version"):
        M.run("qwen4b", str(tmp / "third"), n_tasks=1, loaded=(tok, mdl, info), pins_path=str(p), pad_gate=str(gate))
    p.write_text(json.dumps(dict(json.load(open(M.PINS_PATH)), pad_to_max=True)))
    M.run("qwen4b", str(tmp / "fourth"), n_tasks=1, loaded=(tok, mdl, info), pins_path=str(p),
          pad_gate=str(tmp / f"never/pad_gate_{part}_qwen4b.json"))
    assert not (tmp / "never").exists()
    for k, v in old_env.items():
        os.environ.pop(k, None)
        if v is not None:
            os.environ[k] = v


def test_pad_gate_per_partition():
    """Two partitions write independent gates; a gate from another partition, another file name or an unknown partition is
    refused; hardware is recorded per run."""
    tmp = pathlib.Path(tempfile.mkdtemp())
    p = tmp / "pins.json"
    p.write_text(json.dumps(dict(json.load(open(M.PINS_PATH)), pad_to_max=False)))
    tok = tokenizer("qwen4b")
    mdl = tiny_qwen(len(tok))
    a100, a40 = "gpuA100x4-interactive", "gpuA40x4-interactive"
    old_env = {k: os.environ.pop(k, None) for k in ("SLURM_JOB_PARTITION", "PARTITION")}

    def go(out, gate, part):
        info = dict(device="cuda", gpu=[f"GPU of {part}"], partition=part, node="n1", n_gpu=1)
        return M.run("qwen4b", str(tmp / out), n_tasks=1, loaded=(tok, mdl, info), pins_path=str(p), pad_gate=str(gate))

    ga, gb = tmp / M.gate_name(a100, "qwen4b"), tmp / M.gate_name(a40, "qwen4b")
    try:
        os.environ["SLURM_JOB_PARTITION"] = a100
        go("a", ga, a100)
        first = ga.read_bytes()
        # the A100 gate says "not allowed": it binds the A100 only, the A40 run computes its own
        ga.write_text(json.dumps(dict(json.loads(first), mixing_allowed=False, pad_to_max=True)))
        os.environ["SLURM_JOB_PARTITION"] = a40
        go("b", gb, a40)
        assert json.load(open(gb))["partition"] == a40 and json.load(open(gb))["mixing_allowed"]
        assert json.load(open(ga))["partition"] == a100
        meta = json.load(open(tmp / "b" / "effect_map_qwen4b.meta.json"))
        assert meta["pad_rule"]["pad_to"] is None and meta["pad_rule"]["gate"]["partition"] == a40
        assert meta["hardware"] == dict(gpu=[f"GPU of {a40}"], partition=[a40], node=["n1"], device=["cuda"], n_gpu=[1],
                                        mixed_within_model=False)
        assert meta["attempts"][0]["gpu"] == [f"GPU of {a40}"] and meta["attempts"][0]["partition"] == a40
        with raises(SystemExit, match="the gate is pad_gate_gpuA40x4-interactive_qwen4b.json"):
            go("c", ga, a40)                                            # the other partition's file
        gb.write_bytes(first)                                           # ... or its content under this name
        with raises(AssertionError, match="another partition"):
            go("d", gb, a40)
        del os.environ["SLURM_JOB_PARTITION"]
        with raises(SystemExit, match="needs the partition"):
            go("e", gb, a40)
        os.environ["PARTITION"] = a100                                  # fallback when Slurm gives none
        assert M.job_partition() == a100
    finally:
        for k, v in old_env.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
    two = M.hardware([dict(blocks=1, gpu=["A"], partition="x"), dict(blocks=1, gpu=["B"], partition="y"),
                      dict(blocks=0, gpu=["C"], partition="z")])
    assert two["gpu"] == ["A", "B"] and two["mixed_within_model"]


def test_pad_gate_per_model():
    """Advisor 2026-12-23: one gate per (partition, model). Two models on one partition write independent gates, each over
    its own full size set (n_arms x 2..5); another model's gate is refused by file name and by content; an allowing gate
    that did not test one of the run's sizes is refused; gpt-oss needs none."""
    tmp = pathlib.Path(tempfile.mkdtemp())
    p = tmp / "pins.json"
    p.write_text(json.dumps(dict(json.load(open(M.PINS_PATH)), pad_to_max=False)))
    part = "gpuA40x4-interactive"
    old_env = {k: os.environ.pop(k, None) for k in ("SLURM_JOB_PARTITION", "PARTITION")}
    os.environ["SLURM_JOB_PARTITION"] = part
    loaded = {}
    for key in ("qwen8b", "mistral7b"):
        tok = tokenizer(key)
        if key == "qwen8b":
            mdl = tiny_qwen(len(tok))
        else:
            mdl = tiny(transformers.MistralForCausalLM, transformers.MistralConfig, vocab_size=len(tok), head_dim=8)
            mdl.generation_config.eos_token_id = 1
        loaded[key] = (tok, mdl, dict(device="cpu-test"))

    def go(out, gate, key):
        M.run(key, str(tmp / out), n_tasks=1, loaded=loaded[key], pins_path=str(p), pad_gate=str(gate))
        return json.load(open(tmp / out / f"effect_map_{key}.meta.json"))

    ga, gb = (tmp / M.gate_name(part, k) for k in ("qwen8b", "mistral7b"))
    try:
        meta_a = go("a", ga, "qwen8b")
        first = ga.read_bytes()
        # qwen8b's gate says "not allowed": it binds qwen8b only, mistral7b computes its own
        ga.write_text(json.dumps(dict(json.loads(first), mixing_allowed=False, pad_to_max=True)))
        meta_b = go("b", gb, "mistral7b")
        for gate, key, meta, sizes in ((ga, "qwen8b", meta_a, [18, 27, 36, 45]), (gb, "mistral7b", meta_b, [14, 21, 28, 35])):
            g = json.load(open(gate))
            assert g["model"] == key and g["partition"] == part
            tested = [g["rows_check"]["rows"]] + sorted(map(int, g["rows_check"]["max_abs_ld_by_size"]))
            assert tested == sizes == M.batch_sizes(len(meta["arms"])), (key, tested)
            assert set(meta["pad_rule"]["batch_sizes"]) <= set(tested) and meta["pad_rule"]["gate"]["by"] == key
        assert meta_b["pad_rule"]["pad_to"] is None and json.load(open(gb))["mixing_allowed"]
        with raises(SystemExit, match=f"the gate is pad_gate_{part}_mistral7b.json"):
            go("c", ga, "mistral7b")                                     # the other model's file
        gb.write_bytes(first)                                            # ... or its content under this name
        with raises(AssertionError, match="another model"):
            go("d", gb, "mistral7b")
        g = json.loads(first)                                            # an allowing gate with a hole in its sizes
        g["rows_check"] = dict(g["rows_check"], rows=45, max_abs_ld_by_size={})
        ga.write_text(json.dumps(g))
        with raises(AssertionError, match="not tested by the gate"):
            go("e", ga, "qwen8b")
        assert M.pad_rule("gptoss_low", None, path=str(p))[0]            # always padded: run() never opens a gate
    finally:
        for k, v in old_env.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def test_gate_reads_the_smallest_batch():
    """QR re-G3 2026-12-23: the gate's rows_check re-scores the run's first SMALLEST batch, so it covers every larger size
    the run has. Task 1 carries natural + correct_natural (36 rows), task 2 only correct + easy (18 rows); from task 1
    the check would test 45 rows only."""
    tmp = pathlib.Path(tempfile.mkdtemp())
    p = tmp / "pins.json"
    p.write_text(json.dumps(dict(json.load(open(M.PINS_PATH)), pad_to_max=False)))
    tok = tokenizer("qwen4b")
    mdl = tiny_qwen(len(tok))
    t0 = M.load_base()[0]
    code = t0["versions"]["correct"].rstrip()
    nat = tmp / "natural.json"
    nat.write_text(json.dumps(dict(model="qwen4b", revision=M.revision("qwen4b"), counts={}, temperature=0.7, top_p=1.0,
                                   tasks=[dict(id=t0["id"], T=t0["T"], natural=code + "\n# natural",
                                               correct_own=code + "\n# own", correct_ref=code)])))
    part = "gpuA100x4-interactive"
    gate = tmp / M.gate_name(part, "qwen4b")
    old_env = {k: os.environ.pop(k, None) for k in ("SLURM_JOB_PARTITION", "PARTITION")}
    os.environ["SLURM_JOB_PARTITION"] = part
    try:
        M.run("qwen4b", str(tmp / "run"), natural=str(nat), n_tasks=2, loaded=(tok, mdl, dict(device="cpu-test")),
              pins_path=str(p), pad_gate=str(gate))
    finally:
        for k, v in old_env.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
    meta = json.load(open(tmp / "run" / "effect_map_qwen4b.meta.json"))
    assert meta["pad_rule"]["batch_sizes"] == [18, 36] and meta["pad_rule"]["pad_to"] is None
    rc = json.load(open(gate))["rows_check"]
    assert rc["rows"] == 18 and set(rc["max_abs_ld_by_size"]) == {"27", "36", "45"}, rc


def test_sdt_criterion_shift_and_reading():
    """OPEN 21 / addendum 3 (pre-ruled): a pure criterion shift moves c, not d'; 'small everywhere' + lenience row -> the reading."""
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


def test_power_study_bound_to_this_code():
    """QR re-G3 2026-12-23: the lenience row's power study ran on THIS src/effect_map.py, with the synth on disk and the
    calibration it names. After any change to either script, rerun: scripts/test_effect_map_synth.py --seeds 5
    --lenience-seeds 200 --lenience-calibration results/synthetic/effect_map_lenience_calibration.json --lenience-out
    results/synthetic/effect_map_lenience_power_calibrated.json"""
    d = json.load(open(M.POWER_FILE))
    assert d["effect_map_sha256"] == L.sha_file(os.path.abspath(M.__file__)), "power study ran on another effect_map.py"
    assert d["script_sha256"] == L.sha_file(os.path.join(M.ROOT, "scripts", "test_effect_map_synth.py")), "other synth"
    assert d["calibration"]["sha256"] == L.sha_file(os.path.join(M.ROOT, d["calibration"]["file"]))
    assert M.power_state()["label"] == "enabled" and d["seeds"] == 200 and d["B"] == 2000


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


def test_role_row_beside_and_no_row_text():
    """qwen4b's own - system sits beside the anchors, outside the verdict; 'no_row' is named a descriptive outcome."""
    def model(d):
        con = dict(declared=d, khullar_sized=False)
        return dict(compliance=dict(ok=True), cells={"easy": dict(n_tasks=81, contrasts=dict(own_minus_system=con, R=con))})
    per = {k: model(True) for k in ("qwen4b", "qwen8b", "llama8b")}
    r = M.role_row(per)
    assert set(r["anchors"]) == {"qwen8b", "llama8b"} and set(r["beside"]) == {"qwen4b"} and not r["enters_verdict"]
    assert r["beside"]["qwen4b"]["note"] == "descriptive, not in the verdict"
    assert set(r["beside"]["qwen4b"]["cells"]["easy"]) == {"own_minus_system"}
    assert M.role_row({"qwen8b": model(True)})["beside"] == {}
    # R reaching with no scale / layout row -> no_row; changing qwen4b's own - system changes nothing in the verdict
    keys = ("qwen4b", "mistral7b", "olmo7b")
    base = {k: dict(compliance=dict(ok=True), cells={"subtle": dict(n_tasks=47, contrasts={
        c: dict(declared=c == "R", khullar_sized=False) for c in M.TALLY + ("own_minus_system",)})}) for k in keys}
    d = M.decide(base, {})
    assert d["verdict"] == "no_row" and d["triggers"].startswith("descriptive outcome"), (d["verdict"], d["triggers"])
    base["qwen4b"]["cells"]["subtle"]["contrasts"]["own_minus_system"] = dict(declared=True, khullar_sized=True)
    d2 = M.decide(base, {})
    assert (d2["verdict"], d2["rows"], d2["tally"]) == (d["verdict"], d["rows"], d["tally"])


def test_fit_check_arithmetic():
    """cloud/delta/effect_map_fit.py: KV bytes, the sliding-window cap, and the fit / tight rule."""
    import importlib.util
    from types import SimpleNamespace as NS
    path = os.path.join(M.ROOT, "cloud/delta/effect_map_fit.py")
    spec = importlib.util.spec_from_file_location("effect_map_fit", path)
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
    cfg = NS(num_attention_heads=4, num_key_value_heads=2, head_dim=8, hidden_size=32, num_hidden_layers=2)
    assert F.kv_bytes(cfg, rows=3, tokens=10) == 3 * (10 + 10) * 2 * 2 * 8 * 2
    cfg.layer_types, cfg.sliding_window = ["sliding_attention", "full_attention"], 4
    assert F.kv_bytes(cfg, rows=3, tokens=10) == 3 * (4 + 10) * 2 * 2 * 8 * 2
    G = F.GIB
    assert F.fit(39.5 * G, 24 * G, 6 * G)[:2] == (True, False)
    assert F.fit(39.5 * G, 24 * G, 11 * G)[:2] == (True, True)
    assert F.fit(39.5 * G, 24 * G, 13 * G)[0] is False and F.fit(24 * G, G, G)[0] is False



def test_mistral24b_reference_regex():
    """load_tokenizer(mistral24b) splits as the reference tokenizer does (ids from mistral_common 1.13.1); the other
    models load as before; a flag that transformers ignores is refused."""
    assert [k for k, v in M.MODELS.items() if v["regex_canary"]] == ["mistral24b"]
    tok = tokenizer("mistral24b")
    for text, want in (("n'th", [1110, 1039, 1411]), (" n'th", [1308, 1039, 1411]),
                       ("the k'th element", [3265, 1409, 1039, 1411, 3584])):
        assert M.encode(tok, text) == want, (text, M.encode(tok, text))
    real = transformers.AutoTokenizer.from_pretrained
    transformers.AutoTokenizer.from_pretrained = lambda *a, **kw: real(
        *a, **{k: v for k, v in kw.items() if k != "fix_mistral_regex"})
    try:
        with raises(AssertionError, "not in effect"):
            tokenizer("mistral24b")
    finally:
        transformers.AutoTokenizer.from_pretrained = real


def test_fit_counts_indexed_shards_only():
    """effect_map_fit.numel: the index's shards, each once; all *.safetensors only without an index; a named shard that
    is missing fails."""
    import importlib.util, struct
    spec = importlib.util.spec_from_file_location("effect_map_fit", os.path.join(M.ROOT, "cloud/delta/effect_map_fit.py"))
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
    d = pathlib.Path(tempfile.mkdtemp())

    def st(name, **shapes):
        head = json.dumps(dict(__metadata__={}, **{k: dict(shape=v) for k, v in shapes.items()})).encode()
        (d / name).write_bytes(struct.pack("<Q", len(head)) + head)

    st("model-1.safetensors", a=[2, 3], b=[5])
    st("model-2.safetensors", c=[7])
    st("consolidated.safetensors", z=[1000])
    assert F.numel(str(d)) == 18 + 1000           # no index: every safetensors file
    index = d / "model.safetensors.index.json"
    index.write_text(json.dumps(dict(weight_map=dict(a="model-1.safetensors", b="model-1.safetensors",
                                                    c="model-2.safetensors"))))
    assert F.numel(str(d)) == 18                  # index: its shards, each once, nothing else
    (d / "model-2.safetensors").unlink()
    with raises(FileNotFoundError):
        F.numel(str(d))


def test_snapshot_ignore_patterns():
    """effect_map_job.sh heredoc and effect_map_fit.py: the offline snapshot check skips only files no load reads. Run on
    the real huggingface_hub with a made-up cache holding the repo listing."""
    import ast, re
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import IncompleteSnapshotError

    def calls(src):
        return [n for n in ast.walk(ast.parse(src))
                if isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) == "snapshot_download"]

    job = open(os.path.join(M.ROOT, "cloud/delta/effect_map_job.sh")).read()
    fit = open(os.path.join(M.ROOT, "cloud/delta/effect_map_fit.py")).read()
    consts = {t.id: ast.literal_eval(n.value) for n in ast.parse(fit).body if isinstance(n, ast.Assign)
              for t in n.targets if getattr(t, "id", "") == "IGNORE"}
    got = []
    for src in (re.search(r"<<'PY'\n(.*?)\nPY\n", job, re.S).group(1), fit):
        (c,) = calls(src)
        kw = {k.arg: k.value for k in c.keywords}
        assert ast.literal_eval(kw["local_files_only"]) is True
        v = kw["ignore_patterns"]
        got.append(consts[v.id] if isinstance(v, ast.Name) else ast.literal_eval(v))
    assert got[0] == got[1], got

    needed = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "tokenizer.model",
              "special_tokens_map.json", "chat_template.jinja", "added_tokens.json", "vocab.json", "merges.txt",
              "model.safetensors.index.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
              "model.safetensors"]
    skipped = ["original/params.json", "metal/model.bin", "consolidated.safetensors", "README.md", ".gitattributes",
               "LICENSE", "USE_POLICY", "USAGE_POLICY"]
    rev, repo = "a" * 40, "org/made-up"
    cache = pathlib.Path(tempfile.mkdtemp())
    store = cache / "models--org--made-up"
    snap = store / "snapshots" / rev
    snap.mkdir(parents=True)
    (store / "trees").mkdir()
    (store / "trees" / f"{rev}.json").write_text(json.dumps(dict(format_version=1, files={
        f: dict(size=1, blob_id="0" * 40) for f in needed + skipped})))
    for f in needed:
        (snap / f).write_text("x")

    def check(**kw):
        return snapshot_download(repo, revision=rev, local_files_only=True, cache_dir=str(cache), **kw)

    with raises(IncompleteSnapshotError):          # the defect: the unfiltered check refuses this cache
        check()
    assert os.path.realpath(check(ignore_patterns=got[0])) == os.path.realpath(snap)
    for f in needed:                               # a missing file the load reads still refuses
        (snap / f).unlink()
        with raises(IncompleteSnapshotError):
            check(ignore_patterns=got[0])
        (snap / f).write_text("x")


def test_load_tokenizer_never_downloads():
    """Every load in load_tokenizer says local_files_only=True (offline mode hides a change of it from any behaviour test)."""
    import ast, inspect
    loads = [n for n in ast.walk(ast.parse(inspect.getsource(M.load_tokenizer))) if isinstance(n, ast.Call)
             and getattr(n.func, "attr", getattr(n.func, "id", "")) in ("from_pretrained", "hf_hub_download")]
    assert len(loads) == 3
    for n in loads:
        assert ast.literal_eval({k.arg: k.value for k in n.keywords}["local_files_only"]) is True, ast.unparse(n)


def test_answer_ids_every_key():
    """Two distinct ids per run key, each the first piece of its verdict word (never a channel or other added token)."""
    for k, spec in M.MODELS.items():
        try:
            tok = tokenizer(k)
        except OSError:
            assert k == "gemma12b", k                                   # gated; its tokenizer is not on the Mac
            print("  SKIP gemma12b: tokenizer not cached", flush=True)
            continue
        ids = M.answer_ids(tok, spec)
        for pair in ids.values():
            assert pair[0] != pair[1], (k, ids)
            for i, word in zip(pair, M.VERDICTS):
                piece = tok.decode([i]).strip()
                assert piece and word.startswith(piece) and i not in tok.added_tokens_decoder, (k, i, piece, word)
        if spec["family"] == "gpt-oss":
            assert ids["prompt"] == (13444, 1099), (k, ids)


def _runs(**scored_by):
    return {k: (None, m if isinstance(m, dict) else dict(script_sha256=m)) for k, m in scored_by.items()}


def test_script_versions_declared_set():
    """analyze accepts this file, and 3deb685b for Qwen3-4B only."""
    me, old = L.sha_file(M.__file__), M.OLD_SCRIPT_SHA
    assert old.startswith("3deb685b") and M.OLD_SCRIPT_MODELS == ("qwen4b",)
    assert set(M.CHANGED_MODELS) == {"mistral24b", "gptoss_low", "gptoss_high"}
    got = M.check_script_versions("/nonexistent", _runs(qwen8b=me, mistral24b=me))
    assert got["compared_with_old"] == [] and got["this_script"] == me
    for bad in (dict(llama8b=old), dict(mistral24b=old), dict(qwen4b="0" * 64), dict(qwen4b=None),
                dict(qwen4b=old, qwen8b="0" * 64)):
        with raises(AssertionError, "different versions"):
            M.check_script_versions("/nonexistent", _runs(**bad))


def test_old_script_guard():
    """With a 3deb685b run: passes now on the real Qwen3-4B meta and items; a mistral24b-only difference passes; a planted
    difference in another model's prompts, ids, registry or code aborts."""
    me, old = L.sha_file(M.__file__), M.OLD_SCRIPT_SHA
    root = os.path.join(M.ROOT, "results", "cloud", "effect_map")
    real = json.load(open(os.path.join(root, "qwen4b", "effect_map_qwen4b.meta.json")))
    assert real["script_sha256"] == old and real["natural"]
    runs = _runs(qwen4b=real, mistral7b=me, gptoss=me, mistral24b=me, gptoss_low=me, gptoss_high=me)
    got = M.check_script_versions(root, runs)
    assert got["compared_with_old"] == ["gptoss", "mistral7b", "qwen4b"], got
    assert got["not_compared"] == ["gptoss_high", "gptoss_low", "mistral24b"], got
    old_mod = M.load_old_script()[0]
    for k in ("gptoss_low", "gptoss_high"):                     # why they are exempt: the old script cannot build them
        with raises(AssertionError, "share the first token"):
            M.prompt_record(old_mod.__dict__, k, None)
    mod, source = M.load_old_script()
    a, b = M.prompt_record(mod.__dict__, "mistral24b", None), M.prompt_record(vars(M), "mistral24b", None)
    assert a != b and a["rows"] == b["rows"] and a["answer_ids"] == b["answer_ids"]      # it differs, in gen only
    assert sum(x != y for x, y in zip(a["strings_and_ids"], b["strings_and_ids"])) == 5

    two = _runs(qwen4b=real, mistral7b=me)

    @contextlib.contextmanager
    def planted(name, value):
        keep = getattr(M, name)
        setattr(M, name, value)
        try:
            yield
        finally:
            setattr(M, name, keep)

    def load(key, rev, template_sha=None, _real=M.load_tokenizer):
        tok = _real(key, rev, template_sha)
        if key == "mistral7b":
            enc = tok.encode
            tok.encode = lambda s, **kw: enc(s, **kw) + [0] * (len(s) > 500)         # long prompts only
        return tok

    def swapped(tok, spec, _real=M.answer_ids):
        got = _real(tok, spec)
        return dict(got, prompt=got["prompt"][::-1]) if spec["family"] == "mistral" else got
    with planted("answer_ids", swapped), raises(AssertionError, "differ between"):
        M.check_script_versions(root, two)
    with planted("FILLER", "Noted!"), raises(AssertionError, "differ between"):
        M.check_script_versions(root, two)
    with planted("load_tokenizer", load), raises(AssertionError, "differ between"):
        M.check_script_versions(root, two)
    with planted("MODELS", dict(M.MODELS, llama8b=dict(M.MODELS["llama8b"], gen_max_new=255))):
        with raises(AssertionError, "registry differs"):
            M.check_script_versions(root, two)
    src = open(M.__file__).read()
    same = M.code_outside_the_change(source)
    assert M.code_outside_the_change(src) == same
    for a_, b_ in (("TOP_P = 1.0", "TOP_P = 0.9"), ("def encode(tok, s):\n", "def encode(tok, s):\n    s = s.strip()\n"),
                   ("\ndef main(argv=None):", "\nMODELS_EXTRA = 1\n\n\ndef main(argv=None):")):
        assert src.count(a_) == 1 and M.code_outside_the_change(src.replace(a_, b_)) != same, a_
    with planted("code_outside_the_change", lambda s, _r=M.code_outside_the_change: _r(s) + [s == source]):
        with raises(AssertionError, "outside"):
            M.check_script_versions(root, two)
    with planted("OLD_SCRIPT_BLOB", "0" * 40), raises(AssertionError, "cannot read"):
        M.check_script_versions(root, two)
    import subprocess
    other = subprocess.run(["git", "rev-parse", "HEAD:collusion-neurons/src/b8p0_lib.py"], cwd=M.ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()
    with planted("OLD_SCRIPT_BLOB", other), raises(AssertionError, "cannot read"):      # a readable, wrong file
        M.check_script_versions(root, two)
    with raises(AssertionError, "not found"):
        M.check_script_versions(root, _runs(qwen4b=dict(real, natural=dict(real["natural"], file_sha256="0" * 64))))


def test_analyze_calls_the_version_guard():
    """analyze() on files: a run of another script version is refused; the record of the check is written."""
    sys.path.insert(0, os.path.join(M.ROOT, "scripts"))
    import test_effect_map_synth as S
    tmp = tempfile.mkdtemp()
    csv = os.path.join(tmp, "qwen8b", "effect_map_qwen8b.csv")
    M.write_csv(csv, S.simulate("qwen8b", np.random.default_rng(0), {}))
    meta = dict(model="qwen8b", csv_sha256=L.sha_file(csv), tasks_limit=None, arms_na={})
    M.write_json(csv[:-4] + ".meta.json", dict(meta, script_sha256=M.OLD_SCRIPT_SHA))
    with raises(AssertionError, "different versions"):
        M.analyze(tmp, os.path.join(tmp, "a.json"))
    M.write_json(csv[:-4] + ".meta.json", dict(meta, script_sha256=L.sha_file(M.__file__)))
    res = M.analyze(tmp, os.path.join(tmp, "a.json"))
    assert res["script_versions"]["scored_by"] == dict(qwen8b=L.sha_file(M.__file__))


def test_analyze_surfaces_hardware():
    """analyze(): models.<key>.hardware from each run's attempts, with the advisor's quoted note; mixed across models."""
    sys.path.insert(0, os.path.join(M.ROOT, "scripts"))
    import test_effect_map_synth as S
    tmp = tempfile.mkdtemp()
    rng = np.random.default_rng(0)
    for k in M.BASE_KEYS:
        csv = os.path.join(tmp, k, f"effect_map_{k}.csv")
        M.write_csv(csv, S.simulate(k, rng, {}))
        part = "gpuA40x4-interactive" if k == "gemma12b" else "gpuA100x4-interactive"
        M.write_json(csv[:-4] + ".meta.json", dict(model=k, csv_sha256=L.sha_file(csv), tasks_limit=None, arms_na={},
                     script_sha256=L.sha_file(M.__file__),
                     attempts=[dict(blocks=1, gpu=[part[:7]], partition=part, node="n", device="cuda", n_gpu=1)]))
    res = M.analyze(tmp, os.path.join(tmp, "analysis.json"))
    assert res["models"]["gemma12b"]["hardware"]["partition"] == ["gpuA40x4-interactive"]
    assert res["models"]["qwen8b"]["hardware"]["gpu"] == ["gpuA100"]
    assert not any(m["hardware"]["mixed_within_model"] for m in res["models"].values())
    assert '"contrasts are within-model, so mixed hardware across models doesn\'t bias the tally"' in res["hardware_note"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
    print("ALL PASS")
