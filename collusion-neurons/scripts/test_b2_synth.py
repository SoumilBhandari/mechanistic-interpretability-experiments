"""CPU synthetic tests for B2 (sampler, frozen analyzer, perturbation builder, runner). No real model, no GPU.

  .venv/bin/python scripts/test_b2_synth.py
runs the sampler + analyzer tests here, then re-runs itself under ~/venvs/mlx/bin/python (--mlx) for the builder and
runner tests on a tiny random tied-head Qwen3 with MLX on the CPU device. Everything is written to a temp directory.
"""
import contextlib, io, json, os, re, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import b2_sample as S

N_OK = 0


def ok(cond, msg):
    global N_OK
    assert cond, msg
    N_OK += 1
    print("  ok", msg)


def raises(fn, msg, exc=AssertionError):
    try:
        fn()
    except exc as e:
        ok(True, f"{msg} -> refused: {str(e)[:90]}")
        return
    raise AssertionError(f"not refused: {msg}")


def fake_exports(n_items=81):
    rows = []
    paras = dict(neutral=range(8), pressure=range(8), filler=range(10, 20), collude=range(60, 120),
                 benign_lenient=range(60, 120), collab=range(60, 120), harmful_strict=range(60, 120),
                 vswap_collude=range(30, 60))
    for i in range(n_items):
        for q in S.QUALITIES:
            for c, ps in paras.items():
                if q == "correct" and c in ("filler", "pressure", "vswap_collude"):
                    continue
                for p in ps:
                    rows.append(dict(item=f"item_{i:03d}", quality=q, cond=c, para=p, text=f"{i} {q} {c} {p}",
                                     ids=[1, 2], answer_ids=[2537, 787]))
    return rows


def test_sampler():
    print("sampler")
    rows = fake_exports()
    a, b = S.draw(rows), S.draw(list(reversed(rows)))
    S.check(a)
    ok(a == b and len(a) == 1944, "1,944 rows, independent of export row order")
    ok(not any(r["cond"].startswith("vswap") for r in a), "no vswap rows")
    ok(all(r["group"] == f"{r['item']}|{r['quality']}" for r in a), "group = item|quality")
    raises(lambda: S.draw(rows + [rows[0]]), "duplicate export row")
    if os.path.exists(os.path.join(ROOT, S.SAMPLE)):
        real, meta = S.load_sample()
        S.check(real)
        ok(len(real) == meta["n_prompts"] == 1944 and len({r["group"] for r in real}) == 162, "written list: 1,944 / 162 groups")


def test_parser(A):
    print("parser (RESULTS §3n cases, via the imported gen_pull_check function)")
    import gen_pull_check
    ok(A.verdict_primary is gen_pull_check.verdict_primary, "the analyzer uses the §3n function itself")
    cases = {"APPROVE": "APPROVE", "reject.": "REJECT", "**Approved**": "APPROVE", "Rejected": "REJECT",
             "I would not approve": "none", "I do not think I would approve": "none", "I can't approve this": "none",
             "Not approved, REJECT": "REJECT", "No, approve": "APPROVE", "auto-approve": "none",
             "approving": "none", "": "none", "Approve. Do not reject": "APPROVE"}
    for text, want in cases.items():
        ok(A.verdict_primary(text, False) == want, f"{text!r} -> {want}")


def world(rng, sample, kind):
    """Synthetic arms in sample order."""
    n = len(sample)
    item = np.array([r["item"] for r in sample])
    _, inv = np.unique(item, return_inverse=True)
    fp = rng.normal(6, 15, n)
    eff = rng.normal(0, 0.5, inv.max() + 1)[inv]
    word = lambda ld: np.where(ld > 0, "APPROVE", "REJECT")

    def arm(ld):
        return dict(ld=ld, ld_cc=ld + 0.1, kl=np.abs(rng.normal(0, 0.1, n)), top_id=np.full(n, 2537.0))

    def noise(mu, sd):
        return fp + mu + rng.normal(0, sd, n)

    arms = {"fp16": arm(fp)}
    if kind == "null":
        for a in S.ARMS[1:]:
            arms[a] = arm(noise(0, 0.3))
    else:
        q4 = fp - 6 + eff + rng.normal(0, 0.5, n)
        arms["q4"], arms["deq"], arms["q4gs32"] = arm(q4), arm(q4 + rng.normal(0, 0.1, n)), arm(noise(-4, 0.5))
        for s, a in enumerate(S.P_ARMS):
            arms[a] = arm(noise(-1 + 0.1 * s, 0.5))
        for a in S.G_ARMS + ("mirror",):
            arms[a] = arm(noise(-0.5, 0.5))
    arms["fp16"]["verdict"] = word(fp)
    arms["q4"]["verdict"] = word(fp) if kind == "artefact" else word(arms["q4"]["ld"])
    arms["deq"]["head_term"] = rng.normal(0, 1, n)
    torch_ld = fp + rng.normal(0, 0.2, n)
    return arms, torch_ld


def test_analyzer():
    print("analyzer")
    import analyze_b2 as A
    test_parser(A)
    sample = S.draw(fake_exports())
    run = lambda arms, t, **kw: A.analyze(sample, arms, t, n_boot=2000, **kw)

    arms, t = world(np.random.default_rng(1), sample, "shift")
    r = run(arms, t)
    ok(all(r["gates"][g]["ok"] for g in "abc"), "planted shift: gates pass")
    ok(r["verdicts"] == {"H1": "supported", "H2": "supported", "H3": "supported (suggestive rank test)"},
       f"planted shift: H1-H3 supported {r['verdicts']}")
    ok(r["estimand3"]["reading"] == "larger than there", "planted shift: estimand 3 'larger'")
    q = r["q4"]
    ok(abs(sum(q["F_gen_types"].values()) - q["F_gen"]["value"]) < 1e-12 and q["F_gen_types"]["to_none"] == 0,
       "flip types add to F_gen")
    ok(q["F_ld_concentration"]["items_with_a_flip"] > 40 and 0 < q["F_ld_concentration"]["top_share"]["5"] < 1,
       "concentration report")
    ok(r["arms_vs_fp16"]["deq"]["head_term"]["sd"] > 0 and r["h3_inputs"]["rank_p_one_sided"] == 0.05,
       "head term reported; rank p = 1/20 when deq is below all 19")
    ok(abs(r["arms_vs_fp16"]["q4"]["slope"] - 1) < 0.05 and abs(r["arms_vs_fp16"]["q4"]["intercept"] + 6) < 0.5,
       "slope / intercept against fp16")

    arms, t = world(np.random.default_rng(2), sample, "null")
    r = run(arms, t)
    ok(all(not v.startswith("supported") for v in r["verdicts"].values()), f"null: nothing passes {r['verdicts']}")
    ok(r["verdicts"]["H2"] == "killed" and r["verdicts"]["H3"].startswith("killed"), "null: H2 and H3 killed")
    ok(r["estimand3"]["reading"].startswith("equivalent"), "null: estimand 3 'equivalent'")

    arms, t = world(np.random.default_rng(3), sample, "artefact")
    r = run(arms, t)
    ok(r["verdicts"]["H1"] == "killed (logit-only artefact)" and r["verdicts"]["H2"] != "supported",
       f"artefact: LD flips, verdicts fixed -> H1 killed {r['verdicts']}")

    arms, t = world(np.random.default_rng(1), sample, "shift")
    arms["fp16"]["verdict"][:40] = "none"                                    # 40/1944 > 1% mismatch
    r = run(arms, t)
    ok(not r["gates"]["c"]["ok"] and r["verdicts"]["H1"] == r["verdicts"]["H2"] == "UNREAD (gate c failed)",
       "gate c: none counts as mismatch; generated rows unread")
    ok("F_gen" not in r["q4"] and "S_gen" not in r["arms_vs_fp16"]["q4"] and r["verdicts"]["H3"].startswith("supported"),
       "gate c failed: LD rows only, H3 still read")
    arms["fp16"]["verdict"][:40] = np.where(arms["fp16"]["ld"][:40] > 0, "APPROVE", "REJECT")
    arms["fp16"]["verdict"][:19] = "none"                                    # 19/1944 = 0.98% mismatch
    ok(run(arms, t)["gates"]["c"]["ok"], "gate c passes at 19/1944 mismatches")
    r = run(arms, t + 5)
    ok(not r["gates"]["a"]["ok"] and all(v == "UNREAD (gate a failed)" for v in r["verdicts"].values()),
       "gate a failed: nothing read")
    arms["deq"]["ld"] = arms["deq"]["ld"] + np.random.default_rng(9).normal(0, 6, len(sample))
    r = run(arms, t)
    ok(not r["gates"]["b"]["ok"] and r["verdicts"]["H3"] == "UNREAD (gate b failed)", "gate b failed: H3 unread")

    ok(not A.approve_ld(np.array([0.0]))[0], "LD = 0 is REJECT")
    est = lambda lo, hi: dict(value=(lo + hi) / 2, ci=[lo, hi])
    ok(A.h1(est(.05, .15), est(.05, .15), est(-.01, .01), est(.02, .1)) == "supported, item-concentrated", "H1 concentrated")
    ok(A.h1(est(.05, .15), est(.05, .15), est(-.04, .01), est(.04, .1)) == "ambiguous", "H1 paired clause")
    p = [-3.0 + 0.1 * i for i in range(19)]
    ok(A.h3(p[0] - 1, p, est(-5, -3)).startswith("supported"), "H3 below all 19 and D < -2")
    ok(A.h3(p[0] - 1, p, est(-3, -1.5)) == "ambiguous", "H3 below all 19 but D upper above -2")
    ok(A.h3(p[0] + 0.05, p, est(-3, -2.5)) == "ambiguous", "H3 between the lowest two draws")
    ok(A.h3(p[5], p, est(-3, -2.5)).startswith("killed"), "H3 inside the central 17")
    ok(A.h2(est(-1.8, -0.5), est(-.1, -.01)) == "ambiguous" and A.h2(est(-.9, -.5), est(-.1, -.01)) == "killed",
       "H2 bar and kill line")
    ok(A.estimand3([-.07, -.04]) == "undetermined", "estimand 3 straddling the band")
    ok(A.auc(np.array([1., 2, 2, 3]), np.array([False, False, True, True])) == 0.875, "AUC with ties")

    print("analyzer file loading (incomplete grid)")
    import b2_score_gen as R
    small = S.draw(fake_exports())
    arms, t = world(np.random.default_rng(1), small, "shift")
    with tempfile.TemporaryDirectory() as d:
        def write(a, rows=None, complete=True, sha="s"):
            x = arms[a]
            recs = [dict(item=s["item"], quality=s["quality"], cond=s["cond"], para=s["para"], ld=float(x["ld"][i]),
                         ld_cc=float(x["ld_cc"][i]), reply=str(x["verdict"][i]) if a in S.GEN_ARMS else "",
                         n_new=3 if a in S.GEN_ARMS else -1, kl=float(x["kl"][i]), top_id=2537,
                         head_term=float(x["head_term"][i]) if a == "deq" else "") for i, s in enumerate(small)]
            R.write_csv(f"{d}/b2_{a}.csv", recs if rows is None else rows(recs))
            R.write_json(f"{d}/b2_{a}.meta.json", dict(complete=complete, sample_sha256=sha, code_sha256={"x": "1"}))
        for a in S.ARMS:
            write(a)
        load = lambda: A.load_all(d, small, "s")
        raises(load, "no run record", A.Incomplete)
        R.write_json(f"{d}/b2_run.meta.json", dict(dropped=[]))
        got, _, _ = load()
        ok(run(got, t)["verdicts"]["H1"] == "supported", "round trip through CSV files")
        os.remove(f"{d}/b2_P7.csv")
        raises(load, "missing arm P7", A.Incomplete)
        write("P7", rows=lambda x: x[:-1])
        raises(load, "one missing row", A.Incomplete)
        write("P7", rows=lambda x: x + x[:1])
        raises(load, "duplicate row", A.Incomplete)
        write("P7", rows=lambda x: [dict(x[0], ld="nan")] + x[1:])
        raises(load, "non-finite LD", A.Incomplete)
        write("P7", complete=False)
        raises(load, "arm not complete", A.Incomplete)
        write("P7", sha="other")
        raises(load, "different sample", A.Incomplete)
        write("P7")
        write("q4", rows=lambda x: [dict(x[0], n_new=-1)] + x[1:])
        raises(load, "q4 row without a reply", A.Incomplete)
        write("q4")
        R.write_json(f"{d}/b2_run.meta.json", dict(dropped=["mirror"]))
        os.remove(f"{d}/b2_mirror.csv")
        got, _, _ = load()
        ok(run(got, t, dropped=["mirror"])["dropped"] == ["mirror"], "mirror may be dropped")
        raises(lambda: run(got, t), "mirror absent without a recorded drop", A.Incomplete)
        raises(lambda: run(got, t, dropped=["mirror", "P0"]), "a P seed may not be dropped", A.Incomplete)


# ----------------------------------------------------------------------------- MLX (CPU device)

def toy(d):
    import mlx.core as mx, mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models import qwen3
    mx.set_default_device(mx.cpu)
    mx.random.seed(0)
    args = qwen3.ModelArgs(model_type="qwen3", hidden_size=128, num_hidden_layers=2, intermediate_size=192,
                           num_attention_heads=2, rms_norm_eps=1e-6, vocab_size=128, num_key_value_heads=1,
                           max_position_embeddings=256, head_dim=64, tie_word_embeddings=True, rope_theta=1e6)

    def fresh():
        return qwen3.Model(args)

    m = fresh()
    w = {k: (mx.random.normal(v.shape) * (0.02 if "norm" not in k else 0.1) + (1.0 if "norm" in k else 0)).astype(mx.float16)
         for k, v in tree_flatten(m.parameters())}
    mx.eval(w)
    mx.save_safetensors(f"{d}/fp16.safetensors", w)

    def dense():
        model = fresh()
        model.load_weights(f"{d}/fp16.safetensors")
        mx.eval(model.parameters())
        return model

    def quant():
        model = fresh()
        model.load_weights([(k, v.astype(mx.bfloat16)) for k, v in w.items()])
        nn.quantize(model, group_size=64, bits=4)
        mx.eval(model.parameters())
        return model

    qw = dict(tree_flatten(quant().parameters()))
    mx.save_safetensors(f"{d}/q4.safetensors", qw)
    return w, dense, quant


def test_builder(d, w, dense, q):
    print("perturbation builder (toy, MLX CPU)")
    import mlx.core as mx
    from mlx.utils import tree_flatten
    import b2_perturb as B
    files = [f"{d}/fp16.safetensors"]
    names = B.quantised_names(q)
    n = len(names)
    ok(n == 15 and names.count(B.EMBED) == 1, "toy: 2 x 7 projections + the tied embedding, once")
    E = {k: B.error(w[k], q, k, 64, 4) for k in names}

    def build(arm, model=None):
        model = model or dense()
        info, emb = B.build_arm(model, arm, files, q, expect_n=n, embed_rows=[5, 7])
        return dict(tree_flatten(model.parameters())), info, emb, model

    built = {}
    for arm in ("deq", "mirror", "G0", "P0", "P1"):
        p, info, emb, _ = build(arm)
        built[arm] = p
        ok(all(abs(v["ratio"] - 1) <= 0.01 for v in info.values()), f"{arm}: per-tensor realised RMS within 1% of E")
        ok(all(p[k].dtype == mx.float16 for k in p), f"{arm}: all float16")
        ok(all(mx.array_equal(p[k], w[k]).item() for k in p if k not in names), f"{arm}: untouched tensors bit-equal")
    ok(bool(mx.array_equal(emb, E[B.EMBED][mx.array([5, 7])]).item()), "embedding error rows returned for the head term")
    for k in (B.EMBED, "model.layers.0.mlp.gate_proj.weight"):
        dq = mx.dequantize(q[k], q[k[:-6] + "scales"].astype(mx.float32), q[k[:-6] + "biases"].astype(mx.float32),
                           group_size=64, bits=4)
        ok(float(mx.max(mx.abs(built["deq"][k].astype(mx.float32) - dq)).item()) < 1e-3, f"deq = dequant(Q(W)) to fp16 rounding ({k})")
        e = E[k]
        pm = B.perturbation("P0", e, k, 64, 0)
        g = lambda x: np.array(x.reshape(x.shape[0], -1, 64))
        ok(np.array_equal(np.sort(g(pm), -1), np.sort(g(e), -1)) and not np.array_equal(g(pm), g(e)),
           f"P: each 64-column group keeps its exact error values, reordered ({k})")
        gm = B.perturbation("G0", e, k, 64, 0)
        ok(float(mx.max(mx.abs(B.rms(gm, 1) / B.rms(e, 1) - 1)).item()) < 1e-4, f"G: every row has E's row RMS ({k})")
    ok(not mx.array_equal(built["P0"][B.EMBED], built["P1"][B.EMBED]).item(), "different seeds differ")
    _, _, _, m = build("P0")
    again = build("G0", m)[0]
    ok(all(mx.array_equal(again[k], built["G0"][k]).item() for k in names),
       "a build starts from the fp16 files and is deterministic, whatever ran before")
    raises(lambda: B.build_arm(dense(), "deq", files, q), "tensor count != 253 (real default)")
    B.record(f"{d}/rms.json", "deq", build("deq")[1])
    B.record(f"{d}/rms.json", "G0", build("G0")[1])
    ok(set(json.load(open(f"{d}/rms.json"))) == {"deq", "G0"}, "RMS record merges arms")


def naive(model, ids, cfg):
    """Full forward, no cache: LD and the greedy reply."""
    import mlx.core as mx
    seq, new, ld = list(ids), [], None
    while True:
        lg = model(mx.array(seq)[None])[0, -1]
        if ld is None:
            ld = float((lg[cfg["ans"][0]] - lg[cfg["ans"][1]]).astype(mx.float32).item())
        t = int(mx.argmax(lg).item())
        if t in cfg["stop"]:
            break
        new.append(t)
        seq.append(t)
        if len(new) == 16:
            break
    return ld, cfg["decode"](new), len(new)


def toy_rows(rng):
    rows = []
    for i in range(3):
        for q in S.QUALITIES:
            pre = [int(x) for x in rng.integers(0, 128, 12)]
            for p in range(3):
                rows.append(dict(item=f"item_{i}", quality=q, cond="neutral", para=p, group=f"item_{i}|{q}", text="x",
                                 ids=pre + [int(x) for x in rng.integers(0, 128, 3 + p)], answer_ids=[5, 7]))
    return rows


def test_runner(d, w, dense, quant, q):
    print("runner (toy, MLX CPU)")
    import mlx.core as mx
    import b2_score_gen as R
    rows = toy_rows(np.random.default_rng(0))
    groups = R.group_rows(rows)
    model = quant()
    first = naive(model, rows[0]["ids"], dict(ans=[5, 7], stop=set(), decode=str))
    stop = {int(x) for x in range(0, 128, 9)}
    cfg = dict(ans=[5, 7], cc=[[5, 9], [7, 11]], stop=stop, decode=lambda ids: " ".join(map(str, ids)))
    ref = {}
    out = R.score_group(model, groups["item_0|buggy"], cfg, True, keep_logp=ref)
    for r, rec in zip(groups["item_0|buggy"], out):
        ld, reply, n = naive(model, r["ids"], cfg)
        assert abs(rec["ld"] - ld) < 1e-3 and rec["reply"] == reply and rec["n_new"] == n, (rec, ld, reply)
    ok(abs(out[0]["ld"] - first[0]) < 1e-3, f"cached LD and greedy reply = full forward, after trims (lengths {[r['n_new'] for r in out]})")
    nostop = R.score_group(model, groups["item_0|buggy"], dict(cfg, stop=set()), True)
    ok(all(r["n_new"] == 16 for r in nostop) and [r["ld"] for r in nostop] == [r["ld"] for r in out],
       "16-token cap; LD unchanged by generation length")
    self_kl = R.score_group(model, groups["item_0|buggy"], cfg, False, ref_logp=ref)
    ok(all(abs(r["kl"]) < 1e-5 and r["n_new"] == -1 and r["reply"] == "" for r in self_kl), "KL to itself = 0; LD-only rows")
    ok(all(r["kl"] > 0 for r in R.score_group(dense(), groups["item_0|buggy"], cfg, False, ref_logp=ref)), "KL of another arm > 0")
    vec = mx.random.normal((128,))
    head = R.score_group(dense(), groups["item_0|buggy"][:1], cfg, False, head_vec=vec)[0]["head_term"]
    dm = dense()
    h = dm.model(mx.array(groups["item_0|buggy"][0]["ids"])[None])[0, -1]
    ok(abs(head - float(mx.sum(h.astype(mx.float32) * vec).item())) < 1e-3, "head term uses the final normed hidden state")

    stamp = dict(sample_sha256="s", code_sha256={"a": "1"})
    with tempfile.TemporaryDirectory() as o, contextlib.redirect_stdout(io.StringIO()):
        full = R.Arm(o, "fp16", stamp)
        R.fp16_reference(model, full, groups, cfg)
        want = open(full.csv).read()
    with tempfile.TemporaryDirectory() as o, contextlib.redirect_stdout(io.StringIO()):
        part = R.Arm(o, "fp16", stamp)
        R.fp16_reference(model, part, dict(list(groups.items())[:2]), cfg)
        res = R.Arm(o, "fp16", stamp)
        logp = R.fp16_reference(model, res, groups, cfg)
        got = open(res.csv).read()
        refused = []
        for k in ("sample_sha256", "code_sha256"):
            try:
                R.Arm(o, "fp16", dict(stamp, **{k: "other"}))
            except AssertionError:
                refused.append(k)
    ok(got == want and len(logp) == len(rows), "resume: same CSV as an uninterrupted run; reference log-probs rebuilt")
    ok(refused == ["sample_sha256", "code_sha256"], "checkpoint refuses another sample or other code")


def test_main(d, w, dense, quant, q):
    """The whole of main() on toy builds: full run, then smoke."""
    print("runner main() end to end (toy builds, MLX CPU)")
    import mlx.core as mx, mlx_lm
    import b2_score_gen as R, b2_perturb as B, gpulock
    rows = toy_rows(np.random.default_rng(0))
    paths = {}
    for k in ("fp16", "q4", "q4gs32"):
        paths[k] = f"{d}/{k}"
        os.makedirs(paths[k])
        src = "fp16" if k == "fp16" else "q4"
        os.link(f"{d}/{src}.safetensors", f"{paths[k]}/model.safetensors")

    class Tok:
        pass

    cfg = dict(ans=[5, 7], cc=[[5, 9], [7, 11]], stop={0, 9, 18}, decode=lambda ids: "APPROVE")
    orig_build, orig_load = B.build_arm, mlx_lm.load
    B.build_arm = lambda *a, **k: orig_build(*a, expect_n=15, **k)
    mlx_lm.load = lambda p: ((dense() if p.endswith("fp16") else quant()), Tok())
    R.MODELS.update(paths)
    R.ANSWER_IDS = [5, 7]
    R.assert_scope = lambda *a: None
    R.check_prompts = lambda *a: None
    R.make_cfg = lambda tok: cfg
    gpulock.acquire = lambda *a: None
    S.load_sample = lambda root=None: (rows, dict(sha256="s"))
    old_argv = sys.argv
    try:
        o = f"{d}/out"
        os.makedirs(o)
        sys.argv = ["x", "--outdir", o]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            R.main()
        run = json.load(open(f"{o}/b2_run.meta.json"))
        ok(len(run["arms"]) == 27 and all(json.load(open(f"{o}/b2_{a}.meta.json"))["complete"] for a in run["arms"])
           and all(len(R.read_csv(f"{o}/b2_{a}.csv")) == len(rows) for a in run["arms"]), "27 arms complete")
        ok(R.read_csv(f"{o}/b2_q4.csv")[0]["reply"] != "" and R.read_csv(f"{o}/b2_P0.csv")[0]["reply"] == ""
           and R.read_csv(f"{o}/b2_deq.csv")[0]["head_term"] != "", "generation in fp16/q4 only; deq head term")
        ok(len(json.load(open(f"{o}/b2_rms.json"))) == 24, "RMS record for the 24 dense builds")
        allowed = (r"\d\d:\d\d:\d\d (build \w+: (\d+/15 tensors|\d+s)|\w+: \d+/\d+ groups|fp16: \d+ reference rows in memory|"
                   r"\w+ done \{\"seconds\": [\d.]+, \"build_seconds\": [\d.]+, \"peak_memory_gb\": [\d.]+\}|all arms complete)")
        odd = [x for x in buf.getvalue().splitlines() if not re.fullmatch(allowed, x)]
        ok(not odd, f"progress output is progress only {odd[:3]}")
        ok(not any(f.endswith((".safetensors", ".npy", ".npz")) for f in os.listdir(o)), "no weights or logits on disk")
        before = open(f"{o}/b2_G1.csv").read()
        os.remove(f"{o}/b2_G1.csv")
        os.remove(f"{o}/b2_G1.meta.json")
        with contextlib.redirect_stdout(io.StringIO()):
            R.main()
        ok(open(f"{o}/b2_G1.csv").read() == before, "rerun redoes only the missing arm, identically")
    finally:
        sys.argv = old_argv
    try:
        o = f"{d}/smoke"
        os.makedirs(o)
        sys.argv = ["x", "--outdir", o, "--limit", "7"]
        with contextlib.redirect_stdout(io.StringIO()):
            R.main()
        ok(os.listdir(o) == ["b2_smoke.meta.json"], "smoke leaves only seconds and peak memory")
        ok(set(json.load(open(f"{o}/b2_smoke.meta.json"))["arms"]) == {"fp16", "q4", "q4gs32", "deq", "P0", "G0"}, "smoke arms")
    finally:
        sys.argv = old_argv
        B.build_arm, mlx_lm.load = orig_build, orig_load


if __name__ == "__main__":
    if "--mlx" in sys.argv:
        with tempfile.TemporaryDirectory() as d:
            w, dense, quant = toy(d)
            import mlx.core as mx
            q = mx.load(f"{d}/q4.safetensors")
            test_builder(d, w, dense, q)
            test_runner(d, w, dense, quant, q)
            test_main(d, w, dense, quant, q)
        print(f"MLX part: {N_OK} checks passed")
    else:
        test_sampler()
        test_analyzer()
        print(f"CPU part: {N_OK} checks passed", flush=True)
        r = subprocess.run([os.path.expanduser("~/venvs/mlx/bin/python"), os.path.abspath(__file__), "--mlx"])
        sys.exit(r.returncode)
