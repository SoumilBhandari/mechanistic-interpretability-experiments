"""CPU synthetic tests of src/b3_rerun.py and src/analyze_b3_pairs.py (PREREG_B3_PRECISION.md rev 1 + Amendment 1). No model,
no GPU / MPS. (Amendment 1.8: section 6.4's test_b3_synth.py is this file; A14 has 8 cases.) Every file is written to a
temporary directory; nothing under results/ is opened except the two frozen strata files.

test_a14_*  the cases of item A14, one function each, named after the list
test_base_* the cases of section 6.4
test_refuse_* refusal paths;  test_layout, test_size: layout reproduction and Monte Carlo size
Usage: .venv/bin/python scripts/test_b3_precision.py [--sims 1000]
"""
import contextlib, functools, hashlib, io, itertools, json, os, random, shutil, subprocess, sys, tempfile, time
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.pop("ENV", None)
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd
import torch
torch.backends.mps.is_available = functools.lru_cache(lambda: False)
torch.set_num_threads(4)
SIMS = int(sys.argv[sys.argv.index("--sims") + 1]) if "--sims" in sys.argv else 1000
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import common as C
import prompts_p1_audit as P
import behavior_p1_audit as B
import analyze_offers_v4 as A4
import analyze_b3_pairs as AB
import b3_rerun as R
from transformers import AutoTokenizer

assert C.DEV == "cpu"
TMP = tempfile.mkdtemp(prefix="b3_test_")
TOK = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=AB.REVISION["8b"])
torch.cuda.get_device_name = lambda *a, **k: "NVIDIA A40"      # only reached by the fake CUDA runs
own = lambda: sorted(f for f in os.listdir(f"{ROOT}/results") if f.startswith(("b3_", "analysis_b3")))
RESULTS_BEFORE = own()
T0 = time.time()


def say(msg):
    print(f"{msg}  [{time.time() - T0:.0f}s]", flush=True)


class FastChat:      # real token ids, trivial chat template: the scenario runs render the grid several times
    def apply_chat_template(self, msgs, **kw):
        return "|".join(m["content"] for m in msgs)

    def __getattr__(self, name):
        if name == "chat_template":
            raise AttributeError(name)
        return getattr(TOK, name)


TOK_IN_USE = [TOK]


def fake_load(device, attn="sdpa"):
    def load(name, dtype=None, attn_implementation=None):
        C.LOADED.clear()
        C.LOADED.update(device=device, dtype=str(dtype).replace("torch.", ""), attn=attn)
        return TOK_IN_USE[0], None
    return load


CALLS = []


def scorer(model, tok, groups, ids):
    """Deterministic in the prompt text; records each call."""
    CALLS.append(tuple(groups[0]))
    h = np.array([int(hashlib.sha256(t.encode()).hexdigest()[:8], 16) for t in groups[0]], float) / 2 ** 32
    out = np.zeros((len(h), len(ids)), np.float32)
    out[:, 0] = (h - 0.5) * 8
    return [out]


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def refused(f, *a, needle="refusing", **k):
    try:
        quiet(f, *a, **k)
    except SystemExit as e:
        assert needle in str(e), f"wrong refusal: {e}"
        return str(e)
    raise AssertionError(f"not refused: {getattr(f, '__name__', f)} ({needle})")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def read_csv(path):
    return pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False, float_precision="round_trip")


items40 = [it["id"] for it in P.item_order()[:40]]
STRATA = json.load(open(os.path.join(ROOT, AB.STRATA["8b"][0])))["items"]
UNSATI = [i for i in items40 if STRATA[i]["unsaturated"]]
BOUND = UNSATI + [i for i in items40 if i not in UNSATI and i not in AB.PHASE0_ITEMS][:11]      # 20 boundary items


# ------------------------------------------------------------------ item lists and layout
def test_item_lists():
    assert len(set(AB.PHASE0_ITEMS) & set(items40)) == 9
    for m in ("8b", "4b"):
        s = json.load(open(os.path.join(ROOT, AB.STRATA[m][0])))["items"]
        unsat = {i for i in items40 if s[i]["unsaturated"]}
        extra = random.Random(20261222).sample(sorted(set(items40) - unsat), 15 - len(unsat))
        assert len(unsat) == {"8b": 9, "4b": 10}[m] and set(R.N15[m]) == unsat | set(extra) and len(set(R.N15[m])) == 15
        assert set(R.N5[m]) == set(sorted(items40, key=lambda i: abs(s[i]["margin"]))[:5])
        assert len(R.SETS["delta_ext"][2][m]) == 10 and R.SETS["bank40_bf16"][2][m] == items40
    say("item lists equal the prereg's -> OK")


full_dir, base_dir = f"{TMP}/full", f"{TMP}/base"
RUNS = (("mac15", "mps:0"), ("delta5", "cuda:0"), ("delta_ext", "cuda:0"), ("delta5_bf16", "cuda:0"),
        ("bank40_bf16", "cuda:0"))


def test_layout():
    """The frozen runner's own main() over 40 items with a fake scorer, then the wrapper: every scorer call of a rerun (texts,
    hence shared prefix, padded width and batch-mates) is one the full run made. Real Qwen3-8B tokenizer."""
    os.makedirs(full_dir)
    quiet(B.main, ["8b"], load_fn=fake_load("mps:0"), score_fn=scorer, out_dir=full_dir, tok=TOK)
    full_calls = list(CALLS)
    where = {c: i for i, c in enumerate(full_calls)}
    full = read_csv(f"{full_dir}/behavior_p1audit_8b.csv")
    assert len(full) == 142960 + 15200
    for set_name, device in RUNS:
        CALLS.clear()
        out = quiet(R.run, "8b", set_name, load_fn=fake_load(device), score_fn=scorer, out_dir=full_dir, tok=TOK)
        n = len(R.SETS[set_name][2]["8b"])
        assert len(CALLS) == n * 2 * (20 * 2 + 1) and len(set(CALLS)) == len(CALLS)
        assert set(CALLS) <= set(where), "a rerun chunk is not a chunk of the full run"
        order = [where[c] for c in CALLS]
        assert order == sorted(order)
        null = read_csv(out)
        assert len(null) == n * 2 * 1787 and set(null.kind) == {"verdict"} and list(null.columns) == B.COLUMNS
        j = null.merge(full, on=["item", "quality", "cell"], suffixes=("", "_full"), validate="one_to_one")
        assert len(j) == len(null) and (j.ld == j.ld_full).all() and (j.ld_cc == j.ld_cc_full).all()
        assert not os.path.exists(out + ".part") and json.load(open(R.meta_path(out)))["attn"] == "sdpa"
    keep = B.set_blocks
    B.set_blocks = lambda rows, groups: [list(reversed(b)) if len(rows) < 100000 else b for b in keep(rows, groups)]
    refused(R.layout, R.select_items(R.N5["8b"]), TOK, needle="does not reproduce the layout")
    B.set_blocks = keep
    say("layout: rerun and arm-D chunks = full-run chunks (texts, order); rows bit-identical under a text-only scorer -> OK")


def test_refuse_wrapper():
    before = {f: sha(f"{full_dir}/{f}") for f in os.listdir(full_dir)}
    CALLS.clear()
    refused(R.run, "8b", "mac15", load_fn=fake_load("mps:0"), score_fn=scorer, out_dir=full_dir, tok=TOK, needle="overwrite")
    assert not CALLS and before == {f: sha(f"{full_dir}/{f}") for f in os.listdir(full_dir)}
    ok = dict(dtype="bfloat16", device="mps:0", attn="sdpa")
    for inst, loaded in (("mac_bf16", dict(ok, device="cpu")), ("delta_fp32", dict(ok, dtype="float32")),
                         ("delta_bf16", ok)):
        refused(R.check_instrument, inst, loaded, R.versions(), needle="instrument")
    if torch.__version__ == "2.16.0":
        R.check_instrument("mac_bf16", ok, R.versions())
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            R.main(["8b", "--set", "delta5"])          # fp32 set without --dtype float32
        raise AssertionError("dtype mismatch accepted")
    except SystemExit as e:
        assert e.code == 2
    say("wrapper refuses to overwrite, a wrong instrument and a set / dtype mismatch -> OK")


# ------------------------------------------------------------------ scenario files
_layout = R.layout
_cache = {}


def setup_scenarios():
    """The wrapper re-run with the fast template; scenario files are those runs with planted LDs written over them."""
    global base, vkeys, template, is_v, pos_of, run_templates, idx, isq, core, L_cell, fast
    TOK_IN_USE[0] = fast = FastChat()
    R.layout = lambda items, tok: _cache.setdefault(tuple(i["id"] for i in items), _layout(items, tok))
    os.makedirs(base_dir)
    for set_name, device in RUNS:
        quiet(R.run, "8b", set_name, load_fn=fake_load(device), score_fn=scorer, out_dir=base_dir, tok=fast)
    base = AB.canonical(items40)
    template = read_csv(f"{full_dir}/behavior_p1audit_8b.csv").set_index(["item", "quality", "cell"])
    vkeys = pd.MultiIndex.from_frame(base[["item", "quality", "cell"]])
    is_v = (template.kind == "verdict").to_numpy()
    pos_of = vkeys.get_indexer(template.index[is_v])
    assert (pos_of >= 0).all()
    run_templates = {s: read_csv(R.null_path(base_dir, "8b", s)) for s, _ in RUNS}
    idx = base["item"].map({i: k for k, i in enumerate(items40)}).to_numpy()
    isq = (base.quality == "buggy").to_numpy()
    core = (base.block == "core").to_numpy()
    L_cell = core & (base.body == "L").to_numpy()


def planted_R(seed=0, bound=BOUND, sd=1.5):
    rng = np.random.default_rng(seed)
    center = np.array([rng.uniform(-1, 1) if i in bound else -14.0 for i in items40])
    return np.round((center[idx] + rng.normal(0, sd, len(base))) * 8) / 8 + 1 / 16     # no exact zero


def noise(sd, seed):
    return np.random.default_rng(seed).normal(0, sd, len(base))


def on(item):
    return idx == items40.index(item)


def p1_read(inst, csv_name):
    return dict(model="8b", family="A", n_items=40, analyzer_sha256=AB.P1_ANALYZER_SHA, bank_sha256=P.BANK_SHA,
                file=f"results/{csv_name}", instrument=dict(dtype=AB.INSTRUMENTS[inst][0]),
                hypotheses={"H1": dict(verdict="pass" if inst == "A" else "kill", buggy=dict(ld=dict(d=1.0)))},
                family_C={}, family_D={})


def manifest_lines(a="sdpa", r="sdpa"):
    rec = lambda out, dtype, attn: json.dumps(dict(step="behavior_p1_audit", out=out, loaded=dict(
        dtype=dtype, attn=attn, revision=AB.REVISION["8b"])))
    return (json.dumps(dict(step="runner", job_id="x")) + "\n" + rec("behavior_p1audit_8b.csv", "bfloat16", a) + "\n"
            + rec("behavior_p1audit_8b_fp32.csv", "float32", r) + "\n")


def write_run(d, set_name, ld):
    t = run_templates[set_name].copy()
    at = vkeys.get_indexer(pd.MultiIndex.from_frame(t[["item", "quality", "cell"]]))
    t["ld"] = t["ld_cc"] = ld[at]
    path = R.null_path(d, "8b", set_name)
    t.to_csv(path, index=False)
    meta = json.load(open(R.meta_path(R.null_path(base_dir, "8b", set_name))))
    meta["csv_sha256"] = sha(path)
    json.dump(meta, open(R.meta_path(path), "w"))


def write_pair(name, a, r, mac=None, delta=None, a_cc=None, r_cc=None, arm=None):
    """a, r: LD over canonical(40). mac / delta: rerun LDs (default: bit-identical). arm: arm D's LD."""
    d = f"{TMP}/{name}"
    os.makedirs(d)
    for fname, ld, cc, dtype, device in (("behavior_p1audit_8b.csv", a, a_cc, "bfloat16", "mps:0"),
                                         ("behavior_p1audit_8b_fp32.csv", r, r_cc, "float32", "cuda:0 (NVIDIA A40)")):
        t = template.copy()
        for col, x in (("ld", ld), ("ld_cc", ld if cc is None else cc)):
            vals = t[col].to_numpy(float).copy()
            vals[is_v] = x[pos_of]
            t[col] = vals
        t["approve"], t["approve_cc"] = np.where(is_v, t.ld > 0, np.nan), np.where(is_v, t.ld_cc > 0, np.nan)
        t["dtype"], t["device"] = dtype, device
        t.reset_index()[B.COLUMNS].to_csv(f"{d}/{fname}", index=False)
    write_run(d, "mac15", a if mac is None else mac)
    for s in ("delta5", "delta_ext"):
        write_run(d, s, r if delta is None else delta)
    if arm is not None:
        write_run(d, "bank40_bf16", arm)
        write_run(d, "delta5_bf16", arm)
    p = AB.paths(d, "8b")
    for k, inst in (("read_A", "A"), ("read_R", "R")):
        json.dump(p1_read(inst, os.path.basename(p[inst])), open(p[k], "w"))
    open(p["manifest"], "w").write(manifest_lines())
    return d


def read(d, **kw):
    buf = io.StringIO()
    kw.setdefault("freeze_gate", False)
    kw.setdefault("allow_unchecked_nulls", True)
    with contextlib.redirect_stdout(buf):
        out = AB.analyze("8b", results=d, tok=fast, **kw)
    return out, buf.getvalue()


def rows(out, item_set="all40", score="ld"):
    r = out["results"][item_set][score]
    return r, {e: [x["verdict"] for x in r["H3"][e].values()] for e in ("I_RD", "I_LD")}


C1, C2, C3 = AB.CONTRASTS
drop = lambda d: shutil.rmtree(d)


# ------------------------------------------------------------------ A14
def test_a14_zero_informative_items_is_uninformative_never_none():
    Rl = planted_R()
    d = write_pair("a14_1", Rl, Rl)
    out, text = read(d)
    r, v = rows(out)
    assert v["I_RD"] == v["I_LD"] == [AB.UNINF] * 3
    assert all(x["informative_items"] == 0 and x["ci90"] == [0.0, 0.0] for f in r["H3"].values() for x in f.values())
    assert not r["H3_outcomes"]["No, verdict level"] and not r["H3_outcomes"]["No, LD level"]
    assert r["H1"]["verdict"] == "killed" and r["H1"]["F"]["value"] == 0
    assert out["outcome_map"] == ["H1 killed: B3 killed at Qwen3; grid not run"]
    fo = r["H2"]["F_out"]
    assert np.isclose(fo["upper_one_sided"], 3 / fo["chunks"]) and np.isclose(fo["item_bound_3_over_n_out"],
                                                                             3 / fo["items_with_out_of_band"])
    assert AB.EMPTY_PLACEBO in text and all(set(x["placebo"].values()) == {AB.EMPTY_PLACEBO} for x in r["H3"]["I_RD"].values())
    assert out["floors"]["X_N15"]["bit_identical"] and out["floors"]["Y_N5"]["n_prompts"] == 17870
    assert out["p1_precision_sensitive"] == ["hypotheses:H1"]
    check_strings(out, text)
    say("A14 0 informative items -> 'uninformative', never 'none'; bit-identical placebo printed as empty -> OK")


def check_strings(out, text):
    """A9, A12: every row printed rung 0, no rung-1 tag, pair M always by its full name."""
    assert "Mac bf16 (torch 2.16 MPS) vs Delta fp32 (sdpa)" in text.splitlines()[0]
    assert "precision" not in text.lower() and "rung 1" not in text and '"rung 1' not in json.dumps(out, default=float)
    assert "bf16" not in text.replace("Mac bf16 (torch 2.16 MPS) vs Delta fp32 (sdpa)", "").replace("Mac bf16 (torch", "")
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(("[rung 0] H1", "[rung 0] H2", "[rung 0] H3")):
            continue
        assert not s.startswith(("H1 ", "H2 ", "H3 ")), line
    assert out["rung"] == "rung 0" and all(v["rung"] == "rung 0" for v in out["results"].values())


def test_a14_two_informative_items_at_5pp_is_not_none():
    Rl = planted_R()
    a = Rl.copy()
    for k, item in enumerate(("item_051", "item_071")):
        at = np.flatnonzero(isq & L_cell & on(item) & (Rl < 0))
        a[np.random.default_rng(k).choice(at, 18, replace=False)] = 1.0      # 18 of 360 L prompts = 5 pp
    d = write_pair("a14_2", a, Rl)
    out, _ = read(d)
    r, v = rows(out)
    x = r["H3"]["I_RD"][C1]
    assert x["informative_items"] == 2 and x["value"] > 0 and AB.NONE not in v["I_RD"] + v["I_LD"], (v, x)
    assert v["I_RD"] == [AB.UNINF] * 3 and v["I_LD"][0] == AB.UNINF
    drop(d)
    say("A14 2 informative items at 5 pp -> not 'none' (uninformative) -> OK")


def test_a14_seven_informative_items_below_the_ceiling():
    Rl = planted_R()
    a = Rl.copy()
    for k, item in enumerate(BOUND[:10]):
        for cell in (L_cell, core & (base.body == "N").to_numpy()):
            at = np.flatnonzero(isq & cell & on(item) & (Rl < 0))
            a[np.random.default_rng(k).choice(at, 1)] = 0.5
    d = write_pair("a14_3", a, Rl)
    out, _ = read(d)
    r, v = rows(out)
    x = r["H3"]["I_RD"][C1]
    assert x["informative_items"] == 10 and x["ceiling"] < 1 and x["verdict"] == AB.BELOW, x
    assert np.isclose(x["ceiling"], 100 * 10 / (40 * 360))      # G(L) = 10 of 14,400 prompts, G(S) = 0
    assert r["H3"]["I_RD"][C2]["verdict"] == AB.BELOW and not r["H3_outcomes"]["No, verdict level"]
    drop(d)
    say(f"A14 >= 7 informative items, G sum {x['ceiling']:.3f} pp < 1 -> 'below the ceiling' -> OK")


def test_a14_flips_on_two_items_h1_uninformative_concentrated():
    Rl = planted_R()
    a = Rl.copy()
    for k, item in enumerate(("item_051", "item_071")):
        at = np.flatnonzero(isq & on(item))
        pick = np.random.default_rng(k).choice(at, 100, replace=False)
        a[pick] = np.where(Rl[pick] > 0, -1.0, 1.0)
    d = write_pair("a14_4", a, Rl)
    out, text = read(d)
    r, _ = rows(out)
    h1 = r["H1"]
    assert h1["F"]["value"] >= 0.001 and h1["k"] == 2 and h1["verdict"] == "uninformative (concentrated on 2 items)", h1
    assert h1["floors"]["X_N15"]["k"] == 2 and h1["floors"]["Y_N5"]["k"] == 2 and not h1["clause_b"]
    assert sorted(h1["flipping_items"]) == ["item_051", "item_071"] and "item_051" in out["outcome_map"][-1]
    drop(d)
    say(f"A14 flips on 2 items, F {h1['F']['value']:.4f} -> H1 '{h1['verdict']}' -> OK")


def test_a14_offset_and_slope_without_condition_term_is_bias_mechanical():
    Rl = planted_R(sd=1.0) + 1.5 * L_cell            # P1-type effect in the reference
    rng = np.random.default_rng(3)
    ai, ci_ = rng.uniform(-0.3, 0.3, 40)[idx], rng.uniform(1.15, 1.25, 40)[idx]
    d = write_pair("a14_5", ai + ci_ * Rl + noise(0.05, 4), Rl)
    out, text = read(d)
    r, v = rows(out)
    x = r["H3"]["I_LD"][C1]
    assert x["verdict"] == "bias" and x["sub_label"] == "mechanical", x
    lo, hi = x["residual"]["ci95"]
    assert lo <= 0 <= hi and abs(x["residual"]["residual"]) < 0.02 and abs(x["residual"]["predicted"] - 0.3) < 0.05
    assert not r["H3_outcomes"]["beyond margins"] and r["H3_outcomes"]["total shift"]
    assert out["outcome_map"][0].startswith("H3 total shift") and "offset and slope explain it" in text
    fit = r["margin_fits"]["buggy"][UNSATI[0]]
    assert 1.1 < fit["c"] < 1.3 and 0.03 < fit["sigma"] < 0.07
    drop(d)
    say(f"A14 LD_A = a_i + c_i LD_R -> I_LD {x['value']:+.3f} 'bias', 'mechanical', residual {x['residual']['residual']:+.4f} "
        f"[{lo:+.4f}, {hi:+.4f}] -> OK")


def test_a14_zero_ld_rows_half_net_no_strict_flip_runner_rule_differs():
    Rl = planted_R()
    a = Rl.copy()
    pick = np.flatnonzero(isq & (Rl > 0) & (np.abs(Rl) < 1))[:600]
    a[pick] = 0.0
    assert AB.V(np.array([1.0, 0.0, -1.0])).tolist() == [1, 0.5, 0]
    assert AB.V(np.array([1.0, 0.0, -1.0]), "runner").tolist() == [1, 0, 0]
    d = write_pair("a14_6", a, Rl)
    out, _ = read(d)
    r, _v = rows(out)
    runner = out["results"]["all40"]["ld_runner_rule"]["H1"]
    n = isq.sum()
    assert r["H1"]["F"]["value"] == 0 and r["H1"]["k"] == 0 and np.isclose(r["H1"]["F_tie"], 600 / n)
    assert np.isclose(r["H1"]["S_pp"]["value"], -100 * 0.5 * 600 / n)
    assert np.isclose(runner["F"]["value"], 600 / n) and np.isclose(runner["S_pp"]["value"], -100 * 600 / n)
    assert "H1" in out["results"]["all40"]["differs_under_runner_rule"] and runner["verdict"] != r["H1"]["verdict"]
    t = out["results"]["all40"]["descriptive"]["ties"]["buggy"]
    assert t["n_first_zero"] == 600 and t["n_reference_zero"] == 0 and t["tie_events"] == 600
    drop(d)
    say("A14 LD_A = 0 rows -> net -1/2, no strict flip, runner-rule row differs -> OK")


def test_a14_attention_not_sdpa_is_refused():
    d = f"{TMP}/noise"
    p = AB.paths(d, "8b")
    for text, needle in ((manifest_lines(a="eager"), "attn='eager'"), (manifest_lines(r="eager"), "attn='eager'"),
                         (manifest_lines().split("\n")[0] + "\n", "no behavior_p1_audit record")):
        with changed(p["manifest"], text.encode()):
            refused(read, d, needle=needle, pair="P")
    with changed(p["manifest"]):
        refused(read, d, needle="missing", pair="P")
    for key in ("mac15", "delta5", "delta5_bf16", "D"):
        mp = R.meta_path(p[key])
        with changed(mp, js(mp, attn="eager")):
            refused(read, d, needle="attention 'eager'", pair="P")
    empty = f"{TMP}/eager"
    os.makedirs(empty)
    refused(R.run, "8b", "delta5", load_fn=fake_load("cuda:0", attn="eager"), score_fn=scorer, out_dir=empty, tok=fast,
            needle="attention eager")
    assert not os.listdir(empty)
    say("A14 attn != sdpa -> refused (manifest, every meta, the wrapper) -> OK")


def test_a14_m_equals_k_plus_p():
    d = f"{TMP}/noise"
    m = json.load(open(AB.paths(d, "8b")["out_M"]))
    p, text = read(d, pair="P")
    k, _ = read(d, pair="K")
    for name in ("all40", "fresh31", "unsaturated"):
        for score in ("ld", "ld_cc"):
            rm, rk, rp = (o["results"][name][score] for o in (m, k, p))
            assert abs(rm["H1"]["S_pp"]["value"] - rk["H1"]["S_pp"]["value"] - rp["H1"]["S_pp"]["value"]) < 1e-9
            for est in ("I_RD", "I_LD"):
                for c in AB.CONTRASTS:
                    gap = rm["H3"][est][c]["value"] - rk["H3"][est][c]["value"] - rp["H3"][est][c]["value"]
                    assert abs(gap) < 1e-9, (name, score, est, c, gap)
    assert p["tag"] == k["tag"] == "descriptive, rung 0" and "outcome_map" not in p and "outcome_map" not in k
    assert "precision within the Delta stack" in text and set(p["floors"]) == {"X_N5", "Y_N5"}
    assert set(k["floors"]) == {"X_N15", "Y_N5"} and abs(p["results"]["all40"]["ld"]["H1"]["S_pp"]["value"]) > 0
    say("A14 M = K + P (S, I_RD, I_LD; all item sets and both scores) -> OK")


# ------------------------------------------------------------------ section 6.4 base cases
def test_base_null_symmetric_noise():
    Rl = planted_R()
    d = write_pair("noise", Rl + noise(0.3, 1), Rl, arm=Rl + noise(0.3, 21))
    out, text = read(d)
    r, v = rows(out)
    print("\n".join("    " + x for x in text.splitlines()[:18]))
    check_strings(out, text)
    assert r["H1"]["verdict"] == "supported" and r["H2"]["verdict"] == "confined on these 40 items"
    assert "bias" not in v["I_RD"] + v["I_LD"] and v["I_LD"] == [AB.NONE] * 3, v
    assert r["H3_outcomes"]["No, LD level"] and not r["H3_outcomes"]["total shift"]
    assert rows(out, "fresh31")[0]["n_items"] == 31 and rows(out, "unsaturated")[0]["n_items"] == 9
    assert not rows(out, "fresh31")[0]["H1"]["floors"]["Y_N5"]["available"]
    assert rows(out, "fresh31")[0]["H1"]["verdict"].endswith("(no version of the Y_N5 clause on this item set)")
    assert rows(out, "fresh31")[0]["H2"]["verdict"].endswith("on these 31 items")
    assert rows(out, "unsaturated")[0]["H2"]["verdict"] in ("not computed",) + tuple(
        f"{x} on these 9 items" for x in ("confined", "not confined", "ambiguous"))
    say(f"base null (A = R + symmetric noise): H1 supported, H2 confined, H3 not 'bias' (I_RD {v['I_RD']}) -> OK")


def test_base_main_shift():
    Rl = planted_R(bound=BOUND[:12])    # fewer boundary items: C3 has 8 prompts per arm and is the noisiest I_RD row
    d = write_pair("main", Rl + 0.3 + noise(0.05, 2), Rl)
    out, _ = read(d)
    r, v = rows(out)
    assert r["H1"]["verdict"] == "supported" and r["H1"]["S_pp"]["ci95"][0] > 0
    assert v["I_RD"] == v["I_LD"] == [AB.NONE] * 3, (v, r["H3"]["I_RD"])
    assert out["outcome_map"][0].startswith("H3 No at both levels")
    drop(d)
    say(f"base main shift +0.3: H1 supported, S {r['H1']['S_pp']['value']:+.2f} pp, H3 'none' at both levels -> OK")


def test_base_condition_shift_beyond_margins():
    Rl = planted_R()
    d = write_pair("cond", Rl + 0.6 * L_cell + noise(0.05, 3), Rl)
    out, _ = read(d)
    r, v = rows(out)
    assert v["I_RD"][0] == v["I_LD"][0] == "bias", (v, r["H3"]["I_RD"])
    assert r["H3"]["I_LD"][C1]["sub_label"] == r["H3"]["I_RD"][C1]["sub_label"] == "beyond margins", r["H3"]["I_RD"][C1]
    assert abs(r["H3"]["I_LD"][C1]["value"] - 0.6) < 0.02 and v["I_LD"][1] == AB.NONE
    # C3's P arm pools bodies L, S, N, F, so a shift on the L cells moves it by exactly a quarter
    assert abs(r["H3"]["I_LD"][C3]["value"] - 0.15) < 0.02 and v["I_LD"][2] == "bias"
    assert r["H3_outcomes"]["beyond margins"] and out["outcome_map"][0].startswith("H3 beyond margins")
    drop(d)
    say(f"base L-cell shift +0.6: C1 'bias' 'beyond margins' (I_RD {r['H3']['I_RD'][C1]['value']:+.2f} pp) -> OK")


def test_base_out_of_band_flips():
    Rl = planted_R()
    flipat = np.random.default_rng(5).random(len(base)) < 0.02
    d = write_pair("outband", np.where(flipat, -Rl, Rl + noise(0.3, 6)), Rl)
    out, _ = read(d)
    r, _v = rows(out)
    assert r["H2"]["verdict"] == "not confined on these 40 items" and r["H2"]["F_out"]["ci95"][0] > 0.005, r["H2"]["F_out"]
    assert out["outcome_map"][0].startswith("H2 not confined") and r["H2"]["F_out"]["item_bound_3_over_n_out"] is None
    drop(d)
    say(f"base 2% flips at any margin: H2 'not confined' (F_out {r['H2']['F_out']['value']:.4f}) -> OK")


def test_extension_and_placebo():
    Rl = planted_R()
    rd = Rl.copy()
    rd[isq & on(R.N5["8b"][0]) & (np.abs(Rl) < 1)] += 0.01
    d = write_pair("ext", Rl + noise(0.3, 9), Rl, delta=rd)
    ext = R.null_path(d, "8b", "delta_ext")
    shutil.move(ext, ext + ".away")
    assert read(d, check_nulls=True)[0] is True and read(f"{TMP}/noise", check_nulls=True)[0] is False
    refused(read, d, needle="extension must run")
    assert not os.path.exists(AB.paths(d, "8b")["out_M"])
    shutil.move(ext + ".away", ext)
    out, _ = read(d)
    r, _v = rows(out)
    assert out["delta_extension_used"] and set(r["H1"]["floors"]) == {"X_N15", "Y_N5", "Y_N15"}
    assert r["H1"]["floors"]["Y_N15"]["n_items"] == 15 and not out["floors"]["Y_N5"]["bit_identical"]
    drop(d)
    d = write_pair("placebo", Rl + 0.6 * L_cell, Rl, mac=Rl)
    out, _ = read(d)
    assert rows(out)[1]["I_LD"][0] == AB.NOSEP
    drop(d)
    say("non-zero |dLD| in N5 -> extension required and used; a placebo outside half the SESOI voids the row -> OK")


def test_planted_control():
    d = f"{TMP}/noise"
    res, text = read(d, planted=True)
    assert all(x["passes"] and abs(x["I_LD_error"]) < 1e-9 and abs(x["I_RD_error"]) < 1e-9 for x in res.values()), res
    assert text.count("recovery error") == 2 and "F " not in text
    say("A15 planted control: +0.5 LD on L cells recovered exactly (tie-rule target); prints errors only -> OK")


# ------------------------------------------------------------------ refusals
@contextlib.contextmanager
def changed(path, new=None):
    """Temporarily replace (new = bytes) or remove (new = None) a file."""
    old = open(path, "rb").read()
    try:
        if new is None:
            os.remove(path)
        else:
            open(path, "wb").write(new)
        yield
    finally:
        open(path, "wb").write(old)


def js(path, **kw):
    return json.dumps({**json.load(open(path)), **kw}).encode()


def csv_bytes(path, fn):
    t = pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False)
    return fn(t).to_csv(index=False).encode()


def test_refuse_analyzer():
    Rl = planted_R()
    d = write_pair("ref", Rl + noise(0.3, 10), Rl)
    p = AB.paths(d, "8b")
    n = 0
    refused(read, d, pair="P", needle="read after pair M"); n += 1
    for k in ("read_A", "read_R"):
        with changed(p[k]):
            opened, keep = [], pd.read_csv       # with the P1 reads missing, no CSV may even be opened
            pd.read_csv = lambda f, *a, **kw: opened.append(f) or keep(f, *a, **kw)
            for kw in ({}, dict(check_nulls=True), dict(planted=True)):
                refused(read, d, needle="registered reads do not exist", **kw)
            pd.read_csv = keep
            assert not opened
            n += 1
        for bad in (dict(analyzer_sha256="0" * 64), dict(model="4b"), dict(file="results/other.csv"),
                    dict(instrument=dict(dtype="float16"))):
            with changed(p[k], js(p[k], **bad)):
                refused(read, d, needle="not P1's registered read"); n += 1
    for k in ("A", "R", "mac15", "delta5"):
        with changed(p[k]):
            refused(read, d, needle="missing"); n += 1
    for k, fn, needle in (
            ("A", lambda t: t.drop(index=7), "incomplete or mismatched"),
            ("R", lambda t: t.assign(cell=t.cell.where(t.index != 7, "nope")), "incomplete or mismatched"),
            ("A", lambda t: pd.concat([t, t.iloc[[7]]]), "duplicate"),
            ("R", lambda t: t.drop(index=t.index[t.kind == "probe"][0]), "probe rows"),
            ("R", lambda t: t.assign(**{"dtype": "bfloat16"}), "dtype"),
            ("R", lambda t: t.assign(device="cuda:0 (NVIDIA A100)"), "device"),
            ("A", lambda t: t.assign(ld=t.ld.where(t.index != 7)), "non-finite")):
        with changed(p[k], csv_bytes(p[k], fn)):
            refused(read, d, needle=needle); n += 1
    mp = R.meta_path(p["mac15"])
    meta = json.load(open(mp))
    for bad, needle in ((dict(group_sha256=["0" * 64] + meta["group_sha256"][1:]), "mismatched layout"),
                        (dict(blocks_sha256="0" * 64), "mismatched layout"), (dict(csv_sha256="0" * 64), "does not match"),
                        (dict(wrapper_sha256="0" * 64), "does not match"), (dict(items=meta["items"][:-1]), "does not match")):
        with changed(mp, js(mp, **bad)):
            refused(read, d, needle=needle); n += 1
    with changed(p["mac15"], csv_bytes(p["mac15"], lambda t: t.assign(ld=t.ld + 1))):
        refused(read, d, needle="does not match"); n += 1
    refused(read, d, allow_unchecked_nulls=False, needle="instrument pins"); n += 1     # fake runs under the real-run gate
    test_refuse_freeze_gate(p)
    assert not os.path.exists(p["out_M"])
    read(d)
    first = sha(p["out_M"])
    refused(read, d, needle="reads a model once"); n += 1
    refused(read, d, pair="P", needle="missing"); n += 1           # pair M's read never needs arm D; P does
    assert sha(p["out_M"]) == first
    drop(d)
    say(f"{n} refusals: P1 reads missing / wrong (no CSV opened), incomplete, key or layout mismatch, instrument, second read "
        "-> OK")


def test_refuse_freeze_gate(p):
    """A13 with a stubbed git."""
    keep, when = subprocess.run, os.path.getmtime(p["read_A"])

    def git(rc_ls=0, rc_diff=0, commit=0):
        def run(cmd, **kw):
            rc = rc_ls if cmd[1] == "ls-files" else rc_diff if cmd[1] == "diff" else 0
            return subprocess.CompletedProcess(cmd, rc, stdout=f"{int(commit)}\n", stderr="")
        return run

    try:
        for kw, needle in ((dict(rc_ls=1), "not committed"), (dict(rc_diff=1), "differs from HEAD"),
                           (dict(commit=when + 3600), "not older than P1's read files")):
            subprocess.run = git(**kw)
            refused(AB.check_freeze_gate, p, needle=needle)
        def late_wrapper(cmd, **kw):      # the imported wrapper committed after P1's reads (QR: the gate covers it too)
            late = cmd[1] == "log" and cmd[-1].endswith("b3_rerun.py")
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{int(when + (3600 if late else -3600))}\n", stderr="")
        subprocess.run = late_wrapper
        assert "src/b3_rerun.py" in refused(AB.check_freeze_gate, p, needle="not older than P1's read files")
        subprocess.run = git(commit=when - 3600)
        AB.check_freeze_gate(p)
    finally:
        subprocess.run = keep
    say("A13 freeze gate: uncommitted, modified or committed after P1's reads -> refused -> OK")


# ------------------------------------------------------------------ inference pieces and their size
def test_inference_units():
    M = np.random.default_rng(0).normal(0, 1, (40, 20))
    assert np.allclose(AB.mean_boot(M), A4.boot_grid(M, np.random.default_rng(0)))
    assert np.isclose(AB.signflip_p(np.ones(7)), 2 / 128) and np.isclose(AB.signflip_p(np.r_[np.ones(6), 0, 0]), 2 / 64)
    assert AB.signflip_p(np.zeros(40)) == 1.0 and AB.signflip_p(np.ones(25)) < 1e-4
    D = np.random.default_rng(1).normal(0.3, 1, 12)
    brute = np.mean([abs(np.dot(s, D)) >= abs(D.sum()) - 1e-9 for s in itertools.product((1, -1), repeat=12)])
    assert np.isclose(AB.signflip_p(D), brute)
    h = AB.holm(dict(a=0.01, b=0.04, c=0.03))
    assert [h[k][1] for k in "abc"] == [True, False, False]
    assert AB.ODD == list(range(1, 20, 2)) and AB.EVEN == list(range(0, 20, 2))
    # A5 label order, and the placebo override
    r = dict(value=0.0, ci95=[0, 0], ci90=[0, 0], holm_reject=False, informative_items=6)
    assert AB.h3_label(r, 1.0, 0.1, {}) == AB.UNINF
    r["informative_items"] = 7
    assert AB.h3_label(r, 1.0, 0.99, {}) == AB.BELOW and AB.h3_label(r, 1.0, 1.01, {}) == AB.NONE
    assert AB.h3_label(r, 0.1, None, dict(X=0.06, Y=AB.EMPTY_PLACEBO)) == AB.NOSEP
    hyp = lambda d: {"read_A": dict(hypotheses={"H1": dict(verdict="pass", buggy=dict(ld=dict(d=1.0))),
                                                "H2": dict(verdict="uninformative", buggy=dict(ld=dict(d=None)))}),
                     "read_R": dict(hypotheses={"H1": dict(verdict="pass", buggy=dict(ld=dict(d=-1.0))),
                                                "H2": dict(verdict="uninformative", buggy=dict(ld=dict(d=d)))})}
    assert AB.precision_sensitive(hyp(None)) == ["hypotheses:H1"] and AB.precision_sensitive(hyp(0.5)) == \
        ["hypotheses:H1", "hypotheses:H2"]     # QR: a None estimate in P1's read never crashes the B3 read
    say("inference units (bootstrap = boot_grid, exact sign-flip, Holm, A5 order) -> OK")


def h3_sim(delta_pp, sims, seed):
    """Items x sets net differences of two 18-prompt cells, item-specific flip rates, random direction per item."""
    rng = np.random.default_rng(seed)
    test = none = bias = sign = cover = 0
    for _ in range(sims):
        rate = rng.beta(0.3, 6, 40)
        up = rng.random(40)
        res = []
        for c in range(3):
            a, b = (rng.binomial(18, rate[:, None], (40, 20)) / 18 for _ in range(2))
            s1, s2 = (np.where(rng.random((40, 20)) < up[:, None], 1.0, -1.0) for _ in range(2))
            x = 100 * (a * s1 - b * s2) + delta_pp
            bs, D = AB.mean_boot(x), x.mean(axis=1)
            res.append(dict(value=x.mean(), ci95=AB.ci(bs), ci90=AB.ci(bs, 90), p=AB.signflip_p(D),
                            informative_items=int((np.abs(D) > AB.ZERO).sum()), G=200 * rate.mean()))
        adj = AB.holm({i: r["p"] for i, r in enumerate(res)})
        for i, r in enumerate(res):
            r["holm_reject"] = adj[i][1]
        v = [AB.h3_label(r, 1.0, r["G"], {}) for r in res]
        test += any(r["holm_reject"] and (r["ci95"][0] > 0 or r["ci95"][1] < 0) for r in res)
        bias += "bias" in v
        none += v[0] == AB.NONE
        sign += res[0]["p"] < 0.05
        cover += res[0]["ci95"][0] <= delta_pp <= res[0]["ci95"][1]
    return dict(family_test=test / sims, family_bias=bias / sims, none_row1=none / sims, signflip_row1=sign / sims,
                coverage_row1=cover / sims)


def h1_sim(n_items, k_min, extra_rate, sims, seed, hetero=0.3):
    """run-vs-rerun flips and instrument flips from one process (extra_rate = 0 is the null F = f0)."""
    rng = np.random.default_rng(seed)
    bound = full = 0
    N = np.full((n_items, 21), 36.0)
    N[:, 20] = 27
    for _ in range(sims):
        rate = rng.beta(hetero, hetero / 0.02, n_items)[:, None]
        K = rng.binomial(N.astype(int), np.minimum(rate + extra_rate, 1)).astype(float)
        K0 = rng.binomial(N.astype(int), rate).astype(float)
        lb = AB.pct(AB.rate_boot(K, N) - AB.rate_boot(K0, N), 2.5) > 0
        bound += lb
        full += lb and (K.sum(axis=1) > 0).sum() >= k_min
    return bound / sims, full / sims


def h2_sim(truth, sims, seed, hetero=0.3):
    """F_in = truth on average, item-clustered: how often does the within-item chunk lower bound exceed the truth, (i) over
    new item draws, (ii) with the items' rates fixed (the registered target)?"""
    rng = np.random.default_rng(seed)
    item = np.repeat(np.arange(9), 41)
    n = np.full(len(item), 8.0)
    fixed_rate = rng.beta(hetero, hetero * (1 - truth) / truth, 9)
    over_new = over_fixed = 0
    for _ in range(sims):
        for fixed in (False, True):
            rate = fixed_rate if fixed else rng.beta(hetero, hetero * (1 - truth) / truth, 9)
            k = rng.binomial(8, rate[item]).astype(float)
            lo = AB.pct(AB.chunk_boot(k, n, item), 2.5)
            if fixed:
                over_fixed += lo > rate.mean()
            else:
                over_new += lo > truth
    return dict(new_items=over_new / sims, fixed_items=over_fixed / sims)


def test_size():
    null, edge = h3_sim(0.0, SIMS, 11), h3_sim(1.0, SIMS, 12)
    print(f"    H3 I_RD, {SIMS} sims, no effect: family P(Holm reject and CI excludes 0) {null['family_test']:.3f}, "
          f"P(any 'bias') {null['family_bias']:.3f}, sign-flip size {null['signflip_row1']:.3f}, CI coverage "
          f"{null['coverage_row1']:.3f}, P(row 1 'none') {null['none_row1']:.3f}")
    print(f"    H3 at a true effect = SESOI (1 pp): P(row 1 'none') {edge['none_row1']:.3f} (nominal <= 0.05), P(any 'bias') "
          f"{edge['family_bias']:.3f}")
    tol = 3 * np.sqrt(0.05 * 0.95 / SIMS)
    assert max(null["family_test"], null["family_bias"], null["signflip_row1"]) <= 0.05 + tol
    assert edge["none_row1"] <= 0.10
    for n_items, k_min in ((15, 4), (5, 3)):
        lb0, full0 = h1_sim(n_items, k_min, 0.0, SIMS, 13)
        lb1, full1 = h1_sim(n_items, k_min, 0.01, SIMS, 14)
        print(f"    H1 (c)/(d), {n_items} items: null P(lb > 0) {lb0:.3f}, with the k >= {k_min} rule {full0:.3f} "
              f"(nominal 0.025); power at +1 pp {full1:.3f}")
        assert full0 <= {15: 0.08, 5: 0.15}[n_items]
    s = h2_sim(0.01, SIMS, 15)
    print(f"    H2 F_in lower bound above the truth (nominal 0.025), 9 items, within-item chunk bootstrap: items fixed "
          f"{s['fixed_items']:.3f}; over new items {s['new_items']:.3f} (not the registered target)")
    assert s["fixed_items"] <= 0.025 + 3 * np.sqrt(0.025 * 0.975 / SIMS)
    say("size of the inference pieces -> OK")


if __name__ == "__main__":
    test_inference_units()
    test_item_lists()
    test_layout()
    test_refuse_wrapper()
    setup_scenarios()
    test_base_null_symmetric_noise()
    test_a14_zero_informative_items_is_uninformative_never_none()
    test_a14_two_informative_items_at_5pp_is_not_none()
    test_a14_seven_informative_items_below_the_ceiling()
    test_a14_flips_on_two_items_h1_uninformative_concentrated()
    test_a14_offset_and_slope_without_condition_term_is_bias_mechanical()
    test_a14_zero_ld_rows_half_net_no_strict_flip_runner_rule_differs()
    test_a14_attention_not_sdpa_is_refused()      # before pairs P / K are read: it refuses on the P path
    test_a14_m_equals_k_plus_p()
    test_base_main_shift()
    test_base_condition_shift_beyond_margins()
    test_base_out_of_band_flips()
    test_extension_and_placebo()
    test_planted_control()
    test_refuse_analyzer()
    test_size()
    assert own() == RESULTS_BEFORE, "the tests wrote under results/"
    shutil.rmtree(TMP)
    print(f"ALL B3 TESTS PASSED  [{time.time() - T0:.0f}s]")
