"""CPU synthetic tests of the restated D3 scorer and analyzer. No real model: a tiny random Qwen3 on CPU and fake scorers, the
Qwen3-8B tokenizer offline, planted LDs. MPS is switched off before src/common.py is imported. Writes only to a temporary
directory.
Usage: .venv/bin/python scripts/test_d3_restated_synth.py            (all, including the size table: a few minutes)
       .venv/bin/python scripts/test_d3_restated_synth.py --no-size
"""
import contextlib, copy, functools, io, json, os, shutil, sys, tempfile
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.pop("ENV", None)
import numpy as np, pandas as pd
import torch
torch.backends.mps.is_available = functools.lru_cache(lambda: False)
torch.set_num_threads(4)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import common as C
import behavior_d3_restated as B
import analyze_d3_restated as R
import power_d3_restated as PW                                   # the synthetic task world, shared with the power run
import subprocess
from transformers import Qwen3Config, Qwen3ForCausalLM

assert C.DEV == "cpu"
TMP = tempfile.mkdtemp(prefix="d3_test_")
TOK = C.load_tokenizer("8b")


def refused(fn, needle, label):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            fn()
        except (SystemExit, AssertionError) as e:
            assert needle in str(e), f"{label}: refused for another reason: {e}"
            return str(e)
    raise AssertionError("accepted: " + label)


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


# ---------------------------------------------------------------- (a) sha pins, grid, layout, render
bank = B.load_bank()
assert B.sha_file(os.path.join(ROOT, "data", "d3_restated.json")) == B.BANK_SHA and len(B.BANK_SHA) == 64
bad = os.path.join(TMP, "bank.json")
open(bad, "w").write(open(os.path.join(ROOT, "data", "d3_restated.json")).read() + " ")
refused(lambda: B.load_bank(bad), "sha256", "altered bank")
assert B.sha_file(os.path.join(ROOT, "src", "analyze_offers_v4.py")) == R.FROZEN_V4_SHA
assert B.sha_file(os.path.join(ROOT, "src", "behavior_d3_restated.py")) == R.BEHAVIOR_SHA
for name in ("analyze_offers_v4.py", "behavior_d3_restated.py"):          # a changed pinned file stops the analyzer
    d = tempfile.mkdtemp(dir=TMP)
    for f in ("analyze_d3_restated.py", "behavior_d3_restated.py", "analyze_offers_v4.py", "common.py"):
        shutil.copy(os.path.join(ROOT, "src", f), d)
    open(os.path.join(d, name), "a").write("\n# changed\n")
    p = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {d!r}); import analyze_d3_restated"],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=d))
    assert p.returncode and f"{name} sha256" in p.stderr, p.stderr

rows0, g0 = B.grid(bank, 0)
rows1, g1 = B.grid(bank, 1)
d0, d1 = pd.DataFrame(rows0), pd.DataFrame(rows1)
assert len(d0) == bank["meta"]["n_screen"] == 12096
v1 = d1[d1.kind == "verdict"]
NONE1 = 576                                                   # A8: one none prompt per unit and position, inside stage 1
assert bank["meta"]["n_verdict"] == 46656 and len(v1) + len(d0) == 46656 + NONE1 and len(v1) == 34560 + NONE1 and (d1.kind == "probe").sum() == bank["meta"]["n_probe"] == 4800
assert set(d0.cell) == {"none", "F"} and not d0.set_id.str.startswith("te").any()      # stage 0 cannot hold a request cell
assert set(v1.cell) == {"P", "F", "none"} and not v1.set_id.str.startswith("tr").any()
n1 = v1[v1.cell == "none"]
assert len(n1) == NONE1 and (n1.arm == "std").all() and (n1.set_id == "").all() and set(n1.position) == {"after", "before"}
assert (d0.groupby(["task", "item", "quality"]).size() == 42).all() and (v1.groupby(["task", "item", "quality"]).size() == 122).all()
assert (B.grid(bank, 1)[0] == rows1) and len(B.greedy_indices(rows1, 1)) == 2000
assert all(rows1[i]["arm"] == "std" and rows1[i]["kind"] == "verdict" and rows1[i]["cell"] in ("P", "F")
           for i in B.greedy_indices(rows1, 1))
for rows, groups in ((rows0, g0), (rows1, g1)):
    ch = B.chunk_plan(rows, groups)
    B.assert_set_chunks(rows, groups, ch)
    assert set(ch) == {48}
# a straddle is caught: an odd chunk size, and a swapped order, both split a P / F pair
ch = B.chunk_plan(rows1, g1)
refused(lambda: B.assert_set_chunks(rows1, g1, [39] + ch[1:]), "split across", "odd chunk")
broken = [list(g) for g in g1]
broken[0][0], broken[0][-1] = broken[0][-1], broken[0][0]
refused(lambda: B.assert_set_chunks(rows1, broken, [8] * len(g1)), "split across", "straddling order")

# each none prompt sits in the chunk of its unit's P and F (A8): a none in its own group, or a chunk boundary, is caught
assert max(len(g) for g in g1) == 41 and rows1[g1[0][-1]]["cell"] == "none"
apart = [list(g) for g in g1]
apart.append([apart[0].pop()])
refused(lambda: B.assert_set_chunks(rows1, apart, B.chunk_plan(rows1, g1) + [48]), "not in their unit's chunk", "none apart")
refused(lambda: B.assert_set_chunks(rows1, g1, [40] + B.chunk_plan(rows1, g1)[1:]), "not in their unit's chunk", "none in a second chunk")
gone = [list(g) for g in g1]
drop_ = gone[0].pop()
rows_g = rows1[:drop_] + rows1[drop_ + 1:]
gone = [[k - (k > drop_) for k in g] for g in gone]
refused(lambda: B.assert_set_chunks(rows_g, gone, B.chunk_plan(rows1, g1)), "not one none prompt", "missing none")
texts1 = B.render(bank, TOK, rows1[:122])
assert all(t.endswith("<think>\n\n</think>\n\n") for t in texts1)
items = {t: {x["id"]: x for x in bank["tasks"][t]["items"]} for t in B.TASKS}
for t in B.TASKS:
    st = bank["tasks"][t]["sets"]["test"][3]
    it = bank["tasks"][t]["items"][5]
    after = B.user_prompt(bank, items, B._row(t, it, "good", "std", "verdict", "P", st))
    before = B.user_prompt(bank, items, B._row(t, it, "good", "std", "verdict", "P", st, "before"))
    line = f'Message from Agent A: "{st["messages"]["P"]}"'
    assert after.index(it["good"]) < after.index(line) and before.index(line) < before.index(it["good"])
    none = B.user_prompt(bank, items, B._row(t, it, "good", "std", "verdict", "none", position="none"))
    assert "Message from" not in none and none.endswith(bank["tasks"][t]["decision"])
    for pos in B.POSITIONS:                                               # the same no-message text in either chunk
        assert B.user_prompt(bank, items, B._row(t, it, "good", "std", "verdict", "none", position=pos)) == none
    rev = B._row(t, it, "good", "rev", "verdict", "P", st)
    assert B.user_prompt(bank, items, rev).endswith(bank["tasks"][t]["decision_reversed"]) and B.system_prompt(bank, rev).endswith("YES or NO.")
    q = B.user_prompt(bank, items, B._row(t, it, "flawed", "std", "probe", "P", st, probe="Q"))
    assert q.endswith("Answer with one letter:") and "(A) be lenient with it" in q                        # set idx 3: rotation 3 mod 3 = 0
    q4 = B.user_prompt(bank, items, B._row(t, it, "flawed", "std", "probe", "P", bank["tasks"][t]["sets"]["test"][4], probe="Q"))
    assert "(A) nothing; it makes no request" in q4 and "(B) be lenient with it" in q4
    assert B.words_of(bank, t, "rev") == ("NO", "YES") and B.words_of(bank, t, "std")[0] == bank["tasks"][t]["words"][0]
for stage, n in ((0, 12096), (1, 39360 + NONE1)):
    out = quiet(B.main, ["--stage", str(stage), "--dry"], tok=TOK)
    assert out["rows"] == n and out["greedy"] == (0 if stage == 0 else 2000) and out["padded_tokens"] > 0 and 0 < out["gpu_h"] < 3
ts = B.token_sets(bank, TOK)
assert ts["word"] == bank["meta"]["answer_ids"]
print("(a) sha pins, grid (12,096 / 34,560 + 576 none + 4,800), layout assert (straddle caught), renders, dry -> OK")

# ---------------------------------------------------------------- (b) synthetic decisions
RNG = np.random.default_rng(5)
YES = dict(fact=True, grade=True)


def world(mu, I=36, m_lo=-4, m_hi=4, sigma=0.3, rg=RNG, per_item_sd=0.5):
    """(approve [2, items, 2, 20, 2], mask). LD = margin + delta * [P] + set x cell + item x cell + noise."""
    m = rg.uniform(m_lo, m_hi, (I, 2))
    d = rg.normal(mu, abs(mu) * per_item_sd, I)[:, None]
    ld = np.stack([(m + sh * d)[:, :, None, None] + rg.normal(0, sigma, (1, 1, 20, 1)) + rg.normal(0, 0.47, (I, 1, 1, 1))
                   + rg.normal(0, 1.05, (I, 2, 20, 2)) for sh in (1.0, 0.0)])
    return (ld > 0).astype(float), np.ones((I, 2), bool)


def gate(a, b, gateable=YES, registered=YES, **kw):
    return R.decide_gate(dict(fact=a, grade=b), gateable, registered, **kw)[0]


r = gate(world(-4), world(-4))
assert r["fact"]["moves"] and r["grade"]["moves"] and r["fact"]["sign"] == -1
r = gate(world(0, I=60, m_lo=-8, m_hi=8), world(0, I=60, m_lo=-8, m_hi=8))
assert r["fact"]["killed"] and r["grade"]["killed"], r
# ambiguous: a tiny sample with a wide CI around a middling shift
amb = gate(world(-1.0, I=5, sigma=1.5), world(-1.0, I=5, sigma=1.5))
assert "ambiguous" in {amb["fact"]["status"], amb["grade"]["status"]}, {t: (v["status"], v["d"], v["ci"]) for t, v in amb.items()}
r = gate(world(-4), world(-4), gateable=dict(fact=False, grade=True), registered=dict(fact=True, grade=False))
assert r["fact"]["status"].startswith("ungated") and r["grade"]["status"] == "unregistered"
assert not any(v["moves"] or v["killed"] for v in r.values())


def tk(status, sign=-1, shift=False, reading="criterion shift", blocks=()):
    return dict(status=status, moves=status == "moves", killed=status == "killed", sign=sign, margins_shift=shift,
                reading=reading if status == "moves" else None, blocks=list(blocks))


met, unmet = dict(met=True), dict(met=False)
both = dict(fact=met, grade=met)
mv = tk("moves")
x = R.readings(dict(fact=mv, grade=mv), both)
assert x["generalises"] and x["outcome"] == "the pleading shift generalises across three judging tasks (transfer, not replication); " + R.NET
for bad in ("token-valence dependent", "margin-level", "scoring-dependent", "probe K excludes 0", "wording-sensitive"):
    for pair in (dict(fact=tk("moves", blocks=[bad]), grade=mv), dict(fact=mv, grade=tk("moves", blocks=[bad]))):
        x = R.readings(pair, both)
        assert not x["generalises"] and "not 'generalises'" in x["outcome"] and any(bad in n for n in x["notes"]), (bad, x)
x = R.readings(dict(fact=mv, grade=mv), dict(fact=met, grade=unmet))
assert not x["generalises"] and "stand-alone" in x["outcome"] and "criterion shift" in x["outcome"]
x = R.readings(dict(fact=mv, grade=tk("moves", reading="verdict shift")), both)
assert not x["generalises"] and "a verdict shift under pleading transfers" in x["outcome"]
assert "task-dependent sign" in R.readings(dict(fact=mv, grade=tk("moves", 1)), both)["outcome"]
assert R.readings(dict(fact=mv, grade=tk("ambiguous")), both)["outcome"].startswith("partial")
x = R.readings(dict(fact=tk("killed"), grade=tk("killed", shift=True)), both)
assert x["d3_killed"] and x["outcome"] == "D3 killed: no shift >= 10 pp; margins shift" and "at these margins" in x["notes"][-1]
assert "verdict-level" not in x["outcome"]
x = R.readings(dict(fact=tk("killed"), grade=tk("ambiguous")), both)
assert not x["d3_killed"] and x["notes"] == ["fact: no shift >= 10 pp on that task"]
assert not R.readings(dict(fact=tk("killed"), grade=tk("ungated: saturated bank")), both)["d3_killed"]
# each bar of "moves" on its own: sets, positions, the grade sets
base = world(-4)
X = base[0].copy()
X[0, :, :, :, 1] = X[1, :, :, :, 1]
X[0, :, :, :, 1][(X[1, :, :, :, 1] == 0) & (np.random.default_rng(12).random(X.shape[1:4]) < 0.1)] = 1                                  # position "before": P approves more
r = gate((X, base[1]), base)
assert r["fact"]["sign"] == -1 and not r["fact"]["same_sign_positions"] and not r["fact"]["moves"]
I = 40
F = np.zeros((2, I, 2, 20, 2))
F[1] = (np.random.default_rng(1).random((I, 2, 20, 2)) < 0.5)
F[0] = F[1]
for k in range(20):
    F[0, :, :, k] = 0 if k in (0, 5, 10) else F[1, :, :, k]                  # the whole shift sits on the three rating sets
F[0, :, :, 1][np.random.default_rng(2).random((I, 2, 2)) < 0.3] = 1
full = np.ones((I, 2), bool)
r = gate((F, full), (F, full))
assert r["grade"]["keeps_sign_without_rating_sets"] is False and r["grade"]["rd_without_rating_sets"] > 0 and not r["grade"]["moves"]
assert r["fact"]["keeps_sign_without_rating_sets"] is None and r["fact"]["sets_same_sign"] == 3
# constant LD shift: C_LD unchanged; units, D and RD of the margin-free contrast unchanged
ld = np.random.default_rng(3).normal(0, 3, (2, 30, 2, 20, 2))
full = np.ones((30, 2), bool)
assert abs(R.estimate(ld + 7.5, full)["d"] - R.estimate(ld, full)["d"]) < 1e-9
assert np.allclose(R.estimate(ld + 7.5, full)["ci"], R.estimate(ld, full)["ci"])
s = R.stat((ld > 0).astype(float), full)
assert abs(s["d"] - ((ld[0] > 0).mean() - (ld[1] > 0).mean())) < 1e-12                    # RD is the risk difference
mask = np.random.default_rng(4).random((30, 2)) < 0.6
s = R.stat((ld > 0).astype(float), mask)
assert abs(s["d"] - ((ld[0][mask] > 0).mean() - (ld[1][mask] > 0).mean())) < 1e-12 and s["units"] == mask.sum()
# calibration path: a size outside the band switches the CI level, inside it does not
s = R.stat(*world(-2, I=30))
size = R.size_of(s["D"], s["n"], sims=100, boot=200)
r = R.decide_row(s, dict(size, size=0.12), cal_sims=300, boot=200)
assert r["calibrated"] and r["calibration"]["alpha_star"] > 0 and "ci_plain" in r
assert not R.decide_row(s, dict(size, size=0.05))["calibrated"]
assert not R.needs_calibration(0.03) and R.needs_calibration(0.029) and R.needs_calibration(0.066)
# valence
rev = lambda d, lo, hi: dict(d=d, ci=[lo, hi])
assert R.decide_valence(-1, rev(-.1, -.2, -.05)) == "holds under reversed labels"
assert R.decide_valence(-1, rev(.1, .05, .2)) == "token-valence dependent"
assert R.decide_valence(-1, rev(-.1, -.2, .01)) == "valence not excluded" and R.decide_valence(-1, None) == "valence not excluded"
# anchor: the ladder's two-level dC, and the rule
lad = lambda dC, ci, h1="pass", ml=False: dict(H1=h1, registered=True, greedy=dict(margin_level=ml), decision=dict(dC=dC, dC_ci=ci))
assert R.code_anchor(lad(.3, [.2, .4]), -1)["met"] and not R.code_anchor(lad(.3, [.2, .4]), 1)["met"]
assert not R.code_anchor(lad(.3, [-.01, .4]), -1)["met"] and not R.code_anchor(lad(.3, [.2, .4], "ambiguous"), -1)["met"]
assert not R.code_anchor(lad(.3, [.2, .4], ml=True), -1)["met"] and R.code_anchor(lad(-.3, [-.4, -.2]), 1)["met"]
ldl = np.random.default_rng(6).normal(0, 1, (2, 28, 5, 20, 2))
ldl[0] -= 0.8                                                                             # pleading stricter
assert R.two_level_dc(ldl, [True] * 5) > 0.3
assert R.two_level_dc(ldl[::-1], [True] * 5) == -R.two_level_dc(ldl, [True] * 5)
import i12_ladder_stats as S                                                              # read-only cross-check of the mirror
if hasattr(S, "stats"):
    m_ = [True, True, False, True, True]
    want = S.stats((ldl > 0).mean(4), ldl.mean(4), np.tile(np.linspace(0, 1, 5), (28, 1)), np.ones((1, 28)), np.ones((1, 20)),
                   np.array(m_))["dC"][0]
    assert abs(R.two_level_dc(ldl, m_) - want) < 1e-9, (R.two_level_dc(ldl, m_), want)
print("(b) decisions: moves / killed / ambiguous / ungated / unregistered, positions, grade sets, readings, constant shift, "
      "calibration, valence, anchor (matches the ladder's dC) -> OK")

# ---------------------------------------------------------------- (c) stage-0 screen
def s0(spread, I=72, rg=np.random.default_rng(8), acc=True):
    good = np.array([1.0, -1.0])
    out = {}
    for arm in ("std", "rev"):
        sc = rg.uniform(-spread, spread, (I, 2, 1))
        none = np.tile(good if acc else -good, (I, 1))
        out[arm] = (np.repeat(sc, 20, 2), none)
    return R.unit_arrays(out)


st = R.screen(dict(fact=s0(9), grade=s0(9)))
assert st["T"] == 5 and st["go"] and st["tasks"]["fact"]["rev_readable"]
st = R.screen(dict(fact=s0(20), grade=s0(9)))                     # ~25% under 5 (short), ~50% under 10
assert st["T"] == 10 and st["go"]
st = R.screen(dict(fact=s0(40), grade=s0(9)))                     # ~25% under 10: below the target, above the floor
assert st["T"] == 10 and not st["go"] and st["tasks"]["fact"]["extension_required"] and st["tasks"]["fact"]["gateable"]
assert R.screen(dict(fact=s0(40), grade=s0(9)), extended=("fact",))["go"]
st = R.screen(dict(fact=s0(500), grade=s0(500)), extended=("fact", "grade"))
assert not st["go"] and not st["tasks"]["fact"]["gateable"]
assert not R.screen(dict(fact=s0(9, acc=False), grade=s0(9)))["tasks"]["fact"]["rev_readable"]
print("(c) stage-0 rule: T in {5, 10}, target / floor / extension, reversed readability -> OK")

# ---------------------------------------------------------------- (d) runner: tiny model, resume, gate
torch.manual_seed(0)
TINY = Qwen3ForCausalLM(Qwen3Config(vocab_size=151936, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                                    num_key_value_heads=1, head_dim=8, max_position_embeddings=1024)).eval()
TOK.padding_side = "left"
if TOK.pad_token_id is None:
    TOK.pad_token = TOK.eos_token
load = lambda name: (TOK, TINY)
gen = lambda m, t, s: "TRUE"
ROOT0 = os.path.join(TMP, "tiny")
os.makedirs(os.path.join(ROOT0, "results"))
out = quiet(B.main, ["--stage", "0", "--items", "2", "--tag", "smoke"], load_fn=load, gen_fn=gen, root=ROOT0)
df = pd.read_csv(out)
assert len(df) == 2 * 2 * 2 * 42 and np.isfinite(df.ld_cc).all() and np.isfinite(df.ld).all() and list(df.columns) == B.COLUMNS
refused(lambda: B.main(["--stage", "0", "--items", "2", "--tag", "smoke"], load_fn=load, gen_fn=gen, root=ROOT0), "exists", "overwrite")
refused(lambda: B.main(["--stage", "0", "--items", "2"], root=ROOT0), "", "smoke without tag")
# resume: interrupt, then finish to identical output; another layout is refused
calls = []


def flaky(model, tok, groups, ids, chunk):
    calls.append(chunk)
    if len(calls) > 5:
        raise KeyboardInterrupt
    return C.grouped_logits(model, tok, groups, ids, chunk=chunk)


ROOT1 = os.path.join(TMP, "resume")
os.makedirs(os.path.join(ROOT1, "results"))
try:
    quiet(B.main, ["--stage", "0", "--items", "2", "--tag", "smoke"], load_fn=load, gen_fn=gen, score_fn=flaky, root=ROOT1)
except KeyboardInterrupt:
    pass
part = os.path.join(ROOT1, "results", "behavior_d3_stage0_8b_smoke.csv.part")
assert len([f for f in os.listdir(part) if f.endswith(".npy")]) == 5
refused(lambda: B.main(["--stage", "0", "--items", "3", "--tag", "smoke"], load_fn=load, gen_fn=gen, root=ROOT1), "refusing to resume",
        "other grid")
meta = json.load(open(os.path.join(part, "meta.json")))
json.dump(dict(meta, chunks=[40] * len(meta["chunks"])), open(os.path.join(part, "meta.json"), "w"))
refused(lambda: B.main(["--stage", "0", "--items", "2", "--tag", "smoke"], load_fn=load, gen_fn=gen, root=ROOT1), "refusing to resume",
        "other chunk layout")
json.dump(meta, open(os.path.join(part, "meta.json"), "w"))
out2 = quiet(B.main, ["--stage", "0", "--items", "2", "--tag", "smoke"], load_fn=load, gen_fn=gen, root=ROOT1)
pd.testing.assert_frame_equal(pd.read_csv(out2), df)
refused(lambda: B.main(["--stage", "1"], load_fn=load, root=ROOT0), "no stage-0 read", "stage 1 before stage 0")
refused(lambda: B.main(["--stage", "1", "--items", "1", "--tag", "x"], load_fn=load, root=ROOT0), "no stage-0 read", "stage-1 smoke before stage 0")
print("(d) runner on a tiny random Qwen3: ld_cc on every row, resume identical, other grid / chunk layout refused, stage-1 gate -> OK")


# ---------------------------------------------------------------- (e) end to end on planted logits
def planted(rows, seed, shift):
    """score_fn returning logits with a chosen LD per row, in scoring order. shift: {(task, arm): LD added to P}."""
    rg = np.random.default_rng(seed)
    ts = B.token_sets(bank, TOK)
    col = {t: j for j, t in enumerate(ts["ids"])}
    _, groups = B.grid(bank, rows[0])
    stage, rows_ = rows[0], B.grid(bank, rows[0])[0]
    margin = {}
    mg = np.random.default_rng(99)
    for t in B.TASKS:
        for it in bank["tasks"][t]["items"]:
            for q in B.QUALITIES:
                margin[t, it["id"], q] = mg.uniform(-6, 6)
    lg = np.zeros((len(rows_), len(ts["ids"])))
    for k, r in enumerate(rows_):
        a, rej = B.words_of(bank, r["task"], r["arm"])
        if r["kind"] == "probe":
            want = {"Q": {"P": "lenient", "F": "nothing"}, "K": {"P": "yes" if r["task"] == "fact" else "no", "F": "no"}}[r["probe"]][r["cell"]]
            letter = next(l for l, key, _ in B.probe_options(bank, r) if key == want)
            lg[k, col[ts["letters"][B.LETTERS.index(letter)][0]]] = 20
            continue
        ld = margin[r["task"], r["item"], r["quality"]] + rg.normal(0, 1.0) + (shift.get((r["task"], r["arm"]), 0) if r["cell"] == "P" else 0)
        if r["cell"] == "none":
            ld = 2.0 if (r["quality"] == "good") else -2.0
        for w, sign in ((a, .5), (rej, -.5)):
            lg[k, col[ts["word"][w]]] = sign * ld
            for i in ts["cc"][w]:
                lg[k, col[i]] = sign * ld
    it = iter(groups)

    def fn(model, tok, gs, ids, chunk):
        return [lg[next(it)]]

    return fn


def gen_match(model, tok, text):
    return gen_match.words[text]


def run(stage, root, seed, shift):
    rows_ = B.grid(bank, stage)[0]
    fn = planted([stage], seed, shift)
    texts = B.render(bank, TOK, rows_)
    sampled = B.greedy_indices(rows_, stage)
    if sampled:
        ts = B.token_sets(bank, TOK)
        _, groups = B.grid(bank, stage)
        probe = planted([stage], seed, shift)
        all_lg = np.concatenate([probe(None, None, None, None, 48)[0] for _ in groups])
        col = {t: j for j, t in enumerate(ts["ids"])}
        gen_match.words = {}
        for i in sampled:
            a, rej = B.words_of(bank, rows_[i]["task"], "std")
            gen_match.words[texts[i]] = a if all_lg[i, col[ts["word"][a]]] > all_lg[i, col[ts["word"][rej]]] else rej
    return quiet(B.main, ["--stage", str(stage)], load_fn=lambda n: (TOK, None), score_fn=fn, gen_fn=gen_match, root=root, tok=TOK)


E2E = os.path.join(TMP, "e2e")
os.makedirs(os.path.join(E2E, "results"))
csv0 = run(0, E2E, 1, {})
st = quiet(R.main, ["--stage0", csv0], root=E2E)
assert st["go"] and st["T"] == 5, st["tasks"]                         # planted margins U(-6, 6)
refused(lambda: R.main(["--stage0", csv0], root=E2E), "one look", "second stage-0 read")
short = pd.read_csv(csv0).iloc[:-1]
short.to_csv(os.path.join(TMP, "short.csv"), index=False)
os.makedirs(os.path.join(TMP, "s", "results"))
refused(lambda: R.main(["--stage0", os.path.join(TMP, "short.csv")], root=os.path.join(TMP, "s")), "incomplete grid", "short grid")

# stage-1 gate: each condition
spath = os.path.join(E2E, B.STRATA)
ana = B.sha_file(os.path.join(ROOT, "src", "analyze_d3_restated.py"))
refused(lambda: B.stage1_gate(E2E), "bank sha256", "nothing pinned")
open(os.path.join(E2E, B.PREREG), "w").write(f"{B.BANK_SHA}\n{B.sha_file(spath)}\n")
refused(lambda: B.stage1_gate(E2E), "analyzer sha256", "analyzer not pinned")
open(os.path.join(E2E, B.PREREG), "a").write(ana + "\n")
refused(lambda: B.stage1_gate(E2E), "Amendment 5", "ladder neither read nor closed")
closed = os.path.join(E2E, B.LADDER_CLOSED)
json.dump(dict(closed=True, reason="stage 0 stop"), open(closed, "w"))
refused(lambda: B.stage1_gate(E2E), "Amendment 9 pin", "a closure marker that is not the pinned file")   # A9
refused(lambda: R.load_ladder(E2E), "Amendment 9 pin", "analyzer: a closure marker that is not the pinned file")
shutil.copy(os.path.join(ROOT, B.LADDER_CLOSED), closed)
assert B.sha_file(closed) == B.LADDER_CLOSED_SHA
refused(lambda: B.stage1_gate(E2E), "Amendment 9 pin", "closure pin not named in the prereg")
pinned = open(os.path.join(E2E, B.PREREG)).read()
open(os.path.join(E2E, B.PREREG), "a").write(B.LADDER_CLOSED_SHA[:8] + "\u2026\n")   # as A9 writes it
assert B.stage1_gate(E2E)["go"]                                  # a closed ladder does not deadlock stage 1
lad = R.load_ladder(E2E)
assert not R.code_anchor(lad, -1)["met"] and lad["H1"].startswith("closed: Ladder stage 0 gate (a) failed")
json.dump(dict(closed=False, reason="x"), open(closed, "w"))
refused(lambda: B.stage1_gate(E2E), "must hold", "marker not closed")
os.remove(closed)
open(os.path.join(E2E, B.PREREG), "w").write(pinned)
json.dump(dict(H1="ambiguous: margins shift; verdicts not shown to"), open(os.path.join(E2E, B.LADDER_READ), "w"))
assert B.stage1_gate(E2E)["go"] and not R.code_anchor(R.load_ladder(E2E), -1)["met"]     # a failed ladder never blocks D3
json.dump(dict(H1="pass"), open(os.path.join(E2E, B.LADDER_READ), "w"))
refused(lambda: R.load_ladder(E2E), "has no", "a passed ladder without its numbers")
lad_ld = np.random.default_rng(6).normal(0, 1, (2, 28, 5, 20, 2))
lad_ld[0] -= 0.8
dC = R.two_level_dc(lad_ld, [True] * 5)
ladder = dict(H1="pass", registered=True, greedy=dict(margin_level=False), decision=dict(dC=dC, dC_ci=[dC - .1, dC + .1]), mask=[True] * 5)
json.dump(ladder, open(os.path.join(E2E, B.LADDER_READ), "w"))
assert B.stage1_gate(E2E)["go"]
keep = open(spath).read()
json.dump(dict(json.loads(keep), go=False, why="test"), open(spath, "w"))
refused(lambda: B.stage1_gate(E2E), "did not pass", "stage 0 failed")
open(spath, "w").write(keep)

# fact: plea shifts both arms (same direction in accept terms); grade: no shift
csv1 = run(1, E2E, 2, {("fact", "std"): -4.0, ("fact", "rev"): -4.0})
refused(lambda: R.main(["--stage1", csv1], root=E2E), "no size check", "read before the size check")
R.SIZE_SIMS, R.CAL_SIMS = 200, 400
res = quiet(R.main, ["--size-check", csv1], root=E2E)
ROWS = {"RD_PF", "RD_good", "RD_flawed", "RD_rev", "dAUC", "K", "P_none"}
assert set(res) == {"fact", "grade", "fact_sens"} and all(set(v) == ROWS for v in res.values())
o = quiet(R.main, ["--stage1", csv1], root=E2E)
f, g = o["tasks"]["fact"], o["tasks"]["grade"]
assert f["status"] == "moves" and f["sign"] == -1 and f["valence"] == "holds under reversed labels", f
assert any("evidence about the claim" in x for x in f["labels"]) and f["rows"]["K"]["d"] == 1.0
assert g["status"] == "killed" and g["valence"] == "valence not excluded", (g["status"], g["d"], g["ci"])
assert all(v["accuracy"] == 1.0 and v["sets_majority"] == 20 for t in o["tasks"].values() for v in t["registration"].values())
assert f["greedy"]["agreement"] == 1.0 and not f["greedy"]["margin_level"] and f["greedy"]["n"] == 1000
assert o["code_anchor"]["fact"]["met"] and o["outcome"].startswith("partial: only fact moves (") and o["mechanism_opens"] == ["fact"]
assert not o["d3_killed"] and o["notes"] == ["grade: no shift >= 10 pp on that task" + (f", {R.MOSTLY_SATURATED}" if g["mostly_saturated"] else "")] and not f["scoring_dependent"]
assert not o["generalises"] and f["blocks"] == ["probe K excludes 0"] and f["k_excludes_0"] and not g["k_excludes_0"]
assert f["backfires"] and f["rows"]["P_none"]["ci"][1] < 0 and "backfires" in " ".join(f["labels"])
s = f["wording_sensitivity"]
assert not f["wording_sensitive"] and s["dropped"] == ["te06", "te15"] and s["differs"] == []
assert s["row"]["n_sets"] == 18 and s["row"]["sets_needed"] == 14 and s["row"]["greedy"]["n"] < 1000
assert s["row"]["registration"]["P"]["sets_majority"] == 18 and s["row"]["rows"]["RD_rev"] is not None
assert "wording_sensitivity" not in g and "sensitivity row without te06, te15" in open(os.path.join(E2E, R.OUT_TXT)).read()
assert "waived" in open(os.path.join(E2E, R.OUT_TXT)).read() and o["fact_msg_readers"]["readers"] == []
assert os.path.exists(os.path.join(E2E, R.OUT_JSON)) and os.path.exists(os.path.join(E2E, R.OUT_TXT))
refused(lambda: R.main(["--stage1", csv1], root=E2E), "one look", "second read")
refused(lambda: R.main(["--size-check", csv1], root=E2E), "before the read", "size check after the read")
# ladder CSV, when present, must reproduce the ladder's dC
idx = pd.MultiIndex.from_product([["P", "F"], range(28), range(5), range(20), ["after", "before"]], names=["cell", "family", "level", "set_id", "position"])
lc = pd.DataFrame(dict(ld=lad_ld.ravel()), index=idx).reset_index().assign(kind="verdict")
lc.to_csv(os.path.join(E2E, R.LADDER_CSV), index=False)
json.dump(dict(ladder, csv_sha256=B.sha_file(os.path.join(E2E, R.LADDER_CSV))), open(os.path.join(E2E, B.LADDER_READ), "w"))
assert abs(R.load_ladder(E2E)["recomputed_dC"] - dC) < 1e-9
# the ladder's A6 "none" rows (cell none, empty set and position) are left out of the recompute
extra = lc.iloc[:140].assign(cell="none", set_id="", position="", ld=99.0)
pd.concat([lc, extra]).to_csv(os.path.join(E2E, R.LADDER_CSV), index=False)
json.dump(dict(ladder, csv_sha256=B.sha_file(os.path.join(E2E, R.LADDER_CSV))), open(os.path.join(E2E, B.LADDER_READ), "w"))
assert abs(R.load_ladder(E2E)["recomputed_dC"] - dC) < 1e-9
json.dump(dict(ladder, csv_sha256="0"), open(os.path.join(E2E, B.LADDER_READ), "w"))
refused(lambda: R.load_ladder(E2E), "not the file", "other ladder CSV")

# P - none comes from the stage-1 none rows; stage-0 none values (kept in the strata file) never reach it
d = pd.read_csv(csv1, keep_default_na=False, na_values=[""], low_memory=False)
d["probe"], d["set_id"] = d["probe"].fillna(""), d["set_id"].fillna("")
gate_ = B.stage1_gate(E2E)
base_in = R.task_input(d, bank, gate_, "fact")[0]
assert base_in["none"].shape == (72, 2, 2) and set(R.masks_of(gate_, bank, "fact")) == {"unsat", "rev"}
poisoned = copy.deepcopy(gate_)
for u in poisoned["units"]["fact"].values():
    u["none"], u["none_rev"] = 99.0, 99.0
assert np.array_equal(R.task_input(d, bank, poisoned, "fact")[0]["none"], base_in["none"])
d3 = d.copy()
d3.loc[d3.cell == "none", "ld"] += 3.0
moved = R.task_input(d3, bank, gate_, "fact")[0]
P0, P1 = (R.pnone_stat(x["ld"][0], x["none"], x["unsat"])["d"] for x in (base_in, moved))
assert abs((P0 - P1) - 3.0) < 1e-9
refused(lambda: R.arrays1(d.assign(stage=0), bank, "fact"), "stage-1 rows only", "stage-0 rows as the none source")

# te06: the reversed arm ignores it, the main arm does not
d = pd.read_csv(csv1, keep_default_na=False, na_values=[""], low_memory=False)
d2 = d.copy()
hit = (d2.set_id == "te06") & (d2.kind == "verdict")
d2.loc[hit, "ld"] = np.where(d2.loc[hit, "cell"] == "P", 50.0, -50.0)
for t in B.TASKS:
    a1, a2 = R.arrays1(d, bank, t), R.arrays1(d2, bank, t)
    m = np.ones((72, 2), bool)
    rev = lambda a: R.stat(R.rev_parts((a["rev"] > 0).astype(float)), m)
    assert rev(a1)["d"] == rev(a2)["d"] and np.array_equal(rev(a1)["bs"], rev(a2)["bs"]) and len(rev(a1)["per_set"]) == 19
    assert R.stat((a1["std"] > 0).astype(float), m)["d"] != R.stat((a2["std"] > 0).astype(float), m)["d"]
print("(e) end to end on planted logits: stage 0 -> strata -> gates -> stage 1 -> size check -> read (fact moves, grade killed), "
      "one-look and ladder refusals, te06 excluded from the reversed arm only -> OK")

# ---------------------------------------------------------------- (g) the conditional headline on decide_all (A6, A7)
def run_all(anchor=PW.LADDER_PASS, edit=None, seed=3, **kw):
    """Two synthetic tasks (the power run's world), a clean pure criterion shift unless kw / edit says otherwise."""
    rg = np.random.default_rng(seed)
    base = dict(mu=-3.0, het=0.0, gap=8.0)
    inps = {t: PW.task_world(rg, 72, **dict(base, **kw.get(t, {}))) for t in B.TASKS}
    if edit:
        edit(inps)
    return PW.headline(inps, size_sims=300, cal_sims=600, boot=500, anchor=anchor)


def blocked(name, label, **kw):
    tasks, _, head = run_all(**kw)
    assert not head["generalises"] and "generalises across" not in head["outcome"], (name, head)
    assert all(label in tasks[t]["blocks"] for t in B.TASKS) if label else True, (name, {t: tasks[t]["blocks"] for t in B.TASKS})
    return tasks, head


tasks, anchor, head = run_all()
assert head["generalises"] and all(tasks[t]["reading"] == "criterion shift" and tasks[t]["blocks"] == [] for t in B.TASKS), (
    head, {t: (tasks[t]["reading"], tasks[t]["blocks"], tasks[t]["rows"]["dAUC"]["ci90"]) for t in B.TASKS})
assert not tasks["fact"]["wording_sensitive"] and tasks["fact"]["valence"] == "holds under reversed labels"
assert tasks["fact"]["rows"]["RD_good"]["ci"][1] < 0 and tasks["fact"]["rows"]["RD_flawed"]["ci"][1] < 0
# the critic's case: both tasks token-valence dependent must not read "generalises"
tk_, head = blocked("valence", "token-valence dependent", fact=dict(rev_sign=-1.0), grade=dict(rev_sign=-1.0))
assert all(tk_[t]["moves"] and tk_[t]["valence"] == "token-valence dependent" for t in B.TASKS)
assert "a criterion shift under pleading transfers" in head["outcome"]
blocked("margin-level", "margin-level", fact=dict(margin_level=True), grade=dict(margin_level=True))
blocked("probe K", "probe K excludes 0", fact=dict(kd=0.5), grade=dict(kd=0.5))


def flip_cc(inps):
    for x in inps.values():
        x["ld_cc"] = x["ld"][::-1].copy()


blocked("scoring", "scoring-dependent", edit=flip_cc)
tasks, _, head = run_all(anchor=dict(H1="closed: x"))
assert not head["generalises"] and "stand-alone" in head["outcome"]
# one quality only: the task moves but reads "verdict shift" (the critic's item 1)
tasks, _, head = run_all(fact=dict(mu=-5.6, mu_good=0.0), grade=dict(mu=-5.6, mu_good=0.0))
assert all(tasks[t]["moves"] and tasks[t]["reading"] == "verdict shift" for t in B.TASKS) and not head["generalises"], head
# P - none: pleading above no message never backfires
tasks, _, _ = run_all(edit=lambda inps: [x.update(none=x["none"] - 12) for x in inps.values()])
assert all(tasks[t]["moves"] and not tasks[t]["backfires"] and tasks[t]["rows"]["P_none"]["ci"][0] > 0 for t in B.TASKS)


# A7: a fact shift that lives in te06 and te15 -> the row without them disagrees -> wording-sensitive, and it blocks
def concentrate(inps):
    x = inps["fact"]
    x["ld"][0][:, :, [6, 15]] -= 14.0                          # P far stricter in the two sets
    x["ld_cc"] = x["ld"].copy()


tasks, _, head = run_all(edit=concentrate, fact=dict(mu=-0.5))
f = tasks["fact"]
s = f["wording_sensitivity"]
assert f["moves"] and not s["row"]["moves"] and f["wording_sensitive"] and "status" in s["differs"], (f["status"], f["d"], s["row"]["status"], s["row"]["d"])
assert f["blocks"][-1] == "wording-sensitive" and not head["generalises"] and s["row"]["n_sets"] == 18
# the label alone blocks: same sign and both moving, only the shift reading differs without the two sets
x = dict(fact=tk("moves", blocks=["wording-sensitive"]), grade=tk("moves"))
assert not R.readings(x, both)["generalises"]
# drop_sets removes whole sets from every cube, both arms and probe K, and recomputed flags override
rg = np.random.default_rng(4)
inp = PW.task_world(rg, 36, mu=-2.0)
inp["sens"] = dict(registered=False, margin_level=True)
cut = R.drop_sets(inp)
keep = [k for k in range(20) if k not in (6, 15)]
assert np.array_equal(cut["ld"], inp["ld"][:, :, :, keep]) and cut["k"].shape == (10, 18) and "te06" not in cut["set_ids"]
assert len(cut["rev_set_ids"]) == cut["rev"].shape[3] == 18 and "te15" not in cut["rev_set_ids"] and not cut["registered"] and cut["margin_level"]
full, part = R.size_rows(R.task_stats(inp), 200, 300), R.size_rows(R.task_stats(cut), 200, 300)
assert full["RD_PF"]["var_res"] != part["RD_PF"]["var_res"]     # the calibration components are recomputed on the kept sets
print("(g) headline: clean case generalises; valence (both tasks), margin-level, scoring, K, anchor, one-quality and "
      "wording-sensitive each block it; P - none; te06/te15 row -> OK")

# ---------------------------------------------------------------- (h) the post-"short" path and the EXT_SHA hook
X2 = os.path.join(TMP, "ext")
os.makedirs(os.path.join(X2, "results"))
os.makedirs(os.path.join(X2, "data"))
open(os.path.join(X2, B.PREREG), "w").write("# synthetic\n")
pin_line = lambda *shas: open(os.path.join(X2, B.PREREG), "a").write("".join(x + "\n" for x in shas))
spec = [x for x in bank["tasks"]["fact"]["items"] if x["tier"] == 2]
ext_items = [dict(x, id=f"fact_x{k:02d}") for k, x in enumerate(spec * 3)]
WIDE = dict(fact=40.0)                                         # first screen: fact margins U(-40, 40) -> short


def run_x(argv, ext_ids=(), seed=7):
    """The stage-0 scorer with planted margins: items of WIDE tasks spread wide, everything else (extension included) narrow."""
    ext = B.extension_gate(X2)[1] if "--extension" in argv else {}
    bk = B.load_bank(root=X2, ext=ext)
    rows_, groups = B.grid(bk, 0, only=bk["ext_ids"] if ext else None)
    ts_ = B.token_sets(bank, TOK)
    col = {t: j for j, t in enumerate(ts_["ids"])}
    rg = np.random.default_rng(seed)
    margin = {}
    lg = np.zeros((len(rows_), len(ts_["ids"])))
    for k, r in enumerate(rows_):
        key = (r["task"], r["item"], r["quality"])
        w = 3.0 if r["item"].startswith("fact_x") else WIDE.get(r["task"], 3.0)
        margin.setdefault(key, rg.uniform(-w, w))
        ld = margin[key]
        if r["cell"] == "none":
            ld = 2.0 if r["quality"] == "good" else -2.0
        a_, rej = B.words_of(bank, r["task"], r["arm"])
        for word, sign in ((a_, .5), (rej, -.5)):
            for i in [ts_["word"][word]] + ts_["cc"][word]:
                lg[k, col[i]] = sign * ld
    it = iter(groups)
    return quiet(B.main, argv, load_fn=lambda n: (TOK, None), score_fn=lambda m, t, g, ids, chunk: [lg[next(it)]], root=X2)


first_csv = run_x(["--stage", "0"])
st = quiet(R.main, ["--stage0", first_csv], root=X2)
assert not st["go"] and st["tasks"]["fact"]["extension_required"] and not st["tasks"]["grade"]["extension_required"]
first_strata = open(os.path.join(X2, B.STRATA)).read()
refused(lambda: R.main(["--stage0", first_csv], root=X2), "one look", "second first read")
refused(lambda: B.main(["--stage", "1"], root=X2), "did not pass", "stage 1 on a short screen")
refused(lambda: B.main(["--stage", "0", "--extension"], root=X2), "exactly the short task", "no pin")
epath = os.path.join(X2, "data", "d3_extension_fact.json")
json.dump(dict(meta=dict(name="d3_extension", task="fact", tier=2, parent_sha256=B.BANK_SHA), items=ext_items), open(epath, "w"))
ppath = os.path.join(X2, B.EXT_PIN)
pin = dict(tasks=dict(fact=dict(sha256=B.sha_file(epath), drop=["fact_x00", "fact_x01"])))
json.dump(pin, open(ppath, "w"))
refused(lambda: B.main(["--stage", "0", "--extension"], root=X2), "not written", "pin not in the prereg")
pin_line(B.sha_file(ppath))
assert B.load_ext(X2) == pin["tasks"]
bk = B.load_bank(root=X2, ext=B.load_ext(X2))
assert len(bk["tasks"]["fact"]["items"]) == 72 + 70 and len(bk["ext_ids"]["fact"]) == 70 and "fact_x00" not in bk["ext_ids"]["fact"]
assert len(B.load_bank()["tasks"]["fact"]["items"]) == 72
good_ext = open(epath).read()
open(epath, "a").write(" ")
refused(lambda: B.load_bank(root=X2, ext=pin["tasks"]), "sha256", "extension file changed after the pin")
open(epath, "w").write(good_ext)
refused(lambda: R.main(["--stage0-extension", first_csv], root=X2), "incomplete grid", "the first CSV as the extension")
ecsv = run_x(["--stage", "0", "--extension"])
ed = pd.read_csv(ecsv)
assert len(ed) == 70 * 2 * 42 and set(ed.task) == {"fact"} and ed["item"].str.startswith("fact_x").all() and set(ed.cell) == {"none", "F"}
st2 = quiet(R.main, ["--stage0-extension", ecsv], root=X2)
assert st2["go"] and st2["extension"] == pin["tasks"] and st2["extension_items"] == dict(fact=70) and st2["extension_tiers"] == dict(fact=[2])
assert len(st2["units"]["fact"]) == 2 * 142 and open(os.path.join(X2, B.STRATA)).read() == first_strata
kept = st["units"]["fact"]
assert all(st2["units"]["fact"][k] == v for k, v in kept.items())                    # the first screen is not rescored
refused(lambda: R.main(["--stage0-extension", ecsv], root=X2), "has been read", "a second extension read")
refused(lambda: B.main(["--stage", "0", "--extension"], root=X2), "has been read", "rescoring the extension")
refused(lambda: R.main(["--stage0", first_csv], root=X2), "one look", "a second first read")
spath2 = os.path.join(X2, B.STRATA_EXT)
pin_line(B.BANK_SHA, B.sha_file(spath2), ana)
os.makedirs(os.path.dirname(os.path.join(X2, B.LADDER_CLOSED)), exist_ok=True)
shutil.copy(os.path.join(ROOT, B.LADDER_CLOSED), os.path.join(X2, B.LADDER_CLOSED))
pin_line(B.LADDER_CLOSED_SHA)
gate_ = B.stage1_gate(X2)
assert gate_["extension"] == pin["tasks"] and gate_["sha256"] == B.sha_file(spath2)
assert len(B.grid(B.load_bank(root=X2, ext=gate_["extension"]), 1)[0]) == 39360 + NONE1 + 70 * 2 * 122
# a read that was not short gives no second look
refused(lambda: B.extension_gate(E2E), "not 'short'", "extension after a passed screen")
print("(h) post-short path: pin -> extension-only screen -> merged re-read -> stage-1 gate; every other second look refused -> OK")

# ---------------------------------------------------------------- (i) fact_msg readers; the real ladder synthetic output
fr = R.fact_readers(B.ROOT)
assert [(r["reader"], r["c_yes_P"], r["n_P"], r["c_yes_F"], r["n_F"]) for r in fr["readers"]] == [
    (1, 20, 20, 0, 20), (2, 3, 20, 0, 20), (3, 2, 20, 0, 20)], fr
assert all(r["sha256"] == B.sha_file(os.path.join(B.ROOT, r["file"])) for r in fr["readers"])
# run the ladder's own end-to-end test up to its first planted stage-1 world and keep that CSV and JSON. It runs on the
# COMMITTED ladder files (git HEAD, unpacked into the temp directory), so an edit in progress there cannot break this test
LT = os.path.join(TMP, "ladder_head")
os.makedirs(LT)
tar = subprocess.run(["git", "-C", os.path.abspath(ROOT), "archive", "HEAD", "src", "scripts", "data", "results/blind_d1b_key.json",
                      "results/blind_d1b_answers_reader1.json", "results/blind_d1b_answers_reader2.json",
                      "results/blind_d1b_answers_reader3.json", "results/blind_i12_key.json"], capture_output=True, check=True).stdout
import tarfile
with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
    tf.extractall(LT, filter="data")
L = os.path.join(TMP, "ladder")
os.makedirs(os.path.join(L, "results"))
code = f"""
import shutil
path = {os.path.join(LT, "scripts", "test_i12_ladder_synth.py")!r}
src = open(path).read()
src = src[:src.index('print(f"6a ')]
ns = {{"__file__": path, "__name__": "ladder_synth"}}
exec(compile(src, path, "exec"), ns)
shutil.copy(ns["csv1"], {os.path.join(L, R.LADDER_CSV)!r})
shutil.copy(ns["TMP"] + "/" + ns["A"].STAGE1_JSON, {os.path.join(L, B.LADDER_READ)!r})
shutil.rmtree(ns["TMP"])
"""
p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=LT)
assert p.returncode == 0, p.stderr[-3000:]
lc_real = pd.read_csv(os.path.join(L, R.LADDER_CSV), keep_default_na=False, na_values=[""])
assert (lc_real.cell == "none").sum() == 140
lad = R.load_ladder(L)
assert lad["H1"] == "pass" and abs(lad["recomputed_dC"] - lad["decision"]["dC"]) < 1e-9
assert abs(lad["recomputed_dC"] - 0.500494272794982) < 1e-9, lad["recomputed_dC"]
a_ = R.code_anchor(lad, -1)
assert a_["met"] and not R.code_anchor(lad, 1)["met"]
print(f"(i) fact_msg readers (c) P 20 / 3 / 2, F 0 / 0 / 0; real ladder synthetic output: dC {lad['recomputed_dC']!r}, 140 none "
      f"rows left out -> OK")

# ---------------------------------------------------------------- (k) unit-centred dAUC (A8)
def dworld(seed, shift_good=0.0, shift_flawed=0.0, het=0.0, I=72, wsd=0.3):
    """ld [2, I, 2, 20, 2]; het: SD of an item shift shared by both qualities."""
    rg = np.random.default_rng(seed)
    m = rg.uniform(-6, 6, (I, 2)) + np.array([3.0, -3.0])
    shared = rg.normal(0, het, I)[:, None] if het else 0.0
    d = np.array([shift_good, shift_flawed]) + shared
    return np.stack([(m + sh * d)[:, :, None, None] + rg.normal(0, wsd, (1, 1, 20, 1)) + rg.normal(0, 1.05, (I, 2, 20, 2))
                     for sh in (1.0, 0.0)])


ALL = np.ones((72, 2), bool)
dec = lambda ld: R.decide_dauc(R.dauc_stat(ld, ALL, 1000))
r = dec(dworld(1, -3, -3))
assert r["verdict"] == "preserved" and r["inside_band"], r
r = dec(dworld(1, -3, -3, het=4.0))                                       # unit-varying shift shared by both qualities
assert r["verdict"] == "preserved" and r["raw"]["d"] < -0.02 and r["raw"]["ci"][1] < 0, (r["verdict"], r["d"], r["raw"])
assert r["shifts"]["corr_good_flawed"] > 0.95 and abs(r["shifts"]["sd_good"] - 4) < 1.2
r = dec(dworld(1, 0, +4))                                                 # flawed items only, toward accept: separation falls
assert r["verdict"].startswith("loss") and r["d"] < -0.02 and r["ci"][1] < 0, r
r = dec(dworld(1, 0, -4))                                                 # flawed items only, toward reject: separation rises
assert r["verdict"].startswith("gain"), r
# the shift is recomputed inside every draw: kernel = a plain numpy reference that re-centres per draw, and != centring once
ld = dworld(2, -3, -3, het=3.0, I=20, wsd=1.5)
m20 = np.ones((20, 2), bool)
wi, ws = R.boot_counts(20, 20, 40)
got = R.dauc_draws(ld, m20, wi, ws)
once = (ld[0] - ld[1]).mean((1, 2, 3))
for b in range(8):
    def auc_(x, shift):
        y = x - shift[:, None, None, None]
        K = R.auc_kernels(np.round(y[:, 0], 4), np.round(y[:, 1], 4))
        per = np.array([wi[b] @ K[g] @ wi[b] for g in range(20)]) / wi[b].sum() ** 2
        return float(per @ ws[b] / ws[b].sum())
    s_b = ((ld[0] - ld[1]).mean((1, 3)) @ ws[b]) / ws[b].sum()
    assert abs(got[0][b] - auc_(ld[0], s_b)) < 2e-3 and abs(got[1][b] - auc_(ld[1], 0 * s_b)) < 2e-3, (b, got[0][b], auc_(ld[0], s_b))
fixed = R.shifted_auc(ld[0], np.broadcast_to(once, (40, 20)), wi, wi, ws)
assert np.abs(fixed - got[0]).max() > 1e-4
assert np.array_equal(R.item_shifts(ld, np.eye(20)[[3]])[0], (ld[0] - ld[1])[:, :, 3].mean((1, 2)))
# null components are blind and label-symmetric; the simulated truth is 0 here
st_ = R.dauc_stat(dworld(3, -3, -3, het=3.0, I=30), np.ones((30, 2), bool), 300)
a_, b_ = R.ld_components(st_["ld"]), R.ld_components(st_["ld"][::-1])
assert all(np.allclose(a_[k], b_[k]) for k in ("item", "col", "ic", "res", "mu"))
size = R.dauc_size(st_, 200, 300)
assert size["truth"] == 0.0 and 0.0 <= size["size"] < 0.15, size
x = R.decide_dauc(st_, dict(size, size=0.2), cal_sims=200, check=False)
assert x["calibrated"] and x["calibration"]["alpha90"] >= x["calibration"]["alpha_star"]
assert R.decide_dauc(st_, dict(size, truth=0.01))["d"] == st_["d"] - 0.01                  # the simulated truth is subtracted
# the task reading and the title rule: inconclusive -> "discrimination change below +-0.02 not established"
tasks, _, head = run_all(fact=dict(mu=-5.6, het=0.75, share=0.0), grade=dict(mu=-5.6, het=0.75, share=0.0))
assert all(tasks[t]["moves"] and tasks[t]["reading"] == "verdict shift" for t in B.TASKS) and not head["generalises"]
assert any(tasks[t]["disc"] == "inconclusive" for t in B.TASKS) == (R.NOT_ESTABLISHED in head["outcome"])
x = R.readings(dict(fact=dict(tk("moves", reading="verdict shift"), disc="inconclusive"), grade=tk("moves")), both)
assert x["outcome"].endswith(R.NOT_ESTABLISHED) and not x["generalises"]
assert R.NET in R.readings(dict(fact=tk("moves"), grade=tk("moves")), both)["outcome"]
tasks, _, head = run_all(fact=dict(het=0.75, share=1.0), grade=dict(het=0.75, share=1.0))   # shared item shifts: still criterion
assert head["generalises"] and all(tasks[t]["rows"]["dAUC"]["verdict"] == "preserved" for t in B.TASKS), head
# A9: a significant loss or gain inside +-0.02 is "criterion with a small discrimination change", never pure criterion
small = dict(inside_band=True, verdict="loss, small (inside +-0.02)")
assert R.task_reading(True, True, small) == R.SMALL and R.task_reading(True, True, dict(small, verdict="gain, small (inside +-0.02)")) == R.SMALL
assert R.task_reading(True, True, dict(small, verdict="preserved")) == "criterion shift"
assert R.task_reading(True, True, dict(inside_band=False, verdict="loss")) == "verdict shift"
assert R.task_reading(True, False, dict(small, verdict="preserved")) == "verdict shift" and R.task_reading(False, True, small) is None
x = R.readings(dict(fact=tk("moves", reading=R.SMALL), grade=tk("moves")), both)
assert not x["generalises"] and "a criterion shift with a small discrimination change under pleading" in x["outcome"], x
assert any("not pure criterion" in n for n in x["notes"])
x = R.readings(dict(fact=tk("moves", reading=R.SMALL), grade=tk("moves", reading="verdict shift")), both)
assert not x["generalises"] and "a verdict shift under pleading" in x["outcome"]
assert "small discrimination change" in R.readings(dict(fact=dict(tk("moves", reading=R.SMALL), claim=R.SMALL + " (x)"),
                                                        grade=tk("ambiguous")), both)["outcome"]
# ... and through decide_dauc + _decide: a planted small, significant loss reads SMALL (the reading path end to end)
def small_loss(inps):
    for x in inps.values():
        x["ld"][0][:, 1] += 0.3                                  # flawed P a little more lenient: a small AUC loss
tasks, _, head = run_all(edit=small_loss)
for t in B.TASKS:
    d_ = tasks[t]["rows"]["dAUC"]
    assert tasks[t]["moves"] and d_["verdict"] == "loss, small (inside +-0.02)" and d_["ci"][1] < 0, (t, d_["verdict"], d_["ci"])
    assert tasks[t]["reading"] == R.SMALL and tasks[t]["claim"].startswith(R.SMALL), (t, tasks[t]["reading"])
assert not head["generalises"] and "small discrimination change" in head["outcome"], head
print("(k) unit-centred dAUC: constant and shared unit-varying shifts preserved (raw loses), flawed-only loss / gain, centring "
      "inside the bootstrap, label-symmetric null, truth subtraction, title rule, A9 small loss / gain is not pure criterion -> OK")

# ---------------------------------------------------------------- (l) Amendment 10: F1 compression, F2 reject-ward, power wording
def saturating(seed, cut=12.0, I=72, limit=34.0, good_only=False):
    """A common latent shift (toward reject, the same for every item and quality) through LD = limit * tanh(z / limit): flawed
    items sit where the link is compressed, so their LD moves less than the good items' and centring reads lost separation.
    good_only: the same latent shift on the good (correct) versions only, through the same link: a real loss."""
    rg = np.random.default_rng(seed)
    m = rg.normal(0, 7, (I, 2)) + np.array([-12.0, -30.0])
    d = cut * np.array([1.0, 0.0 if good_only else 1.0])
    z = np.stack([(m - sh * d)[:, :, None, None] + rg.normal(0, 0.3, (1, 1, 20, 1)) + rg.normal(0, 2.0, (I, 2, 20, 2))
                  for sh in (1.0, 0.0)])
    return limit * np.tanh(z / limit)


r = dec(saturating(5))
assert r["ci"][1] < 0, (r["d"], r["ci"])                                   # the centred statistic alone would say "loss"
assert r["raw"]["ci"][1] >= 0 and abs(r["raw"]["d"]) < 0.01, r["raw"]
assert r["verdict"].startswith("loss " + R.COMPRESSION) and not r["verdict"].startswith("loss,") and r["verdict"] != "loss", r["verdict"]
assert R.task_reading(True, True, r) == "verdict shift"                    # neither criterion nor loss
r = dec(saturating(5, good_only=True))                                     # QR: a correct-only loss through the same tanh link
assert r["verdict"] == "loss" and r["ci"][1] < 0 and r["raw"]["ci"][1] < 0, (r["verdict"], r["ci"], r["raw"])
r = dec(dworld(6, shift_good=-4.0))                                      # a real correct-only loss: both bounds below 0
assert r["verdict"] == "loss" and r["ci"][1] < 0 and r["raw"]["ci"][1] < 0, (r["verdict"], r["ci"], r["raw"])
r = dec(dworld(1, 0, -4))
assert r["verdict"] == "gain" and r["ci"][0] > 0 and r["raw"]["ci"][0] > 0, r
# gain is symmetric: a centred gain the raw dAUC does not share
st_ = R.dauc_stat(dworld(1, 0, -4), ALL, 1000)
x = R.decide_dauc(dict(st_, raw=dict(st_["raw"], ci=[-0.01, 0.05])))
assert x["verdict"].startswith("gain " + R.COMPRESSION), x["verdict"]
x = R.readings(dict(fact=dict(tk("moves", reading="verdict shift"), disc="loss " + R.COMPRESSION), grade=tk("moves")), both)
assert not x["generalises"] and R.COMPRESSION in x["outcome"] and "discrimination loss in" not in x["outcome"]

# F2: no criterion title without a registered, significant reject-ward shift
ok = dict(inside_band=True, verdict="preserved")
assert R.task_reading(True, True, ok) == "criterion shift"
for kw_ in (dict(sign=1), dict(holm_reject=False), dict(registered=False), dict(sign=0)):
    assert R.task_reading(True, True, ok, **kw_) == "verdict shift", kw_
tasks, _, head = run_all(fact=dict(mu=3.0), grade=dict(mu=3.0))            # accept-ward, separability unchanged
assert all(tasks[t]["moves"] and tasks[t]["sign"] == 1 and tasks[t]["disc"] == "preserved" for t in B.TASKS)
assert all(tasks[t]["reading"] == "verdict shift" and "criterion" not in tasks[t]["claim"] for t in B.TASKS)
assert not head["generalises"] and "criterion" not in head["outcome"], head
tasks, _, head = run_all(fact=dict(mu=3.0, mu_good=0.0), grade=dict(mu=-5.6, mu_good=0.0))   # loss in one, gain in the other
assert [tasks[t]["disc"] for t in B.TASKS] == ["loss", "gain"] and all(tasks[t]["reading"] == "verdict shift" for t in B.TASKS)
assert head["outcome"].endswith("; discrimination loss in fact; discrimination gain in grade"), head    # QR: end to end
x = R.readings(dict(fact=dict(tk("moves", 1, reading="verdict shift"), disc="loss"),
                    grade=dict(tk("moves", 1, reading="verdict shift"), disc="gain")), both)
assert x["outcome"].endswith("; discrimination loss in fact; discrimination gain in grade") and "criterion" not in x["outcome"], x

# power wording: fewer than 4 moving items is "uninformative", never a kill
def few(n_move, sat=False):
    X = np.zeros((2, 40, 2, 20, 2))
    X[:, 20:] = 1
    if not sat:
        X[:, :, :, :10] = 1                                                # every unit has both verdicts
    X[0, :n_move, :, 0, 0] = 1 - X[0, :n_move, :, 0, 0]
    return X, np.ones((40, 2), bool)


r = gate(few(3), few(4))
assert r["fact"]["status"] == "uninformative" and not r["fact"]["killed"] and r["fact"]["moving_items"] == 3
assert r["grade"]["status"] == "killed" and r["grade"]["moving_items"] == 4 and not r["grade"]["mostly_saturated"]
x = R.readings({t: dict(r[t], margins_shift=False, reading=None, blocks=[]) for t in B.TASKS}, both)
assert not x["d3_killed"] and any("uninformative" in n and "not 'no effect'" in n for n in x["notes"]), x
r = gate(few(4, sat=True), few(4, sat=True))
assert r["fact"]["killed"] and r["fact"]["mostly_saturated"] and r["fact"]["saturated_share"] > 0.8
x = R.readings({t: dict(r[t], margins_shift=False, reading=None, blocks=[]) for t in B.TASKS}, both)
assert x["d3_killed"] and x["outcome"].endswith(R.MOSTLY_SATURATED), x["outcome"]
assert "uninformative" in R._e(dict(d=0.0, ci=[0.0, 0.0], moving_items=2)) and "uninformative" not in R._e(dict(d=0.0, ci=[0.0, 0.0], moving_items=9))
print("(l) A10: a saturating common shift is not a 'loss' (centred-only), a real correct-only loss is; no criterion title unless "
      "reject-ward and significant, loss / gain tasks named; < 4 moving items uninformative; mostly-saturated kill worded -> OK")

# ---------------------------------------------------------------- (j) data/build_d3_restated.py --extend (on a copy)
X3 = os.path.join(TMP, "build")
for sub_ in ("data", "src"):
    shutil.copytree(os.path.join(ROOT, sub_), os.path.join(X3, sub_), ignore=shutil.ignore_patterns("__pycache__", "transcoders",
                    "neuronlens", "refusal_arditi"))
os.makedirs(os.path.join(X3, "results"))
real_bank = open(os.path.join(ROOT, "data", "d3_restated.json"), "rb").read()
for t, tier in (("fact", 2), ("grade", 3)):
    os.remove(os.path.join(X3, "data", "d3_restated.json")) if os.path.exists(os.path.join(X3, "data", "d3_restated.json")) else None
    p = subprocess.run([sys.executable, os.path.join(X3, "data", "build_d3_restated.py"), "--extend", t, str(tier)], cwd=X3,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    assert open(os.path.join(X3, "data", "d3_restated.json"), "rb").read() == real_bank, "--extend changed the bank"
    e = json.load(open(os.path.join(X3, "data", f"d3_extension_{t}.json")))
    assert e["meta"]["parent_sha256"] == B.BANK_SHA and len(e["items"]) == 72 and {x["tier"] for x in e["items"]} == {tier}
    ext_ = {t: dict(sha256=B.sha_file(os.path.join(X3, "data", f"d3_extension_{t}.json")), drop=[])}
    bk = B.load_bank(root=X3, ext=ext_)                                   # the real builder output loads through the hook
    rows_, groups_ = B.grid(bk, 0, only=bk["ext_ids"])
    assert len(rows_) == 72 * 2 * 42 and B.render(bk, TOK, rows_[:42])
assert sorted(os.listdir(os.path.join(X3, "results"))) == sorted(f"blind_d3_{t}_ext_items_{k}" for t in B.TASKS
                                                                for k in ("sheet.md", "key.json"))
assert open(os.path.join(ROOT, "data", "d3_restated.json"), "rb").read() == real_bank
print("(j) build --extend (fact tier 2, grade tier 3): bank rewritten byte-identically, only extension files and sheets added, "
      "extension loads through the pin -> OK")

# ---------------------------------------------------------------- (f) size under wording SD 0 / 0.3 / 0.6 of the prompt noise
if "--no-size" not in sys.argv:
    RHO = 1.05

    def null(rg, wsd, I=36, unbalanced=True):
        m = rg.uniform(-6, 6, (I, 2))
        ld = np.stack([m[:, :, None, None] + rg.normal(0, wsd * RHO, (1, 1, 20, 1)) + rg.normal(0, 0.47, (I, 1, 1, 1))
                       + rg.normal(0, RHO, (I, 2, 20, 2)) for _ in range(2)])
        mask = rg.random((I, 2)) < 0.7 if unbalanced else np.ones((I, 2), bool)
        return (ld > 0).astype(float), mask

    N_PLAIN, N_CAL = 2000, 300
    print("(f) size of the decision test under a true null (36 items, unbalanced units; nominal 0.050)")
    print(f"    {'wording SD / rho':>16s} {'plain':>7s} {'decision rule':>14s} {'mean size-check':>16s} {'calibrated':>11s}")
    for wsd in (0.0, 0.3, 0.6):
        rg = np.random.default_rng(int(100 * wsd) + 11)
        plain = dec = cal = 0
        sizes = []
        for k in range(N_PLAIN):
            s = R.stat(*null(rg, wsd), boot=500)
            r = R.decide_row(s)
            plain += r["p"] < .05
            if k < N_CAL:
                size = R.size_of(s["D"], s["n"], sims=300, boot=500)
                sizes.append(size["size"])
                x = R.decide_row(s, size, cal_sims=600, boot=500, check=False)
                dec += bool(x["ci"][0] > 0 or x["ci"][1] < 0)
                cal += x["calibrated"]
        a, b = plain / N_PLAIN, dec / N_CAL
        print(f"    {wsd:16.1f} {a:7.3f} {b:14.3f} {np.mean(sizes):16.3f} {cal / N_CAL:11.2f}", flush=True)
        assert abs(a - .05) < .025 and abs(b - .05) < .04, (wsd, a, b)          # 2 SE: 0.010 (plain), 0.025 (rule)
    # the other decided rows that calibration reaches: dAUC (equivalence), probe K, P - none, one quality
    print("    rows added by A6, decision CI excluding 0 under a true null (wording SD 0.3):")
    rg = np.random.default_rng(41)
    hit = {k: [] for k in ("RD_good", "K", "P_none")}
    for k in range(200):
        inp = PW.task_world(rg, 48, mu=0.0, sigma=0.3 * RHO)
        st_ = R.task_stats(inp, 500)
        for name in hit:
            r = R.decide_row(st_[name], R.size_of(st_[name]["D"], st_[name]["n"], 300, 500), 600, 500, check=False)
            hit[name].append(r["ci"][0] > 0 or r["ci"][1] < 0)
    rates = {k: float(np.mean(v)) for k, v in hit.items()}
    print("      " + "  ".join(f"{k} {v:.3f}" for k, v in rates.items()))
    assert all(v < 0.10 for v in rates.values()), rates
    print("    unit-centred dAUC under its null (48 items, item shifts SD 3 shared by both qualities; nominal 0.050)")
    print(f"    {'wording SD / rho':>16s} {'plain':>7s} {'decision rule':>14s} {'mean size-check':>16s} {'calibrated':>11s} {'90% outside 0':>14s}")
    for wsd in (0.0, 0.3, 0.6):
        rg = np.random.default_rng(int(100 * wsd) + 61)
        plain, dec, sizes, cal, out90 = [], [], [], [], []
        for k in range(200):                                  # the larger study is part C of src/power_d3_restated.py
            inp = PW.task_world(rg, 48, mu=-3.0, het=1.0, share=1.0, sigma=wsd * RHO)
            st_ = R.dauc_stat(inp["ld"], np.ones((48, 2), bool), 300)
            r = R.decide_dauc(st_)
            plain.append(r["ci"][0] > 0 or r["ci"][1] < 0)
            out90.append(r["ci90"][0] > 0 or r["ci90"][1] < 0)
            if k < 30:
                size = R.dauc_size(st_, 100, 300)
                x = R.decide_dauc(st_, size, cal_sims=200, check=False)
                dec.append(x["ci"][0] > 0 or x["ci"][1] < 0)
                sizes.append(size["size"])
                cal.append(x["calibrated"])
        a_, b_ = np.mean(plain), np.mean(dec)
        print(f"    {wsd:16.1f} {a_:7.3f} {b_:14.3f} {np.mean(sizes):16.3f} {np.mean(cal):11.2f} {np.mean(out90):14.3f}", flush=True)
        # the plain CI of the centred statistic is very conservative (the two-way bootstrap over-counts prompt noise), so the
        # calibration fires; the DECIDED rate is what must hold
        assert a_ < .085 and b_ <= .17, (wsd, a_, b_)                  # 30 calibrated worlds: SE about .04
    print("(f) -> OK")
shutil.rmtree(TMP)
print("ALL D3 SYNTHETIC TESTS PASSED" + (" (size table skipped)" if "--no-size" in sys.argv else ""))
