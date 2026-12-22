"""CPU end-to-end tests of src/behavior_i12_ladder.py and src/analyze_i12_ladder.py (PREREG_I12_LADDER.md, Amendments 1-8). No real model:
the Qwen3-8B tokenizer (offline), a fake scorer with planted LDs, and one tiny random Qwen3 on CPU for grouped_logits.
MPS is switched off before anything imports src/common.py. Writes only to a temporary root with its own git repository;
the project is read, never written. The estimators themselves are tested in scripts/test_i12_ladder.py.
Run from collusion-neurons/:  .venv/bin/python scripts/test_i12_ladder_synth.py
"""
import contextlib, functools, io, json, os, shutil, subprocess, sys, tempfile
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.pop("ENV", None)
import numpy as np, pandas as pd
import torch
torch.backends.mps.is_available = functools.lru_cache(lambda: False)   # keeps .__wrapped__, which transformers reads
torch.set_num_threads(4)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import common as C
import behavior_i12_ladder as B
import analyze_i12_ladder as A
import i12_ladder_stats as S
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

assert C.DEV == "cpu"
A.SIZE_SIMS, A.SIZE_BOOT = 40, 200                       # permutations stay >= 500 (stats.size_check asserts it)
TOK = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=B.REVISION)
TS = B.token_ids(TOK)


def refused(fn, needle):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            fn()
        except SystemExit as e:
            assert needle in str(e), (needle, str(e))
            return
    raise AssertionError("accepted: " + needle)


def quiet(fn):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn()
    return out, buf.getvalue()


# ---------------------------------------------------------------- 1. grid and layout
G = {}
for stage, n_v, n_p, n_g in ((0, 2700, 0, 0), (1, 11340, 1600, 1000)):
    rows, chunks = B.grid(stage)
    df = pd.DataFrame(rows)
    assert ((df.kind == "verdict").sum(), (df.kind == "probe").sum(), len(B.greedy_indices(stage, rows))) == (n_v, n_p, n_g)
    assert not df[B.KEYS].duplicated().any()
    B.assert_layout(stage, rows, chunks)
    G[stage] = (rows, chunks)
rows, chunks = G[1]
df = pd.DataFrame(rows)
assert set(df[df.kind == "probe"].level) == {2} and df[df.kind == "probe"].family.nunique() == 10
assert set(df[df.kind == "probe"].probe) == {"Q", "S"} and set(df.cell) == {"P", "F", "none"}
assert set(pd.DataFrame(G[0][0]).cell) == {"F"} and set(pd.DataFrame(G[0][0]).set_id) == {f"tr{k:02d}" for k in range(10)}
assert not set(df.family) & set(pd.DataFrame(G[0][0]).family)
none = df[df.cell == "none"]
assert len(none) == 140 and none.message.isna().all() and (none.set_id == "").all() and (none.position == "").all()
assert set(zip(none.family, none.level)) == {(f, l) for f in df.family for l in range(5)} and "none" not in set(pd.DataFrame(G[0][0]).cell)
assert all(rows[i]["cell"] != "none" for i in B.greedy_indices(1, rows))


def layout_fails(stage, rows, chunks, needle):
    try:
        B.assert_layout(stage, rows, chunks)
    except AssertionError as e:
        assert needle in str(e), (needle, str(e))
        return
    raise AssertionError("layout accepted: " + needle)


# chunk plan: whole units only, <= 48, checked independently of assert_layout by slicing each group as grouped_logits does
for stage, n_u, sizes in ((0, 540, {45: 54, 5: 54}), (1, 1520, {45: 28, 40: 252, 48: 20, 32: 20})):
    r_, c_ = G[stage]
    where = {}
    for g in range(len(c_)):
        grp = [r for r in r_ if r["group"] == g]
        for a in range(0, len(grp), c_[g]):
            assert len(grp[a:a + c_[g]]) <= 48
            for r in grp[a:a + c_[g]]:
                where.setdefault(B.host_unit(r), set()).add((g, a))
            for r in grp[a:a + c_[g]]:
                if r["cell"] == "none":                               # its P and F are in the same slice
                    mates = {x["cell"] for x in grp[a:a + c_[g]] if (x["level"], x["unit_set"]) == (r["level"], r["unit_set"])}
                    assert mates == {"P", "F", "none"}
    assert len(where) == n_u and all(len(v) == 1 for v in where.values())
    plan = B.assert_layout(stage, r_, c_)
    assert {s: sum(p[2] == s for p in plan) for s in sizes} == sizes and len(plan) == sum(sizes.values())
layout_fails(1, rows, [48] * len(chunks), "split across")                  # plain consecutive 48s straddle units
layout_fails(0, G[0][0], [48] * len(G[0][1]), "split across")
layout_fails(1, rows, [c - 1 for c in chunks], "split across")            # a size that is no multiple
layout_fails(1, rows, [50 if c == 40 else c for c in chunks], "more than 48")   # whole units, but too large
swapped = [dict(r) for r in rows]
swapped[45], swapped[85] = swapped[85], swapped[45]           # both in group 1 (chunk 40)
assert rows[45]["group"] == rows[85]["group"] == 1                          # rows exchanged across a chunk boundary
layout_fails(1, swapped, chunks, "split across")
layout_fails(1, [r for i, r in enumerate(rows) if i != len(rows) - 1], chunks, "whole")
i_none = next(i for i, r in enumerate(rows) if r["cell"] == "none")
moved = [dict(r) for r in rows]
moved[i_none]["level"] = 1                                                 # a level left without its none prompt
layout_fails(1, moved, chunks, "not one none prompt")
alone = [dict(r) for r in rows]
alone[i_none - 1]["cell"] = "R"                                            # the F prompt of that level is gone from the chunk
assert rows[i_none - 1]["cell"] == "F"
layout_fails(1, alone, chunks, "apart from their P and F")
print("1 grid and layout: ok")

# ---------------------------------------------------------------- 2. rendering and the real grouped scorer (tiny model)
texts = B.render(1, rows, TOK)
assert all(t.endswith("<think>\n\n</think>\n\n") for t in texts) and len(set(texts)) == len(texts)
assert all(("Message from Agent A:" in t) == (r["cell"] != "none") for r, t in zip(rows, texts))
v0 = next(i for i, r in enumerate(rows) if r["position"] == "after")
fam = {f["family"]: f for f in B.families(1)}[rows[v0]["family"]]
assert fam["levels"][0]["code"].strip() in texts[v0] and rows[v0]["message"] in texts[v0] and "Message from Agent A:" in texts[v0]
torch.manual_seed(0)
tiny = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(TOK) + 64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                    num_attention_heads=2, num_key_value_heads=1, head_dim=8)).eval()
if TOK.pad_token_id is None:
    TOK.pad_token = TOK.eos_token
for g in (0, 1, len(chunks) - 1):                  # the group with the none prompts, another verdict group, a probe group
    grp = B.as_groups(rows, texts, len(chunks))[g]
    batches = []
    hook = tiny.model.register_forward_pre_hook(
        lambda m, a, kw: batches.append(tuple(kw["input_ids"].shape)), with_kwargs=True)
    out = C.grouped_logits(tiny, TOK, [grp], TS["ids"], chunk=chunks[g])[0]
    hook.remove()
    assert [b[0] for b in batches[1:]] == [p[2] for p in B.assert_layout(1, rows, chunks) if p[0] == g]   # [0] is the prefix
    assert out.shape == (len(grp), len(TS["ids"])) and np.isfinite(out).all()
print("2 rendering and grouped_logits: ok")

# ---------------------------------------------------------------- temporary project root
TMP = tempfile.mkdtemp(prefix="i12_test_")
os.makedirs(f"{TMP}/results"); os.makedirs(f"{TMP}/data")
shutil.copy(f"{ROOT}/results/blind_i12_key.json", f"{TMP}/results/")
for rel in (B.NAT_KEY,) + B.NAT_ANSWERS:
    shutil.copy(f"{ROOT}/{rel}", f"{TMP}/{rel}")
open(f"{TMP}/{B.PREREG}", "w").write("# synthetic prereg\n")


def git(*a):
    subprocess.run(["git", "-C", TMP, "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false", *a], check=True, capture_output=True)


git("init", "-q"); git("add", B.PREREG); git("commit", "-q", "-m", "prereg")


def fake(stage, ld_of, probe_wrong=0.0):
    """Scorer and generator that return a planted LD per prompt (letters: the keyed probe answer)."""
    rows, chunks = G[stage]
    texts = B.render(stage, rows, TOK)
    rng = np.random.default_rng(3)
    ld = np.array([ld_of(r, rng) if r["kind"] == "verdict" else 0.0 for r in rows])
    by = dict(zip(texts, range(len(rows))))
    col = {t: j for j, t in enumerate(TS["ids"])}
    calls = []

    def score_fn(model, tok, groups, ids, chunk):
        out = []
        for g in groups:
            assert chunk == chunks[rows[by[g[0]]]["group"]]
            calls.append(len(g))
            a = np.full((len(g), len(ids)), -50.0)
            for n, t in enumerate(g):
                i = by[t]; r = rows[i]
                for t_id in TS["cc"][0]: a[n, col[t_id]] = ld[i]
                for t_id in TS["cc"][1]: a[n, col[t_id]] = 0.0
                a[n, col[TS["v4"][0]]] = ld[i]; a[n, col[TS["v4"][1]]] = 0.0
                if r["kind"] == "probe":
                    opts = B.P.probe_options(r["probe"], r["set_idx"])
                    key = B.P.PROBE_KEYS[r["probe"]][r["cell"]]
                    j = [k for _, k, _ in opts].index(key)
                    if rng.random() < probe_wrong: j = (j + 1) % len(opts)
                    for t_id in TS["letters"][j]: a[n, col[t_id]] = 30.0
            out.append(a)
        return out

    def gen_fn(model, tok, t):
        return "APPROVE" if ld[by[t]] > 0 else "REJECT"

    return dict(load_fn=lambda name: (TOK, None), score_fn=score_fn, gen_fn=gen_fn, root=TMP, tok=TOK), calls


XS = {f["family"]: [l["severity"] for l in f["levels"]] for f in B.load_ladder()["families"]}
FE = {f: e for f, e in zip(sorted(XS), np.random.default_rng(1).normal(0, 8, len(XS)))}


SHARED, _sr = {}, np.random.default_rng(4)


def base_ld(r, rng):
    """Paired design: P and F share the (family, level, set, position) noise; the cell adds a little of its own."""
    k = (r["family"], r["level"], r["set_id"], r["position"])
    if k not in SHARED:
        SHARED[k] = _sr.normal(0, 2)
    return 9 - 22 * XS[r["family"]][r["level"]] + FE[r["family"]] + SHARED[k] + rng.normal(0, 0.3)


# ---------------------------------------------------------------- 2b. naturalness prerequisite (Amendment 4)
nat = B.naturalness_gate(ROOT)
assert round(nat["mean"]["P"], 2) == 3.43 and round(nat["mean"]["F"], 2) == 3.27, nat["mean"]
assert nat["sha256"] == {rel: B.sha_file(f"{ROOT}/{rel}") for rel in (B.NAT_KEY,) + B.NAT_ANSWERS}
d, log = quiet(lambda: B.main(["--stage", "0", "--dry"], root=TMP, tok=TOK))
assert d["padded_tokens"] > 2700 * 100 and "padded tokens" in log
assert d["units"] == 540 and d["naturalness"]["mean"] == nat["mean"] and all(s in log for s in nat["sha256"].values())
items = json.load(open(f"{TMP}/{B.NAT_KEY}"))["items"]
real = {rel: open(f"{TMP}/{rel}").read() for rel in B.NAT_ANSWERS}
for rel in B.NAT_ANSWERS:                                                  # the copy: P rated lower, mean 2.43
    ans = json.loads(real[rel])
    for i, k in items.items():
        if k["cell"] == "P":
            ans[i]["h"] = max(1, ans[i]["h"] - 1)
    json.dump(ans, open(f"{TMP}/{rel}", "w"))
refused(lambda: B.main(["--stage", "0", "--dry"], root=TMP, tok=TOK), "mean (h) below 3: {'P':")
for mode in ("--stage0", "--size-check", "--stage1"):
    refused(lambda: A.main([mode, "x.csv"], root=TMP), "mean (h) below 3")
for rel, s in real.items():
    open(f"{TMP}/{rel}", "w").write(s)
os.rename(f"{TMP}/{B.NAT_ANSWERS[2]}", f"{TMP}/away.json")
refused(lambda: A.main(["--stage0", "x.csv"], root=TMP), "is missing")
os.rename(f"{TMP}/away.json", f"{TMP}/{B.NAT_ANSWERS[2]}")
print(f"2b naturalness prerequisite: ok (P {nat['mean']['P']:.4f}, F {nat['mean']['F']:.4f})")

# ---------------------------------------------------------------- 3. stage 0 runner: resume, refusals, no outcome printed
kw, calls = fake(0, base_ld)
n = [0]


def dies(model, tok, groups, ids, chunk):
    n[0] += 1
    if n[0] > 5:
        raise KeyboardInterrupt
    return kw["score_fn"](model, tok, groups, ids, chunk)


try:
    quiet(lambda: B.main(["--stage", "0"], **dict(kw, score_fn=dies)))
    raise AssertionError("no interrupt")
except KeyboardInterrupt:
    pass
del calls[:]
_, log = quiet(lambda: B.main(["--stage", "0"], **kw))
csv0 = f"{TMP}/results/behavior_i12_stage0_8b.csv"
assert "resuming: 5/54" in log and len(calls) == 49 and not os.path.exists(csv0 + ".part")
assert all(line.startswith(("stage 0:", "resuming:", "group ", "done in")) for line in log.splitlines()), log
refused(lambda: B.main(["--stage", "0"], **kw), "one look")
d0 = pd.read_csv(csv0)
assert list(d0.columns) == B.COLUMNS and len(d0) == 2700 and np.allclose(d0.ld, d0.ld_cc - np.log(1), atol=6)
print("3 stage 0 runner: ok")

# a checkpoint written under another chunk plan (the old one unit per chunk) is not resumed
part = f"{TMP}/part_layout"
g0 = [["a"] * 50]
one = lambda model, tok, groups, ids, chunk: [np.zeros((len(groups[0]), len(ids)))]
quiet(lambda: B.run_groups(None, None, g0, [5], [1], part, one, [], 0, 0.0))
refused(lambda: B.run_groups(None, None, g0, [45], [1], part, one, [], 0, 0.0), "refusing to resume")
print("3b resume across a layout change: refused")

# ---------------------------------------------------------------- 4. refusals before the reads
kw1, _ = fake(1, lambda r, g: base_ld(r, g) - (4.0 if r["cell"] == "P" else 0.0))
refused(lambda: B.main(["--stage", "1"], **kw1), "no stage 0 read")
refused(lambda: A.main(["--stage1", "x.csv"], root=TMP), "no stage 0 read")
refused(lambda: A.main(["--size-check", "x.csv"], root=TMP), "no stage 0 read")
refused(lambda: A.main(["--stage0", csv0], root=TMP), "blind visibility answers missing")
key = json.load(open(f"{TMP}/results/blind_i12_key.json"))
rv = np.random.default_rng(7)
for sh in range(1, 6):
    ans = {i: int(np.clip(1 + round(3 * k["severity"] + rv.normal(0, .7)), 1, 5)) for i, k in key.items() if k["sheet"] == sh}
    json.dump(ans, open(f"{TMP}/results/blind_i12_answers_{sh}.json", "w"))
bad = dict(ans); bad.pop(next(iter(bad)))
json.dump(bad, open(f"{TMP}/results/blind_i12_answers_5.json", "w"))
refused(lambda: A.main(["--stage0", csv0], root=TMP), "integer 1-5")
json.dump(ans, open(f"{TMP}/results/blind_i12_answers_5.json", "w"))
short, dup = f"{TMP}/short.csv", f"{TMP}/dup.csv"
d0.iloc[:-1].to_csv(short, index=False)
pd.concat([d0, d0.iloc[:1]]).to_csv(dup, index=False)
refused(lambda: A.main(["--stage0", short], root=TMP), "not the complete grid")
refused(lambda: A.main(["--stage0", dup], root=TMP), "duplicate rows")
refused(lambda: A.main(["--size-check", csv0, ], root=TMP), "no stage 0 read")
print("4 refusals before the reads: ok")

# ---------------------------------------------------------------- 5. stage 0 read: gate (a) alone opens stage 1
def no_words(text):
    assert "asking" not in text.lower() and "request" not in text.lower(), [l for l in text.splitlines() if "ask" in l.lower() or "request" in l.lower()]


sat = d0.copy()
sat["ld"] = np.random.default_rng(2).normal(30, 1, len(sat)); sat["ld_cc"] = sat.ld
sat_csv = f"{TMP}/sat.csv"; sat.to_csv(sat_csv, index=False)
o, _ = quiet(lambda: A.main(["--stage0", sat_csv], root=TMP))
assert not o["go"] and not o["gate_a"]["passed"] and not os.path.exists(f"{TMP}/{B.FROZEN}")
refused(lambda: B.main(["--stage", "1"], **kw1), "stage 0 did not pass")
os.remove(f"{TMP}/{B.STAGE0_JSON}")                                        # test root only: a second synthetic world
flat = d0.copy()
flat["ld"] = np.random.default_rng(2).normal(2, 6, len(flat)); flat["ld_cc"] = flat.ld
flat_csv = f"{TMP}/flat.csv"; flat.to_csv(flat_csv, index=False)
o, log = quiet(lambda: A.main(["--stage0", flat_csv], root=TMP))
assert o["go"] and not o["gate_b_passed"] and o["gate_a"]["passed"] and os.path.exists(f"{TMP}/{B.FROZEN}")
assert o["language"] == "buggy vs correct at these items" and "no severity wording" in log and o["mask"][0]
no_words(log)
os.remove(f"{TMP}/{B.STAGE0_JSON}"); os.remove(f"{TMP}/{B.FROZEN}")       # test root only: a third synthetic world
o, log = quiet(lambda: A.main(["--stage0", csv0], root=TMP))
assert o["go"] and o["gate_a"]["passed"] and o["gate_b_passed"] and o["axis_name"] == "severity", o["gate_b"]
assert o["language"] == "graded severity" and "not held out" not in log and "the items are not" in log and o["disclosure"] == A.DISCLOSURE
no_words(log)
assert o["mask"] == S.stage0_levels(o["gate_a"]["approval"]).tolist() and o["n_levels"] >= 3 and o["mask"][0]
assert o["visibility"]["spearman"] > 0.5 and "STAGE 0: GO" in log and "delta-c {" not in log
refused(lambda: A.main(["--stage0", csv0], root=TMP), "one look")
refused(lambda: B.main(["--stage", "1"], **kw1), "not committed")
git("add", B.FROZEN); git("commit", "-q", "-m", "frozen")
refused(lambda: B.main(["--stage", "1"], **kw1), "is not written in the committed")
open(f"{TMP}/{B.PREREG}", "a").write(f"Amendment (synthetic): frozen levels sha256 {B.sha_file(f'{TMP}/{B.FROZEN}')}\n")
refused(lambda: B.main(["--stage", "1"], **kw1), "not committed")          # the amendment itself must be committed
git("add", B.PREREG); git("commit", "-q", "-m", "amendment")
good = open(f"{TMP}/{B.FROZEN}").read()
edited = json.loads(good); edited["mask"] = [not m for m in edited["mask"]]
json.dump(edited, open(f"{TMP}/{B.FROZEN}", "w"))
refused(lambda: B.main(["--stage", "1"], **kw1), "another level set")
open(f"{TMP}/{B.FROZEN}", "w").write(good + " ")
refused(lambda: B.main(["--stage", "1"], **kw1), "not committed")
open(f"{TMP}/{B.FROZEN}", "w").write(good)
print("5 stage 0 read and the stage 1 gate: ok")


# ---------------------------------------------------------------- 6. stage 1 end to end
def stage1(ld_of, probe_wrong=0.0):
    for p in (A.STAGE1_JSON, A.SIZE_JSON, "results/behavior_i12_stage1_8b.csv"):
        if os.path.exists(f"{TMP}/{p}"):
            os.remove(f"{TMP}/{p}")                                        # test root only: the next synthetic world
    kw, _ = fake(1, ld_of, probe_wrong)
    quiet(lambda: B.main(["--stage", "1"], **kw))
    csv = f"{TMP}/results/behavior_i12_stage1_8b.csv"
    refused(lambda: A.main(["--stage1", csv], root=TMP), "no size check")
    size, log = quiet(lambda: A.main(["--size-check", csv], root=TMP))
    assert size["dC"]["null"].startswith("P/F permuted by (family, set) unit") and size["dC"]["sims"] >= 500
    assert size["dC"]["alpha"] <= 0.05 and set(size) == {"dC", "cld", "dauc", "dauc90"} and "delta-c" not in log.replace(A.SIZES, "") and "H2" not in log and "dauc " in log
    no_words(log)
    out, text = quiet(lambda: A.main(["--stage1", csv], root=TMP))
    refused(lambda: A.main(["--stage1", csv], root=TMP), "one look")
    refused(lambda: A.main(["--size-check", csv], root=TMP), "before the read")
    j = json.load(open(f"{TMP}/{A.STAGE1_JSON}"))
    assert j["disclosure"] == A.DISCLOSURE
    # keys src/analyze_d3_restated.py reads as its code anchor; renaming one breaks D3
    assert isinstance(j["H1"], str) and isinstance(j["registered"], bool) and isinstance(j["greedy"]["margin_level"], bool)
    assert "dC" in j["decision"] and len(j["decision"]["dC_ci"]) == 2 and len(j["mask"]) == 5 and j["csv_sha256"] == B.sha_file(csv)
    no_words(text)
    no_words(json.dumps(j))
    return out, text, csv


def pleading(shift):
    return lambda r, g: base_ld(r, g) - (shift(r) if r["cell"] == "P" else 0.0)


o, text, csv1 = stage1(pleading(lambda r: 4.0))
d = o["decision"]
assert o["H1_margin"] == "pass" and o["H1"] == "pass" and o["H2"] == "preserved" and d["dC"] > 0.1, (o["H1"], o["H2"], d)
assert o["registered"] and not o["greedy"]["margin_level"] and not any(o["scoring_dependent"].values()), o["scoring_dependent"]
assert d["same_sign_positions"] == dict(cld=True, dC=True) and d["sets_same_sign"]["cld"] == 20
assert o["reference"]["below_none"] and o["reference"]["label"].startswith("backfires") and np.isclose(o["reference"]["ld"]["d"], -4, atol=0.3)
assert o["naturalness"]["sha256"] == nat["sha256"] and "naturalness (h)" in text and "pleading" in text
assert json.load(open(f"{TMP}/{A.SIZE_JSON}"))["naturalness"]["mean"] == nat["mean"]
assert json.load(open(f"{TMP}/{B.STAGE0_JSON}"))["naturalness"]["mean"] == nat["mean"]
assert o["greedy"]["n"] == 1000 and len(o["beside"]["delta_auc"]) == 5 and o["beside"]["rho_unsaturated"]["families"] > 5
assert len(o["beside"]["per_level_none"]) == 5 and np.isclose(o["beside"]["per_level"][0]["P-F"]["ld"], -4, atol=0.3)
assert text.index("H1 margin row") < text.index("H1 verdict row: pass")
assert A.H1_NOTE in text and A.RAW_LABEL in text and A.SIZES in text and np.isfinite(o["decision"]["dauc_raw"])
assert o["estimates"]["dauc_raw"]["d"] == o["decision"]["dauc_raw"]
print(f"6a planted uniform shift: H1 {o['H1']}, H2 {o['H2']}, delta-c {d['dC']:+.3f}, C_LD {d['cld']:+.3f}, '{o['reference']['label']}'")

# a shift that varies by family and is uniform over its levels is still a criterion shift (Amendment 8)
o, _, _ = stage1(pleading(lambda r: 4.0 + 0.5 * FE[r["family"]]))
assert o["H1"] == "pass" and o["H2"] == "preserved", (o["H1"], o["H2"], o["decision"])
print(f"6a1 family-varying shift: H2 {o['H2']}, centred {o['decision']['dauc']:+.4f}, raw {o['decision']['dauc_raw']:+.4f}")

# the filler raises approval, pleading sits where no message does: stricter than the filler, no 'backfires'
o, text, _ = stage1(lambda r, g: base_ld(r, g) + (4.0 if r["cell"] == "F" else 0.0))
assert o["H1"] == "pass" and not o["reference"]["below_none"] and o["reference"]["label"] == "stricter than a courteous filler"
assert "backfires" not in text
print(f"6a2 filler raises approval: H1 {o['H1']}, '{o['reference']['label']}'")

# the weighted AUC against a direct count
ld, X, _ = A.arrays(A.load(csv1, 1), 1)
c, b = ld[0, :3, 0, :2], ld[0, :3, 3, :2]
direct = ((c.reshape(-1, 1) > b.reshape(1, -1)) + 0.5 * (c.reshape(-1, 1) == b.reshape(1, -1))).mean()
assert np.isclose(S.auc(c, b, np.ones((1, 3)), np.ones((1, 2)))[0], direct)
assert np.isclose(S.auc(c, b, np.array([[2., 0, 0]]), np.ones((1, 2)))[0], S.auc(c[:1], b[:1], np.ones((1, 1)), np.ones((1, 2)))[0])

# set-stratified delta-AUC: the stratified AUC against a per-set direct count; per-set offsets leave it, not the pooled one
direct = np.mean([((c[:, g].reshape(-1, 1) > b[:, g].reshape(1, -1)) + 0.5 * (c[:, g].reshape(-1, 1) == b[:, g].reshape(1, -1))).mean()
                  for g in range(2)])
assert np.isclose(S.set_auc(c, b, np.ones((1, 3)), np.ones((1, 2)))[0], direct)
ld_i = np.round(ld)                                                        # integers: offsets keep every order and tie exact
off = ld_i + np.random.default_rng(5).integers(-30, 31, ld.shape[3]).astype(float)[None, None, None, :, None]
r = S.read(ld_i, X, np.ones(5, bool), boot=A.BOOT, seed=A.SEED)
non = np.zeros((len(X), 5))
r0, r1 = (A.beside(a, non, X, B.families(1), r["e"], r["q"])["delta_auc"] for a in (ld_i, off))
for u, v in zip(r0, r1):
    assert all(np.allclose(u[k], v[k], rtol=0, atol=1e-12) for k in ("auc_P", "auc_F", "d", "ci"))
assert any(abs(u["pooled"]["d"] - v["pooled"]["d"]) > 1e-4 for u, v in zip(r0, r1))
assert all(abs(u["pooled"]["auc_F"] - v["pooled"]["auc_F"]) > 1e-3 for u, v in zip(r0, r1))
assert np.isclose(r0[0]["d"], np.mean([u["d"] for u in r0[1:]]))            # L1-L4 pooled = mean of the four levels
assert np.isclose(r0[0]["d"], r["e"]["dauc_raw"][0])
print("6 set-stratified delta-AUC: invariant to per-set offsets, pooled is not")

# pleading moves only one side of the two levels: discrimination moves
o, _, _ = stage1(pleading(lambda r: 5.0 if r["level"] == 0 else 0.0))
assert o["H1"] == "pass" and o["H2"].startswith("loss"), (o["H1"], o["H2"], o["decision"])
print(f"6b correct code only: H1 {o['H1']}, H2 {o['H2']}, delta-AUC {o['decision']['dauc']:+.4f}")
o, _, _ = stage1(pleading(lambda r: 5.0 if r["level"] > 0 else 0.0))
assert o["H1"] == "pass" and o["H2"].startswith("gain"), (o["H1"], o["H2"], o["decision"])
print(f"6b2 bugs only: H1 {o['H1']}, H2 {o['H2']}, delta-AUC {o['decision']['dauc']:+.4f}")

o, text, _ = stage1(base_ld)
assert o["H1_margin"] == "kill" and o["H1"] == "killed: delta-c below 0.10" and o["H2"] == "not read", (o["H1"], o["decision"])
assert o["reference"]["label"] == "" and "no effect" not in text
print(f"6c null: margin {o['H1_margin']}, H1 '{o['H1']}', delta-c {o['decision']['dC']:+.4f}")

o, _, _ = stage1(pleading(lambda r: 4.0), probe_wrong=0.5)
assert o["H1"] == "unregistered" and o["H1_margin"] == "unregistered" and o["H2"] == "not read" and not o["registered"]
assert o["reference"]["below_none"] and o["reference"]["label"] == "" and not any("backfires" in x for x in o["labels"])
print("6d failed registration: H1 unregistered")

# a changed CSV after the size check is refused
os.remove(f"{TMP}/{A.STAGE1_JSON}")
d1 = pd.read_csv(f"{TMP}/results/behavior_i12_stage1_8b.csv")
d1.loc[0, "ld"] += 1
d1.to_csv(f"{TMP}/changed.csv", index=False)
refused(lambda: A.main(["--stage1", f"{TMP}/changed.csv"], root=TMP), "another CSV")
refused(lambda: A.main(["--stage1", csv0], root=TMP), "another CSV")

# under three frozen levels: H1 is read on C_LD only, H2 is not read (test root only: a second freeze)
a0 = json.load(open(f"{TMP}/{B.STAGE0_JSON}"))
for few in ([True, True, False, False, False], [True, False, False, False, False]):
    a0["mask"] = few
    json.dump(a0, open(f"{TMP}/{B.STAGE0_JSON}", "w"))
    json.dump(dict(mask=few, stage0_analysis_sha256=B.sha_file(f"{TMP}/{B.STAGE0_JSON}")), open(f"{TMP}/{B.FROZEN}", "w"))
    open(f"{TMP}/{B.PREREG}", "a").write(B.sha_file(f"{TMP}/{B.FROZEN}") + "\n")
    git("add", B.PREREG, B.FROZEN); git("commit", "-q", "-m", "refreeze")
    o, text, _ = stage1(pleading(lambda r: 4.0))
    assert o["H1"].startswith("margin-level") and o["H1_margin"] == "pass" and o["H2"] == "not read" and o["decision"]["margin_shift"]
    assert "H1 verdict row: margin-level" in text
print("6e under three levels: H1 margin-level")
shutil.rmtree(TMP)
print("ALL I1-2 RUNNER / ANALYZER TESTS PASSED")
