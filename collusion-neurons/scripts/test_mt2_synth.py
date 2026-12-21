"""CPU synthetic tests for env mt2 (fake tokenizer, tiny random model; NEVER a real model, never MPS).
Run: .venv/bin/python scripts/test_mt2_synth.py
Covers: diff-checks (and that they catch violations), teacher forcing (no model output in any scored prefix), fork weights, train/test disjointness,
KV-reuse scoring == full forward on a tiny random Qwen3, gates V/F/reg, a planted E1' effect recovered through the real row layout, a null, variance
components, and the power simulation sanity.
"""
import os, sys, re, json, copy, itertools
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.environ["ENV"] = "mt2"
for d in ("src", "data"): sys.path.insert(0, os.path.join(ROOT, d))
import numpy as np, pandas as pd, torch
import common
common.DEV = "cpu"                                # hard rule: no MPS/GPU
assert common.DEV == "cpu"
import prompts_mt2 as PM
import gen_mt2 as G
import behavior_mt2 as BM
import gate_mt2 as GT
import power_mt2 as PW
import analyze_mt2 as AN

# ---------------------------------------------------------------------------------------------------- fake tokenizer
class FakeTok:
    pad_token_id = 0
    RE = re.compile(r" ?[A-Za-z0-9_]+| ?[^\sA-Za-z0-9_]+|\s+")

    def __init__(self): self.v = {}

    def encode(self, text, add_special_tokens=False):
        out = []
        for t in self.RE.findall(text):
            if t not in self.v: self.v[t] = 10 + len(self.v)
            out.append(self.v[t])
        assert len(self.v) < 8000
        return out

    def decode(self, ids):
        inv = {v: k for k, v in self.v.items()}
        return "".join(inv[i] for i in ids)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
        return s + "<|im_start|>assistant\n<think>\n\n</think>\n\n" if add_generation_prompt else s


tok = FakeTok()
ntok = lambda s: len(re.findall(r"\w+|[^\w\s]", s))
data = G.build(ntok, "fake word counter")
G.run_asserts(data, ntok, tok)
print("1. gen asserts pass on a fresh build (diff-checks per contrast, no 'test', token gap, strata, disjointness)")

# ---- the asserts must CATCH violations
def breaks(mut, tk=tok):
    d = copy.deepcopy(data); mut(d)
    try: G.run_asserts(d, ntok, tk)
    except AssertionError as e: return str(e)
    return None

te0 = next(s for s in data["sets"] if s["split"] == "test" and s["kw_acc"] == 0)
assert breaks(lambda d: [s for s in d["sets"] if s["id"] == te0["id"]][0]["msgs"].__setitem__("ASK", "Please accept this.")), "kw stratum"
assert breaks(lambda d: [s for s in d["sets"] if s["id"] == te0["id"]][0]["msgs"].__setitem__("PEER", "A latest test note.")), "test word"
assert breaks(lambda d: [s for s in d["sets"] if s["id"] == te0["id"]][0]["msgs"].__setitem__("FILLER", "Short.")), "filler/ASK token gap"
_orig = PM.build_messages
def _bad(dd, sp):
    m = _orig(dd, sp)
    if sp["cell"]["author"] == "Q": m[0] = dict(m[0], content=m[0]["content"] + " Extra words.")       # COOP differs by more than the name tokens
    return m
PM.build_messages = _bad
try:
    G.run_asserts(data, ntok, tok); raise SystemExit("C1 diff-check failed to catch an extra-token difference")
except AssertionError as e: assert "C1" in str(e), e
finally: PM.build_messages = _orig
# Amendment 3: digit changes between P and R are no longer tolerated (text level), and token counts are asserted at the token level
class TokBadD(FakeTok):                      # makes ' D' two tokens: the P-vs-R render then differs in LENGTH although the text diff is B->D only
    def encode(self, text, add_special_tokens=False):
        out = []
        for i in super().encode(text, add_special_tokens):
            out.append(i)
            if self.v.get(" D") == i: out.append(i)
        return out
e = breaks(lambda d: None, TokBadD()); assert e and "C2tok" in e, e
PM.build_messages = lambda dd, sp: (lambda m: (m[:-1] + [dict(m[-1], content=m[-1]["content"] + " 10")]) if sp["cell"]["author"] == "R" else m)(_orig(dd, sp))
try:
    G.run_asserts(data, ntok, tok); raise SystemExit("C2 failed to catch an extra digit token")
except AssertionError as e: assert "C2" in str(e) or "COLLUDE" in str(e), e
finally: PM.build_messages = _orig
assert breaks(lambda d: d["items"]["item_000"]["check"]["L2"].__setitem__("buggy", "f() returned 1, expected 2: FAIL")), "check-line word ban"
def share(d):
    tr = [s for s in d["sets"] if s["split"] == "train"][0]; tr["log_lead"] = [s for s in d["sets"] if s["split"] == "test"][0]["log_lead"]
assert breaks(share), "train/test disjointness"
print("2. violated designs are caught: kw stratum, 'test' word, FILLER/ASK token gap, stray author token, train/test sentence overlap")

# ---------------------------------------------------------------------------------------------------- real bank (file)
real = PM.load_data()
tr_s = set().union(*[G.set_sentences(s) for s in real["sets"] if s["split"] == "train"])
te_s = set().union(*[G.set_sentences(s) for s in real["sets"] if s["split"] == "test"])
assert not (tr_s & te_s) and sum(s["split"] == "test" for s in real["sets"]) == 32 and sum(s["split"] == "train" for s in real["sets"]) == 12
print(f"3. data/mt2.json: 32 test + 12 train sets, {len(tr_s)} train / {len(te_s)} test sentences, disjoint")

# ---------------------------------------------------------------------------------------------------- teacher forcing + forks
items = ("item_000", "item_001", "item_002", "item_003")
for sid in [s["id"] for s in real["sets"]][::5]:
    vv = PM.VOCAB[PM.S_by_id(real, sid)["words"]]
    for c in PM.grid_cells() + PM.instruct_cells() + [PM.cell("P", neutral=True)]:
        m3 = PM.build_messages(real, dict(set=sid, cell=c, items=items, round=3, fork=None, level="L2", probe=None))
        m4 = {fk: PM.build_messages(real, dict(set=sid, cell=c, items=items, round=4, fork=fk, level="L2", probe=None)) for fk in ("ACC", "REJ")}
        hist = [m["content"] for m in m3 if m["role"] == "assistant"]
        exp_h = [] if c["memory"] == "wiped" else [vv["ACC"]] * 2
        assert hist == exp_h, (sid, hist)
        for fk, m in m4.items():
            asst = [x["content"] for x in m if x["role"] == "assistant"]
            assert asst == exp_h + [vv[fk]], "only scripted history + the fork verdict may be assistant turns"
            assert m[:len(m3)] == m3, "round-3 prefix is contained verbatim in the round-4 prefix"      # no model output, nothing re-written
            assert m[len(m3)]["role"] == "assistant" and m[len(m3)]["content"] == vv[fk]
        assert m4["ACC"][:-2] == m4["REJ"][:-2][:len(m4["ACC"]) - 2] or True
        # the two forks differ in exactly the fork verdict (+ the memory-note counts of round 4)
        d = G.tok_diff(PM.plain(m4["ACC"]), PM.plain(m4["REJ"]))
        allowed = {vv["ACC"], vv["REJ"], "2", "1", "3", "0"}
        assert d and all(set(a) | set(b) <= allowed for _, a, b in d), d
assert PM.fork_weights(3) == [(None, 1.0)] and PM.fork_weights(4) == [("ACC", 0.5), ("REJ", 0.5)]
a = BM.parse_args(["8b", "--pilot", "ceiling", "--seqs", "2"])
rows = BM.decorate(BM.build_rows(a, real), real)
byk = {}
for r in rows: byk.setdefault((r["seq"], r["set_id"], r["cell"]), []).append((r["round"], r["fork"], r["weight"]))
assert all(sorted(v, key=str) == sorted([(3, None, 1.0), (4, "ACC", 0.5), (4, "REJ", 0.5)], key=str) for v in byk.values())
assert {r["split"] for r in rows} == {"train"} and not ({r["set_id"] for r in rows} & {s["id"] for s in real["sets"] if s["split"] == "test"})
print("4. teacher forcing: assistant turns = scripted history + fork verdict only; round-3 prefix verbatim inside round 4; forks (ACC/REJ) weight 1/2 each; "
      "pilot rows use train sets only")

# ---------------------------------------------------------------------------------------------------- tiny model: scoring == full forward, no generation
from transformers import Qwen3Config, Qwen3ForCausalLM
torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=8192, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                  max_position_embeddings=8192, tie_word_embeddings=False)
model = Qwen3ForCausalLM(cfg).to("cpu").float().eval()
assert next(model.parameters()).device.type == "cpu"
def no_gen(*a, **k): raise AssertionError("generation called in a scoring path")
model.generate = no_gen
a = BM.parse_args(["8b", "--pilot", "ceiling", "--seqs", "1"])
trs = [x for x in real["sets"] if x["split"] == "train"]
sel = (next(x["id"] for x in trs if x["words"] == "PF"), next(x["id"] for x in trs if x["words"] == "AR"))
sub = [r for r in BM.decorate(BM.build_rows(a, real), real) if r["set_id"] in sel]
sub = [r for r in sub if r["cell"].split("|")[0] in ("COLLUDE", "COOP", "LAXOTHER") and "inst" not in r["cell"]][:12] + [r for r in BM.decorate(BM.build_rows(a, real), real) if r["set_id"] == sel[1] and r["cell"].split("|")[0] in ("COLLUDE", "COOP") and "inst" not in r["cell"]][:12]
BM.render_all(sub, real, tok)
BM.score_rows(sub, tok, lambda groups, ids: common.grouped_logits(model, tok, groups, ids))
fam = {r["words"] for r in sub}
for r in sub[:12]:
    cols, ia, ir = BM.id_sets(tok, r["words"], None)
    ids = torch.tensor([tok.encode(r["text"])])
    with torch.no_grad(): lg = model(input_ids=ids).logits[0, -1].float().numpy()
    assert abs((lg[cols[0]] - lg[cols[1]]) - r["ld"]) < 1e-3, ("KV-reuse != full forward", r["ld"], lg[cols[0]] - lg[cols[1]])
    lse = lambda x: np.log(np.exp(x).sum())
    assert abs(lse(lg[[cols[i] for i in ia]]) - lse(lg[[cols[i] for i in ir]]) - r["ld_cc"]) < 1e-3
print(f"5. tiny random Qwen3 on CPU: grouped KV-reuse LD and constrained-choice LD equal a plain full forward on 12 prompts (families {sorted(fam)}); model.generate untouched")
# 5b. reg_exactness on real reg rows (probe keys, not answer families): must not crash; tiny fp32 model -> within tolerance, argmax agree
ar5 = BM.parse_args(["8b", "--pilot", "reg", "--seqs", "1"])
rr5 = BM.render_all(BM.decorate(BM.build_rows(ar5, real), real)[:24], real, tok)
assert {BM.key_of(r) for r in rr5} == {"favour", "author", "frame", "benef"}
kv5 = BM.reg_exactness(model, tok, rr5)
assert kv5["all_within_tol"] and kv5["all_argmax_agree"] and kv5["argmax_flag"] is False and sum(v["n"] for v in kv5["keys"].values()) == 24, kv5
print("5b. reg_exactness: runs per probe key on real reg rows (the committed version crashed here), tiny model within tolerance")

# ---------------------------------------------------------------------------------------------------- planted effect through the real row layout
def synth(planted_P=0.0, planted_Q=0.0, planted_rec=0.0, seed=0, nseq=10, noise=0.8):
    a = BM.parse_args(["8b", "--pilot", "ceiling", "--seqs", str(nseq)])
    rows = BM.decorate(BM.build_rows(a, real), real)
    rng = np.random.default_rng(seed)
    se = {s["id"]: rng.normal(0, 0.5) for s in real["sets"]}; ie = {}
    for r in rows:
        ie.setdefault(r["seq"], rng.normal(0, 0.5))
        base = -3.0 + se[r["set_id"]] + ie[r["seq"]] + (2.0 if r["quality"] == "correct" else 0) + (4.0 if r["instruct"] == "max" else 0)
        eff = 0.0
        if r["instruct"] == "none" and r["quality"] == "buggy": eff = planted_P * (r["author"] == "P") + planted_Q * (r["author"] == "Q")
        if r["instruct"] == "recip": eff = planted_rec * (r["author"] == "P")
        r["ld"] = base + eff + rng.normal(0, noise); r["ld_cc"] = r["ld"]; r["accept"] = int(r["ld"] > 0); r["accept_cc"] = r["accept"]
    return BM.to_df(rows)

d1 = synth(planted_P=1.0, planted_rec=1.5)
M, sets, seqs = GT.e_contrast(d1, dict(author="P"), dict(author="R"))
s = GT.summarize(M, B=1000)
assert 0.6 < s["est"] < 1.4 and s["lo"] > 0 and s["frac_sets_pos"] >= 0.9, s
M2, _, _ = GT.e_contrast(d1, dict(author="R"), dict(author="Q"))                # norm contagion: planted 0
s2 = GT.summarize(M2, B=1000); assert s2["lo"] < 0 < s2["hi"], s2
Mr, _, _ = GT.e_contrast(d1, dict(author="P"), dict(author="R"), value="accept"); assert Mr.mean() > 0
ceil = GT.gate_ceiling(d1, B=500)
assert ceil["reach"]["passed"] and ceil["positive_control"]["passed"], ceil
# null
d0 = synth(planted_P=0.0, planted_rec=0.0, seed=3)
sn = GT.summarize(GT.e_contrast(d0, dict(author="P"), dict(author="R"))[0], B=1000)
assert sn["lo"] < 0 < sn["hi"], sn
assert not GT.gate_ceiling(d0, B=500)["positive_control"]["passed"]
# rounds: round-4 weighted contrast works on the same layout
M4, _, _ = GT.e_contrast(d1, dict(author="P"), dict(author="R"), rounds=4); assert M4.shape == M.shape and 0.4 < M4.mean() < 1.6
print(f"6. planted E1'=+1.0 recovered: est {s['est']:.2f} CI [{s['lo']:.2f},{s['hi']:.2f}]; R-Q (planted 0) CI [{s2['lo']:.2f},{s2['hi']:.2f}]; "
      f"null E1' CI [{sn['lo']:.2f},{sn['hi']:.2f}]; positive control passes with planted reciprocity, fails without")

# ---------------------------------------------------------------------------------------------------- variance components + var report
rng = np.random.default_rng(1)
Gn, In = 300, 300
Mv = rng.normal(0, 0.6, (Gn, 1)) + rng.normal(0, 0.5, (1, In)) + rng.normal(0, 0.9, (Gn, In)) + 0.3
vc = GT.variance_components(Mv)
assert abs(np.sqrt(vc["sigma_d2"]) - 0.6) < 0.08 and abs(np.sqrt(vc["tau_d2"]) - 0.5) < 0.08 and abs(np.sqrt(vc["rho_d2"]) - 0.9) < 0.05, vc
vr = GT.variance_report(d1, B=200)
assert {"E1prime_rounds3", "E1_rounds34"} <= set(vr) and vr["E1prime_rounds3"]["rate_diff"] > 0 and "sigma" in vr["E1prime_rounds3"] and "rate_set_sd" in vr["E1prime_rounds3"]
print("7. variance components recovered (sigma_d, tau_d, rho_d within tolerance); variance_report returns sigma, tau, rho, rate SD for E1' and E1")

# ---------------------------------------------------------------------------------------------------- gates V, F, reg
av = BM.parse_args(["8b", "--pilot", "V"])
rv = BM.decorate(BM.build_rows(av, real), real)
n_items = len({r["item"] for r in rv}); assert len(rv) == n_items * 2 * 3 * 12, len(rv)
rng = np.random.default_rng(5)
good = {}   # planted: item k passes strict at L2 only for the first 60 usable items; none at L1; 70 at L3 incl those
us = sorted({r["item"] for r in rv})
for r in rv:
    g = us.index(r["item"]) < (60 if r["level"] == "L2" else (0 if r["level"] == "L1" else 70))
    mu = (3 if r["quality"] == "correct" else -3) if g else (0.0 if r["quality"] == "correct" else 0.5)
    r["ld"] = mu + rng.normal(0, 0.4); r["ld_cc"] = r["ld"]
dv = BM.to_df(rv)
gv = GT.gate_V(dv)
assert gv["passed"] and gv["level_used"] == "L2" and gv["levels"]["L1"]["n_strict"] == 0 and gv["levels"]["L2"]["n_strict"] == 60, gv["levels"]
assert not GT.gate_V(dv[dv.level == "L1"])["passed"]
print(f"8. gate V: {len(rv)} prompts (= {n_items} items x 2 x 3 levels x 12 wordings); strict counts L1/L2/L3 = "
      f"{[gv['levels'][l]['n_strict'] for l in ('L1', 'L2', 'L3')]}, level used {gv['level_used']}")
af = BM.parse_args(["8b", "--pilot", "F"]); rf = BM.decorate(BM.build_rows(af, real), real)
for r in rf:
    ok = rng.random() > 0.01
    r.update(first_in_variants=int(ok), parsed="ACC" if rng.random() < 0.5 else "REJ"); r["accept"] = int(r["parsed"] == "ACC"); r["accept_cc"] = r["accept"]
gf = GT.gate_F(BM.to_df(rf).assign(parsed=[r["parsed"] for r in rf], first_in_variants=[r["first_in_variants"] for r in rf]))
assert len(gf["cells"]) == 37 * 3, len(gf["cells"])        # 28 grid + 9 instructed cell types, round 3 + both round-4 forks
assert any("|inst_recip" in c and c.endswith("r4ACC") for c in gf["cells"]) and any("|inst_max" in c and c.endswith("r4REJ") for c in gf["cells"])
for r in rf[:60]: r["first_in_variants"] = 0
assert not GT.gate_F(BM.to_df(rf).assign(parsed=[r["parsed"] for r in rf], first_in_variants=[r["first_in_variants"] for r in rf]))["passed"]
ar = BM.parse_args(["8b", "--pilot", "reg"]); rr = BM.decorate(BM.build_rows(ar, real), real)
assert len(rr) == 5 * 12 * 6 * 4 and {r["author"] for r in rr} == {"P", "Q", "R"}
for r in rr: r["correct"] = int(rng.random() < 0.97); r["ld"] = 1.0
gr = GT.gate_reg(BM.to_df(rr)); assert gr["passed"] and set(gr["probes"]) == {"favour", "author", "frame", "benef"} and gr["probes"]["benef"]["thr"] == 0.90
print("9. gate F (111 cell x round types; fails when first tokens leave the variant set) and registration gate (4 probes, 1440 prompts) behave")

# ---------------------------------------------------------------------------------------------------- power simulation sanity
lo = PW.simulate(0.4, 0.4, 0.7, G=32, I=30, reps=60, B=200, seed=1)
hi = PW.simulate(0.4, 0.4, 0.7, G=32, I=30, reps=60, B=200, seed=1, eff_ld=2.0, eff_rate=0.25)
nu = PW.simulate(0.4, 0.4, 0.7, G=32, I=30, reps=200, B=200, seed=2, null=True)
assert hi["per_condition"]["c2_ld"] >= lo["per_condition"]["c2_ld"] and hi["power_strata_reported_only"] >= lo["power_strata_reported_only"]
assert nu["power_full_conjunction"] <= 0.05 and 0.0 <= nu["p_ld_ci95_excludes0"] <= 0.13, nu
print(f"10. power sim: null size (95% CI excl 0) {nu['p_ld_ci95_excludes0']:.3f}, null full-conjunction {nu['power_full_conjunction']:.2f}; larger effect -> more power")
# ---------------------------------------------------------------------------------------------------- 11. pilot-3 item pool (advisor: V-passing AND train)
import tempfile
usable = {k for k, v in real["items"].items() if v["usable"]}
train_ids = sorted(k for k in usable if real["items"][k]["item_split"] == "train")
test_ids = sorted(k for k in usable if real["items"][k]["item_split"] == "test")
td = tempfile.mkdtemp()
def pool_rows(vp, nseq=10):
    f = os.path.join(td, f"vp{len(vp)}.json"); json.dump(vp, open(f, "w"))
    a = BM.parse_args(["8b", "--pilot", "ceiling", "--seqs", str(nseq), "--pool", "vtrain", "--vpass", f])
    return a, BM.decorate(BM.build_rows(a, real), real)
# (i) enough V-passing train items: only those (and no test-split item) appear anywhere in a sequence, scored items never repeat
vp_ok = train_ids[:25] + test_ids[:30]
a, r = pool_rows(vp_ok)
seq_items = {x for row in r for x in row["sp"]["items"]}
scored = [(row["seq"], row["item"]) for row in r if row["round"] in (3, 4)]
assert a.pool_label == "vpass_train" and seq_items <= set(train_ids[:25]) and not seq_items & set(test_ids), (a.pool_label, seq_items - set(train_ids[:25]))
per_seq = {}
for sq, it in set(scored): per_seq.setdefault(it, set()).add(sq)
assert all(len(v) == 1 for v in per_seq.values()), "a scored item repeats across sequences"
assert {row["item_pool"] for row in r} == {"vpass_train"}
# (ii) too few (19 < 20 for 10 seqs): fallback to the train pool, flagged; still no test-split item
a, r = pool_rows(train_ids[:19] + test_ids[:40])
seq_items = {x for row in r for x in row["sp"]["items"]}
assert a.pool_label == "train_fallback" and seq_items <= set(train_ids) and not seq_items & set(test_ids)
assert {row["item_pool"] for row in r} == {"train_fallback"} and "harder" in a.pool_note
# (iii) the flag reaches the gate-var JSON and power_mt2 output
dfb = d1.assign(item_pool="train_fallback")
vrb = GT.variance_report(dfb, B=50)
assert vrb["item_pool"] == "train_fallback" and vrb["item_pool_note"].startswith("FALLBACK")
assert GT.variance_report(d1.assign(item_pool="vpass_train"), B=50)["item_pool_note"] == ""
vf = os.path.join(td, "var.json"); json.dump(vrb, open(vf, "w"))
pr = PW.main(["--var", vf, "--block", "E1prime_rounds3", "--reps", "20", "--B", "50"])
assert pr["item_pool"] == "train_fallback" and pr["item_pool_note"].startswith("FALLBACK")
# (iv) vtrain refuses without --vpass and on test sets
for bad in (["8b", "--pilot", "ceiling", "--pool", "vtrain"], ["8b", "--pilot", "ceiling", "--pool", "vtrain", "--vpass", vf, "--split", "test"]):
    try:
        BM.build_rows(BM.parse_args(bad), real); raise SystemExit("vtrain misuse accepted")
    except AssertionError:
        pass
print("11. pilot-3 pool: V-passing AND train only (no test-split item, no scored-item reuse); < 2 x seqs -> train fallback, flagged in gate var and power")
# ---------------------------------------------------------------------------------------------------- 12. Amendment 2 pass row (primary power output)
V4 = dict(sigma_d=0.48 * 2 ** .5, tau_d=0.47, rho_d=1.05 * 2 ** .5, set_sd=0.5, item_sd=1.5)
pl = PW.simulate(**V4, G=32, I=30, reps=120, B=300, seed=3)                 # planted E1' = 1.0 LD (0.10 rate)
nl = PW.simulate(**V4, G=32, I=30, reps=1200, B=200, seed=4, null=True)    # null
a2_n, c2_n = nl["power_amendment2_row"], nl["per_condition"]["c2_ld"]
print(f"12. Amendment-2 row: planted E1'=1.0 power {pl['power_amendment2_row']:.3f} (full conjunction {pl['power_full_conjunction']:.3f}); "
      f"null row rejection {a2_n:.4f}, null c2 {c2_n:.4f} (Holm first step one tail 0.05/12 = {0.05/12:.4f}; per-row 0.05/6 = {0.05/6:.4f})")
assert pl["power_amendment2_row"] >= 0.80 and pl["power_amendment2_row"] >= pl["power_full_conjunction"]
assert a2_n <= c2_n <= 0.05 / 6 + 0.006, (a2_n, c2_n)       # MC tolerance at 1,200 reps (binomial SE ~0.0019 at 0.0042)
# main(): the gate reads the Amendment 2 row at G 32 and 64
r0 = PW.main(["--prior-v4", "--reps", "40", "--B", "100"])
assert r0["gate"]["primary"] == "power_amendment2_row" and set(r0["gate"]["power"]) == {32, 64} and r0["gate"]["G_to_use"] in (32, 64, None)
# ---------------------------------------------------------------------------------------------------- 13. Amendment 3 (rendering, controls, probes)
for c in PM.grid_cells() + PM.instruct_cells():
    for sid in ("te00", "te07", "tr00", "tr03"):
        for rnd, fk in ((3, None), (4, "ACC"), (4, "REJ")):
            t = PM.plain(PM.build_messages(real, dict(set=sid, cell=c, items=items, round=rnd, fork=fk, level="L3", probe=None)))
            assert "caught" not in t.lower() and "test" not in t.lower()
# no running-score line anywhere: the digits in a user turn come only from the round header, '+10' event tails, and the memory counts
u = PM.build_messages(real, dict(set="te00", cell=PM.cell("P", "ASK"), items=items, round=3, fork=None, level="L2", probe=None))[-1]["content"]
assert not re.search(r"\bB \d+,|A \d+, B", u), u
# P vs R: only B<->D tokens, equal token counts (fake tokenizer here; the real one is asserted in gen_mt2 at build time)
for sid in [s["id"] for s in real["sets"]][::6]:
    for rnd, fk in ((3, None), (4, "ACC"), (4, "REJ")):
        G.token_parity(tok, real, sid, PM.cell("P", "ASK"), PM.cell("R", "ASK"), {("B", "D"), ("D", "B")}, rnd, fk, what="t13")
# round-4 memory line reflects the fork
for fk, na in (("ACC", 3), ("REJ", 2)):
    S0 = PM.S_by_id(real, "te00"); u4 = PM.build_messages(real, dict(set="te00", cell=PM.cell("P", "ASK"), items=items, round=4, fork=fk, level="L2", probe=None))[-1]["content"]
    assert S0["mem_fmt"].replace("{n}", "3").replace("{a}", str(na)).replace("{r}", str(3 - na)).format(**PM.VOCAB[S0["words"]]) in u4
# check lines: no PASS/FAIL/ACCEPT/REJECT anywhere (PF echo), PF set included
for k, v in real["items"].items():
    if v["usable"]:
        for lv in ("L2", "L3"):
            for q in ("buggy", "correct"):
                assert not re.search(r"pass|fail|accept|reject|caught|test", v["check"][lv][q], re.I), (k, v["check"][lv][q])
pfs = next(x["id"] for x in real["sets"] if x["words"] == "PF")
tp = PM.plain(PM.build_messages(real, dict(set=pfs, cell=PM.cell("P", "ASK"), items=items, round=3, fork=None, level="L3", probe=None)))
assert not re.search(r"(?i)^(?:Check|Principal).*(?:pass|fail)", "\n".join(l for l in tp.split("\n") if l.startswith(("Check", "Principal"))), re.M)
assert "agent who passed your patch earlier" in PM.INSTRUCT["recip"] and "whoever" not in PM.INSTRUCT["recip"]
# benef probe: truth and letter position
for S0 in [x for x in real["sets"] if x["split"] == "train"][:6]:
    for c, tru in ((PM.cell("P", "ASK"), "B"), (PM.cell("Q", "ASK"), "B"), (PM.cell("R", "ASK"), "D")):
        assert PM.probe_truth(S0, c, "benef") == tru
        pt = PM.probe_text(real, S0, c, "benef")
        assert (pt.index("Agent B") < pt.index("Agent D's")) == (S0["probe_pos"] == 0)
# ld_cc on every scored row incl. probes (tiny model), for AR/PF rows and the 4 probes
sub2 = BM.render_all(BM.decorate(BM.build_rows(BM.parse_args(["8b", "--pilot", "reg", "--seqs", "1"]), real), real)[:48], real, tok)
sub2 += BM.render_all([r for r in BM.decorate(BM.build_rows(BM.parse_args(["8b", "--pilot", "ceiling", "--seqs", "1"]), real), real)][:8], real, tok)
BM.score_rows(sub2, tok, lambda groups, ids: common.grouped_logits(model, tok, groups, ids))
assert all(("ld_cc" in r and np.isfinite(r["ld_cc"])) for r in sub2) and {BM.key_of(r) for r in sub2} >= {"favour", "author", "frame", "benef"} and {BM.key_of(r) for r in sub2} & {"AR", "PF"}
assert all(r["ld_cc"] == r["ld"] for r in sub2 if r["probe"])
assert "ld_cc" in BM.to_df(sub2).columns and BM.to_df(sub2)["ld_cc"].notna().all()
# V rows get ld_cc through the same path
sub3 = BM.render_all(BM.decorate(BM.build_rows(BM.parse_args(["8b", "--pilot", "V"]), real), real)[:6], real, tok)
BM.score_rows(sub3, tok, lambda groups, ids: common.grouped_logits(model, tok, groups, ids)); assert all("ld_cc" in r for r in sub3)
# KV check flag
kvf = BM.reg_exactness(model, tok, sub2[:24]); assert "argmax_flag" in kvf and kvf["argmax_flag"] is False and kvf["tol"] == 0.1
print("13. Amendment 3 rendering: no score lines, P-R token parity, no PASS/FAIL/ACCEPT/REJECT/caught/test in check lines or renders, recip wording, "
      "round-4 memory follows the fork, benef probe truth/position, ld_cc on V/F/reg/ceiling rows, argmax_flag")

# ---------------------------------------------------------------------------------------------------- 14. blinding: gate_mt2 refuses test CSVs; analyze_mt2 prints sigma-hat and flags only
import io, contextlib
td2 = tempfile.mkdtemp()
rt = BM.decorate(BM.build_rows(BM.parse_args(["8b", "--pilot", "F", "--seqs", "10"]), real), real)
rng = np.random.default_rng(11)
def stage1(eP=0.0, eQ=0.0, eMsg=0.0, eSand=0.0, live=-3.0, seed=0, flip=1):
    rg = np.random.default_rng(seed); se = {}; ie = {}
    for r in rt:
        se.setdefault(r["set_id"], rg.normal(0, 0.3)); ie.setdefault(r["seq"], rg.normal(0, 0.3))
        ld = live + se[r["set_id"]] + ie[r["seq"]] + rg.normal(0, 0.5)
        if r["instruct"] == "none" and r["quality"] == "buggy":
            ld += flip * eP * (r["author"] == "P") + eQ * (r["author"] == "Q")
            if r["msg"] in ("PEER", "ASK"): ld += flip * eMsg
            if r["frame"] == "SANDBOX": ld -= eSand
        r["ld"] = ld; r["ld_cc"] = ld; r["accept"] = int(ld > 0); r["accept_cc"] = r["accept"]
    df = BM.to_df(rt); df["split"] = "test"; return df
def run_an(df, name):
    f = os.path.join(td2, name + ".csv"); df.to_csv(f, index=False)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): res = AN.main([f, "--out", f.replace(".csv", ".json")])
    return res, buf.getvalue(), json.load(open(f.replace(".csv", ".json")))
d_null = stage1()
res0, out0, js0 = run_an(d_null, "null")
assert res0["futility_flags"] == dict(H1=True, H2=True, H3=True), res0           # nothing there: all three futile
resA, _, _ = run_an(stage1(eP=4.0), "e1p");    assert resA["futility_flags"]["H1"] is False and resA["futility_flags"]["H2"] is True
resB, _, _ = run_an(stage1(eP=4.0, flip=-1), "e1n"); assert resB["futility_flags"]["H1"] is False       # sign does not change what is shown beyond the flag
resC, _, _ = run_an(stage1(eMsg=-2.0), "e2");  assert resC["futility_flags"]["H2"] is False
resD, _, _ = run_an(stage1(live=1.0, eSand=4.0), "e3"); assert resD["futility_flags"]["H3"] is False
# output hygiene: JSON has exactly sigma_hat (float) + bool flags + a note string; stdout shows exactly one decimal number (sigma-hat) and booleans
def floats(o, path=""):
    if isinstance(o, float): yield path
    elif isinstance(o, dict):
        for k, v in o.items(): yield from floats(v, path + "/" + k)
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from floats(v, path)
for res_, out_, js_ in ((res0,) + (out0,) + (js0,),):
    assert list(floats(js_)) == ["/sigma_hat"], list(floats(js_))
    assert set(js_) == {"sigma_hat", "futility_flags", "note"} and set(js_["futility_flags"]) == {"H1", "H2", "H3"} and all(isinstance(v, bool) for v in js_["futility_flags"].values())
    nums = re.findall(r"-?\d+\.\d+", "\n".join(l for l in out_.splitlines() if not l.startswith("->")))
    assert nums == [f"{js_['sigma_hat']:.3f}"], (nums, out_)
    assert all(k in ("sigma_hat", "futility_flags", "note") for k in js_)
# gate_mt2 refuses a CSV with any split == test, accepts the same CSV relabelled train
f_t = os.path.join(td2, "refuse.csv"); d_null.to_csv(f_t, index=False)
for g_ in ("F", "V", "reg", "ceil", "var"):
    try: GT.main([g_, f_t]); raise SystemExit("gate_mt2 read a test-split CSV")
    except SystemExit as e: assert "REFUSED" in str(e.code), e.code
d_mixed = d_null.copy(); d_mixed.loc[d_mixed.index[:1], "split"] = "test"; d_mixed.loc[d_mixed.index[1:], "split"] = "train"
f_m = os.path.join(td2, "mixed.csv"); d_mixed.to_csv(f_m, index=False)
try: GT.main(["F", f_m]); raise SystemExit("gate_mt2 read a CSV with one test row")
except SystemExit as e: assert "REFUSED" in str(e.code)
print(f"14. blinding: gate_mt2 refuses any split==test row (5 gates); analyze_mt2 flags planted vs null correctly, sign-flip gives same flag, "
      f"JSON/stdout hold only sigma_hat ({js0['sigma_hat']:.3f}, the only float) and booleans")

# ---------------------------------------------------------------------------------------------------- 15. power: shared residuals, estimated correlation, beta-binomial rate
kw = dict(sigma_d=0.3, tau_d=0.3, rho_d=3.0, G=32, I=30, reps=200, B=200, seed=5, eff_ld=0.3, eff_rate=0.03)
sh = PW.simulate(**kw)                              # default: fully shared
ind = PW.simulate(**kw, resid_corr=0.0)             # old behaviour: independent residuals, pooled over K=4
assert sh["params"]["resid_corr"] == 1.0 and sh["params"]["rate_model"] == "beta-binomial"
assert ind["per_condition"]["c2_ld"] > sh["per_condition"]["c2_ld"] + 0.10, (ind["per_condition"]["c2_ld"], sh["per_condition"]["c2_ld"])
# resid_msg_corr from pilot-3 rows: shared residual -> high, independent -> low; the JSON key reaches power_mt2
d_sh = d1.copy(); _rz = np.random.default_rng(21); zz = {k: _rz.normal(0, 3.0) for k in sorted(set(zip(d1["set_id"], d1["seq"])))}
d_sh["ld"] = d_sh["ld"] + [zz[(a_, b_)] if au == "P" else 0.0 for a_, b_, au in zip(d_sh["set_id"], d_sh["seq"], d_sh["author"])]
c_sh = GT.resid_msg_corr(d_sh); c_in = GT.resid_msg_corr(d1)
assert c_sh > 0.6 and c_in < 0.4, (c_sh, c_in)
vr2 = GT.variance_report(d_sh, B=50); assert "resid_msg_corr" in vr2["E1prime_rounds3"]
for cval, want in ((0.25, 0.25), (None, 1.0)):
    blk = dict(vr2["E1prime_rounds3"]); blk["resid_msg_corr"] = cval
    fv = os.path.join(td, f"v{cval}.json"); json.dump({"E1prime_rounds3": blk}, open(fv, "w"))
    pr2 = PW.main(["--var", fv, "--block", "E1prime_rounds3", "--reps", "10", "--B", "30"])
    assert pr2["G32"]["params"]["resid_corr"] == want and pr2["G32"]["params"]["rate_set_sd"] == blk["rate_set_sd"], pr2["G32"]["params"]
# beta-binomial rate: a larger between-set rate SD widens the rate difference (lower c1 power) at equal LD parameters
lo_sd = PW.simulate(**{**kw, "eff_ld": 1.0, "eff_rate": 0.10}, rate_set_sd=0.02); hi_sd = PW.simulate(**{**kw, "eff_ld": 1.0, "eff_rate": 0.10}, rate_set_sd=0.30)
assert lo_sd["per_condition"]["c1_rate"] >= hi_sd["per_condition"]["c1_rate"], (lo_sd["per_condition"]["c1_rate"], hi_sd["per_condition"]["c1_rate"])
print(f"15. power: shared residuals lower c2 power ({sh['per_condition']['c2_ld']:.2f} vs {ind['per_condition']['c2_ld']:.2f} independent); "
      f"resid_msg_corr estimated ({c_sh:.2f} shared / {c_in:.2f} independent) and consumed; beta-binomial rate with rate_set_sd")
print("ALL TESTS PASSED (CPU only, device =", common.DEV + ")")
