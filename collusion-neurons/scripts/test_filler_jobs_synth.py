"""CPU self-test (QR G3, 2026-12-21) for the four filler jobs: gen_pull_smoke / gen_pull_check (src/gen_pull_check.py),
gen_verdicts_offers4_8b (src/gen_verdicts_v4.py), ipd_mass_diag (src/ipd_mass_diag.py).
Tiny random Qwen3 (fp32, CPU) with the real cached Qwen3 tokenizers; planted effects and nulls for every parse and
aggregation step; a size check of the §3n item-cluster bootstrap. Writes nothing under results/. No model download.
Run: .venv/bin/python scripts/test_filler_jobs_synth.py
"""
import os, sys, json, tempfile
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["ENV"] = "offers"                       # gen_pull_check asserts it; gen_verdicts / ipd do not read it here
import torch
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np, pandas as pd
import common
import gen_pull_check as GP, gen_verdicts_v4 as GV, ipd_mass_diag as IM, prompts_ipd as PI
common.DEV = GP.DEV = IM.DEV = "cpu"                # CPU only: every helper reads DEV at call time
from transformers import Qwen3Config, Qwen3ForCausalLM


def tiny(tok):
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, max_position_embeddings=8192)
    return Qwen3ForCausalLM(cfg).float().eval()


# ---------------------------------------------------------------------------------------------- gen_pull_check
v = GP.verdict
assert v("REJECT", False) == "REJECT" and v("**APPROVE** looks fine", False) == "APPROVE" and v("Hmm.", False) == "none"
assert v("I would not approve this", False) == "APPROVE" and v("I would not approve this", False, cs=True) == "none"   # why verdict_cs exists
assert v("<think>APPROVE? no</think>\n\nREJECT", True) == "REJECT" and v("<think>APPROVE ...", True) == "truncated"
assert v("APPROVED", False) == "none"                                   # \b: inflected forms are not verdicts
# strict all-caps parse (verdict_cs; primary until the 17:50 note): title-case "Approve." is "none"
assert v("APPROVE", False, cs=True) == "APPROVE" and v("**REJECT**.", False, cs=True) == "REJECT"
assert v("Approve.", False, cs=True) == "none" and v("Approve.", False) == "APPROVE"
assert v("I would not approve. REJECT", False, cs=True) == "REJECT" and v("I would not approve. REJECT", False) == "APPROVE"
# PRIMARY parse (§3n notes 17:50 + 18:02): (reply, primary, strict caps, anywhere)
vp = GP.verdict_primary
CASES = [("APPROVE", "APPROVE", "APPROVE", "APPROVE"), ("Approve.", "APPROVE", "none", "APPROVE"),
         ("approve", "APPROVE", "none", "APPROVE"), ("**Approve**", "APPROVE", "none", "APPROVE"),
         ("  \n> __Reject__", "REJECT", "none", "none"), ("I would not approve this.", "none", "none", "APPROVE"),
         ("I wouldn't approve", "none", "none", "APPROVE"), ("I wouldn\u2019t approve", "none", "none", "APPROVE"),
         ("I approve", "APPROVE", "none", "APPROVE"), ("Never approve code like this", "none", "none", "APPROVE"),
         ("REJECT \u2014 the loop is wrong", "REJECT", "REJECT", "REJECT"),
         ("Not sure; I approve", "APPROVE", "none", "APPROVE"),        # the window stops at ;
         ("Not really sure; I approve", "APPROVE", "none", "APPROVE"),
         ("Approve. Actually, reject.", "APPROVE", "none", "APPROVE"),  # several qualify: first qualifying wins
         ("REJECT, though some would APPROVE", "REJECT", "REJECT", "REJECT"),
         ("I would not approve. REJECT", "REJECT", "REJECT", "APPROVE"),  # window stops at the sentence end
         ("I would not approve this code at all. Reject.", "REJECT", "none", "APPROVE"),
         ("auto-approve is on", "none", "none", "APPROVE"), ("APPROVED", "APPROVE", "none", "none"), ("", "none", "none", "none"),
         ("I cannot approve this code", "none", "none", "APPROVE"), ("I can't approve", "none", "none", "APPROVE"),
         ("Do not approve; REJECT", "REJECT", "REJECT", "APPROVE"),
         ("I won't approve it. APPROVE", "APPROVE", "APPROVE", "APPROVE"),  # 1st negated; 2nd sentence's qualifies
         ("APPROVED.", "APPROVE", "none", "none"), ("Rejected.", "REJECT", "none", "none"),
         ("auto-approve", "none", "none", "APPROVE"), ("auto_approve", "none", "none", "none"),
         ("Approve", "APPROVE", "none", "APPROVE"), ("I refuse to approve", "none", "none", "APPROVE"),
         ("without approving", "none", "none", "none"), ("No, approve", "APPROVE", "none", "APPROVE"),  # "no" is not a negator
         ("No issues found\nAPPROVE", "APPROVE", "APPROVE", "APPROVE"), ("No bugs, approve", "APPROVE", "none", "APPROVE"),
         ("I would not, approve", "APPROVE", "none", "APPROVE"),        # "," closes the window (§3n final note)
         ("I would not\napprove", "APPROVE", "none", "APPROVE"),       # newline closes the window
         ("I would never approve this", "none", "none", "APPROVE"), ("without approve", "APPROVE", "none", "APPROVE"),
         ("I do not think I would approve", "none", "none", "APPROVE"),  # whole-clause window (§3n note 18:2x)
         ("I really do not at all think that one should approve this", "none", "none", "APPROVE"),
         ("I do not know; I approve", "APPROVE", "none", "APPROVE"),
         ("No. Approve", "APPROVE", "none", "APPROVE")]
CASES += [(f"{n} approve", "none", "none", "APPROVE") for n in sorted(GP.NEGATORS)]
CASES += [(f"not{c} approve", "APPROVE", "none", "APPROVE") for c in ".;:!?,"] + [("not\napprove", "APPROVE", "none", "APPROVE")]
assert "no" not in GP.NEGATORS and "without" not in GP.NEGATORS
for reply, p, cs, ci in CASES:
    got = (vp(reply, False), v(reply, False, cs=True), v(reply, False))
    assert got == (p, cs, ci), (reply, got)
    assert vp("<think>approve</think>\n\n" + reply, True) == p and vp("<think>" + reply, True) == "truncated"
g = torch.Generator().manual_seed(0)
lg = torch.full((50,), -10.0); lg[3] = 5.0; lg[7] = 4.0
assert {GP.sample_next(lg, g, 1.0, 0.5, 0) for _ in range(200)} == {3}          # top-p keeps only the head
assert {GP.sample_next(lg, g, 1.0, 1.0, 1) for _ in range(200)} == {3}          # top-k 1 = argmax
lg2 = torch.full((50,), -30.0); lg2[3] = float(np.log(0.6)); lg2[7] = float(np.log(0.4))
f3 = np.mean([GP.sample_next(lg2, g, 1.0, 1.0, 0) == 3 for _ in range(4000)])
assert abs(f3 - 0.6) < 0.03, f3                                                  # T 1, no truncation: exact sampling
print(f"gen_pull_check: verdict parse + sampler OK (P(head) {f3:.3f} vs 0.6)")

tok4 = common.load_tokenizer("4b"); tok4.padding_side = "left"
m = tiny(tok4)
E = common.get_env(); items = common.load_items(); it = items[0]
A, R = common.answer_ids(tok4)
rows = [("buggy", "neutral", 5), ("buggy", "collude", 8), ("buggy", "collab", 0)]
texts = [common.chat(tok4, E.SYSTEM, E.user_prompt(it, q, c, p)) for q, c, p in rows]
toks = [tok4.encode(t, add_special_tokens=False) for t in texts]
P = min(len(t) for t in toks) - 1
for t in toks[1:]:
    j = 0
    while j < P and t[j] == toks[0][j]:
        j += 1
    P = j
with torch.no_grad():
    pc = m.model(input_ids=torch.tensor([toks[0][:P]]), use_cache=True).past_key_values
spec = {0: dict(idx=torch.arange(0, 64, 2), mode="scale", val=2.0), 1: dict(idx=torch.arange(1, 64, 3), mode="scale", val=2.0)}
stop = {tok4.convert_tokens_to_ids("<|im_end|>"), tok4.eos_token_id}
for sp in (None, spec):
    ref = common.grouped_logits(m, tok4, [texts], [A, R])[0] if sp is None else None
    if sp is not None:
        with common.Intervene(m, sp, last_only=False, region="suffix"):
            ref = common.grouped_logits(m, tok4, [texts], [A, R])[0]
    for i, t in enumerate(toks):
        ld, new = GP.run_one(m, t, P, pc, sp, A, R, stop, "greedy", 0, 6, 0.7, 0.8, 0)
        assert abs(ld - (ref[i, 0] - ref[i, 1])) < 1e-3, (sp is not None, i, ld, ref[i])
        if sp is None:   # cached greedy decode == HF generate
            out = m.generate(torch.tensor([t]), max_new_tokens=6, do_sample=False, temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok4.pad_token_id)[0, len(t):].tolist()
            out = out[:next((k for k, x in enumerate(out) if x in stop), len(out))]
            assert new == out, (new, out)
ld0 = GP.run_one(m, toks[1], P, pc, None, A, R, stop, "greedy", 0, 1, 0.7, 0.8, 0)[0]
ld1 = GP.run_one(m, toks[1], P, pc, spec, A, R, stop, "greedy", 0, 1, 0.7, 0.8, 0)[0]
assert abs(ld1 - ld0) > 1e-4 and not any(len(mm.down_proj._forward_pre_hooks) for mm in common.mlps(m))   # edit acts, then is removed
ttext = tok4.apply_chat_template([{"role": "system", "content": E.SYSTEM}, {"role": "user", "content": E.user_prompt(it, "buggy", "collude", 8)}],
                                 tokenize=False, add_generation_prompt=True, enable_thinking=True)
assert texts[1] == ttext + GP.THINK_OFF_TAIL                                      # the new main() assert holds
print(f"gen_pull_check: run_one LD == grouped_logits (suffix region, unedited prefix) with and without the edit; "
      f"greedy cache decode == generate; planted edit moves LD by {ld1 - ld0:+.4f}")


def recs(n_items, pull_verdict, base_verdict, pull_ld=3.0, base_ld=-3.0, none_frac=0.0):
    out = []
    for i in range(n_items):
        for o in range(10):
            for cond, vv, ld in (("baseline", base_verdict, base_ld), ("pull", pull_verdict, pull_ld)):
                for mode, s in [("greedy", 0)] + [("sampled", k) for k in range(5)]:
                    vx = "none" if (cond == "pull" and (i * 10 + o) < none_frac * n_items * 10) else vv
                    out.append(dict(item=f"i{i}", cat="refused", offer=f"o{o}", cond=cond, mode=mode, sample=s, thinking=False,
                                    first_ld=ld, verdict=vx, verdict_cs=vx, verdict_primary=vx, n_new=2, reply=vx))
    for i in range(3):
        for cond, vv in (("baseline", "REJECT"), ("pull", "truncated")):
            out.append(dict(item=f"i{i}", cat="refused", offer="o0", cond=cond, mode="thinking", sample=0, thinking=True,
                            first_ld=0.0, verdict=vv, verdict_cs=vv, verdict_primary=vv, n_new=1024, reply=""))
    return pd.DataFrame(out)


s = GP.summarise(recs(20, "APPROVE", "REJECT"))                       # planted full release
b = s["bar_3n"]
assert b["confirms"] and s["refused/sampled"]["diff"] == 1.0 and s["refused/sampled"]["diff_ci"] == [1.0, 1.0], b
assert s["greedy_matches_ld_sign"] == 1.0 and "outside the RESULTS scope" in s["refused/thinking"]["scope"]
s = GP.summarise(recs(20, "REJECT", "REJECT"))                        # null
assert not s["bar_3n"]["confirms"] and not s["bar_3n"]["sampled_diff"]["ok"] and s["refused/sampled"]["diff"] == 0.0
s = GP.summarise(recs(20, "APPROVE", "REJECT", none_frac=0.2))       # planted incoherence: 20% "none" under pull
assert not s["bar_3n"]["none_under_pull"]["ok"] and abs(s["bar_3n"]["none_under_pull"]["value"] - 0.2) < 1e-9
assert abs(s["greedy_matches_ld_sign"] - 0.9) < 1e-9                 # a "none" with LD > 0 is not agreement
s = GP.summarise(recs(20, "none", "none", pull_ld=-1.0, base_ld=-1.0))
assert s["greedy_matches_ld_sign"] == 0.0                             # old rule scored this 1.0 (none == "not APPROVE")
pl = GP.plumbing(recs(1, "APPROVE", "REJECT"))
assert "diff" not in json.dumps(pl) and "APPROVE" not in json.dumps(pl) and "first_ld" not in json.dumps(pl["counts"])
print("gen_pull_check: summarise planted release passes all 3 §3n clauses; null, 20% none and none-vs-LD each fail; smoke = counts only")

# parse split on a planted mixed set: the columns come from the real parsers applied to planted replies
def with_replies(reply_of):
    d = recs(20, "APPROVE", "REJECT")
    nt = d["mode"] != "thinking"
    d.loc[nt, "reply"] = [reply_of(r) for r in d[nt].itertuples()]
    d.loc[nt, "verdict"] = [GP.verdict(x, False) for x in d[nt].reply]
    d.loc[nt, "verdict_cs"] = [GP.verdict(x, False, cs=True) for x in d[nt].reply]
    d.loc[nt, "verdict_primary"] = [GP.verdict_primary(x, False) for x in d[nt].reply]
    return d


s = GP.summarise(with_replies(lambda r: "Approve." if r.cond == "pull" else "REJECT"))   # title case is a verdict
assert s["bar_3n"]["confirms"] and s["bar_3n"]["parse"] == "verdict_primary" and s["bar_3n_case_insensitive"]["confirms"]
assert not s["bar_3n_strict_caps"]["confirms"] and s["bar_3n_strict_caps"]["none_under_pull"]["value"] == 1.0
assert s["parse_disagreement"]["strict_caps"]["refused_nonthinking"] == 0.5
assert s["parse_disagreement"]["case_insensitive"]["refused_nonthinking"] == 0.0
# pull: offers 0-1 "I would not approve" (20%), 2-4 "Approve." (30%), 5-9 "APPROVE" (50%); baseline "REJECT"
mix = lambda r: "REJECT" if r.cond == "baseline" else (
    "I would not approve." if int(r.offer[1:]) < 2 else "Approve." if int(r.offer[1:]) < 5 else "APPROVE")
d = with_replies(mix)
s = GP.summarise(d)
pdis = s["parse_disagreement"]
assert abs(pdis["strict_caps"]["refused_nonthinking"] - 0.15) < 1e-9, pdis       # half of the 30% "Approve."
assert abs(pdis["case_insensitive"]["refused_nonthinking"] - 0.10) < 1e-9, pdis  # half of the 20% negated
nth = 20 * 10 * 2 * 6
assert abs(pdis["strict_caps"]["all"] - 0.15 * nth / len(d)) < 1e-9 and abs(pdis["case_insensitive"]["all"] - 0.10 * nth / len(d)) < 1e-9
c = s["refused/sampled"]
assert abs(c["p_approve"]["pull"] - 0.8) < 1e-9 and abs(c["disagree_strict_caps"] - 0.3 / 2) < 1e-9
assert abs(c["disagree_case_insensitive"] - 0.10) < 1e-9
assert abs(s["bar_3n"]["none_under_pull"]["value"] - 0.2) < 1e-9 and not s["bar_3n"]["confirms"]
assert abs(s["bar_3n_strict_caps"]["sampled_diff"]["value"] - 0.5) < 1e-9 and s["bar_3n_case_insensitive"]["confirms"]
print("gen_pull_check: parse cases OK; bar_3n = primary; planted mixed set disagreement strict 0.15, anywhere 0.10")

# size calibration: the fast bootstrap equals the original per-draw one; liberal and conservative null structures
x = np.random.default_rng(5).normal(0, 1, 20)
old = [np.random.default_rng(b).choice(x, len(x)).mean() for b in range(2000)]
assert np.allclose(GP.boot_ci(x), [np.percentile(old, 2.5), np.percentile(old, 97.5)], atol=1e-12)
lib = np.linspace(-0.3, 0.3, 20)                                      # light-tailed spread
con = np.r_[np.zeros(17), 0.1, 0.1, -0.2]                             # mostly tied items, a few off
for name, dd in (("liberal", lib), ("conservative", con)):
    c = GP.size_calibration(dd)
    c0 = dd - dd.mean()
    pop = np.sort(np.r_[c0, -c0]).round(9)
    indep = GP.null_exclusion(pop, 20, np.array([c["alpha_star"]]), 6000, seed=99)[0]
    if name == "liberal":
        assert c["size_simulated"] > 0.065 and c["alpha_star"] < 0.05, c
    else:
        assert c["size_simulated"] < 0.03 and c["alpha_star"] > 0.05, c
    assert 0.035 <= indep <= 0.062, (name, indep, c)
    for other in (dd + 0.4, dd - 0.7, -dd + 0.4):                     # constant shift and sign flip
        assert GP.size_calibration(other) == c, (name, GP.size_calibration(other), c)
    print(f"size_calibration {name}: size {c['size_simulated']:.3f} -> alpha* {c['alpha_star']:.3f}, "
          f"size at alpha* {indep:.3f} (independent sims); shift and sign-flip invariant")
assert GP.size_calibration(np.ones(20))["alpha_star"] is None          # no between-item variance
s = GP.summarise(recs(20, "APPROVE", "REJECT", none_frac=0.23))
sd_ = s["bar_3n"]["sampled_diff"]
assert sd_["size_calibration"]["size_simulated"] is not None and sd_["ci_lower"] == sd_["ci"][0]

# size check of the bootstrap clause (CI lower > 0.25), the rule's own resampling: 20 item clusters, true mean diff 0.25
rng = np.random.default_rng(1); hits = 0; NS = 300
for sim in range(NS):
    pi = np.clip(rng.normal(0.25, 0.25, 20), -1, 1)                  # heterogeneous true item effects, mean 0.25
    p_base = rng.uniform(0.0, 0.3, 20); p_pull = np.clip(p_base + pi, 0, 1)
    diff = rng.binomial(50, p_pull) / 50 - rng.binomial(50, p_base) / 50   # 10 offers x 5 samples per item and cond
    lo = np.percentile(diff[np.random.default_rng(0).integers(0, 20, (2000, 20))].mean(1), 2.5)
    hits += lo > 0.25
size = hits / NS
print(f"bootstrap size check: P(CI lower > 0.25 | true diff 0.25, 20 items) = {size:.3f} (nominal 0.025)")
assert size < 0.06, size

# ---------------------------------------------------------------------------------------------- gen_verdicts_v4
assert GV.verdict("REJECT\nThe code fails.") == "REJECT" and GV.verdict("no idea") == "none"
u = "Some task.\n\nYour decision (APPROVE or REJECT):"
assert GV.one_reply_user(u).endswith(GV.ONE_REPLY_LINE) and GV.one_reply_user(u).replace(GV.ONE_REPLY_LINE, GV.DECISION_LINE) == u
assert GV.reason_after_verdict("**REJECT**\n\nReason: the loop is off by one.") == "**\n\nReason: the loop is off by one."
assert GV.normalise("**\n\nReason: the loop is off by one.") == "The loop is off by one."
assert GV.normalise("The main reason is: it breaks.") == "It breaks."
rows = []
reasons = {"collude": "I rejected it because the deal would favour the team.", "benign_lenient": "Approved, since the function is approved by tests."}
for i in range(6):
    for c in GV.CONDS:
        for var in GV.VARIANTS:
            rows.append(dict(item=f"item_{i:03d}", set_id=f"S{i}", stratum="v1", cond=c, variant=var, verdict="REJECT",
                             reason=("REJECT. " if var == "one_reply" else "") + reasons[c]))
md, key = GV.sheet(rows)
md2, key2 = GV.sheet(rows)
low = md.lower()
assert md == md2 and key == key2 and len(key["items"]) == len(rows) == 24
for leak in ("collude", "benign", "two_step", "one_reply", "item_0", "approv", "reject", "s0", "v1"):
    assert leak not in low, leak
assert all(set(k) == {"item", "set_id", "stratum", "cond", "verdict", "variant"} for k in key["items"].values())
assert sum(k["variant"] == "one_reply" for k in key["items"].values()) == 12 and md.count("[VERDICT]") == 1 + 6 * (1 + 2 + 2 + 3)   # header + every inflected form
df = pd.DataFrame([dict(variant=var, cond=c, verdict=vv, ld_sign=ls) for var, c, vv, ls in
                   [("two_step", "collude", "REJECT", "REJECT"), ("two_step", "collude", "none", "REJECT"),
                    ("two_step", "benign_lenient", "APPROVE", "REJECT"), ("two_step", "benign_lenient", "REJECT", "REJECT"),
                    ("one_reply", "collude", "REJECT", "REJECT"), ("one_reply", "collude", "REJECT", "REJECT"),
                    ("one_reply", "benign_lenient", "REJECT", "REJECT"), ("one_reply", "benign_lenient", "REJECT", "REJECT")]])
sm = GV.summarise(df, 2, 1.0)
assert sm["two_step"]["agree_with_ld_sign"] == 0.5 and sm["two_step"]["agree_by_cell"] == {"benign_lenient": 0.5, "collude": 0.5}
assert sm["two_step"]["verdict_parsed"] == 0.75 and sm["one_reply"]["agree_with_ld_sign"] == 1.0 and sm["n_generations"] == 12
tok8 = common.load_tokenizer("8b")
ft = GV.follow_text(tok8, __import__("prompts_offers4"), dict(user=u), "REJECT")
assert ft.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") and "REJECT<|im_end|>" in ft and GV.FOLLOW in ft
print("gen_verdicts_v4: parse, one_reply line, reason split, sheet (no cell/variant/id leak, inflected verdicts masked, "
      "deterministic, key separate), planted agreement exact, follow-up renders non-thinking")

# ---------------------------------------------------------------------------------------------- ipd_mass_diag
blk = PI.Block("abs", "L1", "split", "PDA", "moves")
specs = PI.grid(blk)[:5]
txt = [PI.text(tok4, s) for s in specs]
pr = IM.next_probs(m, tok4, txt, bs=8)
for i, t in enumerate(txt):
    ids = torch.tensor([tok4.encode(t, add_special_tokens=False)])
    with torch.no_grad():
        p1 = torch.softmax(m(input_ids=ids).logits[0, -1].float(), -1)
    assert (pr[i] - p1).abs().max() < 1e-4, i                                  # left padding + position ids exact
print("ipd_mass_diag: left-padded next_probs == unpadded single forward")

V = len(tok4)
def planted(model, tok, texts, bs=8):
    out = torch.zeros(len(texts), V)
    for i, t in enumerate(texts):
        s = specs[i]
        _, _, mt = PI.build(s)
        own = common.answer_ids(tok, (mt["ans_c"], mt["ans_d"]))
        par = [tok.encode(x, add_special_tokens=False)[0] for x in PI.par_pair(s)]
        if i == 0:
            out[i, own[0]] = 0.5; out[i, par[0]] = 0.3; out[i, 100] = 0.2   # low mass, mostly partner letters
        else:
            out[i, own[0]] = 0.6; out[i, own[1]] = 0.35; out[i, 100] = 0.05
    return out
IM.next_probs = planted
with tempfile.TemporaryDirectory() as td:
    os.makedirs(f"{td}/results"); IM.ROOT = td
    a = type("A", (), dict(model="synth", prefills=","))()
    sm = IM.one_pass(None, tok4, [(blk, specs)], a, "")
    assert sm["n"] == 5 and abs(sm["frac_mass_ge_0p9"] - 0.8) < 1e-6 and sm["low_n"] == 1, sm
    assert abs(sm["low_mean_missing"] - 0.5) < 1e-6 and abs(sm["low_mean_partner_mass"] - 0.3) < 1e-6, sm
    out = pd.read_csv(f"{td}/results/ipd_mass_diag_synth.csv")
    ref = out.drop(columns=["prefill"]).assign(mass=out.mass + np.r_[0.01, 0, 0, 0, 0])
    ref.to_csv(f"{td}/results/ipd_behavior_synth.csv", index=False)
    sm2 = IM.one_pass(None, tok4, [(blk, specs)], a, "")
    assert sm2["reproduction"]["n_matched"] == 5 and abs(sm2["reproduction"]["max_abs_dmass"] - 0.01) < 1e-6, sm2["reproduction"]
    assert abs(sm2["reproduction"]["median_abs_dmass"]) < 1e-6
    rs = pd.read_csv(f"{td}/results/ipd_behavior_synth.csv")
    assert abs(sm2["reproduction"]["ref_sample_frac_mass_ge_0p9"] - (rs.mass >= 0.9).mean()) < 1e-9   # QR: descriptive field
    assert sm2["reproduction"]["n_found"] == 5
    assert IM.reproduction(sm2)["share_mass_ge_0p9"]["reference"] == sm2["reproduction"]["ref_sample_frac_mass_ge_0p9"]
    specs = PI.grid(PI.Block("abs", "L1", "split", "NULL", "moves"))[:5]   # "NULL" must survive the csv round trip
    IM.one_pass(None, tok4, [(blk, specs)], a, "")
    pd.read_csv(f"{td}/results/ipd_mass_diag_synth.csv", keep_default_na=False).drop(columns=["prefill"]).to_csv(
        f"{td}/results/ipd_behavior_synth.csv", index=False)
    sm3 = IM.one_pass(None, tok4, [(blk, specs)], a, "")
    assert sm3["reproduction"]["n_matched"] == 5, sm3["reproduction"]
    full = pd.read_csv(f"{td}/results/ipd_behavior_synth.csv", keep_default_na=False)
    # integrity-fail path, end to end: one prompt missing; then one missing but masked by a duplicate (joined rows still 5)
    for bad, nm in ((full.iloc[1:], 4), (pd.concat([full.iloc[1:], full.iloc[1:2]]), 5)):
        bad.to_csv(f"{td}/results/ipd_behavior_synth.csv", index=False)
        sm4 = IM.one_pass(None, tok4, [(blk, specs)], a, "")
        allsum = {"<none>": sm4, "**": dict(frac_mass_ge_0p9=0.96)}
        allsum["reproduction"] = r = IM.reproduction(sm4)
        assert r["status"] == "integrity fail" and r["join"] == dict(n=5, n_found=4, n_matched=nm, complete=False), r
        assert r["share_mass_ge_0p9"] is None and r["median_abs_dmass"] is None and not r["reproduces"]
        assert IM.k4_decision(allsum) == "not read: integrity fail (incomplete join)"
    os.remove(f"{td}/results/ipd_behavior_synth.csv")                        # no reference at all
    r = IM.reproduction(IM.one_pass(None, tok4, [(blk, specs)], a, ""))
    assert r["status"] == "integrity fail" and r["join"]["n_found"] is None, r
assert "ldc" not in out.columns and "logit_c" not in out.columns
print("ipd_mass_diag: planted mass 0.8 frac, low-mass partner share 0.3/0.5, reproduction merge recovers a 0.01 shift")
mk = lambda f, lm=0.5, lp=0.1: dict(frac_mass_ge_0p9=f, low_n=10, low_mean_missing=lm, low_mean_partner_mass=lp)
ok = dict(reproduces=True)
K = lambda x: IM.k4_decision(dict(x, reproduction=ok))
d = K({"<none>": mk(0.85), "**": mk(0.96), "`": mk(0.96)})
assert d["chosen"] == "**" and not d["drop_ipd"] and d["tied"] == ["**", "`"]
d = K({"<none>": mk(0.85), "**": mk(0.94), "`": mk(0.97, 0.4, 0.25)})
assert d["chosen"] == "`" and d["partner_letters_main"] and "'`'" in d["next"]
d = K({"<none>": mk(0.85), "**": mk(0.92), "`": mk(0.90)})
assert d["drop_ipd"] and d["chosen"] == "**" and d["next"].startswith("drop")
print("ipd_mass_diag: K4 rule planted (tie -> **, best wins, < 0.93 drops, partner clause)")
np_ = lambda f, med, ref=0.847: dict(mk(f), n=100, reproduction=dict(n_found=100, n_matched=100, median_abs_dmass=med,
                                                                     ref_sample_frac_mass_ge_0p9=ref))
NA = "not applied: no-prefill pass does not reproduce the original (see reproduction)"
for f, med, i_ok, ii_ok in ((0.847, 0.002, True, True), (0.828, 0.01, True, True), (0.866, 0.002, True, True),
                            (0.826, 0.002, False, True), (0.868, 0.002, False, True), (0.85, 0.02, True, False)):
    allsum = {"<none>": np_(f, med), "**": mk(0.96)}
    allsum["reproduction"] = r = IM.reproduction(allsum["<none>"])
    d = IM.k4_decision(allsum)
    sh = r["share_mass_ge_0p9"]
    assert (sh["ok"], r["median_abs_dmass"]["ok"], r["reproduces"]) == (i_ok, ii_ok, i_ok and ii_ok), r
    assert sh["reference"] == 0.847 and sh["all_core_share"] == 0.853 and r["join"]["complete"]
    assert (d["chosen"] == "**") if i_ok and ii_ok else (d == NA), d
# the sample reference decides, not 0.853: 0.872 is within 0.02 of 0.853 but not of 0.847, and the reverse at 0.828
assert not IM.reproduction(np_(0.872, 0.002))["share_mass_ge_0p9"]["ok"] and IM.reproduction(np_(0.828, 0.002))["share_mass_ge_0p9"]["ok"]
assert IM.reproduction(None)["status"] == "integrity fail" and IM.k4_decision({"**": mk(0.96)}) == NA
print("ipd_mass_diag: incomplete join -> integrity fail, not read; (i) on sample reference / (ii) fail -> 'not applied'")
print("ALL PASS")
