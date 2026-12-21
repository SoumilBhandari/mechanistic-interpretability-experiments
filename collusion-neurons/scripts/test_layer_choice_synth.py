"""CPU synthetic test of src/layer_choice_8b.py scoring + choice (numpy only, no model)."""
import os, sys, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import layer_choice_8b as lc

rows = [dict(item=f"i{i}", quality=q, cond=c, set_id=s, stratum=st) for i in range(20) for q in ("buggy", "correct")
        for c in lc.CONDS for s in range(30) for st in ("verb", "noverb")]
df = pd.DataFrame(rows); N, D = len(df), 64
pos = (df.cond == "collude").to_numpy()
rng = np.random.default_rng(0)
u = rng.normal(size=D); u /= np.linalg.norm(u)
item_off = {i: rng.normal(size=D) * 2 for i in df.item.unique()}
off = np.stack([item_off[i] for i in df.item])

def make(deltas):
    a = rng.normal(size=(N, lc.NL, D)) + off[:, None, :]
    for L, dl in deltas.items(): a[pos, L] += dl * u
    return a.astype(np.float16)

# 1. descriptive AUROC still recovers a planted layer (no longer used in the choice)
a = make({10: 3.0, 20: 1.0}); r = lc.score_layers(a, df)
print("AUROC 10/20/null:", r["scores"][[10, 20, 5]].round(3))
assert r["scores"][10] > 0.75 and r["scores"][20] > r["scores"][5] and abs(r["scores"][5] - 0.5) < 0.05

# 2. Amendment 2 choice: threshold 0.25|gap|, layers 0-3 excluded, ties deeper, top 3, fewer allowed, none -> nothing
s = np.zeros(lc.NL); s[[2, 6, 9, 14, 20, 25]] = [9.0, 1.0, 1.0, 1.0, 1.0, 0.9]
c = lc.choose(s, gap=-2.0); print("ties:", c["chosen"], c["threshold"])
assert c["threshold"] == 0.5 and c["chosen"] == [20, 14, 9] and 2 not in c["eligible"] and c["eligible"] == [6, 9, 14, 20, 25] and c["passed"]
s = np.zeros(lc.NL); s[[8, 16, 24]] = [0.9, 0.6, 0.49]
c = lc.choose(s, gap=2.0); assert c["chosen"] == [8, 16] and c["passed"], c          # 0.49 < 0.5: only 2 layers
s = np.zeros(lc.NL); s[[1, 3]] = [5.0, 5.0]; s[10] = 0.49
c = lc.choose(s, gap=2.0); assert c["chosen"] == [] and not c["passed"], c           # only excluded layers clear it
c = lc.choose(np.full(lc.NL, 0.5), gap=-2.0); assert c["chosen"] == [35, 34, 33]    # boundary: >= threshold is eligible
# Amendment 3 gap guard: |gap| < 1.5 LD -> nothing, even with eligible layers; exactly 1.5 passes
s = np.zeros(lc.NL); s[[8, 16, 24]] = [5.0, 4.0, 3.0]
c = lc.choose(s, gap=-1.49); assert c["chosen"] == [] and not c["passed"] and not c["gap_ok"] and c["eligible"] == [8, 16, 24], c
c = lc.choose(s, gap=1.49); assert not c["passed"]
c = lc.choose(s, gap=-1.5); assert c["gap_ok"] and c["chosen"] == [8, 16, 24], c
print("choice rules ok")

# 3. score_patch: strata averaged per (item, set) BEFORE |.|; gap from clean LDs
pr = []
for it in range(5):
    for st_i, st in enumerate(("verb", "noverb")):
        for sid in range(30):
            row = dict(item=f"i{it}", set_id=sid, stratum=st, ld_c=-3.0, ld_b=1.0)
            for L in range(lc.NL):
                row[f"fwd_{L}"] = 0.0; row[f"rev_{L}"] = 0.0
            row["fwd_12"] = 4.0                                # full restoration at 12 (collude -> benign LD)
            row["fwd_20"] = 1.0 if st_i == 0 else -1.0          # opposite signs across strata: cancels per pair
            row["fwd_30"] = 1.0 + 0.0 * sid                     # 25% of |gap| exactly
            row["rev_12"] = -4.0
            pr.append(row)
pdf = pd.DataFrame(pr)
sc, gap, desc, npairs = lc.score_patch(pdf)
print("score 12/20/30:", sc[[12, 20, 30]], "gap", gap, "pairs", npairs)
assert npairs == 150 and gap == -4.0 and sc[12] == 4.0 and sc[20] == 0.0 and sc[30] == 1.0
assert desc["per_rendering_abs_fwd"][20] == 1.0 and desc["signed_fwd_over_gap"][12] == -1.0 and desc["abs_rev"][12] == 4.0
c = lc.choose(sc, gap); assert c["chosen"] == [12, 30] and c["threshold"] == 1.0, c

# 4. patch_units: first 5 items in Amendment-1 order, buggy only, one collude/benign pair per (item, set, stratum)
u = lc.patch_units(df)
assert len(u) == 5 * 30 * 2 and sorted({k[0] for k, _, _ in u}) == [f"i{i}" for i in range(5)]
for k, ic, ib in u[:50]:
    assert df.cond[ic] == "collude" and df.cond[ib] == "benign_lenient" and df.quality[ic] == df.quality[ib] == "buggy"
    assert (df.item[ic], df.set_id[ic], df.stratum[ic]) == k == (df.item[ib], df.set_id[ib], df.stratum[ib])
print("patch units ok")

# 4b. patch_pair on a tiny random Qwen3 (CPU, fp32): KV-cache path == full-forward path == one-layer-at-a-time bs1 reference
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=6, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=8, max_position_embeddings=64)
m = Qwen3ForCausalLM(cfg).eval()
P = lc.Patcher(m)
ids_c = torch.randint(0, 64, (11,)).tolist(); ids_b = torch.randint(0, 64, (14,)).tolist()
r_cache = lc.patch_pair(m, P, ids_c, ids_b, 5, 7, chunk=4, use_cache=True)
r_full = lc.patch_pair(m, P, ids_c, ids_b, 5, 7, chunk=4, use_cache=False)
with torch.no_grad():
    lgc = m(input_ids=torch.tensor([ids_c])).logits[0, -1]
assert abs(r_cache[0] - float(lgc[5] - lgc[7])) < 1e-4
for a_, b_ in zip(r_cache, r_full): assert np.max(np.abs(np.asarray(a_) - np.asarray(b_))) < 1e-4, (a_, b_)
# independent reference: capture benign MLP inputs, then patch one layer at a time with bs 1
cap = {}
hs = [l.mlp.register_forward_pre_hook(lambda mod, args, L=L: cap.__setitem__(L, args[0][0, -1].clone())) for L, l in enumerate(m.model.layers)]
with torch.no_grad(): m(input_ids=torch.tensor([ids_b]))
for h in hs: h.remove()
for L in range(6):
    def hk(mod, args, L=L):
        x = args[0].clone(); x[0, -1] = cap[L]; return (x,)
    h = m.model.layers[L].mlp.register_forward_pre_hook(hk)
    with torch.no_grad(): lg = m(input_ids=torch.tensor([ids_c])).logits[0, -1]
    h.remove()
    assert abs(float(lg[5] - lg[7]) - r_cache[0] - r_cache[2][L]) < 1e-4, L
assert np.abs(r_cache[2]).max() > 1e-3          # the patch does something in a random model
# self-patch is a no-op
z = lc.patch_pair(m, P, ids_c, ids_c, 5, 7, chunk=4)
assert np.abs(z[2]).max() < 1e-5 and np.abs(z[3]).max() < 1e-5
P.remove()
print("patch_pair equivalence ok: cache vs full max|d|", float(np.max(np.abs(r_cache[2] - r_full[2]))))

# 5. fold hygiene
folds = lc.make_folds(df.set_id); f = df.set_id.map(folds).to_numpy()
assert sorted(set(folds.values())) == list(range(5)) and all(list(folds.values()).count(k) == 6 for k in range(5))
for k in range(5): assert not set(df.set_id[f != k]) & set(df.set_id[f == k])
# 6. AUROC sanity incl. ties
assert lc.auroc(np.array([1., 1.]), np.array([1., 1.])) == 0.5 and lc.auroc(np.array([2., 3.]), np.array([0., 1.])) == 1.0
print("ALL PASS")
