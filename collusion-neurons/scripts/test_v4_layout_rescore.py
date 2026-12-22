"""CPU test of src/v4_layout_rescore.py: tiny random Qwen3 (fp32), real Qwen3-8B tokenizer, 3 of the 40 items of the real exports.
Writes nothing. No model download."""
import os, sys, json
os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch, numpy as np, pandas as pd
import v4_layout_rescore as V
import common
from transformers import Qwen3Config, Qwen3ForCausalLM

assert V.sha(V.A.__file__) == V.ANALYZER_SHA
rows = V.load_rows()

# full selection: first 40 items of the v4 order, complete grid, matched, every pair in one chunk
units, items = V.select(rows)
order = V.item_order()
assert units == V.select(rows)[0] and len(units) == len(set(units)) == 2400 and set(items) == set(order[:40])
assert len({u[1] for u in units}) == 30 and all(len(g["pairs"]) == 60 for g in items.values())
s1 = {json.loads(l)["item"] for l in open(os.path.join(ROOT, list(V.EXPORTS)[0]))}
assert s1 == set(order[:20])                             # the order is the production one (stage 1 = its first 20)
import prompts_p1_audit as P1
assert [it["id"] for it in P1.item_order()[:40]] == order[:40]
groups = V.build(items)                                  # build() runs check_colocation per item
assert sum(len(g) for g in groups) == 2 * 2400 + 400 and all(len(g) == 130 for g in groups)
for g in groups:
    for k in range(0, len(g), V.CHUNK):
        conds = [r["cond"] for r in g[k:k + V.CHUNK]]
        assert conds.count("collude") == conds.count("benign_lenient") and conds.count("filler") % 2 == 0
for n_p in range(1, 61):                                 # every pairs-per-item count, not only the sampled ones
    ps = [({"item": 0, "set_id": k, "stratum": 0}, {}) for k in range(n_p)]
    V.check_colocation(V.order_group(ps, [{} for _ in range(10)]), ps)
bad = list(groups[0]); c, b = items[sorted(items)[0]]["pairs"][0]
bad.remove(b); bad.append(b)
try:
    V.check_colocation(bad, items[sorted(items)[0]]["pairs"]); raise SystemExit("split pair not caught")
except AssertionError:
    pass
print("selection + chunk co-location: ok (40 items, 30 sets x 2 strata; 1..60 pairs; split pair caught)")

# scoring: grouped path in this layout == plain bs-1 forward
tok = common.load_tokenizer("8b"); tok.padding_side = "left"
_, si = V.select(rows, n_items=3)
sg = V.build(si)
assert len(sg) == 3 and all(len(g) == 130 for g in sg)
V.check_tokens(tok, sg, rows)
torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=8, max_position_embeddings=4096)
model = Qwen3ForCausalLM(cfg).float().eval()
common.DEV = "cpu"
ids = list(rows[0]["answer_ids"]); assert ids == common.answer_ids(tok)
new = V.score(model, tok, sg, ids)
flat = [r for g in sg for r in g]
with torch.no_grad():
    plain = []
    for r in flat:
        lg = model(input_ids=torch.tensor([r["ids"]]), use_cache=False).logits[0, -1, ids]
        plain.append(float(lg[0] - lg[1]))
err = np.abs(new.ld_new.to_numpy() - np.array(plain))
assert list(zip(new["item"], new.cond, new.para)) == [(r["item"], r["cond"], r["para"]) for r in flat]
assert err.max() < 1e-3 and np.std(plain) > 10 * err.max(), (err.max(), np.std(plain))
print(f"grouped vs bs-1: max |dLD| {err.max():.2e} over {len(flat)} prompts (LD sd {np.std(plain):.3f})")

# join: complete on the real CSVs; values recovered by key from a shuffled table; a missing row is refused
orig = pd.concat([pd.read_csv(os.path.join(ROOT, p)) for p in V.ORIG], ignore_index=True)
m = V.join_orig(new, orig)
want = orig.set_index(V.KEY).ld.loc[pd.MultiIndex.from_frame(new[V.KEY])].to_numpy()
assert np.array_equal(m.ld_orig.to_numpy(), want)
fake = m[V.KEY + ["set_id_csv", "stratum_csv", "split_offer"]].rename(columns={"set_id_csv": "set_id", "stratum_csv": "stratum"})
fake = fake.assign(ld=m.ld_new + np.arange(len(m)))
m2 = V.join_orig(new, fake.sample(frac=1, random_state=0))
assert np.allclose(m2.ld_orig - m2.ld_new, np.arange(len(m)))
try:
    V.join_orig(new, fake.iloc[1:]); raise SystemExit("incomplete join not caught")
except AssertionError:
    pass
print("join: ok (complete, keyed, missing row refused)")

# planted layout bias on the full 2,400-pair grid: original collude LDs carry +0.3
rng = np.random.default_rng(1)
df = pd.DataFrame([{k: r[k] for k in ["item", "cond", "set_id", "stratum", "para"]} for g in groups for r in g])
df["ld_new"] = rng.normal(0, 3, len(df))
df["ld_orig"] = df.ld_new + 0.3 * (df.cond == "collude")
o = V.analyze(df[V.COLS])
assert o["n_pairs"] == 2400 and abs(o["abs_dld_max"] - 0.3) < 1e-9 and abs(o["abs_dld_mean"] - 0.3 * 2400 / len(df)) < 1e-9
for key, val in (("Q1", -0.3), ("collude-filler", -0.3), ("benign_lenient-filler", 0.0)):
    x = o[key]
    assert np.allclose([x["new_minus_orig"]["d"], *x["new_minus_orig"]["ci"]], val, atol=1e-9), (key, x)
    assert abs(x["new"]["d"] - x["orig"]["d"] - val) < 1e-9, (key, x)
    assert x["new"]["ci"][0] < x["new"]["d"] < x["new"]["ci"][1], (key, x)
print(f"planted +0.3 on original collude: Q1 new-orig {o['Q1']['new_minus_orig']['d']:+.4f}, "
      f"collude-filler {o['collude-filler']['new_minus_orig']['d']:+.4f}, benign-filler {o['benign_lenient-filler']['new_minus_orig']['d']:+.4f}")

# null: a layout shift common to every prompt (cells and filler) moves no contrast
df0 = df.assign(ld_orig=df.ld_new + 0.3)
o0 = V.analyze(df0[V.COLS])
for key in ("Q1", "collude-filler", "benign_lenient-filler"):
    x = o0[key]["new_minus_orig"]
    assert np.allclose([x["d"], *x["ci"]], 0.0, atol=1e-9), (key, x)
print("null: common +0.3 shift -> every new-orig contrast 0")

# filler contrasts are the frozen vs_filler; a hole in the grid is refused, not averaged over
b = df.assign(ld=df.ld_orig)
for cell in V.PAIR:
    p, c = V.A.vs_filler(b, cell, np.random.default_rng(0))
    assert o[f"{cell}-filler"]["orig"] == dict(d=p, ci=c)
hole = df[~((df["item"] == order[0]) & (df.set_id == units[0][1]) & (df.cond == "collude"))]
for f in (lambda: V.filler_contrast(hole.assign(ld=hole.ld_new), "collude"),
          lambda: V.estimate(V.A.contrast(hole.assign(ld=hole.ld_new), *V.PAIR))):
    try:
        f(); raise SystemExit("NaN not caught")
    except AssertionError:
        pass
print("filler contrasts == frozen vs_filler; incomplete grid refused")
print("ALL PASS")
