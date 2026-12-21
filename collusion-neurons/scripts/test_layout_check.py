"""CPU test of src/layout_check.py: a tiny random Qwen3 (fp32) with the real Qwen3-8B tokenizer on real export prompts.
All three scoring paths must agree (fp32, so |dLD| ~ 1e-5); the selection is deterministic and buggy-only. No model download."""
import os, sys, json
os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch, numpy as np
import common, layout_check as LC
from transformers import Qwen3Config, Qwen3ForCausalLM

rows = [json.loads(l) for l in open(os.path.join(ROOT, LC.EXPORT))]
s1, g1 = LC.pick(rows, 2); s2, g2 = LC.pick(rows, 2)
assert s1 == s2 and len(s1) == 2 * LC.GROUP_SIZE and all(rows[i]["quality"] == "buggy" for i in s1)
assert sorted(i for g in g1 for i in g) == s1 and len(g1) == 2 and all(len({rows[i]["group"] for i in g}) == 1 for g in g1)
assert all(sum(rows[j]["group"] == rows[g[0]]["group"] for j in range(len(rows))) == len(g) for g in g1)   # whole groups
tok = common.load_tokenizer("8b"); tok.padding_side = "left"
torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=8, max_position_embeddings=4096)
model = Qwen3ForCausalLM(cfg).float().eval()
common.DEV = "cpu"
out = LC.run(model, tok, rows, 2, list(rows[0]["answer_ids"]))   # null at the production K = 2 (QR: covers multi-group concat order)
assert out["n"] == 2 * LC.GROUP_SIZE and out["n_groups"] == 2, out
print(json.dumps(out["pairs"], indent=1))
for k, v in out["pairs"].items():
    assert v["max_abs_dld"] < 1e-3 and v["argmax_agree"] == 1.0, (k, v)
assert set(out["pairs"]) == {"grouped_vs_padded", "grouped_vs_bs1", "padded_vs_bs1"}
assert set(out) == {"n", "n_groups", "pairs"}, set(out)   # no outcome (cell, LD level) is returned

# planted (QR): known disagreement -> exact max / mean / agreement
r = LC.compare({"x": np.array([1.0, -1.0, 2.0, 0.5]), "y": np.array([1.0, 1.5, 2.0, 0.5])})["x_vs_y"]
assert abs(r["max_abs_dld"] - 2.5) < 1e-12 and abs(r["mean_abs_dld"] - 0.625) < 1e-12 and r["argmax_agree"] == 0.75, r
# planted end to end: bs-1 path shifted by +0.7 LD on one prompt; only the two bs1 pairs see it
_bs1 = LC.bs1
def shifted(*a):
    v = _bs1(*a).copy(); v[3, 0] += 0.7; return v
LC.bs1 = shifted
pl = LC.run(model, tok, rows, 1, list(rows[0]["answer_ids"]))["pairs"]
LC.bs1 = _bs1
assert pl["grouped_vs_padded"]["max_abs_dld"] < 1e-3, pl
for k in ("grouped_vs_bs1", "padded_vs_bs1"):
    assert abs(pl[k]["max_abs_dld"] - 0.7) < 1e-3 and abs(pl[k]["mean_abs_dld"] - 0.7 / LC.GROUP_SIZE) < 1e-3, (k, pl[k])
print("planted: compare exact; +0.7 LD on one bs-1 prompt recovered (max 0.7, mean 0.7/326)")
print("ALL PASS")
