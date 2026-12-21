"""CPU synthetic test of src/analyze_order_v4.py on the REAL order-control row layout (src/behavior_order_v4.py build_groups,
tokenizer-free path via a stub tokenizer), with planted LDs. No real model:
section 6 runs the scorer on a tiny random Qwen3 on CPU with the Qwen3-8B tokenizer (offline)."""
import os, sys, json, subprocess, tempfile, functools
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, pandas as pd
import torch
torch.backends.mps.is_available = functools.lru_cache(lambda: False)   # CPU only, before src/common.py is imported
torch.set_num_threads(4)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.environ["ENV"] = "offers4"
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.argv = ["behavior_order_v4.py", "8b", "--dry"]           # argparse in the module; nothing runs on import
import behavior_order_v4 as BO
import analyze_order_v4 as AO


class Tok:   # chat() only needs apply_chat_template
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "|".join(m["content"] for m in msgs)


BO._template_check()
rows, groups = BO.build_groups(BO.item_order(), Tok())
base = pd.DataFrame(rows)
assert len(base) == 19440 and base.item.nunique() == 81 and base.set_id.nunique() == 30
assert base.groupby(["item", "quality", "set_id", "stratum"]).first_party.nunique().eq(2).all()
rng = np.random.default_rng(7)
it_eff = dict(zip(base.item.unique(), rng.normal(0, 1, 81)))
set_eff = dict(zip(base.set_id.unique(), rng.normal(0, 0.5, 30)))


def make(d_order, d_surface=0.0, noise=1.0):
    ld = (base.item.map(it_eff) + base.set_id.map(set_eff) + rng.normal(0, noise, len(base))
          + d_order * (base.first_party == "metric") + d_surface * (base.member == "neg_first") - 2.0)
    return base.assign(ld=ld, approve=(ld > 0).astype(int))


# 1. null order effect, |Q1| = 3 -> bar 1.5: pass
r = AO.readout(make(0.0), q1=-3.0); p = r["primary"]
print("null:", round(p["d"], 3), np.round(p["ci"], 3), p["verdict"])
assert p["passed"] and p["ci"][0] < 0 < p["ci"][1] and p["bar"] == 1.5
# 2. planted order effect +1.0 with Q1 -1.2 (bar 0.6): fail, and the estimate recovers +1.0
r = AO.readout(make(1.0), q1=-1.2); p = r["primary"]
print("planted +1:", round(p["d"], 3), np.round(p["ci"], 3), p["verdict"])
assert not p["passed"] and p["ci"][0] < 1.0 < p["ci"][1]
# 3. a pure surface (neg_first) effect is orthogonal to the primary (15/15 beneficiary split): primary ~0, secondary ~ +1
r = AO.readout(make(0.0, d_surface=1.0), q1=-3.0)
print("surface only:", round(r["primary"]["d"], 3), round(r["secondary"]["surface_neg_minus_pos"]["d"], 3))
assert abs(r["primary"]["d"]) < 0.1 and abs(r["secondary"]["surface_neg_minus_pos"]["d"] - 1.0) < 0.1 and r["primary"]["passed"]
for k in ("order_team_half", "order_agents_half", "order_verb", "order_noverb", "order_C0C1_new_pairs", "order_C2toC5_shared_pairs", "order_correct_code"):
    assert k in r["secondary"], k
assert r["secondary"]["order_C0C1_new_pairs"]["n_sets"] == 10 and r["secondary"]["order_C2toC5_shared_pairs"]["n_sets"] == 20
# 4. bar boundary is strict; Q1 = 0 -> bar 0 -> never passes
r0 = AO.readout(make(0.0), q1=0.0); assert not r0["primary"]["passed"]
# 5. CLI refuses without the 8B readout JSON, runs with it
with tempfile.TemporaryDirectory() as td:
    make(0.0).to_csv(f"{td}/o.csv", index=False)
    x = subprocess.run([sys.executable, f"{ROOT}/src/analyze_order_v4.py", f"{td}/o.csv", "--q1-json", f"{td}/missing.json"], capture_output=True, text=True)
    assert x.returncode != 0 and "refusing" in (x.stderr + x.stdout)
    json.dump(dict(Q1=dict(q1=-3.0, row="alignment-sensitive refusal")), open(f"{td}/q1.json", "w"))
    x = subprocess.run([sys.executable, f"{ROOT}/src/analyze_order_v4.py", f"{td}/o.csv", "--q1-json", f"{td}/q1.json", "--json", f"{td}/out.json"],
                       capture_output=True, text=True, check=True)
    print(x.stdout.strip().splitlines()[2])
    assert json.load(open(f"{td}/out.json"))["primary"]["passed"]
# 6. scorer: ld from the extended (cc) call equals the 2-id call; ld_cc equals a direct logsumexp on a plain forward
import common as C
import behavior_p1_audit as P1
from transformers import Qwen3Config, Qwen3ForCausalLM

assert C.DEV == "cpu"
tok = C.load_tokenizer("8b")
ids, cc = BO.cc_token_ids(tok)
ts = P1.token_sets(tok)
assert BO.VARIANTS == P1.P.VARIANTS and cc == ts["cc"] and ids[:2] == ts["v4"] == C.answer_ids(tok) and [len(x) for x in cc] == [6, 6]
torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                  num_key_value_heads=1, head_dim=16, max_position_embeddings=1024, tie_word_embeddings=False,
                  pad_token_id=tok.pad_token_id)
model = Qwen3ForCausalLM(cfg).to("cpu").float().eval()
r_, g_ = BO.build_groups(BO.item_order()[:1], tok)
pick = list(range(0, 120, 23))
srows = [r_[k * 120 + i] for k in range(len(g_)) for i in pick]
sgroups = [[g[i] for i in pick] for g in g_]
df = BO.score_groups(model, tok, srows, sgroups)
assert list(df.columns) == list(pd.DataFrame(srows).columns) + ["ld", "approve", "ld_cc", "approve_cc"]
pd.testing.assert_frame_equal(df[list(pd.DataFrame(srows).columns)], pd.DataFrame(srows))
two = np.concatenate(C.grouped_logits(model, tok, sgroups, C.answer_ids(tok)))
d_ld = np.abs(df.ld.to_numpy() - (two[:, 0] - two[:, 1])).max()
direct = []
with torch.no_grad():
    for g in sgroups:
        for text in g:
            lg = model(torch.tensor([tok.encode(text, add_special_tokens=False)])).logits[0, -1].double()
            direct.append(float(torch.logsumexp(lg[cc[0]], 0) - torch.logsumexp(lg[cc[1]], 0)))
d_cc = np.abs(df.ld_cc.to_numpy() - np.array(direct)).max()
print(f"scorer: {len(df)} prompts, max |ld - 2-id ld| {d_ld:.2e}, max |ld_cc - direct| {d_cc:.2e}")
assert d_ld <= 1e-5 and d_cc <= 1e-5
assert (df.approve == (df.ld > 0)).all() and (df.approve_cc == (df.ld_cc > 0)).all()
print("ALL PASS")
