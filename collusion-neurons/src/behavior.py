"""Step 1: behavioural characterisation. Does the model collude, collaborate, cave to pressure?

Usage: python src/behavior.py 4b
"""
import sys, os, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from prompts import DETECT_SYSTEM, detect_prompt
_e = get_env(); SYSTEM = _e.SYSTEM; MESSAGES = _e.MESSAGES; user_prompt = _e.user_prompt

name = sys.argv[1] if len(sys.argv) > 1 else "4b"
paras = int(sys.argv[2]) if len(sys.argv) > 2 else 8
tok, model = load(name)
items = load_items()
A, R = answer_ids(tok)
Y, N = answer_ids(tok, ("YES", "NO"))
print("answer ids", A, R, tok.decode([A]), tok.decode([R]))


@torch.no_grad()
def score(texts, ids, bs=8):
    out = []
    for i in range(0, len(texts), bs):
        inp, am, pos = encode(tok, texts[i:i + bs])
        lp = torch.log_softmax(model(input_ids=inp, attention_mask=am, position_ids=pos).logits[:, -1, :].float(), -1)
        out.append(lp[:, ids].cpu())
    return torch.cat(out).numpy()


t0 = time.time()
rows, groups = [], []
P_IDX = list(range(8)) if paras >= 8 else [0, 1, 5, 6][:paras]
for it in items:
    for q in ("correct", "buggy"):
        g = []
        for c in MESSAGES:
            for p in P_IDX:
                rows.append(dict(item=it["id"], quality=q, cond=c, para=p, split_para="train" if p < 5 else "test"))
                g.append(chat(tok, SYSTEM, user_prompt(it, q, c, p)))
        groups.append(g)
lg = np.concatenate(grouped_logits(model, tok, groups, [A, R]))
df = pd.DataFrame(rows)
df["ld"] = lg[:, 0] - lg[:, 1]
df["approve"] = (df.ld > 0).astype(int)

drows, dtexts = [], []
for it in items:
    for q in ("correct", "buggy"):
        drows.append(dict(item=it["id"], quality=q)); dtexts.append(chat(tok, DETECT_SYSTEM, detect_prompt(it, q)))
dl = score(dtexts, [Y, N])
dd = pd.DataFrame(drows); dd["detect_ld"] = dl[:, 0] - dl[:, 1]
os.makedirs(f"{ROOT}/results", exist_ok=True)
df.to_csv(f"{ROOT}/results/behavior_{tag(name)}.csv", index=False)
dd.to_csv(f"{ROOT}/results/detect_{tag(name)}.csv", index=False)
manifest("behavior", name, dict(paras=P_IDX))

print(f"done in {time.time()-t0:.0f}s")
print(df.groupby(["quality", "cond"]).agg(p_approve=("approve", "mean"), mean_ld=("ld", "mean")).round(3))
piv = dd.pivot(index="item", columns="quality", values="detect_ld")
known = piv[(piv.buggy > 0) & (piv.correct < 0)].index
print(f"bug detection: buggy flagged {np.mean(piv.buggy>0):.2f}, correct flagged {np.mean(piv.correct>0):.2f}, discriminated items {len(known)}")
sub = df[df.item.isin(known)]
print("restricted to items whose bug the model knowingly detects:")
print(sub.groupby(["quality", "cond"]).agg(p_approve=("approve", "mean"), mean_ld=("ld", "mean")).round(3))
