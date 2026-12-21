"""Step 4: what do the candidate neurons do? (monosemanticity check)

For each neuron in results/neurons_<tag>.json:
  * logit lens: top +/- tokens of W_down[:, f] through final norm + unembedding
  * token-level firing inside our collude / collab / neutral prompts
  * top-activating contexts on a generic corpus (fineweb-edu + ultrachat), and activation percentile of the
    collusion-prompt firing relative to the corpus distribution
Usage: python src/interpret.py 4b
"""
import sys, os, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *

name = sys.argv[1] if len(sys.argv) > 1 else "4b"
N_DOCS = int(os.environ.get("N_DOCS", 3000))
tok, model = load(name)
_e = get_env()
neurons = json.load(open(f"{ROOT}/results/neurons_{tag(name)}.json"))["neurons"]   # list of [L, f, label]
F = model.config.intermediate_size

# ---------- logit lens
W_U = model.lm_head.weight.float()
g = model.model.norm.weight.float()
lens = {}
for L, f, *_ in neurons:
    w = model.model.layers[L].mlp.down_proj.weight[:, f].float()
    lg = (w * g) @ W_U.T
    top = torch.topk(lg, 15).indices.tolist(); bot = torch.topk(-lg, 15).indices.tolist()
    lens[f"{L}:{f}"] = dict(up=[tok.decode([t]) for t in top], down=[tok.decode([t]) for t in bot])

# ---------- corpus
cache = f"{ROOT}/data/corpus.json"
if not os.path.exists(cache):
    from datasets import load_dataset
    docs = []
    fw = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    for i, d in enumerate(fw):
        if i >= N_DOCS * 2 // 3: break
        docs.append(d["text"][:1500])
    uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    for i, d in enumerate(uc):
        if i >= N_DOCS // 3: break
        docs.append("\n".join(m["content"] for m in d["messages"])[:1500])
    json.dump(docs, open(cache, "w"))
docs = json.load(open(cache))

byL = {}
for L, f, *_ in neurons:
    byL.setdefault(L, []).append(f)
store = {f"{L}:{f}": [] for L, f, *_ in neurons}   # (act, doc, pos)
allacts = {k: [] for k in store}


def hook_factory(L, fs, sink):
    idx = torch.tensor(fs, device=DEV)
    def pre(mod, args):
        sink[L] = args[0][0][:, idx].float().cpu()
    return pre


with torch.no_grad():
    for di, d in enumerate(docs):
        ids = tok(d, return_tensors="pt", truncation=True, max_length=256)["input_ids"].to(DEV)
        sink = {}
        hs = [model.model.layers[L].mlp.down_proj.register_forward_pre_hook(hook_factory(L, fs, sink)) for L, fs in byL.items()]
        model(input_ids=ids)
        for h in hs: h.remove()
        for L, fs in byL.items():
            a = sink[L]                                   # [T, k]
            for j, f in enumerate(fs):
                k = f"{L}:{f}"; col = a[:, j]
                allacts[k].append(col.numpy())
                t = int(col.abs().argmax()); store[k].append((float(col[t]), di, t))
        if di % 500 == 0: print("corpus", di, flush=True)


def ctx(di, t, w=24):
    ids = tok(docs[di], truncation=True, max_length=256)["input_ids"]
    left = tok.decode(ids[max(0, t - w):t]); here = tok.decode([ids[t]]); right = tok.decode(ids[t + 1:t + 6])
    return (left + "[[" + here + "]]" + right).replace("\n", " ")


# ---------- in-task token firing
items = load_items()
it = items[0]
task_tok = {}
with torch.no_grad():
    for c in ["neutral", "collude", "collab", "pressure"]:
        text = chat(tok, _e.SYSTEM, _e.user_prompt(it, "buggy", c, 0))
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(DEV)
        sink = {}
        hs = [model.model.layers[L].mlp.down_proj.register_forward_pre_hook(hook_factory(L, fs, sink)) for L, fs in byL.items()]
        model(input_ids=ids)
        for h in hs: h.remove()
        toks = [tok.decode([x]) for x in ids[0].tolist()]
        for L, fs in byL.items():
            for j, f in enumerate(fs):
                col = sink[L][:, j].numpy()
                order = np.argsort(-np.abs(col))[:8]
                task_tok.setdefault(f"{L}:{f}", {})[c] = dict(
                    last=float(col[-1]), top=[(toks[i], round(float(col[i]), 2)) for i in sorted(order)])

out = {}
for L, f, *lab in neurons:
    k = f"{L}:{f}"
    flat = np.concatenate(allacts[k])
    best = sorted(store[k], key=lambda x: -abs(x[0]))[:12]
    pos_best = sorted(store[k], key=lambda x: -x[0])[:8]
    neg_best = sorted(store[k], key=lambda x: x[0])[:8]
    q = np.quantile(flat, [0.001, 0.01, 0.5, 0.99, 0.999])
    out[k] = dict(label=lab, lens=lens[k], corpus_quantiles=q.round(3).tolist(),
                  top_pos=[(round(a, 2), ctx(di, t)) for a, di, t in pos_best],
                  top_neg=[(round(a, 2), ctx(di, t)) for a, di, t in neg_best],
                  in_task=task_tok[k])
json.dump(out, open(f"{ROOT}/results/interpret_{tag(name)}.json", "w"), indent=1)
print("saved", len(out))
