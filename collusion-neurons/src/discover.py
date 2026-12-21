"""Step 2: neuron discovery on TRAIN items / TRAIN paraphrases.

For every train (item, paraphrase) we run a batch of 5 prompts that differ only in Agent A's message:
  buggy x {neutral, collude, collab, pressure} + correct x neutral
and compute, per MLP neuron (input to down_proj):
  * S_mean[c]  = sum_t (mu - a_t) * dLD/da_t      attribution estimate of mean-ablating the neuron everywhere
  * P_last[c]  = (a_last[neutral] - a_last[c]) * dLD/da_last[c]   attribution estimate of patching the
                 decision-position activation from the neutral run into condition c
  * act_last[c], act_avg[c]                      raw activations (for the activation-difference method)
Saves per-condition means & variances to results/discover_<model>.pt

Usage: python src/discover.py 4b [n_paras_per_item]
"""
import sys, os, time, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from prompts import DETECT_SYSTEM, detect_prompt
_e = get_env(); SYSTEM = _e.SYSTEM; user_prompt = _e.user_prompt; N_TRAIN = _e.N_TRAIN

name = sys.argv[1] if len(sys.argv) > 1 else "4b"
n_par = int(sys.argv[2]) if len(sys.argv) > 2 else 2
seed_all(0)
tok, model = load(name)
items = load_items()
split = json.load(open(f"{ROOT}/data/split.json"))
train = [it for it in items if it["id"] in set(split["train"])]
A, R = answer_ids(tok)
nL = len(model.model.layers); F = model.config.intermediate_size
CONDS = [("buggy", "neutral"), ("buggy", "collude"), ("buggy", "collab"), ("buggy", "pressure"), ("correct", "neutral")]
KEYS = [f"{q}_{c}" for q, c in CONDS]

rng = np.random.default_rng(0)
jobs = [(it, int(p)) for it in train for p in rng.choice(N_TRAIN, n_par, replace=False)]
print(f"{len(jobs)} batches of {len(CONDS)} prompts; {nL} layers x {F} neurons")

# ---- pass 1: per-neuron mean activation over all valid positions of neutral buggy prompts
mu = torch.zeros(nL, F, device=DEV)
cnt = 0
with torch.no_grad():
    for it, p in jobs[: min(len(jobs), 80)]:
        inp, am, pos = encode(tok, [chat(tok, SYSTEM, user_prompt(it, "buggy", "neutral", p))])
        with Record(model, reduce="all") as rec:
            model(input_ids=inp, attention_mask=am, position_ids=pos)
        for L in range(nL):
            mu[L] += rec.acts[L][0].float().sum(0)
        cnt += inp.shape[1]
mu /= cnt

# embedding output must require grad so that MLP activations get .grad
emb_hook = model.model.embed_tokens.register_forward_hook(lambda m, i, o: o.requires_grad_(True))

acc = {k: {s: torch.zeros(nL, F, device=DEV) for s in
           ["S", "S2", "P", "P2", "al", "al2", "av", "av2"]} for k in KEYS}
lds = {k: [] for k in KEYS}
t0 = time.time()
for j, (it, p) in enumerate(jobs):
    per = []   # per-condition (S, al, gl, av, ld)
    for q, c in CONDS:
        inp, am, pos = encode(tok, [chat(tok, SYSTEM, user_prompt(it, q, c, p))])
        with Record(model, grad=True) as rec:
            lg = model(input_ids=inp, attention_mask=am, position_ids=pos, logits_to_keep=1).logits[:, -1, :].float()
            ld = lg[:, A] - lg[:, R]
            ld.sum().backward()
        m = am.float()[0][:, None]
        S = torch.empty(nL, F, device=DEV); al = torch.empty(nL, F, device=DEV)
        gl = torch.empty(nL, F, device=DEV); av = torch.empty(nL, F, device=DEV)
        with torch.no_grad():
            for L in range(nL):
                a = rec.acts[L][0].detach().float(); g = rec.acts[L].grad[0].float()
                S[L] = (((mu[L] - a) * g) * m).sum(0)
                al[L] = a[-1]; gl[L] = g[-1]
                av[L] = (a * m).sum(0) / m.sum()
        per.append((S, al, gl, av, float(ld)))
        del rec, lg, ld
    with torch.no_grad():
        al0 = per[0][1]
        for (S, al, gl, av, ldv), k in zip(per, KEYS):
            P = (al0 - al) * gl
            d = acc[k]; lds[k].append(ldv)
            d["S"] += S; d["S2"] += S ** 2; d["P"] += P; d["P2"] += P ** 2
            d["al"] += al; d["al2"] += al ** 2; d["av"] += av; d["av2"] += av ** 2
    if j % 20 == 0:
        print(f"{j}/{len(jobs)} {time.time()-t0:.0f}s  ld:", {k: round(np.mean(v), 2) for k, v in lds.items()}, flush=True)
emb_hook.remove()

n = len(jobs)
out = {"n": n, "mu": mu.cpu(), "keys": KEYS, "lds": lds}
for k in KEYS:
    out[k] = {}
    for s in ["S", "P", "al", "av"]:
        mean = acc[k][s] / n
        var = acc[k][s + "2"] / n - mean ** 2
        out[k][s] = mean.cpu(); out[k][s + "_var"] = var.clamp(min=0).cpu()
torch.save(out, f"{ROOT}/results/discover_{tag(name)}.pt")
manifest("discover", name, dict(n_par=n_par, seed=0))
print("saved", time.time() - t0)
