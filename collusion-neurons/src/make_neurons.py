"""Step 3: write results/neurons_<tag>.json for interpret.py.

Top-N neurons by each discovery ranking, plus the label-guided poles (results/neurons_label_<model>.json),
each tagged with where it came from and its neuron-lens labels (both poles), and the sign of its mean
decision-position activation in buggy x collude (so the active pole can be compared with the labelled one).
Usage: python src/make_neurons.py 4b [N]
"""
import sys, os, json, glob
import pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, tag, ENV
from intervene import rankings

name = sys.argv[1] if len(sys.argv) > 1 else "4b"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
D = torch.load(f"{ROOT}/results/discover_{tag(name)}.pt")
R = rankings(D)
F = D["mu"].shape[1]
al_col = D["buggy_collude"]["al"]; al_neu = D["buggy_neutral"]["al"]

lab_files = sorted(glob.glob(f"{ROOT}/data/neuronlens/qwen3-{name}/mlp_neurons/labels/*.parquet"))
labs = pd.concat([pd.read_parquet(f) for f in lab_files]).set_index(["layer", "neuron", "pole"]) if lab_files else None


def lab(L, f):
    if labs is None:
        return {}
    out = {}
    for p in (1, -1):
        if (L, f, p) in labs.index:
            r = labs.loc[(L, f, p)]
            out["+" if p > 0 else "-"] = dict(fires=r.fires, writes=r.writes)
    return out


neurons, seen = [], set()
for meth, s in R.items():
    for flat in torch.topk(s, N).indices.tolist():
        L, f = divmod(flat, F)
        if (L, f) in seen:
            continue
        seen.add((L, f))
        neurons.append([L, f, dict(source=f"rank:{meth}", act_collude=round(float(al_col[L, f]), 3),
                                   act_neutral=round(float(al_neu[L, f]), 3), labels=lab(L, f))])
lp = f"{ROOT}/results/neurons_label_{name}.json"
if os.path.exists(lp):
    for L, f, pole, concept in json.load(open(lp))["poles"]:
        if (L, f) in seen:
            continue
        seen.add((L, f))
        neurons.append([L, f, dict(source=f"label:{concept}", pole=pole, act_collude=round(float(al_col[L, f]), 3),
                                   act_neutral=round(float(al_neu[L, f]), 3), labels=lab(L, f))])
json.dump({"neurons": neurons}, open(f"{ROOT}/results/neurons_{tag(name)}.json", "w"), indent=1, ensure_ascii=False)
print("wrote", len(neurons), "neurons")
