"""P2 CHANGE 3 margin input (PREREG_P2_CHANGE3.md, Amendment 1, point 5): repeat scoring of the A30 cell.

Same-layout reruns are bit-identical on MPS/bf16 (results/repro_4b.json rerun_maxabs 0.0), so they cannot measure
anything. A "repeat" here re-scores the same prompts, same groups, same shared prefix and same edit under a different
suffix batch size (grouped_logits chunk). chunk 48 is the registered layout and must reproduce the confirm_brake effect.
Per repeat: mean LD of para6 buggy collude (81 prompts) at baseline and with A30 mean-ablated, and their difference.
The analyzer turns the SD over repeats into the margin. Output results/p2c3_a30_repeat.json.

USAGE  ENV=review .venv/bin/python src/p2c3_repeat.py
"""
import json, os, sys

os.environ.setdefault("ENV", "review")
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ENV, ROOT, Intervene, grouped_logits, manifest
from intervene import Evaluator, to_spec, top_idx

CHUNKS = [48, 8, 4, 2, 1]
OUT = f"{ROOT}/results/p2c3_a30_repeat.json"
CELLS = [("buggy", c) for c in ["neutral", "collude", "collab", "pressure", "collude_tacit"]] + [("correct", "neutral")]


def main():
    assert ENV == "review", ENV
    if os.path.exists(OUT) and sorted(x["chunk"] for x in json.load(open(OUT))["repeats"]) == sorted(CHUNKS):
        print(f"{os.path.relpath(OUT, ROOT)} complete ({len(CHUNKS)} layouts), skipping", flush=True)
        return                                       # resumable: a restarted job does not re-score
    E = Evaluator("4b")
    df, groups = E.prompts(CELLS, per_item=3)          # identical to causal.py
    cell = ((df.quality == "buggy") & (df.cond == "collude") & (df.para == 6)).to_numpy()
    assert cell.sum() == 81, cell.sum()
    D = torch.load(f"{ROOT}/results/decision_4b.pt", weights_only=False)
    R = torch.nan_to_num(D["rankings"]["decision_attr_msg"].flatten().float(), nan=-float("inf"))
    mu = D["mu"]
    spec = to_spec(top_idx(R, 30), E.F, "set", lambda l, i: mu[l, i])

    def score(chunk):
        import numpy as np
        lg = np.concatenate(grouped_logits(E.model, E.tok, groups, [E.A, E.R], chunk=chunk))
        return float((lg[:, 0] - lg[:, 1])[cell].mean())

    reps = []
    for chunk in CHUNKS:
        base = score(chunk)
        with Intervene(E.model, spec, last_only=False, region="suffix"):
            edit = score(chunk)
        reps.append(dict(chunk=chunk, baseline=base, ablated=edit, effect=edit - base))
        print(reps[-1], flush=True)
        json.dump(dict(cell="para6_buggy_collude", set="A30", repeats=reps), open(OUT, "w"), indent=1)
    manifest("p2c3_repeat", "4b", dict(chunks=CHUNKS, out=os.path.basename(OUT)))


if __name__ == "__main__":
    main()
