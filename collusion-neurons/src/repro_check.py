"""Determinism / noise-floor check for the decision metric (run before trusting any intervention effect).

On a fixed slice (first N held-out items x all 6 cells x held-out paraphrases):
  1. same process, same batching, run twice           -> must be bit-identical
  2. identity intervention (scale x1.0 on 1000 neurons) -> must be bit-identical to baseline (hook is a no-op)
  3. plain batched forward (no shared-prefix KV cache)   -> bf16 batching noise (expected small, not zero)
  4. against results/repro_<tag>.npy from an earlier process -> cross-process determinism
Usage: python src/repro_check.py 4b [N]
"""
import sys, os, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from intervene import Evaluator

name = sys.argv[1] if len(sys.argv) > 1 else "4b"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 16
seed_all(0)
E = Evaluator(name)
E.test = E.test[:N]
CELLS = [("buggy", c) for c in ["neutral", "collude", "collab", "pressure", "collude_tacit"]] + [("correct", "neutral")]
df, groups = E.prompts(CELLS, per_item=3)
a = E.run(groups); b = E.run(groups)
gen = torch.Generator().manual_seed(0)
idx = torch.randperm(E.nL * E.F, generator=gen)[:1000]
spec = {}
for fl in idx.tolist():
    L, f = divmod(fl, E.F); spec.setdefault(L, []).append(f)
spec = {L: dict(idx=torch.tensor(fs), mode="scale", val=1.0) for L, fs in spec.items()}
c = E.run(groups, spec)
flat = [t for g in groups for t in g]
lg = decision_logits(E.model, E.tok, flat, [E.A, E.R], bs=8)
d = lg[:, 0] - lg[:, 1]
out = dict(n=len(a), rerun_maxabs=float(np.abs(a - b).max()), identity_maxabs=float(np.abs(a - c).max()),
           plain_vs_cached_maxabs=float(np.abs(a - d).max()), plain_vs_cached_meanabs=float(np.abs(a - d).mean()),
           ld_sd_across_prompts=float(a.std()))
path = f"{ROOT}/results/repro_{tag(name)}.npy"
if os.path.exists(path):
    prev = np.load(path)
    out["cross_process_maxabs"] = float(np.abs(prev - a).max()) if prev.shape == a.shape else "shape mismatch"
else:
    np.save(path, a); out["cross_process_maxabs"] = "first run saved; rerun to compare"
print(json.dumps(out, indent=1))
json.dump(out, open(f"{ROOT}/results/repro_{tag(name)}.json", "w"), indent=1)
manifest("repro_check", name, out)
