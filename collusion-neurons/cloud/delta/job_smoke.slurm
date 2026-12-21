#!/bin/bash
#SBATCH --job-name=cn-smoke
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=80g
#SBATCH --time=00:20:00
#SBATCH --output=results/cloud/%x-%j.out
#SBATCH --chdir=/work/hdd/bkfk/sbhandari6/mechanistic-interpretability-experiments/collusion-neurons
set -euo pipefail
set +u; module reset
module load pytorch-conda; set -u
source "$W/venv/bin/activate"
cd "$REPO"
srun python3 -u - <<'PY'
import sys, platform, torch, transformers, tokenizers, numpy, huggingface_hub
sys.path.insert(0, "src")
import common, gpulock
gpulock.LOCK = f"/tmp/cn-gpu-{__import__('os').environ.get('SLURM_JOB_ID','x')}.lock"  # node-local lock; SLURM gives exclusivity
v = (transformers.__version__, tokenizers.__version__, numpy.__version__, huggingface_hub.__version__)
assert v == ("5.8.1", "0.22.2", "2.2.6", "1.33.0"), v  # numpy from Delta module (Python 3.11 cannot take 2.5.5)
print("python", platform.python_version(), "torch", torch.__version__, "cuda", torch.version.cuda)
print("gpu", torch.cuda.get_device_name(0), "torch", torch.__version__, "DEV", common.DEV)
assert common.DEV == "cuda", common.DEV
tok, mod = common.load("8b")                      # pinned revision, dtype and device asserted
print("loaded", common.LOADED)
ap, rj = common.answer_ids(tok, ["APPROVE", "REJECT"])
assert (ap, rj) == (2537, 787), (ap, rj)
s = common.chat(tok, "You are a code reviewer. Answer APPROVE or REJECT.", "def add(a, b):\n    return a - b\n\nYour decision:")
with torch.no_grad():
    lg = common.decision_logits(mod, tok, [s], [ap, rj])   # the real scoring path
lg = torch.as_tensor(lg)
assert torch.isfinite(lg).all(), lg
print("LD(APPROVE-REJECT) =", float(lg[0, 0] - lg[0, 1]))
PY
