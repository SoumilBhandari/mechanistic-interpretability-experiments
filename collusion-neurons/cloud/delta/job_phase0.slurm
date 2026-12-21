#!/bin/bash
#SBATCH --job-name=cn-phase0
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=80g
#SBATCH --time=01:00:00
#SBATCH --output=results/cloud/%x-%j.out
#SBATCH --chdir=/work/hdd/bkfk/sbhandari6/mechanistic-interpretability-experiments/collusion-neurons
# Phase-0 port check, v4 8B. Submit from $REPO after `source cloud/delta/env.sh`, with the full 40-char sha that was pushed:
#   sbatch --account=$ACCT --export=ALL,EXPECT_SHA=<sha> cloud/delta/job_phase0.slurm
# SLURM copies this script at submit time, so `git pull` on the login node before submitting.
set -euo pipefail
: "${EXPECT_SHA:?pass --export=ALL,EXPECT_SHA=<full commit sha>}"
: "${W:?source cloud/delta/env.sh before sbatch}" "${REPO:?}" "${HF_HOME:?}"
cd "$REPO"
# (git pull is done on the login node before sbatch; compute nodes may lack GitHub access)
HEAD_SHA=$(git rev-parse HEAD)
[ "$HEAD_SHA" = "$EXPECT_SHA" ] || { echo "code sha $HEAD_SHA != EXPECT_SHA $EXPECT_SHA"; exit 1; }
DIRTY=$(git status --porcelain -- src data cloud)
[ -z "$DIRTY" ] || { echo "uncommitted changes in src/data/cloud:"; echo "$DIRTY"; exit 1; }
echo "code sha $HEAD_SHA"
set +u; module reset
module load pytorch-conda; set -u
source "$W/venv/bin/activate"
python3 - <<'PY'
import torch, transformers, tokenizers, numpy, huggingface_hub
v = (transformers.__version__, tokenizers.__version__, numpy.__version__, huggingface_hub.__version__)
assert v == ("5.8.1", "0.22.2", "2.2.6", "1.33.0"), v  # numpy from Delta module (Python 3.11 cannot take 2.5.5)
assert torch.cuda.is_available(), "no CUDA"
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
PY
# The export is gitignored: re-create it node-locally (tokenizer only). phase0_port asserts its sha256 equals the Mac export's.
EXPORT=/tmp/cn-phase0-$SLURM_JOB_ID.jsonl
ENV=offers4 srun python3 -u src/behavior_offers_v4.py 8b --items 20 --splits test --export "$EXPORT"
srun python3 -u src/phase0_port.py --export "$EXPORT"   # takes the node-local gpulock /tmp/cn-gpu-$SLURM_JOB_ID.lock
