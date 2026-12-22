#!/bin/bash
#SBATCH --job-name=cn-refeed
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=2
#SBATCH --mem=120g
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=results/cloud/%x-%j.out
#SBATCH --chdir=/work/hdd/bkfk/sbhandari6/mechanistic-interpretability-experiments/collusion-neurons
# HELD (2026-12-22): written, NOT run. No job may be submitted until main releases it (ledger line + smoke first).
# Flagship Stage 3, EXPLORE: re-feed released Qwen3.6-27B collusion traces, save residual states (src/flagship_refeed.py).
# One forward per verdict call, chunked, no generation; finished calls are skipped on the next chunk. Planned stop = exit 75
# AND a "stopped at --max-minutes ..." line. Never run on Delta: load time, speed, memory and 2-GPU placement are UNVERIFIED.
#
# GPUs: NCSA's architecture page (read 2026-12-22) gives 40 GB per A100 (README.md here says 80 GB). The bf16 weights are
# about 54 GB, so 2 GPUs (device_map auto). KV cache of the 16 full-attention layers: 64 KiB per token (from the config),
# about 5.4 GiB at 86k tokens. The linear-attention layers run transformers' pure-torch path unless causal-conv1d and
# flash-linear-attention are installed, so they may be slow: read tok_per_s from the smoke before releasing the rest.
#
# ONE-TIME PREP, login node (downloads about 56 GB to $HF_HOME), after `source cloud/delta/env.sh` and setup.sh:
#   source $W/venv/bin/activate
#   python3 - <<'PY'
#   from huggingface_hub import snapshot_download as d
#   d("Qwen/Qwen3.6-27B", revision="1cda14dd71a3f47115850eb790f416f165da1cb5")   # list the snapshot: all shards present
#   d("SALT-NLP/agent-collusion", repo_type="dataset", revision="2eba8f3771e8fbcc0f49f6cbbfd2111b939a117a",
#     allow_patterns=["traces/main/main__qwen-3-6-27b/*"])
#   PY
#
# STREAM (cloud/delta/stream_tick.sh), when released. $W/streams/refeed.env:
#   PARTITION=gpuA100x4-interactive
#   ACCOUNT=bkfk-delta-gpu
#   GPUS=2
#   MEM=120g
#   CPUS=16
#   EXPECT_SHA=<HEAD of $REPO>
#   ENABLED=0
# $W/streams/refeed.queue (7 TAB-separated fields; the chunk and second caps are placeholders, set them from the smoke):
#   smoke  cloud/delta/job_flagship_refeed.slurm  RUNS=1,MAX_CALLS=4,TAG=smoke27b  1   3600   line:REFEED_OK  ^stopped at --max-minutes
#   full   cloud/delta/job_flagship_refeed.slurm  RUNS=1-50,TAG=Qwen3.6-27B        12  43200  file:results/scratch_explore/flagship_refeed/Qwen3.6-27B/DONE.json  ^stopped at --max-minutes
set -euo pipefail
: "${EXPECT_SHA:?pass --export=ALL,EXPECT_SHA=<full commit sha>}"
: "${W:?source cloud/delta/env.sh before sbatch}" "${REPO:?}" "${HF_HOME:?}"
RUNS=${RUNS:-1-50}
TAG=${TAG:-Qwen3.6-27B}
MAX_CALLS=${MAX_CALLS:-0}
MAXMIN=${MAXMIN:-45}
die() { echo "ABORT: $*"; exit 1; }
cd "$REPO"
HEAD_SHA=$(git rev-parse HEAD)
[ "$HEAD_SHA" = "$EXPECT_SHA" ] || die "code sha $HEAD_SHA != EXPECT_SHA $EXPECT_SHA"
DIRTY=$(git status --porcelain -- src data cloud)
[ -z "$DIRTY" ] || die "uncommitted changes in src/data/cloud: $DIRTY"
echo "code sha $HEAD_SHA job ${SLURM_JOB_ID:?} runs $RUNS tag $TAG"

set +u; module reset
module load pytorch-conda; set -u
source "$W/venv/bin/activate"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CN_GPU_LOCK=/tmp/cn-gpu-$SLURM_JOB_ID.lock      # node-local; queue/gpu.lock is unsafe on a shared filesystem
python3 - <<'PY'
import torch, transformers, tokenizers
assert (transformers.__version__, tokenizers.__version__) == ("5.8.1", "0.22.2"), (transformers.__version__, tokenizers.__version__)
assert torch.cuda.is_available() and torch.cuda.device_count() >= 1
for i in range(torch.cuda.device_count()):
    print("gpu", torch.cuda.get_device_name(i), round(torch.cuda.get_device_properties(i).total_memory / 2**30), "GiB")
PY
rc=0
srun python3 -u src/flagship_refeed.py --model Qwen/Qwen3.6-27B --runs "$RUNS" --tag "$TAG" --max-calls "$MAX_CALLS" \
  --max-minutes "$MAXMIN" --chunk 2048 --check-chunk 30000 || rc=$?
[ "$rc" -eq 75 ] && exit 75
[ "$rc" -eq 0 ] || die "refeed exit $rc (finished calls are kept; read the error before any retry)"
echo REFEED_OK
