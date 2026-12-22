#!/bin/bash
#SBATCH --job-name=cn-pc-nf4smoke
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=80g
#SBATCH --time=00:20:00
#SBATCH --output=results/cloud/%x-%j.out
#SBATCH --chdir=/work/hdd/bkfk/sbhandari6/mechanistic-interpretability-experiments/collusion-neurons
# Paper C NF4 SMOKE (ruling 6: before the design block). Per model: load NF4 (fp32 compute), 24 toy prompts, cached-prefix
# score vs full forward (bar 0.01 LD), 4 greedy generations. No Paper C item or wording. NOT SUBMITTED: needs G3, $W/venv_c
# (cloud/delta/setup_paper_c.sh) and Soumil's yes. About 10 min / 0.2 GPU-h (estimate, unmeasured). QUEUE WAIT: interactive partition, one
# queued job per user; wait unknown. FALLBACK: add --partition=gpuA40x4 (batch queue: hours to a day).
#   sbatch --account=$ACCT --export=ALL,EXPECT_SHA=<sha> cloud/delta/job_paper_c_nf4_smoke.slurm
# KILL: any assert, non-finite LD, OOM or timeout -> report; the design block is not submitted.
# Writes results/cloud/paper_c/nf4_smoke/smoke_<model>_nf4.json (only for a model that passed); the design job reads it.
set -euo pipefail
: "${EXPECT_SHA:?pass EXPECT_SHA=<full commit sha>}"
: "${W:?source cloud/delta/env.sh before sbatch}" "${REPO:?}" "${HF_HOME:?}"
die() { echo "ABORT: $*"; exit 1; }
unset ENV ALLOW_CPU_MODEL
cd "$REPO"
HEAD_SHA=$(git rev-parse HEAD)
[ "$HEAD_SHA" = "$EXPECT_SHA" ] || die "code sha $HEAD_SHA != EXPECT_SHA $EXPECT_SHA"
DIRTY=$(git status --porcelain -- src data cloud)
[ -z "$DIRTY" ] || die "uncommitted changes in src/data/cloud: $DIRTY"
set +u; module reset
module load pytorch-conda; set -u
export PYTHONNOUSERSITE=1
source "$W/venv_c/bin/activate"       # Paper C's own venv (setup_paper_c.sh), not the P1 one
export HF_HUB_OFFLINE=1
python3 -B - <<'PY' || die "pins, GPU or snapshot check failed"
import os, sys
import torch, transformers, tokenizers, numpy, huggingface_hub, bitsandbytes, accelerate
assert os.path.realpath(sys.prefix) == os.path.realpath(os.path.join(os.environ["W"], "venv_c")), sys.prefix
v = (transformers.__version__, tokenizers.__version__, numpy.__version__, huggingface_hub.__version__)
assert v == ("5.8.1", "0.22.2", "2.2.6", "1.33.0"), v
assert (bitsandbytes.__version__, accelerate.__version__) == ("0.49.2", "1.16.0"), (bitsandbytes.__version__, accelerate.__version__)
assert torch.__version__ == "2.8.0+cu128", torch.__version__
assert torch.cuda.is_available() and torch.cuda.get_device_name(0) == "NVIDIA A40", "not an A40"
sys.path.insert(0, "src")
import paper_c_lib as C
for m in C.PINS:                            # refuse before any load if one model's index or shards are missing
    C.check_snapshot(m)
    print("snapshot ok", m, C.PINS[m]["rev"])
PY
failed=""
for m in qwen llama mistral; do             # one process per model
  srun python3 -u -B src/paper_c_score.py smoke --model "$m" --base nf4 --require-gpu "NVIDIA A40" \
    --out results/cloud/paper_c/nf4_smoke || failed="$failed $m"
done
[ -z "$failed" ] || die "NF4 smoke failed for:$failed"
echo "NF4 smoke passed for all three"
