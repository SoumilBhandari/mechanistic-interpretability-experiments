#!/bin/bash
#SBATCH --job-name=cn-effect-map
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=60g
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=results/cloud/%x-%j.out
#SBATCH --chdir=/work/hdd/bkfk/sbhandari6/mechanistic-interpretability-experiments/collusion-neurons
# Effect map, one model per job, 1 h chunks (stream_tick.sh: cloud/delta/streams_effect_map/). One A40: mem 60g keeps billing at the GPU weight (1000 per GPU-hour). Mistral-Small and gpt-oss-20b (ruling d) run on 2 A40 through stream em_a40x2 (--gpus-per-node=2 overrides).
set -euo pipefail
GPU_WANT=A40
: "${REPO:?source cloud/delta/env.sh before sbatch}"
source "$REPO/cloud/delta/effect_map_job.sh"
