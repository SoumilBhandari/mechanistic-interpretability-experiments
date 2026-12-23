#!/bin/bash
#SBATCH --job-name=cn-effect-map
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=60g
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=results/cloud/%x-%j.out
#SBATCH --chdir=/work/hdd/bkfk/sbhandari6/mechanistic-interpretability-experiments/collusion-neurons
# Effect map, one model per job, 1 h chunks (stream_tick.sh: cloud/delta/streams_effect_map/em_a100). One A100 40 GB:
# mem 60g and 8 CPUs keep billing at the GPU weight (2000 per GPU-hour; node: 257630 MB, 64 CPUs, 4 GPUs). FIT_CHECK=1:
# the body runs cloud/delta/effect_map_fit.py before the model loads (GPU >= 39 GiB; bf16 weights + KV must fit).
set -euo pipefail
GPU_WANT=A100
FIT_CHECK=1
: "${REPO:?source cloud/delta/env.sh before sbatch}"
source "$REPO/cloud/delta/effect_map_job.sh"
