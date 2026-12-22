#!/bin/bash
# 2-GPU concurrency test for the P1 2-GPU chunk job (job_p1_fp32_chunk2g.slurm). Soumil approved running it in main chat
# (2026-12-22). Same partition, gres and step options as the 2-GPU chunk job; no model, no repo access.
# PASS = steps .0 and .1 start within a few seconds of each other AND report different GPU UUIDs.
# Submit from the login node:  sbatch --account=$ACCT job_gpu2_concurrency_test.slurm
#SBATCH --job-name=cn-gpu2-test
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --time=00:08:00
#SBATCH --no-requeue
#SBATCH --output=gpu2_test-%j.out
set -uo pipefail
echo "job $SLURM_JOB_ID node $(hostname) alloc CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
step() {
  srun --ntasks=1 --gpus=1 --exclusive --immediate=120 --cpus-per-task=8 --mem=8g bash -c '
    echo "step $SLURM_STEP_ID start $(date +%s.%N) CVD=${CUDA_VISIBLE_DEVICES:-unset}"
    nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader
    sleep 60
    echo "step $SLURM_STEP_ID end $(date +%s.%N)"'
}
step & P1=$!
step & P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
echo "rc $R1 $R2"
sacct -j "$SLURM_JOB_ID" -n -P -o JobID,Start,End,State,AllocTRES%60
