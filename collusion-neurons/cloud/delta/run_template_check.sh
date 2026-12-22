#!/bin/bash
# Delta LOGIN node (not sbatch; 0 GPU-h): tokenizer files only, into the NVMe HF cache. No weights, no model.
# Usage, from $REPO after `source cloud/delta/env.sh` and after setup.sh has built the venv:
#   bash cloud/delta/run_template_check.sh [--repo-list A,B]
# Gated repos are reported "needs licence" until a token is on Delta (README step 2); re-run then.
set -euo pipefail
: "${W:?source cloud/delta/env.sh first}" "${REPO:?}" "${HF_HOME:?}"
case "$HF_HOME" in /work/nvme/*) ;; *) echo "HF_HOME=$HF_HOME is not on NVMe"; exit 1;; esac
cd "$REPO"
set +u; module reset
module load pytorch-conda; set -u
source "$W/venv/bin/activate"
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir -p results/cloud
LOG=results/cloud/template_check-$(date +%Y%m%dT%H%M%S).out
{ echo "code sha $(git rev-parse HEAD) host $(hostname) HF_HOME $HF_HOME"
  nice -n 10 python3 -u src/template_check.py "$@"; } 2>&1 | tee "$LOG"
