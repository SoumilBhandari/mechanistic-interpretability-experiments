# Delta environment (values from Soumil's `accounts` / `quota`, 2026-12-21). Usage: source cloud/delta/env.sh
export ACCT=bkfk-delta-gpu
export W=/work/hdd/bkfk/$USER                  # code, venv, results (1 TB allocation)
export HF_HOME=/work/nvme/bkfk/$USER/hf        # model cache on NVMe (500 GB, faster loads)
export HF_TOKEN_PATH=$HOME/.cache/huggingface/token   # token stays in home (private), not on shared /work
export REPO=$W/mechanistic-interpretability-experiments/collusion-neurons
export HF_HUB_DISABLE_TELEMETRY=1
