# Edit ACCT and BASE from `accounts` / `quota` output, then: source cloud/delta/env.sh
export ACCT=REPLACE-delta-gpu
export BASE=/work/hdd/REPLACE
export W=$BASE/$USER
export HF_HOME=$W/hf
export REPO=$W/mechanistic-interpretability-experiments/collusion-neurons
export HF_HUB_DISABLE_TELEMETRY=1
