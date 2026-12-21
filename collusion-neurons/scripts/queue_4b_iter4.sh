#!/usr/bin/env bash
# Iteration 4: dose-response of the 'specific' set at the message region (suffix): necessity without mean-ablation's
# overshoot (scale <1) and sufficiency (scale >1: do refused offers become accepted?). All 3 held-out paras per item.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"; export PYTHONUNBUFFERED=1
while ! grep -q "ITER3 DONE" /private/tmp/claude-501/s/417230943690/scratchpad/queue_iter3.log 2>/dev/null; do sleep 20; done
C="src/causal.py 4b --methods specific --ivs none --no-label --per-item 3 --draws 4 --region suffix"
ENV=review $PY $C --ks 300 --scales 0,0.5,2 --tag dose300 > results/causal_4b_dose300.log 2>&1
ENV=review $PY $C --ks 30 --scales 0,3 --tag dose30 > results/causal_4b_dose30.log 2>&1
echo ITER4 DONE
