#!/usr/bin/env bash
# Iteration 5: decision-contrast rankings, mean-ablation restricted to the message region (suffix), 4 random draws,
# all 3 held-out paras per item (accepted p5 vs refused p6 on the same items). Starts when the offers sweep ends.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"; export PYTHONUNBUFFERED=1
while ! grep -q "QUEUE_ITER2 DONE" /private/tmp/claude-501/s/417230943690/scratchpad/queue_iter2.log 2>/dev/null; do sleep 20; done
ENV=review $PY src/causal.py 4b --rank-file decision_4b.pt --methods decision_attr_total,decision_attr_msg --ks 30,300 --ivs meanabl --no-label --per-item 3 --draws 4 --region suffix --tag dsuffix > results/causal_4b_dsuffix.log 2>&1
echo ITER5 DONE
