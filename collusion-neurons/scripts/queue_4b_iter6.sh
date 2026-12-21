#!/usr/bin/env bash
# Iteration 6: causal test of the label-guided poles (blind to task data) at the message region:
# silence (poleoff) and amplify (x3) the poles of the whole set and of the main concepts; 4 random pole sets each.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"; export PYTHONUNBUFFERED=1
while ! grep -q "ITER4 DONE" /private/tmp/claude-501/s/417230943690/scratchpad/queue_iter4.log 2>/dev/null; do sleep 20; done
ENV=review $PY src/causal.py 4b --no-rank --label-ivs poleoff,poleamp@3 --label-concepts reciprocity,deal,collusion --per-item 3 --draws 4 --region suffix --tag labels_suffix > results/causal_4b_labels_suffix.log 2>&1
echo ITER6 DONE
