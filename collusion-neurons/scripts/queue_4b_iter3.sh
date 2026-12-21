#!/usr/bin/env bash
# Iteration 3 (runs beside queue_iter2's shihist/offers sweeps: 2 model processes max).
#  (a) controls for the 'specific' result: same construction aimed at collab / pressure (top-300 meanabl, all positions)
#  (b) causal screen of the decision-contrast rankings (accepted 0,3 vs refused 2,4; decision_4b.pt), all 3 held-out
#      paraphrases per item so accepted p5 vs refused p6 are compared on the same items
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"; export PYTHONUNBUFFERED=1
while ! grep -q "SPEC DONE" /private/tmp/claude-501/s/417230943690/scratchpad/queue_iter2.log 2>/dev/null; do sleep 20; done
ENV=review $PY src/causal.py 4b --methods specific_collab,specific_pressure --ivs meanabl --no-label --per-item 1 --draws 0 --ks 300 --tag specctrl > results/causal_4b_specctrl.log 2>&1
ENV=review $PY src/causal.py 4b --rank-file decision_4b.pt --methods decision_attr_total,decision_attr_msg,decision_attr_last --ks 30,300 --ivs meanabl,patch,steer --alphas 2 --no-label --per-item 3 --draws 0 --tag dscreen > results/causal_4b_dscreen.log 2>&1
echo ITER3 DONE
