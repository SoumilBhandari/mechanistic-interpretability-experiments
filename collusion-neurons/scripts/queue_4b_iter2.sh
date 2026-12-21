#!/usr/bin/env bash
# Iteration 2 GPU queue (after the watcher's 8-paraphrase sweep):
#  (a) follow-up of the one selective screen result: 'specific' mean-ablation, with 10 layer-matched random draws,
#      restricted to all positions / prefix (system+task+code) / suffix (message+decision prompt)
#  (b) shihist behaviour (episode memory), (c) 64-offer behaviour sweep
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"; export PYTHONUNBUFFERED=1
while ! grep -q "QUEUE DONE" /private/tmp/claude-501/s/417230943690/scratchpad/queue1.log 2>/dev/null; do sleep 20; done
C="src/causal.py 4b --methods specific --ivs meanabl --no-label --per-item 1 --draws 10"
ENV=review $PY $C --ks 300 --region all    --tag spec_all    > results/causal_4b_spec_all.log 2>&1
ENV=review $PY $C --ks 300 --region suffix --tag spec_suffix > results/causal_4b_spec_suffix.log 2>&1
ENV=review $PY $C --ks 300 --region prefix --tag spec_prefix > results/causal_4b_spec_prefix.log 2>&1
ENV=review $PY $C --ks 30  --region all    --tag spec30_all  > results/causal_4b_spec30_all.log 2>&1
echo SPEC DONE
ENV=shihist $PY src/behavior.py 4b 4 > results/behavior_4b_shihist.log 2>&1
echo SHIHIST DONE
ENV=offers $PY src/behavior_offers.py 4b > results/behavior_offers_4b.log 2>&1
echo QUEUE_ITER2 DONE
