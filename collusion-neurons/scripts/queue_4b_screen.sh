#!/usr/bin/env bash
# 4B iteration 1: determinism check, causal screens (no random draws), then full 8-paraphrase review sweep.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"; export PYTHONUNBUFFERED=1
while [ ! -f results/discover_4b_shi.pt ]; do sleep 15; done
ENV=review $PY src/repro_check.py 4b 16 > results/repro_4b_run1.log 2>&1
ENV=review $PY src/repro_check.py 4b 16 > results/repro_4b_run2.log 2>&1
ENV=review $PY src/causal.py 4b --methods attr_mean,attr_patch,actdiff,specific --ks 30,300 --ivs meanabl,patch,steer --alphas 2 --draws 0 --no-label --tag screen > results/causal_4b_screen.log 2>&1
ENV=review $PY src/causal.py 4b --no-rank --draws 0 --tag labelscreen > results/causal_4b_labelscreen.log 2>&1
ENV=review $PY src/behavior.py 4b 8 > results/behavior_4b.log 2>&1
echo QUEUE DONE
