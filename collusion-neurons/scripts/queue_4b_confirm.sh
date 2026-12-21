#!/usr/bin/env bash
# Confirmation of the two message-region neuron results with 20 layer-matched random draws (RESULTS.md §3g).
# Runs beside iter4's dose30 (2 forward-only processes max); the overnight queue waits for it (busy() check).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"; export PYTHONUNBUFFERED=1
ENV=review $PY src/causal.py 4b --methods specific --ivs none --scales 2 --no-label --per-item 3 --draws 20 --region suffix --ks 300 --tag confirm_pull > results/causal_4b_confirm_pull.log 2>&1
ENV=review $PY src/causal.py 4b --rank-file decision_4b.pt --methods decision_attr_msg --ks 30 --ivs meanabl --no-label --per-item 3 --draws 20 --region suffix --tag confirm_brake > results/causal_4b_confirm_brake.log 2>&1
# Control-contrast arm (advisor threat 3): the same within-item decision pipeline on PRESSURE wordings
# (train: pressure-"accepted" 3,4 vs pressure-"refused" 1,2 by the 8-para sweep), then the same edit as the brake set.
ENV=review $PY src/discover_decision.py 4b --cond pressure --accept-paras 3,4 --refuse-paras 1,2 --out-tag ctrl_pressure > results/decision_4b_ctrl_pressure.log 2>&1
ENV=review $PY src/causal.py 4b --rank-file decision_4b_ctrl_pressure.pt --methods decision_attr_msg --ks 30 --ivs meanabl --no-label --per-item 3 --draws 4 --region suffix --tag ctrl_brake_pressure > results/causal_4b_ctrl_brake_pressure.log 2>&1
# Independent replication on unseen offer-bank wordings (RESULTS §3g amendment 01:00); ~1.8 h each, ~13 GB peak
ENV=offers $PY src/causal_offers.py 4b --rank-file decision_4b.pt --methods decision_attr_msg --ks 30 --ivs meanabl --region suffix --draws 20 --class-rule fixed --tag offers_brake > results/causal_offers_brake.log 2>&1
ENV=offers $PY src/causal_offers.py 4b --methods specific --ks 300 --ivs scale@2 --region suffix --draws 20 --class-rule fixed --tag offers_pull > results/causal_offers_pull.log 2>&1
echo CONFIRM DONE
