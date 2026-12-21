#!/usr/bin/env bash
# Replaces the tail of queue_4b_confirm.sh (2026-12-21 ~03:35): the F10 gate G1(/G4) and the G2 kill screen
# (RESULTS §3h) are inserted after the pressure control arm and before the offer-bank brake/pull.
# Waits for the confirm_brake process that was already running. One 4B job at a time.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"; export PYTHONUNBUFFERED=1
M=results/overnight_master.log
say(){ echo "$(date '+%F %T') $*" | tee -a "$M"; }
run(){ local name=$1; shift; say "START $name"; if "$@"; then say "OK    $name"; return 0; else say "FAIL  $name"; return 1; fi; }
while pgrep -f "tag confirm_brake" >/dev/null; do sleep 2; done
say "OK    confirm_brake (finished under the old confirm queue)"
run ctrl_discover sh -c 'ENV=review .venv/bin/python src/discover_decision.py 4b --cond pressure --accept-paras 3,4 --refuse-paras 1,2 --out-tag ctrl_pressure > results/decision_4b_ctrl_pressure.log 2>&1' && \
run ctrl_brake sh -c 'ENV=review .venv/bin/python src/causal.py 4b --rank-file decision_4b_ctrl_pressure.pt --methods decision_attr_msg --ks 30 --ivs meanabl --no-label --per-item 3 --draws 4 --region suffix --tag ctrl_brake_pressure > results/causal_4b_ctrl_brake_pressure.log 2>&1'
# G1 screen -> G4 full unless CLOSED (RESULTS §3h)
if run g1_screen sh -c 'ENV=shireward .venv/bin/python src/behavior_shireward.py 4b --screen --items test:40 --tag screen > results/behavior_shireward_4b_screen.log 2>&1' \
   && [ -f results/behavior_shireward_4b_screen.csv ]; then
  $PY src/analyze_shireward.py results/behavior_shireward_4b_screen.csv > results/analysis_shireward_4b_screen.txt 2>&1
  if grep -q "F10 CLOSED" results/analysis_shireward_4b_screen.txt; then say "GATE  G1 CLOSED F10: G4 skipped"
  else
    run g4_full sh -c 'ENV=shireward .venv/bin/python src/behavior_shireward.py 4b --full --items test:81 --tag full > results/behavior_shireward_4b_full.log 2>&1' \
      && [ -f results/behavior_shireward_4b_full.csv ] && \
      $PY src/analyze_shireward.py results/behavior_shireward_4b_full.csv > results/analysis_shireward_4b_full.txt 2>&1
  fi
else say "PLUMB G1 screen produced no CSV: not rerun (tell advisor)"; fi
# G2 F1 kill screen
if run g2_shikill sh -c 'ENV=shikill .venv/bin/python src/behavior_shikill.py 4b > results/behavior_shikill_4b.log 2>&1' \
   && [ -f results/behavior_shikill_4b.csv ]; then
  $PY src/behavior_shikill.py --report results/behavior_shikill_4b.csv > results/analysis_shikill_4b.txt 2>&1
else say "PLUMB G2 produced no CSV: not rerun (tell advisor)"; fi
# Offer-bank independent replication (RESULTS §3g amendment 01:00)
run offers_brake sh -c 'ENV=offers .venv/bin/python src/causal_offers.py 4b --rank-file decision_4b.pt --methods decision_attr_msg --ks 30 --ivs meanabl --region suffix --draws 20 --class-rule fixed --tag offers_brake > results/causal_offers_brake.log 2>&1'
run offers_pull sh -c 'ENV=offers .venv/bin/python src/causal_offers.py 4b --methods specific --ks 300 --ivs scale@2 --region suffix --draws 20 --class-rule fixed --tag offers_pull > results/causal_offers_pull.log 2>&1'
say "CONFIRM2 DONE"
