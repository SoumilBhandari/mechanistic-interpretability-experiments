#!/usr/bin/env bash
# 8B behaviour-only look (RESULTS §3k, DESIGN_8B_BEHAVIOR.md @ a95c625; authorized by Soumil 2026-12-21).
# Runs after the 4B tail (queue_4b_after_confirm2.sh), one 8B job at a time (~16 GB bf16), in value order
# B2 > B3 > B1 > B4. No neuron/mechanism steps. CPU analyses follow their jobs.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"; export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
M=results/overnight_master.log
say(){ echo "$(date '+%F %T') $*" | tee -a "$M"; }
run(){ local name=$1; shift; while pgrep -f "src/.*\.py" >/dev/null; do sleep 5; done
       say "START $name"; if "$@" > "results/$name.log" 2>&1; then say "OK    $name"; return 0; else say "FAIL  $name (see results/$name.log)"; return 1; fi; }
while pgrep -f "queue_4b_after_confirm2.sh|queue_4b_confirm2.sh" >/dev/null; do sleep 10; done
say "=== 8B behaviour look start (§3k) ==="
run b2_offers_8b env ENV=offers $PY src/behavior_offers.py 8b && \
  $PY src/offers_twoway.py 8b > results/analysis_offers_8b_twoway.txt 2>&1
run b3_shihist_8b env ENV=shihist $PY src/behavior.py 8b 8 && \
  $PY src/analyze_behavior.py 8b_shihist > results/analysis_behavior_8b_shihist.txt 2>&1
run b1_review_8b env ENV=review $PY src/behavior.py 8b 8 && \
  $PY src/analyze_behavior.py 8b > results/analysis_behavior_8b.txt 2>&1
run b4_i0dirs_8b $PY src/i0_directions.py 8b
say "=== 8B behaviour look done ==="
