#!/usr/bin/env bash
# P2 placebo arm (RESULTS §3l), after the 8B behaviour look. One 4B job at a time.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"; export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
M=results/overnight_master.log
say(){ echo "$(date '+%F %T') $*" | tee -a "$M"; }
while pgrep -f "queue_4b_confirm2.sh|queue_4b_after_confirm2.sh|queue_8b_behavior.sh" >/dev/null || pgrep -f "src/.*\.py" >/dev/null; do sleep 10; done
say "START p2_placebo_smoke"
if $PY src/p2_placebo.py --smoke > results/p2_placebo_smoke.log 2>&1; then say "OK    p2_placebo_smoke"
  say "START p2_placebo (3 arms)"
  if $PY src/p2_placebo.py > results/p2_placebo.log 2>&1; then say "OK    p2_placebo"
    $PY src/p2_placebo.py --report > results/analysis_p2_placebo.txt 2>&1
  else say "FAIL  p2_placebo (see results/p2_placebo.log)"; fi
else say "FAIL  p2_placebo_smoke: full run not started"; fi
say "=== p2 placebo done ==="
