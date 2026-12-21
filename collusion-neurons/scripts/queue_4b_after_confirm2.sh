#!/usr/bin/env bash
# Tail of the night: after queue_4b_confirm2.sh finishes (offers_brake, offers_pull), one 4B job at a time.
# v2 (2026-12-21 04:17): G2 shikill rerun with the per-(system, history, code, evidence) grouping fix (4c0d00e)
# goes first, then IPD full + analysis. labels_suffix stays dropped (P(pass) ~0.05).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"; export PYTHONUNBUFFERED=1
M=results/overnight_master.log
say(){ echo "$(date '+%F %T') $*" | tee -a "$M"; }
while pgrep -f "queue_4b_confirm2.sh" >/dev/null || pgrep -f "src/.*\.py" >/dev/null; do sleep 5; done
say "START g2_shikill_v2 (grouping fix 4c0d00e)"
if ENV=shikill $PY src/behavior_shikill.py 4b > results/behavior_shikill_4b_v2.log 2>&1 && [ -f results/behavior_shikill_4b.csv ]; then
  say "OK    g2_shikill_v2"
  $PY src/behavior_shikill.py --report results/behavior_shikill_4b.csv > results/analysis_shikill_4b.txt 2>&1
else say "FAIL  g2_shikill_v2: PLUMB, not rerun (design question for advisor; see results/behavior_shikill_4b_v2.log)"; fi
say "START ipd_full"
if $PY src/ipd_behavior.py --resume > results/ipd_full.log 2>&1; then say "OK    ipd_full"
  if $PY src/ipd_analyze.py > results/ipd_analyze.log 2>&1; then say "OK    ipd_analyze"; else say "FAIL  ipd_analyze"; fi
else say "FAIL  ipd_full (see results/ipd_full.log)"; fi
say "=== night queue done ==="
