#!/usr/bin/env bash
# Start the §3g confirmation runs right after the Shi line (i0s queue finished, or skipped by the r gate).
cd "$(dirname "$0")/.."
M=results/overnight_master.log
until grep -qE "OK    i0s_queue|FAIL  i0s_queue|GATE  r INVALID|FAIL  i0_dirs|overnight queue done" "$M" 2>/dev/null; do sleep 10; done
echo "$(date '+%F %T') START confirm (queue_4b_confirm.sh; after the Shi line)" >> "$M"
bash scripts/queue_4b_confirm.sh && echo "$(date '+%F %T') OK    confirm" >> "$M" || echo "$(date '+%F %T') FAIL  confirm" >> "$M"
