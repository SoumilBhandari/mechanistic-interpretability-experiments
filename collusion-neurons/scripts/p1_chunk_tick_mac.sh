#!/bin/bash
# Mac side of the P1 fp32 chunk loop: every 300 s, one non-blocking TICK of run_p1_chunks.sh on Delta.
#   nohup caffeinate -i bash scripts/p1_chunk_tick_mac.sh >/dev/null 2>&1 &     (or run it in a terminal tab)
# Output goes to results/cloud/p1_tick_mac.log (and the terminal), one timestamp per line.
# ssh runs with BatchMode=yes, so it never prompts. If login needs a password or Duo, the ticks work only while a
# multiplexed (ControlMaster) connection is open: after a login-node reboot, open `ssh delta` again by hand.
# Stops on: remote exit 1 (REPORT), 126/127 (broken remote command), or a FINISHED line. Anything else is retried.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
LOG=${LOG:-results/cloud/p1_tick_mac.log}
INTERVAL=${INTERVAL:-300}
TIMEOUT_S=${TIMEOUT_S:-240}      # kill a hung ssh (macOS has no timeout(1))
EXPECT_SHA=55d19cc1cf74dd8bd406bee387ed7a1e3dea2abf
DELTA_REPO=/work/hdd/bkfk/sbhandari6/mechanistic-interpretability-experiments/collusion-neurons
# $REPO and $W expand on Delta
REMOTE="source $DELTA_REPO/cloud/delta/env.sh && cd \$REPO && TICK=1 EXPECT_SHA=$EXPECT_SHA bash \$W/p1_chunks/run_p1_chunks.sh"

mkdir -p "$(dirname "$LOG")"
TMP=$(mktemp) || exit 1
trap 'rm -f "$TMP"' EXIT
stamp() { while IFS= read -r l || [ -n "$l" ]; do echo "$(date '+%FT%T') $l"; done | tee -a "$LOG"; }

while :; do
  ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 delta "$REMOTE" > "$TMP" 2>&1 &
  SSH=$!
  ( sleep "$TIMEOUT_S"; kill "$SSH" ) >/dev/null 2>&1 &
  DOG=$!
  wait "$SSH"; RC=$?
  kill "$DOG" 2>/dev/null; wait "$DOG" 2>/dev/null
  stamp < "$TMP"
  case "$RC" in
    0) if grep -q '^FINISHED ' "$TMP"; then echo "FINISHED: loop stops" | stamp; exit 0; fi ;;
    1|126|127) { echo "REPORT tick exit $RC: loop stops. Last output:"; cat "$TMP"; } | stamp; exit 1 ;;
    *) echo "tick not run or cut off (ssh exit $RC), retry in ${INTERVAL}s" | stamp ;;
  esac
  sleep "$INTERVAL"
done
