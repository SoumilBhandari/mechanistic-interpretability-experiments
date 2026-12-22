#!/bin/bash
# Mac side of the P1 fp32 chunk loop. scrontab is disabled on Delta (QR G3 2026-12-22), so --tick IS the controller;
# without an argument this only OBSERVES.
#   bash scripts/p1_chunk_tick_mac.sh           observe: log tail, queue, controller state. Writes nothing on Delta.
#   bash scripts/p1_chunk_tick_mac.sh --tick    FALLBACK without a working controller: one TICK of run_p1_chunks.sh every 300 s
# For a long run: nohup caffeinate -i bash scripts/p1_chunk_tick_mac.sh >/dev/null 2>&1 &
# Output goes to results/cloud/p1_tick_mac.log (and the terminal), one timestamp per line.
# ssh runs with BatchMode=yes, so it never prompts. If login needs a password or Duo, this works only while a
# multiplexed (ControlMaster) connection is open: after a login-node reboot, open `ssh delta` again by hand.
# Stops on: remote exit 1 (REPORT), 126/127 (broken remote command), or a FINISHED line. Anything else is retried.
set -uo pipefail
MODE=observe
case "${1:-}" in
  "") ;;
  --tick) MODE=tick ;;
  *) echo "usage: $0 [--tick]" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.." || exit 1
LOG=${LOG:-results/cloud/p1_tick_mac.log}
INTERVAL=${INTERVAL:-300}
TIMEOUT_S=${TIMEOUT_S:-240}      # kill a hung ssh (macOS has no timeout(1))
EXPECT_SHA=55d19cc1cf74dd8bd406bee387ed7a1e3dea2abf
DELTA_REPO=${DELTA_REPO:-/work/hdd/bkfk/sbhandari6/mechanistic-interpretability-experiments/collusion-neurons}

# Read-only. Exit 1 if the last entry of any model is REPORT. Runs on Delta.
IFS= read -r -d '' OBSERVE <<'REMOTE_EOF'
L=results/cloud/p1_chunks.log
echo "--- log"; tail -n 6 "$L"
q=$(squeue -h -u "$(id -un)" -o '%i %j %T %r') || q="squeue failed"
echo "--- queue"; echo "$q"
for f in "$W/state/p1_loop.json" "$W/state/p1_ctrl.out"; do
  [ ! -f "$f" ] || { echo "--- $f"; tail -n 4 "$f"; }
done
if grep '^FINISHED ' "$L"; then exit 0; fi
bad=$(awk '$2 ~ /^model=/ {k[$2] = $1; l[$2] = $0} END {for (m in k) if (k[m] == "REPORT") print l[m]}' "$L")
[ -z "$bad" ] || { echo "unresolved: $bad"; exit 1; }
exit 0
REMOTE_EOF
# $REPO and $W expand on Delta
PRE="source $DELTA_REPO/cloud/delta/env.sh && cd \$REPO"
# login shell for --tick: the chunk job inherits the submitter's environment and calls `module`
if [ "$MODE" = tick ]; then REMOTE="bash -lc '$PRE && TICK=1 EXPECT_SHA=$EXPECT_SHA bash \$W/p1_chunks/run_p1_chunks.sh'"
else REMOTE="$PRE || exit 127
$OBSERVE"; fi

mkdir -p "$(dirname "$LOG")"
TMP=$(mktemp) || exit 1
trap 'rm -f "$TMP"' EXIT
stamp() { while IFS= read -r l || [ -n "$l" ]; do echo "$(date '+%FT%T') $l"; done | tee -a "$LOG"; }

# compute accounting, never part of the tick: in the background; ledger_sync itself keeps to one sacct per 15 min
ledger() {
  [ "${LEDGER_SYNC:-1}" = 0 ] && return 0
  { python3 scripts/ledger_sync.py --min-interval 900; python3 scripts/ledger_mac.py; } </dev/null >> results/cloud/ledger_sync.log 2>&1 &
}
echo "mode $MODE" | stamp
if [ "$MODE" = observe ] && ! pgrep -f 'p1_chunk_tick_mac.sh --tick' >/dev/null; then
  echo "NOTE no --tick loop is running on this Mac: nothing submits the next chunk (scrontab is disabled on Delta)" | stamp
fi
notify() { osascript -e "display notification \"$1\" with title \"P1 Delta loop\" sound name \"Basso\"" >/dev/null 2>&1 || true; }
DOWN=0                           # alert once per outage (advisor 2026-12-22): a dead ControlMaster needs Soumil's re-login
while :; do
  ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 delta "$REMOTE" > "$TMP" 2>&1 &
  SSH=$!
  ( sleep "$TIMEOUT_S"; kill "$SSH" ) >/dev/null 2>&1 &
  DOG=$!
  wait "$SSH"; RC=$?
  kill "$DOG" 2>/dev/null; wait "$DOG" 2>/dev/null
  stamp < "$TMP"
  ledger
  case "$RC" in
    0) [ "$DOWN" = 0 ] || { echo "ssh back after an outage" | stamp; notify "Delta ssh is back; the P1 chunk loop continues"; }; DOWN=0
       if grep -q '^FINISHED ' "$TMP"; then echo "FINISHED: loop stops" | stamp; notify "P1 chunks FINISHED"; exit 0; fi ;;
    1|126|127) { echo "REPORT $MODE exit $RC: loop stops. Last output:"; cat "$TMP"; } | stamp; notify "P1 loop STOPPED on a REPORT: needs a look"; exit 1 ;;
    *) echo "$MODE not run or cut off (ssh exit $RC), retry in ${INTERVAL}s" | stamp
       if [ "$DOWN" = 0 ] && grep -qiE "permission denied|Duo|Kerberos|Connection (refused|closed|timed out)|Could not resolve" "$TMP"; then
         notify "Delta ssh is DOWN (login needed: ssh delta). The P1 chunk loop is paused"; echo "ALERT ssh down: desktop notification sent" | stamp; DOWN=1
       fi ;;
  esac
  sleep "$INTERVAL"
done
