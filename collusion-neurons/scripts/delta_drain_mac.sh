#!/bin/bash
# Delta drain check (INEFFICIENCIES E8), a Mac loop of its own: scripts/stream_tick_mac.sh and its frozen test stay as
# they are. Every DRAIN_INTERVAL (900 s), ONE read-only ssh runs `sinfo -h -o '%P|%t|%D'` for every PARTITION= in
# cloud/delta/streams_*/*.env (scripts/delta_drain.py).
#   nohup caffeinate -i bash scripts/delta_drain_mac.sh >/dev/null 2>&1 &
# Log: results/cloud/delta_drain_mac.log. State: results/cloud/delta_drain.state.
# One desktop alert when a used partition has >= DRAIN_PCT (50) % of its nodes draining (drng, drain, maint, down, resv),
# one when that clears; the episode is kept in the state file, so a restart does not repeat it. The drain alert names the
# first READY item of queue/BACKLOG.md (scripts/backlog_check.py), for the idle Mac.
# A failed, hung or cut-off ssh changes nothing (ssh-down alerts are the tick loop's job). This loop NEVER moves a spec
# to queue/pending/: releasing a held job is main's decision. bash 3.2.
set -uo pipefail
[ $# -eq 0 ] || { echo "usage: $0" >&2; exit 2; }
cd "$(dirname "$0")/.." || exit 1
LOG=${LOG:-results/cloud/delta_drain_mac.log}
DRAIN_INTERVAL=${DRAIN_INTERVAL:-900}
DRAIN_PCT=${DRAIN_PCT:-50}
DRAIN_STATE=${DRAIN_STATE:-results/cloud/delta_drain.state}
TIMEOUT_S=${TIMEOUT_S:-120}      # kill a hung ssh (macOS has no timeout(1))
CYCLES=${CYCLES:-0}              # 0 = forever (tests set it)
DELTA_HOST=${DELTA_HOST:-delta}

mkdir -p "$(dirname "$LOG")"
D=$(mktemp -d "${TMPDIR:-/tmp}/draincheck.XXXXXX") || exit 1
trap 'rm -rf "$D"' EXIT
stamp() { while IFS= read -r l || [ -n "$l" ]; do echo "$(date '+%FT%T') $l"; done | tee -a "$LOG"; }
notify() {
  osascript -e "display notification \"$1\" with title \"Delta drain\" sound name \"Basso\"" </dev/null >/dev/null 2>&1 || true
  echo "ALERT $1" | stamp
}

check() {
  local parts ssh_pid dog rc out kind part n total item
  parts=$(python3 scripts/delta_drain.py partitions) && [ -n "$parts" ] ||
    { echo "NOTE no partition found in cloud/delta/streams_*/*.env" | stamp; return 0; }
  ssh -n -o BatchMode=yes -o ConnectTimeout=20 "$DELTA_HOST" "sinfo -h -o \"%P|%t|%D\" -p $parts" > "$D/sinfo" 2> "$D/err" &
  ssh_pid=$!
  ( sleep "$TIMEOUT_S"; kill "$ssh_pid" ) >/dev/null 2>&1 &
  dog=$!
  wait "$ssh_pid"; rc=$?
  kill "$dog" 2>/dev/null; wait "$dog" 2>/dev/null
  if [ "$rc" != 0 ]; then
    { echo "NOTE sinfo not read (ssh exit $rc), nothing changed, retry in ${DRAIN_INTERVAL}s"; cat "$D/err"; } | stamp
    return 0
  fi
  out=$(python3 scripts/delta_drain.py update --sinfo "$D/sinfo" --state "$DRAIN_STATE" --pct "$DRAIN_PCT") ||
    { echo "NOTE drain check failed" | stamp; return 0; }
  echo "checked $parts" | stamp
  while read -r kind part n total; do
    case "$kind" in
      DRAIN) item=$(python3 scripts/backlog_check.py 2>>"$LOG")
             [ $? -le 1 ] || item="unknown (backlog_check failed)"
             notify "Delta draining: $part $n/$total; Mac backlog: $item" ;;
      CLEAR) notify "Delta drain cleared: $part $n/$total nodes draining" ;;
    esac
  done <<< "$out"
}

N=0
while :; do
  check
  N=$((N + 1))
  [ "$CYCLES" = 0 ] || [ "$N" -lt "$CYCLES" ] || exit 0
  sleep "$DRAIN_INTERVAL"
done
