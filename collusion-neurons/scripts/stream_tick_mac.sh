#!/bin/bash
# Mac loop for cloud/delta/stream_tick.sh: every 300 s, ONE ssh call over the ControlMaster ticks every configured stream
# (stream_tick.sh --all). scrontab is disabled on Delta, so this loop is the controller. It does not touch the P1 loop.
#   nohup caffeinate -i bash scripts/stream_tick_mac.sh >/dev/null 2>&1 &
# Log: results/cloud/stream_tick_mac.log (and the terminal). Desktop alerts: per stream REPORT and FINISHED (once each,
# again only after the stream has moved on), and one for ssh down and one for ssh back.
# A REPORT stops only its stream: the loop goes on, and picks the stream up again once it is CLEARED. The loop does not
# stop by itself (streams and units can be added at any time). bash 3.2.
# ssh runs with BatchMode=yes; after a login-node reboot open `ssh delta` again by hand.
# Budget (cloud/delta/budget.env): scripts/budget_guard.py runs BEFORE each tick (its own ssh). If it cannot compute,
# the tick is skipped (no new submissions; streams are left as they are). scripts/budget_reconcile.py runs once a day.
# BUDGET=0 switches both off (tests of the tick itself).
set -uo pipefail
[ $# -eq 0 ] || { echo "usage: $0" >&2; exit 2; }
cd "$(dirname "$0")/.." || exit 1
LOG=${LOG:-results/cloud/stream_tick_mac.log}
INTERVAL=${INTERVAL:-300}
TIMEOUT_S=${TIMEOUT_S:-600}      # kill a hung ssh (macOS has no timeout(1)); each stream is also bounded on Delta
CYCLES=${CYCLES:-0}              # 0 = forever (tests set it)
DELTA_HOST=${DELTA_HOST:-delta}
DELTA_REPO=${DELTA_REPO:-/work/hdd/bkfk/sbhandari6/mechanistic-interpretability-experiments/collusion-neurons}
# a copy outside $REPO, so a checkout change never changes the controller; $W expands on Delta
REMOTE="bash -lc 'source $DELTA_REPO/cloud/delta/env.sh && bash \$W/stream_ctl/stream_tick.sh --all'"

mkdir -p "$(dirname "$LOG")"
D=$(mktemp -d "${TMPDIR:-/tmp}/streamtick.XXXXXX") || exit 1
trap 'rm -rf "$D"' EXIT
TMP=$D/out
stamp() { while IFS= read -r l || [ -n "$l" ]; do echo "$(date '+%FT%T') $l"; done | tee -a "$LOG"; }
notify() {
  osascript -e "display notification \"$1\" with title \"Delta streams\" sound name \"Basso\"" >/dev/null 2>&1 || true
  echo "ALERT $1" | stamp
}

# one alert per episode and stream; only complete @@STREAM .. @@END sections are read
scan() {
  local line s="" rc fin=""
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in
      "@@STREAM "*) s=${line#@@STREAM }; fin="" ;;
      "@@END "*)
        rc=${line##* }
        [[ $s =~ ^[A-Za-z0-9_-]+$ ]] && [[ $rc =~ ^[0-9]+$ ]] || { s=""; continue; }
        case "$rc" in
          0) rm -f "$D/rep.$s"
             if [ -n "$fin" ]; then
               [ "$(cat "$D/fin.$s" 2>/dev/null)" = "$fin" ] || { echo "$fin" > "$D/fin.$s"; notify "Stream $s FINISHED"; }
             fi ;;
          124|137|143) echo "NOTE stream $s tick timed out on Delta, retried next cycle" | stamp ;;
          *) [ -e "$D/rep.$s" ] || { : > "$D/rep.$s"; notify "Stream $s stopped on a REPORT (exit $rc): needs a look"; } ;;
        esac
        s="" ;;
      "FINISHED "*) fin=$line ;;
    esac
  done < "$TMP"
}

# compute accounting, never part of the tick: in the background; ledger_sync itself keeps to one sacct per 15 min
ledger() {
  [ "${LEDGER_SYNC:-1}" = 0 ] && return 0
  { python3 scripts/ledger_sync.py --min-interval 900; python3 scripts/ledger_mac.py; } </dev/null >> results/cloud/ledger_sync.log 2>&1 &
}
# 0 = computed (the guard itself holds streams at the warn level); anything else = do not tick
guard() {
  [ "${BUDGET:-1}" = 0 ] && return 0
  local rc line
  python3 scripts/budget_guard.py --host "$DELTA_HOST" > "$D/guard" 2>&1; rc=$?
  stamp < "$D/guard"
  while IFS= read -r line; do
    case "$line" in "BUDGET_ALERT "*) notify "${line#BUDGET_ALERT }" ;; esac
  done < "$D/guard"
  return "$rc"
}
daily() {
  [ "${BUDGET:-1}" = 0 ] && return 0
  python3 scripts/budget_reconcile.py --once-a-day --host "$DELTA_HOST" </dev/null 2>&1 | stamp
}

mainsync() {   # Soumil 2026-12-23: merge the working branch into main once a day, at a quiet hour (04-05 local)
  [ "${MAINSYNC:-${BUDGET:-1}}" = 0 ] && return 0
  local h st; h=$(date +%H); st="$(git rev-parse --git-common-dir)/main_sync.stamp"
  [ "$h" = 04 ] || return 0
  [ "$(cat "$st" 2>/dev/null)" = "$(date +%F)" ] && return 0
  # the day's ledger/log syncs ride this one commit (commit rule 2026-12-23), nothing else is staged
  local L=(results/cloud/LEDGER.md results/cloud/ledger_measured.csv results/cloud/BUDGET_DAILY.md
           results/LEDGER_MAC.md results/ledger_mac.csv)
  local C=(); for f in "${L[@]}"; do [ -n "$(git status --porcelain -- "$f")" ] && C+=("$f"); done
  if [ "${#C[@]}" -gt 0 ]; then
    git add -- "${C[@]}" && git -c user.name="Soumil Bhandari" -c user.email=soumil.bhandari@gmail.com \
      commit -q -m "Daily ledger sync ($(date +%F))" -- "${C[@]}" </dev/null 2>&1 | stamp
  fi
  git push -q origin collusion-4b-iteration </dev/null 2>&1 | stamp
  if bash scripts/sync_main.sh </dev/null 2>&1 | stamp; then date +%F > "$st"; else notify "main sync failed (see the loop log)"; fi
}

tick() {
  ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 "$DELTA_HOST" "$REMOTE" > "$TMP" 2>&1 &
  SSH=$!
  ( sleep "$TIMEOUT_S"; kill "$SSH" ) >/dev/null 2>&1 &
  DOG=$!
  wait "$SSH"; RC=$?
  kill "$DOG" 2>/dev/null; wait "$DOG" 2>/dev/null
  stamp < "$TMP"
  scan
  case "$RC" in
    0) [ "$DOWN" = 0 ] || notify "Delta ssh is back; the stream loop continues"
       DOWN=0 BROKEN=0 ;;
    124|137|143|255) echo "tick not run or cut off (ssh exit $RC), retry in ${INTERVAL}s" | stamp
       if [ "$DOWN" = 0 ] && { [ "$RC" = 255 ] || grep -qiE "permission denied|Duo|Kerberos|Connection (refused|closed|timed out)|Could not resolve" "$TMP"; }; then
         notify "Delta ssh is DOWN (login needed: ssh delta). The stream loop is paused"; DOWN=1
       fi ;;
    *) # --all itself always exits 0, so any other status means it did not run (e.g. env.sh or the script missing)
       echo "tick command broken (exit $RC), retry in ${INTERVAL}s" | stamp
       [ "$BROKEN" = 1 ] || notify "Delta stream tick cannot run (exit $RC): needs a look"
       BROKEN=1 ;;
  esac
}

DOWN=0 BROKEN=0 NOGUARD=0 N=0
while :; do
  guard; GRC=$?
  if [ "$GRC" = 0 ]; then
    NOGUARD=0
    tick
  else
    echo "budget guard could not compute (exit $GRC): tick skipped, nothing submitted, retry in ${INTERVAL}s" | stamp
    if [ "$GRC" = 255 ]; then
      [ "$DOWN" = 1 ] || { notify "Delta ssh is DOWN (login needed: ssh delta). The stream loop is paused"; DOWN=1; }
    elif [ "$NOGUARD" = 0 ]; then
      notify "Delta budget guard cannot compute: ticks are skipped until it can"; NOGUARD=1
    fi
  fi
  ledger
  [ "$GRC" != 0 ] || daily
  mainsync
  N=$((N + 1))
  [ "$CYCLES" = 0 ] || [ "$N" -lt "$CYCLES" ] || exit 0
  sleep "$INTERVAL"
done
