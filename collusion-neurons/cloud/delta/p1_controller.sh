#!/bin/bash
# NOT USABLE AS PLANNED: scrontab is disabled on Delta (see p1_scrontab.txt). Unused unless NCSA enables it.
# One controller run, for scrontab (p1_scrontab.txt): TICK mode of run_p1_chunks.sh beside this file. Install in
# $W/p1_chunks/. Exits 0 after any tick (a REPORT stays in the log and stops the chain by itself); output is appended to
# $STATE_DIR/p1_ctrl.out only when it differs from the previous run's.
set -u
HERE=$(cd "$(dirname "$0")" && pwd) || exit 1
REPO_DIR=${REPO_DIR:-/work/hdd/bkfk/sbhandari6/mechanistic-interpretability-experiments/collusion-neurons}
. "$REPO_DIR/cloud/delta/env.sh" || exit 1
export STATE_DIR=${STATE_DIR:-$W/state}
mkdir -p "$STATE_DIR" || exit 1
o=$(TICK=1 EXPECT_SHA=${EXPECT_SHA:-55d19cc1cf74dd8bd406bee387ed7a1e3dea2abf} bash "$HERE/run_p1_chunks.sh" 2>&1); rc=$?
if [ "rc=$rc $o" != "$(cat "$STATE_DIR/p1_ctrl.last" 2>/dev/null)" ]; then
  echo "$(date '+%FT%T') host $(hostname) rc=$rc"; printf '%s\n' "$o"
  printf '%s\n' "rc=$rc $o" > "$STATE_DIR/p1_ctrl.last"
fi >> "$STATE_DIR/p1_ctrl.out"
exit 0
