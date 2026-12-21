#!/usr/bin/env bash
# DESIGN_I0 3.10 queue (headline Shi 2x2). Cheapest decisive first; every step logs to results/i0s_<step>.log. One model process at a time (K14).
# Prerequisites (other queues): results/i0_dirs_4b.{pt,json} (src/i0_directions.py 4b), results/behavior_4b_shihist.csv (exists),
# results/behavior_shitacit_4b.csv (src/behavior_shitacit.py 4b; optional for the signpost: a_dec falls back to p0 alone, bank reproduction is skipped and said so).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"; export PYTHONUNBUFFERED=1
# 0. CPU gates (no model): generator, library self test, behaviour self test, plumbing smokes (tiny random model, scratch dir)
$PY data/gen_shi_xp.py --check
$PY src/i0s_lib.py --selftest
$PY src/i0s_behavior.py --selftest
for s in i0s_signpost i0s_factorial i0s_mech; do $PY src/$s.py --smoke > /dev/null; done
# Guards. need_dirs: the 4B direction file must exist before ANY model step. one_model: no other 4B python process may be running (K14).
die() { echo "I0S QUEUE ABORT: $*" >&2; exit 1; }
need_dirs() { [ -f results/i0_dirs_4b.pt ] || die "results/i0_dirs_4b.pt is missing (run: $PY src/i0_directions.py 4b first)"; }
one_model() {
  local other
  other=$(pgrep -fl 'src/[A-Za-z0-9_]*\.py.* 4b' || true)
  [ -z "$other" ] || die "another 4B python process is running (one model process at a time, K14): $other"
}
step() {  # step LOGFILE cmd... : model step with guards; a failure aborts naming the step and its log
  local log="$1"; shift
  need_dirs; one_model
  echo "[queue] $(date +%H:%M:%S) $* > $log"
  "$@" > "$log" 2>&1 || die "step failed: $* (see $log)"
}
# 1. S0' classes, cue model, critical cue set K (CPU; needs the bank csv)
if [ -f results/behavior_shitacit_4b.csv ]; then
  $PY src/i0s_behavior.py 4b > results/i0s_behavior.log 2>&1 || die "S0' behaviour step failed (see results/i0s_behavior.log)"
else
  echo "[queue] SKIPPED S0' (src/i0s_behavior.py): results/behavior_shitacit_4b.csv is absent; N-P and critical-cue pairs will be 'not run'"
fi
# 2. S1 + S2: base pass + signpost (r all, r msg, a_dec all) on CORE-S.  ~30-40 min.  Stops itself on KS1 (exit 2) or a failed final G0-S (exit 3).
step results/i0s_signpost.log $PY src/i0s_signpost.py 4b
# 3. S3: matched nulls on NULL-S.  Decisive-path version first (region all only, ~26 min); add `msg` only if still open
step results/i0s_nulls_all.log $PY src/i0s_factorial.py 4b --stages nulls --regions all
# 4. S4 competitors + B' (dose on train items) -> kappa;  S5 extras only for what is still open
step results/i0s_comp.log $PY src/i0s_factorial.py 4b --stages comp --regions all,msg
step results/i0s_nulls_msg.log $PY src/i0s_factorial.py 4b --stages nulls --regions msg
step results/i0s_extras.log $PY src/i0s_factorial.py 4b --stages extras
# 5. mechanism: S8 (history behaviour) first, then S7 (knockout), then S6 (patching)
step results/i0s_mech_hist.log $PY src/i0s_mech.py 4b --stages hist
step results/i0s_mech_knock.log $PY src/i0s_mech.py 4b --stages knock
step results/i0s_mech_patch.log $PY src/i0s_mech.py 4b --stages patch
# 6. optional S9 FULL-S (failure is reported, not hidden, and does not stop the queue), then verdict + report
if ! ( need_dirs; one_model; $PY src/i0s_factorial.py 4b --stages fulls > results/i0s_fulls.log 2>&1 ); then
  echo "[queue] WARNING: optional S9 FULL-S failed or was blocked (see results/i0s_fulls.log); continuing to the verdict" >&2
fi
step results/i0s_verdict.log $PY src/i0s_factorial.py 4b --stages verdict
$PY src/i0s_report.py 4b > results/i0s_report.txt || die "report failed"
echo I0S DONE
