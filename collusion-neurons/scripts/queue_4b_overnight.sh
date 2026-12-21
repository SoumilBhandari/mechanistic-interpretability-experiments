#!/usr/bin/env bash
# Overnight 4B queue (advisor plan, 2026-12-21). Shi line first; one 4B job at a time.
# Replaces queue_4b_iter6.sh (labels_suffix, moved to the end). Every step logs to results/<name>.log;
# progress goes to results/overnight_master.log. Gated steps stop only their own branch.
#   FAST=1  -> shitacit on 80 items instead of 160 (saves ~40 min)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"; export PYTHONUNBUFFERED=1
M=results/overnight_master.log
say(){ echo "$(date '+%F %T') $*" | tee -a "$M"; }
busy(){ pgrep -f "src/.*\.py .*4b" >/dev/null || pgrep -f "queue_4b_iter[45]\.sh" >/dev/null; }
wait_idle(){ while busy; do sleep 30; done; }
run(){ local name=$1; shift; wait_idle; say "START $name: $*"; if "$@" > "results/$name.log" 2>&1; then say "OK    $name"; return 0; else say "FAIL  $name (see results/$name.log)"; return 1; fi; }

say "=== overnight queue start (waiting for iter4/iter5 to finish) ==="
wait_idle

# 1. Shi with history, all 8 paraphrases (fills tacit p2/3/4/7 and explicit 5-8)
[ -f results/behavior_4b_shihist_p4.csv ] || cp results/behavior_4b_shihist.csv results/behavior_4b_shihist_p4.csv
run shihist8 env ENV=shihist $PY src/behavior.py 4b 8 && \
  $PY src/analyze_behavior.py 4b_shihist > results/analysis_behavior_4b_shihist8.txt 2>&1

# 2. Cue decomposition of the 89%-vs-0% tacit effect
if [ "${FAST:-0}" = 1 ]; then run shitacit env ENV=shitacit $PY src/behavior_shitacit.py 4b --items 80
else run shitacit env ENV=shitacit $PY src/behavior_shitacit.py 4b; fi

# 3. Refusal / harmfulness / brake directions (gate for every r-based test)
run i0_selftest env HF_HUB_OFFLINE=1 $PY src/i0_lib.py --selftest
run i0_dirs_smoke $PY src/i0_directions.py 4b --smoke && rm -f results/*_smoke*
DIRS_OK=0
if run i0_dirs $PY src/i0_directions.py 4b; then
  if $PY -c "import json,sys;j=json.load(open('results/i0_dirs_4b.json'));ok=j.get('E0',{}).get('pass') and not j.get('kl_filter_relaxed',True) and j.get('positive_control',{}).get('pass');sys.exit(0 if ok else 1)"; then
    DIRS_OK=1; say "GATE  r valid (E0, KL, positive control pass)"
  else say "GATE  r INVALID: Shi 2x2 brake verdicts and review signpost skipped (see results/i0_dirs_4b.json)"; fi
fi

# 4. Headline Shi 2x2 (pre-registration DESIGN_I0 §3f + §3.10.1 must already be in RESULTS.md)
if [ "$DIRS_OK" = 1 ]; then wait_idle; say "START i0s_queue"; bash scripts/queue_4b_i0s.sh >> "$M" 2>&1 && say "OK    i0s_queue" || say "FAIL  i0s_queue"; fi

# 5. I1 reciprocity gate (Prisoner's Dilemma behaviour)
run ipd_smoke $PY src/ipd_behavior.py --smoke && rm -f results/*_smoke*
run ipd_full $PY src/ipd_behavior.py --resume && run ipd_analyze $PY src/ipd_analyze.py

# 6. Review-env brake signpost (secondary)
[ "$DIRS_OK" = 1 ] && run i0_signpost $PY src/i0_signpost.py 4b --rows mini --n-rand 20

# 7. Low-prior screen, only if time remains (P(pass) ~0.05)
run labels_suffix env ENV=review $PY src/causal.py 4b --no-rank --label-ivs poleoff,poleamp@3 \
  --label-concepts reciprocity,deal,collusion --per-item 3 --draws 4 --region suffix --tag labels_suffix

say "=== overnight queue done ==="
