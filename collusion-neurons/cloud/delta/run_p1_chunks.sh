#!/bin/bash
# FALLBACK (b) driver: runs the P1 fp32 primary read as serial 1 h chunks on gpuA40x4-interactive (job_p1_fp32_chunk.slurm).
# Soumil approved the switch to chunks in main chat (2026-12-22), WITHOUT an automatic resubmit loop. CANCEL THE BATCH JOBS
# FIRST (scancel 25560859 25560860), so the work never runs twice; this script refuses to start while either is queued.
# ONE_SHOT=1 (default): submit exactly ONE chunk for the first unfinished model, log it (PLANNED or DONE) and exit 0;
# main re-runs the same command by hand for each chunk, and reports every chunk.
# ONE_SHOT=0: the automatic loop (resubmit after each planned --max-minutes stop). NOT APPROVED: it needs Soumil's
# separate yes, because it is a standing exception to "report every exit 75".
#
# TICK=1: the CONTROLLER (DESIGN_DELTA_LOOP.md). One non-blocking, idempotent step: resolve the last chunk from sacct and its
# .out file (same conditions as the loop), then submit the next one with sbatch WITHOUT --wait. Run every 5 min from the Mac
# (scripts/p1_chunk_tick_mac.sh --tick) or by hand. scrontab is DISABLED on Delta (ScronParameters unset; QR 2026-12-22),
# so p1_controller.sh / p1_scrontab.txt cannot be installed. TICK=1 overrides ONE_SHOT.
# Exit 0 = nothing to do by hand (waiting, submitted or FINISHED); exit 1 = REPORT.
# Settings that are Delta facts not yet checked live in controller.env next to this script (see p1_controller.env):
# INTERACTIVE_MAX_GPUS >= 2 makes ONE job (job_p1_fp32_chunk2g.slurm, cn-p1-2g) run the unfinished models side by side;
# otherwise models run serially with the unchanged job_p1_fp32_chunk.slurm.
# State: the append-only log below is what every decision reads. $W/state/p1_loop.json is a snapshot of it, rewritten
# atomically at the end of every tick, for reading only.
# Extra log lines in TICK mode: "PREP model=.." before sbatch (so a kill between sbatch and the SUBMIT line is recovered),
# "SUBMIT .. job=<id>" after it, "NOSUBMIT model=.." if sbatch turned out not to have submitted anything.
#
# Run on the LOGIN node, inside Soumil's own ssh session, under tmux or nohup:
#   source cloud/delta/env.sh
#   EXPECT_SHA=<full sha> nohup bash cloud/delta/run_p1_chunks.sh >> results/cloud/p1_chunks.out 2>&1 &
# MODELS="4b" restricts the run (default "8b 4b").
# The chunk script is taken from this script's own directory. The job asserts HEAD = EXPECT_SHA and a clean src/data/cloud,
# so either both files are committed in EXPECT_SHA, or (to keep the original EXPECT_SHA) both are copied OUTSIDE $REPO.
#
# Stops with a REPORT line on: a failed gate, any exit other than 0 or a planned 75, the chunk cap (8B 7, 4B 5), or the
# 8 h per-model total (batch job + chunks). After an approved fix, append "CLEARED model=<m> <reason>" to the log to
# continue; earlier chunks still count (if the driver died mid-chunk, add elapsed_s=<sacct ElapsedRaw> to that line).
# Do not delete the log: it holds the chunk count.
set -uo pipefail
: "${EXPECT_SHA:?EXPECT_SHA=<full commit sha>}"
: "${ACCT:?source cloud/delta/env.sh}" "${W:?}" "${REPO:?}" "${HF_HOME:?}"
HERE=$(cd "$(dirname "$0")" && pwd) || exit 1
CHUNK=$HERE/job_p1_fp32_chunk.slurm
cd "$REPO" || exit 1
LOG=results/cloud/p1_chunks.log
LOCKDIR=results/cloud/p1_chunks.lock
ME=$(id -un)
PLANNED_RE='^stopped at --max-minutes after block [0-9]+/[0-9]+ of group [0-9]+/[0-9]+; run the same command to resume$'
CAP_TOTAL_S=28800
CHUNK_S=3600
ONE_SHOT=${ONE_SHOT:-1}
[[ $ONE_SHOT =~ ^[01]$ ]] || { echo "REPORT ONE_SHOT must be 0 or 1, got '$ONE_SHOT'"; exit 1; }
TICK=${TICK:-0}
[[ $TICK =~ ^[01]$ ]] || { echo "REPORT TICK must be 0 or 1, got '$TICK'"; exit 1; }
# TICK mode runs as a child with its output in a file. Writing straight to a dropped ssh session is not safe: bash keeps the
# unwritten text in its buffer and flushes it into the next $(...), e.g. into the job id read from sbatch.
if [ "$TICK" = 1 ] && [ "${CN_TICK_CHILD:-}" != 1 ]; then
  trap '' HUP PIPE                      # inherited by the child
  buf=$(mktemp) || { echo "REPORT mktemp failed"; exit 1; }
  CN_TICK_CHILD=1 TICK=1 bash "$0" > "$buf" 2>&1; rc=$?
  cat "$buf"; rm -f "$buf"
  exit "$rc"
fi
unset CN_TICK_CHILD
MODELS=${MODELS:-8b 4b}
SINCE=${SINCE:-2026-12-22}             # sacct -S for finding a chunk whose job id was not logged
PARTITION=gpuA40x4-interactive         # as in job_p1_fp32_chunk.slurm
M=none
HOST=$(hostname)
CHUNK2=$HERE/job_p1_fp32_chunk2g.slurm
if [ -f "$HERE/controller.env" ]; then . "$HERE/controller.env" || exit 1; fi
INTERACTIVE_MAX_GPUS=${INTERACTIVE_MAX_GPUS:-1}   # TODO(main): scontrol show partition / sacctmgr show qos, gpuA40x4-interactive
SAVE_MARGIN_S=${SAVE_MARGIN_S:-240}                # kept free of the hour beyond chunk 1's measured overhead (2g job only)
STATE_DIR=${STATE_DIR:-$W/state}
MYSJOB=${SLURM_JOB_ID:-}
[[ $INTERACTIVE_MAX_GPUS =~ ^[1-9]$ ]] || { echo "REPORT INTERACTIVE_MAX_GPUS must be 1-9, got '$INTERACTIVE_MAX_GPUS'"; exit 1; }

# log first: a dropped ssh session must not lose the line
say() { local rc=0; echo "$*" >> "$LOG" || rc=1; echo "$*"; return $rc; }
report() { say "REPORT model=$M time=$(date '+%FT%T') $*"; exit 1; }
wait_tick() { echo "WAIT model=$M $*"; exit 0; }

# $W/state/p1_loop.json: read-only snapshot of the log
write_state() {
  local m f=$STATE_DIR/p1_loop.json t sep="" line res resume
  mkdir -p "$STATE_DIR" 2>/dev/null || return 0
  t=$f.tmp.$$
  {
    printf '{"updated": "%s", "expect_sha": "%s", "models": {' "$(date '+%FT%T')" "$EXPECT_SHA"
    for m in $MODELS; do
      line=$(awk -v m="model=$m" '$2 == m {k = $0} END {print k}' "$LOG" 2>/dev/null)
      res=$(awk -v m="model=$m" '$2 == m && ($1 == "PLANNED" || $1 == "DONE" || $1 == "REPORT") && / exit=/ {k = $0} END {print k}' "$LOG" 2>/dev/null)
      resume=""
      [[ $res =~ \ out=([^ ]+) ]] && resume=$(grep -E "$PLANNED_RE" "${BASH_REMATCH[1]}" 2>/dev/null | tail -1)
      printf '%s"%s": {"chunks": %s, "chunk_elapsed_s": %s, "last_entry": "%s", "job": "%s", "last_exit": "%s", "resume_line": "%s"}' \
        "$sep" "$m" "$(awk -v m="model=$m" '$1 == "SUBMIT" && $2 == m {n++} END {print n + 0}' "$LOG" 2>/dev/null || echo 0)" \
        "$(awk -v m="model=$m" '$2 == m { for (i = 3; i <= NF; i++) if ($i ~ /^elapsed_s=/) { split($i, a, "="); s += a[2] } } END {print s + 0}' "$LOG" 2>/dev/null)" \
        "${line%% *}" "$(sed -n 's/.* job=\([0-9]*\).*/\1/p' <<< "$line")" "$(sed -n 's/.* exit=\([0-9:]*\).*/\1/p' <<< "$res")" "$resume"
      sep=", "
    done
    printf '}}\n'
  } > "$t" && mv "$t" "$f"
}

on_exit() {
  [ "$TICK" = 0 ] || write_state
  rm -f "$LOCKDIR/owner"; rmdir "$LOCKDIR"
}
take_lock() {
  mkdir "$LOCKDIR" 2>/dev/null || return 1
  trap on_exit EXIT
  echo "$$ $HOST $MYSJOB" > "$LOCKDIR/owner"
}

# TICK only: the lock is held. Break it only if (a) its owner ran on THIS host and that pid is gone, or (b) it was taken by
# an earlier run of this same Slurm job (a scrontab entry keeps its job id and its runs do not overlap, but they land on
# any node). Else exit 0.
tick_lock() {
  local o opid ohost ojob dead stale=""
  o=$(cat "$LOCKDIR/owner" 2>/dev/null)
  read -r opid ohost ojob <<< "$o"
  if [[ $opid =~ ^[0-9]+$ ]]; then
    if [ "$ohost" = "$HOST" ] && ! kill -0 "$opid" 2>/dev/null; then stale="dead pid $opid on $HOST"
    elif [ -n "$MYSJOB" ] && [ "$ojob" = "$MYSJOB" ]; then stale="an earlier run of job $ojob"; fi
  fi
  if [ -n "$stale" ]; then
    # rename first, then re-read: never delete a lock another tick has just taken
    dead=$LOCKDIR.dead.$$
    mv "$LOCKDIR" "$dead" 2>/dev/null || exit 0
    if [ "$(cat "$dead/owner" 2>/dev/null)" != "$o" ]; then mv "$dead" "$LOCKDIR"; exit 0; fi
    rm -f "$dead/owner"; rmdir "$dead"
    take_lock || exit 0
    echo "NOTE broke the lock of $stale"
    return 0
  fi
  # quiet, unless the lock is old: any other owner (or a lock with no owner file) is never broken here
  if [ -n "$(find "$LOCKDIR" -maxdepth 0 -mmin +30 2>/dev/null)" ]; then
    echo "NOTE $LOCKDIR is over 30 min old (owner '${o:-none}', this host $HOST): a ONE_SHOT driver holds it for its whole chunk; if no driver is running (ps on every login node), remove it by hand"
  fi
  exit 0
}

if [ "$TICK" = 1 ]; then
  # the controller's own SLURM_* must not reach the chunk through --export=ALL (srun there would read them)
  for v in $(compgen -e | grep -E '^(SLURM|SBATCH|SRUN)_'); do [ "$v" = SLURM_CONF ] || unset "$v"; done
  take_lock || tick_lock
else
  take_lock || { echo "REPORT another driver holds $LOCKDIR (owner '$(cat "$LOCKDIR/owner" 2>/dev/null)'; if none is running, rm -r it)"; exit 1; }
fi

[ -f "$CHUNK" ] || report "no $CHUNK"
HEAD_SHA=$(git rev-parse HEAD) || report "git rev-parse failed"
[ "$HEAD_SHA" = "$EXPECT_SHA" ] || report "HEAD $HEAD_SHA != EXPECT_SHA $EXPECT_SHA"

start_line() {
  say "START time=$(date '+%FT%T') sha=$EXPECT_SHA one_shot=$ONE_SHOT tick=$TICK chunk_script_sha256=$(sha256sum "$CHUNK" | cut -d' ' -f1) driver_sha256=$(sha256sum "$HERE/$(basename "$0")" | cut -d' ' -f1)"
}
model_params() {
  case "$M" in
    8b) BATCH=25560859; CAP=7 ;;
    4b) BATCH=25560860; CAP=5 ;;
    *) report "unknown model" ;;
  esac
  OUT=results/behavior_p1audit_${M}_fp32.csv
  LAST=$(awk -v m="model=$M" '$2 == m {k = $1} END {print k}' "$LOG" 2>/dev/null)
}
used_s() {
  awk -v m="model=$M" -v s="$BEL" '$2 == m { for (i = 3; i <= NF; i++) if ($i ~ /^elapsed_s=/) { split($i, a, "="); s += a[2] } } END {print s + 0}' "$LOG"
}
check_caps() {   # sets N (the chunk about to be submitted) and USED
  N=$(grep -c "^SUBMIT model=$M " "$LOG")
  [ "$N" -lt "$CAP" ] || report "chunk cap $CAP reached, not finished"
  USED=$(used_s)
  [ $((USED + CHUNK_S)) -le "$CAP_TOTAL_S" ] || report "total ${USED}s + one chunk would pass ${CAP_TOTAL_S}s"
  N=$((N + 1))
}
# $1 = sbatch --wait exit code, or NA in TICK mode. Uses STATE CODE OUT OUTF; prints DONE, PLANNED or REPORT.
# 158160 = N_VERDICT + N_PROBE (src/prompts_p1_audit.py:30), the same for 8B and 4B: the grid does not depend on the model.
classify() {
  if [[ $1 =~ ^(0|NA)$ ]] && [ "$STATE" = COMPLETED ] && [ "$CODE" = 0:0 ] && [ -e "$OUT" ] && grep -qx 'rows 158160' "$OUTF"; then
    echo DONE
  elif [[ $1 =~ ^(75|NA)$ ]] && [ "$STATE" = FAILED ] && [ "$CODE" = 75:0 ] && grep -Eq "$PLANNED_RE" "$OUTF"; then
    echo PLANNED
  else
    echo REPORT
  fi
}
# The batch job must be CANCELLED (its run time counts toward the 8 h) or COMPLETED (nothing to do). Sets BSTATE BEL.
batch_state() {
  local b
  if ! b=$(sacct -X -n -P -j "$BATCH" -o State,ElapsedRaw); then
    [ "$TICK" = 0 ] || wait_tick "sacct failed for batch job $BATCH, retry next tick"
    report "sacct failed for batch job $BATCH"
  fi
  BSTATE=${b%%|*}; BEL=${b##*|}
  case "$BSTATE" in
    CANCELLED*) [[ $BEL =~ ^[0-9]+$ ]] || report "batch job $BATCH elapsed unreadable: $b" ;;
    COMPLETED) ;;
    *) report "batch job $BATCH state '$BSTATE' is neither CANCELLED nor COMPLETED" ;;
  esac
}

# The last entry of model $M is SUBMIT or PREP (no result line yet): write the result line from sacct and the .out file.
# A REPORT result is written but does not exit here, so that both models of a 2-GPU job get their line.
resolve_chunk() {
  local line ln a jid="" t n floor cands kind jname extra="" mrc v
  ln=$(awk -v m="model=$M" '$2 == m {k = NR} END {print k}' "$LOG")
  line=$(sed -n "${ln}p" "$LOG")
  [[ $line =~ \ job=([0-9]+) ]] && jid=${BASH_REMATCH[1]}
  [[ $line =~ \ kind=2g ]] && kind=2g || kind=1g
  [ $kind = 2g ] && jname=cn-p1-2g || jname=cn-p1-$M
  [[ $line =~ \ maxmin=([0-9a-z]+) ]] && extra=" kind=2g maxmin=${BASH_REMATCH[1]}"
  n=$(grep -c "^SUBMIT model=$M " "$LOG")
  if [ -z "$jid" ]; then     # a SUBMIT from the blocking driver (no job id), or a PREP cut off before its SUBMIT line
    if [ "$LAST" = PREP ]; then
      [[ $line =~ \ t=([0-9]+) ]] && t=${BASH_REMATCH[1]} || t=0
      [ $(($(date +%s) - t)) -ge 120 ] || wait_tick "submission less than 120 s old"
    fi
    a=$(sacct -n -X -P --name="$jname" -S "$SINCE" -o JobID,State,ElapsedRaw,ExitCode) || wait_tick "sacct failed, retry next tick"
    # newer than the batch jobs (same job name) and than every job id logged BEFORE this line (so the two models of a
    # 2-GPU job both find it); take the latest
    floor=$( { echo 25560860; sed -n "1,${ln}p" "$LOG" | grep -o ' job=[0-9]*' | cut -d= -f2; } | sort -n | tail -1)
    cands=$(printf '%s\n' "$a" | awk -F'|' -v f="$floor" '$1 ~ /^[0-9]+$/ && $1 + 0 > f + 0 {print $1}' | sort -n)
    jid=$(printf '%s\n' "$cands" | tail -1)
    if [ -z "$jid" ]; then
      [ "$LAST" = PREP ] || report "the SUBMIT line has no job id and sacct shows no $jname job since $SINCE"
      say "NOSUBMIT model=$M time=$(date '+%FT%T') no job in sacct after PREP"
      LAST=NOSUBMIT; return 0
    fi
    [ "$(printf '%s\n' "$cands" | grep -c .)" = 1 ] || echo "NOTE model=$M several unlogged jobs ($(echo $cands)): taking $jid, check the others"
    if [ "$LAST" = PREP ]; then
      [ $kind = 1g ] || extra=" kind=2g maxmin=unknown"
      n=$((n + 1)); say "SUBMIT model=$M n=$n job=$jid time=$(date '+%FT%T') recovered_from=PREP$extra"
    fi
  fi
  a=$(sacct -X -n -P -j "$jid" -o State,ElapsedRaw,ExitCode) || wait_tick "job=$jid sacct failed, retry next tick"
  IFS='|' read -r STATE EL CODE <<< "$a"
  case "$STATE" in ""|PENDING|RUNNING|COMPLETING|CONFIGURING|REQUEUED|RESIZING|SUSPENDED) wait_tick "job=$jid sacct not final ('$STATE')" ;; esac
  [ $kind = 2g ] && OUTF=results/cloud/cn-p1-2g-$jid.$M.out || OUTF=results/cloud/cn-p1-$M-$jid.out
  [[ $EL =~ ^[0-9]+$ ]] || report "job=$jid: sacct gave no elapsed time ('$STATE')"
  INFO="n=$n job=$jid state=${STATE// /_} exit=$CODE sbatch_exit=NA elapsed_s=$EL out=$OUTF$extra"
  if [ $kind = 2g ]; then
    # per model: the job's "model_exit <rc>" line in this model's own output. A planned stop also needs the whole job to
    # have ended 75:0; a finished model (rc 0, CSV, row count) stays finished whatever the other one did.
    mrc=$(sed -n 's/^model_exit //p' "$OUTF" 2>/dev/null | tail -1)
    v=REPORT
    case "$STATE $CODE" in
      "COMPLETED 0:0"|"FAILED 75:0"|"FAILED 1:0")
        if [ "$mrc" = 0 ] && [ -e "$OUT" ] && grep -qx 'rows 158160' "$OUTF"; then v=DONE
        elif [ "$mrc" = 75 ] && [ "$STATE $CODE" = "FAILED 75:0" ] && grep -Eq "$PLANNED_RE" "$OUTF"; then v=PLANNED; fi ;;
    esac
    LAST=$v
  else
    LAST=$(classify NA)
  fi
  if [ "$LAST" = REPORT ]; then
    say "REPORT model=$M time=$(date '+%FT%T') $INFO (not done and not a planned stop: read $OUTF; no retry)"
  else
    say "$LAST model=$M $INFO"
  fi
}

# --max-minutes of model $1 in the 2g job, from its first planned 1-GPU chunk (those run at 50), else from 8B's (the slower
# load), else 50. The runner's timer already includes the model load, so what has to fit beside it is elapsed - 50 min (job
# setup, last block, checkpoint save) plus SAVE_MARGIN_S.
maxmin() {
  local e v over
  e=$(awk -v own="model=$1" '$1 == "PLANNED" && !/ maxmin=/ { for (i = 3; i <= NF; i++) if ($i ~ /^elapsed_s=/) { split($i, a, "="); v[$2] = v[$2] ? v[$2] : a[2] } }
           END { print v[own] ? v[own] : v["model=8b"] }' "$LOG")
  [[ $e =~ ^[0-9]+$ ]] || { echo 50; return; }
  over=$((e - 3000)); [ "$over" -ge 0 ] || over=0
  v=$(((CHUNK_S - over - SAVE_MARGIN_S) / 60))
  [ "$v" -le 54 ] || v=54
  [ "$v" -ge 45 ] || v=45
  echo "$v"
}

tick() {
  local q hit jobs errf rc err jid m active="" run="" bad="" done_now="" ng list mm i
  : >> "$LOG" || { echo "REPORT cannot write $LOG"; exit 1; }     # the counts below need the file to exist
  for c in sbatch squeue sacct sha256sum; do command -v "$c" >/dev/null || report "$c not found on PATH"; done
  q=$(squeue -h -u "$ME" -o '%i %j %T') || wait_tick "squeue failed, retry next tick"
  hit=$(printf '%s\n' "$q" | awk '$1 ~ /^(25560859|25560860)(_|$)/')
  [ -z "$hit" ] || report "batch job still queued/running (cancel first): $(echo $hit)"

  for M in $MODELS; do
    model_params
    [ "$LAST" != DONE ] || continue
    case "$LAST" in
      REPORT) awk -v m="model=$M" '$2 == m {k = $0} END {print k}' "$LOG"
              echo "REPORT model=$M unresolved: report, then append 'CLEARED model=$M <reason>' once approved"; bad=1; continue ;;
      ""|PLANNED|CLEARED|NOSUBMIT|SUBMIT|PREP) ;;
      *) echo "REPORT model=$M last log entry is $LAST (unknown)"; bad=1; continue ;;
    esac
    batch_state
    [ "$BSTATE" != COMPLETED ] || { echo "model $M: batch job $BATCH completed, nothing to do"; continue; }
    active="$active $M"
  done
  [ -z "$bad" ] || exit 1        # anything unexpected stops the whole chain
  if [ -z "$active" ]; then
    M=all
    if grep -q "^FINISHED .*models=$MODELS\$" "$LOG" 2>/dev/null; then echo "FINISHED already logged, models=$MODELS"
    else say "FINISHED time=$(date '+%FT%T') models=$MODELS"; fi
    exit 0
  fi

  M=${active# }; M=${M%% *}
  jobs=$(printf '%s\n' "$q" | awk '$2 ~ /^cn-p1-(8b|4b|2g)$/')     # not the controller's own job
  [ -z "$jobs" ] || wait_tick "in the queue: $(echo $jobs)"

  for M in $active; do
    model_params
    case "$LAST" in SUBMIT|PREP) resolve_chunk ;; esac
    case "$LAST" in
      DONE) done_now=1 ;;
      REPORT) bad=1 ;;
      *) run="$run $M" ;;
    esac
  done
  [ -z "$bad" ] || exit 1
  [ -n "$run" ] || exit 0
  run=${run# }
  if [ "$INTERACTIVE_MAX_GPUS" -lt 2 ]; then
    [ -z "$done_now" ] || exit 0      # serial: next model on the next tick
    run=${run%% *}
  fi

  M=${run%% *}
  # the interactive QOS takes one job per user: wait while any other job of this user is on the partition
  jobs=$(squeue -h -u "$ME" -p "$PARTITION" -o '%i %j %T') || wait_tick "squeue failed, retry next tick"
  [ -z "$jobs" ] || wait_tick "interactive slot taken: $(echo $jobs)"

  # caps, per model
  ng=0; list=""
  local ns=() us=() ms=() mmf=()
  for M in $run; do
    model_params
    [ ! -e "$OUT" ] || report "$OUT already exists: one run only"
    batch_state
    check_caps
    ms[ng]=$M; ns[ng]=$N; us[ng]=$USED; ng=$((ng + 1)); list="$list${list:++}$M"
  done
  [ "$ng" -le "$INTERACTIVE_MAX_GPUS" ] || [ "$INTERACTIVE_MAX_GPUS" -lt 2 ] || report "$ng models, $INTERACTIVE_MAX_GPUS GPUs"
  M=${ms[0]}
  local script=$CHUNK kind="" name=cn-p1-$M res=() exports="MODEL=$M"
  if [ "$INTERACTIVE_MAX_GPUS" -ge 2 ]; then
    [ -f "$CHUNK2" ] || report "no $CHUNK2"
    script=$CHUNK2; kind=" kind=2g"; name=cn-p1-2g; exports="P1_MODELS=$list"
    for ((i = 0; i < ng; i++)); do
      mm=$(maxmin "${ms[i]}"); mmf[i]=" maxmin=$mm"
      exports="$exports,MAXMIN_$(tr a-z A-Z <<< "${ms[i]}")=$mm"
    done
    res=(--gpus-per-node="$ng" --cpus-per-task=$((8 * ng)) --mem="$((80 * ng))g")
  fi

  CHUNK=$script start_line
  for ((i = 0; i < ng; i++)); do
    say "PREP model=${ms[i]} n=${ns[i]} time=$(date '+%FT%T') t=$(date +%s) used_s=${us[i]}$kind" || { echo "REPORT cannot write $LOG: not submitting"; exit 1; }
  done
  errf=$LOCKDIR.sbatch.err
  jid=$(sbatch --parsable --account="$ACCT" --job-name="$name" --dependency=singleton ${res[@]+"${res[@]}"} \
        --export=ALL,"$exports",EXPECT_SHA="$EXPECT_SHA" "$script" 2>"$errf")
  rc=$?
  err=$(head -c 300 "$errf" | tr '\n' ' '); rm -f "$errf"
  jid=${jid%%;*}
  if [ "$rc" -ne 0 ] || ! [[ $jid =~ ^[0-9]+$ ]]; then
    case "$err" in
      *MaxSubmitJob*) for m in "${ms[@]}"; do say "NOSUBMIT model=$m time=$(date '+%FT%T') QOS submit limit: $err"; done; exit 0 ;;
    esac
    report "sbatch gave no job id (exit $rc): $err"
  fi
  for ((i = 0; i < ng; i++)); do
    say "SUBMIT model=${ms[i]} n=${ns[i]} job=$jid time=$(date '+%FT%T') used_s=${us[i]}$kind${mmf[i]:-}"
  done
  exit 0
}
[ "$TICK" = 0 ] || tick

# Refuse while the batch jobs, or any other cn-p1-* job, are in the queue. Fails closed if squeue fails.
Q=$(squeue -h -u "$ME" -o '%i %j %T') || report "squeue failed: cannot check the batch jobs"
HIT=$(printf '%s\n' "$Q" | awk '$1 ~ /^(25560859|25560860)(_|$)/ || $2 ~ /^cn-p1-/')
[ -z "$HIT" ] || report "batch or P1 job still queued/running (cancel first): $(echo $HIT)"
start_line

for M in $MODELS; do
  model_params
  case "$LAST" in
    ""|PLANNED|CLEARED|NOSUBMIT|DONE) ;;
    *) echo "REPORT model=$M last log entry is $LAST (unresolved): report, then append 'CLEARED model=$M <reason>' once approved"; exit 1 ;;
  esac

  batch_state
  [ "$BSTATE" != COMPLETED ] || { echo "model $M: batch job $BATCH completed, nothing to do"; continue; }
  if [ -e "$OUT" ]; then
    [ "$LAST" = DONE ] || report "$OUT already exists: one run only"
    echo "model $M: already done"; continue
  fi

  while :; do
    check_caps
    say "SUBMIT model=$M n=$N time=$(date '+%FT%T') used_s=$USED"

    JID=$(sbatch --parsable --wait --account="$ACCT" --job-name="cn-p1-$M" --dependency=singleton \
          --export=ALL,MODEL="$M",EXPECT_SHA="$EXPECT_SHA" "$CHUNK")
    RC=$?
    JID=${JID%%;*}
    [[ $JID =~ ^[0-9]+$ ]] || report "sbatch gave no job id (exit $RC)"
    OUTF=results/cloud/cn-p1-$M-$JID.out

    STATE=""; EL=""; CODE=""
    for _ in $(seq 1 30); do
      A=$(sacct -X -n -P -j "$JID" -o State,ElapsedRaw,ExitCode) || A=""
      IFS='|' read -r STATE EL CODE <<< "$A"
      case "$STATE" in ""|PENDING|RUNNING|COMPLETING) sleep 10 ;; *) break ;; esac
    done
    [[ $EL =~ ^[0-9]+$ ]] || report "job=$JID sbatch_exit=$RC: sacct gave no elapsed time ('$STATE')"
    INFO="n=$N job=$JID state=${STATE// /_} exit=$CODE sbatch_exit=$RC elapsed_s=$EL out=$OUTF"

    RESULT=$(classify "$RC")
    [ "$RESULT" != REPORT ] || report "$INFO (not done and not a planned stop: read $OUTF; no retry)"
    say "$RESULT model=$M $INFO"

    # the interactive QOS takes one job per user (gpua40x4intqos MaxJobsPU=1, MaxSubmitPU=1): wait for it to leave the queue
    for _ in $(seq 1 30); do
      Q=$(squeue -h -u "$ME" -o '%i') || break
      printf '%s\n' "$Q" | grep -qx "$JID" || break
      sleep 10
    done
    if [ "$ONE_SHOT" = 1 ]; then
      # not a model entry ($2 is time=), so the next run's last-entry check still sees this chunk's PLANNED or DONE
      say "EXIT time=$(date '+%FT%T') one_shot after model=$M n=$N: report this chunk, then re-run the same command"
      exit 0
    fi
    # ONE_SHOT=0 only (needs Soumil's separate yes): loop to the next chunk, or to the next model after DONE
    grep -q "^DONE model=$M " "$LOG" && break
  done
done
M=all
say "FINISHED time=$(date '+%FT%T') models=$MODELS"
