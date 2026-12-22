#!/bin/bash
# FALLBACK (b) driver: runs the P1 fp32 primary read as serial 1 h chunks on gpuA40x4-interactive (job_p1_fp32_chunk.slurm).
# Soumil approved the switch to chunks in main chat (2026-12-22), WITHOUT an automatic resubmit loop. CANCEL THE BATCH JOBS
# FIRST (scancel 25560859 25560860), so the work never runs twice; this script refuses to start while either is queued.
# ONE_SHOT=1 (default): submit exactly ONE chunk for the first unfinished model, log it (PLANNED or DONE) and exit 0;
# main re-runs the same command by hand for each chunk, and reports every chunk.
# ONE_SHOT=0: the automatic loop (resubmit after each planned --max-minutes stop). NOT APPROVED: it needs Soumil's
# separate yes, because it is a standing exception to "report every exit 75".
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
M=none

say() { echo "$*"; echo "$*" >> "$LOG"; }
report() { say "REPORT model=$M time=$(date '+%FT%T') $*"; exit 1; }

mkdir "$LOCKDIR" 2>/dev/null || { echo "REPORT another driver holds $LOCKDIR (if none is running, rmdir it)"; exit 1; }
trap 'rmdir "$LOCKDIR"' EXIT

[ -f "$CHUNK" ] || report "no $CHUNK"
HEAD_SHA=$(git rev-parse HEAD) || report "git rev-parse failed"
[ "$HEAD_SHA" = "$EXPECT_SHA" ] || report "HEAD $HEAD_SHA != EXPECT_SHA $EXPECT_SHA"

# Refuse while the batch jobs, or any other cn-p1-* job, are in the queue. Fails closed if squeue fails.
Q=$(squeue -h -u "$ME" -o '%i %j %T') || report "squeue failed: cannot check the batch jobs"
HIT=$(printf '%s\n' "$Q" | awk '$1 ~ /^(25560859|25560860)(_|$)/ || $2 ~ /^cn-p1-/')
[ -z "$HIT" ] || report "batch or P1 job still queued/running (cancel first): $(echo $HIT)"
say "START time=$(date '+%FT%T') sha=$EXPECT_SHA one_shot=$ONE_SHOT chunk_script_sha256=$(sha256sum "$CHUNK" | cut -d' ' -f1) driver_sha256=$(sha256sum "$HERE/$(basename "$0")" | cut -d' ' -f1)"

for M in ${MODELS:-8b 4b}; do
  case "$M" in
    8b) BATCH=25560859; CAP=7 ;;
    4b) BATCH=25560860; CAP=5 ;;
    *) report "unknown model" ;;
  esac
  OUT=results/behavior_p1audit_${M}_fp32.csv
  LAST=$(awk -v m="model=$M" '$2 == m {k = $1} END {print k}' "$LOG")
  case "$LAST" in
    ""|PLANNED|CLEARED|DONE) ;;
    *) echo "REPORT model=$M last log entry is $LAST (unresolved): report, then append 'CLEARED model=$M <reason>' once approved"; exit 1 ;;
  esac

  # The batch job must be CANCELLED (its run time counts toward the 8 h) or COMPLETED (nothing to do).
  B=$(sacct -X -n -P -j "$BATCH" -o State,ElapsedRaw) || report "sacct failed for batch job $BATCH"
  BSTATE=${B%%|*}; BEL=${B##*|}
  case "$BSTATE" in
    CANCELLED*) [[ $BEL =~ ^[0-9]+$ ]] || report "batch job $BATCH elapsed unreadable: $B" ;;
    COMPLETED) echo "model $M: batch job $BATCH completed, nothing to do"; continue ;;
    *) report "batch job $BATCH state '$BSTATE' is neither CANCELLED nor COMPLETED" ;;
  esac
  if [ -e "$OUT" ]; then
    [ "$LAST" = DONE ] || report "$OUT already exists: one run only"
    echo "model $M: already done"; continue
  fi

  while :; do
    N=$(grep -c "^SUBMIT model=$M " "$LOG")
    [ "$N" -lt "$CAP" ] || report "chunk cap $CAP reached, not finished"
    USED=$(awk -v m="model=$M" -v s="$BEL" '$2 == m { for (i = 3; i <= NF; i++) if ($i ~ /^elapsed_s=/) { split($i, a, "="); s += a[2] } } END {print s + 0}' "$LOG")
    [ $((USED + CHUNK_S)) -le "$CAP_TOTAL_S" ] || report "total ${USED}s + one chunk would pass ${CAP_TOTAL_S}s"
    N=$((N + 1))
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

    # 158160 = N_VERDICT + N_PROBE (src/prompts_p1_audit.py:30), the same for 8B and 4B: the grid does not depend on the model.
    if [ "$RC" -eq 0 ] && [ "$STATE" = COMPLETED ] && [ "$CODE" = 0:0 ] && [ -e "$OUT" ] && grep -qx 'rows 158160' "$OUTF"; then
      say "DONE model=$M $INFO"
    elif [ "$RC" -eq 75 ] && [ "$STATE" = FAILED ] && [ "$CODE" = 75:0 ] && grep -Eq "$PLANNED_RE" "$OUTF"; then
      say "PLANNED model=$M $INFO"
    else
      report "$INFO (not done and not a planned stop: read $OUTF; no retry)"
    fi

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
say "FINISHED time=$(date '+%FT%T') models=${MODELS:-8b 4b}"
