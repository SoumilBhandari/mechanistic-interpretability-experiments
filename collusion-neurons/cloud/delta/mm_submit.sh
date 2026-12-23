#!/bin/bash
# The only submitter of the multi-model own-turn jobs (PREREG_MULTIMODEL_OWNTURN.md). Run on the Delta login node:
#   bash mm_submit.sh timing|full <model> [EXPECT_SHA]          (EXPECT_SHA may come from the environment instead)
# Submits one batch job (never waits, never resubmits, never cancels) from the worktree $W/repo_mm, or refuses:
#   - $W/mm_owntest/STOP exists;
#   - the monthly budget guard (scripts/budget_guard.py, $W/budget/guard_state) says STOP or could not compute, or its
#     state is missing, from another month or over 1 h old (fail closed: the Mac loop must be running);
#   - the worktree is not at EXPECT_SHA, or is dirty;
#   - $W/dryrun/job_multimodel_owntest_<EXPECT_SHA>.json (cloud/delta/dryrun_cpu.sh) is missing, not ok, made for
#     another sha or job script, or does not cover the model;
#   - a job of the same name is pending or running, or its output already exists;
#   - an earlier job of the same name ended other than COMPLETED, the planned stop (exit 75) or cancelled unstarted
#     (prereg STOP rule; a line "CLEARED job=<id> <reason>" in submit.log, after the advisor's ruling, lifts it);
#   - charged GPU-h of every mm_* job so far + the full time limit of the pending / running ones + this job's full time
#     limit would pass 14 (fail closed: a failed sacct or squeue also refuses);
#   - full: `multimodel_owntest.py --project` does not exit 0 on the worktree's timing files.
# Charge: billing / 1000 x hours, billing from sacct's AllocTRES as scripts/ledger_sync.py and stream_tick.sh read it,
# never under 500 per GPU (gpuA40x4 batch weight). Requeued attempts are summed (sacct -D).
# Log: $W/mm_owntest/submit.log, one line per submission.
set -uo pipefail

CAP=14
PARTITION=gpuA40x4
ACCOUNT=bkfk-delta-gpu
BILL_PER_GPU=500
SINCE=2026-12-23
# model        GPUs  mem    cpus  timing    full      (time = src/multimodel_owntest.py MODELS; the test asserts it)
TABLE='
gemma4         4     200g   32    00:45:00  03:45:00
mistral24b     3     150g   24    00:45:00  01:45:00
gemma12b       2     100g   16    00:45:00  01:15:00
olmo7b         1     60g    8     00:45:00  01:30:00
'

refuse() { echo "REFUSED: $*"; exit 1; }
usage() { echo "usage: $0 timing|full gemma4|mistral24b|gemma12b|olmo7b [EXPECT_SHA]" >&2; exit 2; }
row() { awk -v m="$1" '$1 == m' <<< "$TABLE"; }
secs() { local h m s; IFS=: read -r h m s <<< "$1"; echo $((10#$h * 3600 + 10#$m * 60 + 10#$s)); }

[ $# -ge 2 ] && [ $# -le 3 ] || usage
MODE=$1 MODEL=$2
EXPECT_SHA=${3:-${EXPECT_SHA:-}}
case $MODE in timing) STAGE=timing ;; full) STAGE=run ;; *) usage ;; esac
read -r _ GPUS MEM CPUS T_TIMING T_FULL <<< "$(row "$MODEL")"
[ -n "${GPUS:-}" ] || usage
LIMIT=$T_TIMING; [ "$MODE" = timing ] || LIMIT=$T_FULL
[[ $EXPECT_SHA =~ ^[0-9a-f]{40}$ ]] || refuse "EXPECT_SHA must be the 40-hex commit (argument 3 or environment)"

SELF_DIR=$(cd "$(dirname "$0")" && pwd) || exit 1
if [ -z "${W:-}" ] || [ -z "${HF_HOME:-}" ]; then source "$SELF_DIR/env.sh"; fi
: "${W:?}" "${HF_HOME:?}"
export W HF_HOME
export REPO=$W/repo_mm/collusion-neurons
STATE=$W/mm_owntest
ME=${USER:-$(id -un)}
OUT=$REPO/results/cloud/multimodel_owntest
NAME=mm_${MODE}_$MODEL

[ ! -e "$STATE/STOP" ] || refuse "$STATE/STOP exists"
GUARD=$W/budget/guard_state
[ -r "$GUARD" ] || refuse "no monthly budget guard state $GUARD: run scripts/budget_guard.py (Mac loop)"
gv() { sed -n "s/^$1=//p" "$GUARD"; }
G_LEVEL=$(gv LEVEL) G_MONTH=$(gv MONTH) G_EPOCH=$(gv EPOCH)
[[ $G_EPOCH =~ ^[0-9]+$ ]] && [ $(($(date +%s) - G_EPOCH)) -le 3600 ] && [ "$G_MONTH" = "$(date +%Y-%m)" ] \
  || refuse "monthly budget guard state is stale (month '$G_MONTH'): is the Mac loop running? $GUARD"
case $G_LEVEL in
  OK|WARN) ;;
  STOP) refuse "monthly budget cap reached ($(gv TOTAL) of $(gv CAP) GPU-h, $GUARD)" ;;
  *) refuse "monthly budget guard could not compute (LEVEL='$G_LEVEL', $GUARD)" ;;
esac
mkdir -p "$STATE" || refuse "cannot make $STATE"
# one submitter at a time: two concurrent calls must not both fit under the cap
mkdir "$STATE/submit.lock" 2>/dev/null || refuse "$STATE/submit.lock exists (another submission; remove it only if none runs)"
trap 'rmdir "$STATE/submit.lock"' EXIT

[ -d "$REPO" ] || refuse "no worktree at $REPO"
cd "$REPO" || refuse "cannot cd to $REPO"
HEAD_SHA=$(git rev-parse HEAD) || refuse "git rev-parse failed"
[ "$HEAD_SHA" = "$EXPECT_SHA" ] || refuse "worktree HEAD $HEAD_SHA != EXPECT_SHA $EXPECT_SHA"
# tracked changes anywhere, plus untracked files in the code and data trees (job outputs under results/ are expected)
DIRTY=$(git status --porcelain --untracked-files=no) || refuse "git status failed"
DIRTY_NEW=$(git status --porcelain -- src data cloud scripts) || refuse "git status failed"
[ -z "$DIRTY$DIRTY_NEW" ] || refuse "worktree is dirty: $DIRTY $DIRTY_NEW"

# ---- the CPU dry run (cloud/delta/dryrun_cpu.sh) passed for this commit, this job script and this model
JOB=cloud/delta/job_multimodel_owntest.slurm
REC=$W/dryrun/job_multimodel_owntest_$EXPECT_SHA.json
[ -f "$REC" ] || refuse "no dry-run record $REC: run cloud/delta/dryrun_cpu.sh on $REPO/$JOB first"
JOB_SHA=$(sha256sum "$JOB" | cut -d' ' -f1) && [ -n "$JOB_SHA" ] || refuse "cannot hash $JOB"
grep -qxF ' "ok": true,' "$REC" || refuse "the dry run did not pass: $REC"
grep -qxF " \"sha\": \"$EXPECT_SHA\"," "$REC" || refuse "the dry-run record is for another sha: $REC"
grep -qxF " \"job_script_sha\": \"$JOB_SHA\"," "$REC" || refuse "the dry-run record is for another $JOB: $REC"
grep -qE "^ \"models\": \"([a-z0-9]+,)*$MODEL(,[a-z0-9]+)*\",\$" "$REC" || refuse "the dry run did not cover $MODEL: $REC"

DONE_FILE=$OUT/timing_$MODEL.json
[ "$MODE" = timing ] || DONE_FILE=$OUT/$MODEL/explore_mm_owntest_$MODEL.csv
[ ! -e "$DONE_FILE" ] || refuse "$DONE_FILE exists: one run only"

# ---- the cap
SACCT=$(sacct -D -X -n -P -u "$ME" -S "$SINCE" -o JobID,JobName,State,ElapsedRaw,TimelimitRaw,AllocTRES,ReqTRES,ExitCode) \
  || refuse "sacct failed: the spend so far is unknown"
QUEUED=$(squeue -h -u "$ME" -o '%i|%j') || refuse "squeue failed"
if awk -F'|' -v n="$NAME" '$2 == n {f = 1} END {exit !f}' <<< "$QUEUED"; then refuse "$NAME is already pending or running"; fi

# table as "model gpus timing_s full_s" for reservations when sacct has no figure yet
LIMITS=$(while read -r m g _ _ a b; do [ -z "$m" ] || echo "$m $g $(secs "$a") $(secs "$b")"; done <<< "$TABLE")
LOG=$STATE/submit.log
[ -f "$LOG" ] || : > "$LOG" || refuse "cannot write $LOG"

# multi-line values go through ENVIRON (BSD awk refuses a newline in -v)
SPENT=$(MM_LIMITS=$LIMITS MM_QUEUED=$QUEUED awk -v per="$BILL_PER_GPU" -v logf="$LOG" '
  function tres(s, key,   n, i, a, kv) {
    n = split(s, a, ",")
    for (i = 1; i <= n; i++) { split(a[i], kv, "="); if (kv[1] == key) return kv[2] }
    return ""
  }
  function num(b,   u) { u = substr(b, length(b)); if (u == "K") return b * 1000; if (u == "M") return b * 1000000; return b + 0 }
  function bill(s,   b, g) { b = num(tres(s, "billing")); g = tres(s, "gres/gpu") * per; return b > g ? b : g }
  function table(name, what,   i, n, a, f, p) {      # what: "g" GPUs, "t" limit in seconds; from mm_<mode>_<model>
    split(name, p, "_")
    n = split(limits, a, "\n")
    for (i = 1; i <= n; i++) {
      split(a[i], f, " ")
      if (f[1] == p[3]) return what == "g" ? f[2] : (p[2] == "timing" ? f[3] : f[4])
    }
    return ""
  }
  function reserve(name, limit_min, req,   s, b, g) {
    s = limit_min ~ /^[0-9]+$/ ? limit_min * 60 : 0
    if (table(name, "t") + 0 > s) s = table(name, "t") + 0
    b = bill(req); g = table(name, "g") * per; if (g > b) b = g
    if (s == 0 || b == 0) { bad = 1; return 0 }
    return b * s
  }
  BEGIN { FS = "|"; limits = ENVIRON["MM_LIMITS"]; queued = ENVIRON["MM_QUEUED"] }
  NF >= 7 && $2 ~ /^mm_/ {
    seen[$1] = 1
    split($3, st, " ")
    if (st[1] ~ /^(PENDING|RUNNING|COMPLETING|CONFIGURING|REQUEUED|RESIZING|SUSPENDED)/) {
      r = reserve($2, $5, $6 != "" ? $6 : $7)
      if (bill($6) * $4 > r) r = bill($6) * $4
      if (!($1 in open) || r > open[$1]) open[$1] = r
    } else used += bill($6 != "" ? $6 : $7) * $4
  }
  END {
    n = split(queued, q, "\n")                       # queued but not yet in sacct
    for (i = 1; i <= n; i++) {
      split(q[i], f, "|")
      if (f[2] ~ /^mm_/ && !(f[1] in seen)) { open[f[1]] = reserve(f[2], "", ""); seen[f[1]] = 1 }
    }
    while ((getline line < logf) > 0) {              # submitted, in neither: its logged reservation
      id = ""; res = ""
      m = split(line, w, " ")
      for (i = 1; i <= m; i++) {
        if (w[i] ~ /^job=/) id = substr(w[i], 5)
        if (w[i] ~ /^reservation_gpuh=/) res = substr(w[i], 18)
      }
      if (id != "" && !(id in seen)) { open[id] = res * 3600000; seen[id] = 1 }
    }
    for (k in open) held += open[k]
    if (bad) exit 3
    printf "%.4f %.4f\n", used / 3600000, held / 3600000
  }' <<< "$SACCT") || refuse "an mm_ job has no readable GPU count or time limit: the spend is unknown"
read -r USED HELD <<< "$SPENT"
THIS=$(awk -v g="$GPUS" -v s="$(secs "$LIMIT")" -v per="$BILL_PER_GPU" 'BEGIN {printf "%.4f", g * per * s / 3600000}')
TOTAL=$(awk -v a="$USED" -v b="$HELD" -v c="$THIS" 'BEGIN {printf "%.4f", a + b + c}')
echo "charged so far $USED + pending/running reservations $HELD + this job $THIS = $TOTAL GPU-h (cap $CAP)"
# the prereg's STOP rule: an earlier job of this name that ended other than COMPLETED, the planned stop (FAILED, exit
# 75:0) or cancelled before it started stops the model. Resubmitting needs the advisor's ruling, logged in $LOG as a line
# "CLEARED job=<id> <reason>".
PRIOR=$(awk -F'|' -v n="$NAME" -v logf="$LOG" '
  BEGIN { while ((getline line < logf) > 0) if (line ~ /^CLEARED job=[0-9]+/) { split(line, w, /[ =]/); ok[w[3]] = 1 } }
  NF >= 7 && $2 == n && !($1 in ok) {
    split($3, st, " "); s = st[1]
    if (s ~ /^(PENDING|RUNNING|COMPLETING|CONFIGURING|REQUEUED|RESIZING|SUSPENDED|COMPLETED)$/) next
    if (s == "FAILED" && $8 == "75:0") next
    if (s == "CANCELLED" && $4 + 0 == 0) next
    printf "job %s %s exit %s; ", $1, s, $8
  }' <<< "$SACCT")
[ -z "$PRIOR" ] || refuse "an earlier $NAME ended badly (${PRIOR%; }): the prereg STOP rule stops this model; resubmit only after the advisor's ruling, logged in $LOG as CLEARED job=<id> <reason>"
awk -v t="$TOTAL" -v c="$CAP" 'BEGIN {exit !(t <= c + 1e-9)}' || refuse "$TOTAL GPU-h would pass the cap of $CAP"

if [ "$MODE" = full ]; then
  set +u
  if command -v module >/dev/null 2>&1; then module reset >/dev/null 2>&1; module load pytorch-conda >/dev/null 2>&1; fi
  [ ! -f "$W/venv_c/bin/activate" ] || source "$W/venv_c/bin/activate"
  set -u
  PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 python3 -B src/multimodel_owntest.py --project \
    || refuse "--project did not pass (above): no full run"
fi

mkdir -p results/cloud || refuse "cannot make results/cloud"
# the caller's own SLURM_* must not reach the job through --export=ALL
for v in $(compgen -e | grep -E '^(SLURM|SBATCH|SRUN)_'); do [ "$v" = SLURM_CONF ] || unset "$v"; done
JID=$(sbatch --parsable --partition="$PARTITION" --account="$ACCOUNT" --gpus-per-node="$GPUS" --mem="$MEM" \
  --cpus-per-task="$CPUS" --time="$LIMIT" --job-name="$NAME" --chdir="$REPO" --output="results/cloud/%x-%j.out" \
  --export="ALL,MODEL=$MODEL,STAGE=$STAGE,GPUS=$GPUS,EXPECT_SHA=$EXPECT_SHA,REPO=$REPO" \
  cloud/delta/job_multimodel_owntest.slurm)
rc=$?
JID=${JID%%;*}
[ "$rc" -eq 0 ] && [[ $JID =~ ^[0-9]+$ ]] \
  || refuse "sbatch gave no job id (exit $rc): check sacct --name=$NAME before trying again"
echo "$(date '+%FT%T') job=$JID model=$MODEL mode=$MODE reservation_gpuh=$THIS total_gpuh=$TOTAL sha=$EXPECT_SHA" >> "$LOG" \
  || echo "WARNING: job $JID submitted but not logged in $LOG"
echo "SUBMITTED $NAME job=$JID reservation $THIS GPU-h, cumulative $TOTAL of $CAP"
