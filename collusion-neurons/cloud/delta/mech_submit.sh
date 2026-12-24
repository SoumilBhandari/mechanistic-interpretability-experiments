#!/bin/bash
# The only submitter of mechanism stage A (DESIGN_MECH_RUNGUP.md, MECH_STAGEA_SPEC.md). Run on the Delta login node:
#   bash mech_submit.sh [EXPECT_SHA]                            (EXPECT_SHA may come from the environment instead)
# Submits one batch job (never waits, never resubmits, never cancels) from the worktree $W/repo_mech, or refuses:
#   - $W/mech/STOP exists;
#   - the monthly budget guard ($W/budget/guard_state, written by scripts/budget_guard.py) is missing, from another
#     month or over 1 h old, is not LEVEL=OK (the guard holds the other jobs from WARN on, and its STOP files do not
#     cover this one), or its TOTAL plus this job's reservation passes its CAP (fail closed);
#   - the worktree is not at EXPECT_SHA, or is dirty;
#   - $W/dryrun/job_mech_stageA_<EXPECT_SHA>.json (cloud/delta/dryrun_cpu.sh) is missing, not ok, made for another sha
#     or job script, or does not cover both models;
#   - a mech_ job is pending or running, the finished Llama result exists, or the job wrote STOP_PROJECTION.json;
#   - an earlier mech_ job ended other than COMPLETED, the planned stop (exit 75) or cancelled unstarted (exit 3 = cost
#     gate, 6 = no Llama site included); a line "CLEARED job=<id> <reason>" in submit.log lifts it;
#   - an earlier planned stop ran another sha (a resume needs the same code; CLEARED lifts it);
#   - less than 30 min of wall time is left under the cap of 4.3 charged GPU-h (fail closed: a failed sacct or squeue
#     also refuses). The job's --time is what is left, at most 8 h, so all attempts together cannot pass the cap.
# Charge: billing / 1000 x hours, billing from sacct's AllocTRES as scripts/ledger_sync.py reads it, never under 500
# per GPU (gpuA40x4 batch weight). Requeued attempts are summed (sacct -D).
# Log: $W/mech/submit.log, one line per submission.
set -uo pipefail

CAP=4.3
PARTITION=gpuA40x4
ACCOUNT=bkfk-delta-gpu
BILL_PER_GPU=500
SINCE=2026-12-23
NAME=mech_stageA
MAX_LIMIT_MIN=480
MIN_LIMIT_MIN=30
JOB=cloud/delta/job_mech_stageA.slurm

refuse() { echo "REFUSED: $*"; exit 1; }
[ $# -le 1 ] || { echo "usage: $0 [EXPECT_SHA]" >&2; exit 2; }
EXPECT_SHA=${1:-${EXPECT_SHA:-}}
[[ $EXPECT_SHA =~ ^[0-9a-f]{40}$ ]] || refuse "EXPECT_SHA must be the 40-hex commit (argument or environment)"

SELF_DIR=$(cd "$(dirname "$0")" && pwd) || exit 1
if [ -z "${W:-}" ] || [ -z "${HF_HOME:-}" ]; then source "$SELF_DIR/env.sh"; fi
: "${W:?}" "${HF_HOME:?}"
export W HF_HOME
export REPO=$W/repo_mech/collusion-neurons
STATE=$W/mech
OUT=$REPO/results/cloud/mech_stageA
ME=${USER:-$(id -un)}

[ ! -e "$STATE/STOP" ] || refuse "$STATE/STOP exists"
mkdir -p "$STATE" || refuse "cannot make $STATE"
# one submitter at a time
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
# ---- the CPU dry run (cloud/delta/dryrun_cpu.sh) passed for this commit, this job script and both models
REC=$W/dryrun/job_mech_stageA_$EXPECT_SHA.json
[ -f "$REC" ] || refuse "no dry-run record $REC: run cloud/delta/dryrun_cpu.sh on $REPO/$JOB first"
JOB_SHA=$(sha256sum "$JOB" | cut -d' ' -f1) && [ -n "$JOB_SHA" ] || refuse "cannot hash $JOB"
grep -qxF ' "ok": true,' "$REC" || refuse "the dry run did not pass: $REC"
grep -qxF " \"sha\": \"$EXPECT_SHA\"," "$REC" || refuse "the dry-run record is for another sha: $REC"
grep -qxF " \"job_script_sha\": \"$JOB_SHA\"," "$REC" || refuse "the dry-run record is for another $JOB: $REC"
grep -qxF ' "models": "qwen,llama",' "$REC" || refuse "the dry run did not cover both models: $REC"

DONE_FILE=$OUT/explore_mech_stageA_llama.json
[ ! -e "$DONE_FILE" ] || refuse "$DONE_FILE exists: one run only"
[ ! -e "$OUT/STOP_PROJECTION.json" ] || refuse "$OUT/STOP_PROJECTION.json exists: the cost gate stopped the run"

# ---- the cap
SACCT=$(sacct -D -X -n -P -u "$ME" -S "$SINCE" -o JobID,JobName,State,ElapsedRaw,TimelimitRaw,AllocTRES,ReqTRES,ExitCode) \
  || refuse "sacct failed: the spend so far is unknown"
QUEUED=$(squeue -h -u "$ME" -o '%i|%j') || refuse "squeue failed"
if awk -F'|' '$2 ~ /^mech_/ {f = 1} END {exit !f}' <<< "$QUEUED"; then refuse "a mech_ job is already pending or running"; fi
LOG=$STATE/submit.log
[ -f "$LOG" ] || : > "$LOG" || refuse "cannot write $LOG"

# charged so far: finished or running mech_ jobs from sacct; a logged job that sacct does not know yet counts in full
USED=$(awk -v per="$BILL_PER_GPU" -v logf="$LOG" '
  function tres(s, key,   n, i, a, kv) {
    n = split(s, a, ",")
    for (i = 1; i <= n; i++) { split(a[i], kv, "="); if (kv[1] == key) return kv[2] }
    return ""
  }
  function num(b,   u) { u = substr(b, length(b)); if (u == "K") return b * 1000; if (u == "M") return b * 1000000; return b + 0 }
  function bill(s,   b, g) { b = num(tres(s, "billing")); g = tres(s, "gres/gpu") * per; return b > g ? b : g }
  BEGIN { FS = "|" }
  NF >= 7 && $2 ~ /^mech_/ {
    seen[$1] = 1
    b = bill($6 != "" ? $6 : $7)
    if (b == 0 && $4 + 0 > 0) bad = 1
    used += b * $4
  }
  END {
    while ((getline line < logf) > 0) {
      if (line ~ /^CLEARED/) continue
      id = ""; res = ""
      m = split(line, w, " ")
      for (i = 1; i <= m; i++) {
        if (w[i] ~ /^job=/) id = substr(w[i], 5)
        if (w[i] ~ /^reservation_gpuh=/) res = substr(w[i], 18)
      }
      if (id != "" && !(id in seen)) { used += res * 3600000; seen[id] = 1 }
    }
    if (bad) exit 3
    printf "%.4f\n", used / 3600000
  }' <<< "$SACCT") || refuse "a mech_ job has no readable GPU count: the spend is unknown"

PRIOR=$(awk -F'|' -v logf="$LOG" '
  BEGIN { while ((getline line < logf) > 0) if (line ~ /^CLEARED job=[0-9]+/) { split(line, w, /[ =]/); ok[w[3]] = 1 } }
  NF >= 7 && $2 ~ /^mech_/ && !($1 in ok) {
    split($3, st, " "); s = st[1]
    if (s ~ /^(PENDING|RUNNING|COMPLETING|CONFIGURING|REQUEUED|RESIZING|SUSPENDED|COMPLETED)$/) next
    if (s == "FAILED" && $8 == "75:0") next
    if (s == "CANCELLED" && $4 + 0 == 0) next
    printf "job %s %s exit %s; ", $1, s, $8
  }' <<< "$SACCT")
[ -z "$PRIOR" ] || refuse "an earlier mech_ job ended badly (${PRIOR%; }): resubmit only after the advisor's ruling, logged in $LOG as CLEARED job=<id> <reason>"

# a planned stop resumes the same sha
OTHER=$(awk -F'|' -v logf="$LOG" -v want="$EXPECT_SHA" '
  BEGIN {
    while ((getline line < logf) > 0) {
      if (line ~ /^CLEARED job=[0-9]+/) { split(line, w, /[ =]/); ok[w[3]] = 1; continue }
      id = ""; n = split(line, w, " ")
      for (i = 1; i <= n; i++) { if (w[i] ~ /^job=/) id = substr(w[i], 5); if (w[i] ~ /^sha=/) sha[id] = substr(w[i], 5) }
    }
  }
  NF >= 7 && $2 ~ /^mech_/ && $8 == "75:0" && ($1 in sha) && !($1 in ok) && sha[$1] != want { printf "job %s ran %s; ", $1, sha[$1] }
  ' <<< "$SACCT")
[ -z "$OTHER" ] || refuse "a planned stop resumes the same sha, not $EXPECT_SHA (${OTHER%; }); a CLEARED line lifts it"

# wall minutes left under the cap (charged GPU-h per wall hour = BILL_PER_GPU / 1000)
LIMIT_MIN=$(awk -v c="$CAP" -v u="$USED" -v per="$BILL_PER_GPU" -v max="$MAX_LIMIT_MIN" \
  'BEGIN {m = int((c - u) * 1000 / per * 60 + 1e-6); if (m > max) m = max; if (m < 0) m = 0; print m}')
echo "charged so far $USED GPU-h (cap $CAP); this job may run $LIMIT_MIN min"
[ "$LIMIT_MIN" -ge "$MIN_LIMIT_MIN" ] || refuse "only $LIMIT_MIN min left under the cap of $CAP GPU-h"
LIMIT=$(printf '%02d:%02d:00' $((LIMIT_MIN / 60)) $((LIMIT_MIN % 60)))
THIS=$(awk -v m="$LIMIT_MIN" -v per="$BILL_PER_GPU" 'BEGIN {printf "%.4f", m * per / 60000}')

# ---- the monthly budget guard (read only; fail closed)
GUARD=$W/budget/guard_state
[ -r "$GUARD" ] || refuse "no monthly budget guard state $GUARD: run scripts/budget_guard.py (Mac loop)"
gv() { sed -n "s/^$1=//p" "$GUARD"; }
G_LEVEL=$(gv LEVEL) G_MONTH=$(gv MONTH) G_EPOCH=$(gv EPOCH) G_TOTAL=$(gv TOTAL) G_CAP=$(gv CAP)
[[ $G_EPOCH =~ ^[0-9]+$ ]] && [ $(($(date +%s) - G_EPOCH)) -le 3600 ] && [ "$G_MONTH" = "$(date +%Y-%m)" ] \
  || refuse "monthly budget guard state is stale (month '$G_MONTH'): is the Mac loop running? $GUARD"
[ "$G_LEVEL" = OK ] || refuse "monthly budget guard LEVEL='$G_LEVEL' is not OK ($G_TOTAL of $G_CAP GPU-h, $GUARD)"
[[ $G_TOTAL =~ ^[0-9]+([.][0-9]+)?$ && $G_CAP =~ ^[0-9]+([.][0-9]+)?$ ]] \
  || refuse "monthly budget guard has no readable TOTAL / CAP ($GUARD)"
awk -v t="$G_TOTAL" -v j="$THIS" -v c="$G_CAP" 'BEGIN {exit !(t + j <= c)}' \
  || refuse "monthly total $G_TOTAL + this job $THIS would pass the guard's cap $G_CAP"

mkdir -p results/cloud || refuse "cannot make results/cloud"
# the caller's own SLURM_* must not reach the job through --export=ALL
for v in $(compgen -e | grep -E '^(SLURM|SBATCH|SRUN)_'); do [ "$v" = SLURM_CONF ] || unset "$v"; done
JID=$(sbatch --parsable --partition="$PARTITION" --account="$ACCOUNT" --gpus-per-node=1 --mem=60g \
  --cpus-per-task=8 --time="$LIMIT" --job-name="$NAME" --chdir="$REPO" --output="results/cloud/%x-%j.out" \
  --export="ALL,EXPECT_SHA=$EXPECT_SHA,MECH_SPENT_GPUH=$USED,REPO=$REPO" \
  "$JOB")
rc=$?
JID=${JID%%;*}
[ "$rc" -eq 0 ] && [[ $JID =~ ^[0-9]+$ ]] \
  || refuse "sbatch gave no job id (exit $rc): check sacct --name=$NAME before trying again"
echo "$(date '+%FT%T') job=$JID reservation_gpuh=$THIS spent_gpuh=$USED sha=$EXPECT_SHA" >> "$LOG" \
  || echo "WARNING: job $JID submitted but not logged in $LOG"
echo "SUBMITTED $NAME job=$JID reservation $THIS GPU-h, spent before $USED of $CAP"
