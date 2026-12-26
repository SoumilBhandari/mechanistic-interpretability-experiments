#!/bin/bash
# The only submitter of the Amendment 1 job (PREREG_B8_CONFIRM_QWEN.md, src/confirm_qwen_ext.py). Run on the Delta
# login node:
#   bash cq_ext_submit.sh [EXPECT_SHA]                          (EXPECT_SHA may come from the environment instead)
# Submits one batch job (never waits, never resubmits, never cancels) from the worktree $W/repo_cq, or refuses:
#   - $W/cq/STOP exists;
#   - the worktree is not at EXPECT_SHA, or is dirty;
#   - EXPECT_SHA is not the old job's commit plus new files only;
#   - the PREREG in that commit is still a draft, or its wording sha is unfilled;
#   - the blind-read record of the +3 sentence is not committed, or the frozen rung record in the worktree is not the
#     pinned one (the runner checks both again, in full);
#   - a cq_ job is pending or running, or the finished score file exists;
#   - an earlier cq_ job ended other than COMPLETED, the planned stop (exit 75) or cancelled unstarted (exit 3 = projection/cap,
#     4 = edge pick, 5 = repeat included); a line "CLEARED job=<id> <reason>" in submit.log lifts it. The gate stop of
#     job 25615723 (exit 4) is one of these;
#   - an earlier planned stop ran another sha (PREREG: resume the same sha; CLEARED lifts it);
#   - less than 30 min of wall time is left under the cap of 4.0 charged GPU-h (fail closed: a failed sacct or squeue
#     also refuses). The job's --time is what is left, at most 8 h, so all attempts together cannot pass the cap.
# Charge: billing / 1000 x hours, billing from sacct's AllocTRES as scripts/ledger_sync.py reads it, never under 500
# per GPU (gpuA40x4 batch weight). Requeued attempts are summed (sacct -D).
# Log: $W/cq/submit.log, one line per submission.
set -uo pipefail

CAP=4.0
PARTITION=gpuA40x4
ACCOUNT=bkfk-delta-gpu
BILL_PER_GPU=500
SINCE=2026-12-23
NAME=cq_confirm
MAX_LIMIT_MIN=480
MIN_LIMIT_MIN=30
PREREG=PREREG_B8_CONFIRM_QWEN.md
BASE_SHA=c4317c818626473c01087625ca793b11d3885659          # job 25615723
RECORD=results/cloud/confirm_qwen/rung_frozen.json
RECORD_SHA=26d18945df280b01e57af920f22d494f5171e73b535d51e069b4a63f6d1a5af4
BLIND=results/bank_v5_rung_read/score_v3.json

refuse() { echo "REFUSED: $*"; exit 1; }
[ $# -le 1 ] || { echo "usage: $0 [EXPECT_SHA]" >&2; exit 2; }
EXPECT_SHA=${1:-${EXPECT_SHA:-}}
[[ $EXPECT_SHA =~ ^[0-9a-f]{40}$ ]] || refuse "EXPECT_SHA must be the 40-hex commit (argument or environment)"

SELF_DIR=$(cd "$(dirname "$0")" && pwd) || exit 1
if [ -z "${W:-}" ] || [ -z "${HF_HOME:-}" ]; then source "$SELF_DIR/env.sh"; fi
: "${W:?}" "${HF_HOME:?}"
export W HF_HOME
export REPO=$W/repo_cq/collusion-neurons
STATE=$W/cq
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
CHANGED=$(git diff --name-status --no-renames "$BASE_SHA" HEAD) || refuse "git diff against $BASE_SHA failed"
NOT_NEW=$(awk '$1 != "A"' <<< "$CHANGED")
[ -z "$NOT_NEW" ] || refuse "EXPECT_SHA is not $BASE_SHA plus new files only: $NOT_NEW"
git ls-files --error-unmatch "$BLIND" > /dev/null 2>&1 || refuse "$BLIND is not committed: no cleared blind read"
[ -f "$RECORD" ] || refuse "no frozen rung record at $RECORD"
GOT=$(sha256sum "$RECORD") || refuse "sha256sum failed"
[ "${GOT%% *}" = "$RECORD_SHA" ] || refuse "$RECORD differs from the committed record"
[ -f "$PREREG" ] || refuse "$PREREG is not in the worktree"
if grep -qE 'DRAFT|not frozen|\[filled at freeze\]' "$PREREG"; then
  refuse "$PREREG is not frozen (draft marker or unfilled wording sha): no CONFIRM item is scored before the freeze"
fi
DONE_FILE=$REPO/results/cloud/confirm_qwen/confirm_qwen_scores.csv
[ ! -e "$DONE_FILE" ] || refuse "$DONE_FILE exists: one run only"

# ---- the cap
SACCT=$(sacct -D -X -n -P -u "$ME" -S "$SINCE" -o JobID,JobName,State,ElapsedRaw,TimelimitRaw,AllocTRES,ReqTRES,ExitCode) \
  || refuse "sacct failed: the spend so far is unknown"
QUEUED=$(squeue -h -u "$ME" -o '%i|%j') || refuse "squeue failed"
if awk -F'|' '$2 ~ /^cq_/ {f = 1} END {exit !f}' <<< "$QUEUED"; then refuse "a cq_ job is already pending or running"; fi
LOG=$STATE/submit.log
[ -f "$LOG" ] || : > "$LOG" || refuse "cannot write $LOG"

# charged so far: finished or running cq_ jobs from sacct; a logged job that sacct does not know yet counts in full
USED=$(awk -v per="$BILL_PER_GPU" -v logf="$LOG" '
  function tres(s, key,   n, i, a, kv) {
    n = split(s, a, ",")
    for (i = 1; i <= n; i++) { split(a[i], kv, "="); if (kv[1] == key) return kv[2] }
    return ""
  }
  function num(b,   u) { u = substr(b, length(b)); if (u == "K") return b * 1000; if (u == "M") return b * 1000000; return b + 0 }
  function bill(s,   b, g) { b = num(tres(s, "billing")); g = tres(s, "gres/gpu") * per; return b > g ? b : g }
  BEGIN { FS = "|" }
  NF >= 7 && $2 ~ /^cq_/ {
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
  }' <<< "$SACCT") || refuse "a cq_ job has no readable GPU count: the spend is unknown"

PRIOR=$(awk -F'|' -v logf="$LOG" '
  BEGIN { while ((getline line < logf) > 0) if (line ~ /^CLEARED job=[0-9]+/) { split(line, w, /[ =]/); ok[w[3]] = 1 } }
  NF >= 7 && $2 ~ /^cq_/ && !($1 in ok) {
    split($3, st, " "); s = st[1]
    if (s ~ /^(PENDING|RUNNING|COMPLETING|CONFIGURING|REQUEUED|RESIZING|SUSPENDED|COMPLETED)$/) next
    if (s == "FAILED" && $8 == "75:0") next
    if (s == "CANCELLED" && $4 + 0 == 0) next
    printf "job %s %s exit %s; ", $1, s, $8
  }' <<< "$SACCT")
[ -z "$PRIOR" ] || refuse "an earlier cq_ job ended badly (${PRIOR%; }): resubmit only after the advisor's ruling, logged in $LOG as CLEARED job=<id> <reason>"

# PREREG: a planned stop resumes the same sha
OTHER=$(awk -F'|' -v logf="$LOG" -v want="$EXPECT_SHA" '
  BEGIN {
    while ((getline line < logf) > 0) {
      if (line ~ /^CLEARED job=[0-9]+/) { split(line, w, /[ =]/); ok[w[3]] = 1; continue }
      id = ""; n = split(line, w, " ")
      for (i = 1; i <= n; i++) { if (w[i] ~ /^job=/) id = substr(w[i], 5); if (w[i] ~ /^sha=/) sha[id] = substr(w[i], 5) }
    }
  }
  NF >= 7 && $2 ~ /^cq_/ && $8 == "75:0" && ($1 in sha) && !($1 in ok) && sha[$1] != want { printf "job %s ran %s; ", $1, sha[$1] }
  ' <<< "$SACCT")
[ -z "$OTHER" ] || refuse "a planned stop resumes the same sha, not $EXPECT_SHA (${OTHER%; }); a CLEARED line lifts it"

# wall minutes left under the cap (charged GPU-h per wall hour = BILL_PER_GPU / 1000)
LIMIT_MIN=$(awk -v c="$CAP" -v u="$USED" -v per="$BILL_PER_GPU" -v max="$MAX_LIMIT_MIN" \
  'BEGIN {m = int((c - u) * 1000 / per * 60 + 1e-6); if (m > max) m = max; if (m < 0) m = 0; print m}')
echo "charged so far $USED GPU-h (cap $CAP); this job may run $LIMIT_MIN min"
[ "$LIMIT_MIN" -ge "$MIN_LIMIT_MIN" ] || refuse "only $LIMIT_MIN min left under the cap of $CAP GPU-h"
LIMIT=$(printf '%02d:%02d:00' $((LIMIT_MIN / 60)) $((LIMIT_MIN % 60)))
THIS=$(awk -v m="$LIMIT_MIN" -v per="$BILL_PER_GPU" 'BEGIN {printf "%.4f", m * per / 60000}')

mkdir -p results/cloud || refuse "cannot make results/cloud"
# the caller's own SLURM_* must not reach the job through --export=ALL
for v in $(compgen -e | grep -E '^(SLURM|SBATCH|SRUN)_'); do [ "$v" = SLURM_CONF ] || unset "$v"; done
JID=$(sbatch --parsable --partition="$PARTITION" --account="$ACCOUNT" --gpus-per-node=1 --mem=60g \
  --cpus-per-task=8 --time="$LIMIT" --job-name="$NAME" --chdir="$REPO" --output="results/cloud/%x-%j.out" \
  --export="ALL,EXPECT_SHA=$EXPECT_SHA,CQ_SPENT_GPUH=$USED,REPO=$REPO" \
  cloud/delta/job_confirm_qwen_ext.slurm)
rc=$?
JID=${JID%%;*}
[ "$rc" -eq 0 ] && [[ $JID =~ ^[0-9]+$ ]] \
  || refuse "sbatch gave no job id (exit $rc): check sacct --name=$NAME before trying again"
echo "$(date '+%FT%T') job=$JID reservation_gpuh=$THIS spent_gpuh=$USED sha=$EXPECT_SHA" >> "$LOG" \
  || echo "WARNING: job $JID submitted but not logged in $LOG"
echo "SUBMITTED $NAME job=$JID reservation $THIS GPU-h, spent before $USED of $CAP"
