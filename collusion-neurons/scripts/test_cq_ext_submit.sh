#!/bin/bash
# Stub test of cloud/delta/cq_ext_submit.sh: fake sbatch / squeue / sacct / git in a temp dir; nothing leaves this machine
# and no model runs. Run: bash scripts/test_cq_ext_submit.sh
set -u
R=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/cqsub.XXXXXX") || exit 1
T=$(cd "$T" && pwd -P)
trap 'rm -rf "$T"' EXIT
SUB=$R/cloud/delta/cq_ext_submit.sh
JOB=$R/cloud/delta/job_confirm_qwen_ext.slurm
SHA=0123456789012345678901234567890123456789
PASS=0; FAIL=0; NAME=""; OUT=""; RC=0
mkdir -p "$T/bin"
cat > "$T/bin/git" <<'S'
#!/bin/bash
[ -z "${GIT_FAIL:-}" ] || exit 1
case "$1 $*" in
  rev-parse*) echo "${FAKE_HEAD:?}" ;;
  diff*) [ -z "${DIFF_FAIL:-}" ] || exit 1
         [ "$*" = "diff --name-status --no-renames c4317c818626473c01087625ca793b11d3885659 HEAD" ] || exit 1
         printf '%b' "${CHANGED:-A\tsrc/confirm_qwen_ext.py\n}" ;;
  ls-files*) [ -z "${UNTRACKED_BLIND:-}" ] || exit 1
             [ "$*" = "ls-files --error-unmatch results/bank_v5_rung_read/score_v3.json" ] || exit 1 ;;
  *untracked-files=no*) printf '%s' "${DIRTY_TRACKED:-}" ;;
  *) printf '%s' "${DIRTY_NEW:-}" ;;
esac
S
cat > "$T/bin/sacct" <<'S'
#!/bin/bash
[ -z "${SACCT_FAIL:-}" ] || exit 1
cat "$X/sacct"
S
cat > "$T/bin/squeue" <<'S'
#!/bin/bash
[ -z "${SQUEUE_FAIL:-}" ] || exit 1
cat "$X/squeue"
S
cat > "$T/bin/sbatch" <<'S'
#!/bin/bash
echo "$*" >> "$X/sbatch_args"
[ -z "${FAKE_SB_FAIL:-}" ] || exit 1
echo $((900 + $(wc -l < "$X/sbatch_args")))
S
chmod +x "$T"/bin/*

new() {
  NAME=$1; X=$T/x; rm -rf "$X"; D=$X/w/repo_cq/collusion-neurons; mkdir -p "$D" "$X/w/cq"
  echo "# frozen prereg" > "$D/PREREG_B8_CONFIRM_QWEN.md"
  : > "$X/sacct"; : > "$X/squeue"; : > "$X/sbatch_args"
  mkdir -p "$D/results/cloud/confirm_qwen"; cp "$R/results/cloud/confirm_qwen/rung_frozen.json" "$D/results/cloud/confirm_qwen/"
}
run() {   # [VAR=val ...] -- cq_submit args
  local e=(); while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  OUT=$(env X="$X" W="$X/w" HF_HOME="$X/hf" FAKE_HEAD="$SHA" PATH="$T/bin:$PATH" ${e[@]+"${e[@]}"} /bin/bash "$SUB" "$@" 2>&1); RC=$?
}
ok() { PASS=$((PASS + 1)); }
bad() { FAIL=$((FAIL + 1)); echo "FAIL [$NAME] $1"; echo "--- rc=$RC"; echo "$OUT"; }
rc() { [ "$RC" = "$1" ] && ok || bad "rc $RC != $1"; }
out() { grep -Eq -- "$1" <<< "$OUT" && ok || bad "output lacks /$1/"; }
subs() { local n; n=$(wc -l < "$X/sbatch_args" | tr -d ' '); [ "$n" = "$1" ] && ok || bad "sbatch calls $n != $1"; }
args() { grep -Eq -- "$1" "$X/sbatch_args" && ok || bad "sbatch lacks /$1/: $(cat "$X/sbatch_args")"; }
log() { grep -Eq -- "$1" "$X/w/cq/submit.log" 2>/dev/null && ok || bad "submit.log lacks /$1/"; }
# JobID|JobName|State|ElapsedRaw|TimelimitRaw|AllocTRES|ReqTRES|ExitCode
job() { printf '%s|%s|%s|%s|%s|%s|%s|%s\n' "$@" >> "$X/sacct"; }
tres() { echo "billing=$1,cpu=8,gres/gpu=1,mem=60G,node=1"; }

new pass_first
run -- $SHA; rc 0; subs 1; out 'SUBMITTED cq_confirm job=901 reservation 4.0000 GPU-h, spent before 0.0000 of 4.0'
args '--partition=gpuA40x4 --account=bkfk-delta-gpu --gpus-per-node=1 --mem=60g --cpus-per-task=8 --time=08:00:00 --job-name=cq_confirm'
args "EXPECT_SHA=$SHA,CQ_SPENT_GPUH=0.0000,REPO=$X/w/repo_cq/collusion-neurons cloud/delta/job_confirm_qwen_ext.slurm"
log 'job=901 reservation_gpuh=4.0000 spent_gpuh=0.0000'
[ ! -e "$X/w/cq/submit.lock" ] && ok || bad "lock left"

new resume_after_planned_stop
job 1 cq_confirm FAILED 7200 120 "$(tres 500)" x 75:0                 # 1.0 GPU-h
run EXPECT_SHA=$SHA --; rc 0; args '--time=06:00:00'; args 'CQ_SPENT_GPUH=1.0000'; out 'reservation 3.0000'

OLD=1111111111111111111111111111111111111111
new resume_with_another_sha
job 1 cq_confirm FAILED 7200 120 "$(tres 500)" x 75:0
echo "2026-12-23T00:00:00 job=1 reservation_gpuh=4.0000 spent_gpuh=0.0000 sha=$OLD" > "$X/w/cq/submit.log"
run -- $SHA; rc 1; subs 0; out 'resumes the same sha'
echo "CLEARED job=1 advisor ruling" >> "$X/w/cq/submit.log"
run -- $SHA; rc 0; subs 1
new resume_with_the_same_sha
job 1 cq_confirm FAILED 7200 120 "$(tres 500)" x 75:0
echo "2026-12-23T00:00:00 job=1 reservation_gpuh=4.0000 spent_gpuh=0.0000 sha=$SHA" > "$X/w/cq/submit.log"
run -- $SHA; rc 0; subs 1; args '--time=06:00:00'

new billing_field_wins
job 1 cq_confirm FAILED 7200 120 "$(tres 1000)" x 75:0                # 2.0 GPU-h
run -- $SHA; rc 0; args '--time=04:00:00'

new nearly_spent
job 1 cq_confirm FAILED 27360 480 "$(tres 500)" x 75:0                # 3.8 GPU-h: 24 min left
run -- $SHA; rc 1; subs 0; out 'only 24 min left'

new logged_but_unknown_to_sacct
echo "2026-12-23T00:00:00 job=55 reservation_gpuh=4.0000 spent_gpuh=0.0000 sha=$SHA" > "$X/w/cq/submit.log"
run -- $SHA; rc 1; subs 0; out 'only 0 min left'

for s in "FAILED 3:0" "FAILED 4:0" "FAILED 5:0" "FAILED 1:0" "TIMEOUT 0:0" "CANCELLED 0:0" "NODE_FAIL 0:0"; do
  new "bad_end_${s// /_}"
  job 7 cq_confirm ${s% *} 600 480 "$(tres 500)" x ${s#* }
  run -- $SHA; rc 1; subs 0; out 'ended badly'
  echo "CLEARED job=7 advisor ruling" >> "$X/w/cq/submit.log"
  run -- $SHA; rc 0; subs 1
done

new exit3_needs_cleared          # the 3.4 projection stop: logged, ended FAILED 3:0 with budget left
echo "2026-12-23T00:00:00 job=7 reservation_gpuh=4.0000 spent_gpuh=0.0000 sha=$SHA" > "$X/w/cq/submit.log"
job 7 cq_confirm FAILED 900 480 "$(tres 500)" x 3:0
run -- $SHA; rc 1; subs 0; out 'job 7 FAILED exit 3:0'
echo "CLEARED job=7 advisor ruling" >> "$X/w/cq/submit.log"
run -- $SHA; rc 0; subs 1; args '--time=07:45:00'

new cancelled_unstarted
job 7 cq_confirm "CANCELLED by 1" 0 480 "" "$(tres 500)" 0:0
run -- $SHA; rc 0

new duplicate
echo "12|cq_confirm" > "$X/squeue"
run -- $SHA; rc 1; subs 0; out 'already pending or running'

new other_studies_ignored
job 3 mm_full_gemma4 FAILED 90000 225 "$(tres 2000)" x 1:0; echo "4|cns.s1pilot" > "$X/squeue"
run -- $SHA; rc 0; out 'charged so far 0.0000'

new stop_file
: > "$X/w/cq/STOP"; run -- $SHA; rc 1; subs 0; out 'STOP exists'
new dirty_tracked
run DIRTY_TRACKED=' M src/x.py' -- $SHA; rc 1; subs 0; out 'dirty'
new dirty_untracked
run DIRTY_NEW='?? src/y.py' -- $SHA; rc 1; subs 0
new wrong_head
run FAKE_HEAD=1111111111111111111111111111111111111111 -- $SHA; rc 1; subs 0; out 'EXPECT_SHA'
new short_sha
run -- abc; rc 1; subs 0
new draft_prereg
echo "# title (DRAFT, not frozen)" > "$D/PREREG_B8_CONFIRM_QWEN.md"; run -- $SHA; rc 1; subs 0; out 'not frozen'
new draft_prereg_other_wording
echo "# title (DRAFT v2)" > "$D/PREREG_B8_CONFIRM_QWEN.md"; run -- $SHA; rc 1; subs 0; out 'not frozen'
new unfilled_sha
echo "Bank file sha256: **[filled at freeze]**" > "$D/PREREG_B8_CONFIRM_QWEN.md"; run -- $SHA; rc 1; subs 0; out 'not frozen'
new real_draft_is_refused
cp "$R/PREREG_B8_CONFIRM_QWEN.md" "$D/"
if grep -qE 'DRAFT|not frozen|\[filled at freeze\]' "$D/PREREG_B8_CONFIRM_QWEN.md"; then run -- $SHA; rc 1; subs 0; else ok; fi
new gate_stop_needs_cleared      # job 25615723 as sacct has it: refused until CLEARED, then what is left of the cap
job 25615723 cq_confirm FAILED 7350 480 "$(tres 500)" x 4:0
run -- $SHA; rc 1; subs 0; out 'job 25615723 FAILED exit 4:0'
echo "CLEARED job=25615723 Amendment 1" >> "$X/w/cq/submit.log"
run -- $SHA; rc 0; args 'CQ_SPENT_GPUH=1.0208'; args '--time=05:57:00'
new modified_old_file
run CHANGED='A\tsrc/confirm_qwen_ext.py\nM\tsrc/multimodel_owntest.py\n' -- $SHA; rc 1; subs 0; out 'new files only'
new deleted_old_file
run CHANGED='D\tsrc/tci_fixed.py\n' -- $SHA; rc 1; subs 0; out 'new files only'
new diff_fails
run DIFF_FAIL=1 -- $SHA; rc 1; subs 0; out 'git diff'
new blind_read_not_committed
run UNTRACKED_BLIND=1 -- $SHA; rc 1; subs 0; out 'no cleared blind read'
new no_record
rm "$D/results/cloud/confirm_qwen/rung_frozen.json"; run -- $SHA; rc 1; subs 0; out 'no frozen rung record'
new other_record
echo " " >> "$D/results/cloud/confirm_qwen/rung_frozen.json"; run -- $SHA; rc 1; subs 0; out 'differs from the committed record'
new done_file
mkdir -p "$D/results/cloud/confirm_qwen"; : > "$D/results/cloud/confirm_qwen/confirm_qwen_scores.csv"
run -- $SHA; rc 1; subs 0; out 'one run only'
new sacct_down
run SACCT_FAIL=1 -- $SHA; rc 1; subs 0
new squeue_down
run SQUEUE_FAIL=1 -- $SHA; rc 1; subs 0
new git_down
run GIT_FAIL=1 -- $SHA; rc 1; subs 0
new sbatch_fails
run FAKE_SB_FAIL=1 -- $SHA; rc 1; out 'no job id'; [ ! -s "$X/w/cq/submit.log" ] && ok || bad "logged a failed sbatch"
new locked
mkdir "$X/w/cq/submit.lock"; run -- $SHA; rc 1; subs 0; rmdir "$X/w/cq/submit.lock"

NAME=job_script
bash -n "$JOB" && ok || bad "slurm syntax"
for p in 'LEDGER job=' 'PHASE ' 'EXPECT_SHA' 'CQ_SPENT_GPUH' 'srun python3 -u -B src/confirm_qwen_ext.py run --max-minutes' 'srun python3 -u -B src/confirm_qwen_ext.py analyze' '--mem=60g' \
         '^E.check_blind_read()' '^assert X.code_sha() == E.BASE_CODE_SHA'; do
  grep -q -- "$p" "$JOB" && ok || bad "job lacks $p"
done

NAME=job_exit_codes               # the job's own case block: each python exit code leaves the job with the same code
BLOCK=$(sed -n '/^case \$rc in/,/^esac/p' "$JOB")
[ -n "$BLOCK" ] && ok || bad "no case block"
for c in 0 1 3 4 5 75 137; do
  OUT=$(/bin/bash -c "rc=$c; $BLOCK" 2>&1); RC=$?; rc $c
done

echo "$PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
