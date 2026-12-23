#!/bin/bash
# Stub test of cloud/delta/mm_submit.sh: fake sbatch / squeue / sacct / git / python3 in a temp dir; nothing leaves this
# machine and no model runs. Run: bash scripts/test_mm_submit.sh
set -u
R=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/mmsub.XXXXXX") || exit 1
T=$(cd "$T" && pwd -P)
trap 'rm -rf "$T"' EXIT
SUB=$R/cloud/delta/mm_submit.sh
SHA=0123456789012345678901234567890123456789
PASS=0; FAIL=0; NAME=""; OUT=""; RC=0
mkdir -p "$T/bin"
cat > "$T/bin/git" <<'S'
#!/bin/bash
[ -z "${GIT_FAIL:-}" ] || exit 1
case "$1 $*" in
  rev-parse*) echo "${FAKE_HEAD:?}" ;;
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
cat > "$T/bin/python3" <<'S'
#!/bin/bash
echo "$PWD $*" >> "$X/python_args"
exit "${PROJECT_RC:-0}"
S
chmod +x "$T"/bin/*

# a dry-run record as cloud/delta/dryrun_cpu.sh writes it
record() {   # [ok] [sha] [job_script_sha] [models]
  local j; j=$(sha256sum "$X/w/repo_mm/collusion-neurons/cloud/delta/job_multimodel_owntest.slurm" | cut -d' ' -f1)
  printf '{\n "jobname": "job_multimodel_owntest",\n "sha": "%s",\n "job_script_sha": "%s",\n "models": "%s",\n "ok": %s,\n}\n' \
    "${2:-$SHA}" "${3:-$j}" "${4-gemma4,mistral24b,gemma12b,olmo7b}" "${1:-true}" > "$REC"
}
new() {
  NAME=$1; X=$T/x; rm -rf "$X"; mkdir -p "$X/w/repo_mm/collusion-neurons/cloud/delta" "$X/w/mm_owntest" "$X/w/dryrun"
  : > "$X/sacct"; : > "$X/squeue"; : > "$X/sbatch_args"; : > "$X/python_args"
  echo '#!/bin/bash' > "$X/w/repo_mm/collusion-neurons/cloud/delta/job_multimodel_owntest.slurm"
  REC=$X/w/dryrun/job_multimodel_owntest_$SHA.json; record
  gstate OK
}
gstate() {   # level [month] [epoch] : the budget guard's state file
  mkdir -p "$X/w/budget"
  printf 'LEVEL=%s\nTOTAL=1\nCAP=270\nMONTH=%s\nEPOCH=%s\n' "$1" "${2:-$(date +%Y-%m)}" "${3:-$(date +%s)}" > "$X/w/budget/guard_state"
}
run() {   # [VAR=val ...] -- mm_submit args
  local e=(); while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  OUT=$(env X="$X" W="$X/w" HF_HOME="$X/hf" FAKE_HEAD="$SHA" PATH="$T/bin:$PATH" ${e[@]+"${e[@]}"} /bin/bash "$SUB" "$@" 2>&1); RC=$?
}
ok() { PASS=$((PASS + 1)); }
bad() { FAIL=$((FAIL + 1)); echo "FAIL [$NAME] $1"; echo "--- rc=$RC"; echo "$OUT"; }
rc() { [ "$RC" = "$1" ] && ok || bad "rc $RC != $1"; }
out() { grep -Eq -- "$1" <<< "$OUT" && ok || bad "output lacks /$1/"; }
subs() { local n; n=$(wc -l < "$X/sbatch_args" | tr -d ' '); [ "$n" = "$1" ] && ok || bad "sbatch calls $n != $1"; }
args() { grep -Eq -- "$1" "$X/sbatch_args" && ok || bad "sbatch lacks /$1/: $(cat "$X/sbatch_args")"; }
log() { grep -Eq -- "$1" "$X/w/mm_owntest/submit.log" 2>/dev/null && ok || bad "submit.log lacks /$1/"; }
# JobID|JobName|State|ElapsedRaw|TimelimitRaw|AllocTRES|ReqTRES|ExitCode (an omitted ExitCode is empty)
job() { printf '%s|%s|%s|%s|%s|%s|%s|%s\n' "$@" >> "$X/sacct"; }
tres() { echo "billing=$1,cpu=8,gres/gpu=$2,mem=60G,node=1"; }

new pass_timing
run -- timing gemma4 $SHA; rc 0; subs 1; out 'SUBMITTED mm_timing_gemma4 job=901 reservation 1.5000 GPU-h, cumulative 1.5000 of 14'
args '--partition=gpuA40x4 --account=bkfk-delta-gpu --gpus-per-node=4 --mem=200g --cpus-per-task=32 --time=00:45:00 --job-name=mm_timing_gemma4'
args 'MODEL=gemma4,STAGE=timing,GPUS=4,EXPECT_SHA='"$SHA"
args "chdir=$X/w/repo_mm/collusion-neurons .*cloud/delta/job_multimodel_owntest.slurm"
log 'job=901 model=gemma4 mode=timing reservation_gpuh=1.5000 total_gpuh=1.5000'
[ ! -s "$X/python_args" ] && ok || bad "timing must not run --project"
[ ! -e "$X/w/mm_owntest/submit.lock" ] && ok || bad "lock left"

new pass_full_env_sha
run EXPECT_SHA=$SHA -- full olmo7b; rc 0; subs 1; args '--gpus-per-node=1 .*--time=01:30:00 --job-name=mm_full_olmo7b'; args 'STAGE=run'
out 'reservation 0.7500'; grep -q "w/repo_mm/collusion-neurons -B src/multimodel_owntest.py --project" "$X/python_args" && ok || bad "--project not run in the worktree"

new project_stops
run PROJECT_RC=3 -- full gemma4 $SHA; rc 1; subs 0; out 'project did not pass'

# the cap: full gemma4 reserves 4 x 3.75 h x 0.5 = 7.5
new over_cap_billed
job 1 mm_timing_gemma4 COMPLETED 11700 45 "$(tres 2000 4)" "$(tres 2000 4)"          # 6.5 GPU-h
run -- full gemma4 $SHA; rc 0; out 'charged so far 6.5000 .* = 14.0000'                   # exactly 14 passes
new over_cap_billed2
job 1 mm_timing_gemma4 COMPLETED 11702 45 "$(tres 2000 4)" "$(tres 2000 4)"
run -- full gemma4 $SHA; rc 1; subs 0; out 'would pass the cap of 14'
new over_cap_failed_and_requeued
job 1 mm_full_gemma4 FAILED 7200 225 "$(tres 2000 4)" x; job 1 mm_full_gemma4 TIMEOUT 7200 225 "$(tres 2000 4)" x   # 8
run -- full gemma4 $SHA; rc 1; out 'charged so far 8.0000'; subs 0
new billing_field_wins_and_floor
job 1 mm_full_olmo7b COMPLETED 3600 90 "$(tres 1280 1)" x                               # 1.28: the billed figure
job 2 mm_full_olmo7b COMPLETED 3600 90 "gres/gpu=4,node=1" x                            # no billing: 500 x 4 = 2.0
run -- timing olmo7b $SHA; rc 0; out 'charged so far 3.2800 '
new other_jobs_ignored
job 1 cns.em_a40.x COMPLETED 360000 60 "$(tres 4000 4)" x; job 2 cn-mm-owntest COMPLETED 360000 60 "$(tres 4000 4)" x
run -- timing gemma4 $SHA; rc 0; out 'charged so far 0.0000 '

new pending_and_running_reserved
job 1 mm_full_gemma4 PENDING 0 225 "" "$(tres 2000 4)"                                   # 7.5
job 2 mm_full_mistral24b RUNNING 600 105 "$(tres 1500 3)" "$(tres 1500 3)"               # 2.625, not its 0.25 so far
run -- timing olmo7b $SHA; rc 0; out 'reservations 10.1250 \+ this job 0.3750 = 10.5000'
run -- full gemma12b $SHA; rc 0; subs 2
new pending_over_cap
job 1 mm_full_gemma4 PENDING 0 225 "" "$(tres 2000 4)"; job 2 mm_full_mistral24b PENDING 0 105 "" "$(tres 1500 3)"
job 3 mm_full_gemma12b PENDING 0 75 "" "$(tres 1000 2)"; job 4 mm_t COMPLETED 3600 45 "$(tres 2000 4)" x   # 7.5+2.625+1.25+2
run -- full olmo7b $SHA; rc 1; subs 0; out 'would pass the cap'
new queued_not_in_sacct
printf '77|mm_full_gemma4\n78|mm_full_mistral24b\n79|cns.s1pilot.x\n' > "$X/squeue"
run -- timing olmo7b $SHA; rc 0; out 'reservations 10.1250 '
new logged_not_in_sacct
echo "2026-12-23T00:00:00 job=55 model=gemma4 mode=full reservation_gpuh=7.5000 total_gpuh=7.5 sha=x" > "$X/w/mm_owntest/submit.log"
job 1 mm_t COMPLETED 14400 45 "$(tres 2000 4)" x                                         # 8
run -- timing olmo7b $SHA; rc 1; out 'reservations 7.5000 '; subs 0
new logged_and_in_sacct_counted_once
echo "2026-12-23T00:00:00 job=55 model=gemma4 mode=full reservation_gpuh=7.5000 total_gpuh=7.5 sha=x" > "$X/w/mm_owntest/submit.log"
job 55 mm_full_gemma4 COMPLETED 3600 225 "$(tres 2000 4)" x
run -- timing olmo7b $SHA; rc 0; out 'charged so far 2.0000 \+ pending/running reservations 0.0000 '

new duplicate
printf '77|mm_full_gemma4\n' > "$X/squeue"; run -- full gemma4 $SHA; rc 1; out 'already pending or running'; subs 0
new output_exists
mkdir -p "$X/w/repo_mm/collusion-neurons/results/cloud/multimodel_owntest"; : > "$X/w/repo_mm/collusion-neurons/results/cloud/multimodel_owntest/timing_gemma4.json"
run -- timing gemma4 $SHA; rc 1; out 'one run only'; subs 0

# the prereg STOP rule: an earlier job of the same name that failed stops the model (QR G3, 2026-12-23)
new prior_failed_blocks
job 5 mm_full_gemma4 FAILED 600 225 "$(tres 2000 4)" x 1:0
run -- full gemma4 $SHA; rc 1; subs 0; out 'earlier mm_full_gemma4 ended badly \(job 5 FAILED exit 1:0\)'
run -- full olmo7b $SHA; rc 0; subs 1                                                     # other models are not stopped
new prior_timing_oom_blocks
job 6 mm_timing_gemma12b OUT_OF_MEMORY 300 45 "$(tres 1000 2)" x 0:125
run -- timing gemma12b $SHA; rc 1; subs 0; out 'job 6 OUT_OF_MEMORY'
run -- full gemma12b $SHA; rc 0; subs 1                                                   # another job name
new prior_timeout_and_node_fail_block
job 7 mm_full_olmo7b TIMEOUT 5400 90 "$(tres 500 1)" x 0:0; job 8 mm_full_olmo7b NODE_FAIL 60 90 "$(tres 500 1)" x 1:0
run -- full olmo7b $SHA; rc 1; subs 0; out 'job 7 TIMEOUT exit 0:0; job 8 NODE_FAIL exit 1:0\)'
new prior_planned_stop_resumes
job 9 mm_full_gemma4 FAILED 12600 225 "$(tres 2000 4)" x 75:0
run -- full gemma4 $SHA; rc 1; out 'would pass the cap'; [[ $OUT != *"ended badly"* ]] && ok || bad "exit 75 must resume"
new prior_planned_stop_resumes2
job 9 mm_full_olmo7b FAILED 4800 90 "$(tres 500 1)" x 75:0; job 10 mm_full_olmo7b CANCELLED 0 90 "" "$(tres 500 1)" 0:0
job 11 mm_timing_olmo7b COMPLETED 900 45 "$(tres 500 1)" x 0:0
run -- full olmo7b $SHA; rc 0; subs 1
new prior_cancelled_running_blocks
job 12 mm_full_mistral24b "CANCELLED by 101285" 300 105 "$(tres 1500 3)" x 0:15
run -- full mistral24b $SHA; rc 1; subs 0; out 'job 12 CANCELLED exit 0:15'
new prior_cleared
job 5 mm_full_gemma4 FAILED 600 225 "$(tres 2000 4)" x 1:0; job 6 mm_full_gemma4 NODE_FAIL 60 225 "$(tres 2000 4)" x 1:0
echo "CLEARED job=5 squeue failed at job start (infrastructure), advisor 2026-12-24" > "$X/w/mm_owntest/submit.log"
run -- full gemma4 $SHA; rc 1; out 'job 6 NODE_FAIL'; [[ $OUT != *"job 5 "* ]] && ok || bad "cleared job 5 still counted"
echo "CLEARED job=6 node failure, advisor 2026-12-24" >> "$X/w/mm_owntest/submit.log"
run -- full gemma4 $SHA; rc 0; subs 1; out 'charged so far 0.3667 '

new budget_warn_passes
gstate WARN; run -- timing gemma4 $SHA; rc 0; subs 1
new budget_stop
gstate STOP; run -- timing gemma4 $SHA; rc 1; out 'monthly budget cap reached'; subs 0
new budget_unknown
gstate UNKNOWN; run -- timing gemma4 $SHA; rc 1; out 'could not compute'; subs 0
new budget_no_state
rm "$X/w/budget/guard_state"; run -- timing gemma4 $SHA; rc 1; out 'no monthly budget guard state'; subs 0
new budget_old_state
gstate OK "" $(($(date +%s) - 3700)); run -- timing gemma4 $SHA; rc 1; out 'stale'; subs 0
new budget_recent_state
gstate OK "" $(($(date +%s) - 3500)); run -- timing gemma4 $SHA; rc 0; subs 1
new budget_other_month
gstate OK 2001-01; run -- timing gemma4 $SHA; rc 1; out 'stale'; subs 0
new budget_empty_state
: > "$X/w/budget/guard_state"; run -- timing gemma4 $SHA; rc 1; out 'stale'; subs 0

new stop_file
: > "$X/w/mm_owntest/STOP"; run -- timing gemma4 $SHA; rc 1; out 'STOP exists'; subs 0
new dirty_tracked
run DIRTY_TRACKED=' M collusion-neurons/src/x.py' -- timing gemma4 $SHA; rc 1; out 'dirty'; subs 0
new dirty_untracked_code
run DIRTY_NEW='?? src/x.py' -- timing gemma4 $SHA; rc 1; out 'dirty'; subs 0
new wrong_head
run FAKE_HEAD=1111111111111111111111111111111111111111 -- timing gemma4 $SHA; rc 1; out '!= EXPECT_SHA'; subs 0
new no_sha
run -- timing gemma4; rc 1; out '40-hex'; subs 0
new git_fails
run GIT_FAIL=1 -- timing gemma4 $SHA; rc 1; subs 0
new sacct_fails
run SACCT_FAIL=1 -- timing gemma4 $SHA; rc 1; out 'sacct failed'; subs 0
new squeue_fails
run SQUEUE_FAIL=1 -- timing gemma4 $SHA; rc 1; out 'squeue failed'; subs 0
new locked
mkdir "$X/w/mm_owntest/submit.lock"; run -- timing gemma4 $SHA; rc 1; out 'submit.lock'; subs 0
[ -d "$X/w/mm_owntest/submit.lock" ] && ok || bad "removed another caller's lock"
new unknown_mm_job
job 1 mm_other PENDING 0 "" "" ""; run -- timing gemma4 $SHA; rc 1; out 'spend is unknown'; subs 0
new bad_args
run -- timing qwen8b $SHA; rc 2; run -- both gemma4 $SHA; rc 2; subs 0
new sbatch_fails
run FAKE_SB_FAIL=1 -- timing gemma4 $SHA; rc 1; out 'no job id'; [ ! -s "$X/w/mm_owntest/submit.log" ] && ok || bad "logged a failed submit"

# the dry-run gate (cloud/delta/dryrun_cpu.sh): no record, a failed or stale one refuses; a matching one submits
new gate_no_record
rm "$REC"; run -- timing gemma4 $SHA; rc 1; out 'no dry-run record'; subs 0
new gate_not_ok
record false; run -- timing gemma4 $SHA; rc 1; out 'did not pass'; subs 0
new gate_record_for_another_sha_name
mv "$REC" "$X/w/dryrun/job_multimodel_owntest_1111111111111111111111111111111111111111.json"
run -- timing gemma4 $SHA; rc 1; out 'no dry-run record'; subs 0
new gate_stale_sha_inside
record true 1111111111111111111111111111111111111111; run -- timing gemma4 $SHA; rc 1; out 'another sha'; subs 0
new gate_job_script_changed
echo '# edited' >> "$X/w/repo_mm/collusion-neurons/cloud/delta/job_multimodel_owntest.slurm"
run -- timing gemma4 $SHA; rc 1; out 'another cloud/delta/job_multimodel_owntest.slurm'; subs 0
new gate_model_not_covered
record true "" "" olmo7b; run -- timing gemma4 $SHA; rc 1; out 'did not cover gemma4'; subs 0
run -- timing olmo7b $SHA; rc 0; subs 1
new gate_model_is_not_a_prefix_match
record true "" "" gemma4x,xgemma4; run -- timing gemma4 $SHA; rc 1; out 'did not cover'; subs 0
new gate_full_needs_it_too
rm "$REC"; run -- full olmo7b $SHA; rc 1; out 'no dry-run record'; subs 0
[ ! -s "$X/python_args" ] && ok || bad "--project ran before the gate"

echo "passed $PASS failed $FAIL"
[ "$FAIL" = 0 ]
