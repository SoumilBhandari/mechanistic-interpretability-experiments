#!/bin/bash
# Stub test of cloud/delta/run_p1_chunks.sh (TICK controller, ONE_SHOT, loop), job_p1_fp32_chunk2g.slurm, p1_controller.sh and
# scripts/p1_chunk_tick_mac.sh. Fake sbatch/squeue/sacct/git/python3/ssh in a temp dir; nothing leaves this machine.
# Run: bash scripts/test_p1_chunk_tick.sh
set -u
R=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/p1tick.XXXXXX") || exit 1
trap 'rm -rf "$T"' EXIT
PASS=0; FAIL=0; NAME=""; OUT=""; RC=0
SHA=55d19cc1cf74dd8bd406bee387ed7a1e3dea2abf
HOSTN=$(hostname)
PL='stopped at --max-minutes after block 3/9 of group 14/180; run the same command to resume'
REALPY=$(command -v python3)
mkdir -p "$T/bin" "$T/code"
cp "$R"/cloud/delta/run_p1_chunks.sh "$R"/cloud/delta/job_p1_fp32_chunk.slurm "$R"/cloud/delta/job_p1_fp32_chunk2g.slurm \
   "$R"/cloud/delta/p1_controller.sh "$T/code/"

cat > "$T/bin/git" <<'S'
#!/bin/bash
case $1 in status) exit 0 ;; esac
echo "${FAKE_HEAD:?}"
S
cat > "$T/bin/squeue" <<'S'
#!/bin/bash
[ -z "${SQUEUE_FAIL:-}" ] || exit 1
part=0; fmt=""; j=""; while [ $# -gt 0 ]; do case $1 in -p) part=1; shift;; -o) fmt=$2; shift;; -j) j=$2; shift;; esac; shift; done
[ "$fmt" != %l ] || { echo "${FAKE_TL:-1:00:00}"; exit 0; }
out() { if [ "$fmt" = %i ]; then awk '{print $1}'; else cat; fi; }
# the controller job is on a CPU partition, so -p (the interactive GPU partition) does not list it
if [ $part = 1 ]; then cat $S/queue $S/other | out; else cat $S/queue $S/other $S/ctrl | out; fi
S
# jobs file: id|name|state|elapsed|exit
cat > "$T/bin/sacct" <<'S'
#!/bin/bash
[ -z "${SACCT_FAIL:-}" ] || exit 1
j=""; n=""; while [ $# -gt 0 ]; do case $1 in -j) j=$2; shift;; --name=*) n=${1#*=};; esac; shift; done
case $j in 25560859|25560860) cat $S/batch_$j; exit 0;; esac
if [ -n "$j" ]; then awk -F'|' -v j="$j" '$1 == j {print $3 "|" $4 "|" $5}' $S/jobs
else awk -F'|' -v n="$n" '$2 == n {print $1 "|" $3 "|" $4 "|" $5}' $S/jobs; fi
S
cat > "$T/bin/sbatch" <<'S'
#!/bin/bash
echo "$*" >> $S/sbatch_args
env | grep -E '^(SLURM|SBATCH|SRUN)_' > $S/chunk_env
for a; do case $a in --job-name=*) name=${a#*=};; --wait) wait=1;; esac; done
case ${FAKE_SBMODE:-ok} in
  qos) echo "sbatch: error: QOSMaxSubmitJobPerUserLimit" >&2; exit 1 ;;
  err) echo "sbatch: error: Unable to contact slurm controller" >&2; exit 1 ;;
esac
id=$((30000000 + $(wc -l < $S/sbatch_args))); m=${name##*-}
echo $id
if [ -z "${wait:-}" ]; then
  echo "$id|$name|PENDING|0|0:0" >> $S/jobs; echo "$id $name PENDING" >> $S/queue; exit 0
fi
k=$(sed -n "$(wc -l < $S/sbatch_args | tr -d ' ')p" $S/plan); o=results/cloud/$name-$id.out
if [ "$k" = done ]; then echo "rows 158160" > $o; : > results/behavior_p1audit_${m}_fp32.csv; echo "$id|$name|COMPLETED|2000|0:0" >> $S/jobs; exit 0; fi
echo "$PL" > $o; echo "$id|$name|FAILED|3100|75:0" >> $S/jobs; exit 75
S
printf '#!/bin/bash\nexit 0\n' > "$T/bin/sleep"
chmod +x "$T"/bin/*

new() {   # fresh repo and state
  NAME=$1; S=$T/s; rm -rf "$S"; mkdir -p "$S/repo/results/cloud" "$S/repo/cloud/delta" "$S/w"
  : > "$S/queue"; : > "$S/other"; : > "$S/ctrl"; : > "$S/jobs"; : > "$S/sbatch_args"; : > "$S/plan"; rm -f "$T/code/controller.env"
  echo "CANCELLED by 5|0" > "$S/batch_25560859"; echo "CANCELLED by 5|0" > "$S/batch_25560860"
  LOG=$S/repo/results/cloud/p1_chunks.log; LOCK=$S/repo/results/cloud/p1_chunks.lock; J=$S/w/state/p1_loop.json
}
envrun() {   # run "$@" with the stubs
  env S="$S" PL="$PL" FAKE_HEAD="${FAKE_HEAD:-$SHA}" PATH="$T/bin:$PATH" ACCT=a W="$S/w" REPO="$S/repo" HF_HOME=h EXPECT_SHA=$SHA "$@"
}
run() { OUT=$(envrun TICK=1 "$@" bash "$T/code/run_p1_chunks.sh" 2>&1); RC=$?; }
two() { echo "INTERACTIVE_MAX_GPUS=2" > "$T/code/controller.env"; }
ok() { PASS=$((PASS + 1)); }
bad() { FAIL=$((FAIL + 1)); echo "FAIL [$NAME] $1"; echo "--- out (rc=$RC):"; echo "$OUT"; echo "--- log:"; cat "$LOG" 2>/dev/null; }
rc() { [ "$RC" = "$1" ] && ok || bad "rc $RC != $1"; }
out() { grep -Eq -- "$1" <<< "$OUT" && ok || bad "output lacks /$1/"; }
quiet() { [ -z "$OUT" ] && ok || bad "output not empty"; }
log() { grep -Eq -- "$1" "$LOG" 2>/dev/null && ok || bad "log lacks /$1/"; }
nlog() { grep -Eq -- "$1" "$LOG" 2>/dev/null && bad "log has /$1/" || ok; }
count() { local n; n=$(grep -Ec -- "$1" "$LOG" 2>/dev/null); [ "${n:-0}" = "$2" ] && ok || bad "/$1/ count $n != $2"; }
subs() { local n; n=$(wc -l < "$S/sbatch_args" | tr -d ' '); [ "$n" = "$1" ] && ok || bad "sbatch calls $n != $1"; }
args() { sed -n "$1p" "$S/sbatch_args" | grep -Eq -- "$2" && ok || bad "sbatch call $1 lacks /$2/: $(sed -n "$1p" "$S/sbatch_args")"; }
nolock() { [ ! -e "$LOCK" ] && ok || bad "lock left behind"; }
json() { "$REALPY" -I -c 'import json,sys; d=json.load(open(sys.argv[1]))["models"]; assert eval(sys.argv[2]), d' "$J" "$1" 2>/dev/null && ok || bad "state json fails $1: $(cat "$J" 2>/dev/null)"; }
finish() {   # id state elapsed exit outline : job leaves the queue
  local name; name=$(awk -F'|' -v j="$1" '$1 == j {print $2}' "$S/jobs")
  awk -F'|' -v OFS='|' -v j="$1" -v st="$2" -v e="$3" -v c="$4" '$1 == j {$3 = st; $4 = e; $5 = c} {print}' "$S/jobs" > "$S/j" && mv "$S/j" "$S/jobs"
  grep -v "^$1 " "$S/queue" > "$S/q"; mv "$S/q" "$S/queue"
  echo "$5" > "$S/repo/results/cloud/$name-$1.out"
}
planned() { finish "$1" FAILED "${2:-3100}" 75:0 "$PL"; }
done_() { local m; m=$(awk -F'|' -v j="$1" '$1 == j {sub("cn-p1-", "", $2); print $2}' "$S/jobs")
  finish "$1" COMPLETED 2000 0:0 "rows 158160"; : > "$S/repo/results/behavior_p1audit_${m}_fp32.csv"; }
part() {   # jid model kind(planned|done|fail) : that model's output of a 2g job
  local f=$S/repo/results/cloud/cn-p1-2g-$1.$2.out
  case $3 in
    planned) printf '%s\n' "$PL" "model_exit 75" > "$f" ;;
    done) printf '%s\n' "rows 158160" "model_exit 0" > "$f"; : > "$S/repo/results/behavior_p1audit_$2_fp32.csv" ;;
    fail) printf '%s\n' "ABORT: runner exit 1" "model_exit 1" > "$f" ;;
  esac
}
legacy() { printf '%s\n' "START time=2026-12-22T16:00:00 sha=$SHA one_shot=0 chunk_script_sha256=x driver_sha256=y" \
  "SUBMIT model=8b n=1 time=2026-12-22T16:00:00 used_s=0" > "$LOG"; }

# ---- TICK: submit, wait, resolve
new submit; run; rc 0; subs 1; log '^START .*tick=1'; log '^PREP model=8b n=1 '; log '^SUBMIT model=8b n=1 job=30000001 .*used_s=0'; nolock
grep -q -- --wait "$S/sbatch_args" && bad "tick used --wait" || ok
args 1 '--parsable .*--job-name=cn-p1-8b --dependency=singleton --export=ALL,MODEL=8b,EXPECT_SHA=.*/job_p1_fp32_chunk.slurm$'
json 'd["8b"]["chunks"]==1 and d["8b"]["job"]=="30000001" and d["8b"]["last_entry"]=="SUBMIT" and d["4b"]["chunks"]==0'
run; rc 0; out '^WAIT model=8b in the queue: 30000001 cn-p1-8b PENDING'; subs 1; count . 3; nolock
sed -i.bak 's/PENDING$/RUNNING/' "$S/queue"; run; rc 0; out 'RUNNING'; subs 1
: > "$S/queue"; run; rc 0; out "not final \('PENDING'\)"; subs 1          # left squeue, sacct lags
awk -F'|' -v OFS='|' '{$3="COMPLETING"} 1' "$S/jobs" > "$S/j"; mv "$S/j" "$S/jobs"; run; rc 0; out "COMPLETING"
: > "$S/jobs"; run; rc 0; out "not final \(''\)"; count '^(DONE|PLANNED|REPORT)' 0
run SACCT_FAIL=1; rc 0; out 'WAIT .*sacct failed'
run SQUEUE_FAIL=1; rc 0; out 'WAIT .*squeue failed'; count . 3; nolock

new planned; run; planned 30000001; run; rc 0
log '^PLANNED model=8b n=1 job=30000001 state=FAILED exit=75:0 .*elapsed_s=3100 out=results/cloud/cn-p1-8b-30000001.out'
log '^SUBMIT model=8b n=2 job=30000002 .*used_s=3100'; subs 2
json 'd["8b"]["chunks"]==2 and d["8b"]["last_exit"]=="75:0" and d["8b"]["chunk_elapsed_s"]==3100 and d["8b"]["resume_line"].startswith("stopped at")'

new done_next_tick; run; done_ 30000001; run; rc 0; log '^DONE model=8b n=1 job=30000001'; subs 1; nlog 'model=4b'
run; rc 0; log '^SUBMIT model=4b n=1 job=30000002'; done_ 30000002; run; rc 0; log '^DONE model=4b'; subs 2
run; rc 0; out '^FINISHED time='; count '^FINISHED' 1; run; rc 0; out '^FINISHED already'; count '^FINISHED' 1; subs 2; nolock

# ---- every REPORT condition, then blocked, then CLEARED
for case_ in "TIMEOUT|3600|0:0|$PL" "FAILED|100|75:0|boom" "FAILED|100|1:0|$PL" "COMPLETED|2000|0:0|rows 5" \
             "COMPLETED|2000|0:0|rows 158160" "CANCELLED by 1|5|0:0|x" "NODE_FAIL|5|0:0|x" "FAILED|x|75:0|$PL"; do
  IFS='|' read -r st el code line <<< "$case_"
  new "report $case_"; run; finish 30000001 "$st" "$el" "$code" "$line"; run; rc 1; log '^REPORT model=8b '; subs 1; nolock
  run; rc 1; out '^REPORT model=8b time='; out 'unresolved'; subs 1; count '^REPORT' 1
done
echo "CLEARED model=8b approved" >> "$LOG"; run; rc 0; subs 2; log '^SUBMIT model=8b n=2 '
new "planned line, exit 0 job"; run; finish 30000001 COMPLETED 100 0:0 "$PL"; run; rc 1; subs 1

# ---- caps
new cap8b; for i in 1 2 3 4 5 6 7; do run; planned 3000000$i 100; done; subs 7; run; rc 1; out 'chunk cap 7 reached'; subs 7
log '^PLANNED model=8b n=7 '
new cap4b; echo "DONE model=8b" >> "$LOG"; for i in 1 2 3 4 5; do run; planned 3000000$i 100; done; run; rc 1; out 'chunk cap 5 reached'; subs 5
new total8h; echo "CANCELLED by 5|26000" > "$S/batch_25560859"; run; rc 1; out 'would pass 28800s'; subs 0
new total_edge; echo "CANCELLED by 5|25200" > "$S/batch_25560859"; run; rc 0; subs 1

# ---- legacy SUBMIT (no job id) from the killed driver
oldbatch() { echo "25560859|cn-p1-8b|CANCELLED by 5|0|0:0" >> "$S/jobs"; }
new legacy_running; legacy; oldbatch; echo "29000000|cn-p1-8b|RUNNING|900|0:0" >> "$S/jobs"; echo "29000000 cn-p1-8b RUNNING" >> "$S/queue"
run; rc 0; out 'WAIT .*29000000 cn-p1-8b RUNNING'; subs 0; count . 2
new legacy_planned; legacy; oldbatch; echo "29000000|cn-p1-8b|FAILED|3050|75:0" >> "$S/jobs"; echo "$PL" > "$S/repo/results/cloud/cn-p1-8b-29000000.out"
run; rc 0; log '^PLANNED model=8b n=1 job=29000000 .*elapsed_s=3050'; log '^SUBMIT model=8b n=2 job=30000001 .*used_s=3050'; count '^SUBMIT model=8b ' 2
new legacy_latest; legacy; oldbatch; printf '%s\n' "29000000|cn-p1-8b|FAILED|10|1:0" "29000005|cn-p1-8b|COMPLETED|2000|0:0" >> "$S/jobs"
echo "rows 158160" > "$S/repo/results/cloud/cn-p1-8b-29000005.out"; : > "$S/repo/results/behavior_p1audit_8b_fp32.csv"
run; rc 0; out '^NOTE .*29000000 29000005'; log '^DONE model=8b n=1 job=29000005 '; subs 0
new legacy_failed; legacy; echo "29000000|cn-p1-8b|TIMEOUT|3600|0:0" >> "$S/jobs"; echo "$PL" > "$S/repo/results/cloud/cn-p1-8b-29000000.out"
run; rc 1; log '^REPORT model=8b .*job=29000000 state=TIMEOUT'; subs 0
new legacy_nojob; legacy; oldbatch; run; rc 1; out 'no job id and sacct shows no cn-p1-8b job'; subs 0
new legacy_sacct_down; legacy; run SACCT_FAIL=1; rc 0; out '^WAIT'; subs 0; count . 2

# ---- PREP without SUBMIT (killed between sbatch and the log line)
prep() { echo "PREP model=8b n=1 time=x t=$1 used_s=0" >> "$LOG"; }
new prep_recovered; prep 1000; echo "29000000|cn-p1-8b|FAILED|3000|75:0" >> "$S/jobs"; echo "$PL" > "$S/repo/results/cloud/cn-p1-8b-29000000.out"
run; rc 0; log '^SUBMIT model=8b n=1 job=29000000 .*recovered_from=PREP'; log '^PLANNED model=8b n=1 job=29000000'; log '^SUBMIT model=8b n=2 job=30000001'
new prep_nothing; prep 1000; run; rc 0; log '^NOSUBMIT model=8b'; log '^SUBMIT model=8b n=1 job=30000001'; subs 1
new prep_young; prep "$(date +%s)"; run; rc 0; out '^WAIT .*120 s'; subs 0
new prep_old_logged_job; echo "PLANNED model=8b n=1 job=29000000 elapsed_s=3000" >> "$LOG"; prep 1000
echo "29000000|cn-p1-8b|FAILED|3000|75:0" >> "$S/jobs"; run; rc 0; log '^NOSUBMIT'; nlog 'recovered'; subs 1

# ---- lock
held() { mkdir "$LOCK"; [ -z "$1" ] || echo "$1" > "$LOCK/owner"; }
bash -c 'exit 0' & DEADPID=$!; wait $DEADPID
new lock_live; held "$$ $HOSTN"; run; rc 0; quiet; subs 0; [ -d "$LOCK" ] && ok || bad "live lock removed"
new lock_dead; held "$DEADPID $HOSTN"; run; rc 0; out '^NOTE broke the lock of dead pid'; subs 1; nolock; ls "$S/repo/results/cloud" | grep -q dead && bad "leftover" || ok
new lock_foreign; held "$DEADPID otherhost"; run; rc 0; quiet; subs 0; [ -f "$LOCK/owner" ] && ok || bad "foreign lock removed"
new lock_same_scron_job; held "$DEADPID otherhost 555"; run SLURM_JOB_ID=555; rc 0; out 'earlier run of job 555'; subs 1; nolock
new lock_other_job; held "$DEADPID otherhost 556"; run SLURM_JOB_ID=555; rc 0; quiet; subs 0
new lock_noowner_fresh; held ""; run; rc 0; quiet; subs 0; [ -d "$LOCK" ] && ok || bad "removed"
new lock_noowner_old; held ""; touch -t 202001010000 "$LOCK"; run; rc 0; out 'over 30 min old'; subs 0; [ -d "$LOCK" ] && ok || bad "removed"
new lock_oneshot_refused; held "$$ $HOSTN"; run TICK=0; rc 1; out '^REPORT another driver holds'; [ -f "$LOCK/owner" ] && ok || bad "removed"

# ---- start guards
new sha; FAKE_HEAD=deadbeef run; rc 1; out 'HEAD deadbeef != EXPECT_SHA'; subs 0; nolock
new batch_queued; echo "25560859 cn-p1-8b PENDING" > "$S/queue"; run; rc 1; out 'batch job still queued'; subs 0; nolock
new batch_not_cancelled; echo "FAILED|5" > "$S/batch_25560859"; run; rc 1; out "state 'FAILED'"; subs 0
new batch_completed; echo "COMPLETED|9000" > "$S/batch_25560859"; run; rc 0; out 'completed, nothing to do'; log '^SUBMIT model=4b n=1'
new out_exists; : > "$S/repo/results/behavior_p1audit_8b_fp32.csv"; run; rc 1; out 'already exists'; subs 0
new slot_taken; echo "31000000 cn-pc-nf4smoke RUNNING" > "$S/other"; run; rc 0; out '^WAIT .*slot taken'; subs 0; count . 0
new ctrl_job_ignored; echo "555 cn-p1-ctrl RUNNING" > "$S/ctrl"; run; rc 0; subs 1
new slurm_env; run SLURM_JOB_ID=555 SLURM_MEM_PER_NODE=1024 SBATCH_FOO=1 SLURM_CONF=/etc/s.conf; rc 0
[ "$(cat "$S/chunk_env")" = "SLURM_CONF=/etc/s.conf" ] && ok || bad "controller SLURM env reached sbatch: $(cat "$S/chunk_env")"
new qos; run FAKE_SBMODE=qos; rc 0; log '^NOSUBMIT model=8b .*QOSMax'; run; rc 0; log '^SUBMIT model=8b n=1 job='
new sbatch_err; run FAKE_SBMODE=err; rc 1; log '^REPORT model=8b .*no job id \(exit 1\).*controller'; count '^SUBMIT' 0; nolock
new bad_tick; run TICK=2; rc 1

# ---- dropped ssh: the stdout reader is gone before the tick writes
new sigpipe
envrun TICK=1 bash -c '/bin/sleep 1; exec bash "$0"' "$T/code/run_p1_chunks.sh" 2>/dev/null | true
RC=$?; OUT=""; log '^SUBMIT model=8b n=1 job=30000001'; subs 1; nolock; count '^START' 1; count '^PREP' 1; count . 3

# ---- 2-GPU mode
new g2_submit; two; run; rc 0; subs 1; log '^SUBMIT model=8b n=1 job=30000001 .*kind=2g maxmin=50'; log '^SUBMIT model=4b n=1 job=30000001 .*kind=2g'
args 1 '--job-name=cn-p1-2g .*--gpus-per-node=2 --cpus-per-task=16 --mem=160g --export=ALL,P1_MODELS=8b\+4b,MAXMIN_8B=50,MAXMIN_4B=50,EXPECT_SHA=.*/job_p1_fp32_chunk2g.slurm$'
run; rc 0; out 'WAIT .*cn-p1-2g'; subs 1
# both planned -> next 2g chunk
finish 30000001 FAILED 3000 75:0 x; part 30000001 8b planned; part 30000001 4b planned; run; rc 0
log '^PLANNED model=8b n=1 job=30000001 .*elapsed_s=3000 out=results/cloud/cn-p1-2g-30000001.8b.out kind=2g'; log '^PLANNED model=4b n=1'; log '^SUBMIT model=4b n=2 job=30000002'; subs 2
# 4b done, 8b planned -> 8b alone on 1 GPU, same script
finish 30000002 FAILED 3100 75:0 x; part 30000002 8b planned; part 30000002 4b done; run; rc 0
log '^DONE model=4b n=2'; log '^SUBMIT model=8b n=3 job=30000003'; count '^SUBMIT model=4b' 2
args 3 '--gpus-per-node=1 --cpus-per-task=8 --mem=80g --export=ALL,P1_MODELS=8b,MAXMIN_8B=50,EXPECT'
finish 30000003 COMPLETED 900 0:0 x; part 30000003 8b done; run; rc 0; log '^DONE model=8b n=3'; out '^DONE'
run; rc 0; out '^FINISHED'; subs 3; nolock
# one model fails: its REPORT, the other still gets its line, nothing submitted
new g2_one_fails; two; run; finish 30000001 FAILED 500 1:0 x; part 30000001 8b fail; part 30000001 4b done; run; rc 1
log '^REPORT model=8b .*out=results/cloud/cn-p1-2g-30000001.8b.out'; log '^DONE model=4b n=1'; subs 1; run; rc 1; out 'unresolved'
echo "CLEARED model=8b ok" >> "$LOG"; run; rc 0; args 2 'P1_MODELS=8b,MAXMIN_8B'
new g2_fail_after_planned; two; run; finish 30000001 FAILED 500 1:0 x; part 30000001 8b planned; part 30000001 4b fail; run; rc 1; count '^REPORT model=' 2; subs 1
new g2_timeout; two; run; finish 30000001 TIMEOUT 3600 0:0 x; part 30000001 8b planned; part 30000001 4b planned; run; rc 1; count '^REPORT model=' 2; subs 1
new g2_missing_output; two; run; finish 30000001 FAILED 3000 75:0 x; part 30000001 8b planned; run; rc 1; log '^PLANNED model=8b'; log '^REPORT model=4b'; subs 1
# recovery of a 2g job whose SUBMIT lines were never written: BOTH models find the same job
new g2_prep_both; two; printf '%s\n' "PREP model=8b n=1 time=x t=1000 used_s=0 kind=2g" "PREP model=4b n=1 time=x t=1000 used_s=0 kind=2g" > "$LOG"
echo "29000000|cn-p1-2g|FAILED|3000|75:0" >> "$S/jobs"; part 29000000 8b planned; part 29000000 4b planned; run; rc 0
log '^PLANNED model=8b n=1 job=29000000'; log '^PLANNED model=4b n=1 job=29000000'; nlog NOSUBMIT; subs 1; log '^SUBMIT model=4b n=2 job=30000001'
new g2_prep_half; two; printf '%s\n' "PREP model=8b n=1 time=x t=1000 used_s=0 kind=2g" "PREP model=4b n=1 time=x t=1000 used_s=0 kind=2g" \
  "SUBMIT model=8b n=1 job=29000000 time=x used_s=0 kind=2g maxmin=50" > "$LOG"
echo "29000000|cn-p1-2g|FAILED|3000|75:0" >> "$S/jobs"; part 29000000 8b planned; part 29000000 4b planned; run; rc 0; log '^PLANNED model=4b n=1 job=29000000'; nlog NOSUBMIT
new g2_qos; two; run FAKE_SBMODE=qos; rc 0; count '^NOSUBMIT' 2
new g2_cap; two; echo "CANCELLED by 5|26000" > "$S/batch_25560860"; run; rc 1; log '^REPORT model=4b .*would pass'; subs 0
new g2_no_variant; two; mv "$T/code/job_p1_fp32_chunk2g.slurm" "$T/x"; run; rc 1; out 'no .*chunk2g'; subs 0; mv "$T/x" "$T/code/job_p1_fp32_chunk2g.slurm"
# --max-minutes from chunk 1: (3600 - (elapsed - 3000) - 240) / 60, within 45..54
for c in "3060 54" "3100 54" "3150 53" "3300 51" "3900 45"; do
  set -- $c; new "maxmin $1"; two; echo "PLANNED model=8b n=1 job=29000000 elapsed_s=$1" > "$LOG"; run; args 1 "MAXMIN_8B=$2,MAXMIN_4B=$2,"
done

new maxmin_per_model; two; printf '%s\n' "PLANNED model=8b n=1 job=29000000 elapsed_s=3150" "PLANNED model=4b n=1 job=29000001 elapsed_s=3060" > "$LOG"
run; args 1 'MAXMIN_8B=53,MAXMIN_4B=54,'; log '^SUBMIT model=8b .*maxmin=53'; log '^SUBMIT model=4b .*maxmin=54'
# the live state on 2026-12-22: legacy SUBMIT, chunk 1 (25601892) running, then ending as planned
new live_chunk1; two; legacy; echo "25601892|cn-p1-8b|RUNNING|2400|0:0" >> "$S/jobs"; echo "25601892 cn-p1-8b RUNNING" >> "$S/queue"
run; rc 0; out '^WAIT .*25601892 cn-p1-8b RUNNING'; subs 0
planned 25601892 3150; run; rc 0; log '^PLANNED model=8b n=1 job=25601892 '; args 1 'gpus-per-node=2 .*P1_MODELS=8b\+4b,MAXMIN_8B=53,MAXMIN_4B=53,'

# the live state at 15:33 CST on 2026-12-22 (QR): main resolved chunk 1 by hand and ran the OLD ONE_SHOT driver for chunk 2,
# which logged SUBMIT n=2 without a job id and holds a lock with no owner file; serial mode (INTERACTIVE_MAX_GPUS=1)
live2() { legacy; oldbatch; echo "25601892|cn-p1-8b|FAILED|3107|75:0" >> "$S/jobs"; echo "$PL" > "$S/repo/results/cloud/cn-p1-8b-25601892.out"
  printf '%s\n' "PLANNED model=8b n=1 job=25601892 state=FAILED exit=75:0 sbatch_exit=NA elapsed_s=3107 out=results/cloud/cn-p1-8b-25601892.out resolved_by=main (driver killed by the login-node reboot; checked by hand)" \
    "START time=2026-12-22T15:33:30 sha=$SHA one_shot=1 chunk_script_sha256=x driver_sha256=y" "SUBMIT model=8b n=2 time=2026-12-22T15:33:30 used_s=3107" >> "$LOG"
  echo "25602684|cn-p1-8b|PENDING|0|0:0" >> "$S/jobs"; echo "25602684 cn-p1-8b PENDING" >> "$S/queue"; }
new live_chunk2_driver_alive; live2; mkdir "$LOCK"; run; rc 0; quiet; subs 0; count . 5; [ -d "$LOCK" ] && ok || bad "ownerless lock removed"
touch -t 202001010000 "$LOCK"; run; rc 0; out '^NOTE .*a ONE_SHOT driver holds it'; subs 0
new live_chunk2_lock_gone; live2; run; rc 0; out '^WAIT .*25602684 cn-p1-8b PENDING'; subs 0; count . 5
planned 25602684 3110; run; rc 0; log '^PLANNED model=8b n=2 job=25602684 state=FAILED exit=75:0 .*elapsed_s=3110'
log '^SUBMIT model=8b n=3 job=30000001 .*used_s=6217$'; args 1 'MODEL=8b,.*/job_p1_fp32_chunk.slurm$'; count '^SUBMIT model=8b ' 3; nolock
# the ONE_SHOT driver finished normally (its own PLANNED + EXIT lines), then the tick takes over
new live_chunk2_driver_done; live2; planned 25602684 3110
printf '%s\n' "PLANNED model=8b n=2 job=25602684 state=FAILED exit=75:0 sbatch_exit=75 elapsed_s=3110 out=results/cloud/cn-p1-8b-25602684.out" \
  "EXIT time=x one_shot after model=8b n=2: report this chunk, then re-run the same command" >> "$LOG"
run; rc 0; log '^SUBMIT model=8b n=3 job=30000001 .*used_s=6217$'; count '^PLANNED model=8b n=2 ' 1

# ---- scrontab wrapper
new controller; echo "export W=$S/w REPO=$S/repo ACCT=a HF_HOME=h" > "$S/repo/cloud/delta/env.sh"
ctl() { OUT=$(env S="$S" PL="$PL" FAKE_HEAD="$SHA" PATH="$T/bin:$PATH" REPO_DIR="$S/repo" SLURM_JOB_ID=555 bash "$T/code/p1_controller.sh" 2>&1); RC=$?; }
C=$S/w/state/p1_ctrl.out
ctl; rc 0; subs 1; grep -q '^SUBMIT model=8b' "$C" && ok || bad "ctrl.out: $(cat "$C")"
ctl; ctl; rc 0; [ "$(grep -c '^WAIT' "$C")" = 1 ] && ok || bad "repeated output not deduplicated: $(cat "$C")"
finish 30000001 TIMEOUT 3600 0:0 x; ctl; rc 0; grep -q '^REPORT model=8b' "$C" && ok || bad "no REPORT in ctrl.out"; subs 1

# ---- ONE_SHOT and loop modes still work, and interoperate with TICK
new oneshot; printf '%s\n' planned > "$S/plan"; run TICK=0; rc 0; log '^SUBMIT model=8b n=1 time='; log '^PLANNED model=8b n=1 job=30000001 .*sbatch_exit=75'; out 'one_shot after'; nolock
grep -q -- '--wait' "$S/sbatch_args" && ok || bad "no --wait"; [ ! -e "$J" ] && ok || bad "ONE_SHOT wrote state"
run; rc 0; log '^SUBMIT model=8b n=2 job=30000002'                      # tick after ONE_SHOT
new loop; printf '%s\n' planned done planned done > "$S/plan"; run TICK=0 ONE_SHOT=0; rc 0; subs 4; log '^FINISHED .*models=8b 4b'; count '^DONE' 2
run; rc 0; out '^FINISHED already'; count '^FINISHED' 1
new oneshot_after_tick; run; : > "$S/queue"; run TICK=0; rc 1; out 'last log entry is SUBMIT'; subs 1

# ---- 2g job script, run here: fake module / venv / runner; spec pins replaced by a fake spec's hash
mkdir -p "$T/job/bin"
cat > "$T/job/bin/srun" <<'S'
#!/bin/bash
opts=""; while [[ $1 == --* ]]; do opts="$opts $1"; shift; done
echo "$opts" >> $S/srun_args
exec "$@"
S
printf '#!/bin/bash\nexit 0\n' > "$T/job/bin/module"; printf '#!/bin/bash\necho 1.0\n' > "$T/job/bin/nvidia-smi"
cat > "$T/job/bin/python3" <<S
#!/bin/bash
REALPY=$REALPY
S
cat >> "$T/job/bin/python3" <<'S'
if [ "$1" = -u ]; then   # python3 -u -c LAUNCH src/behavior_p1_audit.py MODEL --dtype float32 --tag fp32 --max-minutes N
  shift 3; echo "$*" >> $S/runner_args; m=$2
  eval k=\$KIND_$m
  case $k in
    planned) echo "$PL"; exit 75 ;;
    fail) echo boom; exit 1 ;;
    done|badmanifest) f=results/behavior_p1audit_${m}_fp32.csv; { echo h; seq 158160; } > $f
      a=sdpa; [ $k = done ] || a=eager
      echo "{\"step\":\"behavior_p1_audit\",\"out\":\"$(basename $f)\",\"loaded\":{\"dtype\":\"float32\",\"attn\":\"$a\",\"device\":\"cuda:0\",\"revision\":\"r\"}}" >> results/manifest.jsonl; exit 0 ;;
  esac
fi
if [ "$1" = - ]; then
  code=$(cat); case $code in *"import torch"*) exit 0 ;; esac
  printf '%s\n' "$code" | exec $REALPY -I "$@"; exit
fi
exec $REALPY -I "$@"
S
cat > "$T/job/bin/sha256sum" <<'S'
#!/bin/bash
# GNU --status, which the macOS sha256sum may not have
if [ "${1:-}" = -c ]; then /usr/bin/shasum -a 256 -c >/dev/null 2>&1; else /usr/bin/shasum -a 256 "$@"; fi
S
chmod +x "$T/job/bin/"*
job() {   # kind8 kind4 [models]
  new "job $1 $2 ${3:-8b+4b}"; mkdir -p "$S/repo/queue/pending" "$S/w/venv/bin"; : > "$S/w/venv/bin/activate"; : > "$S/runner_args"; : > "$S/srun_args"
  cp "$T/code/job_p1_fp32_chunk2g.slurm" "$S/job.slurm"
  for m in 8b 4b; do
    echo "{\"cmd\": \"true && : shasum -a 256 -c && .venv/bin/python src/behavior_p1_audit.py $m\"}" > "$S/repo/queue/pending/p1_audit_$m.json"
  done
  h8=$(sha256sum "$S/repo/queue/pending/p1_audit_8b.json" | cut -d' ' -f1); h4=$(sha256sum "$S/repo/queue/pending/p1_audit_4b.json" | cut -d' ' -f1)
  sed -i.bak "s/58a29789a81d634f54c1e8797d03763eaf0ee25b3d3a1465d2a83bcd933127fd/$h8/; s/b80685c03e5e37b8a146d0cfb67f423054aec571f9ad6649b54aa75c668f4ef2/$h4/" "$S/job.slurm"
  OUT=$(cd "$S/repo" && env S="$S" PL="$PL" KIND_8b="$1" KIND_4b="$2" FAKE_HEAD=$SHA PATH="$T/job/bin:$T/bin:$PATH" W="$S/w" REPO="$S/repo" HF_HOME=h \
        EXPECT_SHA=$SHA P1_MODELS="${3:-8b+4b}" MAXMIN_8B="${MM:-53}" MAXMIN_4B=54 SLURM_JOB_ID=$$77 bash "$S/job.slurm" 2>&1); RC=$?
}
mo() { grep -Eq -- "$2" "$S/repo/results/cloud/cn-p1-2g-$$77.$1.out" && ok || bad "$1 output lacks /$2/: $(cat "$S/repo/results/cloud/cn-p1-2g-$$77.$1.out")"; }
job planned planned; rc 75; mo 8b '^model_exit 75'; mo 4b '^model_exit 75'; mo 8b '^stopped at'
grep -qx 'src/behavior_p1_audit.py 8b --dtype float32 --tag fp32 --max-minutes 53' "$S/runner_args" && ok || bad "8b cmd: $(cat "$S/runner_args")"
grep -qx 'src/behavior_p1_audit.py 4b --dtype float32 --tag fp32 --max-minutes 54' "$S/runner_args" && ok || bad "4b cmd: $(cat "$S/runner_args")"
[ "$(grep -cx ' --ntasks=1 --gpus=1 --exclusive --immediate=120 --cpus-per-task=8 --mem=80g' "$S/srun_args")" = 2 ] && ok || bad "srun args: $(cat "$S/srun_args")"
job done done; rc 0; mo 8b '^rows 158160'; mo 4b '^model_exit 0'; mo 4b '^loaded float32 sdpa'
job planned done; rc 75
job done fail; rc 1; mo 8b '^model_exit 0'; mo 4b '^model_exit 1'
job badmanifest planned; rc 1; mo 8b '^ABORT: manifest'; mo 8b '^model_exit 1'
job planned x 8b; rc 75; [ "$(wc -l < "$S/runner_args" | tr -d ' ')" = 1 ] && ok || bad "one model only"
MM=59 job planned planned; rc 1; out "max-minutes for 8b is '59'"
# the python command, pins and launcher match the G3'd 1-GPU script
A=$R/cloud/delta/job_p1_fp32_chunk.slurm; B=$R/cloud/delta/job_p1_fp32_chunk2g.slurm; NAME=job_identity; OUT=""
cmd() { grep -o 'python3 -u -c "\$LAUNCH" .*--max-minutes "\$MAXMIN"' "$1"; }
[ -n "$(cmd "$A")" ] && [ "$(cmd "$A")" = "$(cmd "$B")" ] && ok || bad "runner command differs"
for h in 58a29789a81d634f b80685c03e5e37b8 b968826d9c46dd60 1cfa9a7208912126; do grep -q $h "$A" && grep -q $h "$B" && ok || bad "pin $h"; done
la() { sed -n "/^LAUNCH='/,/run_name=\"__main__\")'/p" "$1" | grep -v 'gpulock.LOCK'; }
[ "$(la "$A" | sort)" = "$(la "$B" | sort)" ] && ok || bad "LAUNCH differs beyond the lock line"

# ---- Mac script with a fake ssh (real sleep: PATH has no sleep stub)
mkdir -p "$T/mac"; cp "$T/bin/squeue" "$T/mac/"
cat > "$T/mac/ssh" <<'S'
#!/bin/bash
for a; do cmd=$a; done
echo "$*" >> $M/args; printf '%s' "$cmd" > $M/cmd
n=$(grep -c 'BatchMode=yes' $M/args); k=$(sed -n ${n}p $M/plan)
case $k in
  fail) echo "Permission denied (keyboard-interactive)." >&2; exit 255 ;;
  ok) echo "WAIT model=8b in the queue" ;;
  report) echo "REPORT model=8b boom"; exit 1 ;;
  finished) echo "FINISHED time=x models=8b 4b" ;;
  real) exec bash -c "$cmd" ;;
  hang) exec /bin/sleep 30 ;;
  *) echo "REPORT plan exhausted"; exit 1 ;;
esac
S
chmod +x "$T/mac/ssh"
mac() {   # $1 = script argument ('' = observe), rest = ssh plan
  local arg=$1; shift; M=$T/mac; : > "$M/args"; : > "$M/log"; printf '%s\n' "$@" > "$M/plan"; LOG=$M/log
  OUT=$(env M="$M" S="$S" LEDGER_SYNC=0 DELTA_REPO="${DR:-/work/hdd/bkfk/sbhandari6/mechanistic-interpretability-experiments/collusion-neurons}" LOG="$M/log" \
        INTERVAL=0 TIMEOUT_S="${TMO:-20}" PATH="$M:$PATH" bash "$R/scripts/p1_chunk_tick_mac.sh" $arg 2>&1); RC=$?; }
new mac_tick; mac --tick fail ok report; rc 1; log '^20..-..-..T..:..:.. Permission denied'; log 'ssh exit 255\), retry'; log ' WAIT model=8b'; log ' REPORT tick exit 1: loop stops'; out 'REPORT model=8b boom'
[ "$(grep -c BatchMode=yes "$T/mac/args")" -eq 3 ] && ok || bad "ssh calls"
grep -q -- "-o BatchMode=yes -o ConnectTimeout=20 .*delta bash -lc 'source /work/hdd/bkfk/sbhandari6/.*/cloud/delta/env.sh && cd \$REPO && TICK=1 EXPECT_SHA=$SHA bash \$W/p1_chunks/run_p1_chunks.sh'$" "$T/mac/args" && ok || bad "ssh command: $(head -1 "$T/mac/args")"
new mac_finished; mac --tick finished; rc 0; log 'loop stops'
new mac_hang; TMO=1; mac --tick hang report; rc 1; log 'ssh exit 143\), retry'; TMO=20
new mac_usage; mac --nope; rc 2
new mac_observe; mac "" ok report; rc 1; log 'mode observe'; grep -q 'TICK=\|run_p1_chunks\|sbatch' "$T/mac/cmd" && bad "observe command can act" || ok
# the real remote observe command, run here against the stub repo
obsrepo() { mkdir -p "$S/w/state"; echo "export REPO=$S/repo W=$S/w" > "$S/repo/cloud/delta/env.sh"; }
new mac_observe_report; obsrepo; printf '%s\n' "SUBMIT model=8b n=1" "REPORT model=8b time=x bad" > "$LOG"; before=$(cat "$LOG"); L0=$LOG
DR=$S/repo; mac "" real; rc 1; out 'unresolved: REPORT model=8b time=x bad'; [ "$(cat "$L0")" = "$before" ] && ok || bad "observe wrote"; subs 0
new mac_observe_stopped; obsrepo; printf '%s\n' "REPORT model=8b x" "CLEARED model=8b y" "PLANNED model=8b n=1" > "$LOG"; L0=$LOG
DR=$S/repo; mac "" real fail; rc 1; out 'NOTE no --tick loop'; out 'PLANNED model=8b'
echo "FINISHED time=x models=8b 4b" >> "$L0"; mac "" real; rc 0; out 'FINISHED: loop stops'
new mac_observe_running; obsrepo; echo "SUBMIT model=8b n=1 job=30000001" > "$LOG"; echo "30000001 cn-p1-8b RUNNING" > "$S/queue"
echo "555 cn-p1-ctrl PENDING" > "$S/ctrl"; echo '{"models": {}}' > "$S/w/state/p1_loop.json"
DR=$S/repo; mac "" real finished; out 'cn-p1-8b RUNNING'; out 'models'; grep -q 'NOTE no controller job' <<< "$OUT" && bad "scrontab note" || ok

echo "passed $PASS failed $FAIL"
[ "$FAIL" -eq 0 ]
