#!/bin/bash
# Stub test of cloud/delta/stream_tick.sh, cloud/delta/p1_to_stream.sh and scripts/stream_tick_mac.sh. Fake
# sbatch/squeue/sacct/git/ssh/osascript in a temp dir; nothing leaves this machine. Run: bash scripts/test_stream_tick.sh
set -u
R=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/stick.XXXXXX") || exit 1
T=$(cd "$T" && pwd -P)
trap 'rm -rf "$T"' EXIT
PASS=0; FAIL=0; NAME=""; OUT=""; RC=0; LOG=/dev/null
SHA=55d19cc1cf74dd8bd406bee387ed7a1e3dea2abf
HOSTN=$(hostname)
PL='stopped at --max-minutes after block 3/9 of group 14/180; run the same command to resume'
RE='^stopped at --max-minutes after block [0-9]+/[0-9]+ of group [0-9]+/[0-9]+; run the same command to resume$'
TICK=$R/cloud/delta/stream_tick.sh
CONV=$R/cloud/delta/p1_to_stream.sh
REALPY=$(command -v python3)
mkdir -p "$T/bin"

cat > "$T/bin/git" <<'S'
#!/bin/bash
echo "${FAKE_HEAD:?}"
S
# queue file: id name state partition
cat > "$T/bin/squeue" <<'S'
#!/bin/bash
[ -z "${SQUEUE_FAIL:-}" ] || exit 1
p=""; while [ $# -gt 0 ]; do case $1 in -p) p=$2; shift;; esac; shift; done
awk -v p="$p" 'p == "" || $4 == p {print $1, $2, $3}' $X/queue
S
# jobs file: id|name|state|elapsed|exit
cat > "$T/bin/sacct" <<'S'
#!/bin/bash
[ -z "${SACCT_FAIL:-}" ] || exit 1
echo "$*" >> $X/sacct_args
j=""; n=""; while [ $# -gt 0 ]; do case $1 in -j) j=$2; shift;; --name=*) n=${1#*=};; esac; shift; done
case $j in 25560859|25560860) cat $X/batch_$j 2>/dev/null; exit 0;; esac
if [ -n "$j" ]; then awk -F'|' -v j="$j" '$1 == j {print $3 "|" $4 "|" $5 "|billing=1280,cpu=8"}' $X/jobs
else awk -F'|' -v n="$n" '$2 == n {print $1 "|" $3}' $X/jobs; fi
S
cat > "$T/bin/sbatch" <<'S'
#!/bin/bash
echo "$*" >> $X/sbatch_args
env | grep -E '^(SLURM|SBATCH|SRUN)_|^EXPECT_SHA=|^CN_' > $X/job_env; echo "REPO=$REPO" > $X/job_repo
for a; do case $a in --job-name=*) name=${a#*=};; --partition=*) part=${a#*=};; --wait) echo WAITFLAG >> $X/sbatch_args;; esac; done
case ${FAKE_SBMODE:-ok} in
  qos) echo "sbatch: error: QOSMaxSubmitJobPerUserLimit" >&2; exit 1 ;;
  err) echo "sbatch: error: Unable to contact slurm controller" >&2; exit 1 ;;
esac
id=$((30000000 + $(wc -l < $X/sbatch_args)))
echo "$id|$name|PENDING|0|0:0" >> $X/jobs; echo "$id $name PENDING $part" >> $X/queue
echo $id
S
chmod +x "$T"/bin/*

ok() { PASS=$((PASS + 1)); }
bad() { FAIL=$((FAIL + 1)); echo "FAIL [$NAME] $1"; echo "--- out (rc=$RC):"; echo "$OUT"; echo "--- log:"; cat "$LOG" 2>/dev/null; }
rc() { [ "$RC" = "$1" ] && ok || bad "rc $RC != $1"; }
out() { grep -Eq -- "$1" <<< "$OUT" && ok || bad "output lacks /$1/"; }
nout() { grep -Eq -- "$1" <<< "$OUT" && bad "output has /$1/" || ok; }
quiet() { [ -z "$OUT" ] && ok || bad "output not empty"; }
has() { grep -Eq -- "$1" "$LOG" 2>/dev/null && ok || bad "log lacks /$1/"; }
hasnt() { grep -Eq -- "$1" "$LOG" 2>/dev/null && bad "log has /$1/" || ok; }
count() { local n; n=$(grep -Ec -- "$1" "$LOG" 2>/dev/null); [ "${n:-0}" = "$2" ] && ok || bad "/$1/ count $n != $2"; }
subs() { local n; n=$(wc -l < "$X/sbatch_args" | tr -d ' '); [ "$n" = "$1" ] && ok || bad "sbatch calls $n != $1"; }
args() { sed -n "$1p" "$X/sbatch_args" | grep -Eq -- "$2" && ok || bad "sbatch call $1 lacks /$2/: $(sed -n "$1p" "$X/sbatch_args")"; }
json() { "$REALPY" -I -c 'import json,sys; d=json.load(open(sys.argv[1])); u=d["units"]; assert eval(sys.argv[2]), d' "$X/w/state/$1.json" "$2" 2>/dev/null && ok || bad "state json fails $2: $(cat "$X/w/state/$1.json" 2>/dev/null)"; }

new() {   # fresh repo, W and fake Slurm
  NAME=$1; X=$T/x; rm -rf "$X"; mkdir -p "$X/repo/results/cloud" "$X/w/streams" "$X/w/p1_chunks"
  : > "$X/queue"; : > "$X/jobs"; : > "$X/sbatch_args"; : > "$X/sacct_args"
  echo x > "$X/w/job.slurm"
  stream a gpuA40x4-interactive; unit a u1; LOG=$X/w/streams/a.log
}
stream() {   # name partition [extra env lines]
  local s=$1 p=$2; shift 2
  { echo "PARTITION=$p"; echo "ACCOUNT=acc"; echo "GPUS=1"; [ $# = 0 ] || printf '%s\n' "$@"; } > "$X/w/streams/$s.env"
  : > "$X/w/streams/$s.queue"
}
unit() {   # stream id [chunk_cap total_s]
  printf '%s\t$W/job.slurm\tMODEL=%s\t%s\t%s\tfile:results/%s.%s.csv;line:rows 10\t%s\n' \
    "$2" "$2" "${3:-7}" "${4:-28800}" "$1" "$2" "$RE" >> "$X/w/streams/$1.queue"
}
envrun() { env X="$X" FAKE_HEAD="${FAKE_HEAD:-$SHA}" PATH="$T/bin:$PATH" W="$X/w" REPO="$X/repo" "$@"; }
run() { local s=$1; shift; OUT=$(envrun "$@" /bin/bash "$TICK" "$s" 2>&1); RC=$?; }
finish() {   # id state elapsed exit outline : the job leaves the queue
  local name; name=$(awk -F'|' -v j="$1" '$1 == j {print $2}' "$X/jobs")
  awk -F'|' -v OFS='|' -v j="$1" -v st="$2" -v e="$3" -v c="$4" '$1 == j {$3 = st; $4 = e; $5 = c} 1' "$X/jobs" > "$X/j" && mv "$X/j" "$X/jobs"
  awk -v j="$1" '$1 != j' "$X/queue" > "$X/q" && mv "$X/q" "$X/queue"
  echo "$5" > "$X/repo/results/cloud/$name-$1.out"
}
planned() { finish "$1" FAILED "${2:-3100}" 75:0 "$PL"; }
done_() { finish "$1" COMPLETED "${4:-2000}" 0:0 "rows 10"; : > "$X/repo/results/$2.$3.csv"; }   # id stream unit [elapsed]

# ---- submit, wait, planned, done, next unit, FINISHED
new flow; unit a u2
run a; rc 0; args 1 '^--parsable --partition=gpuA40x4-interactive --account=acc --gpus-per-node=1 --job-name=cns.a.u1 --dependency=singleton --chdir=.*/repo --output=results/cloud/%x-%j.out --export=ALL,MODEL=u1 .*/w/job.slurm$'
grep -q WAITFLAG "$X/sbatch_args" && bad "--wait used" || ok
has '^SUBMIT unit=u1 n=1 job=30000001 .*used_s=0 out=results/cloud/cns.a.u1-30000001.out$'; has '^PREP unit=u1 n=1 .*billing_floor=1000'
run a; rc 0; out '^WAIT unit=u1 in the queue'; subs 1
: > "$X/queue"; run a; rc 0; out "not final \('PENDING'\)"; subs 1
run a SACCT_FAIL=1; rc 0; out 'WAIT .*sacct failed'; run a SQUEUE_FAIL=1; rc 0; out 'WAIT .*squeue failed'
planned 30000001; run a; rc 0; has '^PLANNED unit=u1 n=1 job=30000001 state=FAILED exit=75:0 .*elapsed_s=3100 .*billing=1280'
has '^SUBMIT unit=u1 n=2 job=30000002 .*used_s=3100'
done_ 30000002 a u1; run a; rc 0; has '^DONE unit=u1 n=2 job=30000002'; has '^SUBMIT unit=u2 n=1 job=30000003'; args 3 'MODEL=u2'
json a 'u["u1"]["chunks"]==2 and u["u1"]["used_s"]==5100 and u["u1"]["last_entry"]=="DONE" and u["u2"]["job"]=="30000003"'
done_ 30000003 a u2; run a; rc 0; out '^FINISHED time=.* units=u1,u2$'; run a; rc 0; out '^FINISHED '; count '^FINISHED' 1; subs 3
unit a u3; run a; rc 0; has '^SUBMIT unit=u3 n=1'; subs 4
[ ! -e "$X/w/streams/a.lock" ] && ok || bad "lock left"
ls "$X/w/state" | grep -q tmp && bad "tmp state left" || ok

# ---- logs use only the new grammar (no model=, every SUBMIT has job= and out=)
hasnt 'model='; [ "$(grep '^SUBMIT ' "$LOG" | grep -vc ' job=[0-9].* out=')" = 0 ] && ok || bad "SUBMIT without job/out"
new legacy_line; echo "SUBMIT unit=u1 n=1 time=x" > "$LOG"; run a; rc 1; out 'no job id'; subs 0

# ---- multi-stream, partitions, gpus, mem, billing
new multi; stream b gpuH200x8-interactive MEM=300g CPUS=8 TIME=01:00:00; unit b v1; stream c gpuA100x4-interactive; unit c w1
sed -i.bak 's/^GPUS=1/GPUS=2/' "$X/w/streams/c.env"
run a; run b; run c; subs 3
args 2 '--partition=gpuH200x8-interactive .*--job-name=cns.b.v1 .*--mem=300g --cpus-per-task=8 --time=01:00:00'; args 3 '--gpus-per-node=2 --job-name=cns.c.w1'
grep -q 'billing_est=7200' "$X/w/streams/b.log" && ok || bad "H200 mem billing"; grep -q 'billing_floor=4000' "$X/w/streams/c.log" && ok || bad "A100 gpu billing"
planned 30000002; run a; rc 0; out 'WAIT unit=u1 in the queue: 30000001'; nout 'cns\.b|cns\.c'
run b; rc 0; grep -q '^PLANNED unit=v1' "$X/w/streams/b.log" && ok || bad "b not resolved"; hasnt 'unit=v1|unit=w1'; subs 4

# billing counts the CPU weight too (H200: 16 x 500 = 8000 > 6000 GPU > 2400 mem); floor unless MEM and CPUS are both set
new billing_cpu; stream d gpuH200x8-interactive MEM=100g CPUS=16; unit d x1; stream e gpuA40x4-interactive CPUS=24; unit e y1
run d; run e; grep -q 'billing_est=8000' "$X/w/streams/d.log" && ok || bad "H200 cpu billing"
grep -q 'billing_floor=1500' "$X/w/streams/e.log" && ok || bad "A40 cpu floor"
# two streams on one partition: the second waits for the slot and does not count a chunk
new same_partition; stream b gpuA40x4-interactive; unit b v1
run a; run b; rc 0; out 'WAIT unit=v1 interactive slot taken: 30000001 cns.a.u1'; subs 1
grep -q SUBMIT "$X/w/streams/b.log" && bad "b submitted" || ok
# stream "a" and stream "a-b" do not see each other's jobs as their own
new prefix; stream a-b gpuA100x8-interactive; unit a-b v1; run a-b; run a; rc 0; subs 2

# ---- per-stream REPO (a worktree): chdir, job env, EXPECT_SHA and results/cloud all follow it; a bad value REPORTs
new repo_override; mkdir -p "$X/repo2/results/cloud"; echo "REPO=$X/repo2" >> "$X/w/streams/a.env"
run a; rc 0; args 1 "--chdir=$X/repo2 "; grep -q "^REPO=$X/repo2\$" "$X/job_repo" && ok || bad "job REPO not overridden"
planned 30000001 2>/dev/null; mv "$X/repo/results/cloud/cns.a.u1-30000001.out" "$X/repo2/results/cloud/"
run a; rc 0; has '^PLANNED unit=u1 n=1 job=30000001'
new repo_bad; echo "REPO=repo2" >> "$X/w/streams/a.env"; run a; rc 1; out 'REPO must be an absolute path'; subs 0

# ---- a REPORT isolates one stream
new isolate; stream b gpuA100x4-interactive; unit b v1
run a; run b; finish 30000001 FAILED 100 1:0 boom; planned 30000002
run a; rc 1; has '^REPORT unit=u1 .*job=30000001 state=FAILED exit=1:0'
run b; rc 0; grep -q '^SUBMIT unit=v1 n=2' "$X/w/streams/b.log" && ok || bad "b stopped by a's REPORT"
run a; rc 1; out 'unresolved'; count '^REPORT' 1; subs 3
grep -q REPORT "$X/w/streams/b.log" && bad "b has REPORT" || ok
echo "CLEARED unit=u1 fixed" >> "$LOG"; rm "$X/w/streams/b.env"; : > "$X/queue"; run a; rc 0; has '^SUBMIT unit=u1 n=2 .*used_s=100'

# every non-strict ending is a REPORT
for case_ in "TIMEOUT|3600|0:0|$PL" "FAILED|100|75:0|boom" "FAILED|100|1:0|$PL" "COMPLETED|20|0:0|rows 5" \
             "COMPLETED|20|0:0|rows 10" "COMPLETED|20|0:0|$PL" "CANCELLED by 1|5|0:0|x" "NODE_FAIL|5|0:0|x" "FAILED|x|75:0|$PL"; do
  IFS='|' read -r st el code line <<< "$case_"
  new "report $case_"; run a; finish 30000001 "$st" "$el" "$code" "$line"; run a; rc 1; has '^REPORT unit=u1 '; subs 1
done
new "done file without the line"; run a; finish 30000001 COMPLETED 9 0:0 x; : > "$X/repo/results/a.u1.csv"; run a; rc 1; has '^REPORT unit=u1'
new out_exists; : > "$X/repo/results/a.u1.csv"; run a; rc 1; out 'already exists'; subs 0

# ---- caps are per unit
new caps; : > "$X/w/streams/a.queue"; unit a u1 2 28800; unit a u2 3 28800
run a; planned 30000001 100; run a; done_ 30000002 a u1 100; run a; has '^SUBMIT unit=u2 n=1 .*used_s=0'
planned 30000003 100; run a; planned 30000004 100; run a; planned 30000005 100; run a; rc 1; has '^REPORT unit=u2 .*chunk cap 3 reached'; subs 5
new cap_first; : > "$X/w/streams/a.queue"; unit a u1 1 28800; run a; planned 30000001 100; run a; rc 1; out 'chunk cap 1 reached'; subs 1
new cap_total; : > "$X/w/streams/a.queue"; unit a u1 9 6700; run a; planned 30000001 3100; run a; rc 0; planned 30000002 1; run a; rc 1; out 'total 3101s \+ one chunk would pass 6700s'; subs 2
new cap_independent_streams; stream b gpuA100x4-interactive; : > "$X/w/streams/a.queue"; unit a u1 1; unit b u1 5
run a; run b; planned 30000001; planned 30000002; run a; rc 1; run b; rc 0; grep -q '^SUBMIT unit=u1 n=2' "$X/w/streams/b.log" && ok || bad "b capped by a"

# ---- lock per stream
new lock; stream b gpuA100x4-interactive; unit b v1
mkdir "$X/w/streams/a.lock"; echo "$$ $HOSTN" > "$X/w/streams/a.lock/owner"
run a; rc 0; quiet; subs 0; run b; rc 0; subs 1; [ -f "$X/w/streams/a.lock/owner" ] && ok || bad "live lock removed"
bash -c 'exit 0' & DEADPID=$!; wait $DEADPID
echo "$DEADPID otherhost" > "$X/w/streams/a.lock/owner"; run a; rc 0; quiet; subs 1
echo "$DEADPID $HOSTN" > "$X/w/streams/a.lock/owner"; run a; rc 0; out 'broke the lock of dead pid'; subs 2
mkdir "$X/w/streams/a.lock"; touch -t 202001010000 "$X/w/streams/a.lock"; run a; rc 1; out 'over 30 min old'; subs 2; hasnt '^REPORT'

new numeric_ids; : > "$X/w/streams/a.queue"; unit a 1.0; unit a 1; run a; rc 0; args 1 'MODEL=1.0 '
done_ 30000001 a 1.0; run a; rc 0; args 2 'MODEL=1 .*|MODEL=1,|MODEL=1 '; has '^SUBMIT unit=1 n=1'

# ---- recovery from a cut-off submit
prep() { echo "PREP unit=u1 n=1 time=2026-12-22T10:00:00 t=$1 used_s=0" >> "$LOG"; }
new prep_recovered; prep 1000; echo "29000000|cns.a.u1|FAILED|3000|75:0" >> "$X/jobs"; echo "$PL" > "$X/repo/results/cloud/cns.a.u1-29000000.out"
run a; rc 0; has '^SUBMIT unit=u1 n=1 job=29000000 .*recovered_from=PREP'; has '^PLANNED unit=u1 n=1 job=29000000'; has '^SUBMIT unit=u1 n=2 job=30000001'
grep -q -- '--name=cns.a.u1 -S 2026-12-22 ' "$X/sacct_args" && ok || bad "sacct name/date: $(cat "$X/sacct_args")"
new prep_other_stream; prep 1000; echo "29000000|cns.b.u1|RUNNING|3000|0:0" >> "$X/jobs"; run a; rc 0; has '^NOSUBMIT'; hasnt 29000000
new prep_old_job; echo "PLANNED unit=u1 n=1 job=29000000 elapsed_s=30" >> "$LOG"; prep 1000; echo "29000000|cns.a.u1|FAILED|30|75:0" >> "$X/jobs"
run a; rc 0; has '^NOSUBMIT'; hasnt recovered
new prep_young; prep "$(date +%s)"; run a; rc 0; out '120 s'; subs 0
new two_open; unit a u2; printf '%s\n' "SUBMIT unit=u1 n=1 job=1 out=o" "SUBMIT unit=u2 n=1 job=2 out=o" > "$LOG"; run a; rc 1; out 'several units'; subs 0

# ---- sbatch failures, dropped ssh, environment
new qos; run a FAKE_SBMODE=qos; rc 0; has '^NOSUBMIT unit=u1 .*QOSMax'; run a; rc 0; has '^SUBMIT unit=u1 n=1'
new sberr; run a FAKE_SBMODE=err; rc 1; has '^REPORT unit=u1 .*no job id'; count '^SUBMIT' 0; run a; rc 1; subs 1
new slurm_env; run a SLURM_JOB_ID=555 SBATCH_FOO=1 SLURM_CONF=/etc/s.conf EXPECT_SHA=zzz; rc 0
[ "$(cat "$X/job_env")" = "SLURM_CONF=/etc/s.conf" ] && ok || bad "env reached sbatch: $(cat "$X/job_env")"
new sigpipe; envrun /bin/bash -c '/bin/sleep 1; exec /bin/bash "$0" a' "$TICK" 2>/dev/null | true
OUT=""; has '^SUBMIT unit=u1 n=1 job=30000001'; subs 1; count '^PREP' 1; [ ! -e "$X/w/streams/a.lock" ] && ok || bad "lock left"

# ---- config and queue errors: sticky REPORT, then CLEARED unit=-
cfg() { new "cfg $1"; eval "$2"; run a; rc 1; out "$3"; has "^REPORT unit=${U:--} "; subs 0; run a; rc 1; out unresolved; count '^REPORT' 1; }
cfg unknown_key 'echo FOO=1 >> $X/w/streams/a.env' 'unknown key FOO'
cfg gpus 'sed -i.bak s/GPUS=1/GPUS=0/ $X/w/streams/a.env' 'GPUS must be'
cfg batch_partition 'sed -i.bak s/^PARTITION=.*/PARTITION=gpuA40x4/ $X/w/streams/a.env' 'batch partition gpuA40x4 needs TIME='
cfg no_queue 'rm $X/w/streams/a.queue' 'no queue file'
cfg fields 'echo "u9 x y" >> $X/w/streams/a.queue' 'without 7'
cfg dup 'unit a u1' 'twice'
cfg empty_re 'printf "u2\tj\t-\t1\t9\tline:x\t.*\n" >> $X/w/streams/a.queue' 'matches an empty line'
cfg bad_re 'printf "u2\tj\t-\t1\t9\tline:x\t(\n" >> $X/w/streams/a.queue' 'does not compile'
cfg bad_done 'printf "u2\tj\t-\t1\t9\tnone\tabc\n" >> $X/w/streams/a.queue' 'done check'
U=u1 cfg no_script 'rm $X/w/job.slurm' 'no script'
unset U
cfg head 'echo EXPECT_SHA=$SHA >> $X/w/streams/a.env; FAKE_HEAD=deadbeef' 'HEAD deadbeef'
unset FAKE_HEAD
echo "CLEARED unit=- ok" >> "$LOG"; run a; rc 0; args 1 "MODEL=u1,EXPECT_SHA=$SHA "
new held; echo ENABLED=0 >> "$X/w/streams/a.env"; run a; rc 0; out '^HELD'; subs 0

# ---- global cap across streams (fake sacct bills 1280; a chunk estimate on gpuA40x4-interactive is a floor of 1000)
glob() { { printf 'GLOBAL_CAP_GPUH=%s\n' "$1"; shift; [ $# = 0 ] || printf '%s\n' "$@"; } > "$X/w/streams/global.env"; }
new gcap_under; glob 40; run a; rc 0; has '^SUBMIT unit=u1 n=1'; [ ! -e "$X/w/streams/global.lock" ] && ok || bad "global lock left"
new gcap_zero; glob 0.5; run a; rc 1; has '^REPORT unit=u1 .*global cap: billed 0.0000 \+ outstanding 0.0000 \+ this chunk 1.0000 GPU-h > GLOBAL_CAP_GPUH=0.5'; subs 0; count '^PREP' 0
[ ! -e "$X/w/streams/global.lock" ] && ok || bad "global lock left after REPORT"
run a; rc 1; out unresolved; count '^REPORT' 1
glob 40; echo "CLEARED unit=u1 cap raised" >> "$LOG"; run a; rc 0; has '^SUBMIT unit=u1 n=1'; subs 1
# the other stream's billed hours count: 3600 s at 1280 = 1.28 GPU-h
new gcap_sum; stream b gpuA100x4-interactive; unit b v1
printf '%s\n' "SUBMIT unit=z n=1 job=1 out=o" "DONE unit=z n=1 job=1 elapsed_s=3600 out=o billing=1280" > "$X/w/streams/old.log"
glob 2.27; run a; rc 1; out 'billed 1.2800 \+ outstanding 0.0000 \+ this chunk 1.0000'; subs 0
new gcap_sum_ok; printf '%s\n' "DONE unit=z n=1 job=1 elapsed_s=3600 out=o billing=1280" > "$X/w/streams/old.log"; glob 2.28; run a; rc 0; subs 1
# REPORT lines with elapsed_s count; CLEARED elapsed_s uses the unit's PREP estimate
new gcap_report_lines; printf '%s\n' "PREP unit=z n=1 time=x t=1 used_s=0 billing_est=6000" "REPORT unit=z time=x n=1 job=1 elapsed_s=600 out=o billing=6000" "CLEARED unit=z elapsed_s=600 ok" > "$X/w/streams/old.log"
glob 2.5; run a; rc 1; out 'billed 2.0000 '
# a job still unresolved in another stream is reserved (1 h at its PREP estimate)
new gcap_outstanding; stream b gpuA100x4-interactive; unit b v1; glob 2.5; run b; rc 0; run a; rc 1; out 'billed 0.0000 \+ outstanding 2.0000 \+ this chunk 1.0000'; subs 1
new gcap_accumulates; glob 2.5; run a; planned 30000001 3600; run a; rc 1; has '^PLANNED unit=u1 .*billing=1280'; out 'billed 1.2800 \+ outstanding 0.0000 \+ this chunk 1.2800'; subs 1
new gcap_unknown; echo "DONE unit=z n=1 job=1 elapsed_s=3600 out=o" > "$X/w/streams/old.log"; glob 40; run a; rc 1; out 'no billing figure'; subs 0
new gcap_unknown_set; echo "DONE unit=z n=1 job=1 elapsed_s=3600 out=o" > "$X/w/streams/old.log"; glob 3 UNKNOWN_BILLING=2500; run a; rc 1; out 'billed 2.5000 '
new gcap_bad_file; echo "GLOBAL_CAP_GPUH=forty" > "$X/w/streams/global.env"; run a; rc 1; out 'bad line in global.env'; subs 0
new gcap_no_key; echo "# empty" > "$X/w/streams/global.env"; run a; rc 1; out 'no GLOBAL_CAP_GPUH'; subs 0
new gcap_required; echo REQUIRE_GLOBAL_CAP=1 >> "$X/w/streams/a.env"; run a; rc 1; out 'there is no .*global.env'; subs 0
new gcap_absent; run a; rc 0; subs 1
new gcap_lock_held; glob 40; mkdir "$X/w/streams/global.lock"; echo "$$ $HOSTN" > "$X/w/streams/global.lock/owner"; run a; rc 0; out 'global cap lock held'; subs 0; hasnt '^REPORT'
bash -c 'exit 0' & DEADPID=$!; wait $DEADPID
echo "$DEADPID $HOSTN" > "$X/w/streams/global.lock/owner"; run a; rc 0; subs 1
new gcap_all; glob 40; OUT=$(envrun /bin/bash "$TICK" --all 2>&1); RC=$?; rc 0; nout '@@STREAM global'; nout 'ignoring'; subs 1
run global; rc 2; subs 1

# ---- per-prefix caps: em_* and f1_* each over their own logs
pfx() { printf '%s\n' "$@" > "$X/w/streams/global.env"; }
used() { printf 'DONE unit=z n=1 job=1 elapsed_s=%s out=o billing=1000\n' "$2" > "$X/w/streams/$1.log"; }   # name seconds
two() { rm "$X"/w/streams/a.*; stream em_a40 gpuA40x4-interactive; unit em_a40 m1; stream f1_s0 gpuA100x4-interactive; unit f1_s0 record; }
new pfx_em_under; two; pfx GLOBAL_CAP_GPUH_em=40 GLOBAL_CAP_GPUH_f1=46; used f1_old 360000; used p1 360000
LOG=$X/w/streams/em_a40.log; run em_a40; rc 0; has '^SUBMIT unit=m1 n=1'; args 1 ',CN_CAP_LEFT_GPUH=40.0000,CN_GPUH_PER_H=1.0000 '
new pfx_em_over; two; pfx GLOBAL_CAP_GPUH_em=40 GLOBAL_CAP_GPUH_f1=46; used em_old 140500
LOG=$X/w/streams/em_a40.log; run em_a40; rc 1; has '^REPORT unit=m1 .*billed 39.0278 .*> GLOBAL_CAP_GPUH_em=40: not submitting'; subs 0
LOG=$X/w/streams/f1_s0.log; run f1_s0; rc 0; has '^SUBMIT unit=record n=1'; args 1 ',CN_CAP_LEFT_GPUH=46.0000,CN_GPUH_PER_H=2.0000 '
new pfx_f1_over; two; pfx GLOBAL_CAP_GPUH_em=40 GLOBAL_CAP_GPUH_f1=46; used f1_old 160000
LOG=$X/w/streams/f1_s0.log; run f1_s0; rc 1; has '^REPORT unit=record .*billed 44.4444 .*this chunk 2.0000 GPU-h > GLOBAL_CAP_GPUH_f1=46'; subs 0
[ ! -e "$X/w/streams/global.lock" ] && ok || bad "global lock left"
LOG=$X/w/streams/em_a40.log; run em_a40; rc 0; subs 1
new pfx_f1_left; two; pfx GLOBAL_CAP_GPUH_f1=46; used f1_old 36000
LOG=$X/w/streams/f1_s0.log; run f1_s0; rc 0; args 1 ',CN_CAP_LEFT_GPUH=36.0000,CN_GPUH_PER_H=2.0000 '
# another stream of the prefix with a job outstanding is reserved
new pfx_outstanding; two; stream f1_s0fk gpuH200x8-interactive; unit f1_s0fk forks; pfx GLOBAL_CAP_GPUH_f1=7
run f1_s0fk; rc 0; LOG=$X/w/streams/f1_s0.log; run f1_s0; rc 1; has 'outstanding 6.0000 \+ this chunk 2.0000 GPU-h > GLOBAL_CAP_GPUH_f1=7'
# the plain cap still covers all logs, and the tighter cap is the one exported
new pfx_and_all; two; pfx GLOBAL_CAP_GPUH=50 GLOBAL_CAP_GPUH_f1=46; used p1 90000
LOG=$X/w/streams/f1_s0.log; run f1_s0; rc 0; args 1 ',CN_CAP_LEFT_GPUH=25.0000,'
# no cap applies: submits without figures, unless the stream requires a cap
new pfx_none; two; pfx GLOBAL_CAP_GPUH_em=40; run f1_s0; rc 0; subs 1; grep -q CN_CAP "$X/sbatch_args" && bad "figures exported" || ok
new pfx_required; two; pfx GLOBAL_CAP_GPUH_em=40; echo REQUIRE_GLOBAL_CAP=1 >> "$X/w/streams/f1_s0.env"
LOG=$X/w/streams/f1_s0.log; run f1_s0; rc 1; has 'no cap for stream f1_s0'; subs 0
new pfx_stale_env; run a CN_CAP_LEFT_GPUH=999 CN_GPUH_PER_H=9; rc 0; grep -q CN_CAP "$X/job_env" && bad "stale cap env reached the job" || ok

# ---- --all
new all; stream b gpuA100x4-interactive; unit b v1; : > "$X/w/streams/bad.name.env"; run a; finish 30000001 FAILED 1 1:0 x
OUT=$(envrun /bin/bash "$TICK" --all 2>&1); RC=$?; rc 0; out '^@@STREAM a$'; out '^@@END a 1$'; out '^@@END b 0$'; out 'ignoring .*bad.name.env'; subs 2
new all_none; rm "$X"/w/streams/*.env; OUT=$(envrun /bin/bash "$TICK" --all 2>&1); RC=$?; rc 0; out 'no streams'
# with timeout(1) on PATH (Delta: coreutils 8.32), each stream runs under timeout -k 10 <s>
new all_timeout; mkdir -p "$T/tmo"; printf '#!/bin/bash\necho "$*" >> $X/tmo_args\nshift 3\nexec "$@"\n' > "$T/tmo/timeout"; chmod +x "$T/tmo/timeout"
OUT=$(env X="$X" FAKE_HEAD=$SHA PATH="$T/tmo:$T/bin:$PATH" W="$X/w" REPO="$X/repo" STREAM_TIMEOUT_S=77 /bin/bash "$TICK" --all 2>&1); RC=$?
rc 0; out '^@@END a 0$'; subs 1; grep -q '^-k 10 77 bash .*stream_tick.sh a$' "$X/tmo_args" && ok || bad "timeout args: $(cat "$X/tmo_args")"

# ---- P1 converter
p1log() {   # the shape of the live log: blocking-driver SUBMITs without a job id, then TICK lines
  cat > "$X/repo/results/cloud/p1_chunks.log" <<EOF
START time=2026-12-22T14:00:00 sha=$SHA one_shot=1 chunk_script_sha256=x driver_sha256=y
SUBMIT model=8b n=1 time=2026-12-22T14:00:00 used_s=0
PLANNED model=8b n=1 job=25601892 state=FAILED exit=75:0 sbatch_exit=NA elapsed_s=3107 out=results/cloud/cn-p1-8b-25601892.out resolved_by=main
SUBMIT model=8b n=2 time=2026-12-22T15:33:30 used_s=3107
PLANNED model=8b n=2 job=25602684 state=FAILED exit=75:0 sbatch_exit=75 elapsed_s=3110 out=results/cloud/cn-p1-8b-25602684.out
EXIT time=x one_shot after model=8b n=2
REPORT model=none time=x HEAD mismatch
PREP model=8b n=3 time=2026-12-22T16:00:00 t=1 used_s=6217
SUBMIT model=8b n=3 job=25603000 time=2026-12-22T16:00:00 used_s=6217
EOF
  echo "CANCELLED by 5|0" > "$X/batch_25560859"; echo "CANCELLED by 5|100" > "$X/batch_25560860"
  echo x > "$X/w/p1_chunks/job_p1_fp32_chunk.slurm"
}
conv() { OUT=$(envrun ACCT=acc /bin/bash "$CONV" "$@" 2>&1); RC=$?; }
new conv; rm "$X"/w/streams/*; p1log; before=$(shasum -a 256 "$X/repo/results/cloud/p1_chunks.log")
conv "$X/w/streams"; rc 1; out 'refusing'; [ -z "$(ls "$X/w/streams")" ] && ok || bad "wrote into streams"
conv "$X/conv"; rc 0; LOG=$X/conv/p1.log
count '^SUBMIT unit=p1_8b ' 3; hasnt 'model=|^PREP'; has '^SUBMIT unit=p1_8b n=1 .*job=25601892 out=results/cloud/cn-p1-8b-25601892.out$'
has '^SUBMIT unit=p1_8b n=3 job=25603000 .* out=results/cloud/cn-p1-8b-25603000.out$'
grep -q $'^p1_4b\t.*\tMODEL=4b\t5\t28700\t' "$X/conv/p1.queue" && ok || bad "4b line"
grep -qx ENABLED=0 "$X/conv/p1.env" && ok || bad "not held"
[ "$(shasum -a 256 "$X/repo/results/cloud/p1_chunks.log")" = "$before" ] && ok || bad "source log changed"
conv "$X/conv"; rc 1; out 'already exists'
cp "$X"/conv/p1.* "$X/w/streams/"; LOG=$X/w/streams/p1.log
run p1; rc 0; out '^HELD'; subs 0
sed -i.bak 's/^ENABLED=0/ENABLED=1/' "$X/w/streams/p1.env"
echo "25603000|cn-p1-8b|FAILED|3000|75:0" >> "$X/jobs"; echo "$PL" > "$X/repo/results/cloud/cn-p1-8b-25603000.out"
run p1; rc 0; has '^PLANNED unit=p1_8b n=3 job=25603000'; has '^SUBMIT unit=p1_8b n=4 job=30000001 .*used_s=9217'
args 1 "--job-name=cns.p1.p1_8b .*--export=ALL,MODEL=8b,EXPECT_SHA=$SHA .*/w/p1_chunks/job_p1_fp32_chunk.slurm$"
finish 30000001 COMPLETED 900 0:0 "rows 158160"; : > "$X/repo/results/behavior_p1audit_8b_fp32.csv"
echo "later line" >> "$X/repo/results/cloud/p1_chunks.log"      # the old controller wrote again
run p1; rc 1; has '^DONE unit=p1_8b n=4'; has '^REPORT unit=- .*guard file'; subs 1
new conv_open; p1log; sed -i.bak '$d' "$X/repo/results/cloud/p1_chunks.log"; conv "$X/conv"; rc 1; out 'unresolved PREP'; [ ! -e "$X/conv/p1.env" ] && ok || bad "wrote"
new conv_jobless; p1log; echo "SUBMIT model=4b n=1 time=x used_s=0" >> "$X/repo/results/cloud/p1_chunks.log"; conv "$X/conv"; rc 1; out 'without a job id'
new conv_batch; p1log; echo "PENDING|0" > "$X/batch_25560859"; conv "$X/conv"; rc 1; out 'not readably CANCELLED'

# ---- Mac loop with a fake ssh
mkdir -p "$T/mac"
cat > "$T/mac/ssh" <<'S'
#!/bin/bash
for a; do cmd=$a; done
echo "$*" >> $M/args; printf '%s' "$cmd" > $M/cmd
echo x >> $M/n; k=$(sed -n "$(wc -l < $M/n | tr -d ' ')p" $M/plan)
sec() { printf '@@STREAM %s\n%s\n@@END %s %s\n' "$1" "$2" "$1" "$3"; }
case $k in
  down) echo "Permission denied (keyboard-interactive)." >&2; exit 255 ;;
  ok) sec a "WAIT unit=u1" 0; sec b "WAIT unit=v1" 0 ;;
  repA) sec a "REPORT unit=u1 boom" 1; sec b "FINISHED time=1 units=v1" 0 ;;
  finA) sec a "FINISHED time=2 units=u1" 0; sec b "FINISHED time=1 units=v1" 0 ;;
  cut) printf '@@STREAM a\nREPORT unit=u1 half\n'; exit 255 ;;
  tmo) sec a "" 124 ;;
  broken) echo "bash: no such file" >&2; exit 127 ;;
  noenv) echo "env.sh: No such file or directory" >&2; exit 1 ;;
  hang) exec /bin/sleep 30 ;;
esac
S
printf '#!/bin/bash\necho "$*" >> $M/alerts\n' > "$T/mac/osascript"
chmod +x "$T"/mac/*
mac() {   # ssh plan
  M=$T/mac; : > "$M/args"; : > "$M/n"; : > "$M/alerts"; rm -f "$M/log"; printf '%s\n' "$@" > "$M/plan"; LOG=$M/log
  OUT=$(env M="$M" BUDGET=0 LEDGER_SYNC=0 LOG="$M/log" CYCLES=$# INTERVAL=0 TIMEOUT_S="${TMO:-20}" PATH="$M:$PATH" /bin/bash "$R/scripts/stream_tick_mac.sh" 2>&1); RC=$?; }
alerts() { local n; n=$(grep -c -- "$1" "$T/mac/alerts"); [ "$n" = "$2" ] && ok || bad "alerts /$1/ $n != $2: $(cat "$T/mac/alerts")"; }
NAME=mac_alerts; mac ok repA repA finA finA; rc 0
alerts 'Stream a stopped' 1; alerts 'Stream b FINISHED' 1; alerts 'Stream a FINISHED' 1; alerts . 3
has '^20..-..-..T..:..:.. REPORT unit=u1 boom'
[ "$(wc -l < "$T/mac/args" | tr -d ' ')" = 5 ] && ok || bad "one ssh per cycle"
grep -q -- "-o BatchMode=yes .*delta bash -lc 'source /work/hdd/bkfk/sbhandari6/.*/cloud/delta/env.sh && bash \$W/stream_ctl/stream_tick.sh --all'$" "$T/mac/args" && ok || bad "ssh command: $(head -1 "$T/mac/args")"
NAME=mac_rereport; mac repA ok repA; alerts 'Stream a stopped' 2
NAME=mac_down; mac down down ok ok; alerts 'DOWN' 1; alerts 'is back' 1; alerts . 2
NAME=mac_cut; mac cut ok; alerts 'stopped' 0; alerts DOWN 1; alerts 'is back' 1
NAME=mac_timeout; mac tmo; alerts . 0; has 'timed out on Delta'
NAME=mac_broken; mac broken broken; alerts 'cannot run' 1
NAME=mac_noenv; mac noenv noenv; alerts 'cannot run' 1; alerts DOWN 0
NAME=mac_hang; TMO=1; mac hang ok; has 'ssh exit 143\)'; TMO=20

# a batch stream: one long chunk, reserved whole, beside a 1 h interactive stream under the same prefix cap
NAME=batch_long; new batch_long
stream f_l gpuA40x4 TIME=36:00:00 GPUS=2 MEM=120g CPUS=16 REQUIRE_GLOBAL_CAP=1; unit f_l u1 2 259200; LOG=$X/w/streams/f_l.log
stream f_i gpuA40x4-interactive GPUS=2 MEM=120g CPUS=16; unit f_i u1
echo "GLOBAL_CAP_GPUH_f=46" > "$X/w/streams/global.env"
echo "30009999 other PENDING gpuA40x4" >> "$X/queue"             # someone else's name on the batch partition: no slot rule
run f_l; rc 0; subs 1; args 1 '--partition=gpuA40x4 .*--time=36:00:00'; has '^PREP .*billing_est=1000 chunk_s=129600$'
args 1 'CN_RESERVED_GPUH=0.0000,CN_CAP_LEFT_GPUH=46.0000,CN_GPUH_PER_H=1.0000 '
LOG=$X/w/streams/f_i.log; run f_i; rc 0; subs 2                  # 46 - 36 reserved = 10 left for the 2.0 GPU-h chunk
args 2 'CN_RESERVED_GPUH=36.0000,CN_CAP_LEFT_GPUH=10.0000,CN_GPUH_PER_H=2.0000 '; hasnt 'chunk_s='
NAME=batch_1h; new batch_1h; stream b gpuA40x4 TIME=1:00:00; unit b u1; LOG=$X/w/streams/b.log; run b; rc 0; has '^PREP .* chunk_s=3600$'
# an outstanding SUBMIT without a PREP line still reserves one hour; the plain cap's other streams are not in RESERVED
NAME=no_prep; new no_prep; stream f_i gpuA40x4-interactive GPUS=2 MEM=120g CPUS=16; unit f_i u1; stream em_x gpuA40x4-interactive
echo "SUBMIT unit=u1 n=1 job=30000050 time=x out=o billing=2000" > "$X/w/streams/f_old.log"
echo "PREP unit=m n=1 time=x t=1 used_s=0 billing_est=2000" > "$X/w/streams/em_x.log"
printf 'GLOBAL_CAP_GPUH=20\nGLOBAL_CAP_GPUH_f=46\n' > "$X/w/streams/global.env"; LOG=$X/w/streams/f_i.log; run f_i; rc 0
args 1 'CN_RESERVED_GPUH=2.0000,CN_CAP_LEFT_GPUH=16.0000,'
NAME=batch_cap; new batch_cap; stream f_l gpuA40x4 TIME=36:00:00 GPUS=2 MEM=120g CPUS=16; unit f_l u1 2 259200; LOG=$X/w/streams/f_l.log
echo "GLOBAL_CAP_GPUH_f=35.9" > "$X/w/streams/global.env"; run f_l; rc 1; subs 0; has 'this chunk 36.0000 GPU-h > GLOBAL_CAP_GPUH_f=35.9'
NAME=batch_total; new batch_total; stream f_l gpuA40x4 TIME=36:00:00; unit f_l u1 2 129599; LOG=$X/w/streams/f_l.log
run f_l; rc 1; subs 0; has 'one chunk would pass'
for t in "" TIME=49:00:00 TIME=0:00:00 TIME=36:30:00 TIME=36; do
  NAME="batch_time_$t"; new batch_time; stream b gpuA40x4 $t; unit b u1; LOG=$X/w/streams/b.log; run b; rc 1; subs 0; has 'needs TIME='
done
NAME=batch_other; new batch_other; stream b gpuA100x4 TIME=4:00:00; unit b u1; LOG=$X/w/streams/b.log; run b; rc 1; subs 0; has 'not \*-interactive'

# the real remote command against the stubs
NAME=mac_real; new mac_real; stream b gpuA100x4-interactive; unit b v1; mkdir -p "$X/repo/cloud/delta" "$X/w/stream_ctl"
cp "$TICK" "$X/w/stream_ctl/"; echo "export W=$X/w REPO=$X/repo" > "$X/repo/cloud/delta/env.sh"
M=$T/mac; : > "$M/alerts"; rm -f "$M/log"; LOG=$M/log
printf '#!/bin/bash\nfor a; do cmd=$a; done\nexec /bin/bash -c "$cmd"\n' > "$M/ssh.real"; chmod +x "$M/ssh.real"; mkdir -p "$M/real"; cp "$M/ssh.real" "$M/real/ssh"; cp "$M/osascript" "$M/real/"
OUT=$(env M="$M" BUDGET=0 LEDGER_SYNC=0 X="$X" FAKE_HEAD=$SHA DELTA_REPO="$X/repo" LOG="$M/log" CYCLES=1 INTERVAL=0 HOME="$X" PATH="$M/real:$T/bin:$PATH" /bin/bash "$R/scripts/stream_tick_mac.sh" 2>&1); RC=$?
rc 0; has '@@END a 0'; has '@@END b 0'

echo "passed $PASS failed $FAIL"
[ "$FAIL" -eq 0 ]
