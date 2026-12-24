#!/bin/bash
# Stub test of cloud/delta/mech_submit.sh, job_mech_stageA.slurm and dryrun_cpu.sh's mech profile: fake sbatch / squeue
# / sacct / git / python3 / module / srun in a temp dir; nothing leaves this machine and no model runs.
# Run: bash scripts/test_mech_submit.sh        (ROOT=<tree> tests another copy of the code)
set -u
R=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
T=$(mktemp -d "${TMPDIR:-/tmp}/mechsub.XXXXXX") || exit 1
T=$(cd "$T" && pwd -P)
trap 'rm -rf "$T"' EXIT
SUB=$R/cloud/delta/mech_submit.sh
JOBSRC=$R/cloud/delta/job_mech_stageA.slurm
SHA=0123456789012345678901234567890123456789
OSHA=9999999999999999999999999999999999999999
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
case "$*" in *%l*) echo "${FAKE_TL:-04:00:00}" ;; *) cat "$X/squeue" ;; esac
S
cat > "$T/bin/sbatch" <<'S'
#!/bin/bash
echo "$*" >> "$X/sbatch_args"
[ -z "${FAKE_SB_FAIL:-}" ] || exit 1
echo $((900 + $(wc -l < "$X/sbatch_args")))
S
cat > "$T/bin/sha256sum" <<'S'
#!/bin/bash
exec shasum -a 256 "$@"
S
chmod +x "$T"/bin/*

ok() { PASS=$((PASS + 1)); }
bad() { FAIL=$((FAIL + 1)); echo "FAIL [$NAME] $1"; echo "--- rc=$RC"; echo "$OUT" | tail -n 30; }
rc() { [ "$RC" = "$1" ] && ok || bad "rc $RC != $1"; }
out() { grep -Eq -- "$1" <<< "$OUT" && ok || bad "output lacks /$1/"; }
subs() { local n; n=$(wc -l < "$X/sbatch_args" | tr -d ' '); [ "$n" = "$1" ] && ok || bad "sbatch calls $n != $1"; }
args() { grep -Eq -- "$1" "$X/sbatch_args" && ok || bad "sbatch lacks /$1/: $(cat "$X/sbatch_args")"; }
refused() { rc 1; subs 0; out "REFUSED: .*$1"; }
job() { printf '%s|%s|%s|%s|%s|%s|%s|%s\n' "$@" >> "$X/sacct"; }
tres() { echo "billing=$1,cpu=8,gres/gpu=$2,mem=60G,node=1"; }

record() {   # [ok] [sha] [job_script_sha] [models]
  local j; j=$(shasum -a 256 "$C/cloud/delta/job_mech_stageA.slurm" | cut -d' ' -f1)
  printf '{\n "jobname": "job_mech_stageA",\n "sha": "%s",\n "job_script_sha": "%s",\n "models": "%s",\n "ok": %s,\n}\n' \
    "${2:-$SHA}" "${3:-$j}" "${4-qwen,llama}" "${1:-true}" > "$REC"
}
gstate() {   # level [month] [epoch] [total] [cap]
  mkdir -p "$X/w/budget"
  printf 'LEVEL=%s\nTOTAL=%s\nCAP=%s\nMONTH=%s\nEPOCH=%s\n' "$1" "${4:-14.1}" "${5:-270}" "${2:-$(date +%Y-%m)}" \
    "${3:-$(date +%s)}" > "$X/w/budget/guard_state"
}
new() {
  NAME=$1; X=$T/x; rm -rf "$X"; C=$X/w/repo_mech/collusion-neurons
  mkdir -p "$C/cloud/delta" "$X/w/mech" "$X/w/dryrun"
  : > "$X/sacct"; : > "$X/squeue"; : > "$X/sbatch_args"
  cp "$JOBSRC" "$C/cloud/delta/"
  REC=$X/w/dryrun/job_mech_stageA_$SHA.json; record
  gstate OK
}
run() {   # [VAR=val ...] -- mech_submit args
  local e=(); while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  OUT=$(env X="$X" W="$X/w" HF_HOME="$X/hf" FAKE_HEAD="$SHA" PATH="$T/bin:$PATH" ${e[@]+"${e[@]}"} /bin/bash "$SUB" "$@" 2>&1); RC=$?
}

# ---------------------------------------------------------------- submitter
new pass
run -- $SHA; rc 0; subs 1; out 'SUBMITTED mech_stageA job=901 reservation 4.0000 GPU-h, spent before 0.0000 of 4.3'
args '--partition=gpuA40x4 --account=bkfk-delta-gpu --gpus-per-node=1 --mem=60g --cpus-per-task=8 --time=08:00:00 --job-name=mech_stageA'
args "MECH_SPENT_GPUH=0.0000,REPO=$C cloud/delta/job_mech_stageA.slurm"
args "EXPECT_SHA=$SHA"
grep -q "job=901 reservation_gpuh=4.0000 spent_gpuh=0.0000 sha=$SHA" "$X/w/mech/submit.log" && ok || bad "submit.log"
[ ! -e "$X/w/mech/submit.lock" ] && ok || bad "lock left"

new bad_sha; run -- abc; refused "40-hex"
new stop_file; : > "$X/w/mech/STOP"; run -- $SHA; refused "STOP exists"
new head; run FAKE_HEAD=$OSHA -- $SHA; refused "worktree HEAD"
new dirty; run DIRTY_TRACKED=" M x" -- $SHA; refused "dirty"
new dirty_new; run DIRTY_NEW="?? src/x" -- $SHA; refused "dirty"
new no_record; rm "$REC"; run -- $SHA; refused "no dry-run record"
new record_failed; record false; run -- $SHA; refused "did not pass"
new record_sha; record true $OSHA; run -- $SHA; refused "another sha"
new record_job; record true $SHA deadbeef; run -- $SHA; refused "for another cloud"
new record_model; record true $SHA "" qwen; : ; record true "$SHA" "$(shasum -a 256 "$C/cloud/delta/job_mech_stageA.slurm" | cut -d' ' -f1)" qwen; run -- $SHA; refused "both models"
new done_file; mkdir -p "$C/results/cloud/mech_stageA"; : > "$C/results/cloud/mech_stageA/explore_mech_stageA_llama.json"; run -- $SHA; refused "one run only"
new qwen_done_only; mkdir -p "$C/results/cloud/mech_stageA"; : > "$C/results/cloud/mech_stageA/explore_mech_stageA_qwen.json"; run -- $SHA; rc 0
new cost_stop; mkdir -p "$C/results/cloud/mech_stageA"; : > "$C/results/cloud/mech_stageA/STOP_PROJECTION.json"; run -- $SHA; refused "cost gate"
new guard_missing; rm "$X/w/budget/guard_state"; run -- $SHA; refused "no monthly budget guard state"
new guard_old; gstate OK "" $(($(date +%s) - 3700)); run -- $SHA; refused "stale"
new guard_month; gstate OK 2001-01; run -- $SHA; refused "stale"
new guard_warn; gstate WARN; run -- $SHA; refused "not OK"
new guard_stop; gstate STOP; run -- $SHA; refused "not OK"
new guard_unknown; gstate UNKNOWN; run -- $SHA; refused "not OK"
new guard_cap; gstate OK "" "" 267.0 270; run -- $SHA; refused "would pass the guard"
new guard_at_cap; gstate OK "" "" 266.0 270; run -- $SHA; rc 0
new guard_nototal; gstate OK "" "" x 270; run -- $SHA; refused "no readable TOTAL"
new sacct_fail; run SACCT_FAIL=1 -- $SHA; refused "sacct failed"
new squeue_fail; run SQUEUE_FAIL=1 -- $SHA; refused "squeue failed"
new queued; echo '5|mech_stageA' > "$X/squeue"; run -- $SHA; refused "already pending or running"
# 3600 s at 500 = 0.5 GPU-h spent -> 3.8 left = 456 min
new spent; job 1 mech_stageA COMPLETED 3600 480 "$(tres 500 1)" "" 0:0; run -- $SHA; rc 0; out 'spent before 0.5000'; args '--time=07:36:00'; args 'MECH_SPENT_GPUH=0.5000'
new other_jobs; job 1 mm_full_olmo7b COMPLETED 36000 600 "$(tres 500 1)" "" 0:0; run -- $SHA; rc 0; out 'spent before 0.0000'
new floor; job 1 mech_stageA COMPLETED 3600 480 "$(tres 100 1)" "" 0:0; run -- $SHA; out 'spent before 0.5000'
new nearly_spent; job 1 mech_stageA COMPLETED 29520 480 "$(tres 500 1)" "" 0:0; run -- $SHA; refused "only 24 min left"
new logged_only; echo "t job=77 reservation_gpuh=4.0000 spent_gpuh=0 sha=$SHA" > "$X/w/mech/submit.log"; run -- $SHA; rc 0; out 'spent before 4.0000'; args '--time=00:36:00'
new prior_failed; job 1 mech_stageA FAILED 100 480 "$(tres 500 1)" "" 1:0; run -- $SHA; refused "ended badly"
new prior_cost; job 1 mech_stageA FAILED 100 480 "$(tres 500 1)" "" 3:0; run -- $SHA; refused "ended badly"
new prior_nosite; job 1 mech_stageA FAILED 100 480 "$(tres 500 1)" "" 6:0; run -- $SHA; refused "ended badly"
new cleared; job 1 mech_stageA FAILED 100 480 "$(tres 500 1)" "" 1:0; echo "CLEARED job=1 ok" > "$X/w/mech/submit.log"; run -- $SHA; rc 0
new resume_same; job 1 mech_stageA FAILED 100 480 "$(tres 500 1)" "" 75:0; echo "t job=1 reservation_gpuh=4 spent_gpuh=0 sha=$SHA" > "$X/w/mech/submit.log"; run -- $SHA; rc 0; subs 1
new resume_other; job 1 mech_stageA FAILED 100 480 "$(tres 500 1)" "" 75:0; echo "t job=1 reservation_gpuh=4 spent_gpuh=0 sha=$OSHA" > "$X/w/mech/submit.log"; run -- $SHA; refused "resumes the same sha"
new sb_fail; run FAKE_SB_FAIL=1 -- $SHA; rc 1; out "sbatch gave no job id"

# ---------------------------------------------------------------- job script (stubbed python)
cat > "$T/bin/module" <<'S'
#!/bin/sh
exit 0
S
cat > "$T/bin/srun" <<'S'
#!/bin/bash
echo "$*" >> "$X/srun_args"
sleep "${PY_SLEEP:-0}"
exit "${PY_RC:-0}"
S
cat > "$T/bin/python3" <<'S'
#!/bin/bash
cat >/dev/null
exit "${CHECK_RC:-0}"
S
chmod +x "$T"/bin/*
jobrun() {   # [VAR=val ...]
  mkdir -p "$X/w/venv/bin"; printf ':\n' > "$X/w/venv/bin/activate"; : > "$X/srun_args"
  OUT=$(cd "$C" && env X="$X" W="$X/w" HF_HOME="$X/hf" REPO="$C" FAKE_HEAD="$SHA" EXPECT_SHA=$SHA MECH_SPENT_GPUH=0.5000 \
        SLURM_JOB_ID=42 PATH="$T/bin:$PATH" "$@" /bin/bash "$C/cloud/delta/job_mech_stageA.slurm" 2>&1); RC=$?
}
LJ() { cat "$C/results/cloud/mech_stageA/ledger_jobs.csv" 2>/dev/null; }
new job_ok; jobrun; rc 0; out 'LEDGER job=42 study=mech_stageA .*spent_before_gpuh=0.5000 rc=0'
grep -q -- '-B src/mech_stageA.py run --max-minutes 230' "$X/srun_args" && ok || bad "max-minutes: $(cat "$X/srun_args")"
LJ | grep -Eq "^42,$SHA,[^,]+,[0-9]+,0\.[0-9]{4},0.5000,0$" && ok || bad "ledger row: $(LJ)"
new job_charge; jobrun PY_SLEEP=4; rc 0
LJ | awk -F, 'NR == 2 {exit !($4 >= 4 && $5 == sprintf("%.4f", $4 * 0.5 / 3600) && $5 + 0 > 0)}' && ok || bad "charged is not 0.5 per wall hour: $(LJ)"
for c in 75 3 6 1; do new job_rc$c; jobrun PY_RC=$c; rc $c; out "rc=$c"; LJ | grep -q ",0.5000,$c\$" && ok || bad "ledger rc $c"; done
new job_check_fail; jobrun CHECK_RC=1; rc 1; [ ! -s "$X/srun_args" ] && ok || bad "ran after a failed check"
new job_sha; jobrun FAKE_HEAD=$OSHA; rc 1; out "EXPECT_SHA"
new job_dirty; jobrun DIRTY_NEW=" M src/x"; rc 1; out "uncommitted"
new job_short; jobrun FAKE_TL=20:00; rc 1; out "under 30 min"

# ---------------------------------------------------------------- dry-run profile (a real git checkout, fake python)
REALGIT=$(PATH=${PATH#"$T/bin:"} command -v git); REALPY=$(command -v python3)
mkdir -p "$T/dbin"
cp "$T/bin/module" "$T/bin/sha256sum" "$T/dbin/"; printf '#!/bin/sh\nexit 0\n' > "$T/dbin/srun"
cat > "$T/dbin/jobpython" <<S
#!/bin/bash
case "\$*" in
  *compile.py*|*imports.py*) exec $REALPY "\$@" ;;
  *"b8p0_lib as L"*) echo "org/\${@: -1} $(printf 'a%.0s' $(seq 40))" ;;
  "-B - "*AutoModel*) cat >/dev/null; [ -z "\${FAKE_META_FAIL:-}" ] || { echo off-loaded; exit 1; }; echo fits ;;
  "-B -"|"-B - "*) cat > "\$X/heredoc"; [ -z "\${FAKE_HEREDOC_FAIL:-}" ] || exit 1 ;;
  *"mech_stageA.py check"*) [ -z "\${FAKE_CHECK_FAIL:-}" ] || { echo "items differ"; exit 1; }; echo checked ;;
  *) echo unexpected "\$@"; exit 1 ;;
esac
S
chmod +x "$T"/dbin/*
dnew() {
  NAME=$1; X=$T/d; rm -rf "$X"; C=$X/w/repo/collusion-neurons; HF=$X/hf
  mkdir -p "$C/cloud/delta" "$C/src" "$C/results" "$X/w/venv/bin" "$HF/hub"
  printf 'export PATH="%s:$PATH"\n' "$X/w/venv/bin" > "$X/w/venv/bin/activate"; cp "$T/dbin/jobpython" "$X/w/venv/bin/python3"
  cp "$JOBSRC" "$C/cloud/delta/"; echo 'W=unused' > "$C/cloud/delta/env.sh"
  echo 'import json' > "$C/src/mech_stageA.py"
  for f in explore_e7e_qwen explore_e4d_qwen explore_e4d_llama; do : > "$C/results/$f.csv"; done
  for m in qwen llama; do
    d=$HF/hub/models--org--$m/snapshots/$(printf 'a%.0s' $(seq 40)); mkdir -p "$d"
    : > "$d/config.json"; : > "$d/tokenizer_config.json"; : > "$d/model.safetensors"
  done
}
dry() {   # [VAR=val ...]
  (cd "$C" && $REALGIT init -q . && $REALGIT add -A && $REALGIT -c user.email=t@t -c user.name=t commit -qm x)
  H=$($REALGIT -C "$C" rev-parse HEAD)
  REC=$X/w/dryrun/job_mech_stageA_$H.json
  OUT=$(env X="$X" W="$X/w" HF_HOME="$X/hf" PATH="$T/dbin:$(dirname "$REALGIT"):/usr/bin:/bin" "$@" /bin/bash \
        "$R/cloud/delta/dryrun_cpu.sh" "$C/cloud/delta/job_mech_stageA.slurm" "$H" 2>&1); RC=$?
}
rj() { grep -qxF -- "$1" "$REC" 2>/dev/null && ok || bad "record lacks line: $1"; }
dnew dry_ok; dry; rc 0; rj ' "ok": true,'; rj ' "models": "qwen,llama",'; out '\[pass\] mech_stageA.py check'
grep -q 'assert_snapshot' "$X/heredoc" && ok || bad "job heredoc not run"
dnew dry_check; dry FAKE_CHECK_FAIL=1; rc 1; rj ' "ok": false,'
dnew dry_heredoc; dry FAKE_HEREDOC_FAIL=1; rc 1; rj ' "ok": false,'
dnew dry_meta; dry FAKE_META_FAIL=1; rc 1; rj ' "ok": false,'
dnew dry_weights; rm "$HF"/hub/models--org--llama/snapshots/*/model.safetensors; dry; rc 1; out '\[fail\] llama model files'
dnew dry_csv; rm "$C/results/explore_e7e_qwen.csv"; dry; rc 1; out '\[fail\] comparison CSVs'
dnew dry_done; mkdir -p "$C/results/cloud/mech_stageA"; : > "$C/results/cloud/mech_stageA/STOP_PROJECTION.json"; dry; rc 1; out '\[fail\] no cost-gate STOP'

echo "test_mech_submit: $PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
