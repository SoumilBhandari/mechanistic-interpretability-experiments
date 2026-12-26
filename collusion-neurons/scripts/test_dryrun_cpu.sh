#!/bin/bash
# Stub test of cloud/delta/dryrun_cpu.sh: a real git checkout in a temp dir with fake jobs, python, module and tools;
# nothing leaves this machine, no model runs.   bash scripts/test_dryrun_cpu.sh
set -u
R=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/dryrun-test.XXXXXX") || exit 1
T=$(cd "$T" && pwd -P)
trap 'rm -rf "$T"' EXIT
DRY=$R/cloud/delta/dryrun_cpu.sh
REALPY=$(command -v python3)
PASS=0; FAIL=0; NAME=""; OUT=""; RC=0
ok() { PASS=$((PASS + 1)); }
bad() { FAIL=$((FAIL + 1)); echo "FAIL [$NAME] $1"; echo "--- rc=$RC"; echo "$OUT" | tail -n 40; }
rc() { [ "$RC" = "$1" ] && ok || bad "rc $RC != $1"; }
out() { grep -Eq -- "$1" <<< "$OUT" && ok || bad "output lacks /$1/"; }
rj() { grep -qxF -- "$1" "$REC" 2>/dev/null && ok || bad "record lacks line: $1"; }
nofail() { grep -q '^\[fail\]' <<< "$OUT" && bad "unexpected fail: $(grep '^\[fail\]' <<< "$OUT")" || ok; }

mkdir -p "$T/bin"
printf '#!/bin/sh\nexit 0\n' > "$T/bin/module"; printf '#!/bin/sh\nexit 0\n' > "$T/bin/srun"; printf '#!/bin/sh\nexit 0\n' > "$T/bin/squeue"
# the job's python: heredocs and `-c` model lookups are faked, the import and compile checkers run for real
cat > "$T/bin/jobpython" <<S
#!/bin/bash
args="\$*"
case "\$args" in
  *compile.py*|*imports.py*) exec $REALPY "\$@" ;;
  "- "*p1-spec*) exec $REALPY "\$@" ;;
  *"inputs built"*effect_map_fit*) [ ! -e "\$X/realpy" ] || exec $REALPY "\$@"; [ -z "\${FAKE_FIT_FAIL:-}" ] || { echo "does not fit"; exit 1; }; [ -z "\${FAKE_FIT_FAIL:-}" ]; echo "fit \${@: -3}" >> "\$X/fits"; echo built ;;
  *"effect_map as M"*) echo "org/em-\${@: -1} $(printf 'a%.0s' $(seq 40))" ;;
  *"effect_map_unreserved.py verify"*) exec $REALPY "\$@" ;;
  *"effect_map.py check"*) [ -z "\${FAKE_CHECK_FAIL:-}" ] || { echo "items differ"; exit 1; }; echo checked ;;
  *"print(C.PINS"*) echo "org/pc-\${@: -1} $(printf 'a%.0s' $(seq 40))" ;;
  *"C.load_tokenizer"*) [ -z "\${FAKE_TOK_FAIL:-}" ] || { echo "chat template sha changed"; exit 1; }; echo ok ;;
  *resume_check.py*) [ -z "\${FAKE_RESUME_CRASH:-}" ] || { echo "would resume"; exit 1; }; [ ! -e "\$X/realpy" ] || exec $REALPY "\$@"; [ -z "\${FAKE_RESUME_FAIL:-}" ] || { echo "refusing to resume"; exit 1; }; echo "the runner would resume this checkpoint" ;;
  *"--dry"*) [ -z "\${FAKE_P1DRY_FAIL:-}" ] || { echo "bank sha differs"; exit 1; }; echo "[dry] p1audit" ;;
  *"multimodel_owntest as X"*) echo "org/m-\${@: -1} $(printf 'a%.0s' $(seq 40)) AutoModelForCausalLM 1" ;;
  *"mech_stageA.py check"*) [ -z "\${FAKE_MECH_FAIL:-}" ] || { echo "site missing"; exit 1; }; echo checked ;;
  *"b8p0_lib as L"*) echo "org/cq $(printf 'a%.0s' $(seq 40))" ;;
  *"--check"*) [ -z "\${FAKE_KILL:-}" ] || kill -9 "\$(cat "\$X/drypid")"; [ -z "\${FAKE_MMCHECK_FAIL:-}" ] || { echo "verdict ids differ"; exit 1; }; echo checked ;;
  "-B - "*AutoModel*) cat >/dev/null; [ -z "\${FAKE_META_FAIL:-}" ] || { echo off-loaded; exit 1; }; echo fits ;;
  "-B -"|"-B - "*) body=\$(cat); printf '%s\n' "\$body" >> "\$X/heredocs"; [ -z "\${FAKE_HEREDOC_FAIL:-}" ] || { echo IncompleteSnapshotError; exit 1; } ;;
  *) [ -z "\${FAKE_DRY_FAIL:-}" ] || { echo "wording sha differs"; exit 1; }; echo ok ;;
esac
S
# the Delta jobs use GNU sha256sum (-c, --status, stdin); macOS's own does not: the same interface over shasum
cat > "$T/bin/sha256sum" <<'S'
#!/bin/bash
args=(); for a in "$@"; do args+=("$a"); done
exec shasum -a 256 ${args[@]+"${args[@]}"}
S
chmod +x "$T"/bin/*

M=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
new() {   # job name: a checkout holding that fake job, a venv, an HF cache
  NAME=$1; X=$T/$1; J=${2:-job_multimodel_owntest}
  C=$X/w/repo/collusion-neurons; HF=$X/hf
  mkdir -p "$C/cloud/delta" "$C/src" "$C/scripts" "$C/data" "$X/w/venv_c/bin" "$X/w/venv/bin" "$HF/hub"
  : > "$X/heredocs"
  for v in venv venv_c; do
    printf 'export PATH="%s:$PATH"\n' "$X/w/$v/bin" > "$X/w/$v/bin/activate"
    cp "$T/bin/jobpython" "$X/w/$v/bin/python3"
  done
  cat > "$C/cloud/delta/$J.slurm" <<'S'
#!/bin/bash
: "${MODEL:?}" "${STAGE:?}" "${EXPECT_SHA:?}" "${W:?}" "${SLURM_JOB_ID:?}"
case $MODEL in m1|m2) ;; *) exit 1 ;; esac
python3 -B - "$MODEL" <<'PY'
print("job heredoc marker")
PY
S
  [ "$J" = job_multimodel_owntest ] || sed -i.bak 's/"${MODEL:?}" "${STAGE:?}" /"${CQ_SPENT_GPUH:?}" /; /^case /d' "$C/cloud/delta/$J.slurm"
  rm -f "$C/cloud/delta/$J.slurm.bak"
  echo 'W=unused' > "$C/cloud/delta/env.sh"
  printf 'import json\nimport helper\n' > "$C/src/multimodel_owntest.py"
  printf 'import os\n' > "$C/src/helper.py"
  cp "$C/src/multimodel_owntest.py" "$C/src/confirm_qwen.py"
  for m in m1 m2 cq; do
    local repo=org/m-$m; [ $m != cq ] || repo=org/cq
    d=$HF/hub/models--${repo//\//--}/snapshots/$M; mkdir -p "$d"
    : > "$d/config.json"; : > "$d/tokenizer_config.json"
    echo '{"weight_map": {"a.weight": "s1.safetensors", "b.weight": "s2.safetensors"}}' > "$d/model.safetensors.index.json"
    : > "$d/s1.safetensors"; : > "$d/s2.safetensors"
  done
  commit
}
commit() { ( cd "$X/w/repo" && { [ -d .git ] || git init -q; } && git add -A && git -c user.name=t -c user.email=t@t commit -qm x --allow-empty ); SHA=$(git -C "$X/w/repo" rev-parse HEAD); REC=$X/w/dryrun/${J}_$SHA.json; }
run() {   # [VAR=val ...] -- dryrun args
  local e=(); while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  OUT=$(env -u MODEL -u STAGE -u EXPECT_SHA -u SLURM_JOB_ID X="$X" W="$X/w" HF_HOME="$HF" TMPDIR="$T" PATH="$T/bin:$PATH" \
        ${e[@]+"${e[@]}"} /bin/bash "$DRY" "$@" 2>&1); RC=$?
}
job() { echo "$C/cloud/delta/$J.slurm"; }
failrec() { rc 1; rj ' "ok": false,'; grep -q "\[fail\] $1" <<< "$OUT" && ok || bad "no [fail] $1"; }

new pass
run -- "$(job)" "$SHA"; rc 0; nofail; rj ' "ok": true,'; rj " \"sha\": \"$SHA\","; rj ' "models": "m1,m2",'
rj " \"job_script_sha\": \"$(sha256sum "$(job)" | cut -d' ' -f1)\","; rj ' "jobname": "job_multimodel_owntest",'
grep -q 'job heredoc marker' "$X/heredocs" && grep -q 'device_count = lambda: 1' "$X/heredocs" && ok || bad "job heredoc not run with stubbed GPUs"
[ -z "$(git -C "$X/w/repo" status --porcelain)" ] && ok || bad "the dry run wrote into the checkout"
[ "$(ls "$X/w/dryrun" | wc -l | tr -d ' ')" = 1 ] && ok || bad "more than the record under W/dryrun"
$REALPY -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["ok"] is True and d["checks"]' "$REC" && ok || bad "record is not JSON"
run -- --jit-scratch "$(job)" "$SHA"; rc 0
run MODEL=m2 -- "$(job)" "$SHA"; rc 0; rj ' "models": "m2",'
# the same file fed to bash on stdin, as over ssh
NAME=stdin; OUT=$(env W="$X/w" HF_HOME="$HF" X="$X" TMPDIR="$T" PATH="$T/bin:$PATH" /bin/bash -s -- "$(job)" "$SHA" < "$DRY" 2>&1); RC=$?; rc 0; rj ' "ok": true,'

new stale_pass_is_replaced
run -- "$(job)" "$SHA"; rc 0
run FAKE_HEREDOC_FAIL=1 -- "$(job)" "$SHA"; failrec "m1 job version"; out IncompleteSnapshotError
new killed_run_leaves_no_old_pass
run -- "$(job)" "$SHA"; rc 0
# the dry run's own shell records its pid, then is killed from inside its --check step
OUT=$(env X="$X" W="$X/w" HF_HOME="$HF" TMPDIR="$T" PATH="$T/bin:$PATH" FAKE_KILL=1 \
      /bin/bash -c 'echo $$ > "$X/drypid"; exec /bin/bash "$0" "$@"' "$DRY" "$(job)" "$SHA" 2>&1); RC=$?
rc 137
rj ' "ok": false,'; rj ' "complete": false,'
new wrong_sha
run -- "$(job)" 1111111111111111111111111111111111111111; failrec "HEAD is EXPECT_SHA"
new short_sha
run -- "$(job)" abc; rc 1; out '40-hex'
new dirty_tracked
echo '# x' >> "$C/src/helper.py"; run -- "$(job)" "$SHA"; failrec "worktree clean"
new dirty_untracked
: > "$C/src/new.py"; run -- "$(job)" "$SHA"; failrec "worktree clean"
new job_edited
echo '# x' >> "$(job)"; run -- "$(job)" "$SHA"; failrec "job script is in the commit"
new bad_syntax_job
echo 'if then' >> "$(job)"; commit; run -- "$(job)" "$SHA"; failrec "bash -n"
# a module the interpreter cannot compile, reached only from inside a function: the import check alone would only warn
new compile_closure
printf 'def f():\n    import deep\n' >> "$C/src/helper.py"; printf 'x = (\n' > "$C/src/deep.py"; commit
run -- "$(job)" "$SHA"; failrec "compile import closure"; out 'deep.py'
new compile_closure_under_try
printf 'try:\n    import deep\nexcept Exception:\n    pass\n' >> "$C/src/helper.py"; printf 'x = (\n' > "$C/src/deep.py"; commit
run -- "$(job)" "$SHA"; failrec "compile import closure"
new compile_inline_heredoc
sed -i.bak 's/^print("job heredoc marker")/x = (/' "$(job)"; rm "$(job).bak"; commit
run -- "$(job)" "$SHA"; failrec "compile import closure"; out 'inline python 1'
new missing_import
echo 'import no_such_module_xyz' >> "$C/src/helper.py"; commit; run -- "$(job)" "$SHA"; failrec "imports"; out no_such_module_xyz
new missing_import_direct_lazy
printf 'def f():\n    import no_such_module_xyz\n' >> "$C/src/multimodel_owntest.py"; commit; run -- "$(job)" "$SHA"; failrec "imports"
new missing_name
echo 'from json import no_such_name' >> "$C/src/helper.py"; commit; run -- "$(job)" "$SHA"; failrec "imports"
new missing_lazy_indirect_only_warns
printf 'def f():\n    import no_such_module_xyz\n' >> "$C/src/helper.py"; commit; run -- "$(job)" "$SHA"; rc 0; out 'not fatal'
new missing_shard
rm "$HF"/hub/models--org--m-m2/snapshots/$M/s2.safetensors; run -- "$(job)" "$SHA"; failrec "m2 model files"
new missing_index
rm "$HF"/hub/models--org--m-m1/snapshots/$M/model.safetensors.index.json; run -- "$(job)" "$SHA"; failrec "m1 model files"
new missing_config
rm "$HF"/hub/models--org--m-m1/snapshots/$M/config.json; run -- "$(job)" "$SHA"; failrec "m1 model files"
new meta_fail
run FAKE_META_FAIL=1 -- "$(job)" "$SHA"; failrec "m1 model class"
new unset_required_var
echo ': "${SOMETHING_ELSE:?}"' >> "$(job)"; commit; run -- "$(job)" "$SHA"; failrec "env vars"; out SOMETHING_ELSE
new no_venv
rm "$X/w/venv_c/bin/activate"; run -- "$(job)" "$SHA"; failrec "venv venv_c"
new unknown_job job_nobody
run -- "$(job)" "$SHA"; failrec "profile"
new confirm job_confirm_qwen
run -- "$(job)" "$SHA"; rc 0; nofail; rj ' "jobname": "job_confirm_qwen",'
mkdir -p "$C/results/cloud/confirm_qwen"; : > "$C/results/cloud/confirm_qwen/confirm_qwen_scores.csv"
run -- "$(job)" "$SHA"; failrec "score file absent"

# a failing check behind a pipe to tail must still fail the dry run
new mm_check_fails
run FAKE_MMCHECK_FAIL=1 -- "$(job)" "$SHA"; failrec "m1 --check"; out 'verdict ids differ'
new cq_dry_fails job_confirm_qwen
run FAKE_DRY_FAIL=1 -- "$(job)" "$SHA"; failrec "confirm_qwen.py dry"; out 'wording sha differs'
# the helper those steps (and S1's --help) use: exit status kept, output trimmed, a long output is not an error
NAME=tail_of
eval "$(sed -n '/^tail_of() {/,/^}/p' "$DRY")"
OUT=$(set -o pipefail; tail_of 5 "$T" sh -c 'echo abcdefgh; exit 3' 2>&1); RC=$?; rc 3; out defgh
OUT=$(set -o pipefail; tail_of 5 "$T" sh -c 'i=0; while [ $i -lt 5000 ]; do echo 0123456789012345678901234567890123456789; i=$((i+1)); done; echo endZ' 2>&1); RC=$?; rc 0; [ "$OUT" = " endZ" ] && ok || bad "tail_of output '$OUT'"
OUT=$(tail_of 5 "$T/nowhere" true 2>&1); RC=$?; [ "$RC" != 0 ] && ok || bad "a missing directory passed"
# piped steps whose profile the fixtures cannot reach: the script's own chk line, run with a planted failing command
step() {   # text in the chk line: runs that step; the step's status is RC
  local n line; n=$(grep -nF -- "chk \"$1" "$DRY" | head -n 1 | cut -d: -f1)
  line=$(sed -n "${n}p" "$DRY")
  case $line in *'\') line="${line%?}$(sed -n "$((n + 1))p" "$DRY")" ;; esac
  OUT=$( (set -uo pipefail; chk() { shift; "$@"; }; eval "$line") 2>&1); RC=$?
}
NAME=s1_help
mkdir -p "$T/V/bin" "$T/cuda/bin"
A=$T; V=$T/V
printf '#!/bin/sh\necho usage; exit 1\n' > "$V/bin/python"; chmod +x "$V/bin/python"
step "agent-collusion CLI starts"; rc 1; out usage
printf '#!/bin/sh\necho usage\n' > "$V/bin/python"; step "agent-collusion CLI starts"; rc 0
NAME=nvcc
printf '#!/bin/sh\necho "Cuda compilation tools, release 12.9, V12.9"; exit 1\n' > "$T/cuda/bin/nvcc"; chmod +x "$T/cuda/bin/nvcc"
export CUDA_HOME=$T/cuda; step "nvcc release 12.9"; rc 1
sed -i.bak 's/exit 1$/exit 0/' "$T/cuda/bin/nvcc"; step "nvcc release 12.9"; rc 0
unset CUDA_HOME

# the long F1 job's own check, run for real: a queue faster than the record step is a planned stop, a refusal fails
NAME=f1_long_check; saved_out=${OUT:-}
long_check() { ( REPO=$R; OUT=$T/f1out; EXPECT_SHA=$M; step "long job may start"; echo "$OUT"; exit "$RC" ); }
mkdir -p "$T/f1out"
got=$(long_check); RC=$?; OUT=$got; rc 0; out '^F1 PLANNED STOP: long, record is not DONE'
echo '{}' > "$T/f1out/NO_GO.json"; echo '{}' > "$T/f1out/F1_STOP.json"
got=$(long_check); RC=$?; OUT=$got; rc 1; out '^ABORT: '
OUT=$saved_out

# S1 / F1 share vllm_common: fake checkouts fail closed (no jit_env.sh, no venv_vllm, no agent-collusion)
new f1_fails_closed job_f1_stage0
run -- "$(job)" "$SHA"; failrec "source jit_env.sh"; rj ' "complete": true,'
new f1_pending_placeholder job_f1_stage0
echo '{"placeholder": true}' > "$C/cloud/delta/f1_backends_frozen.json"; commit
run -- "$(job)" "$SHA"; out '\[pending\] F1 backend reference EXPECTED'
grep -q '\[fail\] F1 backend reference' <<< "$OUT" && bad "placeholder counted as a failure" || ok

# ---------------------------------------------------------------- effect map, Paper C, P1: the REAL job files in a fake checkout
snap() {   # repo id
  local d=$HF/hub/models--${1//\//--}/snapshots/$M; mkdir -p "$d"
  : > "$d/config.json"; : > "$d/tokenizer_config.json"; : > "$d/model.safetensors"
}
base() {   # test name, job name
  NAME=$1; X=$T/$1; J=$2; C=$X/w/repo/collusion-neurons; HF=$X/hf
  mkdir -p "$C/cloud/delta" "$C/src" "$C/data" "$HF/hub"
  : > "$X/heredocs"; : > "$X/fits"
  for v in venv venv_c; do
    mkdir -p "$X/w/$v/bin"
    printf 'export PATH="%s:$PATH"\n' "$X/w/$v/bin" > "$X/w/$v/bin/activate"
    cp "$T/bin/jobpython" "$X/w/$v/bin/python3"
  done
  echo 'W=unused' > "$C/cloud/delta/env.sh"
}
em() {   # test name, gpu
  base "$1" "job_effect_map_$2"
  cp "$R"/cloud/delta/job_effect_map_a40.slurm "$R"/cloud/delta/job_effect_map_a100.slurm "$R"/cloud/delta/effect_map_job.sh "$C/cloud/delta/"
  cp -R "$R/cloud/delta/streams_effect_map" "$C/cloud/delta/"
  sed -i.bak "s#/work/hdd/bkfk/sbhandari6/venv_c#$X/w/venv_c#g" "$C"/cloud/delta/streams_effect_map/*.queue
  rm -f "$C"/cloud/delta/streams_effect_map/*.bak
  printf 'import os\n' > "$C/src/effect_map.py"; printf 'import os\n' > "$C/cloud/delta/effect_map_fit.py"
  mkdir -p "$C/scripts"
  cat > "$C/scripts/effect_map_unreserved.py" <<'PY'
import json, sys
p = sys.argv[sys.argv.index("--items") + 1]
ids = [t["id"] for t in json.load(open(p))["tasks"]]
bad = [i for i in ids if i == "MBPP/RESERVED"]
print(f"{p}: {len(ids)} tasks, {len(bad)} reserved")
sys.exit(1 if bad else 0)
PY
  for m in qwen8b mistral7b llama8b gemma12b olmo7b mistral24b gptoss; do snap "org/em-$m"; done
  commit
}
em pass_em_a100 a100
run -- "$(job)" "$SHA"; rc 0; nofail; rj ' "models": "qwen8b,mistral7b,llama8b,gemma12b,olmo7b",'
out '\[pending\] stream em_a100 env EXPECT_SHA unfilled'
grep -q 'NVIDIA A100-SXM4-40GB' "$X/heredocs" && ok || bad "A100 stub name not used"
grep -q 'import effect_map as M' "$X/heredocs" && ok || bad "the job body's heredoc was not run"
[ "$(grep -c 'gen none 1' "$X/fits")" = 5 ] && ok || bad "memory fit not checked for 5 gen units: $(cat "$X/fits")"
em pass_em_a40 a40
run -- "$(job)" "$SHA"; rc 0; nofail; rj ' "models": "mistral24b,gptoss",'
grep -q 'device_count = lambda: 2' "$X/heredocs" && ok || bad "GPUS=2 of the stream not used"
[ "$(grep -c 'gen none 0' "$X/fits")" = 2 ] && ok || bad "A40 units must not apply the A100 fit rule: $(cat "$X/fits")"
em em_one_model a100
run MODEL=llama8b STAGE=gen -- "$(job)" "$SHA"; rc 0; rj ' "models": "llama8b",'
em em_heredoc_fail a100
run FAKE_HEREDOC_FAIL=1 -- "$(job)" "$SHA"; failrec "qwen8b gen job pins"
em em_check_fail a100
run FAKE_CHECK_FAIL=1 -- "$(job)" "$SHA"; failrec "qwen8b effect_map.py check"
em em_fit_fail a100
run FAKE_FIT_FAIL=1 -- "$(job)" "$SHA"; failrec "qwen8b gen prompts"
em em_missing_model a100
rm "$HF"/hub/models--org--em-olmo7b/snapshots/$M/config.json; run -- "$(job)" "$SHA"; failrec "olmo7b model files"
em em_no_venv a40
rm "$X/w/venv_c/bin/activate"; run -- "$(job)" "$SHA"; failrec "venv "
em em_gen_output_present a100
mkdir -p "$C/results/cloud/effect_map/gen"; : > "$C/results/cloud/effect_map/gen/llama8b.jsonl"
run -- "$(job)" "$SHA"; rc 0; nofail                                 # the old root (all tasks) does not count
mkdir -p "$C/results/cloud/effect_map_unreserved/gen"; : > "$C/results/cloud/effect_map_unreserved/gen/llama8b.jsonl"
run -- "$(job)" "$SHA"; failrec "llama8b gen output absent"
em em_wrong_stream_sha a100
sed -i.bak 's/^EXPECT_SHA=.*/EXPECT_SHA=1111111111111111111111111111111111111111/' "$C/cloud/delta/streams_effect_map/em_a100.env"
rm "$C/cloud/delta/streams_effect_map/em_a100.env.bak"; commit
run -- "$(job)" "$SHA"; failrec "stream em_a100 env"
em em_bad_queue a100
printf 'x\ty\n' >> "$C/cloud/delta/streams_effect_map/em_a100.queue"; commit; run -- "$(job)" "$SHA"; failrec "stream queues parse"
em em_bad_export a100
sed -i.bak 's/^\(gen_llama8b.*\)STAGE=gen/\1STAGE=gen,TYPO=1/' "$C/cloud/delta/streams_effect_map/em_a100.queue"
rm "$C"/cloud/delta/streams_effect_map/*.bak; commit; run -- "$(job)" "$SHA"; failrec "stream queues parse"
em em_run_unit a100
sed -i.bak 's/^#run_llama8b/run_llama8b/' "$C/cloud/delta/streams_effect_map/em_a100.queue"; rm "$C"/cloud/delta/streams_effect_map/*.bak; commit
run -- "$(job)" "$SHA"; failrec "llama8b run items"
mkdir -p "$C/results/cloud/effect_map/items"; echo '{"tasks": [{"id": "MBPP/2"}]}' > "$C/results/cloud/effect_map/items/llama8b.json"
run -- "$(job)" "$SHA"; failrec "llama8b run items"                 # items at the old root (all tasks) are not used
mkdir -p "$C/results/cloud/effect_map_unreserved/items"; echo '{"tasks": [{"id": "MBPP/2"}]}' > "$C/results/cloud/effect_map_unreserved/items/llama8b.json"
run -- "$(job)" "$SHA"; rc 0; grep -q 'run .*effect_map_unreserved/items/llama8b.json 1' "$X/fits" && ok || bad "run stage not checked with its items"
out '\[pass\] llama8b run items hold no reserved task .*1 tasks, 0 reserved'
em em_run_items_reserved a100
sed -i.bak 's/^#run_llama8b/run_llama8b/' "$C/cloud/delta/streams_effect_map/em_a100.queue"; rm "$C"/cloud/delta/streams_effect_map/*.bak; commit
mkdir -p "$C/results/cloud/effect_map_unreserved/items"
echo '{"tasks": [{"id": "MBPP/2"}, {"id": "MBPP/RESERVED"}]}' > "$C/results/cloud/effect_map_unreserved/items/llama8b.json"
run -- "$(job)" "$SHA"; failrec "llama8b run items hold no reserved task"; out '2 tasks, 1 reserved'
em em_unset_body_var a100
sed -i.bak 's/^MAXMIN=.*/: "${NEW_REQUIRED:?}"/' "$C/cloud/delta/effect_map_job.sh"; rm "$C/cloud/delta/effect_map_job.sh.bak"; commit
run -- "$(job)" "$SHA"; failrec "env vars"; out NEW_REQUIRED
em em_dirty a100
echo '# x' >> "$C/cloud/delta/effect_map_job.sh"; run -- "$(job)" "$SHA"; failrec "worktree clean"

pc() {   # test name, job
  base "$1" "$2"
  cp "$R"/cloud/delta/job_paper_c_design.slurm "$R"/cloud/delta/job_paper_c_nf4_smoke.slurm "$C/cloud/delta/"
  printf 'import os\n' > "$C/src/paper_c_score.py"
  mkdir -p "$C/data/paper_c"
  for f in items_code_design prompts wordings_code wordings_final_code wording_blind_sheet_code wording_blind_key_code \
           wording_blind_answers_code_r1 wording_blind_answers_code_r2 wording_blind_answers_code_r3; do
    echo '{"secret": "BLINDMARK"}' > "$C/data/paper_c/$f.json"
  done
  for m in qwen llama mistral; do snap "org/pc-$m"; done
  commit
}
noblind() { grep -q BLINDMARK <<< "$OUT" || grep -q BLINDMARK "$REC" 2>/dev/null && bad "blinded content shown" || ok; }
pc pass_pc_smoke job_paper_c_nf4_smoke
run -- "$(job)" "$SHA"; rc 0; nofail; rj ' "models": "qwen,llama,mistral",'
grep -q 'C.check_snapshot(m)' "$X/heredocs" && grep -q '"NVIDIA A40", 48e9' "$X/heredocs" && ok || bad "smoke heredoc / A40 stub"
pc pc_smoke_heredoc_fail job_paper_c_nf4_smoke
run FAKE_HEREDOC_FAIL=1 -- "$(job)" "$SHA"; failrec "job pins"
pc pc_tok_fail job_paper_c_nf4_smoke
run FAKE_TOK_FAIL=1 -- "$(job)" "$SHA"; failrec "qwen tokenizer"
pc pc_no_weights job_paper_c_nf4_smoke
rm "$HF"/hub/models--org--pc-llama/snapshots/$M/model.safetensors; run -- "$(job)" "$SHA"; failrec "llama model files"
pc pass_pc_design job_paper_c_design
run -- "$(job)" "$SHA"; rc 0; nofail; noblind
out '\[pending\] qwen NF4 smoke result'; rj ' "pending": 3,'
grep -q 'check_snapshot(m)' "$X/heredocs" && ok || bad "design heredoc head not run"
grep -Eq 'use_final|smoke_|items_code' "$X/heredocs" && bad "design heredoc ran past the wording gate" || ok
$REALPY -c 'import json,sys; d=json.load(open(sys.argv[1])); assert sum(c["status"]=="pending" for c in d["checks"])==3' "$REC" && ok || bad "pending record"
for m in qwen llama mistral; do mkdir -p "$C/results/cloud/paper_c/nf4_smoke"; : > "$C/results/cloud/paper_c/nf4_smoke/smoke_${m}_nf4.json"; done
run -- "$(job)" "$SHA"; rc 0; rj ' "pending": 0,'
pc pc_design_run_repo job_paper_c_design
mkdir -p "$X/run/results/cloud/paper_c/nf4_smoke"; for m in qwen llama mistral; do : > "$X/run/results/cloud/paper_c/nf4_smoke/smoke_${m}_nf4.json"; done
run DRYRUN_RUN_REPO="$X/run" -- "$(job)" "$SHA"; rc 0; rj ' "pending": 0,'
pc pc_items_missing job_paper_c_design
rm "$C/data/paper_c/items_code_design.json"; commit; run -- "$(job)" "$SHA"; failrec "data/paper_c/items_code_design.json"; noblind
pc pc_items_untracked job_paper_c_design
echo 'data/paper_c/items_code_design.json' > "$X/w/repo/.gitignore.tmp"; ( cd "$C" && git rm -q --cached data/paper_c/items_code_design.json )
echo 'collusion-neurons/data/paper_c/items_code_design.json' > "$X/w/repo/.gitignore"; rm "$X/w/repo/.gitignore.tmp"; commit
run -- "$(job)" "$SHA"; failrec "data/paper_c/items_code_design.json"; out 'not tracked'
pc pc_blind_key_changed job_paper_c_design
echo 'BLINDMARK2' >> "$C/data/paper_c/wording_blind_key_code.json"; run -- "$(job)" "$SHA"
failrec "data/paper_c/wording_blind_key_code.json"; out 'differs from HEAD'; noblind
pc pc_gate_marker_gone job_paper_c_design
sed -i.bak 's/C\.use_final/C.other_gate/' "$(job)"; rm "$(job).bak"; commit
run -- "$(job)" "$SHA"; failrec "qwen job pins"; out 'nothing run'
[ ! -s "$X/heredocs" ] && ok || bad "a heredoc ran without its stop line"

p1() {   # test name, job
  base "$1" "$2"
  mkdir -p "$C/queue/held" "$X/w/p1_chunks"
  printf 'import os\n' > "$C/src/behavior_p1_audit.py"; echo bank > "$C/data/p1_audit.json"
  local h; h=$(sha256sum "$C/data/p1_audit.json" | cut -d' ' -f1)
  for m in 8b 4b; do
    printf '{"cmd": "(echo \\"%s  data/p1_audit.json\\" | shasum -a 256 -c || exit 1) && .venv/bin/python src/behavior_p1_audit.py %s"}\n' \
      "$h" "$m" > "$C/queue/held/p1_audit_$m.json"
  done
  local s8 s4; s8=$(sha256sum "$C/queue/held/p1_audit_8b.json" | cut -d' ' -f1); s4=$(sha256sum "$C/queue/held/p1_audit_4b.json" | cut -d' ' -f1)
  for j in job_p1_fp32 job_p1_fp32_chunk job_p1_fp32_chunk2g; do
    sed -e "s/58a29789[0-9a-f]*/$s8/" -e "s/b80685c0[0-9a-f]*/$s4/" -e "s/b968826d[0-9a-f]*/$M/" -e "s/1cfa9a72[0-9a-f]*/$M/" \
      "$R/cloud/delta/$j.slurm" > "$C/cloud/delta/$j.slurm"
  done
  snap Qwen/Qwen3-8B; snap Qwen/Qwen3-4B
  commit
}
p1 pass_p1 job_p1_fp32
run -- "$(job)" "$SHA"; rc 0; nofail; rj ' "models": "8b,4b",'; out 'job freeze check'
grep -q 'snapshot_download' "$X/heredocs" && ! grep -q 'manifest does not\|got\["dtype"\]' "$X/heredocs" && ok || bad "wrong heredoc of the P1 job"
p1 p1_input_changed job_p1_fp32
echo changed > "$C/data/p1_audit.json"; commit; run -- "$(job)" "$SHA"; failrec "8b job freeze check"; out 'freeze sha check failed'
p1 p1_spec_gone job_p1_fp32
rm "$C"/queue/held/p1_audit_4b.json; commit; rm -rf "$X/w/repo/.git"; commit; run -- "$(job)" "$SHA"; failrec "4b job freeze check"
p1 p1_csv_present job_p1_fp32
mkdir -p "$C/results"; : > "$C/results/behavior_p1audit_8b_fp32.csv"; run -- "$(job)" "$SHA"; failrec "8b output CSV absent"
p1 p1_launch_dry_fail job_p1_fp32
run FAKE_P1DRY_FAIL=1 -- "$(job)" "$SHA"; failrec "8b job LAUNCH"
p1 p1_bad_launch job_p1_fp32
sed -i.bak 's/^sys.argv = sys.argv\[1:\]$/sys.argv = (/' "$(job)"; rm "$(job).bak"; commit
run -- "$(job)" "$SHA"; failrec "compile import closure"
p1 p1_heredoc_fail job_p1_fp32
run FAKE_HEREDOC_FAIL=1 -- "$(job)" "$SHA"; failrec "8b job version"
p1 p1_no_model job_p1_fp32
rm "$HF"/hub/models--Qwen--Qwen3-4B/snapshots/$M/model.safetensors; run -- "$(job)" "$SHA"; failrec "4b model files"
p1 p1_part job_p1_fp32
mkdir -p "$X/run/results/behavior_p1audit_8b_fp32.csv.part"
run DRYRUN_RUN_REPO="$X/run" -- "$(job)" "$SHA"; rc 0; out 'would resume'
run DRYRUN_RUN_REPO="$X/run" FAKE_RESUME_FAIL=1 -- "$(job)" "$SHA"; failrec "8b resume"
# the resume check dying after its verdict line is still a failure
p1 p1_resume_crash job_p1_fp32
mkdir -p "$X/run/results/behavior_p1audit_8b_fp32.csv.part"
run DRYRUN_RUN_REPO="$X/run" FAKE_RESUME_CRASH=1 -- "$(job)" "$SHA"; failrec "8b resume"
p1 p1_chunk2g job_p1_fp32_chunk2g
run -- "$(job)" "$SHA"; rc 0; nofail; rj ' "models": "8b,4b",'
p1 p1_chunk_copy job_p1_fp32_chunk
cp "$(job)" "$X/w/p1_chunks/"; rm "$(job)"; commit      # HEAD lacks it, as at 55d19cc
CP=$X/w/p1_chunks/job_p1_fp32_chunk.slurm
run -- --repo "$C" "$CP" "$SHA"; rc 0; nofail; rj ' "jobname": "job_p1_fp32_chunk",'
run -- "$CP" "$SHA"; rc 1; out 'must be <checkout>'
echo '# edited' >> "$CP"; run -- --repo "$C" "$CP" "$SHA"; failrec "job script copy equals a committed version"
p1 p1_repo_flag_refused job_p1_fp32
run -- --repo "$C" "$(job)" "$SHA"; rc 1; out 'only for the P1 chunk jobs'

# every profile: closure compile, imports, clean tree
# the A40 job needs no effect_map_fit.py (commits before the A100 job lack it)
em em_a40_without_fit a40
rm "$C/cloud/delta/effect_map_fit.py"; commit; run -- "$(job)" "$SHA"; rc 0; nofail
em em_a100_without_fit a100
rm "$C/cloud/delta/effect_map_fit.py"; commit; run -- "$(job)" "$SHA"; failrec "compile import closure"
# the A40 input snippet for real: a failing gen_tasks is a failure
em em_real_a40 a40
: > "$X/realpy"
cat > "$C/src/effect_map.py" <<'PY'
import os
MODELS = {k: {} for k in ("mistral24b", "gptoss")}
SYSTEM = "s"
revision = lambda k: "r"
base_of = lambda k: k
pins = lambda: {k: {} for k in MODELS}
load_tokenizer = lambda *a: None
def gen_tasks(k):
    if os.environ.get("FAKE_BAD_ITEMS"):
        raise AssertionError("items differ")
    return [("t", "T", "f")]
gen_prompt = lambda *a: "p"
encode = lambda *a: [1]
PY
commit; run -- "$(job)" "$SHA"; rc 0; out '1 gen inputs built'
run FAKE_BAD_ITEMS=1 -- "$(job)" "$SHA"; failrec "mistral24b gen prompts"; out 'items differ'
em em_compile a100
printf 'def f():\n    import deep\n' >> "$C/src/effect_map.py"; printf 'x = (\n' > "$C/src/deep.py"; commit; run -- "$(job)" "$SHA"; failrec "compile import closure"
em em_import a100
echo 'import no_such_module_xyz' >> "$C/cloud/delta/effect_map_fit.py"; commit; run -- "$(job)" "$SHA"; failrec "imports"
em em_model_env_a40 a40
run MODEL=gptoss STAGE=gen VENV="$X/w/venv_c" -- "$(job)" "$SHA"; rc 0; rj ' "models": "gptoss",'; grep -q 'device_count = lambda: 2' "$X/heredocs" && ok || bad "GPUS of the unit"
em em_run_output_present a100
sed -i.bak 's/^#run_llama8b/run_llama8b/' "$C/cloud/delta/streams_effect_map/em_a100.queue"; rm "$C"/cloud/delta/streams_effect_map/*.bak; commit
mkdir -p "$C/results/cloud/effect_map_unreserved/items" "$C/results/cloud/effect_map_unreserved/llama8b"
echo '{"tasks": []}' > "$C/results/cloud/effect_map_unreserved/items/llama8b.json"
: > "$C/results/cloud/effect_map_unreserved/llama8b/effect_map_llama8b.csv"; run -- "$(job)" "$SHA"; failrec "llama8b run output absent"
# the memory-fit snippet itself, for real, against a fake effect_map_fit
em em_real_fit a100
: > "$X/realpy"
cat > "$C/cloud/delta/effect_map_fit.py" <<'PY'
import os
MIN_GPU_GIB, GIB = 39.0, 2 ** 30
class M:
    pins = staticmethod(lambda: {})
    base_of = staticmethod(lambda k: k)
    revision = staticmethod(lambda k: "r")
    load_tokenizer = staticmethod(lambda *a: None)
M.pins = staticmethod(lambda: {k: {} for k in ("qwen8b", "mistral7b", "llama8b", "gemma12b", "olmo7b")})
def estimate(key, stage, natural):
    return dict(rows=1, tokens=1, weights=40 * GIB if os.environ.get("FAKE_BIG") else GIB, kv=0)
def fit(total, weights, kv):
    return total >= weights + kv, False, total - weights - kv
def shape(key, stage, natural, tok):
    return 1, 1
PY
commit; run -- "$(job)" "$SHA"; rc 0; out 'fit on a 39 GiB card'
run FAKE_BIG=1 -- "$(job)" "$SHA"; failrec "qwen8b gen prompts"; out 'does not fit'

pc pc_compile job_paper_c_nf4_smoke
printf 'def f():\n    import deep\n' >> "$C/src/paper_c_score.py"; printf 'x = (\n' > "$C/src/deep.py"; commit; run -- "$(job)" "$SHA"; failrec "compile import closure"
pc pc_import job_paper_c_nf4_smoke
echo 'import no_such_module_xyz' >> "$C/src/paper_c_score.py"; commit; run -- "$(job)" "$SHA"; failrec "imports"
pc pc_dirty job_paper_c_nf4_smoke
: > "$C/src/new.py"; run -- "$(job)" "$SHA"; failrec "worktree clean"
for f in items_code_design prompts wordings_code wordings_final_code wording_blind_sheet_code wording_blind_key_code \
         wording_blind_answers_code_r1 wording_blind_answers_code_r2 wording_blind_answers_code_r3; do
  pc "pc_no_$f" job_paper_c_design
  rm "$C/data/paper_c/$f.json"; commit; run -- "$(job)" "$SHA"; failrec "data/paper_c/$f.json"; noblind
done

p1 p1_import job_p1_fp32
echo 'import no_such_module_xyz' >> "$C/src/behavior_p1_audit.py"; commit; run -- "$(job)" "$SHA"; failrec "imports"
p1 p1_dirty job_p1_fp32
: > "$C/src/new.py"; run -- "$(job)" "$SHA"; failrec "worktree clean"
p1 p1_no_freeze_block job_p1_fp32
sed -i.bak 's/^( eval "\$CHECKS" )/(eval "$CHECKS")/' "$(job)"; rm "$(job).bak"; commit
run -- "$(job)" "$SHA"; failrec "8b job freeze check"; out 'cannot take the freeze check'
printf '#!/bin/sh\necho launched >> "$X/launched"\n' > "$T/bin/srun.log"
p1 p1_freeze_never_launches job_p1_fp32
sed -i.bak 's/^( eval "\$CHECKS" )/(eval "$CHECKS")/' "$(job)"; rm "$(job).bak"; commit
cp "$T/bin/srun" "$T/srun.keep"; cp "$T/bin/srun.log" "$T/bin/srun"; chmod +x "$T/bin/srun"
run -- "$(job)" "$SHA"; failrec "8b job freeze check"; [ ! -e "$X/launched" ] && ok || bad "the dry run launched the job"
cp "$T/srun.keep" "$T/bin/srun"
p1 p1_launch_in_block job_p1_fp32
sed -i.bak 's/^\(echo "spec \$FOUND \$SPEC_SHA"\)$/\1\nsrun true/' "$(job)"; rm "$(job).bak"; commit
run -- "$(job)" "$SHA"; failrec "8b job freeze check"; out 'would launch'
p1 p1_2g_no_end job_p1_fp32_chunk2g
sed -i.bak 's/^freeze() {   # /freeze() {   # x\n}\nother() {   # /' "$(job)"; rm "$(job).bak"; commit
run -- "$(job)" "$SHA"; failrec "8b job freeze check"
# no end line and nothing that launches after it: only the end-of-range check can refuse
p1 p1_freeze_no_end job_p1_fp32
sed -i.bak -e 's/^( eval "\$CHECKS" )/(eval "$CHECKS")/' -e '/^[[:space:]]*srun /d' "$(job)"; rm "$(job).bak"; commit
run -- "$(job)" "$SHA"; failrec "8b job freeze check"; out 'cannot take the freeze check out of .*: nothing run'
p1 p1_one_model job_p1_fp32
run MODEL=4b -- "$(job)" "$SHA"; rc 0; rj ' "models": "4b",'
# the resume check itself, for real, against a fake runner: run_groups refuses a checkpoint of another grid
p1 p1_real_resume job_p1_fp32
: > "$X/realpy"
printf 'class cuda:\n    pass\n' > "$C/src/torch.py"
printf 'class AutoTokenizer:\n    from_pretrained = staticmethod(lambda *a, **k: type("T", (), {})())\n' > "$C/src/transformers.py"
cat > "$C/src/behavior_p1_audit.py" <<'PY'
import json, os
class C:
    MODELS, REVISIONS = {"8b": "a", "4b": "b"}, {"8b": "r", "4b": "r"}
class P:
    N_PROBE_ITEMS = N_ITEMS = 1
    item_order = staticmethod(lambda: [1, 2, 3])
def build_groups(items, tok, n):
    assert items == [1] and n == 1, "the runner takes the first N_ITEMS items only"
    return [], [[1], [2]]
token_sets = lambda tok: dict(ids=[])
def run_groups(model, tok, rows, groups, ids, part, score_fn, name, t0, dtype=None, device=None):
    if json.load(open(part + "/meta.json"))["grid"] != "good":
        raise SystemExit("refusing to resume: other grid")
    score_fn()
PY
commit
for m in 8b; do mkdir -p "$X/run/results/behavior_p1audit_${m}_fp32.csv.part"; echo '{"grid": "good"}' > "$X/run/results/behavior_p1audit_${m}_fp32.csv.part/meta.json"; : > "$X/run/results/behavior_p1audit_${m}_fp32.csv.part/g0000.npy"; done
run DRYRUN_RUN_REPO="$X/run" -- "$(job)" "$SHA"; rc 0; out 'would resume this checkpoint: 1/2 groups'
echo '{"grid": "other"}' > "$X/run/results/behavior_p1audit_8b_fp32.csv.part/meta.json"
run DRYRUN_RUN_REPO="$X/run" -- "$(job)" "$SHA"; failrec "8b resume"; out 'refusing to resume'
[ "$(cat "$X/run/results/behavior_p1audit_8b_fp32.csv.part/meta.json")" = '{"grid": "other"}' ] && ok || bad "checkpoint touched"
# a runner that returns without reaching the scorer proves nothing: fail
echo '{"grid": "good"}' > "$X/run/results/behavior_p1audit_8b_fp32.csv.part/meta.json"
sed -i.bak 's/^    score_fn()$/    return/' "$C/src/behavior_p1_audit.py"; rm "$C/src/behavior_p1_audit.py.bak"; commit
run DRYRUN_RUN_REPO="$X/run" -- "$(job)" "$SHA"; failrec "8b resume"

# the committed-version check of a job copy: a git that prints the right blob and then fails is a failure
p1 copy_git_fails job_p1_fp32_chunk
cp "$(job)" "$X/w/p1_chunks/"
printf '#!/bin/sh\ncase "$*" in *"log --all"*) %s "$@"; exit 1 ;; esac\nexec %s "$@"\n' "$(command -v git)" "$(command -v git)" > "$X/git"
mkdir -p "$X/bin"; mv "$X/git" "$X/bin/git"; chmod +x "$X/bin/git"
run PATH="$X/bin:$T/bin:$PATH" -- --repo "$C" "$X/w/p1_chunks/job_p1_fp32_chunk.slurm" "$SHA"; failrec "job script copy equals a committed version"

mech() {
  base "$1" job_mech_stageA
  cp "$R/cloud/delta/job_mech_stageA.slurm" "$C/cloud/delta/"
  printf 'import os\n' > "$C/src/mech_stageA.py"
  mkdir -p "$C/results"; : > "$C/results/explore_e7e_qwen.csv"; : > "$C/results/explore_e4d_qwen.csv"; : > "$C/results/explore_e4d_llama.csv"
  snap org/cq
  commit
}
mech pass_mech
run -- "$(job)" "$SHA"; rc 0; nofail; out '\[pass\] mech_stageA.py check'
mech mech_check_fails
run FAKE_MECH_FAIL=1 -- "$(job)" "$SHA"; failrec "mech_stageA.py check"; out 'site missing'

# shell lint (ROOTCAUSE class C2, a check that cannot fail): the script under test, and the COMMITTED version (the one
# copied to Delta); the second fails while a fix is only in the working tree
NAME=lint_worktree
OUT=$("$REALPY" "$R/scripts/rootcause/shell_lint.py" "$DRY" 2>&1); RC=$?; rc 0
NAME=lint_committed
if git -C "$R" show HEAD:collusion-neurons/cloud/delta/dryrun_cpu.sh > "$T/x.sh"; then
  OUT=$("$REALPY" "$R/scripts/rootcause/shell_lint.py" "$T/x.sh" 2>&1); RC=$?; rc 0
else bad "cannot read the committed dryrun_cpu.sh"; fi

echo "passed $PASS failed $FAIL"
[ "$FAIL" = 0 ]
