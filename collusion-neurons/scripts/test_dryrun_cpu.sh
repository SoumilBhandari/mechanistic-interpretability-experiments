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
printf '#!/bin/sh\nexit 0\n' > "$T/bin/module"; printf '#!/bin/sh\nexit 0\n' > "$T/bin/srun"
# the job's python: heredocs and `-c` model lookups are faked, the import and compile checkers run for real
cat > "$T/bin/jobpython" <<S
#!/bin/bash
args="\$*"
case "\$args" in
  *compile.py*|*imports.py*) exec $REALPY "\$@" ;;
  *"multimodel_owntest as X"*) echo "org/m-\${@: -1} $(printf 'a%.0s' $(seq 40)) AutoModelForCausalLM 1" ;;
  *"b8p0_lib as L"*) echo "org/cq $(printf 'a%.0s' $(seq 40))" ;;
  *"--check"*) [ -z "\${FAKE_KILL:-}" ] || kill -9 "\$(cat "\$X/drypid")"; echo checked ;;
  "-B - "*AutoModel*) cat >/dev/null; [ -z "\${FAKE_META_FAIL:-}" ] || { echo off-loaded; exit 1; }; echo fits ;;
  "-B - "*) body=\$(cat); printf '%s\n' "\$body" >> "\$X/heredocs"; [ -z "\${FAKE_HEREDOC_FAIL:-}" ] || { echo IncompleteSnapshotError; exit 1; } ;;
  *) [ -z "\${FAKE_DRY_FAIL:-}" ] || exit 1; echo ok ;;
esac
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

# S1 / F1 share vllm_common: fake checkouts fail closed (no jit_env.sh, no venv_vllm, no agent-collusion)
new f1_fails_closed job_f1_stage0
run -- "$(job)" "$SHA"; failrec "source jit_env.sh"; rj ' "complete": true,'
new f1_pending_placeholder job_f1_stage0
echo '{"placeholder": true}' > "$C/cloud/delta/f1_backends_frozen.json"; commit
run -- "$(job)" "$SHA"; out '\[pending\] F1 backend reference EXPECTED'
grep -q '\[fail\] F1 backend reference' <<< "$OUT" && bad "placeholder counted as a failure" || ok

echo "passed $PASS failed $FAIL"
[ "$FAIL" = 0 ]
