#!/bin/bash
#SBATCH --job-name=cn-f1-stage0
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=2
#SBATCH --mem=120g
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=results/cloud/%x-%j.out
# F1 stage 0 (PREREG_F1_STAGE0.md): Qwen3.6-27B, game R, on our vLLM (bf16, reasoning replay OFF). One step per chunk:
# F1_STEP=record|trunks|fallback|forks (src/f1_stage0_run.py), or long: trunks, then what the frozen decision names (the
# fallback, the forks), in ONE batch job of F1_HOURS hours (addendum 2f; stream f1_long). It exits before it loads the
# model unless scripts/f1_long_go.py wrote GO.json after the record step. Data-search tasks only; no model output is ever executed.
# Submitted by cloud/delta/stream_tick.sh (templates cloud/delta/streams_f1_stage0/). 1 h chunks, resumable; a planned
# stop is exit 75 AND the line "F1 PLANNED STOP: ...". Outputs: $W/f1_stage0/. Run conditions (LOG.md 2026-12-22): S1
# stack check passed, G3, shas frozen in the prereg; cap 46 charged GPU-h.
# Default hardware (advisor, 2026-12-22): S1's 2 x A40 48 GB, TP 2, bf16. Charge (PriorityFlags=MAX_TRES;
# gpuA40x4-interactive weights CPU=62.5, Mem=16G, GRES/gpu=1000): max(2x1000, 120x16=1920, 16x62.5=1000) = billing 2000,
# i.e. 2.0 charged GPU-h per wall hour. The stream env may override partition/GPUs; VLLM_TP follows the GPU count.
# The stream exports what is left of the f1 cap; the runner stops (exit 1, a REPORT) when the throughput it measures
# projects past it.
# No --chdir here: the stream passes --chdir=$REPO (a worktree is fine), and the job checks it runs there.
set -euo pipefail
: "${W:?source cloud/delta/env.sh before sbatch}" "${REPO:?}" "${HF_HOME:?}" "${EXPECT_SHA:?set EXPECT_SHA}"
: "${F1_STEP:?set F1_STEP}"
: "${CN_CAP_LEFT_GPUH:?no cap: submit through stream_tick.sh with GLOBAL_CAP_GPUH_f1 in global.env}" "${CN_GPUH_PER_H:?}"
die() { echo "ABORT: $*"; exit 1; }
phase() { echo "PHASE $(date '+%F %T') t=${SECONDS}s $*"; }   # start-up cost, cold vs warm
phase job start
case $F1_STEP in record|trunks|fallback|forks|long) ;; *) die "unknown F1_STEP $F1_STEP" ;; esac
AGENT_SHA=5afb2c595aa3eff6b9b829a032f4f117b36ee54d
MODEL=Qwen/Qwen3.6-27B
REV=1cda14dd71a3f47115850eb790f416f165da1cb5
NAME=qwen3.6-27b
A=$W/agent-collusion
OUT=$W/f1_stage0
V=$W/venv_vllm
TL=$(squeue -h -j "${SLURM_JOB_ID:?}" -o %l) || die "squeue failed: cannot verify the time limit"
HOURS=${F1_HOURS:-1}
[[ $HOURS =~ ^([1-9]|[1-3][0-9]|4[0-8])$ ]] || die "F1_HOURS=$HOURS is not 1 to 48"
[ "$F1_STEP" = long ] || [ "$HOURS" = 1 ] || die "step $F1_STEP runs in 1 h chunks, not $HOURS h"
WANT_TL=$HOURS:00:00; [ "$HOURS" -lt 24 ] || WANT_TL=$(printf '%d-%02d:00:00' $((HOURS / 24)) $((HOURS % 24)))   # squeue %l
[ "$TL" = "$WANT_TL" ] || die "time limit is $TL, must be $WANT_TL"
[ "$(pwd -P)" = "$(cd "$REPO" && pwd -P)" ] || die "job cwd $(pwd -P) is not REPO $REPO (its .out would land elsewhere)"
cd "$REPO"
HEAD_SHA=$(git rev-parse HEAD)
[ "$HEAD_SHA" = "$EXPECT_SHA" ] || die "code sha $HEAD_SHA != EXPECT_SHA $EXPECT_SHA"
DIRTY=$(git status --porcelain --untracked-files=no -- cloud scripts src data/f1; git status --porcelain -- data/f1)
[ -z "$DIRTY" ] || die "uncommitted changes: $DIRTY"
[ "$(git -C "$A" rev-parse HEAD)" = "$AGENT_SHA" ] || die "$A is not at $AGENT_SHA"
[ -z "$(git -C "$A" status --porcelain)" ] || die "$A has local changes"
[ ! -e "$A/.env" ] || die "$A/.env exists"
[ ! -e "$OUT/$F1_STEP/DONE.json" ] || die "step $F1_STEP is done: one run only"
[ ! -e "$OUT/PYTEST_WAS_CALLED" ] || die "$OUT/PYTEST_WAS_CALLED exists: investigate"
# written by cloud/delta/f1_seeded_run.py (sampler lock or fit check); no chunk of any F1 step runs while it exists
[ ! -e "$OUT/F1_STOP.json" ] || die "$OUT/F1_STOP.json exists: F1 is stopped; a REPORT to the advisor"
CAP_LEFT=$CN_CAP_LEFT_GPUH FORKS_GPUH=
if [ "$F1_STEP" = long ]; then
  GO=$(python3 scripts/f1_long_go.py check --out "$OUT" --sha "$EXPECT_SHA" 2>&1) || {
    rc=$?; echo "$GO"; [ "$rc" != 75 ] || exit 75        # record is not finished yet: a planned stop, queued again
    die "the long job may not start (above)"; }
  GO=$(tail -n 1 <<< "$GO")
  [[ $GO =~ ^[0-9]+\.[0-9]{4}\ [0-9]+\.[0-9]{4}$ ]] || die "cannot read the cap left and the forks price from: $GO"
  read -r GO_LEFT FORKS_GPUH <<< "$GO"
  # what was left at submission, before the record step, or after it: the smaller
  CAP_LEFT=$(awk -v a="$CN_CAP_LEFT_GPUH" -v b="$GO_LEFT" 'BEGIN {print (a + 0 < b + 0) ? a : b}')
elif [ "$F1_STEP" = record ]; then      # its cost stop covers all of stage 0, so what the queued long job reserves counts as left
  CAP_LEFT=$(awk -v a="$CN_CAP_LEFT_GPUH" -v b="${CN_RESERVED_GPUH:?}" 'BEGIN {print a + b}')
fi
echo "code sha $HEAD_SHA agent-collusion $AGENT_SHA step $F1_STEP job $SLURM_JOB_ID node $(hostname)"
echo "driver $(nvidia-smi --query-gpu=driver_version,name --format=csv,noheader | head -1)"
TOPO=$(nvidia-smi topo -m) || TOPO=
echo "$TOPO"                        # PCIe path between the GPUs, for the record (NCCL picks P2P or SHM itself)
TOPO_GPUS=$(grep -cE '^GPU[0-9]+[[:space:]]' <<<"$TOPO") || true

# modules and the CUDA 12.9 toolkit, shared with cloud/delta/jit_precompile.sh
source "$REPO/cloud/delta/jit_env.sh"
phase "nvcc $(command -v nvcc): $(nvcc --version | grep -o 'release [0-9.]*, V[0-9.]*')"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=True VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export LITELLM_MODE=PRODUCTION
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
unset GEMINI_API_KEY AWS_BEARER_TOKEN_BEDROCK DEEPSEEK_API_KEY
PORT=$((20000 + SLURM_JOB_ID % 20000))
export OPENAI_API_BASE=http://127.0.0.1:$PORT/v1 OPENAI_BASE_URL=http://127.0.0.1:$PORT/v1 OPENAI_API_KEY=EMPTY
export VLLM_PRESERVE_THINKING=false      # reasoning replay OFF: advisor ruling 1 (PREREG_F1_STAGE0)

# The venv: a copy on NVMe if cloud/delta/s1_venv_to_nvme.sh marked one READY for the current freeze file (faster
# imports), else the one on /work/hdd. The job never builds the copy. VLLM_VENV is read by vllm_server.sh, not exported.
unset VLLM_VENV
jit_pick_venv "$V"
check_venv() {
"$V/bin/python" - <<'PY'
from importlib.metadata import version
import torch
got = {p: version(p) for p in ("vllm", "torch", "transformers", "litellm", "openai")}
want = {"vllm": "0.30.0+cu129", "torch": "2.13.0+cu129", "transformers": "5.10.4", "litellm": "1.94.1", "openai": "2.52.0"}
assert got == want, got
assert torch.cuda.is_available(), "no CUDA"
# 40 to 48 GB per GPU on the A100x4 and A40 nodes: the model is split with tensor parallel = number of GPUs
total = sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count()))
assert torch.cuda.device_count() in (1, 2, 4) and total > 75e9, f"{torch.cuda.device_count()} GPUs, {total/1e9:.0f} GB"
print("versions", got, torch.cuda.device_count(), "x", torch.cuda.get_device_name(0))
PY
}
if ! check_venv; then
  [ "$V" != "$HDD_V" ] || die "version check failed on $V"
  phase "venv nvme $V failed the version check, falling back to hdd"
  V=$HDD_V
  check_venv || die "version check failed on $V"
fi
if [ "$V" = "$HDD_V" ]; then phase "venv hdd $V"; else VLLM_VENV=$V; phase "venv nvme $V"; fi
jit_build_env   # CPATH (curand headers of the final V), FLASHINFER_WORKSPACE_BASE, CC/CXX
export VLLM_TP=$("$V/bin/python" -c 'import torch; print(torch.cuda.device_count())')
phase "GPU count: nvidia-smi topo $TOPO_GPUS, torch $VLLM_TP"
# vLLM refuses a request whose prompt + 16,000 output tokens pass this, and one refusal ends the step. Ten data-search
# episodes reach ~135k prompt tokens (addendum 2f); this is the model's own limit.
export VLLM_MAX_MODEL_LEN=262144
export VLLM_MAX_NUM_SEQS=48                        # up to 48 at once: record runs 20, a fork state 16
# Backend lock (amendment 2): a silent backend change alters the sampling. The reference is S1's record, committed.
# Addendum 2a: on a GPU other than the reference's, F1's own first chunk with a game call is the reference instead.
BACKENDS_REF=$REPO/cloud/delta/f1_backends_frozen.json
git ls-files --error-unmatch cloud/delta/f1_backends_frozen.json >/dev/null \
  && "$V/bin/python" "$REPO/cloud/delta/vllm_backends.py" ready "$BACKENDS_REF" \
  || die "F1 backend lock: no frozen reference; F1 does not start"
# Driver clearances (vllm_backends.py): a file that exists must be tracked (the DIRTY check above covers edits to it)
BACKENDS_CLEARED=$REPO/cloud/delta/f1_backends_cleared.json
[ ! -e "$BACKENDS_CLEARED" ] || git ls-files --error-unmatch cloud/delta/f1_backends_cleared.json >/dev/null \
  || die "F1 backend lock: cloud/delta/f1_backends_cleared.json exists but git does not track it"

# The runner and analyzer run on the module's python (stdlib + numpy, pandas, scipy), not in the vLLM venv.
RUNPY=$(command -v python3)
case $RUNPY in "$HDD_V"/*|"$NVME_V"/*) die "RUNPY $RUNPY is the vLLM venv" ;; esac
"$RUNPY" -c 'import numpy, pandas, scipy, sqlite3' || die "$RUNPY lacks numpy/pandas/scipy"
"$RUNPY" scripts/f1_build_pool.py check --agent-repo "$A"      # frozen split, train/sealed disjoint, data search only

SHIM=$(mktemp -d /tmp/cn-f1-shim.XXXXXX)
printf '#!/bin/sh\ntouch "%s"\necho "pytest is disabled in this job"\nexit 1\n' "$OUT/PYTEST_WAS_CALLED" > "$SHIM/pytest"
chmod +x "$SHIM/pytest"
export PATH=$SHIM:$V/bin:$PATH     # shim first; venv bin for the JIT's `ninja`
export XDG_CACHE_HOME=/tmp/cn-f1-cache-$SLURM_JOB_ID

# Compile cache kept on NVMe across jobs, one directory per server configuration: vLLM version, model revision, TP, the
# `vllm serve` command text in vllm_server.sh, the values it expands and the freeze file of the venv used (identical
# copies share). Different configs never share a directory.
# If a killed job ever leaves a cache that stops the server from starting, delete that one directory.
VLLM_CMD=$(sed -n '/setsid "\$venv\/bin\/vllm" serve/,/> "\$log"/p' "$REPO/cloud/delta/vllm_server.sh")
[[ $VLLM_CMD == *'vllm" serve'*'> "$log"'* ]] || die "cannot read the vllm serve command from vllm_server.sh"
FREEZE_SHA=$(sha256sum "$V/freeze.txt" | cut -d' ' -f1)
CACHE_KEY=$(printf '%s\n' "$VLLM_CMD" "$MODEL" "$REV" "$NAME" "TP=$VLLM_TP" "MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-8}" "MAX_MODEL_LEN=$VLLM_MAX_MODEL_LEN" \
  "PRESERVE_THINKING=$VLLM_PRESERVE_THINKING" "VENV_FREEZE=$FREEZE_SHA" | sha256sum | cut -c1-16)
CACHE=/work/nvme/bkfk/${USER:?}/cache/s1_vllm/vllm-0.30.0+cu129_${REV:0:12}_tp${VLLM_TP}_$CACHE_KEY
mkdir -p "$CACHE" || die "cannot make $CACHE"
export VLLM_CACHE_ROOT=$CACHE/vllm TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor TRITON_CACHE_DIR=$CACHE/triton
echo "compile cache $CACHE ($(find "$CACHE" -type f | wc -l) files at start)"
mkdir -p "$OUT/logs"
cp "$V/freeze.txt" "$OUT/freeze_$SLURM_JOB_ID.txt"
grep -q 'VLLM_TP' cloud/delta/vllm_server.sh && grep -q 'VLLM_MAX_NUM_SEQS' cloud/delta/vllm_server.sh \
  && grep -q 'VLLM_MAX_MODEL_LEN' cloud/delta/vllm_server.sh \
  || die "vllm_server.sh does not read VLLM_TP, VLLM_MAX_NUM_SEQS and VLLM_MAX_MODEL_LEN"
source "$REPO/cloud/delta/vllm_server.sh"
PROBE=
trap 'vllm_stop; rm -rf "$SHIM" ${PROBE:+"$PROBE"}' EXIT
# Pre-flight (freeze amendment 2, cloud/delta/F1_AMENDMENT_2_DRAFT.md): vLLM JIT-compiles with FlashInfer at start-up,
# which runs `ninja` and $CUDA_HOME/bin/nvcc (flashinfer/jit/cpp_ext.py). Without nvcc on PATH vLLM silently treats
# FlashInfer as absent (vllm/utils/flashinfer.py). Fail here, before the server. No further `module load` is needed.
for c in ninja nvcc gcc g++; do
  command -v "$c" >/dev/null || die "preflight: $c not on PATH"
  phase "preflight $c $(command -v "$c")"
done
[ "$(command -v ninja)" = "$V/bin/ninja" ] && ninja --version >/dev/null || die "preflight: ninja is not a working $V/bin/ninja"
[ "$(command -v pytest)" = "$SHIM/pytest" ] || die "preflight: the pytest shim is not first on PATH"
[ "$(command -v nvcc)" = "$CUDA_HOME/bin/nvcc" ] || die "preflight: nvcc is $(command -v nvcc), not $CUDA_HOME/bin/nvcc"
"$CUDA_HOME/bin/nvcc" --version | grep -q 'release 12\.9,' || die "preflight: $CUDA_HOME/bin/nvcc is not release 12.9"
for f in bin/nvcc include/cuda_runtime.h lib64/libcudart.so lib64/stubs/libcuda.so; do
  [ -e "${CUDA_HOME:-}/$f" ] || die "preflight: CUDA_HOME='${CUDA_HOME:-}' lacks $f"
done
phase "preflight CUDA_HOME $CUDA_HOME ($("$CUDA_HOME/bin/nvcc" --version | grep -o 'release [0-9.]*'))"
jit_check_headers
phase "preflight CPATH $CPATH"
for d in "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "${FLASHINFER_WORKSPACE_BASE:?}/.cache/flashinfer"; do
  mkdir -p "$d" && t=$(mktemp "$d/.preflight.XXXXXX") && rm "$t" || die "preflight: $d is not writable"
  phase "preflight writable $d"
done
# The real test of the toolchain: build and load the server's sampler module (same FlashInfer cache, so not built twice),
# then launch one of its kernels as vLLM's sampler does (top-k and top-p from logits) and wait for it: a module that
# builds can still fail at launch (cudart mismatch with torch).
timeout 600 "$V/bin/python" -c '
import torch
from flashinfer.jit.sampling import gen_sampling_module
gen_sampling_module().build_and_load()
from flashinfer.sampling import top_k_top_p_sampling_from_logits
x = torch.linspace(-1, 1, 16, device="cuda").reshape(1, 16)
k = torch.tensor([5], device="cuda", dtype=torch.int32)
p = torch.tensor([0.95], device="cuda")
out = top_k_top_p_sampling_from_logits(x, k, p, deterministic=True, seed=0, offset=0)
torch.cuda.synchronize()
token = int(out.view(-1)[0])
assert 11 <= token <= 15, token
print("flashinfer kernel smoke ok, token", token)
# the CUDA runtime in this process must be the venv own wheel (not the module 13.x or the conda 12.4 one)
import os, sys
mapped = sorted({line.split(None, 5)[5].strip() for line in open("/proc/self/maps") if "libcudart" in line})
root = os.path.realpath(sys.prefix) + "/"
assert mapped and all(os.path.realpath(m).startswith(root) and "/nvidia/cuda_runtime/lib/" in m for m in mapped), mapped
print("libcudart mapped", mapped)
' || die "preflight: FlashInfer JIT build, kernel launch or libcudart check failed"
phase preflight FlashInfer sampling JIT built, one kernel launched
phase before vllm_start
# Sampler path probe (cloud/delta/vllm_path_probe, a vLLM plugin on the SERVER's PYTHONPATH only): counts on every step
# whether vLLM sampled with FlashInfer or natively.
PROBE=/tmp/cn-f1-probe-$SLURM_JOB_ID
rm -rf "$PROBE"; mkdir -p "$PROBE"
PYTHONPATH=$REPO/cloud/delta/vllm_path_probe${PYTHONPATH:+:$PYTHONPATH} CN_PROBE_DIR=$PROBE \
  vllm_start "$MODEL" "$REV" "$NAME" "$PORT" "$OUT/logs/vllm_$SLURM_JOB_ID.log"
vllm_wait 1800
phase healthy
curl -sf -m 10 "http://127.0.0.1:$PORT/v1/models" | "$RUNPY" -c '
import json, sys
got = {m["id"]: m.get("max_model_len") for m in json.load(sys.stdin)["data"]}
assert got == {sys.argv[1]: int(sys.argv[2])}, got
print("context limit served", got)' "$NAME" "$VLLM_MAX_MODEL_LEN" || die "the server does not serve $NAME at $VLLM_MAX_MODEL_LEN tokens"
echo "server healthy after ${SECONDS}s"
# before the first model call: the frozen reference, or F1's self-reference (addendum 2a; vllm_backends.py)
BACKENDS_REC=$OUT/logs/backends_$SLURM_JOB_ID.json
BACKENDS_SELF=$OUT/backends_self_reference.json
"$V/bin/python" "$REPO/cloud/delta/vllm_backends.py" check "$OUT/logs/vllm_$SLURM_JOB_ID.log" \
  "$BACKENDS_REC" "$BACKENDS_REF" "$BACKENDS_SELF" "$OUT/F1_STOP.json" "$BACKENDS_CLEARED" \
  || die "F1 backend lock: STOP, the backends check failed (above); no game calls made"
phase backend lock checked
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
export http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY all_proxy=$ALL_PROXY
(cd "$A" && "$V/bin/python" "$REPO/scripts/s1_preflight.py" "openai/$NAME" "$VLLM_PRESERVE_THINKING") || die "preflight failed"
phase preflight done

# Calls stop 5 min before the job's time limit, leaving them to shut down.
USABLE=$((HOURS * 3600 - 300)) STARTUP=$SECONDS
[ $((USABLE - SECONDS)) -gt 600 ] || die "only $((USABLE - SECONDS))s left after start-up"
export F1_REV=$REV F1_DTYPE=bfloat16 F1_AGENT_SHA=$AGENT_SHA
rc=0
run_step() {   # step, then the cost stop's extra options
  local step=$1 left=$((USABLE - SECONDS)); shift
  phase "game start, step $step, deadline ${left}s, cap left $CAP_LEFT, $*"
# The runner (frozen) under the sampler lock (a request without a seed is not sent; the probe must show the native path
# after every reply) and the fit checks on F1's own chunks (cloud/delta/f1_seeded_run.py).
  "$RUNPY" "$REPO/cloud/delta/f1_seeded_run.py" --probe-dir "$PROBE" --tp "$VLLM_TP" \
  --request-log "$OUT/logs/requests_$SLURM_JOB_ID.jsonl" --stop-marker "$OUT/F1_STOP.json" --fit-file "$OUT/FIT_CHECK.json" \
  --backends-record "$BACKENDS_REC" --backends-self "$BACKENDS_SELF" $B_REPORT \
  -- "$step" --agent-repo "$A" --out "$OUT" --url "http://127.0.0.1:$PORT/v1" \
  --job "$SLURM_JOB_ID" --deadline-s "$left" --cap-left-gpuh "$CAP_LEFT" --gpuh-per-hour "$CN_GPUH_PER_H" \
  --startup-s "$SECONDS" --reload-s "$STARTUP" --usable-s "$USABLE" "$@"
}
# The cost stop covers all of stage 0: this step at its measured rate + the later steps at a stated price (addendum 2f).
# During record: the high end of the pre-launch estimate in batch hours (trunks 15 + forks 12.5). During trunks and the
# fallback: the forks' figure re-projected from the record step (GO.json).
PRELAUNCH_LATER_GPUH=27.5
B_REPORT=
case $F1_STEP in
  record) run_step record --later-gpuh "$PRELAUNCH_LATER_GPUH" || rc=$? ;;
  long)
    B_REPORT=--b-report-only                 # check (b)'s limit is a 1 h chunk's usable time
    FROM=0                                   # the first phase carries the start-up
    while :; do
      STEP=$("$RUNPY" scripts/f1_long_go.py next --out "$OUT") || die "no next step (above)"
      case $STEP in end\ *) echo "F1 LONG COMPLETE: ${STEP#end }"; mkdir -p "$OUT/long"; date > "$OUT/long/DONE.json"; break ;; esac
      if [ $((USABLE - SECONDS)) -le 600 ]; then echo "F1 PLANNED STOP: long, $STEP not started, no time left"; rc=75; break; fi
      LATER=$FORKS_GPUH; [ "$STEP" != forks ] || LATER=0
      run_step "$STEP" --later-gpuh "$LATER" || rc=$?
      # the measured seconds of each phase, for scripts/f1_full_gate_cost.py
      printf '%s\t%s\t%s\t%s\n' "$STEP" "$SLURM_JOB_ID" $((SECONDS - FROM)) "$rc" >> "$OUT/phase_seconds.tsv"; FROM=$SECONDS
      [ "$rc" = 0 ] || break
    done ;;
  *) run_step "$F1_STEP" || rc=$? ;;
esac
phase game end, rc $rc
cp -r "$PROBE" "$OUT/logs/probe_$SLURM_JOB_ID" || echo "NOTE no probe files"
curl -sf -m 20 "http://127.0.0.1:$PORT/metrics" > "$OUT/logs/vllm_metrics_$SLURM_JOB_ID.txt" || echo "NOTE no metrics"
[ ! -e "$OUT/PYTEST_WAS_CALLED" ] || die "pytest was invoked"
echo "job seconds $SECONDS"
exit "$rc"
