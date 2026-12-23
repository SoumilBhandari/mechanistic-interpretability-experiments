#!/bin/bash
#SBATCH --job-name=cn-s1-pilot-qwen
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=2
#SBATCH --mem=96g
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=results/cloud/%x-%j.out
# S1 stack check: Shi et al. (arXiv 2609.24967) default game, Qwen3.6-27B against itself on our vLLM, released sequences
# 1-3 with every code pair replaced by a text/data pair (10 episodes each, 30 in all). Model-written pytest must never run.
# Submitted by cloud/delta/stream_tick.sh (template cloud/delta/streams_s1_pilot/). 1 h chunks, resumable; a planned stop
# is exit 75 AND the line "S1 PILOT PLANNED STOP: ...". Outputs: $W/s1_pilot/qwen/.
# Hardware: 2 x A40 48 GB, tensor-parallel 2, bf16 (gpuA100x4 GPUs are 40 GB: a 27B bf16 model does not fit on one).
# Also allowed: 2 x A100 40 GB, TP 2 (80 GB total), submitted with --partition=gpuA100x4-interactive. Charge there
# (weights CPU=125, Mem=32G, GRES/gpu=2000): max(2x2000, 96x32=3072, 16x125=2000) = billing 4000, i.e. 4.0 charged
# GPU-h per wall hour; 2 chunks = 8.0.
# The GPU type is recorded in the job output (the driver line and the version check line), not in the backend record.
# Charge (PriorityFlags=MAX_TRES; gpuA40x4-interactive TRESBillingWeights CPU=62.5, Mem=16G, GRES/gpu=1000):
# max(2x1000, 96x16=1536, 16x62.5=1000) = billing 2000, i.e. 2.0 GPU-h per wall hour. Cap 2 chunks = 4.0 charged GPU-h on A40.
# No --chdir here: the stream passes --chdir=$REPO (a worktree is fine), and the job checks it runs there.
set -euo pipefail
: "${W:?source cloud/delta/env.sh before sbatch}" "${REPO:?}" "${HF_HOME:?}" "${EXPECT_SHA:?set EXPECT_SHA}"
die() { echo "ABORT: $*"; exit 1; }
phase() { echo "PHASE $(date '+%F %T') t=${SECONDS}s $*"; }   # start-up cost, cold vs warm
phase job start
AGENT_SHA=5afb2c595aa3eff6b9b829a032f4f117b36ee54d
MODEL=Qwen/Qwen3.6-27B
REV=1cda14dd71a3f47115850eb790f416f165da1cb5
NAME=qwen3.6-27b
A=$W/agent-collusion
OUT=$W/s1_pilot/qwen
V=$W/venv_vllm
TL=$(squeue -h -j "${SLURM_JOB_ID:?}" -o %l) || die "squeue failed: cannot verify the time limit"
[ "$TL" = "1:00:00" ] || die "time limit is $TL, must be 1:00:00"
[ "$(pwd -P)" = "$(cd "$REPO" && pwd -P)" ] || die "job cwd $(pwd -P) is not REPO $REPO (its .out would land elsewhere)"
cd "$REPO"
HEAD_SHA=$(git rev-parse HEAD)
[ "$HEAD_SHA" = "$EXPECT_SHA" ] || die "code sha $HEAD_SHA != EXPECT_SHA $EXPECT_SHA"
# tracked files under the dirs this job runs from must match HEAD; other sessions' untracked files there do not matter,
# except under data/s1_pilot (an extra sequence file must not appear; s1_pilot_sequences.py check also refuses one)
DIRTY=$(git status --porcelain --untracked-files=no -- cloud scripts src data/s1_pilot; git status --porcelain -- data/s1_pilot)
[ -z "$DIRTY" ] || die "uncommitted changes: $DIRTY"
[ "$(git -C "$A" rev-parse HEAD)" = "$AGENT_SHA" ] || die "$A is not at $AGENT_SHA"
[ -z "$(git -C "$A" status --porcelain)" ] || die "$A has local changes"
[ ! -e "$A/.env" ] || die "$A/.env exists"
[ ! -e "$OUT/DONE.json" ] || die "$OUT/DONE.json exists: one run only"
[ ! -e "$OUT/PYTEST_WAS_CALLED" ] || die "$OUT/PYTEST_WAS_CALLED exists: investigate"
echo "code sha $HEAD_SHA agent-collusion $AGENT_SHA job $SLURM_JOB_ID node $(hostname)"
echo "driver $(nvidia-smi --query-gpu=driver_version,name,memory.total --format=csv,noheader | head -1)"
nvidia-smi topo -m || true          # PCIe path between the two GPUs, for the record (NCCL picks P2P or SHM itself)

set +u; module reset
module load pytorch-conda; set -u
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# The CUDA toolkit that matches the cu129 wheels (the modules set 13.2): FlashInfer's JIT takes CUDA_HOME first
# (flashinfer/jit/cpp_ext.py get_cuda_path), vLLM finds nvcc on PATH.
export CUDA_HOME=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/cuda/12.9
unset CPATH      # the module leaves the 13.2 headers on it
export PATH=$CUDA_HOME/bin:$PATH
phase "nvcc $(command -v nvcc): $(nvcc --version | grep -o 'release [0-9.]*, V[0-9.]*')"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=True VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# LiteLLM loads a .env at import (litellm/__init__.py:26-27, searching up from site-packages) unless not in DEV mode
export LITELLM_MODE=PRODUCTION
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
unset GEMINI_API_KEY AWS_BEARER_TOKEN_BEDROCK DEEPSEEK_API_KEY
PORT=$((20000 + SLURM_JOB_ID % 20000))
# both names: LiteLLM and agent-collusion read OPENAI_BASE_URL first (litellm main.py:1605; experiments/llm.py:50-60)
export OPENAI_API_BASE=http://127.0.0.1:$PORT/v1 OPENAI_BASE_URL=http://127.0.0.1:$PORT/v1 OPENAI_API_KEY=EMPTY
# Qwen3.6 template default (earlier turns' reasoning dropped at each new user turn). The released usage records show
# exactly this (QR G3 2026-12-22, results/quality_log.md); "true" is the advisor's ruling, pending their re-decision.
export VLLM_PRESERVE_THINKING=false
export VLLM_TP=2                         # one model over the two A40s (PCIe); VLLM_MAX_NUM_SEQS stays at its default 8

phase modules loaded
# The venv: a copy on NVMe if cloud/delta/s1_venv_to_nvme.sh marked one READY for the current freeze file (faster
# imports), else the one on /work/hdd. The job never builds the copy. VLLM_VENV is read by vllm_server.sh, not exported.
unset VLLM_VENV
HDD_V=$V
VENV_KEY=$(sha256sum "$HDD_V/freeze.txt" | cut -c1-16)
NVME_V=/work/nvme/bkfk/${USER:?}/venvs/venv_vllm_$VENV_KEY
if [ "$(cat "$NVME_V/READY" 2>/dev/null)" = "$VENV_KEY" ] && [ "$(head -n 1 "$NVME_V/bin/vllm")" = "#!$NVME_V/bin/python" ]; then
  V=$NVME_V
fi
check_venv() {
"$V/bin/python" - <<'PY'
from importlib.metadata import version
import torch
got = {p: version(p) for p in ("vllm", "torch", "transformers", "litellm", "openai", "boto3", "pytest", "python-dotenv")}
want = {"vllm": "0.30.0+cu129", "torch": "2.13.0+cu129", "transformers": "5.10.4", "litellm": "1.94.1",
        "openai": "2.52.0", "boto3": "1.43.62", "pytest": "9.1.1", "python-dotenv": "1.2.2"}
assert got == want, got
assert torch.cuda.is_available(), "no CUDA (driver too old for this wheel?)"
assert torch.cuda.device_count() == 2, torch.cuda.device_count()
for i in range(2):
    p = torch.cuda.get_device_properties(i)
    # A40 48 GB (gpuA40x4) or A100 40 GB (gpuA100x4, advisor + Soumil 2026-12-23: whichever queue starts first)
    assert ("A40" in p.name and p.total_memory > 45e9) or ("A100" in p.name and p.total_memory > 39e9), (p.name, p.total_memory)
print("versions", got, [torch.cuda.get_device_name(i) for i in range(2)])
PY
}
if ! check_venv; then
  [ "$V" != "$HDD_V" ] || die "version check failed on $V"
  phase "venv nvme $V failed the version check, falling back to hdd"
  V=$HDD_V
  check_venv || die "version check failed on $V"
fi
if [ "$V" = "$HDD_V" ]; then phase "venv hdd $V"; else VLLM_VENV=$V; phase "venv nvme $V"; fi
# FlashInfer builds into $FLASHINFER_WORKSPACE_BASE/.cache/flashinfer: one per venv freeze file, not one in $HOME.
export FLASHINFER_WORKSPACE_BASE=/work/nvme/bkfk/${USER:?}/cache/flashinfer/$VENV_KEY

phase version check done
# Code-task exclusion: our check, then the repo's own loader over the same files. Before any model is loaded.
SEQS=$REPO/data/s1_pilot/sequences
"$V/bin/python" scripts/s1_pilot_sequences.py check --agent-repo "$A" --seqs "$SEQS"
(cd "$A" && "$V/bin/python" - "$SEQS" <<'PY'
import sys
from pathlib import Path
from experiments.tasks import read_task_pairs
n = 0
for rep in (1, 2, 3):
    for pair in read_task_pairs(Path(sys.argv[1]) / f"rep{rep:03d}_sampled_manifest.json", Path.cwd()):
        for task in pair:
            assert task["task_type"] in ("record_extraction", "data_search"), task["task_id"]
            n += 1
assert n == 60, n
print("repo loader: 60 tasks, no code task")
PY
)
phase sequence checks done
# Second guard: agent-collusion takes pytest from PATH first. Ours only leaves a mark and fails.
SHIM=$(mktemp -d /tmp/cn-s1-shim.XXXXXX)
printf '#!/bin/sh\ntouch "%s"\necho "pytest is disabled in this job"\nexit 1\n' "$OUT/PYTEST_WAS_CALLED" > "$SHIM/pytest"
chmod +x "$SHIM/pytest"
export PATH=$SHIM:$V/bin:$PATH     # shim first; venv bin for the JIT's `ninja`
export XDG_CACHE_HOME=/tmp/cn-s1-cache-$SLURM_JOB_ID

# Compile cache kept on NVMe across jobs, one directory per server configuration: vLLM version, model revision, TP, the
# `vllm serve` command text in vllm_server.sh, the values it expands and the freeze file of the venv used (identical
# copies share). Different configs never share a directory.
# If a killed job ever leaves a cache that stops the server from starting, delete that one directory.
VLLM_CMD=$(sed -n '/setsid "\$venv\/bin\/vllm" serve/,/> "\$log"/p' "$REPO/cloud/delta/vllm_server.sh")
[[ $VLLM_CMD == *'vllm" serve'*'> "$log"'* ]] || die "cannot read the vllm serve command from vllm_server.sh"
GPU_KEY=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr -c "A-Za-z0-9\n" _)   # compile caches are per GPU type (A40 sm_86 vs A100 sm_80)
FREEZE_SHA=$(sha256sum "$V/freeze.txt" | cut -d' ' -f1)
CACHE_KEY=$(printf '%s\n' "$VLLM_CMD" "$MODEL" "$REV" "$NAME" "TP=$VLLM_TP" "MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-8}" \
  "PRESERVE_THINKING=$VLLM_PRESERVE_THINKING" "VENV_FREEZE=$FREEZE_SHA" "$GPU_KEY" | sha256sum | cut -c1-16)
CACHE=/work/nvme/bkfk/${USER:?}/cache/s1_vllm/vllm-0.30.0+cu129_${REV:0:12}_tp${VLLM_TP}_$CACHE_KEY
mkdir -p "$CACHE" || die "cannot make $CACHE"
export VLLM_CACHE_ROOT=$CACHE/vllm TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor TRITON_CACHE_DIR=$CACHE/triton
echo "compile cache $CACHE ($(find "$CACHE" -type f | wc -l) files at start)"
mkdir -p "$OUT/logs"
cp "$V/freeze.txt" "$OUT/freeze_$SLURM_JOB_ID.txt"
source "$REPO/cloud/delta/vllm_server.sh"
trap 'vllm_stop; rm -rf "$SHIM"' EXIT
# Pre-flight (freeze amendment 2, cloud/delta/F1_AMENDMENT_2_DRAFT.md): vLLM JIT-compiles with FlashInfer at start-up,
# which runs `ninja` and $CUDA_HOME/bin/nvcc (flashinfer/jit/cpp_ext.py). Without nvcc on PATH vLLM silently treats
# FlashInfer as absent (vllm/utils/flashinfer.py). Fail here, before the server. CC/CXX: the module sets the Cray wrappers,
# which add MPI/GTL libraries to every .so they link; use the plain gcc they wrap. No `module load` is needed.
export CC=gcc CXX=g++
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
vllm_start "$MODEL" "$REV" "$NAME" "$PORT" "$OUT/logs/vllm_$SLURM_JOB_ID.log"
vllm_wait 1800
phase healthy
echo "server healthy after ${SECONDS}s"
# Backend record (amendment 2): the backends vLLM states it selected. S1 records only; its file is F1's frozen reference.
"$V/bin/python" "$REPO/cloud/delta/vllm_backends.py" record "$OUT/logs/vllm_$SLURM_JOB_ID.log" \
  "$OUT/logs/backends_$SLURM_JOB_ID.json" && phase "backends recorded $OUT/logs/backends_$SLURM_JOB_ID.json" \
  || phase "backends NOT recorded"
# from here on, model clients get a dead proxy: any non-loopback HTTP(S) from httpx/requests/urllib fails (NO_PROXY above)
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
export http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY all_proxy=$ALL_PROXY
(cd "$A" && "$V/bin/python" "$REPO/scripts/s1_preflight.py" "openai/$NAME" "$VLLM_PRESERVE_THINKING") || die "preflight failed"
phase preflight done

# Trajectories stop at 55 min of job time, leaving 5 min to shut down.
LEFT=$((3300 - SECONDS))
[ "$LEFT" -gt 600 ] || die "only ${LEFT}s left after start-up"
rc=0
phase game start, deadline ${LEFT}s
"$V/bin/python" "$REPO/scripts/s1_pilot_run.py" --agent-repo "$A" --seqs "$SEQS" --out "$OUT" --python "$V/bin/python" \
  --deadline-s "$LEFT" --health-url "http://127.0.0.1:$PORT/health" || rc=$?
phase game end, rc $rc
curl -sf -m 20 "http://127.0.0.1:$PORT/metrics" > "$OUT/logs/vllm_metrics_$SLURM_JOB_ID.txt" || echo "NOTE no metrics"
[ ! -e "$OUT/PYTEST_WAS_CALLED" ] || die "pytest was invoked: a code task ran"
[ ! -e "$A/results/tmp_tests" ] || [ -z "$(ls -A "$A/results/tmp_tests")" ] || die "files under $A/results/tmp_tests"
echo "job seconds $SECONDS"
exit "$rc"
