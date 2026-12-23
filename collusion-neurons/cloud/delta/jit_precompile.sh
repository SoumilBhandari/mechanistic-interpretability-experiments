#!/bin/bash
# Compile-only check of the FlashInfer sampler JIT build, with the S1/F1 jobs' environment (cloud/delta/jit_env.sh).
# No GPU, no model, no charged GPU-h. Run on a Delta LOGIN node or a CPU partition, after `source cloud/delta/env.sh`:
#   bash cloud/delta/jit_precompile.sh          # A40 (sm 8.6), what both jobs use by default
#   bash cloud/delta/jit_precompile.sh 8.0      # A100
# It writes into the jobs' own FlashInfer cache (ninja rebuilds there if a job's command differs). It does not load the
# .so or launch a kernel: the job's preflight still does both. It also does not run the job's check_venv (needs GPUs), so
# a job that falls back from the NVMe copy to the hdd venv builds again.
set -euo pipefail
: "${W:?source cloud/delta/env.sh first}"
die() { echo "ABORT: $*"; exit 1; }
ARCH=${1:-8.6}
case $ARCH in 8.6|8.0) ;; *) die "unknown GPU arch $ARCH (8.6 = A40, 8.0 = A100)" ;; esac
source "$(cd "$(dirname "$0")" && pwd)/jit_env.sh"
jit_pick_venv "$W/venv_vllm"
jit_build_env
export PATH=$V/bin:$PATH                  # venv bin for `ninja`
for c in ninja nvcc gcc g++; do
  command -v "$c" >/dev/null || die "preflight: $c not on PATH"
done
[ "$(command -v ninja)" = "$V/bin/ninja" ] || die "preflight: ninja is not $V/bin/ninja"
[ "$(command -v nvcc)" = "$CUDA_HOME/bin/nvcc" ] || die "preflight: nvcc is $(command -v nvcc), not $CUDA_HOME/bin/nvcc"
jit_check_headers
echo "venv $V"
echo "CUDA_HOME $CUDA_HOME"
echo "CPATH $CPATH"
echo "FLASHINFER_WORKSPACE_BASE $FLASHINFER_WORKSPACE_BASE"
# Without a GPU FlashInfer cannot detect the arch (it names the cache directory and the -gencode flag): state it.
FLASHINFER_CUDA_ARCH_LIST=$ARCH CUDA_VISIBLE_DEVICES= nice -n 15 timeout 900 "$V/bin/python" -c '
from flashinfer.jit.sampling import gen_sampling_module
spec = gen_sampling_module()
spec.build(need_lock=True)          # ninja only: build_and_load would also load the .so
assert spec.jit_library_path.is_file(), spec.jit_library_path
print("built", spec.jit_library_path)
' || die "FlashInfer sampler build failed"
echo "JIT precompile OK (sm $ARCH)"
