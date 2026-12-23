# SOURCED by job_s1_pilot_qwen.slurm, job_f1_stage0.slurm and jit_precompile.sh, so the FlashInfer JIT environment
# cannot drift between them. Sourcing it sets the modules and the CUDA toolkit; the functions below are called after.
set +u; module reset
module load pytorch-conda; set -u
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# The CUDA toolkit that matches the cu129 wheels (the modules set 13.2): FlashInfer's JIT takes CUDA_HOME first
# (flashinfer/jit/cpp_ext.py get_cuda_path), vLLM finds nvcc on PATH.
export CUDA_HOME=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/cuda/12.9
unset CPATH      # the module leaves the 13.2 headers on it; jit_build_env sets the one directory the JIT needs
export PATH=$CUDA_HOME/bin:$PATH

# jit_pick_venv <venv on /work/hdd>: sets V, HDD_V, VENV_KEY, NVME_V. A copy on NVMe if cloud/delta/s1_venv_to_nvme.sh
# marked one READY for the current freeze file (faster imports), else the one on /work/hdd.
jit_pick_venv() {
  V=$1
  HDD_V=$V
  VENV_KEY=$(sha256sum "$HDD_V/freeze.txt" | cut -c1-16)
  NVME_V=/work/nvme/bkfk/${USER:?}/venvs/venv_vllm_$VENV_KEY
  if [ "$(cat "$NVME_V/READY" 2>/dev/null)" = "$VENV_KEY" ] && [ "$(head -n 1 "$NVME_V/bin/vllm")" = "#!$NVME_V/bin/python" ]; then
    V=$NVME_V
  fi
}

# jit_build_env: call once V is final. Sets what the FlashInfer sampler build reads.
jit_build_env() {
  # curand*.h (sampling.cuh) is not in $CUDA_HOME/include. The venv's own nvidia-curand-cu12 headers: 10.3.10.19, the
  # version that torch 2.13.0+cu129's cuda-toolkit[curand]==12.9.1 installs.
  export CPATH=$V/lib/python3.11/site-packages/nvidia/curand/include
  # FlashInfer builds into $FLASHINFER_WORKSPACE_BASE/.cache/flashinfer: one per venv freeze file, not one in $HOME.
  export FLASHINFER_WORKSPACE_BASE=/work/nvme/bkfk/${USER:?}/cache/flashinfer/$VENV_KEY
  # CC/CXX: the module sets the Cray wrappers, which add MPI/GTL libraries to every .so they link; use the plain gcc.
  export CC=gcc CXX=g++
}

# jit_check_headers: the headers flashinfer/sampling.cuh needs beyond $CUDA_HOME/include. Needs die().
jit_check_headers() {
  local h
  for h in curand.h curand_kernel.h curand_philox4x32_x.h; do
    [ -e "${CPATH:-}/$h" ] || die "preflight: CPATH='${CPATH:-}' lacks $h (flashinfer/sampling.cuh includes it)"
  done
}
