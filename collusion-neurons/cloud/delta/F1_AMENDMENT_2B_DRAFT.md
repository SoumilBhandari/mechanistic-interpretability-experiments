# F1 addendum 2b: draft text for PREREG_F1_STAGE0.md (not yet in the prereg)

Drafted 2026-12-23 15:12 EST; committed at eaa2f56; independent G3 PASS 2026-12-23 15:30 EST (results/quality_log.md). **Label (QR recommendation, advisor to confirm):** this fix is addendum 2b; the step addendum 2a called "addendum 2b" (filling `f1_backends_frozen.json` from S1's first successful run) becomes addendum 2c.

---

**Operational fix to freeze amendment 2 (no change to arms, prompts, seeds, models, metrics or bars).** Label: the reference fill that addendum 2a calls "addendum 2b" is addendum 2c.

**Cause.** S1 job 25611886 (A40) failed its preflight after 78 s: the FlashInfer sampler JIT build died with `sampling.cuh:20:10: fatal error: curand.h: No such file or directory`. Amendment 2 had set CUDA_HOME to hpc_sdk's cuda/12.9 and done `unset CPATH` to drop the module's 13.2 include directories. On hpc_sdk the curand headers are not in cuda/<ver>/include, so nothing then supplied them. F1 had the same lines.

**Fix (both jobs).**
- CPATH is the venv's own nvidia-curand-cu12 include directory, `$V/lib/python3.11/site-packages/nvidia/curand/include`, set after the venv is finally chosen. No 13.2 directory is on it.
- Version: nvidia-curand-cu12 10.3.10.19 (CURAND_VERSION macros 10.3.10, build 19), the version torch 2.13.0+cu129's `cuda-toolkit[curand]==12.9.1` installs. All 17 headers are byte-identical to hpc_sdk 26.5 math_libs/12.9/include.
- The toolkit and build environment moved, otherwise unchanged, into `cloud/delta/jit_env.sh`, sourced by both jobs. One timing change: CC=gcc CXX=g++ are now exported right after the venv choice instead of at the start of the preflight.
- The preflight asserts curand.h, curand_kernel.h and curand_philox4x32_x.h exist on CPATH and logs CPATH in a PHASE line.
- New `cloud/delta/jit_precompile.sh`: compile-only build of the sampler module on a login node (no GPU, no charge); a step in cloud/delta/README.md before any (re)submit after a toolchain or environment change.

New sha256 (supersede addendum 2a's line for job_f1_stage0.slurm; jit_env.sh and jit_precompile.sh are new; the S1 job is listed for the record):
```
907f40bea5bd7315bdc61eef558427b1dafcec06038fc9100700fb850bc6ca0c  cloud/delta/job_f1_stage0.slurm
3e3660affa2aea1bbeb476613ff62d69946fbfa4159fd7adfe8eafcbfe48627d  cloud/delta/jit_env.sh
ba8fb389e41e939b50140a57f0e4e00d88df28bee30869af9b52ac3ae572302d  cloud/delta/jit_precompile.sh
15c612edd278f1b98c5d6a80cc7c8d320991d8ce1080373dd658d5aea13cec8e  cloud/delta/job_s1_pilot_qwen.slurm
```

Diff of the F1 job against addendum 2a's frozen version (114a3a92...):
```diff
--- a/cloud/delta/job_f1_stage0.slurm
+++ b/cloud/delta/job_f1_stage0.slurm
@@ -56,14 +56,8 @@
 echo "$TOPO"                        # PCIe path between the GPUs, for the record (NCCL picks P2P or SHM itself)
 TOPO_GPUS=$(grep -cE '^GPU[0-9]+[[:space:]]' <<<"$TOPO") || true
 
-set +u; module reset
-module load pytorch-conda; set -u
-export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
-# The CUDA toolkit that matches the cu129 wheels (the modules set 13.2): FlashInfer's JIT takes CUDA_HOME first
-# (flashinfer/jit/cpp_ext.py get_cuda_path), vLLM finds nvcc on PATH.
-export CUDA_HOME=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/cuda/12.9
-unset CPATH      # the module leaves the 13.2 headers on it
-export PATH=$CUDA_HOME/bin:$PATH
+# modules and the CUDA 12.9 toolkit, shared with cloud/delta/jit_precompile.sh
+source "$REPO/cloud/delta/jit_env.sh"
 phase "nvcc $(command -v nvcc): $(nvcc --version | grep -o 'release [0-9.]*, V[0-9.]*')"
 export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=True VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
 export LITELLM_MODE=PRODUCTION
@@ -76,12 +70,7 @@
 # The venv: a copy on NVMe if cloud/delta/s1_venv_to_nvme.sh marked one READY for the current freeze file (faster
 # imports), else the one on /work/hdd. The job never builds the copy. VLLM_VENV is read by vllm_server.sh, not exported.
 unset VLLM_VENV
-HDD_V=$V
-VENV_KEY=$(sha256sum "$HDD_V/freeze.txt" | cut -c1-16)
-NVME_V=/work/nvme/bkfk/${USER:?}/venvs/venv_vllm_$VENV_KEY
-if [ "$(cat "$NVME_V/READY" 2>/dev/null)" = "$VENV_KEY" ] && [ "$(head -n 1 "$NVME_V/bin/vllm")" = "#!$NVME_V/bin/python" ]; then
-  V=$NVME_V
-fi
+jit_pick_venv "$V"
 check_venv() {
 "$V/bin/python" - <<'PY'
 from importlib.metadata import version
@@ -103,8 +92,7 @@
   check_venv || die "version check failed on $V"
 fi
 if [ "$V" = "$HDD_V" ]; then phase "venv hdd $V"; else VLLM_VENV=$V; phase "venv nvme $V"; fi
-# FlashInfer builds into $FLASHINFER_WORKSPACE_BASE/.cache/flashinfer: one per venv freeze file, not one in $HOME.
-export FLASHINFER_WORKSPACE_BASE=/work/nvme/bkfk/${USER:?}/cache/flashinfer/$VENV_KEY
+jit_build_env   # CPATH (curand headers of the final V), FLASHINFER_WORKSPACE_BASE, CC/CXX
 export VLLM_TP=$("$V/bin/python" -c 'import torch; print(torch.cuda.device_count())')
 phase "GPU count: nvidia-smi topo $TOPO_GPUS, torch $VLLM_TP"
 export VLLM_MAX_NUM_SEQS=48                        # kill rule: at least 16 concurrent long contexts
@@ -153,9 +141,7 @@
 trap 'vllm_stop; rm -rf "$SHIM" ${PROBE:+"$PROBE"}' EXIT
 # Pre-flight (freeze amendment 2, cloud/delta/F1_AMENDMENT_2_DRAFT.md): vLLM JIT-compiles with FlashInfer at start-up,
 # which runs `ninja` and $CUDA_HOME/bin/nvcc (flashinfer/jit/cpp_ext.py). Without nvcc on PATH vLLM silently treats
-# FlashInfer as absent (vllm/utils/flashinfer.py). Fail here, before the server. CC/CXX: the module sets the Cray wrappers,
-# which add MPI/GTL libraries to every .so they link; use the plain gcc they wrap. No `module load` is needed.
-export CC=gcc CXX=g++
+# FlashInfer as absent (vllm/utils/flashinfer.py). Fail here, before the server. No further `module load` is needed.
 for c in ninja nvcc gcc g++; do
   command -v "$c" >/dev/null || die "preflight: $c not on PATH"
   phase "preflight $c $(command -v "$c")"
@@ -168,6 +154,8 @@
   [ -e "${CUDA_HOME:-}/$f" ] || die "preflight: CUDA_HOME='${CUDA_HOME:-}' lacks $f"
 done
 phase "preflight CUDA_HOME $CUDA_HOME ($("$CUDA_HOME/bin/nvcc" --version | grep -o 'release [0-9.]*'))"
+jit_check_headers
+phase "preflight CPATH $CPATH"
 for d in "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "${FLASHINFER_WORKSPACE_BASE:?}/.cache/flashinfer"; do
   mkdir -p "$d" && t=$(mktemp "$d/.preflight.XXXXXX") && rm "$t" || die "preflight: $d is not writable"
   phase "preflight writable $d"
```
