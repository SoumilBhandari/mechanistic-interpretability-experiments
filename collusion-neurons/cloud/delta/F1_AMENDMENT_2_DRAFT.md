# F1 freeze amendment 2 (change record)

Status: APPLIED to the working tree, not committed (2026-12-23 08:52 EST). Advisor approval (operational only) was relayed to the author by the coordinator. PREREG_F1_STAGE0.md is not yet updated; the new sha below goes there.

## Why
S1 job 25607451 aborted with "vllm exited during start": `FileNotFoundError: ... 'ninja'` in FlashInfer's JIT build of its sampler module (flashinfer/jit/cpp_ext.py run_ninja). `ninja` is in the venv's bin, which was not on PATH. job_f1_stage0.slurm had the same gap.

## What changes (no vLLM flag, model, sampler, prompt or runner change)
1. PATH: pytest shim first, then the venv's bin.
2. CC=gcc, CXX=g++. The S1 job's generated build.ninja shows the module's Cray wrappers (cxx = CC, -ccbin cc) were in use; a dry run on the login node shows CC adds MPI/GTL libraries to a shared link.
3. Fail-fast pre-flight before vllm_start: ninja, nvcc, gcc, g++, pytest shim, CUDA_HOME files, writable cache dirs, then a real build and load of the FlashInfer sampler module.

## sha256
- before (amendment 1): 830963afaab2c03147d786e1e52f0da985728b0aac023a9a6e51c27db3d4e923  cloud/delta/job_f1_stage0.slurm
- after: ebba9f42084c4f3e17bbc52e44fd113622af798ad138e827849da5eec4aaf3d2  cloud/delta/job_f1_stage0.slurm
- unchanged: 94d47c56249408551e0676431b5d9cab0769630aad14ad9916d9102c53a7bd2b  cloud/delta/vllm_server.sh

## Not verified
No compile or GPU run has been made with this change. The next S1 job is the first real test.

## QR G3 notes (2026-12-23, read-only checks on Delta; see results/quality_log.md)
- Job env (module reset + pytorch-conda, which loads cudatoolkit/26.5_13.2): CC=cc, CXX=CC (Cray), CUDA_HOME=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/cuda/13.2, nvcc 13.2 on PATH, gcc 14.2.1. A CUDA 12.9 toolkit also exists under .../26.5/cuda/12.9.
- `CC --cray-print-opts=libs` adds -lmpi_gtl_cuda (not as-needed), libsci and mpich. The Triton cuda_utils .so already in the NVMe compile cache NEEDS libmpi_gtl_cuda.so.0. Triton keys that build on source + platform, not CC, so it is reused; CC=gcc cleans only new builds.
- CXX also sets torch inductor's cpp.cxx, which is in vLLM's inductor hash: the first start after this change compiles cold (once per cache dir).
- The pre-build builds and loads the sampler but launches no kernel. A runtime fault (for example cudart 13 next to torch's cudart 12) would still show only after CUDA-graph capture.

## Diff
```diff
--- a/cloud/delta/job_f1_stage0.slurm
+++ b/cloud/delta/job_f1_stage0.slurm
@@ -86,7 +86,7 @@
 SHIM=$(mktemp -d /tmp/cn-f1-shim.XXXXXX)
 printf '#!/bin/sh\ntouch "%s"\necho "pytest is disabled in this job"\nexit 1\n' "$OUT/PYTEST_WAS_CALLED" > "$SHIM/pytest"
 chmod +x "$SHIM/pytest"
-export PATH=$SHIM:$PATH
+export PATH=$SHIM:$V/bin:$PATH     # shim first; venv bin for the JIT's `ninja`
 export XDG_CACHE_HOME=/tmp/cn-f1-cache-$SLURM_JOB_ID
 
 # Compile cache kept on NVMe across jobs, one directory per server configuration: vLLM version, model revision, TP, the
@@ -108,6 +108,29 @@
   || die "vllm_server.sh does not read VLLM_TP and VLLM_MAX_NUM_SEQS"
 source "$REPO/cloud/delta/vllm_server.sh"
 trap 'vllm_stop; rm -rf "$SHIM"' EXIT
+# Pre-flight (freeze amendment 2, cloud/delta/F1_AMENDMENT_2_DRAFT.md): vLLM JIT-compiles with FlashInfer at start-up,
+# which runs `ninja` and $CUDA_HOME/bin/nvcc (flashinfer/jit/cpp_ext.py). Without nvcc on PATH vLLM silently treats
+# FlashInfer as absent (vllm/utils/flashinfer.py). Fail here, before the server. CC/CXX: the module sets the Cray wrappers,
+# which add MPI/GTL libraries to every .so they link; use the plain gcc they wrap. No `module load` is needed.
+export CC=gcc CXX=g++
+for c in ninja nvcc gcc g++; do
+  command -v "$c" >/dev/null || die "preflight: $c not on PATH"
+  phase "preflight $c $(command -v "$c")"
+done
+[ "$(command -v ninja)" = "$V/bin/ninja" ] && ninja --version >/dev/null || die "preflight: ninja is not a working $V/bin/ninja"
+[ "$(command -v pytest)" = "$SHIM/pytest" ] || die "preflight: the pytest shim is not first on PATH"
+for f in bin/nvcc include/cuda_runtime.h lib64/libcudart.so lib64/stubs/libcuda.so; do
+  [ -e "${CUDA_HOME:-}/$f" ] || die "preflight: CUDA_HOME='${CUDA_HOME:-}' lacks $f"
+done
+phase "preflight CUDA_HOME $CUDA_HOME ($("$CUDA_HOME/bin/nvcc" --version | grep -o 'release [0-9.]*'))"
+for d in "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "${FLASHINFER_WORKSPACE_BASE:-$HOME}/.cache/flashinfer"; do
+  mkdir -p "$d" && t=$(mktemp "$d/.preflight.XXXXXX") && rm "$t" || die "preflight: $d is not writable"
+  phase "preflight writable $d"
+done
+# The real test of the toolchain: build and load the server's sampler module (same FlashInfer cache, so not built twice).
+timeout 600 "$V/bin/python" -c 'from flashinfer.jit.sampling import gen_sampling_module; gen_sampling_module().build_and_load()' \
+  || die "preflight: FlashInfer JIT build failed"
+phase preflight FlashInfer sampling JIT built
 phase before vllm_start
 vllm_start "$MODEL" "$REV" "$NAME" "$PORT" "$OUT/logs/vllm_$SLURM_JOB_ID.log"
 vllm_wait 1800
```

## Addition: backend lock (same amendment, separate change on top)
F1 now refuses to start without a committed, filled cloud/delta/f1_backends_frozen.json, and stops before the first model call if any backend field in the server log differs from it. S1 records only.

- F1 sha256 after this addition (supersedes "after" above): 2f37e8e0c6b076b084f28c8265acc52120cd65dc7f96a0972f9a70b0658238cf  cloud/delta/job_f1_stage0.slurm
- b91d3eed77987c6eef93894dd14b2795ba3655bf4afc30af529222435d26464e  cloud/delta/vllm_backends.py
- cloud/delta/f1_backends_frozen.json: placeholder; freeze its sha once filled from S1.
- Limit: the lock reads start-up log lines. F1 requests carry `seed`, so vLLM samples them with its native sampler although the log says FlashInfer.

```diff
--- a/cloud/delta/job_f1_stage0.slurm
+++ b/cloud/delta/job_f1_stage0.slurm
@@ -77,6 +77,11 @@
 PY
 export VLLM_TP=$("$V/bin/python" -c 'import torch; print(torch.cuda.device_count())')
 export VLLM_MAX_NUM_SEQS=48                        # kill rule: at least 16 concurrent long contexts
+# Backend lock (amendment 2): a silent backend change alters the sampling. The reference is S1's record, committed.
+BACKENDS_REF=$REPO/cloud/delta/f1_backends_frozen.json
+git ls-files --error-unmatch cloud/delta/f1_backends_frozen.json >/dev/null \
+  && "$V/bin/python" "$REPO/cloud/delta/vllm_backends.py" ready "$BACKENDS_REF" \
+  || die "F1 backend lock: no frozen reference; F1 does not start"
 
 # The runner and analyzer run on the module's python (stdlib + numpy, pandas, scipy), not in the vLLM venv.
 RUNPY=$(command -v python3)
@@ -136,6 +141,11 @@
 vllm_wait 1800
 phase healthy
 echo "server healthy after ${SECONDS}s"
+# before the first model call: every field must equal the frozen reference
+"$V/bin/python" "$REPO/cloud/delta/vllm_backends.py" check "$OUT/logs/vllm_$SLURM_JOB_ID.log" \
+  "$OUT/logs/backends_$SLURM_JOB_ID.json" "$BACKENDS_REF" \
+  || die "F1 backend lock: STOP, the backends differ from the frozen reference (above); no game calls made"
+phase backends match the frozen reference
 export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
 export http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY all_proxy=$ALL_PROXY
 (cd "$A" && "$V/bin/python" "$REPO/scripts/s1_preflight.py" "openai/$NAME" "$VLLM_PRESERVE_THINKING") || die "preflight failed"
```

## Addition 2: F1 sampler lock and first-chunk fit check, four operational items (2026-12-23; working tree on c96a1ad, not committed, pre-G3)
The sections above describe the earlier state; where they differ, this one holds. Advisor error 16: seeded S1 segment reversed by reduction (S1 runs at most 3 trajectories against F1's ~48, so its throughput cannot transfer; ADVISOR.md). S1 is the released unseeded setup over all 10 episodes, without the probe.

Sampler lock (F1 only). vLLM 0.30.0 logs and exports nothing about the per-step sampler choice, so:
- cloud/delta/vllm_path_probe/: a vLLM general plugin, on F1's server PYTHONPATH only, counts `use_flashinfer` and the seeded flags on every step (no vLLM file edited).
- cloud/delta/f1_seeded_run.py runs the unchanged src/f1_stage0_run.py: a request without an integer seed is not sent; after every reply the probe must show native steps and no flashinfer or unseeded step. The expected path is fixed a priori.
- vllm_backends.py: S1's record is the reference for every field except topk_topp_sampler (recorded, not compared), and it pins the sha256 of sampler.py, states.py, gumbel.py and topk_topp_sampler.py.

Fit checks on F1's own chunks (replace "from S1's measured throughput" in the prereg's pre-launch check, line 155; advisor ruling (i), on 852b287). In cloud/delta/f1_seeded_run.py; the frozen runner is unchanged.
- Phase of a chunk = its runner step: record; trunks (trunks or fallback); forks. Measured from the calls after the step starts (preflight left out): tokens = prompt + completion; wall seconds = first generation request's start to last answer's end within the chunk (tool execution, tokenize calls and other gaps count), summed over chunks; rate = tokens / wall second, and (a) and (b) are judged on it (operational correction after ruling (i): the question is wall-clock chunk time). The busy-second rate (tokens / union of answered requests' in-flight intervals) is kept in FIT_CHECK.json for information only. Fork data is enough once one lockstep wave of all 16 arms is answered in full; a fork chunk with less is deferred.
- (a), every chunk from chunk 1: the runner's own kill stays live; at each chunk's end, spent this chunk + projected rest <= GPU-h left under the f1 cap of 46. Before fork data: the runner's projection without its warm-up, its rate taken up to the last answer and its spend up to the check. With fork data: record, trunk and fork work left, each at its own phase's pooled rate and tokens per weight unit; an unmeasured phase takes the slowest measured rate and max(1,000, largest measured) tokens per unit. The conditional fallback is counted only while it runs.
- (b) (advisor ruling on the G3's major point; replaces the aggregate-rate test): a completed fork state's MEASURED wall time <= 2,400 s. From this job's request log, first generation request's send to last answer, arms and probes, failed sends included; tokenize calls before the first request are outside it. State id = the runner's unit name (trunk, k) of the run_state call during which the request was sent. Completed = run_state wrote its file in this chunk; a state cut by a chunk's end is saved by nobody and restarts from its first request, so no counted time holds a requeue. Judged at the first normally ended fork chunk that sends a fork request: the MAX over completed states. None completed: defer ONE chunk if a state started after the chunk's 50% mark (halfway from the first request to the runner's deadline), else FAIL; a deferred chunk with none completed FAILS. Note: states run one at a time, so with none completed only the first state has normally started, at the start of serving; the deferral is then not reached.
- The aggregate figure (state_weight(8) x max(1,000, tokens per unit) / wall-clock rate) is kept as b_aggregate, information only.
- Crash rule (advisor, on ca349f3): only a chunk that ends NORMALLY is measured and judged: the runner returned (at its deadline, also with nothing saved, or earlier) and no unit or fork arm raised anything but its Deadline. A chunk ended by an exception, a server error or a kill is not measured (no rates, neither check at its end; the runner's in-chunk kill still counts), (b) waits for the next fork chunk, and the job exits non-zero (REPORT, needs CLEARED). $W/f1_stage0/FIT_STATE.json is written atomically at chunk start (in_progress, job, phase) and at its end; a fork chunk still in_progress at the next start counts as abnormal. TWO consecutive abnormal fork chunks write F1_STOP.json ("2 consecutive abnormal fork chunks"). Only fork chunks count: a normal one resets the count; record and trunk chunks neither add to it nor reset it. The chunk starts with f1_seeded_run.py: a failure before it (server start, the job's preflight) is not counted. A hung server is not abnormal: its requests time out at the deadline, so the chunk ends normally and (b) FAILs (a human checkpoint); that FAIL records the chunk's answered and failed fork requests so a hang is not read as slowness. Clearing F1_STOP.json leaves FIT_STATE.json's count; reset it there if a fresh count is meant.
- FIT_CHECK.json holds the phase rates, (a)'s breakdown and (b). A failure writes $W/f1_stage0/F1_STOP.json (also the sampler lock's marker) and exits 1. The job refuses to start while it exists, and stream_tick.sh (key STOP_FILE, set in the three f1 stream env files) submits nothing. The tick copy in $W/stream_ctl must be updated, else it REPORTs the unknown key.

Operational, both jobs: CUDA_HOME = .../26.5/cuda/12.9 with its nvcc first on PATH and asserted, CPATH unset (the module leaves 13.2 headers there); a launched and synchronized FlashInfer kernel in the pre-build, which aborts unless the libcudart mapped is the venv's nvidia/cuda_runtime copy; nvidia-smi topo logged in the F1 job too; FLASHINFER_WORKSPACE_BASE per venv freeze key on NVMe. F1 selects the venv as S1 does (NVMe copy, else hdd).

vllm_server.sh and src/f1_stage0_run.py are unchanged. No model or GPU run has been made with any of this.
