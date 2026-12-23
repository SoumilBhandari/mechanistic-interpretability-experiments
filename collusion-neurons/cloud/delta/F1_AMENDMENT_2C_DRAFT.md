# F1 addendum 2c: draft text for PREREG_F1_STAGE0.md (not yet in the prereg)

Drafted 2026-12-23 17:45 EST (from `date`) by QR, during the G4 of S1 job 25615568. Not committed. The candidate `cloud/delta/f1_backends_frozen.json` is in the working tree, uncommitted. The advisor approves it and main commits it; then this text is pasted under addendum 2b.

---

**Freeze addendum 2c (the reference fill; operational only: no change to arms, prompts, seeds, models, metrics, bars, code or HARDWARE_FIELDS).** It fills the backend reference that amendment 2 and addenda 2a/2b left as a placeholder.

- **Source:** S1 job 25615568 (`cns.s1pilot.qwen13.a100`, gpuA100x4-interactive, node gpua098). It ran at commit 3e563d9 with job script 15c612ed and vllm_backends.py d5e1e439, the frozen versions. Its server started and its backend record was written at t = 307 s. Hardware: 2 × NVIDIA A100-SXM4-40GB (both counts 2: nvidia-smi topo rows and torch), TP 2, NVLink NV4, driver 595.112.13, CUDA 12.9. This was S1's only successful start-up. S1 stopped at 12/30 episodes under the advisor's ruling; the reference needs only the start-up.
- **Built by** `cloud/delta/f1_make_reference.py` (f180e136) from that job's own files:
  ```
  527dac1d60332eb3d7ee9f24c666b4e4f2cb1976e9ec7614417de3db60e56296  $W/s1_pilot/qwen/logs/backends_25615568.json
  0e9cdc9b599041985304d2bdd69948d5936f3c01ba7de80f14ab8ef24ee772f0  results/cloud/cns.s1pilot.qwen13.a100-25615568.out (in $W/repo_s1b)
  7be274e79cb3115801c757a5f5c8e52032ac02286d0c9a2fc9827a17c9be1776  $W/s1_pilot/qwen/freeze_25615568.txt
  ```
  `vllm_backends.py ready` accepts it. Its `backends` equal the S1 record field for field (48 fields; all REQUIRED present).
- **New sha256** (supersedes the placeholder ce559e07):
  ```
  6e50da6b92ecd29a3307630dfb51cadfc873fb4d23cf762bd4d107984c2cbcb2  cloud/delta/f1_backends_frozen.json
  ```
- **cross_hardware: true** (A100, against F1's A40). By addendum 2a, F1 therefore runs in **self mode**:
  - Every field except topk_topp_sampler and HARDWARE_FIELDS must equal this file.
  - F1's first chunk to reach a game call writes `$W/f1_stage0/backends_self_reference.json`, and every later chunk must equal that in every field.
  - HARDWARE_FIELDS are unchanged.
- **Pre-check (QR, CPU only):** S1's earlier A40 start-up log (job 25607451; it failed later, at the sampler JIT) was parsed with the frozen parser and compared with this file in self mode. Result: **no compared difference.**
  - Of the 35 log-parsed fields, 32 are equal and non-empty and 2 are empty in both (prefix_caching_disabled, hardware_fallback_messages). One differs: hardware_unavailable_communicators (SymmMem "Device capability 8.6" vs "8.0"), which is in HARDWARE_FIELDS.
  - The version, cuda_version and vLLM source-sha fields are equal because both jobs used the same venv (freeze 7be274e7). The four sampler-source sha256s were checked equal in the hdd and NVMe venvs.
  - F1's first chunk on A40 should therefore print NOTE lines (not compared) for gpu_name, gpu_memory and hardware_unavailable_communicators only.
  - Residual risk: that A40 log came from S1's configuration (8 sequences, unseeded, no path probe). F1's own first start-up is the real test, and a mismatch STOPs before any game call.
- **INSTRUMENTS.md V3** (for main to update with the commit): "cloud/delta/f1_backends_frozen.json 6e50da6b from S1 job 25615568 (A100, cross_hardware true); built and `ready`-checked; equals S1's record". The status stays UNVALIDATED until F1's first chunk passes the lock on a real server.

This replaces the prereg sentence "cloud/delta/f1_backends_frozen.json is still a placeholder ...": the reference is filled and frozen at 6e50da6b.
