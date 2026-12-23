# F1 addendum 2a: draft text for PREREG_F1_STAGE0.md (not yet in the prereg)

Drafted 2026-12-23 13:50 EST, after the advisor's ruling on the builder's readings. To paste under freeze amendment 2 after G3. The sha of the filled reference is added when it exists.

---

**Addendum 2a to freeze amendment 2 (advisor-approved; operational guard only: no change to arms, prompts, seeds, models, metrics or bars).** Cause: S1, which supplies the backend reference, may run on 2 x A100 40 GB (job 25614070) or 2 x A40 48 GB (job 25611886), whichever starts first; F1 stays on A40. Changes:

- **Backend record:** adds vllm_version, torch_version, flashinfer_version, transformers_version, cuda_version (torch.version.cuda) and gpu_name, gpu_count, gpu_memory, driver_version (nvidia-smi). All are required in any reference. Message lines that name a device capability are split into their own fields (hardware_unavailable_communicators, hardware_fallback_messages); the other lines stay in unavailable_communicators and fallback_messages.
- **Two modes, by GPU name.** *Frozen mode* (F1's GPU name equals the reference's): every field but topk_topp_sampler must equal S1's reference, the driver included (subject to the clearance file below). *Self mode* (it differs): every field but topk_topp_sampler and the hardware list below must still equal S1's reference; and F1's own start-up record is the self-reference, `$W/f1_stage0/backends_self_reference.json`, which every later chunk must equal in **every** field, the hardware and sampler fields included.
- **The hardware list, frozen** (`HARDWARE_FIELDS` in cloud/delta/vllm_backends.py; adding a field needs a new addendum):

  ```
  HARDWARE_FIELDS = ("gpu_name", "gpu_count", "gpu_memory", "driver_version", "all_reduce_backends",
                     "hardware_unavailable_communicators", "hardware_fallback_messages")
  ```

  Why each (S1 job 25607451's log and the installed vLLM 0.30.0): gpu_name, gpu_count, gpu_memory and driver_version describe the machine; all_reduce_backends depends on which communicators the device capability and GPU peer-to-peer support enable; the two hardware_* fields hold only lines naming a device capability (25607451: "SymmMemCommunicator: Device capability 8.6 not supported"). Not on the list, so compared with S1: flash_attention_version (chosen from the device capability, but removed from the list by the advisor: stricter) and, among others, the four versions, cuda_version, the vLLM source sha256s, dtype, tensor_parallel_size, compilation mode and backend, attention_backend, kv_cache_dtype, kv_cache_layout, model_runner, cudagraph_mode, the GDN kernels, the world-size line (unavailable_communicators: "FlashInfer All Reduce is disabled because it is not supported for world_size=2") and the GDN fallback line (fallback_messages: an op not built in the wheel).
- **STOP:** every mismatch in either mode, a record with a required field missing, or a self-reference that cannot be read as a complete record, writes F1_STOP.json before any game call. A driver change is such a STOP (frozen mode: against S1; self mode: against the self-reference), reported and then CLEARED by the advisor.
- **Driver clearance, the driver only:** `cloud/delta/f1_backends_cleared.json` is a committed list of entries {field: "driver_version", from, to, stop_job, reason, cleared_by}, committed empty. A driver_version is accepted if it equals that of the reference it is compared with (S1's in frozen mode, the self-reference in self mode), or if an entry's "to" equals it and that entry's "from" equals the reference's value (entries do not chain). Every other field is compared as above. Any other field name in the file, or a file that is not such a list, writes F1_STOP.json. The job refuses to start if the file exists and git does not track it, or if it differs from HEAD. The self-reference is never rewritten. Resuming after a driver STOP therefore takes a committed entry, a new EXPECT_SHA and the clearing of F1_STOP.json.
- **Node name:** every backend record (S1's later jobs and F1's) holds `node_name` beside the backends (SLURMD_NODENAME, else the hostname), and a backend STOP names the node. Recorded, never compared.
- **When the self-reference is written:** atomically, with a PHASE line, right before the first game call of the first chunk that reaches one, after every preflight and the sampler-path lock. A chunk that ends earlier writes nothing.
- **No switch of mode mid-run:** a chunk that makes game calls in frozen mode leaves `$W/f1_stage0/backends_frozen_used.json`; while it exists, chunks stay in frozen mode, so a later chunk on other hardware stops.
- **S1's reference:** S1's submitted jobs record no GPU or version field. `cloud/delta/f1_make_reference.py` builds `f1_backends_frozen.json` from the same S1 job's `backends_<jobid>.json`, .out and `freeze_<jobid>.txt`; it records the GPU count from both the `nvidia-smi topo -m` rows and torch's device list and refuses if they differ, and marks `cross_hardware` (GPU not "NVIDIA A40"). F1's job logs both counts.

New sha256 (supersede amendment 2's lines for job_f1_stage0.slurm, f1_seeded_run.py and vllm_backends.py; f1_make_reference.py and f1_backends_cleared.json are new (the latter's sha changes with each committed clearance)):
```
114a3a92fc483aebe161bf2066ba4b1e355bdde08d0aff21fd8f11795b8ea172  cloud/delta/job_f1_stage0.slurm
fad6c9db786a810a98cf9160db6b33f7c7ca40df0bf1302631d5ec00631202f8  cloud/delta/f1_seeded_run.py
d5e1e4392cd913a4646955a7dc3e8d84cd8133ee92912a8f2c8c847b6e692af8  cloud/delta/vllm_backends.py
f180e1363aa86d81f5c1c416254b2c56652081beadafbe1de2cc6bb50f45ff87  cloud/delta/f1_make_reference.py
37517e5f3dc66819f61f5a7bb8ace1921282415f10551d2defa5c3eb0985b570  cloud/delta/f1_backends_cleared.json
94d47c56249408551e0676431b5d9cab0769630aad14ad9916d9102c53a7bd2b  cloud/delta/vllm_server.sh (unchanged)
15d07901f976445aadc7d99439c4fea9cb629e598aa7a61f3b694d78c5e77ce2  cloud/delta/stream_tick.sh (unchanged)
ce258a919e8572d4f453a17a7363c82e1604d06307e2a52b8bf20bf384873533  cloud/delta/vllm_path_probe/cn_sampler_probe.py (unchanged)
c4a96201ad2389e7370dc98a4b9ed44a40dfd75e7d6ce9cdfb41201a5333f283  src/f1_stage0_run.py (unchanged)
```
`cloud/delta/f1_backends_frozen.json` is still the placeholder (ce559e07), which F1 refuses. It is built from S1's first successful job with `f1_make_reference.py`, committed, and its sha256 appended here before any F1 submission.
