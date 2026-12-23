#!/usr/bin/env python3
"""Backend lock: the kernel/backend choices vLLM 0.30.0 states in its server log, as normalized JSON (stdlib only;
torch is imported only for its CUDA version).

    vllm_backends.py record LOG OUT             write OUT (S1: its backends_<jobid>.json is the F1 reference's source)
    vllm_backends.py check  LOG OUT REFERENCE SELF STOP CLEARED
                                                write OUT (F1); exit 1 if the lock fails
    vllm_backends.py ready  REFERENCE           exit 1 if REFERENCE is the placeholder or incomplete

Every record also holds the vllm, torch, flashinfer and transformers versions, the GPU name, count and memory and the
driver version (nvidia-smi) and torch's CUDA version. Beside "backends", a record names its node (node_name): for
tracing a driver STOP to placement, never compared.

F1's lock (addendum 2a). Two modes, chosen by `check`; every mismatch writes STOP:
  frozen  REFERENCE's GPU name is this chunk's (or an earlier chunk made game calls under REFERENCE): every field but
          NOT_COMPARED equals REFERENCE, the driver included.
  self    otherwise: every field but NOT_COMPARED and HARDWARE_FIELDS still equals REFERENCE; and once SELF exists,
          every field, HARDWARE_FIELDS included, equals SELF. Until then the chunk is "self-pending".
f1_seeded_run.py calls commit() right before the chunk's first game call: a
self-pending chunk's record becomes SELF ($W/f1_stage0/backends_self_reference.json); a chunk under REFERENCE leaves
FROZEN_USED beside it, so that no later chunk on other hardware can start a self-reference.

Driver clearance (advisor): CLEARED (cloud/delta/f1_backends_cleared.json, committed; the job requires git to track it)
is a list of {field: "driver_version", from, to, stop_job, reason, cleared_by}. A driver_version equal to "to" is
accepted where the reference it is compared with (frozen or self) holds "from". Nothing else can be cleared: any other
field name, or a file that is not such a list, writes STOP. SELF is never rewritten.

Left out on purpose, because they follow --max-num-seqs (S1 8, F1 48) or memory, not a backend choice: CUDA-graph
capture sizes, KV cache size, block/page sizes.
The log states start-up choices only. A step with any explicit `seed` is sampled by the native sampler although the log
says FlashInfer (vllm/v1/worker/gpu/sample/sampler.py, any_explicit_seed). S1 is unseeded and F1 is seeded, so the
log's sampler field (topk_topp_sampler) is recorded but NOT compared with S1's: F1's path, native with every request seeded, is
asserted at run time (vllm_path_probe/, f1_seeded_run.py). Every other field is compared, and the record also pins the
sha256 of the vLLM sources that make and serve that choice. CN_VLLM_DIR overrides where the installed vllm package is looked for (tests).
"""
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time

SCHEMA = 1
# field -> (regex on a log message, value template); several distinct matches are all kept, sorted
MESSAGES = {
    "topk_topp_sampler": [
        (r"Using FlashInfer for top-p & top-k sampling", "flashinfer"),
        (r"FlashInfer top-p/top-k sampling disabled via (\S+?)\.?$", r"native (disabled: \1)"),
        (r"FlashInfer top-p/top-k sampling unavailable: (.*?); falling back", r"native (unavailable: \1)")],
    "attention_backend": [(r"Using (\S+) attention backend out of potential backends", r"\1")],
    "flash_attention_version": [(r"Using FlashAttention version (\S+)", r"\1")],
    "vit_attention_backend": [(r"Using backend AttentionBackendEnum\.(\w+) for vit attention", r"\1")],
    "mm_encoder_attention_backend": [(r"Using AttentionBackendEnum\.(\w+) for MMEncoderAttention", r"\1")],
    "gdn_prefill_kernel": [(r"Using (\S+) GDN prefill kernel \(requested=(\w+)", r"\1 (requested=\2)")],
    "gdn_decode_kernel": [(r"GDN decode kernel: (\S+)", r"\1")],
    "kv_cache_layout": [(r"Using (\w+) KV cache layout", r"\1")],
    "mamba_cache_mode": [(r"Mamba cache mode is set to '(\w+)'", r"\1")],
    "model_runner": [(r"Using (V\d+) Model Runner", r"\1")],
    "distributed_backend": [(r"world_size=(\d+) rank=\d+ .* backend=(\w+)", r"\2 world_size=\1")],
    "nccl_version": [(r"vLLM is using nccl==(\S+)", r"\1")],
    "all_reduce_backends": [(r"Using (\[[^\]]*\]) all-reduce backends \(in dispatch order\) for group '([^']+)'",
                             r"\2 \1")],
    "unavailable_communicators": [(r"(FlashInfer All Reduce is disabled.*)", r"\1"),
                                  (r"(SymmMemCommunicator: .*not available\.)", r"\1")],
    "ir_op_priority": [(r"Final IR op priority after setting platform defaults: (.*)", r"\1")],
    "prefix_caching_disabled": [(r"(Disabling prefix caching.*)", r"\1")],
    # catch-all: every stated fallback, including ones no field above knows about
    "fallback_messages": [(r"(?i)^(.*\bfall(?:ing|s)? ?back\b.*)$", r"\1")],
}
# field -> regex on the "Initializing a V1 LLM engine" config line
CONFIG = {
    "dtype": r"\bdtype=([\w.]+)", "tensor_parallel_size": r"\btensor_parallel_size=(\d+)",
    "quantization": r"\bquantization=(\w+)", "kv_cache_dtype": r"\bkv_cache_dtype=(\w+)",
    "enforce_eager": r"\benforce_eager=(\w+)", "disable_custom_all_reduce": r"\bdisable_custom_all_reduce=(\w+)",
    "enable_prefix_caching": r"\benable_prefix_caching=(\w+)",
    "enable_chunked_prefill": r"\benable_chunked_prefill=(\w+)",
    "compilation_mode": r"'mode': <CompilationMode\.(\w+)", "compilation_backend": r"'backend': '(\w+)'",
    "cudagraph_mode": r"'cudagraph_mode': <CUDAGraphMode\.(\w+)",
    "moe_backend": r"\bmoe_backend='(\w+)'", "linear_backend": r"\blinear_backend='(\w+)'",
    "sparse_indexer_topk_backend": r"\bsparse_indexer_topk_backend='(\w+)'",
    "enable_flashinfer_autotune": r"\benable_flashinfer_autotune=(\w+)",
}
# the file that picks the path per step, the one with any_explicit_seed, and the two that implement the native path
SOURCES = ("v1/worker/gpu/sample/sampler.py", "v1/worker/gpu/sample/states.py", "v1/worker/gpu/sample/gumbel.py",
           "v1/sample/ops/topk_topp_sampler.py")
NOT_COMPARED = ("topk_topp_sampler",)        # F1's own sampler path is asserted by the probe, not taken from S1
GPU_FIELDS = ("gpu_name", "gpu_count", "gpu_memory", "driver_version", "cuda_version")
FROZEN_USED = "backends_frozen_used.json"
VERSIONS = {"vllm_version": "vllm", "torch_version": "torch", "flashinfer_version": "flashinfer-python",
            "transformers_version": "transformers"}                     # field -> installed distribution
# FROZEN LIST (addendum 2a, advisor ruling 1): the only fields that self mode does not compare with S1's reference.
# Adding one needs a new addendum. Why each is hardware-dependent (S1 job 25607451's log, vLLM 0.30.0):
#   gpu_name, gpu_count, gpu_memory, driver_version  the machine itself
#   all_reduce_backends      communicators are enabled by device capability and GPU peer-to-peer support
#   hardware_unavailable_communicators, hardware_fallback_messages  only the lines that name a device capability
#                            (25607451: "SymmMemCommunicator: Device capability 8.6 not supported")
HARDWARE_FIELDS = ("gpu_name", "gpu_count", "gpu_memory", "driver_version", "all_reduce_backends",
                   "hardware_unavailable_communicators", "hardware_fallback_messages")
CLEARABLE = "driver_version"                        # the only field an entry of CLEARED may name
CLEARED_KEYS = ("field", "from", "to", "stop_job", "reason", "cleared_by")
# message field -> the field its lines naming a device capability go to; the other lines stay and are compared with S1
ARCH_SPLIT = {"unavailable_communicators": "hardware_unavailable_communicators",
              "fallback_messages": "hardware_fallback_messages"}
ARCH_LINE = re.compile(r"(?i)\b(?:device|compute) capability\b")
REQUIRED = (*GPU_FIELDS, *VERSIONS, "attention_backend", "gdn_prefill_kernel", "gdn_decode_kernel", "kv_cache_layout",
            "cudagraph_mode", "tensor_parallel_size", *(f"source_sha256:{p}" for p in SOURCES))
LINE = re.compile(r"\b(?:INFO|WARNING) \d\d-\d\d \d\d:\d\d:\d\d \[[\w.]+:\d+\] (.*)")


def parse(text):
    found = {k: set() for k in (*MESSAGES, *CONFIG, "cudagraphs_captured")}
    for raw in text.split("\n"):
        found["cudagraphs_captured"].update(re.findall(r"Capturing CUDA graphs \((\w+)\)", raw))
        m = LINE.search(raw)
        if not m:
            continue
        msg = m.group(1).strip()
        for field, patterns in MESSAGES.items():
            for pattern, template in patterns:
                hit = re.search(pattern, msg)
                if hit:
                    found[field].add(hit.expand(template))
        if "Initializing a V1 LLM engine" in msg:
            for field, pattern in CONFIG.items():
                found[field].update(re.findall(pattern, msg))
    return split_arch({k: (" | ".join(sorted(v)) or None) for k, v in sorted(found.items())})


def split_arch(fields):
    """fields with each ARCH_SPLIT message field divided into its software and hardware lines (idempotent)."""
    out = dict(fields)
    for name, hardware in ARCH_SPLIT.items():
        lines = [x for k in (name, hardware) for x in (fields.get(k) or "").split(" | ") if x]
        for key, arch in ((name, False), (hardware, True)):
            out[key] = " | ".join(sorted({x for x in lines if bool(ARCH_LINE.search(x)) == arch})) or None
    return out


def versions():
    out = {}
    for field, dist in VERSIONS.items():
        try:
            out[field] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            out[field] = None
    return out


def source_hashes():
    """sha256 of SOURCES in the installed vllm (found without importing it); None where a file cannot be read."""
    root = os.environ.get("CN_VLLM_DIR")
    if not root:
        spec = importlib.util.find_spec("vllm")
        root = next(iter(spec.submodule_search_locations or []), None) if spec else None
    out = {}
    for rel in SOURCES:
        try:
            with open(os.path.join(root, rel), "rb") as f:
                out[f"source_sha256:{rel}"] = hashlib.sha256(f.read()).hexdigest()
        except (OSError, TypeError):
            out[f"source_sha256:{rel}"] = None
    return out


def gpu_fields(gpus, cuda):
    """gpus: one (name, driver version, memory) per GPU -> the GPU fields, in the log fields' string style."""
    def joined(i):
        return " | ".join(sorted({g[i] for g in gpus})) or None
    return {"gpu_name": joined(0), "driver_version": joined(1), "gpu_memory": joined(2),
            "gpu_count": str(len(gpus)) if gpus else None, "cuda_version": cuda}


def gpu_record():
    """GPU_FIELDS of this job; None where nvidia-smi or torch cannot say."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=60, check=True)
        gpus = [[x.strip() for x in line.split(",")] for line in r.stdout.splitlines() if line.strip()]
        gpus = gpus if all(len(g) == 3 and all(g) for g in gpus) else []
    except (OSError, subprocess.SubprocessError):
        gpus = []
    try:
        import torch
        cuda = torch.version.cuda
    except ImportError:
        cuda = None
    return gpu_fields(gpus, cuda)


def differences(got, want, skip=NOT_COMPARED, name="frozen", cleared=()):
    """cleared: (from, to) pairs of CLEARABLE, `from` being the value in want."""
    return [f"{k}: got {got.get(k)!r}, {name} {want.get(k)!r}" for k in sorted(set(got) | set(want))
            if k not in skip and (k not in got or k not in want or got[k] != want[k])
            and not (k == CLEARABLE and [want.get(k), got.get(k)] in [list(c) for c in cleared])]


def load_cleared(path):
    """The (from, to) driver pairs of the clearance file; no file, no clearance. ValueError: not a driver-only list."""
    if not os.path.lexists(path):
        return []
    with open(path) as f:
        entries = json.load(f)
    if not isinstance(entries, list):
        raise ValueError("not a list")
    for e in entries:
        if not isinstance(e, dict) or set(e) != set(CLEARED_KEYS) or not all(str(e[k] or "").strip() for k in e):
            raise ValueError(f"an entry needs exactly the non-empty keys {', '.join(CLEARED_KEYS)}: {e!r}")
        if e["field"] != CLEARABLE:
            raise ValueError(f"field {e['field']!r} cannot be cleared, only {CLEARABLE}")
    return [[e["from"], e["to"]] for e in entries]


def load_reference(path):
    with open(path) as f:
        ref = json.load(f)
    b = ref.get("backends")
    if ref.get("placeholder") or ref.get("schema") != SCHEMA or not isinstance(b, dict):
        raise SystemExit(f"backend lock: {path} is a placeholder or not schema {SCHEMA}; build it from S1's "
                         "backends_<jobid>.json and .out (f1_make_reference.py) and freeze it in PREREG_F1_STAGE0.md")
    missing = [k for k in REQUIRED if not b.get(k)]
    if missing:
        raise SystemExit(f"backend lock: {path} lacks {', '.join(missing)}")
    return b


def write_atomic(out, obj):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(out)), prefix=".backends-")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, out)


def node_name():
    return os.environ.get("SLURMD_NODENAME") or socket.gethostname()


def record(log, out):
    with open(log, errors="replace") as f:
        got = parse(f.read())
    got.update(source_hashes())
    got.update(versions())
    got.update(gpu_record())
    write_atomic(out, {"schema": SCHEMA, "backends": got, "node_name": node_name()})
    print(f"backend record node {node_name()} (not compared)")
    for k in REQUIRED:
        if not got[k]:
            print(f"NOTE backend field {k} not found in {log}")
    print("backends " + json.dumps(got, sort_keys=True))
    return got


def stop(marker, reason):
    """F1_STOP.json, in the form f1_seeded_run.py writes it."""
    print(f"F1 STOP: {reason}", flush=True)
    write_atomic(marker, {"reason": reason, "time": time.time()})


def refuse(marker, what, diff):
    """Write STOP and exit 1."""
    stop(marker, f"BACKEND LOCK: {what} (node {node_name()}): " + "; ".join(diff))
    raise SystemExit(1)


def against_self(got, self_path, marker, cleared=()):
    """Every field, hardware and sampler fields included, must equal the self-reference (unreadable: STOP too)."""
    try:
        want = load_reference(self_path)
    except (OSError, ValueError, AttributeError, SystemExit) as e:
        refuse(marker, f"{self_path} is not a complete reference", [str(e)])
    diff = differences(got, want, skip=(), name="self-reference", cleared=cleared)
    if diff:
        refuse(marker, f"backends differ from {self_path}", diff)


def check(log, out, reference, self_path, marker, cleared_path):
    got = record(log, out)
    frozen = load_reference(reference)
    try:
        cleared = load_cleared(cleared_path)
    except (OSError, ValueError) as e:
        refuse(marker, f"clearance file {cleared_path} refused", [str(e)])
    missing = [k for k in REQUIRED if not got[k]]
    used = os.path.join(os.path.dirname(os.path.abspath(self_path)), FROZEN_USED)
    if missing:
        refuse(marker, "this chunk's record is incomplete", [f"no {k}" for k in missing])
    mode = "self" if os.path.exists(self_path) else None
    if not mode:
        mode = "frozen" if os.path.exists(used) or got["gpu_name"] == frozen["gpu_name"] else "self-pending"
    skip = NOT_COMPARED if mode == "frozen" else (*NOT_COMPARED, *HARDWARE_FIELDS)
    diff = differences(got, frozen, skip=skip, cleared=cleared)
    if diff:
        refuse(marker, f"backends differ from the frozen reference ({mode} mode)", diff)
    print(f"backend lock: {mode} mode; all fields equal the frozen reference but those not compared: {', '.join(skip)}")
    if mode == "self":
        against_self(got, self_path, marker, cleared)
        print("backend lock: every field equals F1's self-reference (but a cleared driver)")
    elif mode == "self-pending":
        print(f"backend lock: GPU {got['gpu_name']!r}, frozen reference {frozen['gpu_name']!r}: this chunk's record "
              "becomes F1's self-reference at its first game call")
        for line in differences(got, frozen):
            print(f"NOTE (hardware or sampler field, not compared) differs from S1's record: {line}")
    for old, new in cleared:
        if new == got[CLEARABLE]:
            print(f"backend lock: {CLEARABLE} {new!r} is cleared from {old!r} ({cleared_path})")
    write_atomic(out, {"schema": SCHEMA, "backends": got, "reference_mode": mode, "node_name": node_name(),
                       "cleared": cleared})


def commit(record_path, self_path, marker):
    """Right before a chunk's first game call: fix what later chunks are compared with. record_path: check's OUT."""
    with open(record_path) as f:
        rec = json.load(f)
    mode, got, cleared = rec["reference_mode"], rec["backends"], rec.get("cleared", [])
    directory = os.path.dirname(os.path.abspath(self_path))
    if mode == "frozen":
        used = os.path.join(directory, FROZEN_USED)
        if not os.path.exists(used):
            write_atomic(used, {"record": os.path.basename(record_path)})
        return
    if mode not in ("self", "self-pending"):
        raise ValueError(f"unknown reference_mode {mode!r} in {record_path}")
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".backends-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump({"schema": SCHEMA, "backends": got, "record": os.path.basename(record_path),
                       "node_name": rec.get("node_name")}, f, indent=1, sort_keys=True)
        try:
            os.link(tmp, self_path)                          # atomic, and never replaces an existing reference
        except FileExistsError:
            against_self(got, self_path, marker, cleared)
            return
    finally:
        os.unlink(tmp)
    print(f"PHASE {time.strftime('%F %T')} backends self-reference written {self_path} (GPU {got['gpu_name']})",
          flush=True)


def main(argv):
    if len(argv) == 2 and argv[0] == "ready":
        load_reference(argv[1])
    elif len(argv) == 3 and argv[0] == "record":
        record(argv[1], argv[2])
    elif len(argv) == 7 and argv[0] == "check":
        check(*argv[1:])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
