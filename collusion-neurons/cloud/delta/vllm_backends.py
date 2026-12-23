#!/usr/bin/env python3
"""Backend lock: the kernel/backend choices vLLM 0.30.0 states in its server log, as normalized JSON (stdlib only).

    vllm_backends.py record LOG OUT             write OUT (S1: its backends_<jobid>.json is the F1 reference)
    vllm_backends.py check  LOG OUT REFERENCE   write OUT; exit 1 if any field differs from REFERENCE (F1)
    vllm_backends.py ready  REFERENCE           exit 1 if REFERENCE is the placeholder or incomplete

Left out on purpose, because they follow --max-num-seqs (S1 8, F1 48) or memory, not a backend choice: CUDA-graph
capture sizes, KV cache size, block/page sizes.
The log states start-up choices only. A step with any explicit `seed` is sampled by the native sampler although the log
says FlashInfer (vllm/v1/worker/gpu/sample/sampler.py, any_explicit_seed). S1 is unseeded and F1 is seeded, so the
log's sampler field (topk_topp_sampler) is recorded but NOT compared: F1's path, native with every request seeded, is
asserted at run time (vllm_path_probe/, f1_seeded_run.py). Every other field is compared, and the record also pins the
sha256 of the vLLM sources that make and serve that choice. CN_VLLM_DIR overrides where the installed vllm package is looked for (tests).
"""
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile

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
REQUIRED = ("attention_backend", "gdn_prefill_kernel", "gdn_decode_kernel", "kv_cache_layout",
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
    return {k: (" | ".join(sorted(v)) or None) for k, v in sorted(found.items())}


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


def differences(got, want):
    return [f"{k}: got {got.get(k)!r}, frozen {want.get(k)!r}" for k in sorted(set(got) | set(want))
            if k not in NOT_COMPARED and (k not in got or k not in want or got[k] != want[k])]


def load_reference(path):
    with open(path) as f:
        ref = json.load(f)
    b = ref.get("backends")
    if ref.get("placeholder") or ref.get("schema") != SCHEMA or not isinstance(b, dict):
        raise SystemExit(f"backend lock: {path} is a placeholder or not schema {SCHEMA}; fill it from S1's "
                         "backends_<jobid>.json and freeze it in PREREG_F1_STAGE0.md")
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


def record(log, out):
    with open(log, errors="replace") as f:
        got = parse(f.read())
    got.update(source_hashes())
    write_atomic(out, {"schema": SCHEMA, "backends": got})
    for k in REQUIRED:
        if not got[k]:
            print(f"NOTE backend field {k} not found in {log}")
    print("backends " + json.dumps(got, sort_keys=True))
    return got


def main(argv):
    if len(argv) == 2 and argv[0] == "ready":
        load_reference(argv[1])
    elif len(argv) == 3 and argv[0] == "record":
        record(argv[1], argv[2])
    elif len(argv) == 4 and argv[0] == "check":
        got = record(argv[1], argv[2])
        diff = differences(got, load_reference(argv[3]))
        if diff:
            raise SystemExit("backend lock: selected backends differ from the frozen reference:\n  " + "\n  ".join(diff))
        print(f"backend lock: all compared fields equal the frozen reference (not compared: {', '.join(NOT_COMPARED)})")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
