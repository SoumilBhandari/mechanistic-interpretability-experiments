"""cloud/delta/vllm_backends.py on the start-up log lines of S1 job 25607451 (tests/fixtures). No model, no GPU.

    python3 tests/test_vllm_backends.py
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cloud/delta"))
sys.dont_write_bytecode = True
import vllm_backends as B  # noqa: E402

LOG = ROOT / "tests/fixtures/vllm_25607451_backends.log"
SCRIPT = ROOT / "cloud/delta/vllm_backends.py"
A40 = "NVIDIA A40, 595.112.13, 46068 MiB"
A100 = "NVIDIA A100-SXM4-40GB, 595.112.13, 40960 MiB"


VERSIONS = {"vllm": "0.30.0+cu129", "torch": "2.13.0+cu129", "flashinfer-python": "0.6.18.post1",
            "transformers": "5.10.4"}


def fake_gpus(d, gpu=A40, count=2):
    """Stand-ins for nvidia-smi, torch and the package versions under d -> the environment that finds them."""
    d = Path(d)
    for dist, version in VERSIONS.items():
        info = d / "py" / f"{dist.replace('-', '_')}-{version}.dist-info"
        info.mkdir(parents=True, exist_ok=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n")
    (d / "bin").mkdir(exist_ok=True)
    (d / "bin/nvidia-smi").write_text('#!/bin/sh\nprintf "%s\\n" "$FAKE_GPUS"\n')
    (d / "bin/nvidia-smi").chmod(0o755)
    (d / "py/torch").mkdir(parents=True, exist_ok=True)
    (d / "py/torch/__init__.py").write_text('class version:\n    cuda = "12.9"\n')
    return dict(os.environ, PATH=f"{d}/bin:{os.environ['PATH']}", PYTHONPATH=f"{d}/py",
                FAKE_GPUS="\n".join([gpu] * count))
WANT = {
    "topk_topp_sampler": "flashinfer", "attention_backend": "FLASH_ATTN", "flash_attention_version": "2",
    "vit_attention_backend": "FLASH_ATTN", "mm_encoder_attention_backend": "FLASH_ATTN",
    "gdn_prefill_kernel": "Triton/FLA (requested=auto)", "gdn_decode_kernel": "triton",
    "hardware_fallback_messages": None,
    "fallback_messages": "Falling back to the Triton GDN decode path: torch.ops._C.fused_gdn_decode_post_conv_mtp is not built",
    "kv_cache_layout": "LBNHC", "mamba_cache_mode": "align", "model_runner": "V2",
    "distributed_backend": "nccl world_size=2", "nccl_version": "2.29.7",
    "all_reduce_backends": "tp:0 ['CUSTOM', 'PYNCCL']", "prefix_caching_disabled": None,
    "cudagraphs_captured": "FULL | PIECEWISE", "cudagraph_mode": "FULL_AND_PIECEWISE",
    "compilation_mode": "VLLM_COMPILE", "compilation_backend": "inductor", "dtype": "torch.bfloat16",
    "tensor_parallel_size": "2", "quantization": "None", "kv_cache_dtype": "auto", "enforce_eager": "False",
    "disable_custom_all_reduce": "False", "enable_prefix_caching": "True", "enable_chunked_prefill": "True",
    "moe_backend": "auto", "linear_backend": "auto", "sparse_indexer_topk_backend": "auto",
    "enable_flashinfer_autotune": "True",
}


def test_real_log():
    got = B.parse(LOG.read_text())
    for k, v in WANT.items():
        assert got[k] == v, (k, got[k])
    assert set(got) - set(WANT) == {"unavailable_communicators", "hardware_unavailable_communicators", "ir_op_priority"}
    assert got["unavailable_communicators"].startswith("FlashInfer All Reduce") and "world_size=2" in got[
        "unavailable_communicators"] and "capability" not in got["unavailable_communicators"]
    assert got["hardware_unavailable_communicators"] == (
        "SymmMemCommunicator: Device capability 8.6 not supported, communicator is not available.")
    assert got["ir_op_priority"].startswith("IrOpPriorityConfig(rms_norm=['native']")


def test_sampler_fallbacks():
    line = "Using FlashInfer for top-p & top-k sampling."
    text = LOG.read_text()
    assert line in text
    for new, want in (
            ("FlashInfer top-p/top-k sampling disabled via VLLM_USE_FLASHINFER_SAMPLER=0.",
             "native (disabled: VLLM_USE_FLASHINFER_SAMPLER=0)"),
            ("FlashInfer top-p/top-k sampling unavailable: unsupported compute capability 8.6; falling back. x",
             "native (unavailable: unsupported compute capability 8.6)"),
            ("something else", None)):
        assert B.parse(text.replace(line, new))["topk_topp_sampler"] == want, new


def test_traceback_and_ranks():
    text = LOG.read_text()
    err = "(EngineCore pid=1) ERROR 12-23 07:44:27 [core.py:1] falling back; Using X KV cache layout.\n"
    assert B.parse(text + err) == B.parse(text)
    other = "(Worker_TP1 pid=2) INFO 12-23 07:41:49 [qwen_gdn_linear_attn.py:528] GDN decode kernel: fused\n"
    assert B.parse(text + other)["gdn_decode_kernel"] == "fused | triton"


def test_cli_lock():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for rel in B.SOURCES:                           # a stand-in installed vllm
            (d / "vllm" / rel).parent.mkdir(parents=True, exist_ok=True)
            (d / "vllm" / rel).write_text(rel)
        env = dict(fake_gpus(d), CN_VLLM_DIR=str(d / "vllm"))
        # check: LOG OUT REFERENCE [SELF STOP CLEARED]; no self-reference and no clearance file exist here
        run = lambda *a: subprocess.run(
            [sys.executable, "-B", str(SCRIPT), *map(str, a), *([str(d / "self.json"), str(d / "STOP.json"), str(d / "cleared.json")]
                                                                  if a[0] == "check" else [])],
            capture_output=True, text=True, env=env)
        assert run("record", LOG, d / "ref.json").returncode == 0
        assert run("ready", d / "ref.json").returncode == 0        # S1's record is the reference; no other run is needed
        assert run("check", LOG, d / "out.json", d / "ref.json").returncode == 0
        # the log's sampler field is not compared (S1 is unseeded; F1's path is asserted by the probe)
        other = json.loads((d / "ref.json").read_text())
        other["backends"]["topk_topp_sampler"] = "native (disabled: X)"
        (d / "other.json").write_text(json.dumps(other))
        assert run("check", LOG, d / "out.json", d / "other.json").returncode == 0
        del other["backends"]["topk_topp_sampler"]
        (d / "other.json").write_text(json.dumps(other))
        assert run("ready", d / "other.json").returncode == 0
        assert run("check", LOG, d / "out.json", d / "other.json").returncode == 0
        # any pinned vLLM source changing stops
        (d / "vllm" / B.SOURCES[0]).write_text("patched")
        r = run("check", LOG, d / "out.json", d / "ref.json")
        assert r.returncode == 1 and f"source_sha256:{B.SOURCES[0]}" in r.stdout and (d / "STOP.json").exists(), r.stdout
        (d / "vllm" / B.SOURCES[0]).unlink()
        assert run("record", LOG, d / "out.json").returncode == 0
        assert json.loads((d / "out.json").read_text())["backends"][f"source_sha256:{B.SOURCES[0]}"] is None
        (d / "vllm" / B.SOURCES[0]).write_text(B.SOURCES[0])
        assert run("check", LOG, d / "out.json", d / "ref.json").returncode == 0
        ref = json.loads((d / "ref.json").read_text())
        for k in ref["backends"]:                       # any one field differing stops
            bad = {**ref, "backends": {**ref["backends"], k: "other"}}
            want = [] if k in B.NOT_COMPARED else [f"{k}: got {ref['backends'][k]!r}, frozen 'other'"]
            assert B.differences(ref["backends"], bad["backends"]) == want, k
        ref["backends"]["kv_cache_layout"] = "LBHNC"
        (d / "bad.json").write_text(json.dumps(ref))
        r = run("check", LOG, d / "out.json", d / "bad.json")
        assert r.returncode == 1 and "kv_cache_layout" in r.stdout, r.stdout
        del ref["backends"]["kv_cache_layout"]
        (d / "short.json").write_text(json.dumps(ref))
        assert run("ready", d / "short.json").returncode == 1
        r = run("ready", ROOT / "cloud/delta/f1_backends_frozen.json") if json.loads(
            (ROOT / "cloud/delta/f1_backends_frozen.json").read_text()).get("placeholder") else None
        assert r is None or (r.returncode == 1 and "placeholder" in r.stderr)
        assert run("ready", d / "absent.json").returncode == 1


def test_jobs():
    s1 = (ROOT / "cloud/delta/job_s1_pilot_qwen.slurm").read_text()
    f1 = (ROOT / "cloud/delta/job_f1_stage0.slurm").read_text()
    assert 'vllm_backends.py" record' in s1 and 'vllm_backends.py" check' not in s1
    order = [f1.index(x) for x in ('vllm_backends.py" ready', ' vllm_start "$MODEL"', "\nvllm_wait ",
                                   'vllm_backends.py" check', "s1_preflight.py")]
    assert order == sorted(order), order


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
