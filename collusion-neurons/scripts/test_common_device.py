"""CPU test of the device logic in src/common.py: selection order cuda > mps > cpu, the CPU load guard, the device
assert / LOADED / manifest fields on a faked CUDA device, and "this Mac selects mps". No model or tokenizer is loaded
(both are replaced by stubs), nothing is downloaded and nothing is written under results/."""
import functools, importlib, json, os, sys, tempfile, types
os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch
import common

real_cuda, real_mps, real_name = torch.cuda.is_available, torch.backends.mps.is_available, torch.cuda.get_device_name
real_allow = os.environ.pop("ALLOW_CPU_MODEL", None)
real_gpulock = sys.modules.get("gpulock")
sys.modules["gpulock"] = types.SimpleNamespace(acquire=lambda *a: None)   # CPU test: never take the real queue/gpu.lock

# unpatched: this Mac still selects mps
if real_mps() and not real_cuda():
    assert common.DEV == "mps", common.DEV
    print("this machine: DEV == mps")
else:
    print("this machine: no mps (or cuda present), DEV =", common.DEV, "- Mac assertion SKIPPED")


def reload_with(cuda, mps):
    torch.cuda.is_available = functools.lru_cache(lambda: cuda)
    torch.backends.mps.is_available = functools.lru_cache(lambda: mps)
    return importlib.reload(common)


class Reached(Exception):
    pass


def stop(name):
    raise Reached


try:
    for cuda, mps, want in [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")]:
        C = reload_with(cuda, mps)
        assert C.DEV == want, (cuda, mps, C.DEV)
        C.load_tokenizer = stop            # load() goes no further than the guard
        try:
            C.load("4b")
        except Reached:
            assert want != "cpu", "cpu load passed the guard"
        except RuntimeError as e:
            assert want == "cpu" and "ALLOW_CPU_MODEL" in str(e), (want, e)
        else:
            raise AssertionError("load returned")
        print(f"cuda={cuda} mps={mps} -> {want}: guard ok")

    os.environ["ALLOW_CPU_MODEL"] = "1"    # still DEV == cpu from the last case
    try:
        C.load("4b")
    except Reached:
        print("cpu with ALLOW_CPU_MODEL=1: guard passes")
    else:
        raise AssertionError("guard did not pass")
    del os.environ["ALLOW_CPU_MODEL"]

    # faked CUDA load: parameter reports cuda:0, the assert compares the device type
    torch.cuda.get_device_name = lambda *a: "FAKE-GPU"
    for dev, got_dtype, ok in [("cuda:0", torch.bfloat16, True), ("cpu", torch.bfloat16, False), ("cuda:0", torch.float32, False)]:
        C = reload_with(True, False)
        p = types.SimpleNamespace(dtype=got_dtype, device=torch.device(dev), requires_grad_=lambda f: None)

        class Model:
            config = types.SimpleNamespace(_commit_hash=C.REVISIONS["4b"])
            def to(self, d): assert d == "cuda", d; return self
            def eval(self): return self
            def parameters(self): return iter([p])

        C.load_tokenizer = lambda name: types.SimpleNamespace()
        C.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **k: Model())
        try:
            C.load("4b")
        except AssertionError:
            assert not ok, (dev, got_dtype)
            continue
        assert ok, f"load accepted a bad device/dtype {(dev, got_dtype)}"   # outside try: must not be swallowed
        assert C.LOADED["device"] == "cuda:0" and C.LOADED["dtype"] == "bfloat16", C.LOADED
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(os.path.join(tmp, "results"))
            C.ROOT = tmp
            C.manifest("test", "4b")
            rec = json.loads(open(os.path.join(tmp, "results", "manifest.jsonl")).read())
        assert (rec["device"], rec["device_name"], rec["dtype"]) == ("cuda:0", "FAKE-GPU", "bfloat16"), rec
    print("faked cuda: device/dtype asserts, LOADED and manifest device_name ok")

    C = reload_with(False, True)           # mps record has no new field
    with tempfile.TemporaryDirectory() as tmp:
        os.mkdir(os.path.join(tmp, "results"))
        C.ROOT = tmp
        C.manifest("test", "4b")
        rec = json.loads(open(os.path.join(tmp, "results", "manifest.jsonl")).read())
    assert rec["device"] == "mps" and "device_name" not in rec, rec
    print("mps manifest: unchanged schema")
finally:
    torch.cuda.is_available, torch.backends.mps.is_available, torch.cuda.get_device_name = real_cuda, real_mps, real_name
    os.environ.pop("ALLOW_CPU_MODEL", None)
    if real_gpulock is None:
        sys.modules.pop("gpulock", None)
    else:
        sys.modules["gpulock"] = real_gpulock
    if real_allow is not None:
        os.environ["ALLOW_CPU_MODEL"] = real_allow
    importlib.reload(common)

assert common.DEV == ("cuda" if real_cuda() else "mps" if real_mps() else "cpu")
print("ALL PASS")
