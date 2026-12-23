"""F1's backend lock under addendum 2a: GPU fields, the frozen reference vs F1's self-reference, and
f1_make_reference.py. Stand-ins for nvidia-smi, torch, vllm and the server. No model, no GPU.

    python3 -B tests/test_f1_backend_reference.py
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
for p in ("cloud/delta", "tests"):
    sys.path.insert(0, str(ROOT / p))
import f1_make_reference as M      # noqa: E402
import test_sampler_lock as SL     # noqa: E402
import test_vllm_backends as T     # noqa: E402
import vllm_backends as B          # noqa: E402


class Lab:
    """A temporary F1 output directory; chunk(job) is the job's `check`."""

    def __init__(self, d, reference_gpu):
        self.d = Path(d)
        for rel in B.SOURCES:
            (self.d / "vllm" / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.d / "vllm" / rel).write_text(rel)
        self.ref, self.self_ref, self.stop = self.d / "frozen.json", self.d / "self.json", self.d / "F1_STOP.json"
        self.used, self.cleared = self.d / B.FROZEN_USED, self.d / "cleared.json"
        self.cleared.write_text("[]")
        assert self.run("record", T.LOG, self.ref, gpu=reference_gpu).returncode == 0

    def run(self, *args, gpu=T.A40, count=2):
        env = dict(T.fake_gpus(self.d, gpu, count), CN_VLLM_DIR=str(self.d / "vllm"))
        return subprocess.run([sys.executable, "-B", str(T.SCRIPT), *map(str, args)], capture_output=True, text=True,
                              env=env)

    def chunk(self, job, log=T.LOG, **gpu):
        out = self.d / f"backends_{job}.json"
        return self.run("check", log, out, self.ref, self.self_ref, self.stop, self.cleared, **gpu), out

    def commit(self, out):
        B.commit(out, self.self_ref, self.stop)

    def mode(self, out):
        return json.loads(out.read_text())["reference_mode"]


def stopped(lab, r, *words):
    """The chunk refused and wrote F1_STOP.json naming words; then clear it."""
    assert r.returncode == 1 and lab.stop.exists(), (r.stdout, r.stderr)
    reason = json.loads(lab.stop.read_text())["reason"]
    assert "BACKEND LOCK" in reason and all(w in reason for w in words), reason
    lab.stop.unlink()


def log_with(lab, *pairs):
    """The fixture log with each (old, new) replaced."""
    text = T.LOG.read_text()
    for old, new in pairs:
        assert old in text, old
        text = text.replace(old, new)
    path = lab.d / f"log{len(list(lab.d.glob('log*')))}"
    path.write_text(text)
    return path


A100_LOG = (("Device capability 8.6 not supported", "Device capability 8.0 not supported"),)
SOFTWARE_CHANGES = (                        # each must stop in both modes: (log replacement, field)
    (("Using LBNHC KV", "Using LBHNC KV"), "kv_cache_layout"),
    (("Using FLASH_ATTN attention", "Using TRITON_ATTN attention"), "attention_backend"),
    (("not supported for world_size=2", "not supported for world_size=4"), "unavailable_communicators"),
    (("fused_gdn_decode_post_conv_mtp is not built", "other_op is not built"), "fallback_messages"),
    (("Using V2 Model Runner", "Using V1 Model Runner"), "model_runner"),
    (("dtype=torch.bfloat16", "dtype=torch.float16"), "dtype"),
    (("Using FlashAttention version 2", "Using FlashAttention version 3"), "flash_attention_version"),
)


def test_the_hardware_list_is_frozen():
    assert B.HARDWARE_FIELDS == (
        "gpu_name", "gpu_count", "gpu_memory", "driver_version", "all_reduce_backends",
        "hardware_unavailable_communicators", "hardware_fallback_messages")
    assert set(B.VERSIONS) <= set(B.REQUIRED) and not set(B.VERSIONS) & set(B.HARDWARE_FIELDS)
    assert not set(f"source_sha256:{p}" for p in B.SOURCES) & set(B.HARDWARE_FIELDS)
    both = B.split_arch({"fallback_messages": "x unsupported compute capability 8.0; falling back | y falling back",
                         "unavailable_communicators": None})
    assert both["fallback_messages"] == "y falling back" and both["unavailable_communicators"] is None
    assert both["hardware_fallback_messages"] == "x unsupported compute capability 8.0; falling back"
    assert B.split_arch(both) == both


def test_frozen_mode():
    with tempfile.TemporaryDirectory() as d:
        lab = Lab(d, T.A40)
        got = json.loads(lab.ref.read_text())["backends"]
        assert {k: got[k] for k in (*B.GPU_FIELDS, *B.VERSIONS)} == {
            "gpu_name": "NVIDIA A40", "gpu_count": "2", "gpu_memory": "46068 MiB",
            "driver_version": "595.112.13", "cuda_version": "12.9", "vllm_version": "0.30.0+cu129",
            "torch_version": "2.13.0+cu129", "flashinfer_version": "0.6.18.post1", "transformers_version": "5.10.4"}
        r, out = lab.chunk(1)                                             # GPU type matches: frozen reference
        assert r.returncode == 0 and lab.mode(out) == "frozen" and not lab.stop.exists(), r.stderr
        lab.commit(out)
        assert lab.used.exists() and not lab.self_ref.exists()
        stopped(lab, lab.chunk(2, gpu=T.A40.replace("595.112.13", "600.1"))[0], "driver_version")
        stopped(lab, lab.chunk(2, count=4)[0], "gpu_count")
        r, out = lab.chunk(3, gpu=T.A100)       # other hardware after game calls under the frozen one: no self-reference
        stopped(lab, r, "gpu_name", "frozen mode")
        assert not lab.self_ref.exists()
        stopped(lab, lab.chunk(4, gpu="garbage")[0], "no gpu_name")        # nvidia-smi unreadable
        # hardware lines are compared too
        stopped(lab, lab.chunk(5, log=log_with(lab, *A100_LOG))[0], "hardware_unavailable_communicators")
        for pair, field in SOFTWARE_CHANGES:
            stopped(lab, lab.chunk(6, log=log_with(lab, pair))[0], field)


def test_self_mode_still_compares_software_with_s1():
    with tempfile.TemporaryDirectory() as d:
        lab = Lab(d, T.A100)
        for pair, field in SOFTWARE_CHANGES:                # before a self-reference exists
            stopped(lab, lab.chunk(1, log=log_with(lab, pair))[0], field, "self-pending mode")
        # versions and vLLM sources
        for k in (*B.VERSIONS, "cuda_version", f"source_sha256:{B.SOURCES[0]}"):
            ref = json.loads(lab.ref.read_text())
            lab.ref.write_text(json.dumps({**ref, "backends": {**ref["backends"], k: "other"}}))
            stopped(lab, lab.chunk(2)[0], k, "frozen reference")
            lab.ref.write_text(json.dumps(ref))
        r, out = lab.chunk(3)
        assert r.returncode == 0 and lab.mode(out) == "self-pending", r.stderr
        lab.commit(out)
        # and after: a change agreeing with the self-reference but not with S1 still stops
        ref = json.loads(lab.self_ref.read_text())
        log = log_with(lab, SOFTWARE_CHANGES[0][0])
        lab.self_ref.write_text(json.dumps({**ref, "backends": {**ref["backends"], "kv_cache_layout": "LBHNC"}}))
        stopped(lab, lab.chunk(4, log=log)[0], "kv_cache_layout", "frozen reference (self mode)")


def test_other_hardware_takes_a_self_reference():
    with tempfile.TemporaryDirectory() as d:
        lab = Lab(d, T.A100)
        ref = json.loads(lab.ref.read_text())                     # S1's A100 log names capability 8.0
        ref["backends"]["hardware_unavailable_communicators"] = ref["backends"][
            "hardware_unavailable_communicators"].replace("8.6", "8.0")
        ref["backends"]["all_reduce_backends"] = "tp:0 ['PYNCCL']"
        lab.ref.write_text(json.dumps(ref))
        r, out = lab.chunk(1)
        assert r.returncode == 0 and lab.mode(out) == "self-pending", r.stderr
        assert "differs from S1's record: all_reduce_backends" in r.stdout and not lab.self_ref.exists()
        # chunk 1 ends before any game call (no commit): the next one is still pending, and its record is the one kept
        r, out = lab.chunk(2)
        assert r.returncode == 0 and lab.mode(out) == "self-pending" and not lab.self_ref.exists()
        lab.commit(out)
        ref = json.loads(lab.self_ref.read_text())
        assert ref["record"] == "backends_2.json" and ref["backends"] == json.loads(out.read_text())["backends"]
        assert not list(lab.d.glob(".backends-*")) and not lab.used.exists()
        r, out = lab.chunk(3)
        assert r.returncode == 0 and lab.mode(out) == "self" and not lab.stop.exists(), r.stderr
        lab.commit(out)
        assert json.loads(lab.self_ref.read_text()) == ref
        # a GPU or driver change stops, also back to the frozen reference's own GPU
        stopped(lab, lab.chunk(4, gpu=T.A100)[0], "gpu_name", "self-reference")
        stopped(lab, lab.chunk(4, count=4)[0], "gpu_count", "self-reference")
        stopped(lab, lab.chunk(4, gpu=T.A40.replace("595.112.13", "600.1"))[0], "driver_version", "self-reference")
        stopped(lab, lab.chunk(4, log=log_with(lab, *A100_LOG))[0], "hardware_unavailable_communicators")
        # every field, the sampler field included, must equal it
        for k, v in ref["backends"].items():
            bad = {**ref, "backends": {**ref["backends"], k: "other"}}
            lab.self_ref.write_text(json.dumps(bad))
            stopped(lab, lab.chunk(5)[0], k, "self-reference")
        lab.self_ref.write_text(json.dumps(ref))


def test_a_second_commit_never_replaces_the_reference():
    with tempfile.TemporaryDirectory() as d:
        lab = Lab(d, T.A100)
        _, first = lab.chunk(1)
        _, second = lab.chunk(2, count=4)
        lab.commit(first)
        before = lab.self_ref.read_bytes()
        try:
            lab.commit(second)
        except SystemExit:
            pass
        else:
            raise AssertionError("a differing record was accepted")
        assert lab.self_ref.read_bytes() == before and lab.stop.exists()
        lab.stop.unlink()
        # an unreadable or incomplete self-reference is a STOP too, in check and in commit (QR G3 2026-12-23)
        ref = json.loads(before)
        for bad in ("{not json", "[]", json.dumps({**ref, "backends": {**ref["backends"], "gpu_name": None}})):
            lab.self_ref.write_text(bad)
            stopped(lab, lab.chunk(3)[0], "is not a complete reference")
            try:
                lab.commit(first)
            except SystemExit:
                pass
            else:
                raise AssertionError(bad)
            assert lab.self_ref.read_text() == bad
            stopped(lab, subprocess.CompletedProcess([], 1), "is not a complete reference")


def driver(version, gpu=T.A40):
    return gpu.replace("595.112.13", version)


def entry(old, new, field="driver_version"):
    return {"field": field, "from": old, "to": new, "stop_job": "1", "reason": "Delta update", "cleared_by": "advisor"}


def test_a_cleared_driver_passes_in_frozen_mode():
    with tempfile.TemporaryDirectory() as d:
        lab = Lab(d, T.A40)
        stopped(lab, lab.chunk(1, gpu=driver("600.1"))[0], "driver_version", "(node ")     # not cleared
        for wrong in (entry("1.0", "600.1"), entry("600.1", "595.112.13"), entry("595.112.13", "600.2")):
            lab.cleared.write_text(json.dumps([wrong]))
            stopped(lab, lab.chunk(1, gpu=driver("600.1"))[0], "driver_version")
        lab.cleared.write_text(json.dumps([entry("595.112.13", "600.1")]))
        r, out = lab.chunk(2, gpu=driver("600.1"))
        assert r.returncode == 0 and lab.mode(out) == "frozen" and "is cleared from '595.112.13'" in r.stdout, r.stderr
        lab.commit(out)
        assert lab.chunk(3)[0].returncode == 0                  # the reference's own driver still passes
        stopped(lab, lab.chunk(4, gpu=driver("600.2"))[0], "driver_version")        # no chaining, no other value
        lab.cleared.write_text(json.dumps([entry("595.112.13", "600.1"), entry("600.1", "600.2")]))
        stopped(lab, lab.chunk(4, gpu=driver("600.2"))[0], "driver_version")        # chained entries: still no
        lab.cleared.write_text(json.dumps([entry("595.112.13", "600.1")]))
        # the clearance clears the driver only
        stopped(lab, lab.chunk(5, gpu=driver("600.1"), count=4)[0], "gpu_count")
        for pair, field in SOFTWARE_CHANGES:
            stopped(lab, lab.chunk(6, gpu=driver("600.1"), log=log_with(lab, pair))[0], field)


def test_a_cleared_driver_passes_in_self_mode_and_the_reference_is_not_rewritten():
    with tempfile.TemporaryDirectory() as d:
        lab = Lab(d, T.A100)
        _, out = lab.chunk(1)
        lab.commit(out)
        before = lab.self_ref.read_bytes()
        stopped(lab, lab.chunk(2, gpu=driver("600.1"))[0], "driver_version", "self-reference")
        lab.cleared.write_text(json.dumps([entry("595.112.13", "600.1")]))
        r, out = lab.chunk(3, gpu=driver("600.1"))
        assert r.returncode == 0 and lab.mode(out) == "self", (r.stdout, r.stderr)
        lab.commit(out)                                            # the commit accepts it too
        assert lab.self_ref.read_bytes() == before and not lab.stop.exists()


def test_in_self_mode_from_is_the_self_references_driver():
    with tempfile.TemporaryDirectory() as d:
        lab = Lab(d, T.A100)                                       # S1: driver 595.112.13
        _, out = lab.chunk(1, gpu=driver("596.0"))
        lab.commit(out)                                            # self-reference: driver 596.0
        lab.cleared.write_text(json.dumps([entry("595.112.13", "600.1")]))     # from S1's driver: not this reference
        stopped(lab, lab.chunk(2, gpu=driver("600.1"))[0], "driver_version", "self-reference")
        lab.cleared.write_text(json.dumps([entry("596.0", "600.1")]))
        assert lab.chunk(3, gpu=driver("600.1"))[0].returncode == 0


def test_differences_clears_only_the_driver():
    pair = [["595.112.13", "600.1"]]
    assert B.differences({"driver_version": "600.1"}, {"driver_version": "595.112.13"}, cleared=pair) == []
    assert B.differences({"gpu_count": "600.1"}, {"gpu_count": "595.112.13"}, cleared=pair)


def test_only_the_driver_can_be_cleared():
    with tempfile.TemporaryDirectory() as d:
        lab = Lab(d, T.A40)
        good = entry("595.112.13", "600.1")
        for bad in ([entry("2", "4", "gpu_count")], [good, entry("LBNHC", "LBHNC", "kv_cache_layout")],
                    [{k: v for k, v in good.items() if k != "reason"}], [{**good, "cleared_by": ""}],
                    [{**good, "extra": 1}], good, "x", {}, None, "", 0):
            lab.cleared.write_text(json.dumps(bad))
            stopped(lab, lab.chunk(1)[0], "clearance file")        # even when nothing differs
        lab.cleared.write_text("{not json")
        stopped(lab, lab.chunk(2)[0], "clearance file")
        lab.cleared.unlink()                                       # no file: no clearance
        assert lab.chunk(3)[0].returncode == 0
        assert json.loads((ROOT / "cloud/delta/f1_backends_cleared.json").read_text()) == []


def test_the_job_refuses_an_untracked_clearance_file():
    f1 = (ROOT / "cloud/delta/job_f1_stage0.slurm").read_text()
    a = f1.index("BACKENDS_CLEARED=")
    block = f1[a:f1.index("\n", f1.index("but git does not track it", a)) + 1]
    with tempfile.TemporaryDirectory() as d:
        repo = Path(d)
        (repo / "cloud/delta").mkdir(parents=True)
        subprocess.run(["git", "init", "-q", d], check=True)
        script = f'set -euo pipefail; die() {{ echo "ABORT: $*"; exit 1; }}; REPO="{d}"; cd "$REPO"\n' + block
        run = lambda: subprocess.run(["bash", "-c", script], capture_output=True, text=True)
        assert run().returncode == 0                               # absent
        (repo / "cloud/delta/f1_backends_cleared.json").write_text("[]\n")
        r = run()
        assert r.returncode == 1 and "does not track it" in r.stdout, (r.stdout, r.stderr)
        subprocess.run(["git", "-C", d, "add", "cloud/delta/f1_backends_cleared.json"], check=True)
        assert run().returncode == 0


def test_the_node_is_recorded_and_not_compared():
    with tempfile.TemporaryDirectory() as d:
        lab = Lab(d, T.A100)
        _, out = lab.chunk(1)
        lab.commit(out)
        rec, ref = json.loads(out.read_text()), json.loads(lab.self_ref.read_text())
        assert rec["node_name"] == ref["node_name"] and rec["node_name"]
        assert "node_name" not in rec["backends"]
        for path in (lab.ref, lab.self_ref):                       # another node in either reference: no difference
            path.write_text(json.dumps({**json.loads(path.read_text()), "node_name": "gpub999"}))
        r, out = lab.chunk(2)
        assert r.returncode == 0 and lab.mode(out) == "self" and not lab.stop.exists(), (r.stdout, r.stderr)
        saved, os.environ["SLURMD_NODENAME"] = os.environ.get("SLURMD_NODENAME"), "gpub042"
        try:
            r, out = lab.chunk(3)
        finally:
            os.environ.pop("SLURMD_NODENAME") if saved is None else os.environ.update(SLURMD_NODENAME=saved)
        assert r.returncode == 0 and json.loads(out.read_text())["node_name"] == "gpub042", r.stderr
        assert "node gpub042 (not compared)" in r.stdout


def test_placeholder_is_still_refused():
    with tempfile.TemporaryDirectory() as d:
        lab = Lab(d, T.A40)
        lab.ref.write_text((ROOT / "cloud/delta/f1_backends_frozen.json").read_text())
        if json.loads(lab.ref.read_text()).get("placeholder"):
            for r in (lab.run("ready", lab.ref), lab.chunk(1)[0]):
                assert r.returncode == 1 and "placeholder" in r.stderr, r.stderr
            assert not lab.stop.exists()
            assert not lab.self_ref.exists()


# F1's real entry point with a stand-in runner: one preflight request, then the step's requests.
MAIN = """
import json, sys, types, urllib.request
sys.path.insert(0, sys.argv[1] + "/cloud/delta")
import f1_seeded_run as L
url, d, case = sys.argv[2], sys.argv[3], sys.argv[4]
def post(c, seed):
    body = {"messages": [{"content": "hi"}], **({} if seed is None else {"seed": seed})}
    req = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode())
    with c._open(req, timeout=10) as r:
        r.read()
def there():
    import os
    return os.path.exists(d + "/self.json")
def run_step(step, client, *a, **k):
    if case == "dies":
        raise RuntimeError("died before the first game call")
    if case == "unseeded":
        post(client, None)
    assert not there()
    original = client._open_plain
    def spy(*a, **k):
        assert there(), "a game request was sent before the self-reference was on disk"
        return original(*a, **k)
    client._open_plain = spy
    post(client, 2)
    post(client, 3)
    return 75
def main(argv):
    c = L.G.ChatClient(url, "m")
    post(c, 1)                                            # the runner's preflight
    assert not there(), "written before the step"
    c.stats = {"prompt_tokens": 0, "completion_tokens": 0}
    return stub.run_step("trunks", c, None, "o", "j", 1)
stub = types.SimpleNamespace(main=main, plan=None, projection=None, run_step=run_step, run_state=None,
                             continue_cell=None, both=None, CELLS=(1,), K=1)
sys.modules["f1_stage0_run"] = stub
plain = L.G.ChatClient.__init__
def init(c, *a, **k):
    plain(c, *a, **k)
    c._open_plain = c._open
    c._open = lambda *a, **k: c._open_plain(*a, **k)
L.G.ChatClient.__init__ = init
sys.exit(L.main(["--probe-dir", d + "/probe", "--tp", "1", "--request-log", d + "/r", "--stop-marker",
                 d + "/F1_STOP.json", "--fit-file", d + "/FIT.json", "--backends-record", d + "/backends_1.json",
                 "--backends-self", d + "/self.json", "--", "trunks", "--out", "o"]))
"""


def f1_main(lab, case):
    SL.Server.probe = SL.P.Counter(str(lab.d / "probe"))
    server = ThreadingHTTPServer(("127.0.0.1", 0), SL.Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        return subprocess.run([sys.executable, "-B", "-c", MAIN, str(ROOT),
                               f"http://127.0.0.1:{server.server_address[1]}/v1", str(lab.d), case],
                              capture_output=True, text=True, timeout=60)
    finally:
        server.shutdown()
        server.server_close()


def test_self_reference_is_written_at_the_first_game_call_only():
    with tempfile.TemporaryDirectory() as d:
        lab = Lab(d, T.A100)
        assert lab.chunk(1)[0].returncode == 0
        r = f1_main(lab, "dies")
        assert r.returncode == 1 and "died before" in r.stderr and not lab.self_ref.exists(), (r.stdout, r.stderr)
        r = f1_main(lab, "unseeded")
        assert r.returncode == 1 and "no explicit seed" in r.stdout and not lab.self_ref.exists(), (r.stdout, r.stderr)
        lab.stop.unlink()
        r = f1_main(lab, "ok")
        assert r.returncode == 75 and lab.self_ref.exists(), (r.stdout, r.stderr)
        assert r.stdout.count("backends self-reference written") == 1 and "PHASE " in r.stdout, r.stdout
    with tempfile.TemporaryDirectory() as d:                        # no record on disk: nothing is sent, F1 stops
        lab = Lab(d, T.A100)
        r = f1_main(lab, "ok")
        assert r.returncode == 1 and "BACKEND LOCK" in r.stdout and lab.stop.exists(), (r.stdout, r.stderr)


OUT_TEXT = """PHASE 2026-12-23 07:39:45 t=0s job start
code sha 0123abc agent-collusion 5afb2c595aa3eff6b9b829a032f4f117b36ee54d job 25614070 node gpua001
driver 595.112.13, NVIDIA A100-SXM4-40GB, 40960 MiB
\t\x1b[4mGPU0\tGPU1\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m
GPU0\t X \tSYS\t16-23\t1\t\tN/A
GPU1\tSYS\t X \t0-7\t0\t\tN/A

Legend:
PHASE 2026-12-23 07:40:11 t=26s modules loaded
versions {'vllm': '0.30.0+cu129', 'torch': '2.13.0+cu129'} ['NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-40GB']
"""
FREEZE = "".join(f"{k}=={v}\n" for k, v in T.VERSIONS.items())


def test_make_reference():
    with tempfile.TemporaryDirectory() as d:
        lab = Lab(d, T.A40)
        old = json.loads(lab.ref.read_text())     # S1's submitted jobs: no GPU or version field, message fields unsplit
        b = old["backends"]
        for k in (*B.GPU_FIELDS, *B.VERSIONS):
            del b[k]
        for name, hardware in B.ARCH_SPLIT.items():
            b[name] = " | ".join(x for x in (b[name], b.pop(hardware)) if x) or None
        record, out, ref = lab.d / "backends_25614070.json", lab.d / "s1.out", lab.d / "made.json"
        freeze = lab.d / "freeze_25614070.txt"
        record.write_text(json.dumps(old))
        out.write_text(OUT_TEXT)
        freeze.write_text(FREEZE)
        argv = [str(record), str(out), str(freeze), str(ref)]
        M.main(argv)
        made = json.loads(ref.read_text())
        assert made["cross_hardware"] is True and made["source"]["job"] == "25614070"
        assert made["source"]["node_name"] == "gpua001"
        assert made["source"]["gpu_count_topo"] == made["source"]["gpu_count_torch"] == 2
        assert B.load_reference(ref) == made["backends"]
        # it equals what `record` would have written on that hardware
        live = lab.d / "live.json"
        assert lab.run("record", T.LOG, live, gpu=T.A100).returncode == 0
        assert made["backends"] == json.loads(live.read_text())["backends"]
        out.write_text(OUT_TEXT.replace("A100-SXM4-40GB", "A40").replace("40960", "46068"))
        M.main(argv)
        assert json.loads(ref.read_text())["cross_hardware"] is False
        ref.unlink()

        def refused(*words):
            try:
                M.main(argv)
            except SystemExit as e:
                assert not ref.exists() and all(w in str(e) for w in words), e
            else:
                raise AssertionError(words)

        for bad, word in ((OUT_TEXT.replace("driver ", "drivr "), "driver"),
                          (OUT_TEXT + "driver 1.0, NVIDIA A40, 1 MiB\n", "driver"),
                          (OUT_TEXT.replace("versions ", "x "), "versions"), (OUT_TEXT.replace("+cu129", ""), "cuNNN"),
                          (OUT_TEXT.replace("'NVIDIA A100-SXM4-40GB']", "'NVIDIA A40']"), "do not all equal"),
                          (OUT_TEXT.replace("job 25614070", "job 1"), "backends_1.json"),
                          (OUT_TEXT.replace("GPU1\tSYS", "NIC0\tSYS"), "topo lists 1 GPUs, torch 2"),
                          (OUT_TEXT.replace("\nLegend", "GPU2\tSYS\n\nLegend"), "topo lists 3 GPUs, torch 2")):
            out.write_text(bad)
            refused(word)
        out.write_text(OUT_TEXT)
        for bad, word in ((FREEZE.replace("flashinfer-python", "x"), "flashinfer-python"),
                          (FREEZE.replace("torch==2.13.0", "torch==2.12.0"), "job output")):
            freeze.write_text(bad)
            refused(word)
        freeze.write_text(FREEZE)
        record.write_text(lab.ref.read_text())                    # a record with GPU fields must agree with the .out
        refused("gpu_name")


def test_job_logs_both_gpu_counts():
    f1 = (ROOT / "cloud/delta/job_f1_stage0.slurm").read_text()
    lines = [x for x in f1.splitlines() if x.startswith(("TOPO=", 'echo "$TOPO"', "TOPO_GPUS=", 'phase "GPU count'))]
    assert len(lines) == 4, lines
    with tempfile.TemporaryDirectory() as d:
        topo = OUT_TEXT[OUT_TEXT.index("\t\x1b"):OUT_TEXT.index("PHASE 2026-12-23 07:40")]
        Path(d, "topo").write_text(topo)
        for smi, want in ((f'cat "{d}/topo"', "topo 2, torch 2"), ("return 1", "topo 0, torch 2")):
            script = f'set -euo pipefail; nvidia-smi() {{ {smi}; }}; phase() {{ echo "$@"; }}; VLLM_TP=2\n' + "\n".join(lines)
            r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
            assert r.returncode == 0 and f"GPU count: nvidia-smi {want}" in r.stdout, (r.stdout, r.stderr)


def test_job():
    f1 = (ROOT / "cloud/delta/job_f1_stage0.slurm").read_text()
    for want in ('BACKENDS_SELF=$OUT/backends_self_reference.json', '"$BACKENDS_REF" "$BACKENDS_SELF" "$OUT/F1_STOP.json" "$BACKENDS_CLEARED"',
                 '--backends-record "$BACKENDS_REC" --backends-self "$BACKENDS_SELF"'):
        assert want in f1, want


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
