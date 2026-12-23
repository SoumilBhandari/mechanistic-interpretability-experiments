"""The F1 sampler lock: the vLLM path probe (on a stand-in vllm package) and f1_seeded_run.py's two checks (against a
stand-in server). No model, no GPU, no vLLM.

    python3 -B tests/test_sampler_lock.py
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
PROBE_SRC = ROOT / "cloud/delta/vllm_path_probe"
sys.path.insert(0, str(PROBE_SRC))
import cn_sampler_probe as P      # noqa: E402

FAKE_SAMPLER = """
class Seeds:
    def __getitem__(self, idx):
        return [bool(i) for i in idx]          # the "index" doubles as the seeded flags
class States:
    seeds_set = Seeds()
class Sampler:
    sampling_states = States()
    def _sample_random(self, processed_logits, expanded_idx_mapping, idx_mapping_np, pos, top_k, top_p, use_flashinfer):
        return ("sampled", processed_logits, use_flashinfer)
"""


def fake_vllm(d):
    pkg = Path(d)
    for part in ("vllm", "v1", "worker", "gpu", "sample"):
        pkg = pkg / part
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
    (pkg / "sampler.py").write_text(FAKE_SAMPLER)


def test_plugin_is_discovered_and_patches_on_import():
    with tempfile.TemporaryDirectory() as d:
        fake_vllm(d)
        code = """
from importlib.metadata import entry_points
found = entry_points()
found = found.select(group="vllm.general_plugins") if hasattr(found, "select") else found["vllm.general_plugins"]
(ep,) = [e for e in found if e.name == "cn_sampler_probe"]
ep.load()(); ep.load()()                                   # vLLM may call it more than once
import sys
assert "vllm.v1.worker.gpu.sample.sampler" not in sys.modules
from vllm.v1.worker.gpu.sample.sampler import Sampler
s = Sampler()
out = [s._sample_random(1, 2, idx, 4, 5, 6, fi) for idx, fi in (([1, 1], False), ([0, 0], True), ([1, 0], False))]
assert out == [("sampled", 1, False), ("sampled", 1, True), ("sampled", 1, False)], out   # passed through unchanged
"""
        env = dict(os.environ, PYTHONPATH=f"{PROBE_SRC}:{d}", CN_PROBE_DIR=f"{d}/probe", PYTHONDONTWRITEBYTECODE="1")
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert P.read_probe(f"{d}/probe") == {"processes": 1, "native": 2, "flashinfer": 1, "no_seed": 1,
                                              "partly_seeded": 1}
        # without CN_PROBE_DIR nothing is patched
        env.pop("CN_PROBE_DIR")
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        assert r.returncode == 0 and P.read_probe(None)["processes"] == 0, r.stderr


def test_env_reaches_the_server_and_argv_is_unchanged():
    """The jobs prefix vllm_start (a shell function, vllm_server.sh unchanged) with PYTHONPATH and CN_PROBE_DIR."""
    with tempfile.TemporaryDirectory() as d:
        script = (f'W={d} VLLM_PRESERVE_THINKING=false; mkdir -p "$W/venv_vllm/bin"; touch "$W/venv_vllm/bin/vllm" '
                  '"$W/venv_vllm/freeze.txt"; curl() { return 1; }; sha256sum() { echo x y; }; '
                  'setsid() { echo "PP=$PYTHONPATH D=$CN_PROBE_DIR"; }; '
                  f'source "{ROOT}/cloud/delta/vllm_server.sh"; '
                  f'PYTHONPATH=/p CN_PROBE_DIR=/q vllm_start M R N 1 "{d}/log" >/dev/null; wait')
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "CN_PROBE_DIR")}
        subprocess.run(["bash", "-c", script], env=env, check=True)
        assert Path(d, "log").read_text().strip() == "PP=/p D=/q"


class Server(BaseHTTPRequestHandler):
    """Stands in for vLLM plus its probe: a seeded request counts a native step, an unseeded one a flashinfer step."""
    probe = None

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/chat/completions"):
            seeded = body.get("seed") is not None
            bad = body["messages"][0]["content"] == "server takes flashinfer"
            self.probe.add(bad or not seeded, [seeded])
        data = json.dumps({"choices": [{"message": {"content": "ok"}}], "tokens": [1]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


DRIVE = """
import json, sys, urllib.request
sys.path.insert(0, sys.argv[1] + "/cloud/delta")
import f1_seeded_run as L
url, d, case = sys.argv[2], sys.argv[3], sys.argv[4]
lock = L.Lock(d + "/probe", 1, d + "/requests.jsonl", d + "/STOP.json")
L.install(lock)
c = L.G.ChatClient(url, "m")
def post(body, path="/chat/completions"):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with c._open(req, timeout=10) as r:
        return json.load(r)
msg = [{"role": "user", "content": "server takes flashinfer" if case == "path" else "hi"}]
post({"messages": msg}, "/tokenize")
if case == "ok":
    for seed in (0, 7):
        post({"messages": msg, "seed": seed})
elif case == "path":
    post({"messages": msg, "seed": 3})
elif case == "complete":
    c.complete(msg)                                        # the client's other request route sends no seed
else:
    post({"messages": msg, **({} if case == "none" else {"seed": json.loads(case)})})
print("REACHED THE END")
"""


def drive(case, probe=True):
    with tempfile.TemporaryDirectory() as d:
        Server.probe = P.Counter(f"{d}/probe") if probe else None
        sent = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            r = subprocess.run([sys.executable, "-B", "-c", DRIVE, str(ROOT),
                                f"http://127.0.0.1:{server.server_address[1]}/v1", d, case],
                               capture_output=True, text=True, timeout=60)
        finally:
            server.shutdown()
            server.server_close()
        log = Path(d, "requests.jsonl")
        rows = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
        steps = P.read_probe(f"{d}/probe")
        return r, rows, Path(d, "STOP.json").exists(), steps


def test_seeded_requests_pass_and_are_recorded():
    r, rows, marker, _ = drive("ok")
    assert r.returncode == 0 and "REACHED THE END" in r.stdout and not marker, (r.stdout, r.stderr)
    assert [x["seed"] for x in rows] == [0, 7] and all(x["seed_present"] for x in rows)
    assert all(x["sampler_path_implied"].startswith("native") and x["flashinfer_steps_since_start"] == 0 for x in rows)
    assert [x["native_steps_since_start"] for x in rows] == [1, 2]


def test_a_request_without_a_seed_is_not_sent():
    for case in ("none", "-1", "null", "true", '"5"', "complete"):
        r, rows, marker, steps = drive(case)
        assert r.returncode == 1 and marker and "F1 STOP: SAMPLER LOCK" in r.stdout and "no explicit seed" in r.stdout, (
            case, r.stdout, r.stderr)
        assert not rows and steps["native"] == steps["flashinfer"] == 0, (case, steps)


def test_a_wrong_runtime_path_or_no_probe_stops():
    r, rows, marker, _ = drive("path")
    assert r.returncode == 1 and marker and "'flashinfer': 1" in r.stdout and not rows, (r.stdout, r.stderr)
    r, rows, marker, _ = drive("ok", probe=False)
    assert r.returncode == 1 and marker and "not observable" in r.stdout and not rows, (r.stdout, r.stderr)


def test_main_passes_the_runner_its_arguments_under_the_lock():
    code = """
import sys, types
sys.path.insert(0, sys.argv[1] + "/cloud/delta")
import f1_seeded_run as L
seen = []
stub = types.SimpleNamespace(main=lambda argv: seen.append((argv, L.G.ChatClient.__init__)) or 75,
                             plan=None, projection=None, run_step=None, run_state=None,
                             continue_cell=None, both=None)
sys.modules["f1_stage0_run"] = stub
plain, d = L.G.ChatClient.__init__, sys.argv[2]
args = ["--probe-dir", d, "--tp", "1", "--request-log", d + "/r", "--stop-marker", d + "/S", "--fit-file", d + "/F",
        "--backends-record", d + "/B", "--backends-self", d + "/BS", "--", "trunks", "--out", "o"]
rc = L.main(args)
assert rc == 75 and seen[0][0] == ["trunks", "--out", "o"] and seen[0][1] is not plain
assert L.G.ChatClient.__init__ is plain and stub.plan is None
open(d + "/S", "w").write("{}")                      # a stopped F1 does not reach the runner
assert L.main(args) == 1 and len(seen) == 1
"""
    with tempfile.TemporaryDirectory() as d:
        P.Counter(d)
        r = subprocess.run([sys.executable, "-B", "-c", code, str(ROOT), d], capture_output=True, text=True)
        assert r.returncode == 0 and "f1 sampler lock: 0 native steps" in r.stdout, (r.stdout, r.stderr)


def test_jobs():
    s1 = (ROOT / "cloud/delta/job_s1_pilot_qwen.slurm").read_text()
    f1 = (ROOT / "cloud/delta/job_f1_stage0.slurm").read_text()
    for want in ("PYTHONPATH=$REPO/cloud/delta/vllm_path_probe", "CN_PROBE_DIR=$PROBE"):
        assert want in f1, want
    env = (ROOT / "cloud/delta/jit_env.sh").read_text()
    line = 'source "$REPO/cloud/delta/jit_env.sh"\n'
    for job in (s1, f1):
        assert job.count(line) == 1
        order = [job.index(x) for x in (line, 'jit_pick_venv "$V"\n', 'check_venv || die', "\njit_build_env ",
                                        "\njit_check_headers\n", 'phase "preflight CPATH $CPATH"',
                                        "top_k_top_p_sampling_from_logits")]
        assert order == sorted(order), order
        for absent in ("module load pytorch", "export CUDA_HOME=", "export CPATH", "export CC=",
                       "export FLASHINFER_WORKSPACE_BASE"):
            assert absent not in job, absent              # set in jit_env.sh only
        job = job.replace(line, env)
        for want in ("export CUDA_HOME=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/cuda/12.9",
                     '[ "$(command -v nvcc)" = "$CUDA_HOME/bin/nvcc" ]', "release 12\\.9,",
                     "cache/flashinfer/$VENV_KEY", "top_k_top_p_sampling_from_logits", "torch.cuda.synchronize()"):
            assert want in job, want
        order = [job.index(x) for x in ("module load pytorch-conda", "export CUDA_HOME=", "export FLASHINFER_WORKSPACE_BASE",
                                        "top_k_top_p_sampling_from_logits", "vllm_start \"$MODEL\"")]
        assert order == sorted(order), order
    assert "f1_seeded_run.py" in f1 and '"$RUNPY" "$REPO/src/f1_stage0_run.py"' not in f1
    assert '--stop-marker "$OUT/F1_STOP.json"' in f1 and '--fit-file "$OUT/FIT_CHECK.json"' in f1
    assert '[ ! -e "$OUT/F1_STOP.json" ]' in f1 and '--tp "$VLLM_TP"' in f1
    for absent in ("vllm_path_probe", "CN_PROBE_DIR", "--probe-dir", "s1_seed_proxy", "segments.json"):
        assert absent not in s1, absent                   # S1 is the released unseeded setup, without the probe


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
