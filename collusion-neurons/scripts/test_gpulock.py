"""CPU test of src/gpulock.py and the runner's narrowed foreign_gpu() guard. Uses a temporary lock path; touches no real lock."""
import os, sys, subprocess, tempfile, time, importlib.util
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import gpulock
td = tempfile.mkdtemp(); gpulock.LOCK = os.path.join(td, "gpu.lock")
# 1. acquire / re-acquire / release
gpulock.acquire(); assert gpulock.holder()[0] == os.getpid(); gpulock.acquire(); gpulock.release(); assert gpulock.holder() is None
# 2. stale lock (dead pid) is removed and re-acquired
open(gpulock.LOCK, "w").write("999999 dead job"); assert gpulock.holder() is None and not os.path.exists(gpulock.LOCK)
open(gpulock.LOCK, "w").write("999999 dead job"); gpulock.acquire(); assert gpulock.holder()[0] == os.getpid(); gpulock.release()
# 3. a live foreign holder blocks acquire
code = f"import sys,time; sys.path.insert(0,{os.path.join(ROOT,'src')!r}); import gpulock; gpulock.LOCK={gpulock.LOCK!r}; gpulock.acquire(); print('held', flush=True); time.sleep(30)"
p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True); assert p.stdout.readline().strip() == "held"
try:
    gpulock.acquire(); raise SystemExit("acquired a held lock")
except RuntimeError as e:
    assert str(p.pid) in str(e)
# 4. runner guard: busy while the lock is held, not busy once released; small python processes (this test) never count
spec = importlib.util.spec_from_file_location("runner", os.path.join(ROOT, "scripts", "runner.py")); R = importlib.util.module_from_spec(spec)
sys.argv = ["runner.py", "--status"]; spec.loader.exec_module(R)
import gpulock as G2; G2.LOCK = gpulock.LOCK
busy = R.foreign_gpu(); assert any("gpu.lock holder" in b for b in busy), busy
p.kill(); p.wait(); time.sleep(0.2)
busy = R.foreign_gpu(); assert not any("gpu.lock holder" in b for b in busy), busy
assert not any(f"{os.getpid()} " in b for b in busy)
print("guard after release:", busy or "idle (no lock holder, no model-sized python)")
# 5. the release on exit: a child that acquires and exits leaves no lock
subprocess.run([sys.executable, "-c", code.replace("time.sleep(30)", "pass")], check=True, capture_output=True)
assert gpulock.holder() is None
print("ALL PASS")
