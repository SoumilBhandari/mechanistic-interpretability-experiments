"""F1's stop file blocks every resubmit: cloud/delta/stream_tick.sh (STOP_FILE) with stand-ins for Slurm and git.
Nothing leaves this machine.   python3 -B tests/test_f1_stop_tick.py
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUBS = {
    "sbatch": 'echo "$@" >> "$X/sbatch_args"; echo 30000001',
    "squeue": "true",
    "sacct": 'echo "FAILED|100|1:0|billing=2000"',          # the chunk that stopped F1: exit 1, not the planned 75
    "sha256sum": 'echo "0 -"',
    "git": "echo deadbeef",
}


def tick(x):
    env = dict(os.environ, W=str(x), REPO=str(x), X=str(x), PATH=f"{x}/bin:{os.environ['PATH']}")
    r = subprocess.run(["bash", str(ROOT / "cloud/delta/stream_tick.sh"), "f1_s0"], env=env, capture_output=True, text=True)
    n = len((x / "sbatch_args").read_text().splitlines()) if (x / "sbatch_args").exists() else 0
    return r.returncode, r.stdout, n


def test_stop_file_blocks_resubmit():
    with tempfile.TemporaryDirectory() as d:
        x = Path(d).resolve()
        for sub in ("bin", "streams", "f1_stage0"):
            (x / sub).mkdir()
        for name, body in STUBS.items():
            (x / "bin" / name).write_text(f"#!/bin/bash\n{body}\n")
            (x / "bin" / name).chmod(0o755)
        # the stream templates as committed, enabled
        env = (ROOT / "cloud/delta/streams_f1_stage0/f1_s0.env").read_text().replace("\nENABLED=0\n", "\nENABLED=1\n")
        (x / "streams/f1_s0.env").write_text(env)
        (x / "streams/f1_s0.queue").write_text((ROOT / "cloud/delta/streams_f1_stage0/f1_s0.queue").read_text())
        (x / "streams/global.env").write_text((ROOT / "cloud/delta/streams_f1_stage0/global.env").read_text())
        (x / "cloud/delta").mkdir(parents=True)
        (x / "cloud/delta/job_f1_stage0.slurm").write_text("#!/bin/bash\n")
        rc, out, n = tick(x)
        assert (rc, n) == (0, 1) and "SUBMIT unit=record" in out, out
        # that chunk writes the stop file and fails: its result is a REPORT, and no further chunk is submitted
        (x / "f1_stage0/F1_STOP.json").write_text('{"reason": "check (b)"}')
        rc, out, n = tick(x)
        assert (rc, n) == (1, 1) and "REPORT unit=record" in out, out
        log = x / "streams/f1_s0.log"
        log.write_text(log.read_text() + "CLEARED unit=record test\n")
        for _ in range(2):                                      # CLEARED does not override the file
            rc, out, n = tick(x)
            assert (rc, n) == (1, 1) and "stop file" in out, out
            log.write_text(log.read_text() + "CLEARED unit=- test\n")
        (x / "f1_stage0/F1_STOP.json").unlink()                 # only removing it lets the stream go on
        rc, out, n = tick(x)
        assert (rc, n) == (0, 2), out


def test_every_f1_stream_carries_the_stop_file():
    for name in ("f1_s0", "f1_s0fb", "f1_s0fk"):
        env = (ROOT / f"cloud/delta/streams_f1_stage0/{name}.env").read_text()
        assert "\nSTOP_FILE=$W/f1_stage0/F1_STOP.json\n" in env, name
    job = (ROOT / "cloud/delta/job_f1_stage0.slurm").read_text()
    assert "OUT=$W/f1_stage0\n" in job and job.index('[ ! -e "$OUT/F1_STOP.json" ]') < job.index("vllm_start ")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
