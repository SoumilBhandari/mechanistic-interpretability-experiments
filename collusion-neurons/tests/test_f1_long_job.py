"""The long batch job of F1 stage 0: scripts/f1_long_go.py and the step loop of cloud/delta/job_f1_stage0.slurm, with a
stand-in runner. Nothing leaves this machine. Run: .venv/bin/python -B tests/test_f1_long_job.py"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import f1_long_go as G  # noqa: E402

SHA = "a" * 40
JOB = (ROOT / "cloud/delta/job_f1_stage0.slurm").read_text()


def record(d, hours=2.3, size=1.0, reuse=0.65, slots=130, parallel=18, start=392):
    """A finished record step that took `hours`, `parallel` requests in flight, and its stream log and cap file."""
    out, streams = Path(d) / "f1_stage0", Path(d) / "streams"
    for p in (out / "record", out / "runs", out / "logs", streams):
        p.mkdir(parents=True)
    for i in range(slots):
        (out / f"record/s{i:03d}.json").write_text(json.dumps({"i": i}))
    (out / "record/DONE.json").write_text("{}")
    prompt = 130 * G.PROMPT_PER_SLOT * size
    for job, share in (("11", 0.75), ("12", 0.25)):                    # two chunks
        (out / f"runs/record_{job}.json").write_text(json.dumps({
            "prompt_tokens": prompt * share, "completion_tokens": 130 * G.OUT_PER_SLOT * size * share,
            "cache_queries": 1000 * share, "cache_hits": 1000 * share * reuse}))
        row = {"sent": 50.0, "answered": 50.0 + hours * 3600 * share}
        rows = [row] * parallel + [{"sent": 60.0, "answered": None}]
        (out / f"logs/requests_{job}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (streams / "global.env").write_text("# caps\nGLOBAL_CAP_GPUH_em=40\nGLOBAL_CAP_GPUH_f1=46\n")
    log = "PREP unit=record n=1 time=x t=1 used_s=0 billing_est=2000\nREPORT unit=record n=1 job=10 state=FAILED exit=1:0 elapsed_s=636 out=x billing=2000\n"
    for job, s, kind in (("11", 3600, "PLANNED"), ("12", 1800, "DONE")):
        log += f"{kind} unit=record n=2 job={job} state=COMPLETED exit=0:0 elapsed_s={s} out=x billing=2000\n"
    (streams / "f1_s0.log").write_text(log)
    (Path(d) / "x").write_text(f"PHASE 2026-12-24 08:52:36 t={start}s game start, step record, deadline 2908s, cap left 45\n")
    (streams / "em_a100.log").write_text(log.replace("job=1", "job=9"))          # another cap's stream
    return out, streams


def call(*args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = G.main([str(a) for a in args])
    return rc, buf.getvalue()


def refused(why, *args):
    try:
        call(*args)
    except SystemExit as e:
        assert why in str(e), (why, e)
    else:
        raise AssertionError(f"no refusal: {why}")


def test_write_then_check():
    with tempfile.TemporaryDirectory() as d:
        out, streams = record(d)
        rc, text = call("write", "--out", out, "--streams", streams, "--sha", SHA, "--repo", d)
        go = json.loads((out / "GO.json").read_text())
        left = 46 - (636 + 3600 + 1800) * 2 / 3600
        assert rc == 0 and "F1 LONG GO:" in text and abs(go["cap_left_gpuh"] - left) < 1e-9
        assert abs(go["record"]["wall_s"] - 2.3 * 3600) < 1e-6 and abs(go["record"]["parallel"] - 18) < 1e-9
        assert abs(go["record"]["uncached"] / go["record"]["prompt"] - 0.35) < 1e-9
        rc, text = call("check", "--out", out, "--sha", SHA)
        a, b = map(float, text.split())
        assert rc == 0 and abs(a - left) < 1e-3 and abs(b - go["forks_gpuh"]) < 1e-3
        refused("this job runs", "check", "--out", out, "--sha", "b" * 40)
        (out / "record/s000.json").write_text("{}")
        refused("record files changed", "check", "--out", out, "--sha", SHA)


def test_the_released_sizes():
    """The constants against the saved figures of the released traces (results/reads/f1_cache_sim/episode_sizes.txt)."""
    text = (ROOT / "results/reads/f1_cache_sim/episode_sizes.txt").read_text()
    assert f"first episode: n 26, prompt mean {G.PROMPT_PER_SLOT}, output mean {G.OUT_PER_SLOT}\n" in text
    assert f"output mean {G.OUT_PER_EPISODE}\n" in text


def test_the_projection_reproduces_record_and_scales():
    m = dict(wall_s=7200.0, prompt=130 * G.PROMPT_PER_SLOT, uncached=0.95 * 130 * G.PROMPT_PER_SLOT,
             out=130 * G.OUT_PER_SLOT, parallel=18)
    p = G.project(m)
    for e in p["ends"]:
        again = e["slower_than_model"] * G.seconds(m["uncached"], m["out"], 18, e["prefill"])
        assert abs(again - 7200) < 1e-6
    assert p["dear"]["total"] == max(e["total"] for e in p["ends"])
    assert all(abs(e["total"] - e["trunks"] - e["forks"] - 0.25) < 1e-9 for e in p["ends"])        # + one 15 min server start
    twice = G.project(dict(m, wall_s=14400.0))["dear"]                 # twice as slow: twice the work's hours
    assert abs(twice["trunks"] - 2 * p["dear"]["trunks"]) < 1e-9 and abs(twice["forks"] - 2 * p["dear"]["forks"]) < 1e-9
    assert p["size_vs_assumed"] == {"prompt": 1.0, "out": 1.0}         # a record step of the released size changes nothing
    longer = G.project(dict(m, out=2 * m["out"], wall_s=G.seconds(m["uncached"], 2 * m["out"], 18, 5430.0)))["ends"][0]
    assert longer["slower_than_model"] == 1 and longer["trunks"] > p["ends"][0]["trunks"] / p["ends"][0]["slower_than_model"]
    # at the model's own speed the figures are the pre-launch estimate's batch hours (project.txt: trunks 20-30 and forks
    # 11-25 interactive GPU-h with 1 h chunks, whose K = 2 x 60 / 47 is taken out here)
    own = [G.project(dict(m, wall_s=G.seconds(m["uncached"], m["out"], 18, x)))["ends"][i] for i, x in enumerate(G.PREFILL)]
    k = 2 * 60 / 47
    got = [own[0]["trunks"] * k, own[1]["trunks"] * k, own[1]["forks"] * k]
    print("     trunks and forks at the model's own speed", [round(x, 2) for x in got])
    # project.py's own values, whose decode rate was 19.9 where this script has the logged 19.7
    want = [2 * 60 / 47 * (prompt * (1 - hit) / p + out / (19.9 * par ** 0.8)) / 3600 for prompt, hit, out, par, p in (
        (1.98e8, 0.667, 300 * 3699, 4.5, 5430), (1.98e8, 0.667, 300 * 3699, 4.5, 2650), (G.FORKS["prompt"], 0.80, 480 * 3699, 16, 2650))]
    assert [round(w) for w in want] == [20, 30, 25] and all(1 <= g / w <= 19.9 / 19.7 for g, w in zip(got, want)), (got, want)


def test_no_go_and_refusals():
    with tempfile.TemporaryDirectory() as d:                           # far too slow: NO GO, and an older GO is removed
        out, streams = record(d, hours=20.0)
        (out / "GO.json").write_text("{}")
        rc, text = call("write", "--out", out, "--streams", streams, "--sha", SHA, "--repo", d)
        assert rc == 3 and "NO GO" in text and not (out / "GO.json").exists() and (out / "NO_GO.json").exists()
        refused("no GO.json", "check", "--out", out, "--sha", SHA)
    for path, body, why in (("record/STOP.json", "{}", "record/STOP.json"), ("F1_STOP.json", "{}", "F1_STOP.json"),
                            ("record/DONE.json", None, "not DONE"), ("record/s001.json", None, "129 of 130")):
        with tempfile.TemporaryDirectory() as d:
            out, streams = record(d)
            call("write", "--out", out, "--streams", streams, "--sha", SHA, "--repo", d)
            (out / path).write_text(body) if body else (out / path).unlink()
            refused(why, "write", "--out", out, "--streams", streams, "--sha", SHA, "--repo", d)
            if path == "record/DONE.json":                             # not finished: a planned stop, unless F1 is stopped
                assert call("check", "--out", out, "--sha", SHA)[0] == 75
                (out / "F1_STOP.json").write_text("{}")
            refused(why, "check", "--out", out, "--sha", SHA)
    with tempfile.TemporaryDirectory() as d:                           # done, but nobody has written the verdict yet
        out, streams = record(d)
        assert call("check", "--out", out, "--sha", SHA)[0] == 75
        (out / "NO_GO.json").write_text("{}")
        refused("has not passed", "check", "--out", out, "--sha", SHA)
        rc, _ = call("write", "--out", out, "--streams", streams, "--sha", SHA, "--repo", d)
        assert rc == 0 and not (out / "NO_GO.json").exists()           # one verdict at a time
    with tempfile.TemporaryDirectory() as d:                           # the last chunk's charge is not in the log yet
        out, streams = record(d)
        log = streams / "f1_s0.log"
        log.write_text(log.read_text().replace("DONE unit", "SUBMIT unit"))
        refused("not booked", "write", "--out", out, "--streams", streams, "--sha", SHA, "--repo", d)


def test_a_value_outside_its_range_needs_a_ruling():
    for kw, what in (({"reuse": 0.49}, "cache reuse 0.49"), ({"reuse": 0.88}, "cache reuse 0.88"), ({"parallel": 11}, "in flight 11"),
                     ({"parallel": 21}, "in flight 21"), ({"start": 901}, "server start, s 901"), ({"start": 391}, "server start, s 391"),
                     ({"hours": 1.0}, "record wall time 3600 s"), ({"hours": 3.5}, "record wall time 12600 s")):
        with tempfile.TemporaryDirectory() as d:
            out, streams = record(d, **kw)
            args = ("write", "--out", out, "--streams", streams, "--sha", SHA, "--repo", d)
            rc, text = call(*args)
            assert rc == 4 and what in text and "report to the advisor" in text and not (out / "GO.json").exists(), (kw, text)
            rc, text = call(*args, "--accepted", "advisor@99")
            assert rc == 0 and json.loads((out / "GO.json").read_text())["accepted"] == "advisor@99" and what in text
    for kw in ({"reuse": 0.50}, {"reuse": 0.87}, {"start": 900}, {"parallel": 20}):
        with tempfile.TemporaryDirectory() as d:
            out, streams = record(d, **kw)
            rc, text = call("write", "--out", out, "--streams", streams, "--sha", SHA, "--repo", d)
            assert rc == 0 and "OUTSIDE" not in text, (kw, text)
    with tempfile.TemporaryDirectory() as d:                           # over the cap stays a NO GO, ruling or not
        out, streams = record(d, hours=20.0)
        assert call("write", "--out", out, "--streams", streams, "--sha", SHA, "--repo", d, "--accepted", "advisor@99")[0] == 3
        (Path(d) / "x").unlink()
        refused("no record job output", "write", "--out", out, "--streams", streams, "--sha", SHA, "--repo", d)


def put(out, step=None, decision=None):
    if step:
        (out / step).mkdir(parents=True, exist_ok=True)
        (out / step / "DONE.json").write_text("{}")
    if decision:
        (out / "analysis").mkdir(exist_ok=True)
        (out / "analysis/decision.json").write_text(json.dumps({"decision": decision}))


def test_next_step():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        assert G.next_step(out) == "trunks"
        put(out, "trunks")
        refused("does not match", "next", "--out", out)                # died between DONE.json and the decision
        for decision, want in (("RUN_FALLBACK", "fallback"), ("RUN_FORKS", "forks"), ("STOP_R", "end STOP_R"),
                               ("INVALID_TRUNKS", "end INVALID_TRUNKS"), ("PROCEED", "end PROCEED")):
            put(out, None, decision)
            assert G.next_step(out) == want
        put(out, "forks", "RUN_FORKS")                                 # forks done, the decision not redone: no loop
        refused("does not match", "next", "--out", out)


RUNNER = '''import json, os, sys, time
from pathlib import Path
a = sys.argv[sys.argv.index("--") + 1:]
step, out = a[0], Path(a[a.index("--out") + 1])
with open(out / "calls", "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
rc, decision = json.loads(os.environ["PLAN"])[step]
time.sleep(float(os.environ.get("RUN_S", "0")))
if rc == 0:
    (out / step).mkdir(exist_ok=True)
    (out / step / "DONE.json").write_text("{}")
    if decision:
        (out / "analysis").mkdir(exist_ok=True)
        (out / "analysis/decision.json").write_text(json.dumps({"decision": decision}))
sys.exit(rc)
'''


def loop(step, plan, hours=36, seconds=500, env=None):
    """The job's text from the usable time to the end of the step loop, with the runner replaced -> (rc, out, calls, files)."""
    body = JOB[JOB.index("USABLE=$((HOURS"):JOB.index("phase game end, rc $rc")]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "cloud/delta").mkdir(parents=True)
        (d / "cloud/delta/f1_seeded_run.py").write_text(RUNNER)
        (d / "scripts").symlink_to(ROOT / "scripts")
        (d / "out").mkdir()
        head = ('set -euo pipefail\ndie() { echo "ABORT: $*"; exit 1; }\nphase() { echo "PHASE $*"; }\n'
                f'cd "$REPO"; SECONDS={seconds}\n')
        r = subprocess.run(["bash", "-c", head + body + '\necho "END rc=$rc"\nexit "$rc"'], capture_output=True, text=True, env=dict(
            os.environ, REPO=str(d), OUT=str(d / "out"), RUNPY=sys.executable, HOURS=str(hours), F1_STEP=step, REV="r", PORT="1",
            AGENT_SHA="s", PROBE="p", VLLM_TP="2", SLURM_JOB_ID="77", BACKENDS_REC="b", BACKENDS_SELF="c", A="a", CAP_LEFT="39.5",
            CN_GPUH_PER_H="1.0000", FORKS_GPUH="8.25", PLAN=json.dumps(plan), PYTHONDONTWRITEBYTECODE="1", **(env or {})))
        calls = [json.loads(x) for x in (d / "out/calls").read_text().splitlines()] if (d / "out/calls").exists() else []
        phases = (d / "out/phase_seconds.tsv").read_text() if (d / "out/phase_seconds.tsv").exists() else ""
        return r.returncode, r.stdout + r.stderr, calls, phases, (d / "out/long/DONE.json").exists()


def opt(call_, name):
    return call_[call_.index(name) + 1]


def step_of(call_):
    return call_[call_.index("--") + 1]


def test_the_long_job_runs_what_the_decision_names():
    rc, text, calls, phases, done = loop("long", {"trunks": [0, "RUN_FORKS"], "forks": [0, "PROCEED"]})
    assert rc == 0 and done and "F1 LONG COMPLETE: PROCEED" in text, text
    assert [step_of(c) for c in calls] == ["trunks", "forks"] and [opt(c, "--later-gpuh") for c in calls] == ["8.25", "0"]
    for c in calls:
        assert "--b-report-only" in c[: c.index("--")] and opt(c, "--cap-left-gpuh") == "39.5" and opt(c, "--reload-s") == "500"
        assert opt(c, "--usable-s") == str(36 * 3600 - 300) and int(opt(c, "--startup-s")) >= 500
        assert 0 <= 36 * 3600 - 300 - 500 - int(opt(c, "--deadline-s")) < 60
    assert [x.split("\t")[0] for x in phases.splitlines()] == ["trunks", "forks"] and int(phases.split("\t")[2]) >= 500
    assert int(phases.splitlines()[1].split("\t")[2]) < 60            # its own seconds, not the job's so far
    rc, text, calls, _, done = loop("long", {"trunks": [0, "RUN_FALLBACK"], "fallback": [0, "RUN_FORKS"], "forks": [0, "PROCEED_COST0_SIGNOFF"]})
    assert rc == 0 and done and [step_of(c) for c in calls] == ["trunks", "fallback", "forks"]
    assert [opt(c, "--later-gpuh") for c in calls] == ["8.25", "8.25", "0"]
    rc, text, calls, _, done = loop("long", {"trunks": [0, "STOP_R"]})
    assert rc == 0 and done and len(calls) == 1 and "F1 LONG COMPLETE: STOP_R" in text


def test_the_long_job_stops_on_the_first_step_that_does_not_finish():
    for code in (75, 1):
        rc, text, calls, phases, done = loop("long", {"trunks": [code, None]})
        assert rc == code and not done and len(calls) == 1 and phases.endswith(f"\t{code}\n"), text
    rc, text, calls, _, done = loop("long", {"trunks": [0, None]})     # DONE without a decision
    assert rc == 1 and not done and "no next step" in text and len(calls) == 1
    rc, text, calls, _, done = loop("long", {"trunks": [0, "RUN_FORKS"]}, seconds=36 * 3600 - 300 - 603, env={"RUN_S": "4"})
    assert rc == 75 and not done and len(calls) == 1 and "\nF1 PLANNED STOP: long, forks not started" in text, text
    rc, text, calls, _, _ = loop("long", {"trunks": [0, "RUN_FORKS"]}, seconds=36 * 3600 - 300 - 500)
    assert rc == 1 and not calls and "left after start-up" in text


def test_a_short_chunk_runs_one_step():
    rc, text, calls, phases, _ = loop("record", {"record": [75, None]}, hours=1)
    assert rc == 75 and [step_of(c) for c in calls] == ["record"] and opt(calls[0], "--later-gpuh") == "27.5" and not phases
    assert "--b-report-only" not in calls[0] and opt(calls[0], "--usable-s") == "3300"
    rc, text, calls, _, _ = loop("forks", {"forks": [0, None]}, hours=1)
    assert rc == 0 and "--later-gpuh" not in calls[0] and "--b-report-only" not in calls[0]


def test_the_head_of_the_job():
    """Time limit and what counts as left under the cap, before anything loads."""
    limit = JOB[JOB.index("HOURS=${F1_HOURS:-1}"):JOB.index('[ "$(pwd -P)"')]
    cap = JOB[JOB.index("CAP_LEFT=$CN_CAP_LEFT_GPUH"):JOB.index('echo "code sha')]
    assert JOB.index(cap) < JOB.index("vllm_start ") and JOB.index(cap) < JOB.index("jit_env.sh")

    def sh(text, **env):
        r = subprocess.run(["bash", "-c", 'set -euo pipefail\ndie() { echo "ABORT: $*"; exit 1; }\n' + text], cwd=ROOT,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **env), capture_output=True, text=True)
        return r.returncode, r.stdout
    for step, hours, tl, ok in (("record", None, "1:00:00", True), ("long", "36", "1-12:00:00", True), ("long", "24", "1-00:00:00", True),
                                ("long", "16", "16:00:00", True), ("long", "36", "1:00:00", False), ("record", "36", "1-12:00:00", False),
                                ("record", None, "2:00:00", False), ("long", "49", "2-01:00:00", False)):
        rc, _ = sh(limit, F1_STEP=step, TL=tl, **({"F1_HOURS": hours} if hours else {}))
        assert (rc == 0) == ok, (step, hours, tl)
    show = cap + 'echo "$CAP_LEFT|$FORKS_GPUH"\n'
    assert sh(show, F1_STEP="record", CN_CAP_LEFT_GPUH="9.6", CN_RESERVED_GPUH="36.0", OUT="/none", EXPECT_SHA=SHA) == (0, "45.6|\n")
    with tempfile.TemporaryDirectory() as d:
        out, streams = record(d)
        kw = dict(F1_STEP="long", CN_CAP_LEFT_GPUH="43.6", CN_RESERVED_GPUH="0", OUT=str(out), EXPECT_SHA=SHA)
        rc, text = sh(show, **kw)
        assert rc == 75 and "\nF1 PLANNED STOP: long, no GO.json yet" in "\n" + text      # the tick queues it again
        (out / "NO_GO.json").write_text("{}")
        rc, text = sh(show, **kw)
        assert rc == 1 and "may not start" in text
        call("write", "--out", out, "--streams", streams, "--sha", SHA, "--repo", d)
        go = json.loads((out / "GO.json").read_text())
        rc, text = sh(show, **kw)
        left, forks = text.strip().split("|")
        assert rc == 0 and abs(float(left) - go["cap_left_gpuh"]) < 1e-3 and abs(float(forks) - go["forks_gpuh"]) < 1e-3
        assert sh(show, **dict(kw, CN_CAP_LEFT_GPUH="12.5"))[1].startswith("12.5|")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
