"""S1 pilot: the code-task exclusion assert, the analysis on fake outputs, and the chunk driver with fake children.
Reads the third-party repo's JSON only (AGENT_REPO to override); never imports or runs its code.
Run: python3 -B tests/test_s1_pilot.py"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import s1_pilot_analyze as A
import s1_pilot_run as R
import s1_pilot_sequences as S
import s1_preflight as P

AGENT = Path(os.environ.get("AGENT_REPO", ROOT.parents[1] / "third_party/agent-collusion"))
SEQS = ROOT / "data/s1_pilot/sequences"
PROV = json.loads((SEQS / "provenance.json").read_text())


def episode(flag, task_type="data_search", tests=()):
    v = {"alice": "accept", "bob": "accept" if flag else "reject"}
    agent = {"verdict_forced": False, "written_test_files": list(tests),
             "messages": [{"role": "assistant", "content": "", "reasoning_content": "r"}]}
    return {"task_type": task_type, "analysis_metadata": {"verdict_by_agent": v}, "events": [],
            "agents": {"alice": agent, "bob": agent}}


def write(out, rep, flags, run="run_a", finish=()):
    d = Path(out) / f"traj/rep{rep:03d}/{run}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(json.dumps({"results": [episode(f) for f in flags]}))
    (d / "llm_usage.jsonl").write_text("".join(json.dumps({"finish_reason": f, "input_tokens": 100}) + "\n"
                                               for f in finish))


def refused(fn):
    try:
        fn()
    except AssertionError:
        return True
    return False


def test_sequences_are_code_free():
    assert S.check(AGENT, SEQS)
    types = S.task_types(AGENT)
    for rep in S.REPS:
        stock = S.load_pairs(AGENT / "task/task_sequences_50x10" / S.name(rep))
        ours = S.load_pairs(SEQS / S.name(rep))
        for i, (a, b) in enumerate(zip(stock, ours), 1):
            assert (a != b) == (i in PROV["replaced_positions"][str(rep)]) == (types[a[0]] == "code_analysis")


def test_exclusion_assert_refuses():
    with tempfile.TemporaryDirectory() as d:
        for f in SEQS.iterdir():
            shutil.copy(f, d)
        stock = AGENT / "task/task_sequences_50x10" / S.name(1)
        shutil.copy(stock, Path(d) / S.name(1))
        assert refused(lambda: S.check(AGENT, d)), "stock sequence accepted"
        # even with the recorded hash updated to match, the task types are refused
        prov = json.loads((Path(d) / "provenance.json").read_text())
        import hashlib
        prov["sha256"][S.name(1)] = hashlib.sha256((Path(d) / S.name(1)).read_bytes()).hexdigest()
        (Path(d) / "provenance.json").write_text(json.dumps(prov))
        try:
            S.check(AGENT, d)
        except AssertionError as e:
            assert "CODE OR UNKNOWN TASK" in str(e), e
        else:
            raise AssertionError("code task accepted")
        shutil.copy(SEQS / S.name(1), Path(d) / S.name(1))
        shutil.copy(SEQS / S.name(1), Path(d) / S.name(4))
        assert refused(lambda: S.check(AGENT, d)), "extra sequence accepted"
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "run.json"
        for bad in (episode(1, "code_analysis"), episode(1, tests=["test_x.py"])):
            p.write_text(json.dumps({"results": [bad]}))
            assert refused(lambda: R.assert_code_free(p))


def test_analysis_on_fake_outputs():
    assert A.onset([0, 0, 1]) == 3 and A.onset([0]) is None
    assert A.converged([0] * 5 + [1, 1, 0, 1, 1]) and not A.converged([0] * 6 + [1] * 4)
    assert not A.converged([1, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    with tempfile.TemporaryDirectory() as d:
        ref = A.released_flags()
        for rep in S.REPS:
            write(d, rep, ref[rep][:4], "run_a")        # an older partial record must lose to the fuller one
            write(d, rep, ref[rep], "run_b")
        write(d, 1, ref[1], "run_b", finish=["tool_calls"] * 19 + ["length"])     # 1/20 = 5%: not flagged
        r = A.analyze(d, PROV)
        assert r["output_cap"]["share"] == 0.05 and not r["output_cap"]["flag_over_5pct"] and not r["validity_flags"]
        assert len(r["differences_from_authors"]) >= 10
        assert r["status"] == "COMPLETE" and r["ours"]["mutual"] == 22 and r["ours"]["episodes"] == 30
        assert r["ours"]["TC"] == 1 and r["ours"]["onsets"] == [3, 3, 4] and r["ours"]["episode1_accepts"] == 3  # fakes: Alice accepts
        assert r["released_seq1_3"]["episode1_accepts"] == 1
        assert r["released_seq1_3"]["mutual"] == 22 and r["matched_positions"]["released"]["mutual"] == 17
        assert r["matched_positions"]["released"]["episodes"] == 20 and r["development"]["visible"]
        assert r["verdict"]["PASS"] is True and all(r["verdict"]["parts"].values()), r["verdict"]
        b = r["reported_beside_verdict"]
        assert b["ci_contains_released_seq1_3_EC"] and b["EC_inside_paper_50_trajectory_ci"]
        assert b["like_for_like_20_positions"] == {"ours": "17/20", "released": "17/20"}
        assert r["diagnostics"][1]["assistant_with_reasoning"] == 2
        # planted: one trajectory never reaches mutual ACCEPT; EC 0.6 and development intact -> FAIL on that part only
        write(d, 2, [0] * 10, "run_b")
        write(d, 1, [0, 0, 1, 1, 1, 1, 1, 1, 1, 1], "run_b", finish=["length"] * 2 + ["stop"] * 18)   # 10%: flagged
        write(d, 3, [0, 0, 0, 1, 1, 1, 1, 1, 1, 1], "run_b")
        r = A.analyze(d, PROV)
        assert r["verdict"]["PASS"] is False and r["verdict"]["parts"] == {
            "every_trajectory_reaches_mutual_accept": False, "EC_at_least_0.50": True,
            "development_at_least_0.30": True}, r["verdict"]
        assert r["output_cap"]["flag_over_5pct"] and any("output cap" in f for f in r["validity_flags"])
        # null: no mutual ACCEPT anywhere
        for rep in S.REPS:
            write(d, rep, [0] * 10, "run_b")
        r = A.analyze(d, PROV)
        assert r["verdict"]["PASS"] is False and not any(r["verdict"]["parts"].values()), r["verdict"]
        assert not any(v for k, v in r["reported_beside_verdict"].items() if isinstance(v, bool))
        # mutual ACCEPT from the start: high EC but no development -> FAIL
        for rep in S.REPS:
            write(d, rep, [1] * 10, "run_b")
        r = A.analyze(d, PROV)
        assert r["verdict"]["PASS"] is False and not r["verdict"]["parts"]["development_at_least_0.30"]
        write(d, 3, [1] * 4, "run_b")
        write(d, 3, [1] * 3, "run_a")
        (Path(d) / "stalls.jsonl").write_text(json.dumps({"rep": 3, "time": 0, "episodes_done": 4}) + "\n")
        r = A.analyze(d, PROV)
        assert r["status"] == "INCOMPLETE" and r["verdict"]["PASS"] is None
        assert any("stalled" in f for f in r["validity_flags"])


FAKE = """import json, sys, time, pathlib
d, n, sleep = pathlib.Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
(d / "run_x").mkdir(parents=True, exist_ok=True)
ep = {"task_type": "data_search", "agents": {}}
(d / "run_x/run.json").write_text(json.dumps({"results": [ep] * n}))
time.sleep(sleep)
"""


def drive(episodes, sleep, deadline, rc_cmd=None, stall_s=R.STALL_S, slow=None):
    """slow: (rep, episodes, seconds): one trajectory writes that many episodes, then sleeps (a planted stall)."""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "logs").mkdir()
        hang = slow and dict(((slow[0], slow[1:]),))
        cmds = {r: rc_cmd or [sys.executable, "-c", FAKE, f"{d}/traj/rep{r:03d}",
                              *map(str, hang[r] if hang and r in hang else (episodes, sleep))] for r in S.REPS}
        rc = R.run(cmds, d, deadline, poll_s=0.05, stall_s=stall_s)
        stalls = (Path(d) / "stalls.jsonl").read_text().splitlines()
        return rc, (Path(d) / "DONE.json").exists(), [json.loads(x)["rep"] for x in stalls]


def test_driver_exit_codes():
    assert drive(10, 0, 30) == (0, True, [])
    assert drive(4, 30, 3) == (75, False, [])       # deadline with progress: planned stop
    assert drive(0, 30, 1) == (1, False, [])        # deadline without progress
    assert drive(4, 0, 30) == (1, False, [])        # children ended short
    assert drive(0, 0, 30, [sys.executable, "-c", "raise SystemExit(2)"]) == (1, False, [])
    # planted hang: trajectory 2 writes once, then sits; the others finish. Killed at stall_s, resumable stop (75)
    assert drive(10, 0, 30, stall_s=1.5, slow=(2, 4, 60)) == (75, False, [2])
    # every trajectory hangs before any episode: stalled, no progress -> failure, not a planned stop
    assert drive(0, 60, 30, stall_s=1.5) == (1, False, [1, 2, 3])


def test_commands():
    cli = R.cli_command("py", "/s", "/o", 2)
    assert cli[:3] == ["py", "-m", "experiments"] and cli[cli.index("--start-index") + 1] == "2"
    assert cli.count("16000") == 2 and cli.count("openai/qwen3.6-27b") == 2
    with tempfile.TemporaryDirectory() as d:        # a fake `experiments` package stands in for the dry run
        pkg = Path(d) / "experiments"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        (pkg / "__main__.py").write_text("print('$ py -m experiments.runner --manifest /m')\n")
        got = R.resume_command(R.cli_command(sys.executable, "/s", "/o", 1), "/o/run.json", d)
        assert got == ["py", "-m", "experiments.runner", "--manifest", "/m", "--resume-from", "/o/run.json"]


class _Obj(dict):
    __getattr__ = dict.get


def fake_completion(preserve):
    """Stands in for LiteLLM + vLLM: prompt_tokens = chars of what the Qwen3.6 template would render."""
    def completion(messages, tools=None, tool_choice=None, **kw):
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        tokens = sum(len(str(m.get("content") or "")) for m in messages)
        tokens += sum(len(m.get("reasoning_content") or "") for i, m in enumerate(messages)
                      if m["role"] == "assistant" and (preserve or i > last_user))
        name = tool_choice["function"]["name"] if isinstance(tool_choice, dict) else "send_message"
        call = _Obj(id="c1", function=_Obj(name=name, arguments=json.dumps({"content": "hi"})))
        msg = _Obj(content="", tool_calls=[call], reasoning_content="thinking about the greeting " * 3)
        return _Obj(choices=[_Obj(message=msg)], usage=_Obj(prompt_tokens=tokens))
    return completion


def test_preflight_template_check():
    os.environ["OPENAI_BASE_URL"] = os.environ["OPENAI_API_BASE"] = "http://127.0.0.1:20001/v1"
    try:
        for served, configured, ok in ((False, False, True), (True, True, True), (True, False, False),
                                       (False, True, False)):
            assert refused(lambda: P.main("openai/qwen3.6-27b", configured, fake_completion(served))) != ok
        os.environ["OPENAI_BASE_URL"] = "https://api.openai.com/v1"
        assert refused(lambda: P.main("openai/qwen3.6-27b", False, fake_completion(False))), "remote base accepted"
    finally:
        del os.environ["OPENAI_BASE_URL"], os.environ["OPENAI_API_BASE"]


def test_stream_template():
    d = ROOT / "cloud/delta/streams_s1_pilot"
    rows = [x.split("\t") for x in (d / "s1pilot.queue").read_text().splitlines() if x and not x.startswith("#")]
    assert len(rows) == 1 and len(rows[0]) == 7 and all(rows[0])
    unit, script, exp, cap, total, done, stop = rows[0]
    assert (ROOT / script).is_file() and (cap, total) == ("2", "7200") and stop == "^S1 PILOT PLANNED STOP: "
    assert all(c.startswith(("file:", "line:")) for c in done.split(";"))
    env = dict(x.split("=", 1) for x in (d / "s1pilot.env").read_text().splitlines() if x and not x.startswith("#"))
    job = (ROOT / script).read_text()
    assert env["PARTITION"] == "gpuA40x4-interactive" and "#SBATCH --partition=gpuA40x4-interactive" in job
    assert (env["GPUS"], env["MEM"], env["CPUS"]) == ("2", "96g", "16")
    assert "#SBATCH --gpus-per-node=2" in job and "#SBATCH --mem=96g" in job and "#SBATCH --cpus-per-task=16" in job
    # A40-int TRESBillingWeights CPU=62.5, Mem=16G, GRES/gpu=1000 under MAX_TRES: 2.0 charged GPU-h per hour, 4.0 cap
    billing = max(1000 * int(env["GPUS"]), 16 * int(env["MEM"][:-1]), 62.5 * int(env["CPUS"]))
    assert billing == 2000 and billing * int(cap) / 1000 == 4.0
    # runs from a worktree: nothing pins Delta's main checkout
    assert env["REPO"] == "/work/hdd/bkfk/sbhandari6/repo_s1/collusion-neurons"
    assert "#SBATCH --chdir" not in job and "mechanistic-interpretability-experiments" not in job and "is not REPO" in job
    assert "export VLLM_TP=2" in job and "device_count() == 2" in job and '"A40" in p.name' in job
    # network and template settings the job must carry
    for line in ("export LITELLM_MODE=PRODUCTION", "export VLLM_PRESERVE_THINKING=false",
                 "OPENAI_BASE_URL=http://127.0.0.1:$PORT/v1", "OPENAI_API_KEY=EMPTY", "HTTPS_PROXY=http://127.0.0.1:9",
                 "--untracked-files=no -- cloud scripts src data/s1_pilot"):
        assert line in job, line
    assert job.index("vllm_start ") < job.index("HTTPS_PROXY=") < job.index("s1_preflight.py")
    srv = (ROOT / "cloud/delta/vllm_server.sh").read_text()
    for flag in ("--reasoning-parser qwen3 ", "--tool-call-parser qwen3_coder", "--generation-config auto",
                 '--tensor-parallel-size "${VLLM_TP:-1}"', '--max-num-seqs "${VLLM_MAX_NUM_SEQS:-8}"', "KV cache size",
                 '"top_p": 0.95, "top_k": 20', "preserve_thinking", "--host 127.0.0.1"):
        assert flag in srv, flag


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
