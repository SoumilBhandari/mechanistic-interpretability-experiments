"""scripts/effect_map_mac_unit.py (QR G3 2026-12-23): cap summed over attempts and killed at the cap (exit 1, never 75),
foreign-part and other-host refusal, gen -> items -> run sha checks, signal handling (SIGTERM kills the command's whole
process group and records the seconds). No model, no MPS work: the wrapped commands are tiny python / sleep processes.
Run: nice -n 15 .venv/bin/python -B tests/test_effect_map_mac_unit.py"""
import contextlib, hashlib, json, os, signal, socket, subprocess, sys, tempfile, time

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import effect_map_mac_unit as W

PY = sys.executable
HOST = socket.gethostname()


@contextlib.contextmanager
def raises(match):
    try:
        yield
    except SystemExit as e:
        assert match in str(e.code), e.code
    else:
        raise AssertionError("SystemExit not raised")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    r = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(r) and not r.startswith("Z")


def fake_gen(base, model, device="mps", host=HOST, script=W.SCRIPT_SHA):
    os.makedirs(os.path.join(base, "gen"), exist_ok=True)
    g = os.path.join(base, "gen", f"{model}.jsonl")
    open(g, "w").write('{"task_id": "t"}\n')
    json.dump(dict(sha256=sha(g), script_sha256=script, info=dict(device=device, host=host)),
              open(g[:-6] + ".meta.json", "w"))
    return g


def test_cap_summed_and_killed():
    with tempfile.TemporaryDirectory() as d:
        lp = os.path.join(d, "env.json")
        log = [dict(stage="run", host=HOST, seconds=2.0, exit=None)]          # an earlier attempt used 2 s
        e = dict(stage="run", host=HOST, seconds=0.0, exit=None)
        t = time.time()
        rc = W.run_capped([PY, "-c", "import time; time.sleep(30)"], 4, lp, log, e, poll=0.1)
        took = time.time() - t
        assert rc == 1 and e["capped"] and 1.5 < took < 4, (rc, e, took)        # killed at 4 - 2 = 2 s, not 30
        saved = json.load(open(lp))
        assert len(saved) == 2 and saved[-1]["capped"] and saved[-1]["exit"] is not None
        assert sum(a["seconds"] for a in saved) <= 4 + 0.5, saved
        with raises("cap spent"):                                              # 2 + ~2 >= 4: no new attempt
            W.run_capped([PY, "-c", "pass"], 4, lp, saved, dict(stage="run", host=HOST, seconds=0.0, exit=None))
        other = dict(stage="gen", host=HOST, seconds=0.0, exit=None)          # another stage has its own cap
        assert W.run_capped([PY, "-c", "pass"], 4, lp, saved, other, poll=0.05) == 0 and other["exit"] == 0


def test_cap_kills_grandchildren():
    with tempfile.TemporaryDirectory() as d:
        pf = os.path.join(d, "pid")
        code = (f"import subprocess, time; p = subprocess.Popen(['sleep', '60']); open({pf!r}, 'w').write(str(p.pid)); "
                "time.sleep(60)")
        e = dict(stage="items", host=HOST, seconds=0.0, exit=None)
        assert W.run_capped([PY, "-c", code], 2, os.path.join(d, "env.json"), [], e, poll=0.1) == 1
        time.sleep(0.3)
        assert not alive(int(open(pf).read())), "the command's child survived the cap kill"


def test_exit_codes_and_items_record():
    with tempfile.TemporaryDirectory() as d:
        old = W.BASE
        W.BASE = d
        try:
            fake_gen(d, "m")
            out = os.path.join(d, "items", "m.json")
            argv = ["x", "--model", "m", "--stage", "items", "--cap-s", "60", "--"]
            sys.argv = argv + [PY, "-c", "import sys; sys.exit(75)"]
            with raises("1"):
                W.main()
            log = json.load(open(os.path.join(d, "env_mac_m.json")))
            assert log[-1]["exit"] == 75 and not log[-1]["capped"] and log[-1]["device"] == "cpu"
            assert {k: log[-1][k] for k in W.VERSIONS} == W.VERSIONS, log[-1]
            os.makedirs(os.path.dirname(out))
            sys.argv = argv + [PY, "-c", f"open({out!r}, 'w').write('{{}}')"]
            try:
                W.main()
            except SystemExit as e:
                assert e.code == 0, e.code
            log = json.load(open(os.path.join(d, "env_mac_m.json")))
            assert log[-1]["exit"] == 0 and log[-1]["output_sha256"] == sha(out)
        finally:
            W.BASE = old


def test_resume_refusals():
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "m", "parts"))
        open(os.path.join(d, "m", "parts", "b00000.csv"), "w").write("x\n")
        with raises("no attempt recorded"):                                    # parts copied in (Delta?)
            W.check_resume(d, "m", "run", [], HOST)
        with raises("no attempt recorded"):                                    # an attempt of ANOTHER stage only
            W.check_resume(d, "m", "run", [dict(stage="gen", host=HOST)], HOST)
        W.check_resume(d, "m", "run", [dict(stage="run", host=HOST)], HOST)    # own parts: resume allowed
        with raises("another host"):
            W.check_resume(d, "m", "run", [dict(stage="run", host="delta-gpu042")], HOST)
        json.dump([dict(device="cuda", host="gpub001")], open(os.path.join(d, "m", "attempts.json"), "w"))
        with raises("another machine"):
            W.check_resume(d, "m", "run", [dict(stage="run", host=HOST)], HOST)
        os.makedirs(os.path.join(d, "gen", "parts_m"))
        open(os.path.join(d, "gen", "parts_m", "g00000.json"), "w").write("{}")
        with raises("no attempt recorded"):
            W.check_resume(d, "m", "gen", [], HOST)


def test_script_versions():
    """New units need the current src/effect_map.py; the earlier version is valid for the Qwen3-4B files only."""
    assert W.SCRIPT_SHA == sha(os.path.join(W.ROOT, "src", "effect_map.py")), "SCRIPT_SHA is stale"
    assert W.OLD_SCRIPT_SHA.startswith("3deb685b") and W.OLD_SCRIPT_MODELS == ("qwen4b",)
    for model, made_by, ok in (("qwen4b", W.SCRIPT_SHA, True), ("qwen4b", W.OLD_SCRIPT_SHA, True),
                               ("olmo7b", W.SCRIPT_SHA, True), ("olmo7b", W.OLD_SCRIPT_SHA, False),
                               ("qwen4b", "0" * 64, False)):
        with tempfile.TemporaryDirectory() as d:
            g = fake_gen(d, model, script=made_by)
            os.makedirs(os.path.join(d, "items"))
            it = os.path.join(d, "items", f"{model}.json")
            json.dump(dict(gen_sha256=sha(g), script_sha256=made_by), open(it, "w"))
            log = [dict(stage="items", exit=0, output_sha256=sha(it))]
            for stage in ("items", "run"):
                if ok:
                    W.check_inputs(d, model, stage, log, HOST)
                else:
                    with raises("not the file of this machine"):
                        W.check_inputs(d, model, stage, log, HOST)
            fake_gen(d, model)                                  # a good gen, items of the other version
            json.dump(dict(gen_sha256=sha(g), script_sha256=made_by), open(it, "w"))
            log = [dict(stage="items", exit=0, output_sha256=sha(it))]
            if ok:
                W.check_inputs(d, model, "run", log, HOST)
            else:
                with raises("not the output of this machine's items"):
                    W.check_inputs(d, model, "run", log, HOST)


def test_input_checks():
    with tempfile.TemporaryDirectory() as d:
        g = fake_gen(d, "m")
        W.check_inputs(d, "m", "items", [], HOST)
        for kw, why in ((dict(device="cuda"), "device"), (dict(host="gpub001"), "host"), (dict(script="0" * 64), "script")):
            fake_gen(d, "m", **kw)
            with raises("not the file of this machine"):
                W.check_inputs(d, "m", "items", [], HOST)
        fake_gen(d, "m")
        os.makedirs(os.path.join(d, "items"))
        it = os.path.join(d, "items", "m.json")
        json.dump(dict(gen_sha256=sha(g), script_sha256=W.SCRIPT_SHA), open(it, "w"))
        ok = [dict(stage="items", exit=0, output_sha256=sha(it))]
        W.check_inputs(d, "m", "run", ok, HOST)
        W.check_inputs(d, "m", "run", ok + [dict(stage="gen", exit=0, output_sha256="0" * 64)], HOST)   # items attempts only
        with raises("not the output of this machine's items"):                 # no successful items attempt here
            W.check_inputs(d, "m", "run", [dict(stage="items", exit=1)], HOST)
        json.dump(dict(gen_sha256="0" * 64, script_sha256=W.SCRIPT_SHA), open(it, "w"))
        with raises("not the output of this machine's items"):                 # items file changed / other gen
            W.check_inputs(d, "m", "run", ok, HOST)
        open(g, "a").write("extra\n")
        with raises("not the file of this machine"):                           # gen edited after its meta
            W.check_inputs(d, "m", "items", [], HOST)


def test_sigterm_kills_group_and_records():
    with tempfile.TemporaryDirectory() as d:
        fake_gen(d, "m")
        pf = os.path.join(d, "pid")
        cmd = (f"import subprocess, time; p = subprocess.Popen(['sleep', '60']); open({pf!r}, 'w').write(str(p.pid)); "
               "time.sleep(60)")
        boot = (f"import sys; sys.path.insert(0, {os.path.join(ROOT, 'scripts')!r}); import effect_map_mac_unit as W; "
                f"W.BASE = {d!r}; sys.argv = ['x', '--model', 'm', '--stage', 'items', '--cap-s', '600', '--', "
                f"{PY!r}, '-c', {cmd!r}]; W.main()")
        w = subprocess.Popen([PY, "-B", "-c", boot], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for _ in range(300):
            if os.path.exists(pf) and open(pf).read():
                break
            time.sleep(0.1)
        time.sleep(0.5)
        kid = int(open(pf).read())
        assert os.getpgid(kid) == os.getpgid(w.pid), "the command left the wrapper's process group"   # group kills reach it
        w.send_signal(signal.SIGTERM)
        out = w.communicate(timeout=30)[0]
        assert w.returncode == 1 and "signal 15" in out, (w.returncode, out[-400:])
        time.sleep(0.3)
        assert not alive(int(open(pf).read())), "the command's child survived SIGTERM to the wrapper"
        log = json.load(open(os.path.join(d, "env_mac_m.json")))
        assert log[-1]["exit"] is not None and log[-1]["exit"] < 0 and log[-1]["seconds"] > 0.4, log[-1]
        assert not log[-1]["capped"]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__, flush=True)
    print(f"all {len(tests)} passed")
