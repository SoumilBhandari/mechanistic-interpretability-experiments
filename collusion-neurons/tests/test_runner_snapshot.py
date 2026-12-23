"""scripts/runner.py pre-job snapshot (INEFFICIENCIES E9): only the job's pinned files are committed. Everything runs in a
temp git repo with its own queue/; the real queue, gpu.lock and runner are never touched (gpu: false specs, no push).
Run: nice -n 15 .venv/bin/python -B tests/test_runner_snapshot.py"""
import hashlib, json, os, pathlib, subprocess, sys, tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import runner

sha = lambda s: hashlib.sha256(s.encode()).hexdigest()


def git(*a):
    return subprocess.run(["git", *a], cwd=runner.ROOT, capture_output=True, text=True, check=True).stdout.strip()


def put(rel, text):
    p = pathlib.Path(runner.ROOT, rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def repo(sub=""):
    """A fresh repo; the project sits in `sub` below the git top level (as the real one does)."""
    top = tempfile.mkdtemp()
    runner.ROOT = os.path.join(top, sub) if sub else top
    runner.Q = os.path.join(runner.ROOT, "queue")
    for d in runner.DIRS:
        os.makedirs(os.path.join(runner.Q, d))
    git("init", "-q", top)
    for k, v in (("user.name", "t"), ("user.email", "t@example.invalid"), ("commit.gpgsign", "false"),
                 ("core.hooksPath", "/dev/null")):
        git("config", k, v)
    for rel in ("src/a.py", "src/other.py", "data/d.json", "PREREG.md"):
        put(rel, rel + " v1\n")
    put(".gitignore", "secret/\n")
    put("results/manifest.jsonl", "")
    git("add", "-A")
    git("commit", "-q", "-m", "init")


def pin(rel, text, q='"'):
    return f"(echo {q}{sha(text)}  {rel}{q} | shasum -a 256 -c || exit 1)"


def dirty():
    return sorted(l[3:] for l in subprocess.run(["git", "status", "--porcelain", "-uall", "--", "src", "scripts", "data",
                  "PREREG.md", "tests"], cwd=runner.ROOT, capture_output=True, text=True).stdout.splitlines())


def committed():
    return sorted(git("show", "--relative", "--name-only", "--format=", "HEAD").split())


def events():
    p = os.path.join(runner.Q, "events.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def test_only_pinned_files_are_committed():
    for sub in ("", "proj"):
        repo(sub)
        put("src/a.py", "v2\n")                       # pinned, edit matches the pin
        put("src/new.py", "new\n")                    # pinned, untracked
        put("src/other.py", "half-finished\n")        # unrelated, tracked
        put("scripts/junk.py", "half-finished\n")     # unrelated, untracked
        git("add", "src/other.py")                    # even if staged by someone else
        cmd = " && ".join([pin("src/a.py", "v2\n"), pin("src/new.py", "new\n", "'"), pin("data/d.json", "data/d.json v1\n"),
                           "true"])
        head = runner.snapshot_commit("j1", cmd)
        assert head == git("rev-parse", "HEAD") and git("log", "-1", "--format=%s") == "run-snapshot: before job j1"
        assert committed() == ["src/a.py", "src/new.py"], committed()
        assert [l.split("/", sub.count("/") + bool(sub))[-1] for l in dirty()] == ["scripts/junk.py", "src/other.py"]
        ev = events()[-1]
        assert ev["event"] == "snapshot_commit" and ev["paths"] == 2 and ev["job"] == "j1"
        assert runner.snapshot_commit("j2", cmd) == head                      # nothing pinned is dirty: no commit


def test_pinned_dirty_mismatch_aborts_before_any_commit():
    repo()
    head = git("rev-parse", "HEAD")
    put("src/a.py", "good\n")
    put("PREREG.md", "half-finished\n")
    cmd = f"{pin('src/a.py', 'good' + chr(10))} && {pin('PREREG.md', 'wanted' + chr(10))} && true"
    for change in (lambda: None, lambda: os.remove(os.path.join(runner.ROOT, "PREREG.md"))):   # edited; then deleted
        change()
        try:
            runner.snapshot_commit("j", cmd)
        except RuntimeError as e:
            assert str(e).startswith("pin mismatch") and "PREREG.md" in str(e) and "src/a.py" not in str(e), e
        else:
            raise AssertionError("not refused")
        assert git("rev-parse", "HEAD") == head and git("diff", "--cached", "--name-only") == ""


def test_pin_forms():
    repo()
    h = "a" * 64
    put("data/list.sha256", f"{h}  data/d.json\n")
    cmd = (f"MC='{h}'; (echo \"$MC  src/a.py\" | shasum -a 256 -c || exit 1) && (shasum -a 256 -c data/list.sha256 || exit 1)"
           f" && printf '%s\\n' '{h}  PREREG.md' '{h}  src/other.py' | shasum -a 256 -c || exit 1\n"
           f"echo '{h}  /etc/hosts' | shasum -a 256 -c; shasum -a 256 results/x > log")
    assert runner.pinned_files(cmd) == {"src/a.py": {h}, "data/list.sha256": set(), "data/d.json": {h},
                                        "PREREG.md": {h}, "src/other.py": {h}}
    for bad in ('echo "$(cat x)  src/a.py" | shasum -a 256 -c', f'echo "{h}  src/$M.py" | shasum -a 256 -c'):
        try:
            runner.pinned_files(bad)
        except RuntimeError as e:
            assert "pin mismatch" in str(e)
        else:
            raise AssertionError(bad)
    assert runner.pinned_files("python x.py") == {}


def test_ignored_and_clean_mismatch_left_to_the_job():
    repo()
    head = git("rev-parse", "HEAD")
    put("secret/s.txt", "s\n")
    put("src/other.py", "half-finished\n")
    cmd = f"{pin('secret/s.txt', 'something else')} && {pin('src/a.py', 'stale pin')} && true"
    assert runner.snapshot_commit("j", cmd) == head


def test_run_job_end_to_end():
    """main --once on the temp queue: an OK job moves to done/ with the unrelated edit left alone; a pinned dirty file
    leaves the job pending, writes PAUSE and logs `refused` with 'pin mismatch'."""
    repo()
    put("src/a.py", "v2\n")
    put("src/other.py", "half-finished\n")

    def queue(jid, cmd):
        put(f"queue/pending/{jid}.json", json.dumps(dict(id=jid, cmd=cmd, gpu=False, priority=1)))

    def once():
        argv, sys.argv = sys.argv, ["runner.py", "--once"]
        try:
            runner.main()
        finally:
            sys.argv = argv

    queue("ok", pin("src/a.py", "v2\n") + " && echo ran")
    once()
    assert os.path.exists(os.path.join(runner.Q, "done", "ok.json"))
    snap = json.load(open(os.path.join(runner.Q, "done", "ok.json")))["commit"]
    assert sorted(git("show", "--name-only", "--format=", snap).split()) == ["src/a.py"]
    assert dirty() == ["src/other.py"]
    head = git("rev-parse", "HEAD")
    queue("no", pin("src/other.py", "wanted\n") + " && echo ran")
    once()
    assert os.path.exists(os.path.join(runner.Q, "pending", "no.json")) and os.path.exists(os.path.join(runner.Q, "PAUSE"))
    ev = [e for e in events() if e["event"] == "refused"]
    assert ev and ev[-1]["job"] == "no" and ev[-1]["error"].startswith("pin mismatch")
    assert git("rev-parse", "HEAD") == head and dirty() == ["src/other.py"]


def test_checksum_file_form_snapshot():
    """`shasum -c F`: F and the files it lists are snapshotted; a listed file that does not match its line refuses."""
    repo()
    put("src/a.py", "v2\n")
    put("src/other.py", "half-finished\n")
    put("data/list.sha256", f"{sha('v2' + chr(10))}  src/a.py\n{sha('data/d.json v1' + chr(10))} *data/d.json\n")
    cmd = "(shasum -a 256 -c data/list.sha256 || exit 1) && true"
    runner.snapshot_commit("j", cmd)
    assert committed() == ["data/list.sha256", "src/a.py"], committed()
    assert dirty() == ["src/other.py"]
    head = git("rev-parse", "HEAD")
    put("data/list.sha256", f"{sha('other')}  src/other.py\n")
    try:
        runner.snapshot_commit("j2", cmd)
    except RuntimeError as e:
        assert str(e).startswith("pin mismatch") and "src/other.py" in str(e) and "list.sha256" not in str(e), e
    else:
        raise AssertionError("not refused")
    assert git("rev-parse", "HEAD") == head and git("diff", "--cached", "--name-only") == ""


def test_untracked_new_and_var_pins():
    """An untracked-new pinned file that does not match refuses; a VAR=<sha> pin is resolved from the cmd."""
    repo()
    head = git("rev-parse", "HEAD")
    put("src/new.py", "draft\n")
    for cmd in (pin("src/new.py", "final\n"),
                f"P='{sha('final' + chr(10))}'; (echo \"$P  src/new.py\" | shasum -a 256 -c || exit 1)"):
        try:
            runner.snapshot_commit("j", cmd)
        except RuntimeError as e:
            assert str(e).startswith("pin mismatch") and "src/new.py (now " in str(e), e
        else:
            raise AssertionError(cmd)
        assert git("rev-parse", "HEAD") == head
    good = f"P='{sha('draft' + chr(10))}'; (echo \"$P  src/new.py\" | shasum -a 256 -c || exit 1)"
    runner.snapshot_commit("j", good)
    assert committed() == ["src/new.py"]


def test_big_untracked_and_results_pins():
    """An untracked pinned file over 20 MB that matches is recorded, not committed; a mismatched one refuses before any
    commit. A pinned results/ file is snapshotted like any other (tracked and dirty: committed if it matches), and a
    git-ignored one is left to the job."""
    repo()
    head = git("rev-parse", "HEAD")
    big = "x" * (runner.MAX_UNTRACKED_MB * 2**20 + 1)
    put("data/big.bin", big)
    rec = dict(path="data/big.bin", bytes=len(big), sha256=sha(big))
    assert runner.snapshot_commit("j", pin("data/big.bin", big)) == head          # only the big file: no commit
    ev = events()[-1]
    assert ev["event"] == "snapshot_uncommitted" and ev["job"] == "j" and ev["files"] == [rec], ev
    assert git("diff", "--cached", "--name-only") == "" and git("ls-files", "data/big.bin") == ""
    put("src/a.py", "v2\n")                                   # with a small one: commit holds it, body records the big
    runner.snapshot_commit("j2", f"{pin('data/big.bin', big)} && {pin('src/a.py', 'v2' + chr(10))}")
    assert committed() == ["src/a.py"] and git("ls-files", "data/big.bin") == ""
    assert git("log", "-1", "--format=%s") == "run-snapshot: before job j2"
    assert git("log", "-1", "--format=%b") == f"uncommitted sha256={sha(big)} bytes={len(big)} path=data/big.bin"
    assert [e["event"] for e in events()[-2:]] == ["snapshot_commit", "snapshot_uncommitted"]
    head, n = git("rev-parse", "HEAD"), len(events())
    put("src/a.py", "v3\n")
    try:
        runner.snapshot_commit("j3", f"{pin('data/big.bin', 'other')} && {pin('src/a.py', 'v3' + chr(10))}")
    except RuntimeError as e:
        assert str(e).startswith("pin mismatch") and "data/big.bin (now " in str(e), e
    else:
        raise AssertionError("mismatched big file not refused")
    assert git("rev-parse", "HEAD") == head and git("diff", "--cached", "--name-only") == "" and len(events()) == n
    git("checkout", "-q", "--", "src/a.py")
    os.remove(os.path.join(runner.ROOT, "data/big.bin"))
    put("results/r.csv", "v1\n")
    git("add", "results/r.csv")
    git("commit", "-q", "-m", "r")
    put("results/r.csv", "v2\n")
    put("secret/in.csv", "x\n")
    runner.snapshot_commit("j", f"{pin('results/r.csv', 'v2' + chr(10))} && {pin('secret/in.csv', 'stale')}")
    assert committed() == ["results/r.csv"]


def test_refusal_paths_through_main():
    """Through main --once: an unreadable stdin pin, a mismatched over-20 MB pinned file and a cmd with no pins all
    leave the job pending, write PAUSE and log `refused`; a later --once with PAUSE present runs nothing."""
    repo()
    head = git("rev-parse", "HEAD")

    def once():
        argv, sys.argv = sys.argv, ["runner.py", "--once"]
        try:
            runner.main()
        finally:
            sys.argv = argv

    big = "y" * (runner.MAX_UNTRACKED_MB * 2**20 + 1)
    put("data/big.bin", big)
    for jid, cmd, msg in (("unreadable", 'echo "$(cat x)  src/a.py" | shasum -a 256 -c && echo ran', "pin mismatch"),
                          ("big", pin("data/big.bin", "other") + " && echo ran", "pin mismatch"),
                          ("nopins", "echo ran", "no pins"),
                          ("outside", pin("/etc/hosts", "x") + " && echo ran", "no pins")):
        pause = os.path.join(runner.Q, "PAUSE")
        if os.path.exists(pause):
            os.remove(pause)
        put(f"queue/pending/{jid}.json", json.dumps(dict(id=jid, cmd=cmd, gpu=False, priority=1)))
        once()
        ev = [e for e in events() if e["event"] == "refused"][-1]
        assert ev["job"] == jid and msg in ev["error"], ev
        assert os.path.exists(os.path.join(runner.Q, "pending", f"{jid}.json")) and os.path.exists(pause)
        assert not os.path.exists(os.path.join(runner.ROOT, "results", f"{jid}.log"))
        os.remove(os.path.join(runner.Q, "pending", f"{jid}.json"))
    put("queue/pending/later.json", json.dumps(dict(id="later", cmd="echo ran", gpu=False, priority=1)))
    once()
    assert events()[-1]["event"] == "paused" and os.path.exists(os.path.join(runner.Q, "pending", "later.json"))
    assert git("rev-parse", "HEAD") == head


def test_zero_pins_refused():
    """A cmd with no pins refuses: nothing is committed, even with dirty files present."""
    repo()
    head = git("rev-parse", "HEAD")
    put("src/a.py", "v2\n")
    for cmd in ("python src/a.py", "shasum -a 256 src/a.py > x.log", pin("/etc/hosts", "x")):
        try:
            runner.snapshot_commit("j", cmd)
        except RuntimeError as e:
            assert str(e) == "no pins", e
        else:
            raise AssertionError(cmd)
    assert git("rev-parse", "HEAD") == head and git("diff", "--cached", "--name-only") == "" and not events()


def test_big_untracked_job_runs_through_main():
    """main --once: a job pinning a matching big untracked file runs to done/; the file stays untracked and the record
    is committed with queue/events.jsonl."""
    repo()
    big = "z" * (runner.MAX_UNTRACKED_MB * 2**20 + 1)
    put("data/big.bin", big)
    put("queue/pending/b.json", json.dumps(dict(id="b", cmd=pin("data/big.bin", big) + " && echo ran", gpu=False)))
    argv, sys.argv = sys.argv, ["runner.py", "--once"]
    try:
        runner.main()
    finally:
        sys.argv = argv
    assert os.path.exists(os.path.join(runner.Q, "done", "b.json"))
    assert git("ls-files", "data/big.bin") == "" and os.path.getsize(os.path.join(runner.ROOT, "data/big.bin")) == len(big)
    assert sha(big) in git("show", "HEAD:queue/events.jsonl")


def test_deleted_checksum_file_refuses():
    """A tracked checksum file named by `shasum -c F` that has been deleted refuses the job: the deletion is not swept
    into a run-snapshot commit (QR G3 2026-12-23)."""
    repo()
    put("data/list.sha256", f"{sha('src/a.py v1' + chr(10))}  src/a.py\n")
    git("add", "data/list.sha256")
    git("commit", "-q", "-m", "list")
    head = git("rev-parse", "HEAD")
    os.remove(os.path.join(runner.ROOT, "data/list.sha256"))
    try:
        runner.snapshot_commit("j", "(shasum -a 256 -c data/list.sha256 || exit 1) && true")
    except RuntimeError as e:
        assert str(e).startswith("pin mismatch") and "data/list.sha256 (now missing" in str(e), e
    else:
        raise AssertionError("deleted checksum file not refused")
    assert git("rev-parse", "HEAD") == head and git("diff", "--cached", "--name-only") == ""


if __name__ == "__main__":
    real = runner.ROOT
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            assert runner.ROOT != real
            print("ok", name, flush=True)
    print("ALL PASS")
