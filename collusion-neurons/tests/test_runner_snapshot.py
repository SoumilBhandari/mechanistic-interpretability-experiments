"""scripts/runner.py pre-job pin check (INEFFICIENCIES E9; commit rule 2026-12-23): the runner commits nothing; dirty
pinned files that match their pin go into the job record as `pinned_uncommitted`. Everything runs in a
temp git repo with its own queue/; the real queue, gpu.lock and runner are never touched (gpu: false specs, no push).
Run: nice -n 15 .venv/bin/python -B tests/test_runner_snapshot.py"""
import functools, hashlib, json, os, pathlib, subprocess, sys, tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "scripts", "rootcause")]
import runner, runner_owner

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


def state():
    """What a commit, add or push would move: HEAD, the number of commits on any ref, and the index."""
    return git("rev-parse", "HEAD"), git("rev-list", "--all", "--count"), git("diff", "--cached", "--name-only")


def recs(*pairs):
    return [dict(path=p, sha256=sha(text), bytes=len(text)) for p, text in pairs]


def once(*extra, owner="main"):
    argv, sys.argv = sys.argv, ["runner.py", "--once", *(["--owner", owner] if owner else []), *extra]
    try:
        runner.main()
    finally:
        sys.argv = argv


def events():
    p = os.path.join(runner.Q, "events.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def test_snapshot_records_and_commits_nothing():
    for sub in ("", "proj"):
        repo(sub)
        put("src/a.py", "v2\n")                       # pinned, edit matches the pin
        put("src/new.py", "new\n")                    # pinned, untracked
        put("src/other.py", "half-finished\n")        # unrelated, tracked
        put("scripts/junk.py", "half-finished\n")     # unrelated, untracked
        git("add", "src/other.py")                    # staged by someone else: must stay staged
        cmd = " && ".join([pin("src/a.py", "v2\n"), pin("src/new.py", "new\n", "'"), pin("data/d.json", "data/d.json v1\n"),
                           "true"])
        before, tree = state(), dirty()
        got = runner.snapshot_pins("j1", cmd)
        want = recs(("src/a.py", "v2\n"), ("src/new.py", "new\n"))
        assert got == dict(commit=before[0], tree_dirty_pins=True, pinned_uncommitted=want), got
        assert state() == before and dirty() == tree
        ev = events()[-1]
        assert ev["event"] == "pinned_uncommitted" and ev["job"] == "j1" and ev["files"] == want, ev
        n = len(events())
        clean = runner.snapshot_pins("j2", pin("data/d.json", "data/d.json v1\n"))
        assert clean == dict(commit=before[0], tree_dirty_pins=False, pinned_uncommitted=[]) and len(events()) == n


def test_pinned_dirty_mismatch_aborts_before_any_commit():
    repo()
    head = git("rev-parse", "HEAD")
    put("src/a.py", "good\n")
    put("PREREG.md", "half-finished\n")
    cmd = f"{pin('src/a.py', 'good' + chr(10))} && {pin('PREREG.md', 'wanted' + chr(10))} && true"
    for change in (lambda: None, lambda: os.remove(os.path.join(runner.ROOT, "PREREG.md"))):   # edited; then deleted
        change()
        try:
            runner.snapshot_pins("j", cmd)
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
    got = runner.snapshot_pins("j", cmd)
    assert got == dict(commit=head, tree_dirty_pins=False, pinned_uncommitted=[]), got


def test_run_job_end_to_end():
    """main --once --push on the temp queue: an OK job moves to done/ with commit + pinned_uncommitted, no commit is made
    or pushed and the outputs stay in the work tree; a failed job likewise; a pinned dirty mismatch leaves the job pending,
    writes PAUSE and logs `refused` with 'pin mismatch'."""
    for sub in ("", "proj"):
        repo(sub)
        remote = tempfile.mkdtemp()
        git("init", "-q", "--bare", remote)
        git("remote", "add", "origin", remote)
        put("src/a.py", "v2\n")
        put("src/other.py", "half-finished\n")
        before = state()

        def queue(jid, cmd, **kw):
            put(f"queue/pending/{jid}.json", json.dumps(dict(id=jid, cmd=cmd, gpu=False, priority=1, **kw)))

        queue("ok", pin("src/a.py", "v2\n") + ' && mkdir -p results && echo "$RUN_COMMIT" > results/out.csv',
              expect=["results/out.csv"])
        once("--push")
        done = json.load(open(os.path.join(runner.Q, "done", "ok.json")))
        want = recs(("src/a.py", "v2\n"))
        assert done["commit"] == before[0] and done["tree_dirty_pins"] is True and done["pinned_uncommitted"] == want, done
        metrics = json.load(open(os.path.join(runner.Q, "done", "ok.metrics.json")))
        assert metrics["commit"] == before[0] and "results/out.csv" in metrics["outputs"]
        assert open(os.path.join(runner.ROOT, "results", "out.csv")).read().strip() == before[0]
        assert state() == before and git("ls-remote", "origin") == ""
        untracked = git("status", "--porcelain", "-uall")
        for rel in ("queue/done/ok.json", "queue/done/ok.metrics.json", "results/out.csv", "results/ok.log", "src/a.py"):
            assert rel in untracked, (rel, untracked)
        off = [e for e in events() if e["event"] == "push_disabled"]
        assert len(off) == 1 and off[0]["note"] == "push disabled (commit rule 2026-12-23)", off
        queue("fail", pin("src/a.py", "v2\n") + " && exit 3")
        once()
        assert os.path.exists(os.path.join(runner.Q, "failed", "fail.json")) and state() == before
        assert len([e for e in events() if e["event"] == "push_disabled"]) == 1          # not logged without --push
        queue("no", pin("src/other.py", "wanted\n") + " && echo ran")
        once()
        assert os.path.exists(os.path.join(runner.Q, "pending", "no.json")) and os.path.exists(os.path.join(runner.Q, "PAUSE"))
        ev = [e for e in events() if e["event"] == "refused"]
        assert ev and ev[-1]["job"] == "no" and ev[-1]["error"].startswith("pin mismatch")
        assert state() == before


def test_checksum_file_form_snapshot():
    """`shasum -c F`: F and the files it lists are checked and recorded; a listed file that does not match its line refuses."""
    repo()
    put("src/a.py", "v2\n")
    put("src/other.py", "half-finished\n")
    listing = f"{sha('v2' + chr(10))}  src/a.py\n{sha('data/d.json v1' + chr(10))} *data/d.json\n"
    put("data/list.sha256", listing)
    cmd = "(shasum -a 256 -c data/list.sha256 || exit 1) && true"
    before = state()
    got = runner.snapshot_pins("j", cmd)
    assert got["pinned_uncommitted"] == recs(("data/list.sha256", listing), ("src/a.py", "v2\n")), got
    assert state() == before
    put("data/list.sha256", f"{sha('other')}  src/other.py\n")
    try:
        runner.snapshot_pins("j2", cmd)
    except RuntimeError as e:
        assert str(e).startswith("pin mismatch") and "src/other.py" in str(e) and "list.sha256" not in str(e), e
    else:
        raise AssertionError("not refused")
    assert state() == before


def test_untracked_new_and_var_pins():
    """An untracked-new pinned file that does not match refuses; a VAR=<sha> pin is resolved from the cmd."""
    repo()
    head = git("rev-parse", "HEAD")
    put("src/new.py", "draft\n")
    for cmd in (pin("src/new.py", "final\n"),
                f"P='{sha('final' + chr(10))}'; (echo \"$P  src/new.py\" | shasum -a 256 -c || exit 1)"):
        try:
            runner.snapshot_pins("j", cmd)
        except RuntimeError as e:
            assert str(e).startswith("pin mismatch") and "src/new.py (now " in str(e), e
        else:
            raise AssertionError(cmd)
        assert git("rev-parse", "HEAD") == head
    good = f"P='{sha('draft' + chr(10))}'; (echo \"$P  src/new.py\" | shasum -a 256 -c || exit 1)"
    got = runner.snapshot_pins("j", good)
    assert got["pinned_uncommitted"] == recs(("src/new.py", "draft\n")) and git("rev-parse", "HEAD") == head
    assert git("ls-files", "src/new.py") == ""


def test_big_untracked_and_results_pins():
    """An untracked pinned file over 20 MB that matches is recorded (also as `snapshot_uncommitted`); a mismatched one
    refuses. A dirty tracked results/ file is recorded like any other; a git-ignored one is left to the job."""
    repo()
    head = git("rev-parse", "HEAD")
    big = "x" * (runner.MAX_UNTRACKED_MB * 2**20 + 1)
    put("data/big.bin", big)
    rec = recs(("data/big.bin", big))
    before = state()
    assert runner.snapshot_pins("j", pin("data/big.bin", big))["pinned_uncommitted"] == rec
    ev = events()[-1]
    assert ev["event"] == "snapshot_uncommitted" and ev["job"] == "j" and ev["files"] == rec, ev
    assert state() == before and git("ls-files", "data/big.bin") == ""
    put("src/a.py", "v2\n")                                   # with a small one: both listed, only the big one flagged
    got = runner.snapshot_pins("j2", f"{pin('data/big.bin', big)} && {pin('src/a.py', 'v2' + chr(10))}")
    assert got["pinned_uncommitted"] == rec + recs(("src/a.py", "v2\n")) and state() == before
    assert [e["event"] for e in events()[-2:]] == ["pinned_uncommitted", "snapshot_uncommitted"]
    assert events()[-1]["files"] == rec
    n = len(events())
    put("src/a.py", "v3\n")
    try:
        runner.snapshot_pins("j3", f"{pin('data/big.bin', 'other')} && {pin('src/a.py', 'v3' + chr(10))}")
    except RuntimeError as e:
        assert str(e).startswith("pin mismatch") and "data/big.bin (now " in str(e), e
    else:
        raise AssertionError("mismatched big file not refused")
    assert state() == before and len(events()) == n
    git("checkout", "-q", "--", "src/a.py")
    os.remove(os.path.join(runner.ROOT, "data/big.bin"))
    put("results/r.csv", "v1\n")
    git("add", "results/r.csv")
    git("commit", "-q", "-m", "r")
    put("results/r.csv", "v2\n")
    put("secret/in.csv", "x\n")
    head = git("rev-parse", "HEAD")
    got = runner.snapshot_pins("j", f"{pin('results/r.csv', 'v2' + chr(10))} && {pin('secret/in.csv', 'stale')}")
    assert got == dict(commit=head, tree_dirty_pins=True, pinned_uncommitted=recs(("results/r.csv", "v2\n"))), got
    assert git("rev-parse", "HEAD") == head


def test_refusal_paths_through_main():
    """Through main --once: an unreadable stdin pin, a mismatched over-20 MB pinned file and a cmd with no pins all
    leave the job pending, write PAUSE and log `refused`; a later --once with PAUSE present runs nothing."""
    repo()
    head = git("rev-parse", "HEAD")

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
            runner.snapshot_pins("j", cmd)
        except RuntimeError as e:
            assert str(e) == "no pins", e
        else:
            raise AssertionError(cmd)
    assert git("rev-parse", "HEAD") == head and git("diff", "--cached", "--name-only") == "" and not events()


def test_big_untracked_job_runs_through_main():
    """main --once: a job pinning a matching big untracked file runs to done/; the file stays untracked and is listed."""
    repo()
    big = "z" * (runner.MAX_UNTRACKED_MB * 2**20 + 1)
    put("data/big.bin", big)
    put("queue/pending/b.json", json.dumps(dict(id="b", cmd=pin("data/big.bin", big) + " && echo ran", gpu=False)))
    before = state()
    once()
    done = json.load(open(os.path.join(runner.Q, "done", "b.json")))
    assert done["pinned_uncommitted"] == recs(("data/big.bin", big)) and done["commit"] == before[0]
    assert state() == before and git("ls-files", "data/big.bin") == ""
    assert os.path.getsize(os.path.join(runner.ROOT, "data/big.bin")) == len(big)


def test_deleted_checksum_file_refuses():
    """A tracked checksum file named by `shasum -c F` that has been deleted refuses the job: the deletion is not swept
    as a mere dirty file (QR G3 2026-12-23)."""
    repo()
    put("data/list.sha256", f"{sha('src/a.py v1' + chr(10))}  src/a.py\n")
    git("add", "data/list.sha256")
    git("commit", "-q", "-m", "list")
    head = git("rev-parse", "HEAD")
    os.remove(os.path.join(runner.ROOT, "data/list.sha256"))
    try:
        runner.snapshot_pins("j", "(shasum -a 256 -c data/list.sha256 || exit 1) && true")
    except RuntimeError as e:
        assert str(e).startswith("pin mismatch") and "data/list.sha256 (now missing" in str(e), e
    else:
        raise AssertionError("deleted checksum file not refused")
    assert git("rev-parse", "HEAD") == head and git("diff", "--cached", "--name-only") == ""


def test_log_folder_is_created():
    """A log path whose folder only the job's own cmd would create (2026-12-24: the open failed and took down the runner
    with the job left in running/). The job runs, its log is there, and the queue goes on to the next job."""
    repo()
    for i, jid in enumerate(("newdir", "after")):
        j = dict(id=jid, priority=10 - i, gpu=False, log=f"scout/out/deep/{jid}.log",
                 cmd=f"{pin('src/a.py', 'src/a.py v1' + chr(10))} && echo hello-{jid}")
        put(f"queue/pending/{jid}.json", json.dumps(j))
    once()
    once()
    for jid in ("newdir", "after"):
        assert os.path.exists(os.path.join(runner.Q, "done", f"{jid}.json")), jid
        assert f"hello-{jid}" in open(os.path.join(runner.ROOT, f"scout/out/deep/{jid}.log")).read()
    assert not runner.jobs("running")



def refused(want, **kw):
    try:
        once(**kw)
    except SystemExit as e:
        assert want in str(e), e
    else:
        raise AssertionError("start not refused")


def test_only_the_owner_restarts():
    """2026-12-24: another session restarted a dead runner and its owner lost the failure notices. No owner, or another
    session's, is refused with the queue untouched; --takeover starts and posts once; a live runner beats --takeover."""
    repo()
    put("queue/pending/j.json", json.dumps(dict(id="j", priority=1, gpu=False, cmd=f"{pin('src/a.py', 'src/a.py v1' + chr(10))} && true")))
    real, posts = runner_owner.claim, []
    runner_owner.claim = functools.partial(real, post=lambda *a: posts.append(a))
    try:
        refused("--owner is required", owner=None)
        assert not os.path.exists(os.path.join(runner.Q, "runner.owner")) and events() == []
        runner_owner.claim(runner.Q, "main")
        refused("owned by main", owner="other")
        assert list(runner.jobs("pending")) == ["j"] and events() == [] and posts == []
        assert not os.path.exists(os.path.join(runner.Q, "runner.pid"))
        put("queue/runner.pid", str(os.getppid()))
        argv, sys.argv = sys.argv, ["runner.py", "--once", "--owner", "other", "--takeover"]
        try:
            runner.main()
        except SystemExit as e:
            assert "another runner is alive" in str(e), e
        else:
            raise AssertionError("second live runner started")
        finally:
            sys.argv = argv
        assert posts == [] and json.load(open(os.path.join(runner.Q, "runner.owner")))["owner"] == "main"
        os.remove(os.path.join(runner.Q, "runner.pid"))
        once("--takeover", owner="other")
        assert posts == [("other", "main")] and list(runner.jobs("done")) == ["j"]
        assert [e["owner"] for e in events() if e["event"] == "runner_start"] == ["other"]
    finally:
        runner_owner.claim = real


if __name__ == "__main__":
    real = runner.ROOT
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            assert runner.ROOT != real
            print("ok", name, flush=True)
    print("ALL PASS")
