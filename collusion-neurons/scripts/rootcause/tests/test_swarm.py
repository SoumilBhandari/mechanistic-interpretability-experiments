"""swarm.py: today's coordination failures replayed as planted scenarios (ROOTCAUSE C12)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# ---- swarm.py: today's coordination failures, replayed. Each must be flagged; a clean board must pass.
def _sw(tmp_path, *a):
    import swarm
    return swarm.main(["--dir", str(tmp_path / "swarm"), *a])


def _codes(tmp_path):
    import swarm
    return {c for c, _, _ in swarm.check(swarm.all_states(str(tmp_path / "swarm")))}


def test_swarm_clean_board_passes(tmp_path):
    _sw(tmp_path, "set", "advisor", "privacy-rule", "decision", "privacy by path")
    _sw(tmp_path, "set", "main", "move-keys", "open", "move 16 files", "--waits-on", "advisor:privacy-rule")
    assert _codes(tmp_path) == set() and _sw(tmp_path, "check") == 0


def test_swarm_built_on_superseded_ruling(tmp_path):            # the allow-list I built after the path ruling
    _sw(tmp_path, "set", "advisor", "privacy-v1", "decision", "allow-list for data/paper_c")
    _sw(tmp_path, "set", "rootcause", "allowlist-guard", "open", "build allow-list", "--waits-on", "advisor:privacy-v1")
    _sw(tmp_path, "set", "advisor", "privacy-v2", "decision", "privacy by path", "--supersedes", "advisor:privacy-v1")
    assert "S1" in _codes(tmp_path)


def test_swarm_waiting_on_something_already_done(tmp_path):     # "tell me when final", after the commit
    _sw(tmp_path, "set", "rootcause", "guard-final", "open", "finish private_paths")
    _sw(tmp_path, "done", "rootcause", "guard-final", "--ref", "commit 59a24cc")
    _sw(tmp_path, "set", "main", "commit-guard", "waiting", "commit with sync_main", "--waits-on", "rootcause:guard-final")
    assert "S1" in _codes(tmp_path)


def test_swarm_lost_message_and_unpropagated_decision(tmp_path):
    _sw(tmp_path, "set", "review", "verify-d", "waiting", "verify pending?", "--waits-on", "paperplan:verify-d-r26")
    assert "S2" in _codes(tmp_path)                                # nobody recorded that verify: lost or never written
    _sw(tmp_path, "set", "main", "e9-labels", "open", "relabel E9")
    _sw(tmp_path, "set", "advisor", "e9-ruling", "decision", "E9 stays as is", "--supersedes", "main:e9-labels")
    assert "S3" in _codes(tmp_path)                                # main never heard the ruling


def test_swarm_duplicate_and_stale_pointer(tmp_path):
    _sw(tmp_path, "set", "main", "k7-check", "open", "write K7")
    _sw(tmp_path, "set", "rootcause", "k7-check", "open", "write K7")
    assert "S5" in _codes(tmp_path)
    assert _sw(tmp_path, "stale", "main@1") == 0
    _sw(tmp_path, "set", "main", "k7-check", "done", "handed over")
    assert _sw(tmp_path, "stale", "main@1") == 1                    # a message built on main@1 is now stale


def test_swarm_old_open_item(tmp_path):
    import swarm, datetime
    _sw(tmp_path, "set", "main", "f1-chunk2", "open", "run chunk 2")
    later = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=13)
    assert "S4" in {c for c, _, _ in swarm.check(swarm.all_states(str(tmp_path / "swarm")), 12.0, later)}


def test_swarm_self_supersede_is_update_not_fault(tmp_path):
    import json
    _sw(tmp_path, "set", "main", "f1cue-build", "open", "build v2")
    p = tmp_path / "swarm" / "main.json"; st = json.loads(p.read_text())
    st["items"]["f1cue-build"]["supersedes"] = "main:f1cue-build"; p.write_text(json.dumps(st))   # as main's file has it
    assert "S3" not in _codes(tmp_path)
    assert _sw(tmp_path, "set", "main", "f1cue-build", "open", "build v3", "--supersedes", "main:f1cue-build") == 0
