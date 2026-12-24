import json, os, sys
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import runner_owner as ro  # noqa: E402


class Board:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def __call__(self, owner, prev):
        self.calls.append((owner, prev))
        if self.fail:
            raise RuntimeError("board down")


def never(*a):
    raise AssertionError("board must not be posted")


def rec(q):
    return json.load(open(q / ro.FNAME))


@pytest.fixture(autouse=True)
def no_real_board(monkeypatch):
    monkeypatch.setattr(ro, "board_post", never)
    monkeypatch.setattr(ro.subprocess, "run", never)


def test_no_file_starts_and_writes(tmp_path):
    ok, _ = ro.claim(str(tmp_path), "main", pid=11, post=never)
    assert ok and rec(tmp_path)["owner"] == "main" and rec(tmp_path)["pid"] == 11
    assert set(rec(tmp_path)) == {"owner", "pid", "started"}


def test_same_owner_starts(tmp_path):
    ro.claim(str(tmp_path), "main", pid=1, post=never)
    ok, _ = ro.claim(str(tmp_path), "main", pid=2, post=never)
    assert ok and rec(tmp_path)["pid"] == 2


def test_other_owner_refused_naming_owner(tmp_path):
    ro.claim(str(tmp_path), "main", pid=1, post=never)
    ok, msg = ro.claim(str(tmp_path), "researcher", pid=2, post=never)
    assert not ok and "main" in msg and "\n" not in msg and rec(tmp_path)["owner"] == "main"


def test_takeover_rewrites_and_posts_once(tmp_path):
    ro.claim(str(tmp_path), "main", pid=1, post=never)
    b = Board()
    ok, _ = ro.claim(str(tmp_path), "researcher", takeover=True, pid=2, post=b)
    assert ok and rec(tmp_path)["owner"] == "researcher" and b.calls == [("researcher", "main")]


def test_board_failure_warns_and_starts(tmp_path):
    ro.claim(str(tmp_path), "main", pid=1, post=never)
    ok, msg = ro.claim(str(tmp_path), "researcher", takeover=True, pid=2, post=Board(fail=True))
    assert ok and "warning" in msg and rec(tmp_path)["owner"] == "researcher"


def test_unreadable_refused_takeover_clears(tmp_path):
    (tmp_path / ro.FNAME).write_text("{not json")
    ok, _ = ro.claim(str(tmp_path), "main", pid=1, post=never)
    assert not ok
    b = Board()
    ok, _ = ro.claim(str(tmp_path), "main", takeover=True, pid=1, post=b)
    assert ok and rec(tmp_path)["owner"] == "main" and b.calls == [("main", None)]


def test_takeover_by_same_owner_does_not_post(tmp_path):
    ro.claim(str(tmp_path), "main", pid=1, post=never)
    assert ro.claim(str(tmp_path), "main", takeover=True, pid=2, post=never)[0]


def test_write_is_atomic_no_temp_left(tmp_path):
    ro.claim(str(tmp_path), "main", pid=1, post=never)
    assert os.listdir(tmp_path) == [ro.FNAME]


def test_cli_exit_codes(tmp_path):
    assert ro.main(["--owner", "main", "--queue", str(tmp_path)]) == 0
    assert ro.main(["--owner", "other", "--queue", str(tmp_path)]) == 1
