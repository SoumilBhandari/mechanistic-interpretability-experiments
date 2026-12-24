import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import disk_hygiene as d

R, H = d.ROOT, d.HUB


def test_classes():
    refs = "results/scratch_b8p1/run.json\nmodel: Qwen/Qwen3.6-27B"
    assert d.classify("repo", R + "/papers", refs, {})[0] == "NEVER"
    assert d.classify("repo", R + "/data/paper_c/private", refs, {})[0] == "NEVER"
    assert d.classify("repo", R + "/results/scratch_b8p1", refs, {})[0] == "ACTIVE"
    assert d.classify("repo", R + "/results/scratch_old", refs, {})[0] == "UNKNOWN"
    assert d.classify("repo", R + "/results/scratch_old", refs, {"results/scratch_old": {"class": "DONE"}})[0] == "DONE"
    assert d.classify("model", H + "/models--Qwen--Qwen3-8B", refs, {})[0] == "ACTIVE"
    assert d.classify("model", H + "/models--Qwen--Qwen3.6-27B", refs, {})[0] == "ACTIVE"
    assert d.classify("model", H + "/models--x--y", refs, {})[0] == "UNKNOWN"
    assert d.classify("cache", os.path.expanduser("~/.cache/uv"), refs, {})[0] == "REGENERABLE"


def test_short_hides_home():
    assert d.short(os.path.expanduser("~/.cache/uv")) == "~/.cache/uv"
    assert d.short(R + "/data/x") == "data/x"


def test_hard_links_not_counted(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"; a.mkdir(); b.mkdir()
    (a / "big").write_bytes(b"x" * 100000); (a / "solo").write_bytes(b"y" * 100000)
    os.link(a / "big", b / "big")
    free = d.reclaimable(str(a))
    assert 90000 <= free <= 120000   # only "solo": "big" is still linked from b


def test_archive_move_verifies(tmp_path):
    src = tmp_path / "x.npy"; src.write_bytes(b"z" * 1000); arc = tmp_path / "arc"; arc.mkdir()
    d.DISK_ARCHIVE_DIR[0] = str(arc)
    d.act_on(str(src), "moved", "archive drive", 1000, 1000, "DONE", "t")
    assert not src.exists() and len(list(arc.iterdir())) == 1
