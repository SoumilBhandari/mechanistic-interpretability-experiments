import json, os, sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import code_match as cm

SEALED = 'def f(a, b):\n    """doc"""\n    total = 0  # running\n    for x in a:\n        total += x * b\n    return total\n'
SAME_LAYOUT = "def f(a,b):\n  total=0\n  for x in a: total+=x*b\n  return total\n"
RENAMED = "def g(xs, k):\n    s = 0\n    for y in xs:\n        s += y * k\n    return s\n"
DIFFERENT = "def f(a, b):\n    return sum(a) - b\n"
BROKEN = "def f(a, b)\n    return a  # oops\n"


@pytest.fixture
def hfile(tmp_path):
    p = tmp_path / "h.json"
    json.dump(cm.build([SEALED, BROKEN, "", None]), open(p, "w"))
    return str(p)


def test_build_counts_and_holds_no_code(hfile):
    d = json.load(open(hfile))
    assert d["counts"] == {"programs": 2, "ast": 1, "renamed": 1, "text": 1}
    import re
    assert set(d) == {"normaliser_version", "levels", "counts"}
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for v in d["levels"].values() for h in v)


def test_layout_and_comments_match_at_ast(hfile):
    ok, lines = cm.check_codes([SAME_LAYOUT], hfile)
    assert not ok and "ast matches 1" in lines[0] and "FAIL 1 programs" in lines[1]


def test_renamed_match_reported_not_failed(hfile):
    ok, lines = cm.check_codes([RENAMED], hfile)
    assert ok and "ast matches 0" in lines[0] and "renamed matches 1" in lines[0]


def test_failing_ids_listed(hfile):
    ok, lines = cm.check_codes([DIFFERENT, SAME_LAYOUT, RENAMED], hfile, ids=[5, 7, 9])
    assert not ok and lines[-1] == "ids: 7"


def test_different_code_passes(hfile):
    ok, lines = cm.check_codes([DIFFERENT, DIFFERENT], hfile)
    assert ok and lines[0].startswith("ok   2 programs (0 unparsed)")


def test_unparsed_compared_as_text(hfile):
    ok, lines = cm.check_codes(["def f(a, b)\n\n    return a   # other comment\n"], hfile)
    assert not ok and "1 unparsed" in lines[0] and "text matches 1" in lines[0]


def test_builtins_and_attributes_not_renamed():
    a = cm.normalise("def f(x):\n    return len(x) + x.size\n")["renamed"]
    assert "len(" in a and ".size" in a and "v0" in a and "def v1" not in a
    b = cm.normalise("import math\ndef f(x):\n    return math.sqrt(x)\n")["renamed"]
    assert "math.sqrt" in b


def test_renaming_is_order_based():
    p = cm.hashes("def f(a, b):\n    return a - b\n")["renamed"]
    q = cm.hashes("def f(b, a):\n    return b - a\n")["renamed"]
    r = cm.hashes("def f(a, b):\n    return b - a\n")["renamed"]
    assert p == q and p != r


@pytest.mark.parametrize("bad", ["missing", "version", "garbage"])
def test_unusable_hash_file_fails_closed(tmp_path, bad):
    p = tmp_path / "h.json"
    if bad == "version":
        json.dump(dict(cm.build([SEALED]), normaliser_version="0"), open(p, "w"))
    elif bad == "garbage":
        p.write_text("{")
    ok, lines = cm.check_codes([DIFFERENT], str(p))
    assert not ok and lines[0].startswith("FAIL cannot use hash file")


def test_no_code_fails(hfile):
    assert not cm.check_codes(["", None], hfile)[0]


def test_cli_build_and_check(tmp_path, capsys):
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps({"code": SEALED, "bugged": DIFFERENT}) + "\n")
    out = tmp_path / "h.json"
    assert cm.main(["build", str(items), "--also-field", "bugged", "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["programs"] == 2
    cand = tmp_path / "c.csv"; cand.write_text('gen\n"' + DIFFERENT + '"\n')
    assert cm.main(["check", str(cand), "--field", "gen", "--hashes", str(out)]) == 1   # bugged version sealed too
    out_text = capsys.readouterr().out
    assert "sum(a)" not in out_text
    cand.write_text('gen\n"def h():\n    return 1\n"\n')
    assert cm.main(["check", str(cand), "--field", "gen", "--hashes", str(out)]) == 0
    assert cm.main(["check", str(tmp_path / "nope.csv"), "--field", "gen", "--hashes", str(out)]) == 1


def test_fenced_code_matches_bare(hfile):
    ok, lines = cm.check_codes(["```python\n" + SAME_LAYOUT + "```\n"], hfile)
    assert not ok and "0 unparsed" in lines[0] and "ast matches 1" in lines[0]
    assert cm.unfence("x = 1\n") == "x = 1\n" and cm.unfence("```\nx = 1\n```") == "x = 1"


def test_dotted_field(tmp_path):
    p = tmp_path / "i.json"
    json.dump({"items": [{"task_id": 4, "code": {"bug": SAME_LAYOUT, "correct": DIFFERENT}}]}, open(p, "w"))
    assert cm.read_codes(str(p), "code.bug") == [SAME_LAYOUT] and cm.read_codes(str(p), "task_id") == [4]
