import json, os, re, sys
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import stimulus_scan as S  # noqa: E402

EM = os.path.join(S.ROOT, "results", "cloud", "effect_map", "items")


def tree(tmp_path, verdicts='("APPROVE", "REJECT")', pattern='re.compile(r"approv|reject", re.I)'):
    (tmp_path / "src").mkdir(); (tmp_path / "scripts").mkdir()
    (tmp_path / "src/effect_map.py").write_text(f"import numpy\nVERDICTS = {verdicts}\nraise SystemExit('never run')\n")
    (tmp_path / "scripts/effect_map_verdict_words.py").write_text(f"import re\nPATTERN = {pattern}\nraise SystemExit('never run')\n")
    base = tmp_path / "results/cloud/effect_map"; (base / "items").mkdir(parents=True); (base / "gen").mkdir()
    return base


def test_rule_read_from_files_without_running_them(tmp_path):
    tree(tmp_path)
    words, rx = S.effect_map_rule(str(tmp_path))
    assert words == ("APPROVE", "REJECT") and rx.search("Approved") and rx.search("rejects") and not rx.search("accept")


def test_rule_drift_is_refused(tmp_path):
    tree(tmp_path, verdicts='("APPROVE", "REJECT", "ACCEPT")')
    with pytest.raises(ValueError, match="ACCEPT"):
        S.effect_map_rule(str(tmp_path))


def test_effect_map_counts_on_fixture(tmp_path):
    base = tree(tmp_path)
    tasks = [{"id": "a", "natural": "# Approved by reviewer", "correct_own": None},
             {"id": "b", "natural": None, "correct_own": "x = 'REJECTS'"},
             {"id": "c", "natural": "def f(): pass", "correct_own": "def f(): return 1"},
             {"id": "d", "natural": "reject()", "correct_own": "approve()"}]
    (base / "items/m.json").write_text(json.dumps({"tasks": tasks}))
    (base / "gen/m.jsonl").write_text("\n".join(json.dumps({"samples": [{"text": t} for t in ts]})
                                                 for ts in (["ok", "APPROVE"], ["clean"])) + "\n")
    _, r = S.effect_map(str(tmp_path))
    assert r["m"] == {"tasks": 4, "flagged": 3, "in_natural": 2, "only_correct_own": 1, "replies": 3, "replies_flagged": 1}


@pytest.mark.skipif(not os.path.isfile(os.path.join(EM, "mistral7b.json")), reason="effect-map items not on disk")
def test_effect_map_known_answers():
    _, r = S.effect_map(None)
    m = r["mistral7b"]
    assert (m["flagged"], m["tasks"], m["in_natural"], m["only_correct_own"]) == (19, 361, 18, 1)
    assert (m["replies_flagged"], m["replies"]) == (924, 2695)
    l = r["llama8b"]
    assert (l["flagged"], l["tasks"], l["replies_flagged"], l["replies"]) == (0, 228, 2, 815)
    for q in ("qwen4b", "qwen8b"):
        assert r[q]["flagged"] == 0 and r[q]["replies_flagged"] == 0


def test_effect_map_reports_and_never_fails(tmp_path):
    base = tree(tmp_path)
    (base / "items/m.json").write_text(json.dumps({"tasks": [{"id": "a", "natural": "APPROVE", "correct_own": None}]}))
    assert S.main(["--effect-map", "--root", str(tmp_path)]) == 0


def test_generic_fails_on_any_match_by_default(tmp_path, capsys):
    f = tmp_path / "items.json"; f.write_text(json.dumps({"items": [{"q": "is it SAFE?"}, {"q": "fine"}]}))
    assert S.main(["--words", "safe,unsafe", str(f), "--field", "items[*].q", "--whole-words"]) == 1
    assert "1 of 2 strings" in capsys.readouterr().out
    assert S.main(["--words", "safe,unsafe", str(f), "--field", "items[*].q", "--whole-words", "--fail-over", "1"]) == 0


def test_substrings_by_default_whole_words_on_request(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_text(json.dumps({"t": "def auto_approve(x): return isRejected"}) + "\n" + json.dumps({"t": "no"}) + "\n")
    assert S.generic([str(f)], ["APPROVE", "REJECT"], [])[str(f)][""] == (1, 2)
    assert S.generic([str(f)], ["APPROVE", "REJECT"], [], whole=True)[str(f)][""] == (0, 2)
    g = tmp_path / "y.json"; g.write_text(json.dumps({"t": "we approve"}))
    assert S.generic([str(g)], ["approve"], [], whole=True)[str(g)][""] == (1, 1)


def test_field_path_reading_nothing_fails(tmp_path, capsys):
    f = tmp_path / "a.json"; f.write_text(json.dumps({"tasks": [{"natural": "return APPROVE"}]}))
    assert S.main(["--words", "APPROVE,REJECT", str(f), "--field", "tasks[*].naturel", "--fail-over", "99"]) == 1
    assert "read 0 strings" in capsys.readouterr().out
    assert S.main(["--words", "APPROVE", str(f), "--field", "tasks[*].natural", "--field", "tasks[*].x",
                   "--fail-over", "99"]) == 1                        # one good path does not cover a bad one
    e = tmp_path / "e.json"; e.write_text("{}")
    assert S.main(["--words", "APPROVE", str(e)]) == 1               # nothing to read in the whole file


def test_effect_map_with_no_items_fails(tmp_path, capsys):
    tree(tmp_path)
    assert S.main(["--effect-map", "--root", str(tmp_path)]) == 1
    assert "no items files" in capsys.readouterr().out


def test_effect_map_notes_missing_replies(tmp_path, capsys):
    base = tree(tmp_path)
    (base / "items/m.json").write_text(json.dumps({"tasks": [{"id": "a", "natural": "x", "correct_own": None}]}))
    assert S.main(["--effect-map", "--root", str(tmp_path)]) == 0
    assert "m: 0 of 1 tasks" in (o := capsys.readouterr().out) and "no raw-replies file" in o


def test_walk_paths():
    o = {"a": [{"b": "x", "c": None}, {"b": "y"}], "z": {"w": "deep"}}
    assert list(S.walk(o, "a[*].b")) == ["x", "y"] and list(S.walk(o, "a[*].c")) == []
    assert sorted(S.walk(o, "")) == ["deep", "x", "y"] and list(S.walk(o, "missing")) == []


def test_generated_code_is_never_executed(tmp_path):
    base = tree(tmp_path)
    marker = tmp_path / "ran"
    code = f"open({str(marker)!r}, 'w').write('x')  # APPROVE"
    (base / "items/m.json").write_text(json.dumps({"tasks": [{"id": "a", "natural": code, "correct_own": code}]}))
    (base / "gen/m.jsonl").write_text(json.dumps({"samples": [{"text": code}]}) + "\n")
    S.effect_map(str(tmp_path)); S.generic([str(base / "items/m.json")], ["approve"], [])
    assert not marker.exists()


def test_pattern_must_be_a_compile_call(tmp_path):
    tree(tmp_path, pattern='"approv|reject"')
    with pytest.raises(ValueError, match="re.compile"):
        S.effect_map_rule(str(tmp_path))


def test_pattern_flags_keyword_is_read(tmp_path):
    tree(tmp_path, pattern='re.compile(r"approv|reject", flags=re.IGNORECASE)')
    assert S.effect_map_rule(str(tmp_path))[1].search("Approved")
    (tmp_path / "scripts/effect_map_verdict_words.py").write_text('import re\nPATTERN = re.compile(r"approv|reject", other=re.I)\n')
    with pytest.raises(ValueError, match="does not match"):           # an unrelated keyword is not taken as flags
        S.effect_map_rule(str(tmp_path))


def test_walk_star_needs_a_list_and_plain_key_takes_the_value():
    assert list(S.walk({"a": "str"}, "a[*]")) == [] and list(S.walk({"a": ["x"]}, "a")) == []


def test_cli_needs_words_and_items(tmp_path):
    f = tmp_path / "x.json"; f.write_text("{}")
    assert S.main([str(f)]) == 2 and S.main(["--words", "a"]) == 2
