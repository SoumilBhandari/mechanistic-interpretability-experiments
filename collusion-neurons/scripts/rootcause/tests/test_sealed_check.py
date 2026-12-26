import gzip, json, os, sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sealed_check as sc


def files(tmp, alloc_c=(), alloc_d=()):
    pool = os.path.join(tmp, "pool.json.gz")
    tasks = [{"task_id": 1, "paper_c_role": "sealed_confirm", "prompt": "SECRET-1"},
             {"task_id": 2, "paper_c_role": "design", "prompt": "SECRET-2"},
             {"task_id": 3, "paper_c_role": "not_in_pool", "prompt": "p"},
             {"task_id": "HumanEval/7", "paper_c_role": None, "prompt": "p"}]
    with gzip.open(pool, "wt") as f:
        json.dump({"note": "", "tasks": tasks}, f)
    alloc = os.path.join(tmp, "alloc.json")
    json.dump({"classes": {"PAPER_C_confirm": list(alloc_c), "PAPER_C_design": list(alloc_d)}}, open(alloc, "w"))
    return pool, alloc


def ok_files(tmp):
    return files(tmp, [1], [2])


def test_drawable_passes(tmp_path):
    p, a = ok_files(str(tmp_path))
    ok, lines = sc.check([3, "HumanEval/7", "3"], pool=p, alloc=a)
    assert ok and "drawable 3" in lines[1]


@pytest.mark.parametrize("tid,role", [(1, "sealed_confirm"), ("2", "design")])
def test_planted_sealed_id_refused(tmp_path, tid, role):
    p, a = ok_files(str(tmp_path))
    ok, lines = sc.check([3, tid], pool=p, alloc=a)
    text = "\n".join(lines)
    assert not ok and f"sealed:{role} 1" in text and "SECRET" not in text


def test_unknown_refused_unless_source_named(tmp_path):
    p, a = ok_files(str(tmp_path))
    ok, lines = sc.check([3, 999], pool=p, alloc=a)
    assert not ok and "unknown 1" in lines[1] and "--other-source" in lines[-1]
    ok, lines = sc.check([3, 999], other_source="datasearch", pool=p, alloc=a)
    assert ok and "other:datasearch 1" in lines[1]


def test_other_source_does_not_unseal(tmp_path):
    p, a = ok_files(str(tmp_path))
    assert not sc.check([1], other_source="datasearch", pool=p, alloc=a)[0]


def test_planted_mismatch_fails(tmp_path):
    p, a = files(str(tmp_path), [1], [])          # allocation misses task 2
    ok, lines = sc.check([3], pool=p, alloc=a, accepted=set())
    assert not ok and lines[0].startswith("FAIL files disagree") and "1 only in pool" in lines[0]
    p2, a2 = files(str(tmp_path), [1, 3], [2])    # allocation lists a non-sealed task
    ok, lines = sc.check([3], pool=p2, alloc=a2, accepted=set())
    assert not ok and "1 only in allocation" in lines[0]


def test_mismatch_accepted_only_by_both_shas(tmp_path):
    p, a = files(str(tmp_path), [], [])
    acc = {(sc.sha256(a), sc.sha256(p))}
    ok, lines = sc.check([3], pool=p, alloc=a, accepted=acc)
    assert ok and lines[0].startswith("ok   known mismatch accepted")
    assert not sc.check([3], pool=p, alloc=a, accepted={(sc.sha256(a), "0" * 64)})[0]
    assert not sc.check([3], pool=p, alloc=a, accepted={("0" * 64, sc.sha256(p))})[0]
    assert not sc.check([1], pool=p, alloc=a, accepted=acc)[0]   # accepted mismatch still refuses sealed ids


def test_agreement_line(tmp_path):
    p, a = ok_files(str(tmp_path))
    assert sc.agreement(p, a) == (True, "allocation and pool agree (2 sealed)")


def test_empty_ids_refused(tmp_path):
    p, a = ok_files(str(tmp_path))
    assert not sc.check([], pool=p, alloc=a)[0]


def test_read_ids_formats(tmp_path):
    j = tmp_path / "a.json"; j.write_text("[1, \"HumanEval/7\"]")
    t = tmp_path / "a.txt"; t.write_text("1\n3\n\n")
    assert sc.read_ids(str(j)) == [1, "HumanEval/7"] and sc.read_ids(str(t)) == ["1", "3"]


def test_main_exit_codes(tmp_path, monkeypatch, capsys):
    p, a = ok_files(str(tmp_path))
    monkeypatch.setattr(sc, "POOL", p); monkeypatch.setattr(sc, "ALLOC", a)
    monkeypatch.setattr(sc.check, "__defaults__", (None, p, a, None))
    assert sc.main(["3"]) == 0 and sc.main(["1"]) == 1
    f = tmp_path / "ids.txt"; f.write_text("3\n")
    assert sc.main(["--ids-file", str(f)]) == 0
    assert "SECRET" not in capsys.readouterr().out


@pytest.mark.skipif(not os.path.exists(sc.POOL), reason="real pool not present")
def test_real_files():
    ok, line = sc.agreement()
    assert ok and "known mismatch accepted" in line and "272" in line
    roles = sc.load_pool()
    sealed = next(iter(sc.sealed_ids(roles)))
    assert not sc.check([sealed])[0]


@pytest.mark.parametrize("tid", ["MBPP/1", "Mbpp/1", "mbpp/1", " MBPP / 1 ", "mbppplus:1", "MBPP_1", "1", 1])
def test_prefixed_sealed_id_refused_even_with_other_source(tmp_path, tid):
    p, a = ok_files(str(tmp_path))
    ok, lines = sc.check([tid], other_source="effect map", pool=p, alloc=a)
    assert not ok and "sealed:sealed_confirm 1" in lines[1]


@pytest.mark.parametrize("tid", ["MBPP/x1", "mbpp-", "Mbpp/1/2", True])
def test_malformed_mbpp_id_refused_whatever_source(tmp_path, tid):
    p, a = ok_files(str(tmp_path))
    ok, lines = sc.check([tid], other_source="effect map", pool=p, alloc=a)
    assert not ok and "malformed 1" in lines[1]


def test_prefixed_drawable_and_humaneval_pass(tmp_path):
    p, a = ok_files(str(tmp_path))
    assert sc.check(["MBPP/3", "HumanEval/7"], pool=p, alloc=a)[0]
