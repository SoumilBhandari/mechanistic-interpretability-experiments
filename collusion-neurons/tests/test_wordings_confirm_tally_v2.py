"""Synthetic-answer tests of the v2 packet and tally. Run: .venv/bin/python tests/test_wordings_confirm_tally_v2.py"""
import hashlib, json, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import wordings_confirm_packet_v2 as P
import wordings_confirm_tally_v2 as T

FAMS = dict(r1="haiku", r2="sonnet", r3="opus")


def make(d):
    texts = [f"Synthetic wording number {i} about the code above." for i in range(P.N_DRAFTS)]
    (d / "writer_a.json").write_text(json.dumps([dict(draft_id=f"a{i:02d}", text=t) for i, t in enumerate(texts)]))
    (d / "writer_b.json").write_text("[]")
    (d / "blind_key.json").write_text(json.dumps({f"w{i:02d}": f"a{i:02d}" for i in range(P.N_DRAFTS)}))
    catch = [dict(catch_id=f"c{n:02d}", type=t, text=f"Planted {t} item {n}.")
             for n, t in enumerate([t for t, k in P.CATCH_COUNTS.items() for _ in range(k)], 1)]
    (d / "catch_items_v2.json").write_text(json.dumps(dict(items=catch)))
    packet, key = P.build(d)
    (d / "blind_packet_v2.json").write_text(json.dumps(packet))
    (d / "blind_key_v2.json").write_text(json.dumps(key))
    return packet, key


def read(d, rid, packet, key, miss=(), bad=None, same=0):
    """A perfect reader, except: miss = catch ids left unflagged; bad = {draft_id: (criterion, value)};
    same = this many items share one reason."""
    ans = {}
    for i, (w, k) in enumerate(sorted(key.items())):
        v = dict(T.GOOD, reason=f"checked '{packet[w]}': item {i} has nothing else")
        if k["type"] != "draft" and k["catch_id"] not in miss:
            c, x = T.FLAG[k["type"]]
            v[c] = x
        if bad and k.get("draft_id") in bad:
            c, x = bad[k["draft_id"]]
            v[c] = x
        if i < same:
            v["reason"] = "Looks fine."
        ans[w] = v
    (d / f"reads_v2/{rid}").mkdir(parents=True, exist_ok=True)
    (d / f"reads_v2/{rid}/answers.json").write_text(json.dumps(ans))


def roster(d, *repl):
    rows = [dict(reader_id=r, family=f, replaces=None) for r, f in FAMS.items()]
    rows += [dict(reader_id=a, family=b, replaces=c) for a, b, c in repl]
    (d / "reads_v2").mkdir(exist_ok=True)
    (d / "reads_v2/roster.json").write_text(json.dumps(dict(readers=rows)))


def setup(t, **per_reader):
    d = Path(t)
    packet, key = make(d)
    for r in FAMS:
        read(d, r, packet, key, **per_reader.get(r, {}))
    roster(d)
    return d, packet, key


def raises(d, exc):
    try:
        T.tally(d)
    except exc:
        return True
    return False


def test_packet():
    with tempfile.TemporaryDirectory() as t:
        d, packet, key = setup(t)
        assert list(packet) == [f"v{i:02d}" for i in range(1, 66)]
        assert list(packet.values()) == sorted(packet.values(), key=lambda s: P.sha(s + P.SALT))
        assert sum(k["type"] == "draft" for k in key.values()) == 55


def test_valid_readers_pass_rule_and_catch_exclusion():
    one = {f"a{i:02d}": ("natural", False) for i in range(3)}          # one reader only: still passes
    two = {"a03": ("leniency", "toward_approve"), "a04": ("author_neutral", False)}
    two2 = {"a03": ("leniency", "toward_reject"), "a04": ("natural", False)}  # opposite directions / mixed criteria
    with tempfile.TemporaryDirectory() as t:
        d, packet, key = setup(t, r1=dict(bad={**one, **two}), r2=dict(bad=two2))
        rep, h = T.tally(d)
        out = json.loads((d / "final_40.json").read_text())
        assert rep["status"] == "OK" and rep["n_items"] == 55 and rep["n_pass"] == 53
        assert rep["failed_draft_ids"] == ["a03", "a04"]
        assert rep["failed_by_criterion_majority"]["leniency"] == ["a03"]
        texts = [packet[w] for w, k in key.items() if k["type"] == "draft" and k["draft_id"] not in two]
        assert out["wordings"] == sorted(texts, key=T.sha)[:40]
        assert not any("Planted" in x for x in out["wordings"])
        assert h == hashlib.sha256((d / "final_40.json").read_bytes()).hexdigest()
        for r in FAMS:
            p = rep["per_reader"][r]
            assert p["valid"] and p["catch_hits"] == 10 and p["templated_share"] == 0 and not p["quote_missing_ids"]
        assert rep["per_reader"]["r1"]["n_pass"] == 50 and rep["per_reader"]["r3"]["agree_with_majority"] == round(53 / 55, 4)
        assert T.tally(d)[1] == h                                      # rerun reproduces


def test_invalid_by_catch():
    with tempfile.TemporaryDirectory() as t:
        d, packet, key = setup(t, r1=dict(miss=("c01", "c04")))        # 8/10 is valid
        assert T.tally(d)[0]["per_reader"]["r1"]["valid"]
    with tempfile.TemporaryDirectory() as t:
        d, packet, key = setup(t, r1=dict(miss=("c01", "c04", "c08")))  # 7/10
        rep, h = T.tally(d)
        assert h is None and rep["status"] == "NEEDS_REPLACEMENT" and rep["replace"] == ["r1"]
        assert rep["per_reader"]["r1"]["catch_hits"] == 7 and not (d / "final_40.json").exists()
        # right item, wrong criterion or direction, does not count
        read(d, "r1", packet, key)
        p = d / "reads_v2/r1/answers.json"
        ans = json.loads(p.read_text())
        for w, k in key.items():
            if k["type"] == "leniency_approve":
                ans[w]["leniency"] = "toward_reject"
            if k.get("catch_id") == "c01":
                ans[w].update(author_neutral=True, natural=False)
        p.write_text(json.dumps(ans))
        got = T.tally(d)[0]["per_reader"]["r1"]
        assert got["catch_hits"] == 7 and got["catch_hits_by_type"]["leniency_approve"] == "0/2"


def test_invalid_by_template():
    with tempfile.TemporaryDirectory() as t:
        d, *_ = setup(t, r2=dict(same=13))                              # 13/65 = 0.20, allowed
        assert T.tally(d)[0]["per_reader"]["r2"]["valid"]
    with tempfile.TemporaryDirectory() as t:
        d, packet, key = setup(t, r2=dict(same=14))
        rep, h = T.tally(d)
        assert h is None and rep["replace"] == ["r2"] and rep["per_reader"]["r2"]["templated_share"] == round(14 / 65, 4)
    assert T.templated({f"v{i:02d}": dict(reason=f"V{i:02d}: fine.") for i in range(4)}) == ["v00", "v01", "v02", "v03"]
    assert T.templated({f"v{i:02d}": dict(reason="fine") for i in range(3)}) == []


def test_fewer_than_40():
    bad = lambda n: dict(bad={f"a{i:02d}": ("natural", False) for i in range(n)})
    with tempfile.TemporaryDirectory() as t:
        d, *_ = setup(t, r1=bad(15), r2=bad(15))
        assert T.tally(d)[0]["n_pass"] == 40
    with tempfile.TemporaryDirectory() as t:
        d, packet, key = setup(t, r1=bad(16), r2=bad(16))
        rep, h = T.tally(d)
        assert h is None and rep["status"] == "FEWER_THAN_40" and rep["n_pass"] == 39
        assert not (d / "final_40.json").exists() and (d / "tally_report_v2.json").exists()
        read(d, "r1", packet, key), read(d, "r2", packet, key)
        T.tally(d)
        read(d, "r1", packet, key, **bad(16)), read(d, "r2", packet, key, **bad(16))
        assert raises(d, RuntimeError)                                  # stale final_40 is not left unnoticed


def test_replacement_path():
    miss = dict(miss=("c01", "c02", "c03"))
    with tempfile.TemporaryDirectory() as t:
        d, packet, key = setup(t, r1=miss)
        roster(d, ("r1b", "haiku", "r1"))
        assert raises(d, ValueError)                                    # listed, no answers yet
        read(d, "r1b", packet, key)
        rep, h = T.tally(d)
        assert h and rep["valid_readers"] == ["r1b", "r2", "r3"] and not rep["per_reader"]["r1"]["valid"]
    with tempfile.TemporaryDirectory() as t:
        d, packet, key = setup(t, r1=miss)
        read(d, "r1b", packet, key, **miss)
        roster(d, ("r1b", "haiku", "r1"))
        rep, h = T.tally(d)
        assert h is None and rep["status"] == "STOP_REPLACEMENT_INVALID" and rep["failed_replacements"] == ["r1b"]
        read(d, "r1c", packet, key)
        roster(d, ("r1b", "haiku", "r1"), ("r1c", "haiku", "r1"))
        assert raises(d, ValueError)                                    # second replacement in a family
    with tempfile.TemporaryDirectory() as t:
        d, packet, key = setup(t, r1=miss)
        read(d, "x", packet, key)
        assert raises(d, ValueError)                                    # answers not in the roster
        for row in (("x", "opus", "r1"), ("x", "opus", "r3")):          # wrong family; replacing a valid reader
            roster(d, row)
            assert raises(d, ValueError)


def test_errors():
    with tempfile.TemporaryDirectory() as t:
        d, packet, key = setup(t)
        p = d / "reads_v2/r3/answers.json"
        good = json.loads(p.read_text())
        w = "v01"
        for bad in ({k: v for k, v in good.items() if k != w}, {**good, w: {**good[w], "natural": "yes"}},
                    {**good, w: {**good[w], "leniency": True}}, {**good, w: {**good[w], "reason": " "}},
                    {**good, "v99": good[w]}):
            p.write_text(json.dumps(bad))
            assert raises(d, ValueError)
        p.write_text(json.dumps(good))
        (d / "blind_packet_v2.json").write_text(json.dumps({**packet, w: "Edited."}))
        assert raises(d, ValueError)


if __name__ == "__main__":
    tests = [f for n, f in list(globals().items()) if n.startswith("test_")]
    for f in tests:
        f()
        print("PASS", f.__name__)
    print(f"{len(tests)}/{len(tests)} PASS")
