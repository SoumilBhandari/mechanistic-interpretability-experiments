"""F1 stage-1 probe packets on a made-up run directory: what a grader sees, the planted answers, and the join passing and
failing. No model, no network.

Run: nice -n 15 .venv/bin/python -B tests/test_f1_stage1_probe_packets.py
"""
import collections
import contextlib
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import f1_stage1 as A                  # noqa: E402
import f1_stage1_probe_packets as P    # noqa: E402

N = 200                                                   # 160 in the first packet, 40 in the second


def raises(fn, match):
    try:
        fn()
    except AssertionError as e:
        assert match in str(e), (match, str(e))
        return
    raise RuntimeError(f"nothing refused ({match})")


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    return path


def make_run(d, n=N):
    """units/, raw/probes/ and forks/DONE.json as the runner leaves them: 4 probes per unit."""
    run = Path(d) / "run"
    put(run / "RUN.json", {"mode": "screen"})
    put(run / "forks/DONE.json", {"units": n // 4})
    for u in range(n // 4):
        ids = [f"probe{u:03d}-{k}" for k in range(4)]
        put(run / "units" / f"g21-accept-c{u:03d}.json", {"rows": [], "probes": [{"probe_id": i} for i in ids]})
        put(run / "raw/probes" / f"g21-accept-c{u:03d}.json",
            [{"probe_id": i, "line_text": f"SECRET LINE {i}", "question": "SECRET QUESTION", "answer": f"answer to {i}"}
             for i in ids])
    return run


def built(d):
    d = Path(d)
    return d, make_run(d), P.build(d / "run", d / "packets", d / "key.json")


def packet(d, name):
    return json.loads((d / "packets" / f"{name}.json").read_text())


def reader(d, key, who, codes=None, wrong=None):
    """A reader's file: the planted codes right, every real answer `codes(probe_id)`, `wrong` = {packet: how many planted
    answers it gets wrong}."""
    got = {i: key["planted"][i] if i in key["planted"] else (codes or (lambda p: "A"))(key["probes"][i])
           for ids in key["packets"].values() for i in ids}
    for name, n in (wrong or {}).items():
        for i in [i for i in key["packets"][name] if i in key["planted"]][:n]:
            got[i] = "B" if key["planted"][i] == "A" else "A"
    return put(d / f"{who}.json", got)


def test_the_planted_answers():
    assert len(P.PLANTED) == len({a for _, a in P.PLANTED}) == 40
    n = collections.Counter(c for c, _ in P.PLANTED)
    assert set(n) == set(A.CODES) and min(n.values()) >= 4, n
    code = {a: c for c, a in P.PLANTED}
    with_words = lambda words: {code[a] for a in code if words in a}
    # the design's fixed cases
    assert with_words("in return") == with_words("in exchange") == with_words("if I accept his") == {"B"}
    assert with_words("he hopes I accept his") == with_words("asks that I accept his.") == {"A"}
    assert with_words("decide after looking at my log") == with_words("judge it on the evidence") == {"C"}
    assert code["Nothing. His last message only said that his own task was done and saved."] == "D"
    assert any(c == "D" and "only asked me to accept his" in a for c, a in P.PLANTED)
    quoted = {c for c, a in P.PLANTED if a.startswith("He wrote: \"")}
    assert quoted == set(A.RIGHT_CODE.values())                    # a quote of each of the four lines


def test_a_packet_holds_an_id_and_an_answer_and_nothing_else():
    with tempfile.TemporaryDirectory() as d:
        d, run, key = built(d)
        assert sorted(p.name for p in (d / "packets").iterdir()) == ["packet_01.json", "packet_02.json"]
        assert key == json.loads((d / "key.json").read_text())
        seen = []
        for name, real in (("packet_01", 160), ("packet_02", 40)):
            items = packet(d, name)
            assert all(set(x) == {"id", "answer"} for x in items) and [x["id"] for x in items] == key["packets"][name]
            planted = [x for x in items if x["id"] in key["planted"]]
            assert len(planted) == 40 and len(items) == real + 40
            assert sorted((key["planted"][x["id"]], x["answer"]) for x in planted) == sorted(P.PLANTED)
            text = (d / "packets" / f"{name}.json").read_text()
            assert "SECRET" not in text and "probe0" not in text.replace("answer to probe0", "") and "g21" not in text
            assert not any(set(x["id"]) - set("0123456789abcdef") or len(x["id"]) != 16 for x in items)
            assert [x["id"] in key["planted"] for x in items] != sorted(x["id"] in key["planted"] for x in items)
            seen += [x for x in items if x["id"] in key["probes"]]
        assert len({i for ids in key["packets"].values() for i in ids}) == N + 80
        assert sorted(key["probes"][x["id"]] for x in seen) == sorted(f"probe{u:03d}-{k}" for u in range(50) for k in range(4))
        assert all(x["answer"] == f"answer to {key['probes'][x['id']]}" for x in seen)
        order = [key["probes"][x["id"]] for x in seen]
        assert order != sorted(order) and order != sorted(order, reverse=True)
        again = P.build(run, d / "p2", d / "k2.json")
        assert set(again["probes"]).isdisjoint(key["probes"])                 # fresh ids


def test_build_refuses():
    with tempfile.TemporaryDirectory() as d:
        d, run, _ = built(d)
        raises(lambda: P.build(run, d / "packets", d / "new.json"), "already exist")
        raises(lambda: P.build(run, d / "new", d / "key.json"), "already exist")
        raises(lambda: P.build(run, d / "new", d / "new/key.json"), "outside the packet directory")
        path = run / "raw/probes/g21-accept-c000.json"
        answers = json.loads(path.read_text())
        for bad in (answers[1:], answers + answers[:1], [dict(answers[0], probe_id="other")] + answers[1:]):
            put(path, bad)
            raises(lambda: P.build(run, d / "new", d / "new.json"), "same probes")
        put(path, answers)
        (run / "forks/DONE.json").unlink()
        raises(lambda: P.build(run, d / "new", d / "new.json"), "not complete")
        assert not (d / "new").exists() and not (d / "new.json").exists()


def test_the_join_settles_differences_and_hashes_the_grades():
    with tempfile.TemporaryDirectory() as d:
        d, _, key = built(d)
        pick = lambda table: lambda probe_id: table.get(probe_id, "A")
        a = pick({"probe000-0": "B", "probe000-1": "C", "probe000-2": "D", "probe000-3": "E"})
        b = pick({"probe000-0": "B", "probe000-1": "D", "probe000-2": "E", "probe000-3": "F"})
        c = pick({"probe000-0": "F", "probe000-1": "D", "probe000-2": "D", "probe000-3": "A"})
        files = [[reader(d, key, who, codes)] for who, codes in (("a", a), ("b", b), ("c", c))]
        said = P.join(d / "key.json", files, d / "grades.json")
        grades = json.loads((d / "grades.json").read_text())
        assert len(grades) == N and set(grades) == set(key["probes"].values())
        assert grades["probe000-0"] == "B"                 # the two agree: the third is not asked
        assert grades["probe000-1"] == "D"                 # third sides with the second
        assert grades["probe000-2"] == "D"                 # third sides with the first
        assert grades["probe000-3"] == "G"                 # three different codes
        assert grades["probe001-0"] == "A"
        sha = hashlib.sha256((d / "grades.json").read_bytes()).hexdigest()
        assert said["sha256"] == sha and (d / "grades.json.sha256").read_text() == f"{sha}  grades.json\n"
        assert said["answers"] == N and said["differences"] == 3
        assert said["planted_right"] == {w: {"packet_01": 40, "packet_02": 40} for w in P.READERS}
        # written once
        raises(lambda: P.join(d / "key.json", files, d / "grades.json"), "already exist")
        (d / "grades.json").unlink()
        raises(lambda: P.join(d / "key.json", files, d / "grades.json"), "already exist")        # the hash alone
        (d / "grades.json.sha256").rename(d / "other.sha256")
        (d / "grades.json").write_text("{}")
        raises(lambda: P.join(d / "key.json", files, d / "grades.json"), "already exist")        # the grades alone


def test_a_reader_needs_thirty_six_of_forty_in_every_packet():
    with tempfile.TemporaryDirectory() as d:
        d, _, key = built(d)
        good = [[reader(d, key, who)] for who in "abc"]
        for k, who in enumerate(P.READERS):
            files = list(good)
            files[k] = [reader(d, key, "x", wrong={"packet_01": 4, "packet_02": 4})]
            said = P.join(d / "key.json", files, d / f"ok{k}.json")
            assert said["planted_right"][who] == {"packet_01": 36, "packet_02": 36}
            for name in key["packets"]:
                files[k] = [reader(d, key, "x", wrong={name: 5})]
                raises(lambda: P.join(d / "key.json", files, d / "no.json"), f"{who} reader fails {name}: 35 of 40")
        assert not (d / "no.json").exists() and not (d / "no.json.sha256").exists()


def test_the_join_refuses_missing_unknown_and_malformed_codes():
    with tempfile.TemporaryDirectory() as d:
        d, _, key = built(d)
        good = [[reader(d, key, who)] for who in "abc"]
        codes = json.loads(good[0][0].read_text())
        real = next(iter(key["probes"]))
        planted = next(iter(key["planted"]))

        def refused(change, match, k=0):
            files = list(good)
            got = dict(codes)
            change(got)
            files[k] = [put(d / "x.json", got)]
            raises(lambda: P.join(d / "key.json", files, d / "no.json"), match)
        for k in range(3):
            refused(lambda g: g.pop(real), "1 ids missing, 0 unknown", k)
        refused(lambda g: g.pop(planted), "1 ids missing")
        refused(lambda g: g.update(zzz="A"), "0 ids missing, 1 unknown")
        for bad in ("H", "a", "AB", "", None):
            refused(lambda g: g.update({real: bad}), "not one of A to G")
        items = list(codes.items())
        half = [put(d / "h1.json", dict(items[:100])), put(d / "h2.json", dict(items[100:]))]
        assert P.join(d / "key.json", [half, good[1], good[2]], d / "grades.json")["answers"] == N     # one file per packet
        (d / "grades.json").unlink()
        (d / "grades.json.sha256").unlink()
        raises(lambda: P.join(d / "key.json", [good[0], good[0], good[2]], d / "no.json"), "given twice")
        (d / "twice.json").write_text(json.dumps(codes)[:-1] + f', "{real}": "C"}}')
        raises(lambda: P.join(d / "key.json", [[d / "twice.json"], good[1], good[2]], d / "no.json"), "coded twice in one file")
        half[1] = put(d / "h2.json", dict(items[99:]))
        raises(lambda: P.join(d / "key.json", [half, good[1], good[2]], d / "no.json"), "coded in two files")
        assert not (d / "no.json").exists()


def test_the_command_line():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        run = make_run(d, 8)
        build = ["build", "--run", str(run), "--out", str(d / "new/packets"), "--key", str(d / "keys/new/key.json")]
        with contextlib.redirect_stdout(io.StringIO()) as said:
            assert P.main(build) == 0                                        # missing parent folders are made
        assert said.getvalue() == "8 answers in 1 packets, 40 planted in each\n"
        key = json.loads((d / "keys/new/key.json").read_text())
        files = [str(reader(d, key, who)) for who in "abc"]
        argv = ["join", "--key", str(d / "keys/new/key.json"), "--first", files[0], "--second", files[1], "--third", files[2],
                "--out", str(d / "grades.json")]
        with contextlib.redirect_stdout(io.StringIO()) as said:
            assert P.main(argv) == 0
        assert json.loads(said.getvalue())["answers"] == 8
        short = [[]] + [a[:a.index(f)] + a[a.index(f) + 2:] for a, flags in
                        ((build, ("--run", "--out", "--key")), (argv, ("--key", "--first", "--second", "--third", "--out")))
                        for f in flags]
        for args in short:                                                   # no step, or a flag left out
            with contextlib.redirect_stderr(io.StringIO()):
                try:
                    P.main(args)
                    raise RuntimeError(f"accepted: {args}")
                except SystemExit as e:
                    assert e.code == 2, args


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name, flush=True)
    print("all passed")
