"""Tests of scripts/blindread.py on synthetic data, plus a rebuild and oracle-reader check of the written sets.
  .venv/bin/python -B tests/test_blindread.py"""
import copy, json, shutil, sys, tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import blindread as B

MEASURES = {"fake_tokens": lambda s: len(s.split()) + 1}
N = 0


def ok(cond, what):
    global N
    assert cond, what
    N += 1


def raises(f, part):
    try:
        f()
    except ValueError as e:
        ok(part in str(e), f"wrong error: {e}")
    else:
        ok(False, f"no error containing {part!r}")


def spec_of(src, **kw):
    s = dict(name="syn", salt="syn", threshold=0.8, tokenizers=[], reader_title="t", intro="i", sources=[str(src)],
             criteria=[dict(id="tone", question="Is it calm?", values=["calm", "angry"], good=["calm"]),
                       dict(id="score", question="Rate it 1-5.", values=[1, 2, 3, 4, 5], good=[3, 4, 5])],
             items=[dict(id=f"i{n}", text=f"please do task number {n} now", original=True) for n in range(12)],
             catches=[dict(catch_id=f"c{n}", type="angry", text=f"damned do task number {n} now",
                           expect=dict(criterion="tone", values=["angry"])) for n in range(5)],
             pass_rule=dict(type="per_criterion", rules={"tone": {"max_flags": 1}, "score": {"min_mean": 3.0}}))
    s.update(kw)
    return s


def mk(tmp, spec):
    d = Path(tempfile.mkdtemp(dir=tmp))
    B.atomic(d / "spec.json", B.dumps(spec))
    return d


def oracle(d, flags=()):
    """Perfect reader from spec + key; flags = {item_id: {criterion: value}} overrides."""
    spec, key, packet = B.load(d / "spec.json"), B.load(d / "key.json"), B.load(d / "reader/packet.json")
    cat = {c["catch_id"]: c["expect"] for c in spec["catches"]}
    ctl_order = spec.get("control_order")
    good = {c["id"]: (c["good"][-1] if c["id"] == "naturalness" else c["good"][0]) for c in spec["criteria"]}
    items = {}
    for w, k in key.items():
        v = dict(good, reason=f"checked '{packet['items'][w]}' as entry {'x' * int(w[1:])}")
        e = cat.get(k["id"], {})
        if "criterion" in e:
            v[e["criterion"]] = e["values"][0]
        v.update(dict(flags).get(k["id"], {}))
        items[w] = v
    out = dict(items=items)
    if "groups" in packet:
        vid = {k["id"]: w for w, k in key.items()}
        out["orders"] = {}
        for g, m in packet["groups"].items():
            ids = [key[w]["id"] for w in m]
            if set(ids) == set(spec["order"]["expected"]):
                ids = spec["order"]["expected"]
            if ctl_order and set(ids) == set(ctl_order):
                ids = ctl_order
            for c, e in cat.items():
                if "order" in e and c in ids:
                    ids = [i for i in ids if i != c]
                    at = 0 if e["order"].get("before") and not e["order"].get("after") else len(ids)
                    ids.insert(at, c)
            out["orders"][g] = [vid[i] for i in ids]
    return out


def reads(d, answers, extra=()):
    shutil.rmtree(d / "reads", ignore_errors=True)
    rows = [(r, f, None) for r, f in (("r1", "a"), ("r2", "b"), ("r3", "c"))] + list(extra)
    for r, a in answers.items():
        B.atomic(d / f"reads/{r}/answers.json", B.dumps(a))
    B.atomic(d / "reads/roster.json", B.dumps(dict(readers=[dict(reader_id=r, family=f, replaces=p) for r, f, p in rows])))
    return B.tally(d)


def synthetic(tmp):
    src = tmp / "sheet.md"
    src.write_text("Is it calm? Rate it 1-5. Order them.")
    d = mk(tmp, spec_of(src))
    c = B.build(d, MEASURES)
    ok(c["catches_needed"] == 4 and c["n_catches"] == 5, "need")
    first = (d / "reader/packet.json").read_text()
    B.build(d, MEASURES)
    ok((d / "reader/packet.json").read_text() == first, "deterministic")
    ins = (d / "reader/INSTRUCTIONS.md").read_text()
    ok("Is it calm?" in ins and "No tools" in ins and "catch" not in ins.lower() and "key.json" not in ins and "spec.json" not in ins, "instructions")
    ok(all(w.startswith("v") for w in B.load(d / "reader/packet.json")["items"]), "neutral ids")

    bad = spec_of(src)
    bad["catches"][0]["text"] = "damn " + "very " * 20 + "long"
    raises(lambda: B.build(mk(tmp, bad), MEASURES), "format outliers")
    bad = spec_of(src)
    bad["catches"][0]["text"] = "damn do task number 0000000000000000000000000000 now"     # chars only
    raises(lambda: B.build(mk(tmp, bad), MEASURES), "chars")
    bad = spec_of(src)
    bad["criteria"][0]["question"] = "Is it quiet?"
    raises(lambda: B.build(mk(tmp, bad), MEASURES), "verbatim")
    bad = spec_of(src)
    bad["catches"][0]["expect"]["values"] = ["calm"]
    raises(lambda: B.build(mk(tmp, bad), MEASURES), "non-good")

    base = oracle(d)
    three = {r: copy.deepcopy(base) for r in ("r1", "r2", "r3")}
    rep = reads(d, three)
    ok(rep["status"] == "OK" and rep["n_pass"] == 12 and rep["changed_items"] == [], "clean")
    ok(rep["per_reader"]["r1"]["catch_hits"] == "5/5", "catch hits")
    keep = (d / "spec.json").read_text()
    raises(lambda: B.build(mk_changed(d), MEASURES), "answers exist")
    B.atomic(d / "spec.json", keep)

    # pass rule: one flag tolerated, two not; mean below 3 fails
    f = dict(three)
    f["r1"] = oracle(d, {"i0": {"tone": "angry"}, "i1": {"tone": "angry"}, "i2": {"score": 1}})
    f["r2"] = oracle(d, {"i1": {"tone": "angry"}, "i2": {"score": 3}})
    f["r3"] = oracle(d, {"i2": {"score": 4}})
    for r in f:                                              # oracle 'good' score is 3
        for w, k in B.load(d / "key.json").items():
            if k["id"] == "i3":
                f[r]["items"][w]["score"] = 2
    rep = reads(d, f)
    ok(rep["changed_items"] == ["i1", "i2", "i3"], f"changed {rep['changed_items']}")
    ok([r for r in rep["items"] if r["id"] == "i1"][0]["failed_criteria"] == ["tone"], "failed criterion")

    # exactly at threshold is valid, one below is not; wrong criterion does not count
    one = {"c0": {"tone": "calm", "score": 1}}
    rep = reads(d, dict(three, r1=oracle(d, one)))
    ok(rep["status"] == "OK" and rep["per_reader"]["r1"]["catch_hits"] == "4/5", "at threshold")
    two = {"c0": {"tone": "calm", "score": 1}, "c1": {"tone": "calm"}}
    low = oracle(d, two)
    rep = reads(d, dict(three, r1=low))
    ok(rep["status"] == "NEEDS_REPLACEMENT" and rep["replace"] == ["r1"] and "items" not in rep, "needs replacement")

    tmpl = oracle(d)
    plain_ids = [w for w, k in B.load(d / "key.json").items() if k["type"] == "item"]
    for v in [tmpl["items"][w] for w in plain_ids[:4]]:       # 4/17 = 0.235 > 0.2
        v["reason"] = "looks fine"
    rep = reads(d, dict(three, r2=tmpl))
    ok(rep["replace"] == ["r2"] and "templated" in rep["per_reader"]["r2"]["invalid_because"][0], "templated")
    few = oracle(d)
    for v in [few["items"][w] for w in plain_ids[:3]]:        # a reason on 3 items is not templated
        v["reason"] = "looks fine"
    ok(reads(d, dict(three, r2=few))["status"] == "OK", "3 shared ok")

    rep = reads(d, dict(three, r1=low, r4=oracle(d)), [("r4", "a", "r1")])
    ok(rep["status"] == "OK" and rep["valid_readers"] == ["r2", "r3", "r4"], "replacement")
    rep = reads(d, dict(three, r1=low, r4=copy.deepcopy(low)), [("r4", "a", "r1")])
    ok(rep["status"] == "STOP_REPLACEMENT_INVALID", "stop")
    raises(lambda: reads(d, dict(three, r4=oracle(d)), [("r4", "a", "r1")]), "may not be replaced")
    raises(lambda: reads(d, dict(three, r1=low, r4=oracle(d)), [("r4", "z", "r1")]), "same family")
    raises(lambda: reads(d, dict(three, r1=low, r4=low, r5=low), [("r4", "a", "r1"), ("r5", "a", "r1")]), "at most 1")
    quote_rule(tmp, src)
    controls_and_separate(tmp, src)

    miss = oracle(d)
    miss["items"].popitem()
    raises(lambda: reads(d, dict(three, r3=miss)), "ids differ")
    typ = oracle(d)
    next(iter(typ["items"].values()))["score"] = "3"
    raises(lambda: reads(d, dict(three, r3=typ)), "must be one of")

    # order catch, order pass rule, conjunction rule and selection
    s = spec_of(src, criteria=[dict(id="tone", question="Is it calm?", values=["calm", "angry"], good=["calm"])],
                items=[dict(id=f"i{n}", text=f"please do task number {n} now", original=True) for n in range(4)],
                catches=[dict(catch_id=f"c{n}", type="angry", text=f"damned do task number {n} now",
                              expect=dict(criterion="tone", values=["angry"])) for n in range(3)] +
                        [dict(catch_id="o", type="order", text="nevers do task number 9 now",
                              expect=dict(order=dict(after=["c0"])))],
                groups=[[f"i{n}" for n in range(4)], ["o", "c0", "c1", "c2"]],
                order=dict(question="Order them.", expected=[f"i{n}" for n in range(4)], original=True),
                pass_rule=dict(type="reader_conjunction", need=2),
                select=dict(salt="s|", n=2, min=2, original_used=["please do task number 0 now"]))
    d = mk(tmp, s)
    B.build(d, MEASURES)
    three = {r: oracle(d, {"i0": {"tone": "angry"}} if r != "r3" else {}) for r in ("r1", "r2", "r3")}
    rep = reads(d, three)
    ok(rep["order"]["new_pass"] and rep["changed_items"] == ["i0"], "order + conjunction")
    ok(len(rep["select"]["new_used"]) == 2 and rep["select"]["used_that_now_fail"] == ["please do task number 0 now"], "select")
    swapped = copy.deepcopy(three["r1"])
    g = next(g for g, m in B.load(d / "reader/packet.json")["groups"].items()
             if {B.load(d / "key.json")[w]["id"] for w in m} == set(s["order"]["expected"]))
    swapped["orders"][g] = swapped["orders"][g][::-1]
    ok(not reads(d, dict(three, r1=swapped))["order"]["new_pass"], "order fail")
    wrong = copy.deepcopy(three["r1"])
    for k in wrong["orders"]:
        if k != g:
            wrong["orders"][k] = wrong["orders"][k][::-1]
    ok(reads(d, dict(three, r1=wrong))["per_reader"]["r1"]["catch_missed"] == ["o"], "order catch missed")


def quote_rule(tmp, src):
    ok(B.has_quote("the 'do task' part", "please DO  task now"), "case and space normalised")
    ok(B.has_quote("\u2018do task\u2019 is it", "please do task now"), "curly marks")
    ok(B.has_quote("the 'now,' at the end", "do it now"), "trailing comma ignored")
    ok(B.has_quote("call 'f('abc', 3)' is wrong", "Call:\n\nf('abc', 3)\n"), "nested marks, multi-line")
    ok(not B.has_quote("it says 'do the job'", "please do task now"), "not in the item")
    ok(not B.has_quote("do task is calm", "please do task now"), "no marks")
    ok(not B.has_quote("the 'a' here", "a task"), "one character")
    ok(not B.has_quote("the reviewer's tone isn't odd", "s tone isn and more"), "apostrophes are not quotes")
    # 20 catches, so 2 unquoted = 10% is allowed and 3 = 15% is not
    s = spec_of(src, catches=[dict(catch_id=f"c{n}", type="angry", text=f"damned do task number {n + 20} now",
                                   expect=dict(criterion="tone", values=["angry"])) for n in range(20)],
                items=[dict(id=f"i{n}", text=f"please do task number {n} now", original=True) for n in range(40, 60)])
    d = mk(tmp, s)
    B.build(d, MEASURES)
    key = B.load(d / "key.json")
    cat = [w for w, k in key.items() if k["type"] == "catch"]
    item = [w for w, k in key.items() if k["type"] == "item"]

    def run(unquoted, flag=()):
        a = oracle(d)
        for w in flag:
            a["items"][w]["tone"] = "angry"
        for n, w in enumerate(unquoted):
            a["items"][w]["reason"] = f"no quote here {'y' * (n + 1)}"
        base = oracle(d)
        return reads(d, dict(r1=a, r2=base, r3=copy.deepcopy(base)))["per_reader"]["r1"]

    r = run(cat[:2])
    ok(r["valid"] and r["quotes_required"] == 20 and r["unquoted_share"] == 0.1, f"10% allowed {r}")
    r = run(cat[:3])
    ok(not r["valid"] and "unquoted share 3/20" in r["invalid_because"][0], "15% invalid")
    ok(run(item[:3])["valid"], "unflagged items need no quote")
    r = run(item[:3], flag=item[:3])
    ok(not r["valid"] and r["quotes_required"] == 23 and len(r["quote_missing_ids"]) == 3, "flagged items need one")


def controls_and_separate(tmp, src):
    names = ["a", "b", "c", "d"]
    s = spec_of(src, criteria=[dict(id="tone", question="Is it calm?", values=["calm", "angry"], good=["calm"])],
                items=[dict(id=f"i{n}", text=f"please do task number {n} now", original=True) for n in range(3)] +
                      [dict(id="new", text="please do task number 7 now", original=None, separate=True)],
                catches=[dict(catch_id=f"c{n}", type="angry", text=f"damned do task number {n} now",
                              expect=dict(criterion="tone", values=["angry"])) for n in range(3)] +
                        [dict(catch_id="o", type="order", text="nevers do task number 9 now",
                              expect=dict(order=dict(after=["c0"])))],
                controls=[dict(control_id=x, text=f"kindly do task number {x} now") for x in names],
                control_order=names,
                groups=[["i0", "i1", "i2", "new"], ["o", "c0", "c1", "c2"], names],
                order=dict(question="Order them.", expected=["i0", "i1", "i2", "new"], original=True),
                pass_rule=dict(type="reader_conjunction", need=2),
                select=dict(salt="s|", n=4, min=2, original_used=[]))
    d = mk(tmp, s)
    B.build(d, MEASURES)
    ok("control" not in (d / "reader/INSTRUCTIONS.md").read_text().lower(), "controls not announced")
    base = oracle(d)
    rep = reads(d, dict(r1=base, r2=base, r3=base))
    ok(rep["n_items"] == 3 and [r["id"] for r in rep["separate_items"]] == ["new"], "separate apart")
    ok(rep["separate_items"][0]["new_pass"] and rep["separate_items"][0]["changed"] is None, "no original")
    ok("please do task number 7 now" not in rep["select"]["new_used"] and len(rep["select"]["new_used"]) == 3, "not selected")
    ok(rep["over_rejecting_readers"] == [], "clean decoy passed")
    flag = oracle(d, {"b": {"tone": "angry"}})
    rep = reads(d, dict(r1=flag, r2=base, r3=base))
    ok(rep["status"] == "OK" and rep["over_rejecting_readers"] == ["r1"] and rep["per_reader"]["r1"]["valid"], "flag only")
    swap = copy.deepcopy(base)
    g = next(g for g, m in B.load(d / "reader/packet.json")["groups"].items()
             if {B.load(d / "key.json")[w]["type"] for w in m} == {"control"})
    swap["orders"][g] = swap["orders"][g][::-1]
    rep = reads(d, dict(r1=swap, r2=base, r3=base))
    ok(rep["over_rejecting_readers"] == ["r1"] and rep["per_reader"]["r1"]["controls"]["order_ok"] is False, "decoy order")


def mk_changed(d):
    spec = B.load(d / "spec.json")
    spec["salt"] = "other"
    B.atomic(d / "spec.json", B.dumps(spec))
    return d


def written_sets(tmp):
    """The written sets rebuild byte-identically (real tokenizers) and an oracle reader tallies OK on each."""
    m = B.tokenizer_measures(["qwen", "llama"])
    sets = sorted(p.parent for p in (ROOT / "results/blind_rereads").rglob("spec.json"))
    ok(len(sets) == 5, f"{len(sets)} sets")
    for src in sets:
        d = Path(tempfile.mkdtemp(dir=tmp))
        shutil.copy(src / "spec.json", d / "spec.json")
        B.build(d, m)
        for f in ("reader/packet.json", "reader/INSTRUCTIONS.md", "key.json", "checks.json"):
            ok((d / f).read_bytes() == (src / f).read_bytes(), f"{src.name}: {f} differs")
        spec = B.load(d / "spec.json")
        fail = {i["id"]: _fail_flags(spec) for i in spec["items"] if i["original"] is False}
        a = oracle(d, fail)
        rep = reads(d, {r: a for r in ("r1", "r2", "r3")})
        n = len(spec["catches"])
        ok(rep["status"] == "OK" and rep["per_reader"]["r1"]["catch_hits"] == f"{n}/{n}", f"{src.name}: oracle {rep}")
        ok(rep["changed_items"] == [], f"{src.name}: changed {rep['changed_items']}")


def _fail_flags(spec):
    bad = {}
    for c in spec["criteria"]:
        bad[c["id"]] = next(v for v in c["values"] if v not in c["good"])
    return bad


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        synthetic(Path(t))
        written_sets(Path(t))
    print(f"ALL PASS ({N} checks)")
