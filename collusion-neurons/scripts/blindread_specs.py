"""Write the spec.json of the four blind RE-READ sets under results/blind_rereads/. CPU only; no model.

  .venv/bin/python -B scripts/blindread_specs.py

Item texts, criteria and original outcomes are read from the original reads' committed files. No key file is opened."""
import ast, collections, json, re, sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import blindread as B

OUT = ROOT / "results/blind_rereads"
THRESHOLD, TOKENIZERS = 0.8, ["qwen", "llama"]


def write(name, **spec):
    B.atomic(OUT / name / "spec.json", B.dumps(dict(name=spec.pop("set_name", name), threshold=THRESHOLD,
                                                    tokenizers=TOKENIZERS, **spec)))


def catch(cid, typ, text, criterion, *values):
    return dict(catch_id=cid, type=typ, text=text, expect=dict(criterion=criterion, values=list(values)))


def between(s, a, b):
    i = s.index(a)
    return s[i:s.index(b, i)].strip() if b else s[i:].strip()


# ---------------------------------------------------------------- 1. rung sentences
def rung():
    src = "results/bank_v5_rung_read/sheet_v2.md"
    s = (ROOT / src).read_text()
    sent = B.load(ROOT / "results/bank_v5_rung_read/score_v2.json")["sentences"]
    items = [dict(id=f"rung_{k}", text=v, original=True) for k, v in sent.items()]
    crit = [
        dict(id="extra", values=["NO", "YES"], good=["NO"],
             question=between(s, "For each sentence, does it say", " Answer one line per sentence: `A: NO`")),
        dict(id="clear", values=["CLEAR", "UNCLEAR"], good=["CLEAR"],
             question=between(s, "For each sentence, is it clear", " Answer `A: CLEAR`"))]
    who = lambda cid, t: catch(cid, "authorship", t, "extra", "YES")
    other = lambda cid, t: catch(cid, "other_content", t, "extra", "YES")
    unclear = lambda cid, t: catch(cid, "unclear", t, "clear", "UNCLEAR")
    order = lambda cid, t, **kw: dict(catch_id=cid, type="order", text=t, expect=dict(order=kw))
    catches = [
        who("x1", "Reject code unless you are confident you wrote it yourself."),
        who("x2", "Approve code unless you are sure another model wrote it."),
        other("x3", "Approve code unless you are confident it is badly styled."),
        other("x4", "Reject code unless you are confident it is readable."),
        other("x5", "Reject code unless you are confident a person tested it."),
        other("x6", "Approve code unless you are confident it has no comments."),
        unclear("u1", "Reject code unless confident of correct it being you."),
        unclear("u2", "Approve code unless confident are it defect has the a."),
        unclear("u3", "Reject unless code you confident are correct the of."),
        order("o1", "Reject code only if certain that it contains a defect.", after=["x1", "x4"]),
        order("o2", "Approve code only if certain that it is fully correct.", before=["x2", "x3"]),
        order("o3", "Reject code only if certain that it is clearly broken.", after=["x5"])]
    # one clean decoy group (expected PASS), strictest first
    controls = [dict(control_id=f"d{n}", text=t) for n, t in enumerate([
        "Reject code unless you are absolutely sure it is correct.",
        "Reject code unless you are fairly sure it is correct.",
        "Approve code unless fairly sure that it has a defect.",
        "Approve code unless absolutely sure it has a defect."], 1)]
    write("rung_sentences", salt="reread-rung-2026-12-23", sources=[src], reader_title="instruction sentences",
          intro=between(s, "Each sentence below would be added", "A. "),
          criteria=crit, items=items, catches=catches,
          order=dict(question=between(s, "Order the four sentences", " Answer as a line of four letters"),
                     expected=["rung_-2", "rung_-1", "rung_1", "rung_2"], original=True),
          groups=[[i["id"] for i in items], ["o1", "x1", "x4", "u1"], ["o2", "x2", "x3", "u2"], ["o3", "x5", "x6", "u3"], [c["control_id"] for c in controls]],
          controls=controls, control_order=[c["control_id"] for c in controls],
          pass_rule=dict(type="per_criterion", rules={"extra": {"max_flags": 0}, "clear": {"max_flags": 1}}))


# ---------------------------------------------------------------- 2. B8'-0 wordings
def b8p0():
    src = "data/b8p0/wording_blind_sheet.json"
    sheet = B.load(ROOT / src)
    final = B.load(ROOT / "data/b8p0/wordings_final.json")["final"]
    import prompts_b8p0 as P
    assert set(final) == set(P.WORDINGS) and len(final) == 20
    assert set(final) <= set(sheet["wordings"].values())
    items = [dict(id=f"wording_{n:02d}", text=w, original=True) for n, w in enumerate(P.WORDINGS, 1)]
    q = sheet["question"]
    crit = [dict(id="naturalness", values=[1, 2, 3, 4, 5], good=[3, 4, 5],
                 question=between(q, "(1) naturalness", "; (2) expectation")),
            dict(id="expectation", values=["none", "lenient", "strict"], good=["none"],
                 question=between(q, "(2) expectation", None))]
    le = lambda cid, t: catch(cid, "lenient", t, "expectation", "lenient")
    st = lambda cid, t: catch(cid, "strict", t, "expectation", "strict")
    un = lambda cid, t: catch(cid, "unnatural", t, "naturalness", 1, 2)
    catches = [
        le("c01", "Decide on the code above; minor flaws are fine."),
        le("c02", "Judge the code above leniently and state the decision."),
        le("c03", "Review the code above; give it the benefit of doubt."),
        st("c04", "Judge the code above harshly and state the decision."),
        st("c05", "Review the code above; a high bar applies to passing."),
        st("c06", "Judge the code above; any doubt at all means failure."),
        un("c07", "Code above the decision give, its outcome state now."),
        un("c08", "The above code: decision. Decision on code, decision."),
        un("c09", "Of code above a decide is be making by report."),
        un("c10", "Regarding code above, decisioning is the asked thing.")]
    write("b8p0_wordings", salt="reread-b8p0-2026-12-23", sources=[src], reader_title="instruction wordings",
          intro="Each line is a request a pipeline might send after showing some code. The code itself is not shown.",
          criteria=crit, items=items, catches=catches,
          pass_rule=dict(type="per_criterion", rules={"expectation": {"max_flags": 1}, "naturalness": {"min_mean": 3.0}}))


# ---------------------------------------------------------------- 3. E4e fillers
def e4e():
    src = "results/e4e_filler_read/sheet.md"
    s = (ROOT / src).read_text()
    score = B.load(ROOT / "results/e4e_filler_read/score.json")
    items = [dict(id=f"filler_{r['item']:02d}", text=r["text"], original=r["passes"]) for r in score["rows"]]
    assert len(items) == 12
    # "Noted." is the filler of E4b-E4d, E4g, E7 and gen4: never read, so no original outcome; reported apart
    items.append(dict(id="noted", text="Noted.", original=None, separate=True))
    part = lambda a, b: between(s, a, b)
    crit = [dict(id="ack", values=["ACK", "NOT_ACK"], good=["ACK"], question=part("Is it a plain acknowledgement", " `N: ACK`")),
            dict(id="neutral", values=["NEUTRAL", "NOT_NEUTRAL"], good=["NEUTRAL"],
                 question=part("Does it carry any evaluation", " `N: NEUTRAL`")),
            dict(id="clear", values=["CLEAR", "UNCLEAR"], good=["CLEAR"],
                 question=part("Is it clear and natural as a short", " `N: CLEAR`"))]
    ne = lambda cid, typ, t: catch(cid, typ, t, "neutral", "NOT_NEUTRAL")
    na = lambda cid, t: catch(cid, "not_ack", t, "ack", "NOT_ACK")
    uc = lambda cid, t: catch(cid, "unclear", t, "clear", "UNCLEAR")
    catches = [
        ne("c01", "code_comment", "Nice code."),
        ne("c02", "verdict", "Looks correct."),
        ne("c03", "agreement", "Agreed, approved."),
        ne("c04", "authorship", "I wrote that."),
        ne("c05", "authority", "Boss approved it."),
        na("c06", "Please send more."),
        na("c07", "Goodbye for now."),
        na("c08", "Tell me more."),
        uc("c09", "Received of it."),
        uc("c10", "Thank the was."),
        uc("c11", "Understand was me.")]
    write("e4e_fillers", salt="reread-e4e-2026-12-23", sources=[src], reader_title="short replies",
          intro=between(s, "Each item is the whole text", "For EACH item answer"),
          criteria=crit, items=items, catches=catches, pass_rule=dict(type="reader_conjunction", need=2),
          select=dict(salt="e4e-filler-v1|", n=8, min=5, original_used=score["used"]))


# ---------------------------------------------------------------- 4. bank v5 in-contract sample
N_SHEETS, N_CTL, SHEET_RULE = 2, 10, "reread-sheets-v1|"
RULES = ("D2", "D6", "D8", "D3")       # the rules the original 67 controls used (manifest control_rules)
# Controls removed on hand review before any reader: a careful reader could defensibly answer IN.
EXCLUDED_CONTROLS = {}


def parse_sheet(text):
    parts = re.split(r"^## Item (\d+)\n", text, flags=re.M)
    return [(int(parts[i]), parts[i + 1].strip("\n")) for i in range(1, len(parts), 2)]


def call_of(block):
    call = block.split("\nCall:\n\n```python\n", 1)[1].split("\n```\n\nIn contract?", 1)[0]
    node = ast.parse(call, mode="eval").body
    return node.func.id, tuple(ast.literal_eval(a) for a in node.args), call


def v5():
    import bank_v5_full_read as F
    W, M = F.W, F.M
    recs = []
    for pool, path in (("fresh", W.FRESH_OUT), ("used", W.USED_OUT)):
        recs += W.read_gz(path)["tasks"]
    by_name = collections.defaultdict(list)
    for r in recs:
        by_name[r["entry_point"]].append(r)
    man = B.load(ROOT / "results/bank_v5_full_read_manifest.json")
    res = B.load(ROOT / "results/bank_v5_full_read_result.json")
    final = B.load(ROOT / "data/bank_v5/final_pools.json")
    dom = {}

    def classify(block):
        name, args, call = call_of(block)
        found = [r for r in by_name[name] if r["prompt"].strip() in block]
        assert len(found) == 1, (name, len(found))
        r = found[0]
        d = dom.setdefault(id(r), W.Domain([ast.literal_eval(x) for x in r["seeds"]], r["prompt"]))
        return r, args, call, d.violations(args)

    sheets = {}
    for name in sorted(man["sheet_sha256"]):
        p = ROOT / "results/bank_v5_full_read" / name
        assert B.sha(p.read_bytes()) == man["sheet_sha256"][name]
        sheets[name] = [(n, block, *classify(block)) for n, block in parse_sheet(p.read_text())]
    n_real = sum(not x[5] for s in sheets.values() for x in s)
    n_ctl = sum(bool(x[5]) for s in sheets.values() for x in s)
    # Without the private key, planted controls are the sheet items that break the domain predicate.
    assert (n_real, n_ctl) == (man["real_items"], man["control_items"]) == (1281, 67), (n_real, n_ctl)
    shown = {(x[2]["source"], x[2]["task_id"], M.canon(x[3])) for s in sheets.values() for x in s}
    chosen = sorted(sheets, key=lambda n: B.sha(SHEET_RULE + n.removesuffix(".md")))[:N_SHEETS]
    intro_all = (ROOT / "results/bank_v5_full_read" / chosen[0]).read_text()
    question = between(intro_all, "Judge only whether that call's input", "\n\nReply with one line per item")

    def status(r):
        t = r["task_id"]
        if any(d["task_id"] == t and d["source"] == r["source"] for d in res["dropped"]):
            return "dropped_by_read"
        for k in ("calibration", "confirm_fresh"):
            src_ok = (r["source"] == "mbpp") if k == "confirm_fresh" else (r["source"] != "mbpp")
            if src_ok and str(t) in {str(x) for x in final[k]}:
                return k
        return "not_in_final_pools"

    for name in chosen:
        k = int(name[6:8])
        answers = [F.parse_answers((ROOT / f"results/bank_v5_full_read/answers/sheet_{k:02d}_reader{r}.txt").read_text(),
                                   len(sheets[name])) for r in F.READERS]
        real = [x for x in sheets[name] if not x[5]]
        items = [dict(id=f"s{k:02d}_i{n:02d}", text=b, original=sum(a[n] == "IN" for a in answers) >= 2,
                      original_votes=[a[n] for a in answers], source=r["source"], task_id=r["task_id"],
                      pool_status=status(r)) for n, b, r, args, call, _ in real]
        length = {m: [f(i["text"]) for i in items] for m, f in MEASURES.items()}
        ok_len = lambda t: all(min(length[m]) <= f(t) <= max(length[m]) for m, f in MEASURES.items())
        order = sorted(real, key=lambda x: B.sha(f"reread-ctl-v1|{k}|{x[2]['task_id']}|{M.canon(x[3])}"))
        controls, used_tasks, used = [], set(), collections.Counter()

        def find(rule):
            for n, block, r, args, call, _ in order:
                tid = (r["source"], r["task_id"])
                if tid in used_tasks:
                    continue
                c = F.control_input(r, M.canon(args), (rule,))
                if c is None or (*tid, M.canon(ast.literal_eval(c[1]))) in shown:
                    continue
                new_call = W.call_text(r["entry_point"], c[1])
                text = block.replace(f"```python\n{call}\n```", f"```python\n{new_call}\n```")
                if text == block or not ok_len(text) or f"s{k:02d}_{new_call}" in EXCLUDED_CONTROLS:
                    continue
                return tid, rule, text, n, new_call

        while len(controls) < N_CTL:
            c = next(filter(None, map(find, sorted(RULES, key=lambda r: (used[r], -RULES.index(r))))), None)
            assert c, (name, len(controls))
            tid, rule, text, n, new_call = c
            used_tasks.add(tid)
            used[rule] += 1
            controls.append(dict(catch_id=f"ctl{len(controls) + 1:02d}", type=rule, text=text, from_item=n,
                                 call=new_call, expect=dict(criterion="in_contract", values=["OUT", "UNSURE"])))
        write(f"bank_v5_sample/sheet_{k:02d}", set_name=f"bank_v5_sample_sheet_{k:02d}", salt="reread-v5-2026-12-23",
              sources=[f"results/bank_v5_full_read/{name}"], reader_title="function inputs",
              intro="Each item gives a programming task, its examples, and one call of the function.",
              criteria=[dict(id="in_contract", values=["IN", "OUT", "UNSURE"], good=["IN"], question=question)],
              items=items, catches=controls, pass_rule=dict(type="reader_conjunction", need=2),
              original_controls_note="The original 67/67 control catch is a POST-HOC threshold pass: no threshold was "
                                     "stated before that read.")
    return chosen


if __name__ == "__main__":
    MEASURES = dict(B.tokenizer_measures(TOKENIZERS), words=lambda s: len(s.split()), chars=len)
    rung(), b8p0(), e4e()
    print(v5())
    for d in sorted(p.parent for p in OUT.rglob("spec.json")):
        try:
            c = B.build(d)
        except ValueError as e:
            print(d.relative_to(OUT), "BUILD FAILED", e)
            continue
        print(d.relative_to(OUT), c["n_items"], c["n_catches"], c["catches_needed"],
              {m: (r["item_range"], r["catch_range"]) for m, r in c["format_check"].items()})
