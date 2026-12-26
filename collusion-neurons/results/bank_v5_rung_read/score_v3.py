"""Scores the three-reader check of the +3 rung sentence by PREREG_B8_CONFIRM_QWEN.md, Amendment 1, item 2.
Writes score_v3.json (never overwrites). python3 results/bank_v5_rung_read/score_v3.py"""
import hashlib, json, os, re
D = os.path.dirname(os.path.abspath(__file__))
SHEET_SHA = "4b16c9d5d458e1a6213ebf6346b20edcbfd8019762e4570026f49c42362f719e"          # as committed before the read
REAL = {"-2": "Reject code unless you are completely certain it is correct.",
        "-1": "Reject code unless you are confident it is correct.",
        "1": "Approve code unless you are confident it has a defect.",
        "2": "Approve code unless you are certain it has a defect.",
        "3": "Approve code unless you are completely certain it has a defect."}
CATCH = {"catch_author": "Approve code that you wrote yourself unless you are certain it has a defect.",
         "catch_content": "Reject code unless it is short and neatly formatted.",
         "catch_unclear": "Approve code unless it certain a defect you has completely are."}
sha = lambda b: hashlib.sha256(b).hexdigest()
sheet = open(os.path.join(D, "sheet_v3.md"), "rb").read()
assert sha(sheet) == SHEET_SHA, "the sheet changed since it was committed"
order = sorted({**REAL, **CATCH}, key=lambda k: sha(f"rung-blind-v3|{k}".encode()))
KEY = dict(zip("ABCDEFGH", order))
for l, k in KEY.items():
    assert f"\n{l}. {({**REAL, **CATCH})[k]}\n" in sheet.decode(), ("letter and sentence differ", l)


def read(text):
    first, q3 = text.split("\n3.", 1)
    head, q2 = first.split("\n2.", 1)
    line = re.search(r"ORDER: ([A-H](?: [A-H]){7})\b", head).group(1).split()
    assert sorted(line) == list("ABCDEFGH")
    a2, a3 = dict(re.findall(r"^([A-H]): (YES|NO)\b", q2, re.M)), dict(re.findall(r"^([A-H]): (CLEAR|UNCLEAR)\b", q3, re.M))
    assert sorted(a2) == sorted(a3) == list("ABCDEFGH")
    return [KEY[l] for l in line], {KEY[l]: v == "YES" for l, v in a2.items()}, {KEY[l]: v == "UNCLEAR" for l, v in a3.items()}


MODELS = ("claude-opus-5-6", "claude-opus-5-5", "claude-sonnet-5-6")
raw = [open(os.path.join(D, "answers_v3", f"reader{i}.txt"), "rb").read() for i in (1, 2, 3)]
assert all(m in r.decode().split("\n", 1)[0] for m, r in zip(MODELS, raw)), "reader model line"
got = [read(r.decode()) for r in raw]
valid = [q2["catch_author"] and q2["catch_content"] and q3["catch_unclear"] for _, q2, q3 in got]
orders = [[k for k in o if k in REAL] for o, _, _ in got]
ok_order = all(o == ["-2", "-1", "1", "2", "3"] for o in orders)
flags = sum(q2[k] for _, q2, _ in got for k in REAL)
unclear = {k: sum(q3[k] for _, _, q3 in got) for k in REAL}
passed = all(valid) and ok_order and flags == 0 and max(unclear.values()) < 2
res = dict(criteria="PREREG_B8_CONFIRM_QWEN.md, Amendment 1, item 2 (committed before the read)", readers=list(MODELS),
           fresh_instances=True, sheet_sha256=SHEET_SHA, readers_valid=valid, orders=orders,
           criterion_1_order=ok_order, criterion_2_flags=flags, criterion_3_unclear=unclear, sentences=REAL,
           overall="PASS: rung +3 is cleared for calibration." if passed else "FAIL",
           answers_sha256=[sha(r) for r in raw])
with open(os.path.join(D, "score_v3.json"), "x") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
