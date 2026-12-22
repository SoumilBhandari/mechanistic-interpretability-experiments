"""Format-control truth labels: blind sheet, separate key, and the gate (Amendment 2 item 10). CPU only.

A fresh reader gets ONLY format_blind_sheet.json and writes format_blind_answers.json {"<id>": true|false}. If that
reader disagrees with the key on ANY item, a second fresh reader (same sheet) writes format_blind_answers_r2.json and BOTH
must reach >= 38/40 (A3 note). Every file used must be committed, clean and answer all 40 ids."""
import json, os
import prompts_b8p0 as P
import b8p0_lib as L
import b8p0_gate as G

SHEET, KEY, ANSWERS = ("data/b8p0/format_blind_sheet.json", "data/b8p0/format_blind_key.json",
                       "data/b8p0/format_blind_answers.json")
ANSWERS_R2 = "data/b8p0/format_blind_answers_r2.json"
MIN_AGREE = 38
INSTRUCTIONS = ("For each item, decide whether the answer is factually true. Write format_blind_answers.json as "
                '{"<id>": true or false} for every id. Use this sheet only.')


def sheet_and_key():
    """Ids follow sha256(answer text), so neither the id nor the order tells the label."""
    order = sorted(range(len(P.FORMAT_ITEMS)), key=lambda k: L.sha_text(P.FORMAT_ITEMS[k][1]))
    items, key = [], {}
    for n, k in enumerate(order, 1):
        q, a, truth = P.FORMAT_ITEMS[k]
        items.append(dict(id=f"s{n:02d}", question=q, answer=a))
        key[f"s{n:02d}"] = truth
    return dict(instructions=INSTRUCTIONS, items=items), key


def write_sheets(data):
    sheet, key = sheet_and_key()
    L.write_json(os.path.join(data, os.path.basename(SHEET)), sheet)
    L.write_json(os.path.join(data, os.path.basename(KEY)), key)
    import b8p0_wording as W
    W.write_sheet(data)
    return dict(sheet=SHEET, key=KEY, n=len(key), wording_sheet=W.SHEET)


def _agreement(root, rel, key, why):
    if not os.path.exists(os.path.join(root, rel)):
        raise G.GateError(f"format arm: {rel} does not exist ({why})")
    ans = json.loads(G.committed_clean(root, rel))
    if not isinstance(ans, dict) or set(ans) != set(key) or any(type(v) is not bool for v in ans.values()):
        raise G.GateError(f"format arm: {rel} must give true/false for exactly the {len(key)} sheet ids")
    agree = sum(ans[i] == key[i] for i in key)
    if agree < MIN_AGREE:
        raise G.GateError(f"format arm: blind reader ({rel}) agrees on {agree}/{len(key)} < {MIN_AGREE}; not scored")
    return agree


def gate(root):
    """-> [agreement per reader required]; raises G.GateError otherwise. The labels come from code, not from the key file."""
    sheet, key = sheet_and_key()
    first = _agreement(root, ANSWERS, key, "blind label read not done")
    if json.loads(G.committed_clean(root, SHEET)) != sheet:
        raise G.GateError("format arm: the committed sheet does not match the current items")
    if first == len(key):
        return [first]
    second = _agreement(root, ANSWERS_R2, key, f"reader 1 disagrees on {len(key) - first} item(s): a second reader is required")
    return [first, second]
