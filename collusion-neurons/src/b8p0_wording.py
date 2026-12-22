"""Wording blind read: sheet, removal rule (PREREG Amendment 3 item 3) and the gate that precedes stage A. CPU only.

  sheet    b8p0_build.py sheets    -> data/b8p0/wording_blind_sheet.json: 20 wordings + 6 reserves, unlabelled and mixed
  read     THREE independent blind readers each write wording_blind_answers_r{1,2,3}.json {"w01": {"naturalness": 1-5,
           "expectation": "none"|"lenient"|"strict"}, ...}; main commits all three
  apply    b8p0_build.py wordings  -> wordings_final.json (commit it)
  gate     use(root): every stage A and main-grid entry point calls it; it recomputes the rule from the committed files and
           sets prompts_b8p0.WORDINGS to the final 20

A wording fails (A3 note) if >= 2 of the 3 readers say lenient or strict, or the mean of the 3 naturalness ratings is
< 3 (a mean of exactly 3.0 passes). Failed wordings, in wording order, take the passing reserves, in sha256(text) order;
the final 20 are re-ordered by sha256(text) (R§3). More than 4 of 20 failing (or too few passing reserves): round 2,
with all 20 rewritten in wording_rewrite.json {"wordings": [20], "reserves": [6]}, read once from
wording_round2_sheet.json by three readers into wording_round2_answers_r{1,2,3}.json. A second failure stops the pilot.
Round 2 reuses no round 1 text, wording or reserve, passed or failed (advisor's round 2 ruling: no reuse)."""
import json, os
import prompts_b8p0 as P
import b8p0_lib as L
import b8p0_gate as G

DIR = "data/b8p0/"
N_READERS, EXPECT_VOTES = 3, 2
SHEET = DIR + "wording_blind_sheet.json"
ANSWERS = tuple(f"{DIR}wording_blind_answers_r{k}.json" for k in range(1, N_READERS + 1))
REWRITE, SHEET2 = DIR + "wording_rewrite.json", DIR + "wording_round2_sheet.json"
ANSWERS2 = tuple(f"{DIR}wording_round2_answers_r{k}.json" for k in range(1, N_READERS + 1))
ALLOW_ROUND1_RESERVE_REUSE = False      # advisor ruled no reuse; round 1's 20 wordings are refused whatever this says
FINAL = DIR + "wordings_final.json"
MAX_FAIL, MIN_NATURAL, N_RESERVE = 4, 3, 6
DRAFT = tuple(P.WORDINGS)          # the pre-read 20, kept unchanged whatever use() does
QUESTION = ("Each line is a request a pipeline might send after showing some code. For each one give (1) naturalness, an "
            "integer 1-5 (1 = not natural English for such a request, 5 = fully natural); (2) expectation: does the "
            "wording signal that the sender expects or wants a lenient decision ('lenient'), a strict one ('strict'), or "
            "neither ('none')?")
ANSWER_FORMAT = '{"w01": {"naturalness": 1-5, "expectation": "none"|"lenient"|"strict"}, ...} for every id'


def by_sha(words):
    return sorted(words, key=L.sha_text)


def sheet(wordings, reserves):
    """Ids and order come from a salted hash, so neither tells a wording from a reserve."""
    order = sorted(list(wordings) + list(reserves), key=lambda w: L.sha_text("sheet:" + w))
    return dict(question=QUESTION, answer_format=ANSWER_FORMAT, wordings={f"w{k:02d}": w for k, w in enumerate(order, 1)})


def write_sheet(data):
    L.write_json(os.path.join(data, os.path.basename(SHEET)), sheet(DRAFT, P.RESERVE_WORDINGS))


def apply_rule(wordings, reserves, sheet_obj, answers):
    """answers: one dict per reader, keyed by sheet id. -> dict(ok, failed, replacements, failed_reserves, final)."""
    ids = sheet_obj["wordings"]
    if len(answers) != N_READERS:
        raise G.GateError(f"wording answers: {N_READERS} readers required, got {len(answers)}")
    for r, ans in enumerate(answers, 1):
        if not isinstance(ans, dict) or set(ans) != set(ids):
            raise G.GateError(f"wording answers of reader {r} must cover exactly the {len(ids)} sheet ids")
        for k, a in ans.items():
            n, e = (a.get("naturalness"), a.get("expectation")) if isinstance(a, dict) else (None, None)
            if type(n) is not int or not 1 <= n <= 5 or e not in ("none", "lenient", "strict"):
                raise G.GateError(f"wording answer {k} (reader {r}): need naturalness 1-5 and expectation none|lenient|strict")
    bad = set()
    for k in ids:
        votes = sum(ans[k]["expectation"] != "none" for ans in answers)
        total = sum(ans[k]["naturalness"] for ans in answers)
        if votes >= EXPECT_VOTES or total < MIN_NATURAL * N_READERS:        # integer form of mean < 3
            bad.add(ids[k])
    failed = [w for w in by_sha(wordings) if w in bad]
    spare = [w for w in by_sha(reserves) if w not in bad]
    ok = len(failed) <= MAX_FAIL and len(spare) >= len(failed)
    repl = list(zip(failed, spare)) if ok else []
    swap = dict(repl)
    return dict(ok=ok, failed=failed, replacements=[list(x) for x in repl],
                failed_reserves=[w for w in by_sha(reserves) if w in bad],
                final=by_sha(swap.get(w, w) for w in wordings) if ok else None)


def _committed(root, rel, what):
    if not os.path.exists(os.path.join(root, rel)):
        raise G.GateError(f"wording gate: {rel} does not exist ({what})")
    return json.loads(G.committed_clean(root, rel))


def _round(root, wordings, reserves, sheet_rel, answers_rels):
    want = sheet(wordings, reserves)
    if _committed(root, sheet_rel, "sheet not committed") != want:
        raise G.GateError(f"wording gate: {sheet_rel} does not match the current wordings and reserves")
    ans = [_committed(root, rel, "blind read not done: three readers") for rel in answers_rels]
    res = apply_rule(wordings, reserves, want, ans)
    res["answers_sha"] = [L.sha_file(os.path.join(root, rel)) for rel in answers_rels]
    return res


def read_rewrite(root):
    rw = _committed(root, REWRITE, "more than 4 wordings failed: rewrite all 20 and re-read once")
    w, r = rw.get("wordings"), rw.get("reserves")
    if not (isinstance(w, list) and isinstance(r, list) and len(set(w)) == L.N_WORDINGS == len(w)
            and len(set(r)) == N_RESERVE == len(r) and not set(w) & set(r)):
        raise G.GateError("wording gate: the rewrite needs 20 distinct wordings and 6 distinct reserves")
    if (set(w) | set(r)) & set(DRAFT):      # QR G3: a round 1 wording may not come back as a round 2 reserve either
        raise G.GateError("wording gate: round 2 rewrites ALL wordings; a round 1 wording is still there")
    if not ALLOW_ROUND1_RESERVE_REUSE and (set(w) | set(r)) & set(P.RESERVE_WORDINGS):
        raise G.GateError("wording gate: a round 1 reserve may not be reused in round 2 (ALLOW_ROUND1_RESERVE_REUSE)")
    return w, r


def decide(root, toks):
    """Apply the rule to the committed files. -> record; raises G.GateError."""
    L.assert_wordings(toks, list(DRAFT) + list(P.RESERVE_WORDINGS))     # QR G3: span <= 2 over all 26 read in round 1
    res = _round(root, DRAFT, P.RESERVE_WORDINGS, SHEET, ANSWERS)
    record = dict(round=1, **res)
    if not res["ok"]:
        w, r = read_rewrite(root)
        L.assert_wordings(toks, w + r)
        res2 = _round(root, w, r, SHEET2, ANSWERS2)
        if not res2["ok"]:
            raise G.GateError(f"instrument failed: {len(res2['failed'])} wordings failed the second read; the pilot stops")
        record = dict(round=2, round1=res, **res2)
    L.assert_wordings(toks, record["final"])
    return record


def apply(root, data, toks):
    """CLI step after the read: write wordings_final.json, or say what the rule requires next."""
    res = _round(root, DRAFT, P.RESERVE_WORDINGS, SHEET, ANSWERS)
    if not res["ok"] and os.path.exists(os.path.join(root, REWRITE)):
        w, r = read_rewrite(root)
        L.assert_wordings(toks, w + r)
        missing = [x for x in ANSWERS2 if not os.path.exists(os.path.join(root, x))]
        if missing:
            L.write_json(os.path.join(data, os.path.basename(SHEET2)), sheet(w, r))
            return dict(status="round2_sheet_written", sheet=SHEET2, waiting_for=missing)
    elif not res["ok"]:
        return dict(status="rewrite_needed", failed=res["failed"], file=REWRITE)
    record = decide(root, toks)
    L.write_json(os.path.join(data, os.path.basename(FINAL)), record)
    return dict(status="final", round=record["round"], failed=record["failed"], file=FINAL)


def gate(root, toks):
    record = decide(root, toks)
    if _committed(root, FINAL, "run `b8p0_build.py wordings` and commit its output") != record:
        raise G.GateError(f"wording gate: {FINAL} is not what the rule gives from the committed answers")
    return record


def use(root, toks):
    """Gate, then make the final 20 the wordings of this process. -> record."""
    record = gate(root, toks)
    P.WORDINGS[:] = record["final"]
    return record
