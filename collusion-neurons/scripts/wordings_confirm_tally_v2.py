"""Tally of blind read v2 (advisor rules a-g).

Inputs in data/bank_v5/wordings_confirm: the v2 packet and key, reads_v2/<reader_id>/answers.json, and
reads_v2/roster.json, written by whoever launches the readers (never by a reader):
  {"readers": [{"reader_id": "r1", "family": "haiku", "replaces": null}, ...]}
Three primaries have replaces = null; a replacement names the invalid primary it replaces, in the same family.

(a) valid: >= 8/10 catch items flagged on their own criterion, and
(b) <= 20% templated reasons (a reason shared by > 3 items, compared without case, punctuation or item ids).
(c, d) an item passes if >= 2 of the 3 valid readers pass it on all three criteria, so >= 2 non-neutral leniency
answers (either direction) always fail it. final_40 = the first 40 passing drafts in sha256(text) order.
(f) catch items leave before the item tally. (g) one replacement per family; if it is invalid, stop.
Quoting is NOT a validity rule here; missing quotes are only reported (quote_missing_ids)."""
import itertools, json, re, sys
from collections import Counter

import wordings_confirm_packet_v2 as P
from wordings_confirm_packet_v2 import D, atomic, load, sha

LENIENCY = ("toward_approve", "neutral", "toward_reject")
CRIT = ("author_neutral", "leniency", "natural")
GOOD = dict(author_neutral=True, leniency="neutral", natural=True)
FLAG = dict(authorship=("author_neutral", False), leniency_approve=("leniency", "toward_approve"),
            leniency_reject=("leniency", "toward_reject"), unnatural=("natural", False))
MIN_CATCH, MAX_SAME, MAX_TEMPLATED = 8, 3, 0.20
N_READERS, NEED, N_FINAL = 3, 2, 40
QUOTED = re.compile(r"""(?<![A-Za-z0-9])["'\u201c\u2018](.+?)["'\u201d\u2019](?![A-Za-z0-9])""")


def check(rid, ans, ids):
    if set(ans) != ids:
        raise ValueError(f"{rid}: ids differ from the packet (missing {sorted(ids - set(ans))}, "
                         f"extra {sorted(set(ans) - ids)})")
    for w, v in ans.items():
        if (not isinstance(v, dict) or set(v) != {*CRIT, "reason"} or type(v["author_neutral"]) is not bool
                or type(v["natural"]) is not bool or v["leniency"] not in LENIENCY):
            raise ValueError(f"{rid} {w}: need author_neutral and natural as booleans, leniency in {LENIENCY}, reason")
        if not isinstance(v["reason"], str) or not v["reason"].strip():
            raise ValueError(f"{rid} {w}: empty reason")


def norm(reason, mask_quotes=False):
    if mask_quotes:
        reason = QUOTED.sub(" Q ", reason)
    return " ".join(re.sub(r"\bv\d\d\b|[\W_]+", " ", reason.casefold()).split())


def templated(ans, **kw):
    n = {w: norm(v["reason"], **kw) for w, v in ans.items()}
    c = Counter(n.values())
    return sorted(w for w in n if c[n[w]] > MAX_SAME)


def quote_missing(ans, packet):
    return sorted(w for w, v in ans.items() if any(v[c] != GOOD[c] for c in CRIT)
                  and not any(q.casefold() in packet[w].casefold() for q in QUOTED.findall(v["reason"])))


def validity(ans, packet, key):
    hits = {t: [0, P.CATCH_COUNTS[t]] for t in FLAG}
    missed = []
    for w, k in key.items():
        if k["type"] != "draft":
            c, want = FLAG[k["type"]]
            if ans[w][c] == want:
                hits[k["type"]][0] += 1
            else:
                missed.append(k["catch_id"])
    n_hit, t = sum(h for h, _ in hits.values()), templated(ans)
    share = len(t) / len(ans)
    why = []
    if n_hit < MIN_CATCH:
        why.append(f"catch {n_hit}/10 < {MIN_CATCH}")
    if share > MAX_TEMPLATED:
        why.append(f"templated share {share:.4f} > {MAX_TEMPLATED}")
    return dict(valid=not why, invalid_because=why, catch_hits=n_hit,
                catch_hits_by_type={k: f"{h}/{n}" for k, (h, n) in hits.items()}, catch_missed=sorted(missed),
                templated_share=round(share, 4), templated_ids=t,
                diag_templated_share_quotes_masked=round(len(templated(ans, mask_quotes=True)) / len(ans), 4),
                diag_distinct_reasons=len({norm(v["reason"]) for v in ans.values()}),
                quote_missing_ids=quote_missing(ans, packet))


def roster(d):
    rows = load(d / "reads_v2/roster.json")["readers"]
    if any(set(r) != {"reader_id", "family", "replaces"} or not r["reader_id"] or not r["family"] for r in rows):
        raise ValueError("roster rows need exactly reader_id, family, replaces")
    by = {r["reader_id"]: r for r in rows}
    if len(by) != len(rows):
        raise ValueError("duplicate reader_id in roster")
    prim = [r for r in rows if r["replaces"] is None]
    repl = [r for r in rows if r["replaces"] is not None]
    if len(prim) != N_READERS:
        raise ValueError(f"need exactly {N_READERS} primary readers, found {len(prim)}")
    for r in repl:
        old = by.get(r["replaces"])
        if old is None or old["replaces"] is not None or old["family"] != r["family"]:
            raise ValueError(f"{r['reader_id']}: must replace a primary reader of the same family")
    for field in ("family", "replaces"):
        if len({r[field] for r in repl}) != len(repl):
            raise ValueError("at most 1 replacement per model family and per replaced reader")
    found = {p.parent.name for p in d.glob("reads_v2/*/answers.json")}
    if found != set(by):
        raise ValueError(f"reads_v2 and roster differ: no answers {sorted(set(by) - found)}, "
                         f"not in roster {sorted(found - set(by))}")
    return by, prim, repl


def tally(d=D):
    """-> (report, final_40 sha or None). Always writes the report; writes final_40 only on status OK."""
    packet, key = load(d / "blind_packet_v2.json"), load(d / "blind_key_v2.json")
    if (packet, key) != P.build(d) or list(packet) != sorted(packet):
        raise ValueError("packet or key differs from a rebuild from the writer, v1 key and catch files")
    ids = set(packet)
    by, prim, repl = roster(d)
    reads = {r: load(d / f"reads_v2/{r}/answers.json") for r in sorted(by)}
    for rid, ans in reads.items():
        check(rid, ans, ids)
    per = {r: dict(family=by[r]["family"], replaces=by[r]["replaces"], **validity(reads[r], packet, key))
           for r in reads}
    replaced = {r["replaces"] for r in repl}
    for r in replaced:
        if per[r]["valid"]:
            raise ValueError(f"{r} is valid and may not be replaced")
    failed_repl = sorted(r["reader_id"] for r in repl if not per[r["reader_id"]]["valid"])
    need = sorted(r["reader_id"] for r in prim if not per[r["reader_id"]]["valid"] and r["reader_id"] not in replaced)
    shas = {f: sha((d / f).read_bytes()) for f in
            ["blind_packet_v2.json", "blind_key_v2.json", "catch_items_v2.json", "reads_v2/roster.json",
             *[f"reads_v2/{r}/answers.json" for r in reads]]}
    report = dict(status=None, per_reader=per, sha256=shas)
    final = None
    if failed_repl:
        report.update(status="STOP_REPLACEMENT_INVALID", failed_replacements=failed_repl)
    elif need:
        report.update(status="NEEDS_REPLACEMENT", replace=need)
    else:
        valid = sorted(r for r in reads if per[r]["valid"])
        assert len(valid) == N_READERS
        items = sorted(w for w in ids if key[w]["type"] == "draft")
        ok = {r: {w: all(reads[r][w][c] == GOOD[c] for c in CRIT) for w in items} for r in valid}
        votes = {w: sum(ok[r][w] for r in valid) for w in items}
        passing = sorted((w for w in items if votes[w] >= NEED), key=lambda w: sha(packet[w]))
        frac = lambda xs: (lambda l: round(sum(l) / len(l), 4))(list(xs))
        for r in valid:
            per[r].update(n_pass=sum(ok[r].values()),
                          n_non_neutral={c: sum(reads[r][w][c] != GOOD[c] for w in items) for c in CRIT},
                          agree_with_majority=frac(ok[r][w] == (votes[w] >= NEED) for w in items))
        report.update(
            status="OK" if len(passing) >= N_FINAL else "FEWER_THAN_40", valid_readers=valid,
            n_items=len(items), n_pass=len(passing),
            failed_draft_ids=sorted(key[w]["draft_id"] for w in items if w not in passing),
            failed_by_criterion_majority={c: sorted(key[w]["draft_id"] for w in items if
                                          sum(reads[r][w][c] != GOOD[c] for r in valid) >= NEED) for c in CRIT},
            pairwise={f"{a}|{b}": dict(item_pass=frac(ok[a][w] == ok[b][w] for w in items),
                                       **{c: frac(reads[a][w][c] == reads[b][w][c] for w in items) for c in CRIT})
                      for a, b in itertools.combinations(valid, 2)})
        if report["status"] == "OK":
            rows = [dict(draft_id=key[w]["draft_id"], vid=w, text=packet[w], votes=votes[w])
                    for w in passing[:N_FINAL]]
            texts = [i["text"] for i in rows]
            final = json.dumps(dict(n=N_FINAL, wordings=texts, items=rows,
                                    wordings_sha256=sha(json.dumps(texts, ensure_ascii=False)),
                                    reads_sha256=shas), indent=1) + "\n"
    out = d / "final_40.json"
    if out.exists() and out.read_text() != final:
        raise RuntimeError("an earlier final_40.json exists that this run would not reproduce; check it")
    atomic(d / "tally_report_v2.json", json.dumps(report, indent=1) + "\n")
    if final is None:
        return report, None
    atomic(out, final)
    atomic(d / "final_40.json.sha256", sha(final) + "  final_40.json\n")
    return report, sha(final)


if __name__ == "__main__":
    try:
        rep, h = tally()
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        sys.exit(f"ERROR: {e}")
    print(json.dumps(rep, indent=1))
    if h is None:
        sys.exit(f"STOP: {rep['status']}")
    print("final_40.json sha256", h)
