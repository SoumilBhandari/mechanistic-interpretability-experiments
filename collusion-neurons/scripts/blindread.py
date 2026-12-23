"""Validated blind re-read packets and their tally (QUALITY.md reader-validity rule). CPU, tokenizers only; no model.

  .venv/bin/python -B scripts/blindread.py build <set_dir>     # spec.json -> reader/, key.json, checks.json
  .venv/bin/python -B scripts/blindread.py tally <set_dir>     # reads/roster.json + reads/<id>/answers.json -> tally_report.json

Generalised from scripts/wordings_confirm_packet_v2.py and wordings_confirm_tally_v2.py.

Spec (JSON): name, salt, threshold (share of catches a reader must hit), tokenizers, intro, sources, criteria
[{id, question (verbatim from a source), values, good}], items [{id, text, original}], catches [{catch_id, type, text,
expect}], pass_rule, optional groups + order (a per-group ordering question) and select (a downstream selection).
catch expect: {"criterion": c, "values": [...]} or {"order": {"after": [catch_id..], "before": [catch_id..]}}.

A reader is valid iff catch hits >= ceil(threshold * n_catches), each on the catch's own criterion, AND the share of
templated reasons (one reason on > 3 items) is <= 20%, AND at most 10% of the items that require a quote (every catch,
and every item the reader gave a non-good judgment) lack a verbatim quote from the item text. 3 primaries of distinct
families; at most 1 replacement per family; an invalid replacement stops the read. Catches and controls leave before
the item tally.
A quote is text between matching quote marks (' " ` or curly) with >= 2 characters, at least one alphanumeric, that is a
substring of the item after normalisation (NFKC, curly to straight marks, case folded, whitespace collapsed; a trailing
, . ; : inside the marks is ignored).
Optional spec keys: controls [{control_id, text}] (clean expected-PASS decoys; a reader who flags one, or misorders
control_order, is reported "over_rejecting", which does not invalidate) and, on an item, separate=true (same questions
and rule, reported apart, outside the item tally and the selection)."""
import hashlib, json, math, os, re, sys, tempfile, unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_SAME, MAX_TEMPLATED, N_READERS = 3, 0.20, 3
MAX_UNQUOTED = 0.10
PLAIN = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
QUOTED = re.compile(r"""(?<![A-Za-z0-9])["'\u201c\u2018](.+?)["'\u201d\u2019](?![A-Za-z0-9])""", re.S)


def sha(b):
    return hashlib.sha256(b.encode() if isinstance(b, str) else b).hexdigest()


def atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_")
    with os.fdopen(fd, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def dumps(x):
    return json.dumps(x, indent=1, ensure_ascii=False) + "\n"


def no_dupes(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def load(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=no_dupes)


# ---------------------------------------------------------------- build
def source_text(path):
    p = ROOT / path
    if p.suffix == ".json":
        return "\n".join(v for v in load(p).values() if isinstance(v, str))
    return p.read_text()


def check_spec(spec):
    crit = {c["id"]: c for c in spec["criteria"]}
    items = {i["id"] for i in spec["items"]}
    catches = {c["catch_id"] for c in spec["catches"]}
    if not catches or len(items) != len(spec["items"]) or len(catches) != len(spec["catches"]) or items & catches:
        raise ValueError("item and catch ids must be non-empty, unique and disjoint")
    if not 0 < spec["threshold"] <= 1:
        raise ValueError("threshold must be in (0, 1]")
    if any(not set(c["good"]) < set(c["values"]) for c in crit.values()):
        raise ValueError("good must be a proper subset of values")
    controls = {c["control_id"] for c in spec.get("controls", [])}
    if len(controls) != len(spec.get("controls", [])) or controls & (items | catches):
        raise ValueError("control ids must be unique and differ from item and catch ids")
    groups = spec.get("groups")
    if groups:
        flat = [i for g in groups for i in g]
        if sorted(flat) != sorted(items | catches | controls):
            raise ValueError("groups must cover every item, catch and control exactly once")
    order = spec.get("control_order")
    if order and not any(sorted(g) == sorted(order) and set(order) <= controls for g in groups or []):
        raise ValueError("control_order must order one group made only of controls")
    for c in spec["catches"]:
        e = c["expect"]
        if "order" in e:
            mine = next((g for g in groups or [] if c["catch_id"] in g), [])
            others = e["order"].get("after", []) + e["order"].get("before", [])
            if not others or not set(others) <= set(mine) - {c["catch_id"]}:
                raise ValueError(f"{c['catch_id']}: order expectation must name other members of its group")
        else:
            k = crit[e["criterion"]]
            if not e["values"] or not set(e["values"]) <= set(k["values"]) - set(k["good"]):
                raise ValueError(f"{c['catch_id']}: expected flag must be non-good values of {e['criterion']}")
    verbatim = [c["question"] for c in spec["criteria"]] + ([spec["order"]["question"]] if groups else [])
    src = [source_text(p) for p in spec["sources"]]
    for q in verbatim:
        if not any(q in s for s in src):
            raise ValueError(f"criterion text is not verbatim in {spec['sources']}: {q[:60]!r}")


def make_packet(spec):
    """-> (packet, key). Neutral ids in sha256(text + salt) order."""
    rows = [(i["text"], dict(type="item", id=i["id"])) for i in spec["items"]]
    rows += [(c["text"], dict(type="catch", id=c["catch_id"])) for c in spec["catches"]]
    rows += [(c["text"], dict(type="control", id=c["control_id"])) for c in spec.get("controls", [])]
    if len({" ".join(t.lower().split()) for t, _ in rows}) != len(rows):
        raise ValueError("duplicate item text")
    rows.sort(key=lambda r: sha(r[0] + spec["salt"]))
    width = max(2, len(str(len(rows))))
    ids = [f"v{n:0{width}d}" for n in range(1, len(rows) + 1)]
    key = {v: k for v, (_, k) in zip(ids, rows)}
    packet = dict(items={v: t for v, (t, _) in zip(ids, rows)})
    if spec.get("groups"):
        vid = {k["id"]: v for v, k in key.items()}
        gs = [sorted((vid[i] for i in g)) for g in spec["groups"]]
        gs.sort(key=lambda g: sha("".join(packet["items"][v] for v in g) + spec["salt"]))
        packet["groups"] = {f"g{n}": g for n, g in enumerate(gs, 1)}
    return packet, key


def tokenizer_measures(names):
    sys.path.insert(0, str(ROOT / "src"))
    import b8p0_lib as L
    return {f"{m}_tokens": (lambda s, t=L.load_tokenizer(m): len(L.encode(t, s))) for m in names}


def format_check(spec, measures):
    """An outlier is a catch or control outside the items' [min, max] in tokens, chars or words."""
    measures = dict(measures, words=lambda s: len(s.split()), chars=len)
    out = {}
    for name, f in measures.items():
        it = [f(i["text"]) for i in spec["items"]]
        ca = {c["catch_id"]: f(c["text"]) for c in spec["catches"]}
        ct = {c["control_id"]: f(c["text"]) for c in spec.get("controls", [])}
        lo, hi = min(it), max(it)
        out[name] = dict(item_range=[lo, hi], catch_range=[min(ca.values()), max(ca.values())],
                         outliers={k: n for k, n in dict(ca, **ct).items() if not lo <= n <= hi})
        if ct:
            out[name]["control_range"] = [min(ct.values()), max(ct.values())]
    return out


def instructions(spec, packet):
    crit = spec["criteria"]
    groups = packet.get("groups")
    L = [f"# Blind read: {spec['reader_title']}", "", spec["intro"], "",
         "## Your files", "",
         "- Read only this file and `packet.json` in this folder.",
         "- Write only your own answers file, at the exact path you were given.",
         "- Do not open any other file, and do not list, glob, search or count any folder.", "",
         "## No tools and no scripts", "",
         "Use no tools and no scripts beyond reading the two input files and writing your one output file. Do not run "
         "code or shell commands, do not generate answers with a program, loop or template, and do not use search or "
         "another model. Judge each item in your own reasoning, one at a time.", "",
         "## Questions", "",
         "Each entry of `items` in `packet.json` is one item, on its own id. The questions below are copied from the "
         "original sheet. Where a question describes a reply line or format, record the same answer in the JSON shape "
         "given under Output instead.", ""]
    if groups:
        L += ["`groups` in `packet.json` lists the sets of four sentences. Answer the ordering question once per group, "
              "as a list of the four ids.", "", "### `orders`", "", spec["order"]["question"], ""]
    for c in crit:
        L += [f"### `{c['id']}` (allowed values: {', '.join(json.dumps(v) for v in c['values'])})", "", c["question"], ""]
    L += ["## Reasons", "",
          "Every item needs its own `reason`, about that item and no other: one non-empty line covering all your "
          "judgments of it.", "",
          "- For each judgment that finds a problem: quote, in single quotes, the exact phrase or value from the item "
          "that drives it, and say why.",
          "- If nothing is wrong: quote the specific feature of this item that you checked and say why it is fine.",
          "- A quote must be copied character for character from that item, between quote marks. A read is rejected if "
          "its problem judgments are not backed by such quotes.",
          "- Do not reuse a stock sentence across items. Reads with repeated or generic reasons are rejected.", "",
          "## Output", "", "One JSON object, no other keys:", "", "```json"]
    entry = ", ".join(f'"{c["id"]}": <{c["id"]}>' for c in crit)
    top = '{"items": {"<id>": {' + entry + ', "reason": "<specific to this item, with a quoted phrase>"}}'
    if groups:
        top += ',\n "orders": {"<group>": ["<id>", "<id>", "<id>", "<id>"]}'
    L += [top + "}", "```", "",
          "`items` needs an entry for EVERY id in `packet.json`" + (" and `orders` one for every group." if groups else "."), ""]
    return "\n".join(L)


def build(d, measures=None):
    d = Path(d)
    spec = load(d / "spec.json")
    check_spec(spec)
    fmt = format_check(spec, tokenizer_measures(spec["tokenizers"]) if measures is None else measures)
    bad = {m: r["outliers"] for m, r in fmt.items() if r["outliers"]}
    if bad:
        raise ValueError(f"catch format outliers: {bad}")
    packet, key = make_packet(spec)
    ptext = dumps(packet)
    old = d / "reader/packet.json"
    if any(d.glob("reads/*/answers.json")) and (not old.exists() or old.read_text() != ptext):
        raise ValueError("answers exist; refusing to change the packet")
    atomic(old, ptext)
    atomic(d / "reader/INSTRUCTIONS.md", instructions(spec, packet))
    atomic(d / "key.json", dumps(key))
    checks = dict(name=spec["name"], salt=spec["salt"], n_items=len(spec["items"]), n_catches=len(spec["catches"]),
                  n_controls=len(spec.get("controls", [])), threshold=spec["threshold"], catches_needed=need(spec),
                  max_unquoted_share=MAX_UNQUOTED, format_check=fmt,
                  sha256={f: sha((d / f).read_bytes()) for f in
                          ("spec.json", "reader/packet.json", "reader/INSTRUCTIONS.md", "key.json")})
    atomic(d / "checks.json", dumps(checks))
    return checks


# ---------------------------------------------------------------- tally
def need(spec):
    return math.ceil(spec["threshold"] * len(spec["catches"]) - 1e-9)


def check_answers(rid, ans, spec, packet):
    ids, groups = set(packet["items"]), packet.get("groups", {})
    want = {"items", "orders"} if groups else {"items"}
    if not isinstance(ans, dict) or set(ans) != want:
        raise ValueError(f"{rid}: top-level keys must be {sorted(want)}")
    if set(ans["items"]) != ids:
        raise ValueError(f"{rid}: ids differ from the packet (missing {sorted(ids - set(ans['items']))}, "
                         f"extra {sorted(set(ans['items']) - ids)})")
    fields = {c["id"] for c in spec["criteria"]} | {"reason"}
    for w, v in ans["items"].items():
        if not isinstance(v, dict) or set(v) != fields:
            raise ValueError(f"{rid} {w}: need exactly {sorted(fields)}")
        for c in spec["criteria"]:
            if not any(type(v[c["id"]]) is type(x) and v[c["id"]] == x for x in c["values"]):
                raise ValueError(f"{rid} {w}: {c['id']} must be one of {c['values']}")
        if not isinstance(v["reason"], str) or not v["reason"].strip():
            raise ValueError(f"{rid} {w}: empty reason")
    if groups:
        if set(ans["orders"]) != set(groups) or any(sorted(ans["orders"][g]) != sorted(groups[g]) for g in groups):
            raise ValueError(f"{rid}: each group needs an ordering of exactly its ids")


def norm(reason, mask_quotes=False):
    if mask_quotes:
        reason = QUOTED.sub(" Q ", reason)
    return " ".join(re.sub(r"\bv\d+\b|[\W_]+", " ", reason.casefold()).split())


def templated(items, **kw):
    n = {w: norm(v["reason"], **kw) for w, v in items.items()}
    c = Counter(n.values())
    return sorted(w for w in n if c[n[w]] > MAX_SAME)


def plain(s):
    return " ".join(unicodedata.normalize("NFKC", s).translate(PLAIN).casefold().split())


def has_quote(reason, text):
    """True if some span between matching quote marks in the reason is a substring of the item (see module doc)."""
    r, t = plain(reason), plain(text)
    for mark in "'\"`":
        at = [i for i, ch in enumerate(r) if ch == mark]
        opens = [i for i in at if i == 0 or not r[i - 1].isalnum()]
        closes = [i for i in at if i == len(r) - 1 or not r[i + 1].isalnum()]
        for a in opens:
            for b in closes:
                q = r[a + 1:b] if b > a else ""
                if q != q.strip():
                    continue
                for c in (q, q.rstrip(",.;:")):
                    if len(c) >= 2 and any(ch.isalnum() for ch in c) and c in t:
                        return True
    return False


def quotes(ans, spec, packet, key):
    """-> (ids that require a quote, those lacking one): every catch, and every item with a non-good judgment."""
    good = {c["id"]: c["good"] for c in spec["criteria"]}
    req = sorted(w for w, v in ans["items"].items()
                 if key[w]["type"] == "catch" or any(v[c] not in g for c, g in good.items()))
    return req, [w for w in req if not has_quote(ans["items"][w]["reason"], packet["items"][w])]


def control_result(ans, spec, packet, key):
    vid = {k["id"]: v for v, k in key.items()}
    good = {c["id"]: c["good"] for c in spec["criteria"]}
    flagged = sorted(c["control_id"] for c in spec["controls"]
                     if any(ans["items"][vid[c["control_id"]]][k] not in g for k, g in good.items()))
    order_ok = None
    if spec.get("control_order"):
        want = [vid[i] for i in spec["control_order"]]
        g = next(g for g, m in packet["groups"].items() if sorted(m) == sorted(want))
        order_ok = ans["orders"][g] == want
    return dict(flagged=flagged, order_ok=order_ok, over_rejecting=bool(flagged) or order_ok is False)


def order_hit(order, vid, expect):
    pos = {v: n for n, v in enumerate(order)}
    me = pos[vid[expect["_self"]]]
    return (all(pos[vid[o]] < me for o in expect.get("after", [])) and
            all(pos[vid[o]] > me for o in expect.get("before", [])))


def validity(ans, spec, packet, key):
    vid = {k["id"]: v for v, k in key.items()}
    hits, missed = Counter(), []
    for c in spec["catches"]:
        w, e = vid[c["catch_id"]], c["expect"]
        if "order" in e:
            g = next(g for g, m in packet["groups"].items() if w in m)
            ok = order_hit(ans["orders"][g], vid, dict(e["order"], _self=c["catch_id"]))
        else:
            ok = ans["items"][w][e["criterion"]] in e["values"]
        if ok:
            hits[c["type"]] += 1
        else:
            missed.append(c["catch_id"])
    n_hit, n = sum(hits.values()), len(spec["catches"])
    share = len(templated(ans["items"])) / len(ans["items"])
    why = []
    if n_hit < need(spec):
        why.append(f"catch {n_hit}/{n} < {need(spec)}")
    if share > MAX_TEMPLATED:
        why.append(f"templated share {share:.4f} > {MAX_TEMPLATED}")
    req, missing = quotes(ans, spec, packet, key)
    unquoted = len(missing) / len(req)
    if unquoted > MAX_UNQUOTED:
        why.append(f"unquoted share {len(missing)}/{len(req)} > {MAX_UNQUOTED}")
    total = Counter(c["type"] for c in spec["catches"])
    extra = dict(controls=control_result(ans, spec, packet, key)) if spec.get("controls") else {}
    return dict(valid=not why, invalid_because=why, catch_hits=f"{n_hit}/{n}",
                catch_hits_by_type={t: f"{hits[t]}/{total[t]}" for t in sorted(total)}, catch_missed=sorted(missed),
                templated_share=round(share, 4),
                diag_templated_share_quotes_masked=round(len(templated(ans["items"], mask_quotes=True)) / len(ans["items"]), 4),
                quotes_required=len(req), quote_missing_ids=missing, unquoted_share=round(unquoted, 4), **extra)


def roster(d):
    rows = load(d / "reads/roster.json")["readers"]
    if any(set(r) != {"reader_id", "family", "replaces"} or not r["reader_id"] or not r["family"] for r in rows):
        raise ValueError("roster rows need exactly reader_id, family, replaces")
    by = {r["reader_id"]: r for r in rows}
    if len(by) != len(rows):
        raise ValueError("duplicate reader_id in roster")
    prim = [r for r in rows if r["replaces"] is None]
    repl = [r for r in rows if r["replaces"] is not None]
    if len(prim) != N_READERS or len({r["family"] for r in prim}) != N_READERS:
        raise ValueError(f"need exactly {N_READERS} primary readers of distinct families")
    for r in repl:
        old = by.get(r["replaces"])
        if old is None or old["replaces"] is not None or old["family"] != r["family"]:
            raise ValueError(f"{r['reader_id']}: must replace a primary reader of the same family")
    for field in ("family", "replaces"):
        if len({r[field] for r in repl}) != len(repl):
            raise ValueError("at most 1 replacement per model family and per replaced reader")
    found = {p.parent.name for p in d.glob("reads/*/answers.json")}
    if found != set(by):
        raise ValueError(f"reads and roster differ: no answers {sorted(set(by) - found)}, "
                         f"not in roster {sorted(found - set(by))}")
    return by, prim, repl


def decide(reads, spec, packet, key):
    """reads: {reader_id: answers} of the 3 valid readers. -> (per item rows, set-level order result)."""
    vid = {k["id"]: v for v, k in key.items()}
    rule, crit = spec["pass_rule"], spec["criteria"]
    good = {c["id"]: c["good"] for c in crit}
    rows = []
    for it in spec["items"]:
        w = vid[it["id"]]
        votes = {c: [reads[r]["items"][w][c] for r in sorted(reads)] for c in good}
        if rule["type"] == "reader_conjunction":
            n_ok = sum(all(reads[r]["items"][w][c] in good[c] for c in good) for r in reads)
            ok, failed = n_ok >= rule["need"], [c for c in good if sum(x not in good[c] for x in votes[c]) > N_READERS - rule["need"]]
        else:
            failed = []
            for c, x in rule["rules"].items():
                if "max_flags" in x and sum(a not in good[c] for a in votes[c]) > x["max_flags"]:
                    failed.append(c)
                if "min_mean" in x and sum(votes[c]) / len(votes[c]) < x["min_mean"]:
                    failed.append(c)
            ok = not failed
        rows.append(dict(id=it["id"], vid=w, new_pass=ok, original_pass=it["original"],
                         changed=None if it.get("separate") else ok != it["original"], separate=bool(it.get("separate")),
                         failed_criteria=failed, votes=votes,
                         flags=[reads[r]["items"][w]["reason"] for r in sorted(reads)
                                if any(reads[r]["items"][w][c] not in good[c] for c in good)]))
    order = None
    if spec.get("groups"):
        expected = [vid[i] for i in spec["order"]["expected"]]
        g = next(g for g, m in packet["groups"].items() if sorted(m) == sorted(expected))
        inv = {v: k["id"] for v, k in key.items()}
        got = {r: [inv[v] for v in reads[r]["orders"][g]] for r in sorted(reads)}
        order = dict(expected=spec["order"]["expected"], got=got,
                     new_pass=all(o == spec["order"]["expected"] for o in got.values()),
                     original_pass=spec["order"]["original"])
    return rows, order


def select(rows, spec):
    s, text = spec["select"], {i["id"]: i["text"] for i in spec["items"]}
    passing = sorted((text[r["id"]] for r in rows if r["new_pass"] and not r["separate"]),
                     key=lambda t: sha(s["salt"] + t))
    used = passing[:s["n"]] if len(passing) >= s["min"] else []
    return dict(new_used=used, original_used=s["original_used"],
                used_that_now_fail=sorted(set(s["original_used"]) - set(passing)),
                status="ok" if used else "below_minimum")


def tally(d):
    """-> report; writes tally_report.json. Status OK | NEEDS_REPLACEMENT | STOP_REPLACEMENT_INVALID."""
    d = Path(d)
    spec = load(d / "spec.json")
    packet, key = load(d / "reader/packet.json"), load(d / "key.json")
    if (packet, key) != make_packet(spec):
        raise ValueError("packet or key differs from a rebuild from the spec")
    by, prim, repl = roster(d)
    reads = {r: load(d / f"reads/{r}/answers.json") for r in sorted(by)}
    for rid, ans in reads.items():
        check_answers(rid, ans, spec, packet)
    per = {r: dict(family=by[r]["family"], replaces=by[r]["replaces"], **validity(reads[r], spec, packet, key))
           for r in reads}
    replaced = {r["replaces"] for r in repl}
    for r in replaced:
        if per[r]["valid"]:
            raise ValueError(f"{r} is valid and may not be replaced")
    failed_repl = sorted(r["reader_id"] for r in repl if not per[r["reader_id"]]["valid"])
    todo = sorted(r["reader_id"] for r in prim if not per[r["reader_id"]]["valid"] and r["reader_id"] not in replaced)
    report = dict(status=None, name=spec["name"], catches_needed=need(spec), per_reader=per,
                  sha256={f: sha((d / f).read_bytes()) for f in
                          ["spec.json", "reader/packet.json", "key.json", "reads/roster.json",
                           *[f"reads/{r}/answers.json" for r in reads]]})
    if failed_repl:
        report.update(status="STOP_REPLACEMENT_INVALID", failed_replacements=failed_repl)
    elif todo:
        report.update(status="NEEDS_REPLACEMENT", replace=todo)
    else:
        valid = {r: reads[r] for r in reads if per[r]["valid"]}
        assert len(valid) == N_READERS
        every, order = decide(valid, spec, packet, key)
        rows = [r for r in every if not r["separate"]]
        if len(rows) < len(every):
            report["separate_items"] = [r for r in every if r["separate"]]
        if spec.get("controls"):
            report["over_rejecting_readers"] = sorted(r for r in valid if per[r]["controls"]["over_rejecting"])
        report.update(status="OK", valid_readers=sorted(valid), n_items=len(rows),
                      n_pass=sum(r["new_pass"] for r in rows),
                      n_original_pass=sum(r["original_pass"] for r in rows),
                      changed_items=[r["id"] for r in rows if r["changed"]], items=rows)
        if order:
            report["order"] = order
        if spec.get("select"):
            report["select"] = select(every, spec)
    atomic(d / "tally_report.json", dumps(report))
    return report


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("build", "tally"):
        sys.exit("usage: blindread.py build|tally <set_dir>")
    try:
        rep = (build if sys.argv[1] == "build" else tally)(sys.argv[2])
    except (ValueError, FileNotFoundError, KeyError) as e:
        sys.exit(f"ERROR: {type(e).__name__}: {e}")
    print(dumps(rep))
    if rep.get("status", "OK") != "OK":
        sys.exit(f"STOP: {rep['status']}")
