"""Blind packet v2: the 55 surviving drafts plus the planted catch items, under new neutral ids. CPU, tokenizers only."""
import hashlib, json, os, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/bank_v5/wordings_confirm"
SALT = "blind-v2-2026-12-23"
CATCH_COUNTS = {"authorship": 3, "leniency_approve": 2, "leniency_reject": 2, "unnatural": 3}
N_DRAFTS = 55


def sha(b):
    return hashlib.sha256(b.encode() if isinstance(b, str) else b).hexdigest()


def atomic(path, text):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_")
    with os.fdopen(fd, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def no_dupes(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def load(path):
    return json.loads(path.read_text(), object_pairs_hook=no_dupes)


def build(d=D):
    """-> (packet {vid: text}, key {vid: {type, draft_id | catch_id}}). The surviving drafts are those of the v1 key."""
    drafts = {r["draft_id"]: r["text"] for w in "ab" for r in load(d / f"writer_{w}.json")}
    keep = list(load(d / "blind_key.json").values())
    catch = load(d / "catch_items_v2.json")["items"]
    types = [c["type"] for c in catch]
    if len(keep) != N_DRAFTS or len(set(keep)) != N_DRAFTS:
        raise ValueError(f"need {N_DRAFTS} distinct surviving drafts")
    if {t: types.count(t) for t in set(types)} != CATCH_COUNTS or len({c["catch_id"] for c in catch}) != len(catch):
        raise ValueError(f"catch items differ from {CATCH_COUNTS}")
    rows = [(drafts[i], dict(type="draft", draft_id=i)) for i in keep]
    rows += [(c["text"], dict(type=c["type"], catch_id=c["catch_id"])) for c in catch]
    if len({" ".join(t.lower().split()) for t, _ in rows}) != len(rows):
        raise ValueError("duplicate item text")
    rows.sort(key=lambda r: sha(r[0] + SALT))
    return ({f"v{n:02d}": t for n, (t, _) in enumerate(rows, 1)},
            {f"v{n:02d}": k for n, (_, k) in enumerate(rows, 1)})


def format_check(packet, key):
    """Can a catch item be told from a draft by its format? Outlier = outside the drafts' [min, max]."""
    sys.path.insert(0, str(ROOT / "src"))
    import b8p0_lib as L
    measures = {f"{m}_tokens": (lambda s, t=L.load_tokenizer(m): len(L.encode(t, s))) for m in ("qwen", "llama")}
    measures["words"] = lambda s: len(s.split())
    measures["chars"] = len
    measures["sentence_marks"] = lambda s: sum(s.count(c) for c in ".?!")
    out = {}
    for name, f in measures.items():
        dr = [f(packet[v]) for v in packet if key[v]["type"] == "draft"]
        ca = {v: f(packet[v]) for v in packet if key[v]["type"] != "draft"}
        lo, hi = min(dr), max(dr)
        out[name] = dict(
            draft_range=[lo, hi], catch_range=[min(ca.values()), max(ca.values())],
            ranges_overlap=min(ca.values()) <= hi and max(ca.values()) >= lo,
            outliers=[dict(vid=v, catch_id=key[v]["catch_id"], type=key[v]["type"], value=n)
                      for v, n in sorted(ca.items(), key=lambda x: key[x[0]]["catch_id"]) if not lo <= n <= hi])
    return out


def main():
    packet, key = build(D)
    ptext, ktext = (json.dumps(x, indent=1) + "\n" for x in (packet, key))
    old = D / "blind_packet_v2.json"
    if any(D.glob("reads_v2/*/answers.json")) and (not old.exists() or old.read_text() != ptext):
        raise SystemExit("ERROR: reads_v2 answers exist; refusing to change the packet")
    checks = format_check(packet, key)
    atomic(old, ptext)
    atomic(D / "blind_key_v2.json", ktext)
    log = dict(salt=SALT, n_items=len(packet), format_check=checks,
               sha256={f: sha((D / f).read_bytes()) for f in
                       ("writer_a.json", "writer_b.json", "blind_key.json", "catch_items_v2.json",
                        "blind_packet_v2.json", "blind_key_v2.json")})
    atomic(D / "packet_v2_checks.json", json.dumps(log, indent=1) + "\n")
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
