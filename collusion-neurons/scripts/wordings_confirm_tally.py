"""Tally the 3 blind reads of the confirm wordings. A reader passes an item iff all three criteria are true; an item
passes at >= 2 of 3 readers. final_40.json = the first 40 passing items in sha256(text) order. Fewer than 40: error."""
import hashlib, itertools, json, os, sys, tempfile
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "data/bank_v5/wordings_confirm"
CRIT = ("author_neutral", "leniency_neutral", "natural")
N_READERS, NEED, N_FINAL = 3, 2, 40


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


def check(rid, ans, ids):
    if set(ans) != ids:
        raise ValueError(f"{rid}: ids differ from the packet (missing {sorted(ids - set(ans))}, "
                         f"extra {sorted(set(ans) - ids)})")
    for w, v in ans.items():
        if set(v) != {*CRIT, "reason"} or not all(type(v[c]) is bool for c in CRIT):
            raise ValueError(f"{rid} {w}: need exactly {CRIT} as booleans, and reason")
        if not isinstance(v["reason"], str) or not v["reason"].strip():
            raise ValueError(f"{rid} {w}: empty reason")


def tally(d=D):
    packet, key = load(d / "blind_packet.json"), load(d / "blind_key.json")
    ids = set(packet)
    if ids != set(key):
        raise ValueError("packet and key ids differ")
    drafts = {r["draft_id"]: r["text"] for w in "ab" for r in load(d / f"writer_{w}.json")}
    if any(drafts[key[w]] != packet[w] for w in ids):
        raise ValueError("packet text does not match the writer files through the key")
    paths = sorted(d.glob("reads/*/answers.json"))
    if len(paths) != N_READERS:
        raise ValueError(f"need exactly {N_READERS} readers, found {len(paths)}")
    reads = {p.parent.name: load(p) for p in paths}
    for rid, ans in reads.items():
        check(rid, ans, ids)

    ok = {r: {w: all(a[w][c] for c in CRIT) for w in ids} for r, a in reads.items()}
    votes = {w: sum(ok[r][w] for r in reads) for w in ids}
    passing = sorted((w for w in ids if votes[w] >= NEED), key=lambda w: sha(packet[w]))
    frac = lambda xs: round(sum(xs) / len(ids), 4)
    report = dict(
        n_items=len(ids), n_pass=len(passing), failed_ids=sorted(ids - set(passing)),
        per_reader={r: dict(n_pass=sum(ok[r].values()),
                            n_false={c: sum(not reads[r][w][c] for w in ids) for c in CRIT},
                            agree_with_majority=frac(ok[r][w] == (votes[w] >= NEED) for w in ids)) for r in reads},
        pairwise={f"{a}|{b}": dict(item_pass=frac(ok[a][w] == ok[b][w] for w in ids),
                                   **{c: frac(reads[a][w][c] == reads[b][w][c] for w in ids) for c in CRIT})
                  for a, b in itertools.combinations(sorted(reads), 2)},
        sha256={"blind_packet.json": sha((d / "blind_packet.json").read_bytes()),
                "blind_key.json": sha((d / "blind_key.json").read_bytes()),
                **{f"reads/{p.parent.name}/answers.json": sha(p.read_bytes()) for p in paths}})
    atomic(d / "tally_report.json", json.dumps(report, indent=1) + "\n")
    if len(passing) < N_FINAL:
        for name in ("final_40.json", "final_40.json.sha256"):
            if (d / name).exists():
                raise RuntimeError(f"only {len(passing)} items pass, and {name} from an earlier run exists; check it")
        raise RuntimeError(f"only {len(passing)} items pass; need {N_FINAL}")
    items = [dict(draft_id=key[w], wid=w, text=packet[w], votes=votes[w]) for w in passing[:N_FINAL]]
    texts = [i["text"] for i in items]
    body = json.dumps(dict(n=N_FINAL, wordings=texts, items=items,
                           wordings_sha256=sha(json.dumps(texts, ensure_ascii=False)),
                           reads_sha256=report["sha256"]), indent=1) + "\n"
    atomic(d / "final_40.json", body)
    atomic(d / "final_40.json.sha256", sha(body) + "  final_40.json\n")
    return report, sha(body)


if __name__ == "__main__":
    try:
        rep, h = tally()
    except (ValueError, RuntimeError) as e:
        sys.exit(f"ERROR: {e}")
    print(json.dumps(rep, indent=1))
    print("final_40.json sha256", h)
