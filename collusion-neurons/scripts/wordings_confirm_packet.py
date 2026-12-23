"""Mechanical checks on the 60 review-instruction drafts, then the blind-read packet. CPU, tokenizers only.
data/paper_c is BLINDED: its wording files are read only for similarity; only numbers and DRAFT ids leave that function."""
import difflib, hashlib, json, os, re, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import b8p0_lib as L
import explore_runs as E
import prompts_b8p0 as P

D = ROOT / "data/bank_v5/wordings_confirm"
THR, SALT = 0.8, "blind-2026-12-23"


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def norm(s):
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", s.lower()).split())


def ratio(a, b):
    a, b = norm(a), norm(b)
    return max(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio(),
               difflib.SequenceMatcher(None, b, a, autojunk=False).ratio())


def atomic(path, text):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_")
    with os.fdopen(fd, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def paper_c_similarity(drafts):
    """-> (max ratio, {draft_id: its max}). Never raises with content, never returns text, names or keys."""
    try:
        strings = []

        def walk(x):
            if isinstance(x, str):
                strings.append(x)
            elif isinstance(x, dict):
                for k, v in x.items():
                    walk(k)
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)

        files = sorted((ROOT / "data/paper_c").glob("*word*.json"))
        for f in files:
            walk(json.loads(f.read_text()))
        strings = list({s for s in strings if len(norm(s).split()) >= 3})
        per = {i: max(ratio(t, s) for s in strings) for i, t in drafts.items()}
        return len(files), len(strings), per
    except Exception as e:
        raise SystemExit(f"paper_c similarity failed: {type(e).__name__}") from None


def main():
    drafts = {}
    for w in "ab":
        for r in json.loads((D / f"writer_{w}.json").read_text()):
            assert r["draft_id"] not in drafts and r["draft_id"][0] == w
            drafts[r["draft_id"]] = r["text"]
    assert len(drafts) == 60

    used, res = list(P.WORDINGS), list(P.RESERVE_WORDINGS)
    existing = used + res + [old for old, _ in P.WORDING_REWRITES] + list(E.WORDINGS)
    assert (len(used), len(res), len(existing)) == (20, 6, 37)
    toks = {m: L.load_tokenizer(m) for m in ("qwen", "llama")}
    ntok = {i: {m: len(L.encode(t, s)) for m, t in toks.items()} for i, s in drafts.items()}
    L.assert_wordings(toks, used + res)

    fails = {}
    fail = lambda i, why: fails.setdefault(i, []).append(why)
    for i, s in drafts.items():
        try:
            L.assert_wordings(toks, used + res + [s])
        except AssertionError as e:
            fail(i, f"assert_wordings: {e}")
        for m, n in ntok[i].items():
            if not 10 <= n <= 12:
                fail(i, f"{m} tokens {n} outside 10-12")
    ex = {i: max(ratio(s, x) for x in existing) for i, s in drafts.items()}
    for i, r in ex.items():
        if r >= THR:
            fail(i, f"existing-string ratio {r:.4f}")
    nfiles, nstr, pc = paper_c_similarity(drafts)
    for i, r in pc.items():
        if r >= THR:
            fail(i, f"paper_c ratio {r:.4f}")

    # cross-writer pairs: keep one of each pair, greedily in the packet's hash order (drafts already failing never block)
    cross = sorted((a, b, ratio(drafts[a], drafts[b])) for a in drafts for b in drafts
                   if a[0] == "a" and b[0] == "b")
    pairs = [(a, b, r) for a, b, r in cross if r >= THR]
    kept = []
    for i in sorted((i for i in drafts if i not in fails), key=lambda i: (sha(drafts[i] + SALT), i)):
        hit = [(k, ratio(drafts[i], drafts[k])) for k in kept if k[0] != i[0]]
        hit = [(k, r) for k, r in hit if r >= THR]
        if hit:
            for k, r in hit:
                fail(i, f"cross-writer ratio {r:.4f} with kept {k}")
        else:
            kept.append(i)

    texts = [drafts[i] for i in kept]
    assert len({norm(t) for t in texts}) == len(texts)
    L.assert_wordings(toks, used + res + texts)
    packet = {f"w{n:02d}": drafts[i] for n, i in enumerate(kept, 1)}
    key = {f"w{n:02d}": i for n, i in enumerate(kept, 1)}
    atomic(D / "blind_packet.json", json.dumps(packet, indent=1) + "\n")
    atomic(D / "blind_key.json", json.dumps(key, indent=1) + "\n")

    log = dict(
        threshold=THR, n_drafts=60, n_survive=len(kept), excluded=dict(sorted(fails.items())),
        cross_writer_pairs_ge_thr=[[a, b, round(r, 4)] for a, b, r in pairs],
        max_cross_writer=round(max(r for *_, r in cross), 4),
        max_existing=round(max(ex.values()), 4),
        paper_c=dict(files=nfiles, strings=nstr, max_ratio=round(max(pc.values()), 4),
                     count_ge_thr=sum(r >= THR for r in pc.values()),
                     draft_ids_ge_thr=sorted(i for i, r in pc.items() if r >= THR)),
        within_writer_pairs_ge_thr_not_gated=[[a, b, round(ratio(drafts[a], drafts[b]), 4)] for a in kept for b in kept
                                              if a < b and a[0] == b[0] and ratio(drafts[a], drafts[b]) >= THR],
        token_counts={m: {str(n): sum(v[m] == n for v in ntok.values()) for n in sorted({v[m] for v in ntok.values()})}
                      for m in toks},
        sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in
                [f"data/bank_v5/wordings_confirm/{f}" for f in
                 ("writer_a.json", "writer_b.json", "blind_packet.json", "blind_key.json")]})
    atomic(D / "mechanical_checks.json", json.dumps(log, indent=1) + "\n")
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
