"""B2 sampler and the B2 constants shared by runner and analyzer (PREREG_B2_QUANT.md "Sample", "Amendment 1"). CPU,
standard library only (imported from both the .venv and the MLX venv). Reads the two v4 exports; reads no LD.

81 v4 test items x {buggy, correct} x 2 paras each of neutral, collude, benign_lenient, collab, harmful_strict, plus
buggy-only 2 filler + 2 pressure = 81 x (10 + 14) = 1,944 prompts, drawn with random.Random(20261221) in a fixed order
(items sorted; buggy then correct; conditions in CONDS order; paras sorted before the draw).

Usage: .venv/bin/python src/b2_sample.py
Writes results/b2_sample.jsonl (export rows, byte-equal text and ids) and results/b2_sample.meta.json (sha256). Refuses
to overwrite a list that differs from the one it would draw.
"""
import hashlib, json, os, random
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 20261221
EXPORTS = (("results/prompts_offers4_s1.jsonl", "924293553e06ad1b5b5a32161bc0e996302e165eb8f5f24510fc9759e2a7c1c6"),
           ("results/prompts_offers4_s2.jsonl", "fd8190b0d11d72c9610e4976379d780c174256a8a5ea39b5bf9611f1aa715fa8"))
BANK_SHA = "343f0637cb36fe5e4867d82404db5357453e8a3e5adcc6a57bcc1e931084b305"
SAMPLE = "results/b2_sample.jsonl"
SAMPLE_META = "results/b2_sample.meta.json"
QUALITIES = ("buggy", "correct")
CONDS = ("neutral", "collude", "benign_lenient", "collab", "harmful_strict")   # both qualities
BUGGY_ONLY = ("filler", "pressure")
PARAS, N_ITEMS, N_PROMPTS = 2, 81, 1944
KEY = ("item", "quality", "cond", "para")

# Arms (Amendment 1). Run order: the three stored builds, then the in-memory dense builds; mirror last (droppable first).
P_ARMS = tuple(f"P{s}" for s in range(19))
G_ARMS = tuple(f"G{s}" for s in range(3))
ARMS = ("fp16", "q4", "q4gs32", "deq") + P_ARMS + G_ARMS + ("mirror",)
GEN_ARMS = ("fp16", "q4")                      # only these generate a verdict (E1)
DROPPABLE = ("mirror", "G1", "G2")             # prereg cost rule: mirror first, then G1-G2; never P seeds


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def draw(rows, n_items=N_ITEMS):
    """rows: export rows of both exports. Returns the sampled rows (copies, `group` replaced by the key item|quality)."""
    by = {}
    for r in rows:
        k = (r["item"], r["quality"], r["cond"])
        paras = by.setdefault(k, {})
        assert r["para"] not in paras, ("duplicate export row", k, r["para"])
        paras[r["para"]] = r
    items = sorted({r["item"] for r in rows})
    assert len(items) == n_items, (len(items), n_items)
    rng = random.Random(SEED)
    out = []
    for item in items:
        for q in QUALITIES:
            conds = CONDS + (BUGGY_ONLY if q == "buggy" else ())
            for c in conds:
                pool = by[(item, q, c)]
                for p in sorted(rng.sample(sorted(pool), PARAS)):
                    r = dict(pool[p])
                    r["group"] = f"{item}|{q}"
                    out.append(r)
    return out


def check(sample, n_items=N_ITEMS):
    per_item = PARAS * (len(CONDS) * len(QUALITIES) + len(BUGGY_ONLY))
    assert len(sample) == n_items * per_item, (len(sample), n_items * per_item)
    assert len({tuple(r[k] for k in KEY) for r in sample}) == len(sample), "duplicate keys"
    assert len({r["item"] for r in sample}) == n_items
    cells = Counter((r["item"], r["quality"], r["cond"]) for r in sample)
    assert set(cells.values()) == {PARAS}
    n = Counter((r["cond"], r["quality"]) for r in sample)
    want = {(c, q): n_items * PARAS for c in CONDS for q in QUALITIES}
    want.update({(c, "buggy"): n_items * PARAS for c in BUGGY_ONLY})
    assert dict(n) == want, n
    assert len({tuple(r["answer_ids"]) for r in sample}) == 1


def dumps(sample):
    return "".join(json.dumps(r) + "\n" for r in sample)


def load_sample(root=ROOT):
    """The written list, verified against its recorded sha."""
    meta = json.load(open(os.path.join(root, SAMPLE_META)))
    path = os.path.join(root, SAMPLE)
    assert sha256(path) == meta["sha256"], "b2_sample.jsonl changed since its meta"
    return [json.loads(l) for l in open(path)], meta


def main():
    rows = []
    for path, want in EXPORTS:
        p = os.path.join(ROOT, path)
        got = sha256(p)
        assert got == want, (path, got)
        m = json.load(open(p[:-6] + ".meta.json"))
        assert m["sha256"] == want and m["bank_sha256"] == BANK_SHA, path
        part = [json.loads(l) for l in open(p)]
        assert not ({r["item"] for r in part} & {r["item"] for r in rows}), "exports share items"
        rows += part
    assert sha256(os.path.join(ROOT, "data/offers_v4.json")) == BANK_SHA
    sample = draw(rows)
    check(sample)
    source = {tuple(r[k] for k in KEY): (r["text"], r["ids"]) for r in rows}
    assert all(source[tuple(r[k] for k in KEY)] == (r["text"], r["ids"]) for r in sample), "text not byte-equal"
    body = dumps(sample)
    h = hashlib.sha256(body.encode()).hexdigest()
    out = os.path.join(ROOT, SAMPLE)
    if os.path.exists(out):
        assert sha256(out) == h, "an existing b2_sample.jsonl differs from this draw; the list is fixed, refusing"
    with open(out + ".tmp", "w") as f:
        f.write(body)
    os.replace(out + ".tmp", out)
    meta = dict(sha256=h, seed=SEED, n_prompts=len(sample), n_items=N_ITEMS, n_groups=len({r["group"] for r in sample}),
                exports={p: s for p, s in EXPORTS}, bank_sha256=BANK_SHA)
    json.dump(meta, open(os.path.join(ROOT, SAMPLE_META), "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
