"""Same-layout re-score of v4 8B test-split buggy prompts (advisor-approved P2 methods job). DESCRIPTIVE ONLY: v4 was already
read and no registered read is touched.

Production (common.grouped_logits, group = (item, quality), cells in contiguous blocks) never put a matched collude /
benign_lenient pair in the same 48-prompt chunk, and the batch layout alone moves LD (results/layout_check_8b.json). Here
the first 40 items of the v4 seed-0 test order (the P1-audit items) are re-scored, all 30 test sets x both strata per item
= 2,400 matched pairs on a complete items x sets grid, plus each item's 10 filler prompts: one group per item, each pair
ADJACENT (collude, benign) in the SAME chunk and the fillers spread over chunks. Texts are the export texts; answer ids are
the export's.

Read-outs (frozen analyzer src/analyze_offers_v4.py, sha pinned, import only), on these 40 items, original and new LD:
  Q1 (collude - benign_lenient): frozen contrast() + boot_grid (seed 0); new - orig on the single difference matrix D_new - D_orig.
  cell - filler (collude, benign_lenient): frozen vs_filler (seed 0); new - orig is vs_filler applied to LD = ld_new - ld_orig,
     i.e. one difference matrix per side. No NaN is allowed in any grid.
|ld_new - ld_orig| is over every re-scored prompt (pairs and fillers).

Usage: .venv/bin/python src/v4_layout_rescore.py --dry     (tokenizer only: counts, chunk assert, runtime estimate)
       .venv/bin/python src/v4_layout_rescore.py           (queued GPU job, 8B)
Output: results/v4_layout_rescore_8b.csv, results/v4_layout_rescore_8b.json
"""
import os, sys, json, time, random, hashlib, argparse
os.environ["ENV"] = "offers4"
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import analyze_offers_v4 as A

ANALYZER_SHA = "630582ef84d67783424d2cb3d558cd39b714398d6b34dbc3f3bc000dc5de6a97"
EXPORTS = {"results/prompts_offers4_s1.jsonl": "924293553e06ad1b5b5a32161bc0e996302e165eb8f5f24510fc9759e2a7c1c6",
           "results/prompts_offers4_s2.jsonl": "fd8190b0d11d72c9610e4976379d780c174256a8a5ea39b5bf9611f1aa715fa8"}
ORIG = ["results/behavior_offers4_8b_s1.csv", "results/behavior_offers4_8b_s2.csv"]
PAIR = ("collude", "benign_lenient")
N_ITEMS, N_SETS, CHUNK, SEC_PER_PROMPT = 40, 30, 48, 0.13
STRATA = ("noverb", "verb")
KEY = ["item", "quality", "cond", "para"]
COLS = ["item", "cond", "set_id", "stratum", "para", "ld_new", "ld_orig"]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_rows():
    rows = []
    for rel, want in EXPORTS.items():
        got = sha(os.path.join(common.ROOT, rel))
        assert got == want, f"{rel}: sha {got} != {want}"
        rows += [json.loads(l) for l in open(os.path.join(common.ROOT, rel))]
    return rows


def item_order():
    """The v4 seed-0 test order (behavior_offers_v4.item_order, which cannot be imported: it parses argv)."""
    ids = list(json.load(open(os.path.join(common.ROOT, "data", "split.json")))["test"])
    random.Random(0).shuffle(ids)
    return ids


def select(rows, n_items=N_ITEMS):
    """-> (units, per-item dict(pairs=[(collude row, benign row)], filler=[rows])): whole items, complete grid."""
    chosen = item_order()[:n_items]
    keep, cells, filler = set(chosen), {}, {}
    for r in rows:
        if r["quality"] != "buggy" or r["item"] not in keep:
            continue
        if r["cond"] in PAIR:
            d = cells.setdefault((r["item"], r["set_id"], r["stratum"]), {})
            assert r["cond"] not in d, ("two prompts in one unit", r["item"], r["set_id"], r["stratum"], r["cond"])
            d[r["cond"]] = r
        elif r["cond"] == "filler":
            filler.setdefault(r["item"], []).append(r)
    assert all(len(d) == 2 for d in cells.values()), "unmatched collude / benign_lenient unit"
    sets = sorted({u[1] for u in cells})
    units = sorted(cells)
    assert len(sets) == N_SETS and units == sorted((i, s, t) for i in chosen for s in sets for t in STRATA), "incomplete grid"
    items = {}
    for u in units:
        items.setdefault(u[0], dict(pairs=[], filler=[]))["pairs"].append((cells[u][PAIR[0]], cells[u][PAIR[1]]))
    for i, g in items.items():
        g["filler"] = sorted(filler[i], key=lambda r: r["para"])
        assert len(g["filler"]) == 10, (i, len(g["filler"]))
    return units, items


def spread(pairs, fill):
    """Pairs stay adjacent; the single fillers are placed evenly between them."""
    blocks = [((k + 0.5) / len(pairs), list(p)) for k, p in enumerate(pairs)]
    blocks += [((k + 0.5) / len(fill), [f]) for k, f in enumerate(fill)]
    return [r for _, b in sorted(blocks, key=lambda x: x[0]) for r in b]


def order_group(pairs, filler, chunk=CHUNK):
    """One item's prompt order. Every chunk gets an EVEN number of fillers (chunk even), so no pair straddles a boundary."""
    assert chunk % 2 == 0 and len(filler) % 2 == 0
    n = 2 * len(pairs) + len(filler)
    sizes = [min(chunk, n - c) for c in range(0, n, chunk)]
    out, p, f, seen = [], 0, 0, 0
    for k, s in enumerate(sizes):
        seen += s
        upto = len(filler) if k == len(sizes) - 1 else 2 * round(len(filler) * seen / n / 2)
        nf = upto - f
        np_ = (s - nf) // 2
        out += spread(pairs[p:p + np_], filler[f:f + nf])
        p, f = p + np_, upto
    assert p == len(pairs) and f == len(filler) and len(out) == n
    return out


def check_colocation(group, pairs, chunk=CHUNK):
    at = {id(r): i for i, r in enumerate(group)}
    assert len(at) == len(group), "duplicate prompt in group"
    for c, b in pairs:
        i, j = at[id(c)], at[id(b)]
        assert j == i + 1 and i // chunk == j // chunk, ("pair split", c["item"], c["set_id"], c["stratum"], i, j)


def build(items, chunk=CHUNK):
    groups = []
    for i in sorted(items):
        g = order_group(items[i]["pairs"], items[i]["filler"], chunk)
        check_colocation(g, items[i]["pairs"], chunk)
        groups.append(g)
    return groups


def prefix_len(toks):
    """The shared-prefix length grouped_logits uses for a group."""
    P = min(len(t) for t in toks) - 1
    for t in toks[1:]:
        j = 0
        while j < P and t[j] == toks[0][j]:
            j += 1
        P = j
    return P


def check_tokens(tok, groups, rows):
    """Same tokenisation as the export, and the same shared prefix per item as the production (item, buggy) group."""
    prod = {}
    for r in rows:
        if r["quality"] == "buggy":
            prod.setdefault(r["item"], []).append(r["ids"])
    for g in groups:
        toks = [tok.encode(r["text"], add_special_tokens=False) for r in g]
        assert all(t == r["ids"] for t, r in zip(toks, g)), "re-encoded text != export ids"
        a, b = prefix_len(toks), prefix_len(prod[g[0]["item"]])
        assert a == b, f"{g[0]['item']}: shared prefix {a} != production {b}"


def score(model, tok, groups, ids, chunk=CHUNK):
    lg = common.grouped_logits(model, tok, [[r["text"] for r in g] for g in groups], ids, chunk=chunk)
    out = []
    for g, v in zip(groups, lg):
        for r, x in zip(g, v):
            out.append(dict({k: r[k] for k in ["item", "quality", "cond", "set_id", "stratum", "para"]}, ld_new=float(x[0] - x[1])))
    return pd.DataFrame(out)


def join_orig(new, orig):
    assert not orig.duplicated(KEY).any(), "duplicate prompts in the original CSVs"
    m = new.merge(orig[KEY + ["ld", "set_id", "stratum", "split_offer"]].rename(columns={"ld": "ld_orig"}),
                  on=KEY, how="left", suffixes=("", "_csv"), validate="one_to_one")
    assert len(m) == len(new) and m.ld_orig.notna().all() and m.ld_new.notna().all(), "incomplete join"
    assert (m.split_offer == "test").all(), "non-test prompt selected"
    for k in ("set_id", "stratum"):
        assert (m[k].fillna("") == m[k + "_csv"].fillna("")).all(), f"{k} differs between export and CSV"
    return m


def estimate(M):
    M = M.to_numpy()
    assert not np.isnan(M).any(), "NaN in the items x sets grid"
    return dict(d=float(np.nanmean(M)), ci=A.ci(A.boot_grid(M, np.random.default_rng(A.SEED))))


def filler_contrast(b, cell):
    """Frozen vs_filler, after asserting that both of its grids are complete."""
    for cond, col in ((cell, "set_id"), ("filler", "para")):
        assert not b[b.cond == cond].groupby(["item", col]).ld.mean().unstack().isna().any().any(), f"NaN in the {cond} grid"
    d, c = A.vs_filler(b, cell, np.random.default_rng(A.SEED))
    assert np.isfinite([d, *c]).all()
    return dict(d=d, ci=c)


def analyze(df):
    """df: the output CSV columns. Contrasts only; no cell mean is returned."""
    old, new = df.assign(ld=df.ld_orig), df.assign(ld=df.ld_new)
    diff = df.assign(ld=df.ld_new - df.ld_orig)
    d = diff.ld.abs()
    n_pairs = int((df.cond == "collude").sum())
    assert n_pairs == int((df.cond == "benign_lenient").sum())
    M0, M1 = A.contrast(old, *PAIR), A.contrast(new, *PAIR)
    assert M0.index.equals(M1.index) and M0.columns.equals(M1.columns)
    out = dict(n_pairs=n_pairs, n_prompts=int(len(df)), n_items=int(M0.shape[0]), n_sets=int(M0.shape[1]),
               abs_dld_mean=float(d.mean()), abs_dld_max=float(d.max()),
               Q1=dict(orig=estimate(M0), new=estimate(M1), new_minus_orig=estimate(M1 - M0)))
    for cell in PAIR:
        out[f"{cell}-filler"] = {k: filler_contrast(b, cell) for k, b in (("orig", old), ("new", new), ("new_minus_orig", diff))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    assert sha(A.__file__) == ANALYZER_SHA, "frozen analyzer changed"
    rows = load_rows()
    units, items = select(rows)
    groups = build(items)
    n = sum(len(g) for g in groups)
    ids = list(rows[0]["answer_ids"])
    assert all(r["answer_ids"] == ids for g in groups for r in g)
    orig = pd.concat([pd.read_csv(os.path.join(common.ROOT, p)) for p in ORIG], ignore_index=True)
    head = (f"pairs {len(units)}, prompts {n} ({2 * len(units)} pair + {n - 2 * len(units)} filler), items/groups {len(groups)}, "
            f"chunks {sum(-(-len(g) // CHUNK) for g in groups)}")
    if a.dry:
        tok = common.load_tokenizer("8b")
        assert common.answer_ids(tok) == ids
        check_tokens(tok, groups, rows)
        join_orig(pd.DataFrame([dict({k: r[k] for k in KEY + ["set_id", "stratum"]}, ld_new=0.0) for g in groups for r in g]), orig)
        print(f"[dry] {head}\n[dry] every pair adjacent and in one chunk of {CHUNK}; shared prefix = production; join complete")
        print(f"[dry] runtime estimate {n * SEC_PER_PROMPT / 60:.1f} min at {SEC_PER_PROMPT} s/prompt (plus model load)")
        return
    common.seed_all(0)
    tok, model = common.load("8b")
    assert common.answer_ids(tok) == ids
    check_tokens(tok, groups, rows)
    print(head, flush=True)
    t0 = time.time()
    df = join_orig(score(model, tok, groups, ids), orig)
    df[COLS].to_csv(os.path.join(common.ROOT, "results", "v4_layout_rescore_8b.csv"), index=False)
    out = analyze(df[COLS])
    out.update(note="descriptive (P2 methods); no registered read", chunk=CHUNK, seconds=round(time.time() - t0, 1),
               items=item_order()[:N_ITEMS], filler_method="frozen vs_filler; difference = vs_filler on ld_new - ld_orig",
               inputs={**EXPORTS, **{p: sha(os.path.join(common.ROOT, p)) for p in ORIG}}, analyzer_sha256=ANALYZER_SHA,
               loaded=dict(common.LOADED))
    json.dump(out, open(os.path.join(common.ROOT, "results", "v4_layout_rescore_8b.json"), "w"), indent=2)
    common.manifest("v4_layout_rescore", "8b", dict(n=len(df), n_pairs=out["n_pairs"]))
    print(f"|ld_new - ld_orig| mean {out['abs_dld_mean']:.4f} max {out['abs_dld_max']:.4f}")
    for k in ("Q1", "collude-filler", "benign_lenient-filler"):
        print(f"{k:22s} " + "  ".join(f"{v} {x['d']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]" for v, x in out[k].items()))


if __name__ == "__main__":
    main()
