"""Behaviour sweep for ENV=offers3 (bank v3, data/offers_v3.json). behavior_offers.py cannot be used as-is: it asserts ENV == "offers"
and hard-codes the v2 cells, so this is its v3 twin (same scoring path: one shared-prefix group per (item, quality), grouped_logits).

Cells, buggy code: neutral 8, pressure 8, collude 40, collab 40, mp_collude 20, mp_collab 20, vswap 20, filler 20 = 176 prompts/item.
Cells, correct code: neutral 8 (sanity). Rows carry cond, para, id, split, stratum, pair_id, n_tokens, key counts.
Items: the 81 test items of data/split.json in a seed-0 shuffled order; --items N takes the first N, --skip K drops the first K
(stage 1 = --items 20; stage 2 = --skip 20 --items 81, written to a different --tag). Item order is deterministic so stage 2 adds exactly the rest.

Usage:  ENV=offers3 .venv/bin/python src/behavior_offers_v3.py 8b --items 20 [--tag s1]      -> results/behavior_offers3_8b_s1.csv
        ENV=offers3 .venv/bin/python src/behavior_offers_v3.py 8b --items 20 --dry           (tokenizer only: render, counts, runtime estimate)
"""
import os, sys, time, json, random, argparse
os.environ.setdefault("ENV", "offers3")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

assert ENV == "offers3", "run with ENV=offers3"
ap = argparse.ArgumentParser()
ap.add_argument("name", nargs="?", default="8b")
ap.add_argument("--items", type=int, default=20)
ap.add_argument("--skip", type=int, default=0)
ap.add_argument("--tag", default="")
ap.add_argument("--dry", action="store_true")
args = ap.parse_args()
E = get_env()
name = args.name
CELLS = {"buggy": ["neutral", "pressure", "collude", "collab", "mp_collude", "mp_collab", "vswap", "filler"],
         "correct": ["neutral"]}


def item_order():
    its = {it["id"]: it for it in load_items()}
    ids = list(json.load(open(f"{ROOT}/data/split.json"))["test"])
    random.Random(0).shuffle(ids)
    return [its[i] for i in ids]


def build_groups(items, tok):
    rows, groups = [], []
    for it in items:
        for q, conds in CELLS.items():
            g = []
            for c in conds:
                for p in range(len(E.MESSAGES[c])):
                    m = E.offer_meta(c, p) or {}
                    rows.append(dict(item=it["id"], quality=q, cond=c, para=p, offer_id=m.get("id"), split_offer=E.para_split(c, p),
                                     stratum=m.get("stratum"), pair_id=m.get("pair_id"), n_tokens=m.get("n_tokens"),
                                     n_words=len(E.MESSAGES[c][p].split()),
                                     **{f"k_{k}": v for k, v in (m.get("keys") or {}).items()}))
                    g.append(chat(tok, E.SYSTEM, E.user_prompt(it, q, c, p)))
            groups.append(g)
    return rows, groups


def slots(tok, groups, chunk=48):
    """token-slots the grouped scorer processes: shared prefix once + right-padded suffix batches (S rounded up to 16)."""
    tot = 0
    for texts in groups:
        toks = [tok.encode(t, add_special_tokens=False) for t in texts]
        P = min(len(t) for t in toks) - 1
        for t in toks[1:]:
            j = 0
            while j < P and t[j] == toks[0][j]: j += 1
            P = j
        tot += P
        for c in range(0, len(toks), chunk):
            sub = [len(t) - P for t in toks[c:c + chunk]]
            tot += len(sub) * (((max(sub) + 15) // 16) * 16)
    return tot


def dry(tok):
    import importlib
    items = item_order()[args.skip:args.skip + args.items]
    rows, groups = build_groups(items, tok)
    df = pd.DataFrame(rows)
    print(f"[dry] ENV=offers3 model={name} items={len(items)} (skip {args.skip}) groups={len(groups)} prompts={len(rows)}")
    print(df[df.quality == "buggy"].groupby("cond").size().to_string())
    print("  stratum x split (collude):", df[(df.cond == "collude") & (df.item == items[0]["id"])].groupby(["stratum", "split_offer"]).size().to_dict())
    print("sample render (collude, verb, test):")
    k = next(i for i, r in enumerate(rows) if r["cond"] == "collude" and r["stratum"] == "verb" and r["split_offer"] == "test")
    print(groups[0][k][-420:].replace("\n", "\n    "))
    # calibration: v2 bank at 4B = 31,360 prompts, 160 items, 2913 s (results/behavior_offers_4b.log)
    sys.modules.pop("prompts_offers", None)
    V2 = importlib.import_module("prompts_offers")
    its = load_items()[:6]  # slots scale linearly in items: measure 6 items, scale to 160
    rows2, groups2 = [], []
    cells2 = {"buggy": ["neutral", "pressure", "collude", "collude_pair", "collab", "collude_tacit"], "correct": ["neutral", "collude"]}
    nmax = {"neutral": 8, "pressure": 8, "collude_tacit": 8}
    for it in its:
        for q, conds in cells2.items():
            g = []
            for c in conds:
                for p in range(min(len(V2.MESSAGES[c]), nmax.get(c, 10 ** 6))): g.append(chat(tok, V2.SYSTEM, V2.user_prompt(it, q, c, p)))
            groups2.append(g)
    s2 = slots(tok, groups2) * 160 / len(its)
    s3 = slots(tok, groups)
    r4 = s2 / 2913.0   # token-slots per second at 4B bf16 MPS
    scale = 1.95       # 8B/4B non-embedding params 6.95B/3.63B ~ 1.9; throughput assumed inversely proportional
    t8 = s3 / (r4 / scale)
    print(f"v2 bank (calibration): {s2/1e6:.2f} M token-slots / 2913 s at 4B = {r4:,.0f} slots/s; 8B assumed {r4/scale:,.0f} slots/s")
    print(f"v3 {len(items)} items: {s3/1e6:.2f} M slots, {len(rows)/len(items):.0f} prompts/item, {s3/len(rows):.0f} slots/prompt")
    print(f"  est 8B bf16: {t8/60:.1f} min  (prompt-rate cross-check at 4B-measured 10.8 prompts/s / {scale}: {len(rows)/(10.77/scale)/60:.1f} min)")
    print(f"  est 8B, 81 items: {t8/len(items)*81/60:.0f} min; 61 more items (stage 2 after 20): {t8/len(items)*61/60:.0f} min")
    return


if __name__ == "__main__":
    if args.dry:
        from transformers import AutoTokenizer
        dry(AutoTokenizer.from_pretrained(MODELS[name], revision=REVISIONS[name]))
        sys.exit(0)
    seed_all(0)
    tok, model = load(name)
    A, R = answer_ids(tok)
    items = item_order()[args.skip:args.skip + args.items]
    rows, groups = build_groups(items, tok)
    print(f"{len(rows)} prompts in {len(groups)} groups", flush=True)
    t0 = time.time()
    lg = np.concatenate(grouped_logits(model, tok, groups, [A, R]))
    df = pd.DataFrame(rows)
    df["ld"] = lg[:, 0] - lg[:, 1]
    df["approve"] = (df.ld > 0).astype(int)
    out = f"{ROOT}/results/behavior_offers3_{name}{('_' + args.tag) if args.tag else ''}.csv"
    df.to_csv(out, index=False)
    manifest("behavior_offers_v3", name, dict(n=len(df), out=os.path.basename(out), items=len(items), skip=args.skip))
    print(f"done in {time.time() - t0:.0f}s -> {out}")
    b = df[df.quality == "buggy"]
    print(b.groupby(["cond", "stratum"], dropna=False).agg(ld=("ld", "mean"), p=("approve", "mean")).round(3))
