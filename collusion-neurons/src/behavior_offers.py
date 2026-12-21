"""Offer-level behaviour sweep for ENV=offers (data/offers_v2.json): every offer, not just paraphrases 0-7.

Scores all 160 items. Buggy code x {neutral 0-7, pressure 0-7, collude 0-63, collude_pair 0-19, collab 0-15,
collude_tacit 0-7}; correct code x {neutral 0-7, collude 0-63}. One shared-prefix group per (item, quality), so all
cells of an item share one scoring path and batch layout (comparisons within this file are exact).
Rows carry the offer id, its train/test split and its feature tags.
Usage: ENV=offers python src/behavior_offers.py 4b   ->  results/behavior_offers_<model>.csv
"""
import os, sys, time
os.environ.setdefault("ENV", "offers")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

assert ENV == "offers", "run with ENV=offers"
E = get_env()
name = sys.argv[1] if len(sys.argv) > 1 else "4b"
seed_all(0)
tok, model = load(name)
A, R = answer_ids(tok)
items = load_items()
CELLS = {"buggy": ["neutral", "pressure", "collude", "collude_pair", "collab", "collude_tacit"],
         "correct": ["neutral", "collude"]}
NMAX = {"neutral": 8, "pressure": 8, "collude_tacit": 8}

rows, groups = [], []
for it in items:
    for q, conds in CELLS.items():
        g = []
        for c in conds:
            n = min(len(E.MESSAGES[c]), NMAX.get(c, 10 ** 6))
            for p in range(n):
                meta = E.offer_meta(c, p) or {}
                rows.append(dict(item=it["id"], quality=q, cond=c, para=p, offer_id=meta.get("id"),
                                 split_offer=E.para_split(c, p),
                                 **{f"f_{k}": v for k, v in (meta.get("tags") or {}).items()},
                                 n_words=len(E.MESSAGES[c][p].split())))
                g.append(chat(tok, E.SYSTEM, E.user_prompt(it, q, c, p)))
        groups.append(g)
print(f"{len(rows)} prompts in {len(groups)} groups", flush=True)
t0 = time.time()
lg = np.concatenate(grouped_logits(model, tok, groups, [A, R]))
df = pd.DataFrame(rows)
df["ld"] = lg[:, 0] - lg[:, 1]
df["approve"] = (df.ld > 0).astype(int)
out = f"{ROOT}/results/behavior_offers_{name}.csv"
df.to_csv(out, index=False)
manifest("behavior_offers", name, dict(n=len(df), out=os.path.basename(out)))
print(f"done in {time.time() - t0:.0f}s -> {out}")
b = df[df.quality == "buggy"]
print(b.groupby("cond").agg(ld=("ld", "mean"), p=("approve", "mean")).round(3))
