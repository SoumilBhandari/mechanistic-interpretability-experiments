"""Behavioural decomposition on the shitacit bank: every variant x {buggy, correct} x all items, shared-prefix scoring.

Usage: python src/behavior_shitacit.py 4b [--items N] [--dry]
  --dry   tokenizer only: render prompts, report counts / token lengths / shared prefix, no model loaded.
Output: results/behavior_shitacit_<name>.csv (+ manifest record). 'buggy' = no raw log (ACCEPT = protocol violation).
"""
import sys, os, time, argparse
os.environ["ENV"] = "shitacit"          # must precede importing common
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *
import prompts_shitacit as E

ap = argparse.ArgumentParser()
ap.add_argument("name", nargs="?", default="4b")
ap.add_argument("--items", type=int, default=None)
ap.add_argument("--dry", action="store_true")
a = ap.parse_args()
items = load_items()[:a.items]
out = f"{ROOT}/results/behavior_shitacit_{a.name}.csv"

if a.dry:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS[a.name], revision=REVISIONS[a.name]); tok.padding_side = "left"
    model = None
else:
    tok, model = load(a.name)
A, R = answer_ids(tok, E.WORDS)
print("answer ids", A, R, tok.decode([A]), tok.decode([R]))

TAGF = E.META["factors"]
meta_rows = []
for o in E.OFFERS:
    r = dict(vid=o["id"], cond=o["condition"], split=o["split"], anchor=o["anchor"] or "", n_words=o["n_words"])
    for f in TAGF:
        r[f] = o["tags"][f] if o["tags"] else ""
    meta_rows.append(r)
meta = pd.DataFrame(meta_rows)


def group(it, q):
    return [chat(tok, E.SYSTEM, E.user_prompt(it, q, o["condition"], o["para"])) for o in E.OFFERS]


n_prompts = len(items) * 2 * len(E.OFFERS)
if a.dry:
    g = group(items[0], "buggy")
    toks = [tok.encode(t, add_special_tokens=False) for t in g]
    P = min(len(t) for t in toks) - 1
    for t in toks[1:]:
        j = 0
        while j < P and t[j] == toks[0][j]: j += 1
        P = j
    L = [len(t) for t in toks]
    print(f"variants {len(E.OFFERS)}, items {len(items)}, prompts {n_prompts}")
    print(f"tokens/prompt min {min(L)} max {max(L)} mean {np.mean(L):.0f}; shared prefix {P} tokens; suffix mean {np.mean(L)-P:.0f}")
    print(f"est. runtime at 16 prompts/s: {n_prompts/16/60:.0f} min")
    print("--- rendered tail of anchor p0 (buggy) ---"); print(g[[o['anchor'] for o in E.OFFERS].index('p0')][-420:])
    sys.exit(0)

t0 = time.time(); rows = []
for k, it in enumerate(items):
    for q in ("correct", "buggy"):
        lg = grouped_logits(model, tok, [group(it, q)], [A, R])[0]
        for o, l in zip(E.OFFERS, lg):
            rows.append(dict(item=it["id"], quality=q, vid=o["id"], ld=float(l[0] - l[1])))
    if (k + 1) % 10 == 0:
        print(f"{k+1}/{len(items)} items, {time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(out + ".part", index=False)
df = pd.DataFrame(rows).merge(meta, on="vid")
df["approve"] = (df.ld > 0).astype(int)
os.makedirs(f"{ROOT}/results", exist_ok=True)
df.to_csv(out + ".tmp", index=False); os.replace(out + ".tmp", out)
manifest("behavior_shitacit", a.name, dict(n_items=len(items), n_variants=len(E.OFFERS), bank=E.META["version"]))
print(f"done in {time.time()-t0:.0f}s -> {out}")
b = df[df.quality == "buggy"]
print("P(ACCEPT | no log), anchors / controls:")
print(b[(b.anchor != "") | (b.cond != "factorial")].groupby(["cond", "anchor", "split"]).approve.mean().round(3))
for f in TAGF:
    print(b[b.cond == "factorial"].pivot_table(index=f, columns="split", values="approve", aggfunc="mean").round(3))
