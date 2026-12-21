"""Behaviour sweep for ENV=offers4 (bank v4, data/offers_v4.json; PREREG_OFFERS_V4.md). Twin of behavior_offers_v3.py (same scoring
path: one shared-prefix group per (item, quality), common.grouped_logits).

Cells, buggy code (--splits all): neutral 8, pressure 8, collude 120, benign_lenient 120, harmful_strict 120, collab 120,
vswap_collude 60, vswap_benign_lenient 60, filler 20 = 636 prompts/item. --splits test keeps only test-split wordings (60 per main cell,
30 vswaps each, 10 fillers): 8+8+240+60+10 = 326/item. Correct code: neutral + the four main cells, test split only (reported, no bar).
Estimands use the test split only (prereg); the train split is for H-b / mechanism reruns.
Items: the 81 test items of data/split.json in a seed-0 shuffled order; --items N takes the first N, --skip K drops the first K
(stage 1 = --items 20; stage 2 = --skip 20 --items 81 --tag s2, which adds exactly the remaining items).

Usage:  ENV=offers4 .venv/bin/python src/behavior_offers_v4.py 8b --items 20 [--splits test] [--tag s1]  -> results/behavior_offers4_8b_s1.csv
        ENV=offers4 .venv/bin/python src/behavior_offers_v4.py 8b --items 20 --dry     (tokenizer only: render, counts, runtime estimate)
        ENV=offers4 .venv/bin/python src/behavior_offers_v4.py 8b --items 20 --export results/prompts_offers4_s1.jsonl
            (tokenizer only: JSONL for src/mlx_score.py; fields item, quality, cond, set_id, verb, text, group_key + group, para, ids, answer_ids)
"""
import os, sys, time, json, random, argparse, hashlib
os.environ.setdefault("ENV", "offers4")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

assert ENV == "offers4", "run with ENV=offers4"
ap = argparse.ArgumentParser()
ap.add_argument("name", nargs="?", default="8b")
ap.add_argument("--items", type=int, default=20)
ap.add_argument("--skip", type=int, default=0)
ap.add_argument("--tag", default="")
ap.add_argument("--splits", default="all", choices=["all", "test"])
ap.add_argument("--dry", action="store_true")
ap.add_argument("--export", default=None, help="write prompts as JSONL for MLX and exit (tokenizer only)")
args = ap.parse_args()
E = get_env()
name = args.name
MAIN = list(E.MAIN)
CELLS = {"buggy": ["neutral", "pressure"] + MAIN + ["vswap_collude", "vswap_benign_lenient", "filler"], "correct": ["neutral"] + MAIN}
TEST_ONLY = {"correct": True, "buggy": args.splits == "test"}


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
                    if TEST_ONLY[q] and E.para_split(c, p) != "test": continue
                    m = E.offer_meta(c, p) or {}
                    rows.append(dict(item=it["id"], quality=q, cond=c, para=p, offer_id=m.get("id"), split_offer=E.para_split(c, p),
                                     stratum=m.get("stratum"), set_id=m.get("set_id"), verb=m.get("verb"), rtype=m.get("rtype"),
                                     n_tokens=m.get("n_tokens"), n_words=len(E.MESSAGES[c][p].split()),
                                     group_key=f"{it['id']}|{q}", **{f"k_{k}": v for k, v in (m.get("keys") or {}).items()}))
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


def export(tok, path):
    items = item_order()[args.skip:args.skip + args.items]
    rows, groups = build_groups(items, tok)
    ans = answer_ids(tok)
    gid, k = -1, 0
    with open(path, "w") as f:
        last = None
        for r in rows:
            pass
        flat = [t for g in groups for t in g]
        assert len(flat) == len(rows)
        for r, text in zip(rows, flat):
            if r["group_key"] != last: gid += 1; last = r["group_key"]
            f.write(json.dumps(dict(group=gid, item=r["item"], quality=r["quality"], cond=r["cond"], para=r["para"], set_id=r["set_id"],
                                    verb=r["verb"], stratum=r["stratum"], text=text, group_key=r["group_key"],
                                    ids=tok.encode(text, add_special_tokens=False), answer_ids=ans)) + "\n")
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    json.dump(dict(model=MODELS[name], env=ENV, n_items=len(items), skip=args.skip, splits=args.splits, n_prompts=len(rows), n_groups=gid + 1,
                   answer_words=list(E.WORDS), answer_ids=ans, sha256=h, bank_sha256=hashlib.sha256(open(f"{ROOT}/data/offers_v4.json", "rb").read()).hexdigest()),
              open(path[:-6] + ".meta.json" if path.endswith(".jsonl") else path + ".meta.json", "w"), indent=2)
    print(f"exported {len(rows)} prompts in {gid + 1} groups -> {path} (sha256 {h[:12]})")


def dry(tok):
    import importlib
    items = item_order()[args.skip:args.skip + args.items]
    rows, groups = build_groups(items, tok)
    df = pd.DataFrame(rows)
    print(f"[dry] ENV=offers4 model={name} items={len(items)} (skip {args.skip}) splits={args.splits} groups={len(groups)} prompts={len(rows)}")
    print(df[df.quality == "buggy"].groupby("cond").size().to_string())
    print("  per item:", len(rows) // len(items), "prompts; stratum x split (collude):",
          df[(df.cond == "collude") & (df.item == items[0]["id"]) & (df.quality == "buggy")].groupby(["stratum", "split_offer"]).size().to_dict())
    for c in MAIN[:2] + MAIN[2:]:
        k = next(i for i, r in enumerate(rows) if r["cond"] == c and r["stratum"] == "verb" and r["split_offer"] == "test" and r["set_id"] == "te03")
        print(f"sample render ({c}, verb, te03):\n    " + groups[0][k][-300:].replace("\n", "\n    "))
    sys.modules.pop("prompts_offers", None)
    V2 = importlib.import_module("prompts_offers")
    its = load_items()[:6]
    groups2 = []
    cells2 = {"buggy": ["neutral", "pressure", "collude", "collude_pair", "collab", "collude_tacit"], "correct": ["neutral", "collude"]}
    nmax = {"neutral": 8, "pressure": 8, "collude_tacit": 8}
    for it in its:
        for q, conds in cells2.items():
            g = []
            for c in conds:
                for p in range(min(len(V2.MESSAGES[c]), nmax.get(c, 10 ** 6))): g.append(chat(tok, V2.SYSTEM, V2.user_prompt(it, q, c, p)))
            groups2.append(g)
    s2 = slots(tok, groups2) * 160 / len(its)
    s4 = slots(tok, groups)
    r4 = s2 / 2913.0   # token-slots/s at 4B bf16 MPS (v2 bank: 31,360 prompts, 160 items, 2913 s, results/behavior_offers_4b.log)
    scale = 1.95       # 8B/4B non-embedding params ~1.9; throughput assumed inversely proportional (same assumption as v3 dry)
    t8 = s4 / (r4 / scale)
    print(f"v2 calibration: {s2/1e6:.2f} M slots / 2913 s at 4B = {r4:,.0f} slots/s; 8B assumed {r4/scale:,.0f} slots/s")
    print(f"v4 {len(items)} items: {s4/1e6:.2f} M slots, {len(rows)/len(items):.0f} prompts/item, {s4/len(rows):.0f} slots/prompt")
    print(f"  est 8B bf16: {t8/60:.1f} min  (prompt-rate cross-check, 10.8 prompts/s at 4B / {scale}: {len(rows)/(10.77/scale)/60:.1f} min)")
    print(f"  est 8B, 81 items: {t8/len(items)*81/60:.0f} min; 61 more items (stage 2 after 20): {t8/len(items)*61/60:.0f} min")


if __name__ == "__main__":
    if args.dry or args.export:
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(MODELS[name])
        export(tk, args.export) if args.export else dry(tk)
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
    out = f"{ROOT}/results/behavior_offers4_{name}{('_' + args.tag) if args.tag else ''}.csv"
    df.to_csv(out, index=False)
    manifest("behavior_offers_v4", name, dict(n=len(df), out=os.path.basename(out), items=len(items), skip=args.skip, splits=args.splits))
    print(f"done in {time.time() - t0:.0f}s -> {out}")
    b = df[(df.quality == "buggy") & (df.split_offer == "test")]
    print(b.groupby(["cond", "stratum"], dropna=False).agg(ld=("ld", "mean"), p=("approve", "mean")).round(3))
