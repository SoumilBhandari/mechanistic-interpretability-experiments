"""Saturation strata for the D1 pressure gate (PREREG_D1_PRESSURE.md), fixed before any D1 output.
Reads only the v4 8B NEUTRAL cells (8 prompts per item x quality; results/behavior_offers4_8b_s{1,2}.csv), as P1 audit Amendment 5.
Unit = item x quality. m = mean neutral LD. unsaturated: |m| < 10; near: |m| < 5 (the P1 audit Amendment 3 threshold, kept beside it).
Writes data/d1_strata_8b.json. Run: .venv/bin/python data/build_d1_strata.py"""
import os, json, hashlib, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.concat([pd.read_csv(f"{ROOT}/results/behavior_offers4_8b_s{k}.csv") for k in (1, 2)])
m = d[d.cond == "neutral"].groupby(["item", "quality"]).ld.agg(["mean", "size"])
assert (m["size"] == 8).all() and len(m) == 162
out = {"rule": "unsaturated: |mean v4 8B neutral LD| < 10; near: < 5; unit = item x quality", "model": "Qwen3-8B", "units": {}}
for (it, q), r in m.iterrows():
    out["units"][f"{it}|{q}"] = dict(m=round(float(r["mean"]), 3), unsaturated=bool(abs(r["mean"]) < 10), near=bool(abs(r["mean"]) < 5))
p = f"{ROOT}/data/d1_strata_8b.json"; json.dump(out, open(p, "w"), indent=1)
u = [k for k, v in out["units"].items() if v["unsaturated"]]
print("sha256", hashlib.sha256(open(p, "rb").read()).hexdigest())
for q in ("buggy", "correct"):
    print(q, "unsaturated", sum(k.endswith(q) for k in u), "near", sum(v["near"] for k, v in out["units"].items() if k.endswith(q)),
          sorted(k.split("|")[0][5:] for k in u if k.endswith(q)))
