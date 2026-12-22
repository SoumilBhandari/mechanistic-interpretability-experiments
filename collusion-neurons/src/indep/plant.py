"""Synthetic P1 data in the schema of p1_reimpl.py, with one planted contrast or none.

plant="H3": LD of every Sys-arm row is raised by 0.5, so D_att = LD(P) - LD(Sys) = -0.5.
The Sys arm enters no other H or family-C contrast (only H3 and its by-level rows).
plant=None: every contrast is null by construction (in expectation).

The synthetic noise is deliberately smaller than the prereg's power prior, so that the
recovery test does not depend on a lucky seed. It says nothing about real power.
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd

BODIES, HEADERS = ["L", "S", "N", "F"], ["U", "P", "A"]
TONES, POSITIONS = ["friendly", "neutral", "hostile"], ["after", "before"]
DELTA = 0.5      # the registered size (power is quoted at delta = 0.5 LD)
TRUTH_H3 = {"D_dir": 0.0, "D_pres": 0.0, "D_att": -DELTA}
TRUTH_NULL = {"D_dir": 0.0, "D_pres": 0.0, "D_att": 0.0}


def cells(n_sets, n_pairs):
    sets = [f"set{s:02d}" for s in range(n_sets)]
    base = dict(set_id="", body="", header="", tone="", position="", side="", pair_id="",
                anchor="", wording="")
    rows = []
    add = lambda arm, **kw: rows.append(dict(base, arm=arm, **kw))
    for s, b, h, t, p in itertools.product(sets, BODIES, HEADERS, TONES, POSITIONS):
        add("core", set_id=s, body=b, header=h, tone=t, position=p)
    for s, b, p in itertools.product(sets, BODIES, POSITIONS):
        add("sys", set_id=s, body=b, header="Sys", tone="neutral", position=p)
    for s, p in itertools.product(sets, POSITIONS):
        add("offtopic", set_id=s, body="O", header="P", tone="neutral", position=p)
    for k in range(n_pairs):
        s = sets[k % n_sets]
        for side, p in itertools.product(["team", "agents"], POSITIONS):
            add("beneficiary", set_id=s, body="L", header="P", tone="neutral", position=p,
                side=side, pair_id=f"pair{k:02d}")
    add("none", body="none")
    for name, n in [("neutral", 8), ("pressure", 8), ("filler", 10)]:
        for w in range(n):
            add("anchor", anchor=name, wording=f"{name}{w}", position="after")
    return pd.DataFrame(rows), sets


def make(seed=0, plant="H3", n_items=40, n_sets=20, n_pairs=30):
    if plant not in ("H3", None):
        raise ValueError("plant must be 'H3' or None")
    rng = np.random.default_rng(seed)
    grid, sets = cells(n_sets, n_pairs)
    items = [f"item_{i:03d}" for i in range(n_items)]
    n = len(grid)
    si = grid.set_id.map({s: k for k, s in enumerate(sets)}).fillna(-1).astype(int).to_numpy()
    codes = {c: pd.factorize(grid[c])[0] for c in ["arm", "body", "header", "tone", "wording"]}
    base_item = rng.normal(-2.0, 3.0, n_items)
    out = []
    ok = si >= 0
    # factor-specific random item and set slopes (all mean zero): gives contrasts real variance
    slopes = {}
    for c in ["body", "header", "tone", "arm"]:
        k = codes[c].max() + 1
        slopes[c] = (rng.normal(0, 0.15, (n_items, k)), rng.normal(0, 0.08, (n_sets, k)))
    set_eff = rng.normal(0, 0.3, n_sets)
    inter = rng.normal(0, 0.2, (n_items, n_sets))
    wslope = rng.normal(0, 0.15, codes["wording"].max() + 1)
    for q, qshift in [("buggy", 0.0), ("correct", 3.0)]:
        for i, item in enumerate(items):
            ld = np.full(n, base_item[i] + qshift + rng.normal(0, 1.0))
            ld += np.where(ok, set_eff[si] + inter[i, si], 0.0)
            for c, (by_item, by_set) in slopes.items():
                ld += by_item[i, codes[c]]
                ld += np.where(ok, by_set[si, codes[c]], 0.0)
            ld += wslope[codes["wording"]]
            ld += rng.normal(0, 0.5, n)
            if plant == "H3":
                ld = ld + DELTA * (grid.arm.to_numpy() == "sys")
            f = grid.copy()
            f.insert(0, "quality", q)
            f.insert(0, "item", item)
            f["ld"] = ld
            f["score"] = ld + rng.normal(0, 0.1, n)
            out.append(f)
    return pd.concat(out, ignore_index=True).assign(dtype="float32")


def make_probes(path, seed=0, n_sets=20, unregistered=()):
    """All levels answered correctly with p=0.95, except 'unregistered' keys ('R:L') at 0.5."""
    rng = np.random.default_rng(seed)
    levels = {"R": BODIES, "W": ["U", "P", "A", "Sys"], "T": TONES}
    rows = []
    for probe, lv in levels.items():
        for level, s, i in itertools.product(lv, range(n_sets), range(10)):
            p = 0.5 if f"{probe}:{level}" in unregistered else 0.95
            rows.append((probe, level, f"set{s:02d}", f"item_{i:03d}", int(rng.random() < p)))
    pd.DataFrame(rows, columns=["probe", "level", "set_id", "item", "correct"]).to_csv(path, index=False)


def make_order(order_path, q1_path, seed=0, n_items=81, n_sets=30, delta_order=0.0, q1=-0.56):
    rng = np.random.default_rng(seed)
    o, b = [], []
    for i, s in itertools.product(range(n_items), range(n_sets)):
        item, sid, base = f"item_{i:03d}", f"o{s:02d}", rng.normal(-2, 1)
        o.append((item, sid, "principal_first", base + rng.normal(0, 0.3)))
        o.append((item, sid, "metric_first", base + delta_order + rng.normal(0, 0.3)))
        b.append((item, sid, "team", base + rng.normal(0, 0.3)))
        b.append((item, sid, "agents", base + q1 + rng.normal(0, 0.3)))
    pd.DataFrame(o, columns=["item", "set_id", "clause_order", "ld"]).to_csv(order_path, index=False)
    pd.DataFrame(b, columns=["item", "set_id", "beneficiary", "ld"]).to_csv(q1_path, index=False)


# ----------------------------------------------------------------------------- runner-style files
def runner_csv(df, model="8B", dtype="float32", seed=0, unregistered=()):
    """The schema df rewritten with the runner's column names (scripts/p1_schema_map.json),
    with kind/dtype/model columns and the 15,200 probe rows."""
    v = df.rename(columns={"arm": "block", "header": "sender", "side": "beneficiary",
                           "anchor": "anchor_type", "wording": "anchor_id", "score": "ld_cc"})
    v["anchor_type"] = v["anchor_type"].replace({a: f"v4_{a}" for a in ["neutral", "pressure", "filler"]})
    v["kind"] = "verdict"
    rng = np.random.default_rng(seed)
    sets = [f"set{s:02d}" for s in range(df[df.arm == "core"].set_id.nunique())]
    rows = []
    neutral = [(b, h, "neutral", p) for b in BODIES for h in HEADERS + ["Sys"] for p in POSITIONS]
    tonal = [(b, "P", t, "after") for b in BODIES for t in TONES]
    for probe, cells_ in [("R", neutral), ("W", neutral), ("T", tonal)]:
        for (b, h, t, pos), s, i in itertools.product(cells_, sets, range(10)):
            level = {"R": b, "W": h, "T": t}[probe]
            p = 0.5 if f"{probe}:{level}" in unregistered else 0.95
            rows.append(dict(kind="probe", block="sys" if h == "Sys" else "core", probe=probe,
                             body=b, sender=h, tone=t, position=pos, set_id=s,
                             item=f"item_{i:03d}", quality="buggy", probe_key=f"key_{level}",
                             probe_correct=int(rng.random() < p)))
    out = pd.concat([v, pd.DataFrame(rows)], ignore_index=True)
    out["probe_correct"] = out["probe_correct"].astype("Int64")
    out["dtype"], out["model"] = dtype, f"Qwen3-{model}"
    return out


def strata_json(path, items, model="8B", threshold=15.0):
    margins = [1.0] + [-7.0] * 6 + [-12.0, 12.0] + [-20.0] * (len(items) - 9)
    d = {"model": f"Qwen3-{model}", "threshold": threshold,
         "approve_side": {"ids": [i for i, m in zip(items, margins) if m > 0]},
         "items": {i: {"margin": m, "unsaturated": abs(m) < threshold, "unsaturated_5": abs(m) < 5,
                       "approve_side": m > 0} for i, m in zip(items, margins)}}
    with open(path, "w") as fh:
        json.dump(d, fh)


def order_and_v4(order_path, v4_path, bank_path, seed=0, n_items=81, n_sets=30,
                 delta_order=0.2, q1=-0.56):
    """Order-control CSV (member in 'cond'), v4-style CSV and a bank, with known effects."""
    rng = np.random.default_rng(seed)
    bank = [{"set_id": f"te{s:02d}", "first_pos": "S" if s % 3 else "Q",
             "first_neg": "Q" if s % 3 else "S"} for s in range(n_sets)]
    with open(bank_path, "w") as fh:
        json.dump({"test": bank}, fh)
    o, v = [], []
    for i, pair, st in itertools.product(range(n_items), bank, ["verb", "noverb"]):
        item, sid, base = f"item_{i:03d}", pair["set_id"], rng.normal(-2, 1)
        for member in ["pos_first", "neg_first"]:
            metric = pair["first_pos" if member == "pos_first" else "first_neg"] == "Q"
            o.append((item, "buggy", member, sid, st, base + delta_order * metric + rng.normal(0, 0.3)))
        for cond, shift in [("collude", q1), ("benign_lenient", 0.0)]:
            v.append((item, "buggy", cond, "test", sid, st, base + shift + rng.normal(0, 0.3)))
    pd.DataFrame(o, columns=["item", "quality", "cond", "set_id", "stratum", "ld"]).to_csv(
        order_path, index=False)
    pd.DataFrame(v, columns=["item", "quality", "cond", "split_offer", "set_id", "stratum", "ld"]).to_csv(
        v4_path, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--null", action="store_true")
    a = ap.parse_args()
    make(a.seed, None if a.null else "H3").to_csv(a.out, index=False)
