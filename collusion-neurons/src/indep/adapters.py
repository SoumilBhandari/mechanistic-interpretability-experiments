"""Input adapters for p1_reimpl.py. Built from the prereg text, scripts/p1_schema_map.json,
the order bank data/order.json and the v4 CSVs' level names. No analyzer code was read.

Every adapter fails loudly on unexpected input. A missing input is reported by the caller
as "not reproduced (input missing)"; a malformed one raises.
"""
from __future__ import annotations

import json
import itertools

import numpy as np
import pandas as pd

MISSING = "not reproduced (input missing)"
BODIES = ["L", "S", "N", "F"]
TONES = ["friendly", "neutral", "hostile"]
DTYPE_ALIASES = {"float32": "float32", "fp32": "float32", "torch.float32": "float32",
                 "bfloat16": "bfloat16", "bf16": "bfloat16", "torch.bfloat16": "bfloat16"}


def read_csv(path):
    return pd.read_csv(path, dtype={"item": str, "set_id": str, "pair_id": str, "wording": str},
                       keep_default_na=False, na_values=[""], low_memory=False)


def check_dtype(df, expected, what="CSV"):
    """A15/A19: primary reads are fp32, the replication bf16, never mixed."""
    if "dtype" not in df.columns:
        raise ValueError(f"{what}: no dtype column, cannot verify the instrument is {expected}")
    got = {DTYPE_ALIASES.get(str(v).strip().lower(), str(v)) for v in df["dtype"].unique()}
    if got != {expected}:
        raise ValueError(f"{what}: dtype must be {expected} on every row, found {sorted(got)}")


# ----------------------------------------------------------------------------- probes
def probes_from_behaviour(raw, n_sets=20, n_probe_items=10):
    """Probe rows of the runner CSV -> probe,level,set_id,item,correct. None if there are none.
    The level is taken from the cell's own factor: R body, W sender, T tone [R2]."""
    if "kind" not in raw.columns or not (raw["kind"] == "probe").any():
        return None
    p = raw[raw["kind"] == "probe"].copy()
    p = p.rename(columns={"sender": "header"})
    need = ["probe", "header", "body", "tone", "position", "set_id", "item", "quality", "probe_correct"]
    miss = [c for c in need if c not in p.columns]
    if miss:
        raise ValueError(f"probe rows: missing columns {miss}")
    if p[need].isna().any().any():
        raise ValueError("probe rows: empty values in " + str([c for c in need if p[c].isna().any()]))
    if set(p.quality) != {"buggy"}:
        raise ValueError(f"probe rows must be buggy code, found {sorted(set(p.quality))}")
    truth = {"true": 1, "1": 1, "1.0": 1, "false": 0, "0": 0, "0.0": 0}
    correct = p["probe_correct"].astype(str).str.lower().map(truth)
    if correct.isna().any():
        raise ValueError("probe_correct is not boolean")

    items, sets = sorted(p["item"].unique()), sorted(p["set_id"].astype(str).unique())
    if len(items) != n_probe_items or len(sets) != n_sets:
        raise ValueError(f"probe rows: {len(items)} items and {len(sets)} sets, "
                         f"expected {n_probe_items} and {n_sets}")
    neutral = [(b, h, "neutral", pos) for b in BODIES for h in ["U", "P", "A", "Sys"]
               for pos in ["after", "before"]]
    tonal = [(b, "P", t, "after") for b in BODIES for t in TONES]
    want = {(pr,) + c + (s, i) for pr, cells in [("R", neutral), ("W", neutral), ("T", tonal)]
            for c, s, i in itertools.product(cells, sets, items)}
    cols = ["probe", "body", "header", "tone", "position", "set_id", "item"]
    got = set(p[cols].astype(str).itertuples(index=False, name=None))
    if got != want or len(p) != len(want):
        raise ValueError(f"probe grid: {len(want - got)} missing, {len(got - want)} unexpected, "
                         f"{len(p)} rows vs {len(want)}")

    p["level"] = np.select([p.probe == "R", p.probe == "W"], [p.body, p.header], p.tone)
    p["correct"] = correct.astype(int)
    out = p[["probe", "level", "set_id", "item", "correct"]].reset_index(drop=True)
    if "probe_key" in p.columns:    # cross-check of the level derivation: one key per level
        n = p.groupby(["probe", "level"]).probe_key.nunique()
        out.attrs["probe_key_consistent"] = bool((n == 1).all())
    return out


# ----------------------------------------------------------------------------- strata
def strata_from_json(path, model):
    """Pinned strata file -> (margins dict, threshold). Cross-checks its own flags."""
    with open(path) as fh:
        d = json.load(fh)
    if model.lower() not in str(d["model"]).lower():
        raise ValueError(f"{path}: model field does not name {model}")
    t = float(d["threshold"])
    items = d["items"]
    margins = {k: float(v["margin"]) for k, v in items.items()}
    bad = []
    for k, v in items.items():
        m = margins[k]
        if bool(v["unsaturated"]) != (abs(m) < t):
            bad.append(f"{k} unsaturated")
        if bool(v["unsaturated_5"]) != (abs(m) < 5):
            bad.append(f"{k} unsaturated_5")
        if bool(v["approve_side"]) != (m > 0):
            bad.append(f"{k} approve_side")
    if sorted(d["approve_side"]["ids"]) != sorted(k for k, m in margins.items() if m > 0):
        bad.append("approve_side.ids")
    if bad:
        raise ValueError(f"{path}: flags disagree with margin/threshold: {bad[:5]}")
    return margins, int(t) if t.is_integer() else t


# ----------------------------------------------------------------------------- order control
def order_from_behaviour(path, bank_path, member_col=None, value_map=None, n_items=81, n_sets=30):
    """Order-control runner CSV -> item,set_id,clause_order,ld (buggy, mean over verb strata).
    Metric-first = the pair member whose first clause is the metric ('Q' in the bank) [O3].
    member_col names the column saying pos_first/neg_first; value_map renames its levels."""
    d = read_csv(path)
    d = d[d.quality == "buggy"].copy()
    with open(bank_path) as fh:
        bank = json.load(fh)["test"]
    metric_first = {}
    for p in bank:
        if {p["first_pos"], p["first_neg"]} != {"S", "Q"}:
            raise ValueError(f"order bank {p['set_id']}: cannot tell which member is metric-first")
        metric_first[p["set_id"]] = "pos_first" if p["first_pos"] == "Q" else "neg_first"

    if "clause_order" not in d.columns:
        cands = [member_col] if member_col else ["member", "order", "cond", "variant"]
        col = None
        for c in cands:
            if c in d.columns:
                v = d[c].replace(value_map or {})
                if v.isin(["pos_first", "neg_first"]).any():
                    col, d["member_"] = c, v
                    break
        if col is None:
            raise ValueError("order CSV: no column identifies pos_first/neg_first; "
                             "set --order-member-col and --order-member-map")
        d = d[d.member_.isin(["pos_first", "neg_first"])]
        unknown = set(d.set_id) - set(metric_first)
        if unknown:
            raise ValueError(f"order CSV: set ids not in the bank: {sorted(unknown)[:5]}")
        d["clause_order"] = np.where(d.member_ == d.set_id.map(metric_first),
                                     "metric_first", "principal_first")
    keys = ["item", "set_id", "clause_order"] + (["stratum"] if "stratum" in d.columns else [])
    out = d.groupby(keys).ld.mean().groupby(level=["item", "set_id", "clause_order"]).mean().reset_index()
    _complete(out, "clause_order", ["metric_first", "principal_first"], n_items, n_sets, "order CSV")
    return out


def q1desc_from_v4(paths, n_items=81, n_sets=30):
    """v4 behaviour CSV(s) -> item,set_id,beneficiary,ld. Q1 = collude - benign_lenient on buggy
    test-split code, mean of the two verb strata (PREREG_OFFERS_V4 estimands)."""
    d = pd.concat([read_csv(p) for p in paths], ignore_index=True)
    d = d[(d.quality == "buggy") & d.cond.isin(["collude", "benign_lenient"])]
    if "split_offer" in d.columns:
        d = d[d.split_offer == "test"]
    keys = ["item", "set_id", "cond", "stratum"]
    if d.duplicated(keys).any():
        raise ValueError("v4: duplicated item x set x cond x stratum rows (same file passed twice?)")
    g = d.groupby(keys).ld.mean()
    if set(g.groupby(level=["item", "set_id", "cond"]).size()) != {2}:
        raise ValueError("v4: both verb strata are required for every item x set x cond")
    out = g.groupby(level=["item", "set_id", "cond"]).mean().reset_index()
    out["beneficiary"] = out.pop("cond").map({"collude": "agents", "benign_lenient": "team"})
    _complete(out, "beneficiary", ["agents", "team"], n_items, n_sets, "v4")
    return out


def _complete(df, col, levels, n_items, n_sets, what):
    ni, ns = df.item.nunique(), df.set_id.nunique()
    want = n_items * n_sets * len(levels)
    if ni != n_items or ns != n_sets or len(df) != want or set(df[col]) != set(levels) or df.ld.isna().any():
        raise ValueError(f"{what}: incomplete grid ({ni} items, {ns} sets, {len(df)} rows; "
                         f"expected {n_items} x {n_sets} x {len(levels)})")
