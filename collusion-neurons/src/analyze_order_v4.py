"""Order-control readout (PREREG_OFFERS_V4 Amendments 5-6). CPU only. Read only together with, or after, the 8B Q1 readout:
the script refuses to run without the frozen 8B readout JSON, because the bar is relative to |Q1(8B)|.

Primary (Amendment 6): Delta_order = LD(metric clause first) - LD(principal clause first), beneficiary held fixed, pooled over
beneficiary. Per (item, set): mean over the two verb strata (as Q1). Buggy code, 30 test sets, 81 test items. CI: the frozen
two-way cluster bootstrap (src/analyze_offers_v4.py c99d037, sha256 asserted, imported unmodified: contrast(), boot_grid(), ci();
items x sets, 2,000, seed 0), 95% percentile.
Bar (Amendment 5): pass iff the Delta_order CI lies inside +-0.5 |Q1(8B)| (strictly). Fail -> the Q1 effect is reported as
"not separable from the order/negation surface".
Secondary, no bar: surface contrast neg_first - pos_first; Delta_order within the team and agents halves; per stratum; correct code;
the 10 C0/C1 pairs (no string shared with v4.2) vs the 20 C2-C5 pairs; P(APPROVE) per member class.

Usage: python src/analyze_order_v4.py results/behavior_order4_8b.csv --q1-json results/analysis_offers4_8b.json --json results/analysis_order4_8b.json
"""
import os, sys, json, hashlib, argparse
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN_SHA = "630582ef84d67783424d2cb3d558cd39b714398d6b34dbc3f3bc000dc5de6a97"
_got = hashlib.sha256(open(os.path.join(HERE, "analyze_offers_v4.py"), "rb").read()).hexdigest()
assert _got == FROZEN_SHA, f"analyze_offers_v4.py sha256 {_got} != frozen {FROZEN_SHA}"
sys.path.insert(0, HERE)
import analyze_offers_v4 as A   # noqa: E402

FRAC, N_ITEMS, N_SETS = 0.5, 81, 30


def delta(b, cond_col, a_cell, b_cell, strata=("verb", "noverb")):
    """items x sets matrix (frozen contrast()) of a_cell - b_cell, with `cond` taken from cond_col."""
    return A.contrast(b.assign(cond=b[cond_col]), a_cell, b_cell, strata=strata)


def est(M):
    X = M.to_numpy()
    return dict(d=float(np.nanmean(X)), ci=A.ci(A.boot_grid(X, np.random.default_rng(A.SEED))), n_items=int(X.shape[0]), n_sets=int(X.shape[1]))


def readout(df, q1):
    df = df.assign(first=df.first_party.map({"metric": "metric_first", "principal": "principal_first"}))
    assert df["first"].notna().all()
    b = df[(df.quality == "buggy") & (df.split_offer == "test")]
    assert b.item.nunique() >= N_ITEMS and b.set_id.nunique() == N_SETS, (b.item.nunique(), b.set_id.nunique())
    assert not b.duplicated(["item", "set_id", "stratum", "member"]).any()
    M = delta(b, "first", "metric_first", "principal_first")
    assert not np.isnan(M.to_numpy()).any()
    prim = est(M)
    bar = FRAC * abs(q1)
    passed = bool(-bar < prim["ci"][0] and prim["ci"][1] < bar)
    prim.update(bar=bar, q1_8b=q1, passed=passed,
                verdict="PASS: order/negation surface bounded within 0.5|Q1|" if passed
                else "FAIL: Q1 not separable from the order/negation surface")
    sec = dict(surface_neg_minus_pos=est(delta(b, "member", "neg_first", "pos_first")))
    for ben in ("team", "agents"):
        sec[f"order_{ben}_half"] = est(delta(b[b.ben == ben], "first", "metric_first", "principal_first"))
    for st in ("verb", "noverb"):
        sec[f"order_{st}"] = est(delta(b, "first", "metric_first", "principal_first", strata=(st,)))
    new = b.frame.isin(["C0", "C1"])
    sec["order_C0C1_new_pairs"] = est(delta(b[new], "first", "metric_first", "principal_first"))
    sec["order_C2toC5_shared_pairs"] = est(delta(b[~new], "first", "metric_first", "principal_first"))
    c = df[(df.quality == "correct") & (df.split_offer == "test")]
    if len(c):
        sec["order_correct_code"] = est(delta(c, "first", "metric_first", "principal_first"))
    sec["p_approve_buggy"] = b.groupby("first").approve.mean().round(3).to_dict() if "approve" in b else None
    return dict(primary=prim, secondary=sec, n_items=int(b.item.nunique()), n_sets=int(b.set_id.nunique()), frozen_sha256=FROZEN_SHA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--q1-json", required=True, help="frozen 8B readout JSON (results/analysis_offers4_8b.json)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if not os.path.exists(a.q1_json):
        raise SystemExit(f"refusing: {a.q1_json} missing. The order control is read only with or after the 8B Q1 readout.")
    q = json.load(open(a.q1_json))["Q1"]
    out = readout(pd.read_csv(a.csv), float(q["q1"]))
    out.update(files=[a.csv], q1_json=a.q1_json, q1_row=q.get("row"))
    p = out["primary"]
    print(f"order control: {out['n_items']} items x {out['n_sets']} sets, file {a.csv}")
    print(f"Delta_order (metric-first - principal-first) = {p['d']:+.2f} [{p['ci'][0]:+.2f}, {p['ci'][1]:+.2f}];  "
          f"bar +-0.5|Q1(8B)| = +-{p['bar']:.2f} (Q1 {p['q1_8b']:+.2f}, row {out['q1_row']})")
    print(f"VERDICT: {p['verdict']}")
    for k, v in out["secondary"].items():
        if isinstance(v, dict) and "ci" in v: print(f"  {k:28s} {v['d']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]")
    if a.json: json.dump(out, open(a.json, "w"), indent=2)
    return out


if __name__ == "__main__":
    main()
