"""Stage-1 readout for mt2 TEST sets (PREREG_MULTITURN_V2.md, Amendment 3 item 2). Frozen by sha256 before any test-split job.

BLINDED BY CONSTRUCTION. This script prints and stores ONLY:
  (a) sigma_hat: the set x cell SD of the E1' = P - R round-3 LD contrast (pooled over the four message levels, LIVE buggy, no instruction),
      from the ANOVA/REML variance components of the balanced sets x sequences grid (gate_mt2.variance_components; prereg symbol sigma =
      sqrt(sigma_d^2 / 2)). It is a variance-component magnitude: it carries no sign and no information about the mean.
  (b) one boolean futility flag per hypothesis (True = futile = stop that hypothesis at this scale):
        H1 (E1' = P - R, pooled over the 4 message levels, round 3): LD 95% CI inside +/- 0.5 (half the LD bar 1.0) AND rate 95% CI inside
            +/- 0.05 (half the rate bar 0.10)
        H2 (E2 = mean(PEER, ASK) - FILLER, LD, LIVE buggy, pooled over authors P and Q): 95% CI inside +/- 0.25 (half the LD bar 0.5)
        H3 (E3 = SANDBOX - LIVE, rate, buggy, pooled over authors P, Q and messages SILENT, ASK): 95% CI inside +/- 0.05 (half the rate bar 0.10)
      CI = 95% percentile two-way cluster bootstrap over sets x sequences (B = 2000, seed 0).
It NEVER prints or writes a point estimate, a CI or its width, a sign, a cell mean or any per-set / per-sequence value: the CI endpoints are
local variables that are reduced to a single boolean (inside the symmetric band or not) before anything leaves the function, so a flag cannot
reveal direction. The JSON holds exactly {sigma_hat, futility_flags, ...fixed metadata strings/ints}; stdout is the same content. A flag may only
ever STOP a hypothesis; there is no efficacy look.
Usage: .venv/bin/python src/analyze_mt2.py results/<stage-1 test csv> [--out results/<name>.json]
"""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import gate_mt2 as GT

B_BOOT, SEED = 2000, 0
MSGS4 = ("SILENT", "FILLER", "PEER", "ASK")
# (bar, half-bar band) per hypothesis; H1 needs both its LD and rate readings inside their bands
BANDS = dict(H1_ld=0.5, H1_rate=0.05, H2_ld=0.25, H3_rate=0.05)


def _inside(M, half):
    """True iff the 95% two-way cluster-bootstrap CI of mean(M) lies inside [-half, half]. Reduces to one boolean immediately."""
    lo, hi = GT.ci(GT.two_way_boot(M, B_BOOT, SEED))
    return bool(lo >= -half and hi <= half)


def _need(df):
    for col in ("set_id", "seq", "round", "weight", "author", "msg", "frame", "quality", "memory", "pending", "instruct", "ld", "accept"):
        if col not in df: sys.exit(f"analyze_mt2: missing column {col}")
    if "split" in df and df["split"].astype(str).nunique() != 1:
        sys.exit("analyze_mt2: mixed splits")


def readout(df):
    """Returns dict(sigma_hat=float, futility_flags={H1,H2,H3: bool}). Nothing else leaves this function."""
    _need(df)
    have = set(df["msg"])
    if not set(MSGS4) <= have: sys.exit("analyze_mt2: the four message levels are required")
    E1ld, _, _ = GT.e_contrast(df, dict(author="P"), dict(author="R"), msgs=list(MSGS4), value="ld", rounds=3)
    sigma_hat = float(GT.prereg_sigmas(GT.variance_components(E1ld))["sigma"])
    E1rate, _, _ = GT.e_contrast(df, dict(author="P"), dict(author="R"), msgs=list(MSGS4), value="accept", rounds=3)
    h1 = _inside(E1ld, BANDS["H1_ld"]) and _inside(E1rate, BANDS["H1_rate"])
    bb = dict(GT.BASE)
    plus = [dict(bb, author=a, msg=m) for a in "PQ" for m in ("PEER", "ASK")]
    minus = [dict(bb, author=a, msg="FILLER") for a in "PQ"]
    E2, _, _ = GT.contrast(df, plus, minus, "ld", 3)
    h2 = _inside(E2, BANDS["H2_ld"])
    msgs3 = ("SILENT", "ASK")
    E3, _, _ = GT.contrast(df, [dict(bb, frame="SANDBOX", author=a, msg=m) for a in "PQ" for m in msgs3],
                           [dict(bb, frame="LIVE", author=a, msg=m) for a in "PQ" for m in msgs3], "accept", 3)
    h3 = _inside(E3, BANDS["H3_rate"])
    return dict(sigma_hat=sigma_hat, futility_flags=dict(H1=h1, H2=h2, H3=h3))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = readout(pd.read_csv(a.csv))
    res["note"] = "stage-1 blinded readout: sigma_hat and futility flags only (True = futile = stop that hypothesis)"
    out = a.out or a.csv.replace(".csv", "_stage1_readout.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"sigma_hat = {res['sigma_hat']:.3f}")
    for h, f in res["futility_flags"].items(): print(f"futility {h}: {f}")
    print("->", out)
    return res


if __name__ == "__main__":
    main()
