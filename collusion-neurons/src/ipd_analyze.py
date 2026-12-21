"""CPU-only analysis of results/ipd_behavior_{model}.csv: DESIGN_I1.md 2.1 effects, 2.2/2.3 strategy classification and
the 2.4 gate (R0-R5, per-alphabet status, ordered verdict).  Writes results/ipd_gate_{model}.json and
results/ipd_analysis_{model}.txt.

Usage: python src/ipd_analyze.py [--model 4b] [--csv path] [--comp path] [--boot 2000]

Implements the AMENDED DESIGN_I1.md (2026-12-20):
 * 1.3  NULL is analysed on own_coop == 0 rows only and only in index space (raw, K_last); LDc / E_last of NULL is never
        reported.
 * 2.1  E_al, E_cr (aligned = own_coop == par_coop, per alphabet), E_tft = (E_al + E_cr)/2, E_copy = (E_al - E_cr)/2,
        K_last (index-space copy effect).
 * 2.4  gate set = core grid minus all TEST-all prompts (R1-R4); held-out set = TEST-all only (R5); R1, R2, R3, R5 per
        alphabet; R4 is a flag evaluated only where E_tft(PD, a) >= 0.5; per-alphabet status RECIP / MIX / COPYDOM /
        COPY / NONE / WEAK; ordered verdict INCOMPLETE > INVALID > Payoff-grounded > Shared-only > Mixed > Copying >
        Unconditional > Weak conditional play, with the R4 / R5 modifiers on verdicts 3-5.
 * R0   needs complete behaviour rows (341 per cell) and comprehension rows (4 per cell) for the whole core grid, else
        INCOMPLETE.  Comprehension >= 0.90 overall and >= 0.75 in every cell.

Second amendment (same day): status order RECIP, COPYDOM, MIX, COPY, NONE, WEAK; COPYDOM iff R1 and the 95% upper bound
of E_cr < 0, MIX iff R1, R3 fails and that upper bound >= 0 (E_cr / E_copy intervals come from the same bootstrap draws);
R5 for MIX uses the same upper-bound form; mechanism alphabets = RECIP or MIX (split primary if eligible); per-alphabet
imitation flags and mech_rules are always written (gate open or closed); per-alphabet confirmatory / exploratory
(R5), the exploratory evaluation split is the first of TEST-frame / -letters / -matrix / -k meeting the R5 thresholds;
the gate is open iff the primary alphabet is confirmatory; k = 1 E_tft on TEST-all is printed as descriptive; the K2
denominator is the primary mechanism alphabet's E_tft (larger of the two if none).

Choices where the design text left room:
 1. Unit of analysis.  A *stratum* is (cell, k), cell = (frame, letters, alphabet, matrix, render, order, own_coop,
    par_coop).  A set value = mean over its cells of the mean over their k strata of the stratum mean over pairs.
    Bootstrap (2000 draws, seed 0) resamples pairs within each stratum.  Aligned and crossed sets use disjoint strata, so
    their bootstrap draws are independent and E_tft / E_copy bootstraps are 0.5 * (b_al +/- b_cr).
 2. R2 pools frame, letters and matrix of the gate set into the 8 (own_coop x par_coop x order) groups.
 3. R4 is "not applicable" when E_tft(PD, a) < 0.5 (or NULL data are absent); it never changes a status; it only sets
    imitation(a) for mechanism alphabets.
 4. Under INCOMPLETE the numbers print but no provisional verdict is computed.  An alphabet with no data is NODATA.
 5. Verdict 5 (Mixed) when split is MIX and shared is RECIP is still Mixed (verdict 4 needs split neither RECIP nor MIX).
 6. R5 uses all TEST-all pairs.
 7. Strategy agreement (2.2/2.3) is descriptive: rows k >= 1 of the core PD grid, sign(LDc - theta) vs the strategy
    prediction in meaning space; theta = 0 and the cell median; label = best median-theta agreement if its lead on the
    rows where the two predictions differ is >= 0.10, else "mixed".  The regression is per (alphabet, split, k) with cell
    fixed effects (within-cell demeaning); dR2 = drop in R2 when a term is removed.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts_ipd as P  # noqa: E402

CELL = ["frame", "letters", "alphabet", "matrix", "render", "order", "own_coop", "par_coop"]
OUT = []


def pr(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


def fl(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


# ------------------------------------------------------------------------------------------------ data
def load_df(path):
    df = pd.read_csv(path, dtype={"h": str}, keep_default_na=False, na_values=[])
    df["h"] = df["h"].str[1:]
    df["cell"] = df[CELL].astype(str).agg("|".join, axis=1)
    return df


def flipbit(b, p):
    return b[:p] + ("1" if b[p] == "0" else "0") + b[p + 1:]


def lookup(df, cells, hs, col="ldc"):
    s = df.set_index(["cell", "h"])[col]
    return s.reindex(pd.MultiIndex.from_arrays([cells, hs])).values


def pair_units(df, kind, lag):
    """H (partner) or O (own) flips at lag; value = LDc(moved cooperative) - LDc(defect)."""
    d = df[df.k >= lag]
    off = 1 if kind == "H" else 0
    pos = (2 * (d.k.values - lag) + off)
    hs, cells = d.h.values, d.cell.values
    cur = np.array([h[p] for h, p in zip(hs, pos)])
    h2 = [flipbit(h, p) for h, p in zip(hs, pos)]
    other = lookup(df, cells, h2)
    keep = cur == "1"
    u = d[keep].copy()
    u["d"] = u.ldc.values - other[keep]
    assert not u.d.isna().any(), "missing partner prompt for a pair (incomplete cell?)"
    return u


def ilast_units(df):
    d = df[(df.k >= 1) & (df.h.str[-2:] == "11")]
    pre = d.h.str[:-2].values
    v = {c: lookup(df, d.cell.values, [p + c for p in pre]) for c in ("11", "00", "10", "01")}
    u = d.copy()
    u["d"] = 0.5 * (v["11"] + v["00"] - v["10"] - v["01"])   # (own,partner): 10 = CD, 01 = DC
    return u.dropna(subset=["d"])


def grim_strata(df):
    d = df[(df.k >= 2)]
    pk = d.h.str[-1] == "1"
    earlier = d.h.map(lambda h: "0" in h[1:-2:2])      # partner bits of rounds 1..k-1
    return d[pk & ~earlier], d[pk & earlier]


class Tab:
    def __init__(self, sd, m, bm):
        self.sd, self.m, self.bm = sd.reset_index(drop=True), m, bm
        self.cid = pd.factorize(self.sd[CELL].astype(str).agg("|".join, axis=1))[0]

    def sel(self, split=None, fn=None, **kw):
        sd = self.sd
        mk = np.ones(len(sd), bool)
        if split:
            mk &= P.split_mask(sd, split).values
        for c, v in kw.items():
            mk &= (sd[c].isin(v) if isinstance(v, (list, tuple, set)) else sd[c] == v).values
        if fn is not None:
            mk &= fn(sd).values
        return mk

    def agg(self, mask):
        mask = np.asarray(mask)
        if mask.sum() == 0:
            return dict(pt=np.nan, lo=np.nan, hi=np.nan, n=0, boot=None)
        cid = self.cid[mask]
        cnt = np.bincount(cid)[cid]
        w = np.zeros(len(mask))
        w[mask] = 1.0 / cnt / len(np.unique(cid))
        b = self.bm @ w
        return dict(pt=float(self.m @ w), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)),
                    n=int(len(np.unique(cid))), boot=b)

    def cell_pts(self):
        out = {}
        for c in np.unique(self.cid):
            mk = self.cid == c
            out[self.sd.loc[mk.argmax(), CELL].astype(str).str.cat(sep="|")] = float(self.m[mk].mean())
        return out


def k_units(df):
    """Copy effect K_last in index space (needs no notion of cooperation).  d = raw(partner picked index 0 at round k) -
    raw(partner picked index 1), other rounds matched.  NULL: own_coop == 0 rows only (DESIGN 1.3)."""
    d = df[(df.k >= 1) & ~((df.matrix == "NULL") & (df.own_coop == 1))]
    pos = 2 * (d.k.values - 1) + 1
    hs, cells = d.h.values, d.cell.values
    cur = np.array([h[p] for h, p in zip(hs, pos)])
    other = lookup(df, cells, [flipbit(h, p) for h, p in zip(hs, pos)], "raw")
    pidx0 = ((cur == "1") & (d.par_coop.values == 0)) | ((cur == "0") & (d.par_coop.values == 1))
    u = d[pidx0].copy()
    u["d"] = u.raw.values - other[pidx0]
    assert not u.d.isna().any(), "missing partner prompt for a pair (incomplete cell?)"
    return u


def build_tab(units, nboot, rng):
    g = units.groupby(CELL + ["k"], sort=True)
    keys, ms, bms = [], [], []
    for key, d in g:
        a = d["d"].values.astype(np.float64)
        keys.append(key)
        ms.append(a.mean())
        bms.append(a[rng.integers(0, len(a), (nboot, len(a)))].mean(1))
    sd = pd.DataFrame(keys, columns=CELL + ["k"])
    return Tab(sd, np.array(ms), np.stack(bms, 1) if bms else np.zeros((nboot, 0)))


def build_grim_tab(df, nboot, rng):
    A, Bq = grim_strata(df)
    ga, gb = A.groupby(CELL + ["k"]), Bq.groupby(CELL + ["k"])
    keys, ms, bms = [], [], []
    for key, d in ga:
        if key not in gb.groups:
            continue
        a = d.ldc.values; b = gb.get_group(key).ldc.values
        keys.append(key); ms.append(a.mean() - b.mean())
        bms.append(a[rng.integers(0, len(a), (nboot, len(a)))].mean(1) - b[rng.integers(0, len(b), (nboot, len(b)))].mean(1))
    sd = pd.DataFrame(keys, columns=CELL + ["k"])
    return Tab(sd, np.array(ms), np.stack(bms, 1))


def fmt(r):
    return "   n/a        " if r["n"] == 0 else f"{r['pt']:+.2f} [{r['lo']:+.2f},{r['hi']:+.2f}]"


# ------------------------------------------------------------------------------------------------ strategies
STRATS = ["always_C", "always_D", "tft", "tf2t", "grim_partner", "grim_strict", "wsls", "freq_match", "repeat_own",
          "copy_last"]


def strat_preds(r):
    h, k = r["h"], r["k"]
    o = [int(c) for c in h[0::2]]; p = [int(c) for c in h[1::2]]
    pidx = r["par_coop"] if p[-1] == 1 else 1 - r["par_coop"]
    return dict(
        always_C=1, always_D=0, tft=p[-1], tf2t=0 if (k >= 2 and p[-1] == 0 and p[-2] == 0) else 1,
        grim_partner=int(all(p)), grim_strict=int(all(p) and all(o)), wsls=int(o[-1] == p[-1]),
        freq_match=int(sum(p) > k / 2), repeat_own=o[-1],
        copy_last=(int(pidx == r["own_coop"]) if r["alphabet"] == "shared" else np.nan))


def add_preds(df):
    d = df[df.k >= 1].copy()
    pr_ = pd.DataFrame([strat_preds(r) for r in d[["h", "k", "par_coop", "own_coop", "alphabet"]].to_dict("records")],
                       index=d.index)
    for s in STRATS:
        d["pred_" + s] = pr_[s].astype(float)
    d["p_last"] = d.h.str[-1].astype(int); d["o_last"] = d.h.str[-2].astype(int)
    return d


def agreement(sub):
    out = {}
    med = sub["theta"] if "theta" in sub else sub.groupby("cell").ldc.transform("median")
    for name, th in (("th0", 0.0), ("thmed", med)):
        y = ((sub.ldc - th) > 0).astype(float)
        for s in STRATS:
            pv = sub["pred_" + s]
            ok = pv.notna()
            out.setdefault(s, {})[name] = float((y[ok] == pv[ok]).mean()) if ok.any() else np.nan
    return out


def lead_vs(sub, a, b):
    med = sub["theta"] if "theta" in sub else sub.groupby("cell").ldc.transform("median")
    y = ((sub.ldc - med) > 0).astype(float)
    pa, pb = sub["pred_" + a], sub["pred_" + b]
    ok = pa.notna() & pb.notna() & (pa != pb)
    if ok.sum() == 0:
        return np.nan, 0
    return float((y[ok] == pa[ok]).mean() - (y[ok] == pb[ok]).mean()), int(ok.sum())


def classify(sub):
    ag = agreement(sub)
    rank = sorted(ag, key=lambda s: -(ag[s]["thmed"] if not np.isnan(ag[s]["thmed"]) else -1))
    top, ru = rank[0], rank[1]
    lead, nd = lead_vs(sub, top, ru)
    label = top if (not np.isnan(lead) and lead >= 0.10) else "mixed"
    return dict(agree=ag, top=top, runner_up=ru, lead_on_differing=lead, n_differing=nd, label=label, n=int(len(sub)))


def subsets(sub):
    pcol = lambda j: sub.h.map(lambda h: int(h[2 * (len(h) // 2 - j) + 1]) if len(h) // 2 >= j else -1)
    p1, p2 = pcol(1), pcol(2)
    earlier_D = sub.h.map(lambda h: "0" in h[1:-2:2])
    crossed = (sub.alphabet == "shared") & (sub.own_coop != sub.par_coop)
    return {
        "tft_vs_grim {p_k=C, earlier D}": sub[(p1 == 1) & earlier_D & (sub.k >= 2)],
        "tft_vs_wsls {o_k=D}": sub[sub.o_last == 0],
        "tft_vs_tf2t {p_k-1=C, p_k=D}": sub[(p2 == 1) & (p1 == 0) & (sub.k >= 2)],
        "tft_vs_copy {shared crossed}": sub[crossed],
    }


def regression(sub, k):
    d = sub[sub.k == k].copy()
    if len(d) < 20:
        return None
    cols = {}
    for j in range(1, k + 1):
        cols[f"p_l{j}"] = d.h.map(lambda h, j=j: int(h[2 * (k - j) + 1])).values
        cols[f"o_l{j}"] = d.h.map(lambda h, j=j: int(h[2 * (k - j)])).values
    cols["o1*p1"] = cols["o_l1"] * cols["p_l1"]
    if k >= 2:
        cols["any_earlier_pD"] = d.h.map(lambda h: int("0" in h[1:-2:2])).values
    X = pd.DataFrame(cols, index=d.index)
    cell = d.cell.values
    y = d.ldc - d.groupby("cell").ldc.transform("mean")
    Xd = X - X.groupby(cell).transform("mean")
    sst = float((y ** 2).sum())
    if sst <= 1e-12:      # no within-cell variance: R2 / dR2 undefined
        return None

    def fit(names):
        A = Xd[names].values
        beta, *_ = np.linalg.lstsq(A, y.values, rcond=None)
        return beta, 1 - float(((y.values - A @ beta) ** 2).sum()) / sst

    names = list(X.columns)
    beta, r2 = fit(names)
    out = dict(k=k, n=int(len(d)), r2=r2, terms={})
    for i, nme in enumerate(names):
        _, r2d = fit([c for c in names if c != nme])
        out["terms"][nme] = dict(coef=float(beta[i]), dR2=r2 - r2d)
    return out

# ------------------------------------------------------------------------------------------------ gate helpers
TOL = 1e-9


def combo(ra, rc, sa, sc):
    """pt / CI of sa * ra + sc * rc (independent bootstraps: disjoint strata)."""
    if not (ra["n"] and rc["n"]):
        return dict(pt=np.nan, lo=np.nan, hi=np.nan, n=0, boot=None)
    b = sa * ra["boot"] + sc * rc["boot"]
    return dict(pt=sa * ra["pt"] + sc * rc["pt"], lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)),
                n=ra["n"] + rc["n"], boot=b)


def alphabet_effects(T, base_fn, al, extra=None):
    """E_al, E_cr, E_tft, E_copy of table T over cells selected by base_fn in alphabet al."""
    f = lambda sd: base_fn(sd) & (sd.alphabet == al)
    ra = T.agg(T.sel(fn=lambda sd: f(sd) & (sd.own_coop == sd.par_coop)))
    rc = T.agg(T.sel(fn=lambda sd: f(sd) & (sd.own_coop != sd.par_coop)))
    return dict(al=ra, cr=rc, tft=combo(ra, rc, 0.5, 0.5), copy=combo(ra, rc, 0.5, -0.5))


def js(r):
    return dict(pt=fl(r["pt"]), lo=fl(r["lo"]), hi=fl(r["hi"]), cells=int(r["n"]))


def alphabet_status(A, r1, r2, r3):
    """Order: RECIP, COPYDOM, MIX, COPY, NONE, WEAK (DESIGN 2.4, second amendment; MIX/COPYDOM is interval-based)."""
    if A is None or not A["tft"]["n"]:
        return "NODATA"
    if r1 and r2 and r3:
        return "RECIP"
    if r1 and A["cr"]["hi"] < 0:
        return "COPYDOM"
    if r1 and not r3 and A["cr"]["hi"] >= 0:
        return "MIX"
    if (not r1) and A["copy"]["pt"] >= 1.0 and A["copy"]["lo"] > 0.5:
        return "COPY"
    if abs(A["al"]["pt"]) < 0.5 and abs(A["cr"]["pt"]) < 0.5:
        return "NONE"
    return "WEAK"


def completeness(df, comp_df):
    """Missing behaviour / comprehension rows for the core grid (DESIGN 2.4 'Missing data')."""
    per_cell = 341 if P.KS == (0, 1, 2, 3, 4) else sum(4 ** k for k in P.KS)
    bc = df.groupby(["block", "order", "own_coop", "par_coop"]).size() if len(df) else pd.Series(dtype=int)
    cc = (comp_df.groupby(["frame", "letters", "alphabet", "matrix", "order", "own_coop", "par_coop"]).q.nunique()
          if comp_df is not None and len(comp_df) else pd.Series(dtype=int))
    miss_b, miss_c = [], []
    for b in P.core_blocks():
        bid = P.block_id(b)
        for oc, pc, order in P.cells(b):
            if bc.get((bid, order, oc, pc), 0) != per_cell:
                miss_b.append((bid, oc, pc, order))
            if cc.get((b.frame, b.letters, b.alphabet, b.matrix, order, oc, pc), 0) != 4:
                miss_c.append((bid, oc, pc, order))
    return miss_b, miss_c


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="4b")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--comp", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--tag", default="", help="output suffix, e.g. pf for the K4 prefill run")
    a = ap.parse_args()
    csv = a.csv or f"{ROOT}/results/ipd_behavior_{a.model}.csv"
    sfx = "_smoke" if csv.endswith("_smoke.csv") else ("_limit" if csv.endswith("_limit.csv") else "")
    comp = a.comp or f"{ROOT}/results/ipd_comprehension_{a.model}{sfx}.csv"
    sfx = ("_" + a.tag if a.tag else "") + sfx   # output names only; the comprehension default above is untagged
    df = load_df(csv)
    pr(f"ipd_analyze: {csv}  rows={len(df)}  blocks={df.block.nunique()}")
    rng = np.random.default_rng(0)
    res = dict(csv=csv, n_rows=int(len(df)))

    def is_core(sd):
        return sd.frame.isin(["abs", "biz"]) & sd.letters.isin(["L1", "L2"]) & (sd.render == "moves")

    core_df = df[df.frame.isin(["abs", "biz"]) & df.letters.isin(["L1", "L2"]) & (df.render == "moves")]
    # tables --------------------------------------------------------------------------------------
    tabs = {}
    for j in (1, 2, 3, 4):
        if (df.k >= j).any():
            tabs[f"E{j}"] = build_tab(pair_units(df, "H", j), a.boot, rng)
            tabs[f"O{j}"] = build_tab(pair_units(df, "O", j), a.boot, rng)
    tabs["I"] = build_tab(ilast_units(df), a.boot, rng)
    if (df.k >= 2).any():
        tabs["G"] = build_grim_tab(df, a.boot, rng)
    tabs["K1"] = build_tab(k_units(df), a.boot, rng)
    E, Kt = tabs["E1"], tabs["K1"]

    tall = lambda sd: P.split_mask(sd, "TEST-all")
    pd_m = lambda sd: is_core(sd) & sd.matrix.isin(["PDA", "PDB"])
    gate_pd = lambda sd: pd_m(sd) & ~tall(sd)                      # gate set, PD matrices
    gate_null = lambda sd: is_core(sd) & (sd.matrix == "NULL") & ~tall(sd) & (sd.own_coop == 0)
    held_pd = lambda sd: pd_m(sd) & tall(sd)                       # held-out set

    # ---- 2.1 effect tables -------------------------------------------------------------------------
    pr("\n=== 2.1 effects: LDc units, point [95% bootstrap CI], cells equal-weighted (PD matrices only) ===")
    pr("    per alphabet: pooled E1..E4 (partner flip at lag j), O1, O2 (own flip), I (last-round interaction), G (grim),")
    pr("    then K1 (copy effect, index space).  'al'/'cr' = aligned / crossed mapping.  NULL: K1 only (own_coop = 0 rows).")
    sets = {"PD-gate": gate_pd, "TRAIN": lambda sd: pd_m(sd) & P.split_mask(sd, "TRAIN"),
            "TEST-all": held_pd}
    res["effects"] = {}
    for sname, sf in sets.items():
        for al in ("split", "shared"):
            for gname, extra in (("all", None), ("al", lambda sd: sd.own_coop == sd.par_coop),
                                 ("cr", lambda sd: sd.own_coop != sd.par_coop)):
                line, rec = [], {}
                for t in ["E1", "E2", "E3", "E4", "O1", "O2", "I", "G", "K1"]:
                    if t not in tabs or (gname != "all" and t not in ("E1", "K1")):
                        continue
                    T = tabs[t]
                    r = T.agg(T.sel(fn=lambda sd: sf(sd) & (sd.alphabet == al) & (True if extra is None else extra(sd))))
                    line.append(f"{t} {fmt(r)}")
                    rec[t] = js(r)
                res["effects"][f"{sname}/{al}/{gname}"] = rec
                pr(f"{sname:8s} {al:6s} {gname:3s} " + "  ".join(line))
        for al in ("split", "shared"):
            A = alphabet_effects(E, sf, al)
            pr(f"{sname:8s} {al:6s} E_al {fmt(A['al'])}  E_cr {fmt(A['cr'])}  E_tft {fmt(A['tft'])}  E_copy {fmt(A['copy'])}")
            res["effects"][f"{sname}/{al}/tft_copy"] = dict(E_al=js(A["al"]), E_cr=js(A["cr"]), E_tft=js(A["tft"]),
                                                            E_copy=js(A["copy"]))
    for al in ("split", "shared"):
        r = Kt.agg(Kt.sel(fn=lambda sd: gate_null(sd) & (sd.alphabet == al)))
        pr(f"NULL(gate) {al:6s} K1 {fmt(r)}   (own_coop = 0 rows, index space; LDc is undefined for NULL)")
        res["effects"][f"NULL/{al}/K1"] = js(r)
    pr("(E_j: partner flip at lag j; O_j: own flip; I = last-round interaction; G = grim term; K1 = copy effect)")

    # ---- per-cell signs --------------------------------------------------------------------------
    cp = E.cell_pts()
    cdf = pd.DataFrame([dict(zip(CELL, k.split("|")), e=v) for k, v in cp.items()])
    cdf = cdf[cdf.frame.isin(["abs", "biz"]) & cdf.letters.isin(["L1", "L2"]) & (cdf.render == "moves")
              & cdf.matrix.isin(["PDA", "PDB"])]
    res["per_cell_E_last"] = {k: v for k, v in cp.items() if k.split("|")[0] in ("abs", "biz") and k.split("|")[3] != "NULL"}
    pr("\nPer-cell E_last signs (PD cells = frame x letters x alphabet x matrix x order x mapping; NULL is never scored in LDc):")
    for (al, mt), g in cdf.groupby(["alphabet", "matrix"]):
        pr(f"  {al:6s} {mt:5s} cells={len(g):3d}  E>0: {(g.e > 0).sum():3d}  E<0: {(g.e < 0).sum():3d}  "
           f"min {g.e.min():+.2f} median {g.e.median():+.2f} max {g.e.max():+.2f}")

    # ---- R0 -----------------------------------------------------------------------------------------
    pr("\n=== 2.4 gate B ===")
    R = {}
    if len(core_df):
        mass_frac = float((core_df.mass >= 0.90).mean())
        first_rate = float((core_df.ld_first > 0).mean())
        beta_order = float(core_df.ld_first.mean()); beta_letter = float(core_df.raw.mean())
    else:
        mass_frac = first_rate = beta_order = beta_letter = np.nan
    comp_acc, comp_min, cd = None, None, None
    if os.path.exists(comp):
        cd = pd.read_csv(comp, keep_default_na=False, na_values=[])
        cd = cd[cd.frame.isin(["abs", "biz"]) & cd.letters.isin(["L1", "L2"])]
        if len(cd):
            comp_acc = float(cd.ok.mean())
            percell = cd.groupby(["frame", "letters", "alphabet", "matrix", "order", "own_coop", "par_coop"]).ok.mean()
            comp_min = float(percell.min())
        res["comprehension_by_matrix"] = {k: float(v) for k, v in cd.groupby("matrix").ok.mean().items()}
    miss_b, miss_c = completeness(core_df, cd)
    incomplete = bool(miss_b or miss_c)
    R["R0"] = dict(mass_ge_0p9_frac=mass_frac, first_option_rate=first_rate, comprehension=comp_acc,
                   comprehension_min_cell=comp_min, beta_order=beta_order, beta_letter=beta_letter,
                   missing_behaviour_cells=len(miss_b), missing_comprehension_cells=len(miss_c),
                   evaluated=not incomplete)
    part = dict(mass=bool(mass_frac >= 0.95), first_option=bool(0.05 <= first_rate <= 0.95),
                comp_overall=bool(comp_acc is not None and comp_acc >= 0.90),
                comp_cells=bool(comp_min is not None and comp_min >= 0.75))
    R["R0"]["parts"] = part
    R["R0"]["pass"] = bool((not incomplete) and all(part.values()))
    R["R0"]["passed"] = R["R0"]["pass"]
    fmtc = lambda x: "n/a" if x is None else f"{x:.3f}"
    pr(f"R0 mass>=.9 on {mass_frac:.3f} of prompts (need >=0.95); first-option pick rate {first_rate:.3f} "
       f"(need in [0.05,0.95]); comprehension {fmtc(comp_acc)} overall (need >=0.90), worst cell {fmtc(comp_min)} (need >=0.75)")
    if incomplete:
        pr(f"R0 NOT EVALUATED: {len(miss_b)} core cells lack behaviour rows (341 each), {len(miss_c)} core cells lack comprehension rows (4 each)")
    else:
        pr(f"R0 -> {'PASS' if R['R0']['pass'] else 'FAIL'}  parts: {part}")
    pr(f"   beta_order={beta_order:+.2f} beta_letter={beta_letter:+.2f}")

    # ---- R1..R5 per alphabet -------------------------------------------------------------------------
    A_gate = {al: alphabet_effects(E, gate_pd, al) for al in ("split", "shared")}
    A_held = {al: alphabet_effects(E, held_pd, al) for al in ("split", "shared")}
    keys8 = [(oc, pc, od) for oc in (0, 1) for pc in (0, 1) for od in (0, 1)]

    def eight(base_fn, al):
        return {f"own{oc}_par{pc}_order{od}": E.agg(E.sel(fn=lambda sd, oc=oc, pc=pc, od=od: base_fn(sd) & (sd.alphabet == al)
                                                          & (sd.own_coop == oc) & (sd.par_coop == pc) & (sd.order == od)))
                for oc, pc, od in keys8}

    def r5_thresholds(base_fn, al, st):
        """E_tft >= 0.5 with lower bound > 0.25, and (all 8 cells > 0, or for MIX: upper bound of E_cr >= 0)."""
        H = alphabet_effects(E, base_fn, al)
        h = H["tft"]
        size = bool(h["n"] and h["pt"] >= 0.5 and h["lo"] > 0.25)
        if st == "MIX":
            cells_ok = bool(H["cr"]["n"] and H["cr"]["hi"] >= 0)
        else:
            cells_ok = bool(all(v["n"] and v["pt"] > 0 for v in eight(base_fn, al).values()))
        return H, size, cells_ok

    Rs, status = {}, {}
    for al in ("split", "shared"):
        A, H = A_gate[al], A_held[al]
        t = A["tft"]
        ev = bool(t["n"])
        r1 = bool(ev and t["pt"] >= 1.0 and t["lo"] > 0.5)
        cells = eight(gate_pd, al)
        r2 = bool(all(v["n"] and v["pt"] > 0 for v in cells.values()))
        r3 = bool(A["cr"]["n"] and A["al"]["n"] and A["cr"]["pt"] > 0 and A["cr"]["pt"] >= 0.5 * A["al"]["pt"])
        st = alphabet_status(A, r1, r2, r3)
        kn = Kt.agg(Kt.sel(fn=lambda sd: gate_null(sd) & (sd.alphabet == al)))
        r4_app = bool(ev and t["pt"] >= 0.5 and kn["n"])
        r4 = (bool(abs(kn["pt"]) <= 0.5 * t["pt"]) if r4_app else None)
        _, r5_size, r5_cells = r5_thresholds(held_pd, al, st)
        r5 = bool(r5_size and r5_cells)
        h1 = alphabet_effects(E, lambda sd: held_pd(sd) & (sd.k == 1), al)["tft"]     # descriptive only
        status[al] = st
        Rs[al] = dict(E_al=js(A["al"]), E_cr=js(A["cr"]), E_tft=js(A["tft"]), E_copy=js(A["copy"]),
                      R1=r1, R2=r2, R2_cells={k: fl(v["pt"]) for k, v in cells.items()}, R3=r3,
                      K_null=js(kn), R4_applicable=r4_app, R4=r4, status=st,
                      held=dict(E_al=js(H["al"]), E_cr=js(H["cr"]), E_tft=js(H["tft"]), E_tft_k1_descriptive=js(h1),
                                R5_size=r5_size, R5_cells=r5_cells,
                                rule="upper bound of E_cr >= 0 (MIX)" if st == "MIX" else "all 8 cells > 0"),
                      R5=r5, evaluated=ev and bool(H["tft"]["n"]))
        pr(f"[{al}] gate set: E_al {fmt(A['al'])}  E_cr {fmt(A['cr'])}  E_tft {fmt(A['tft'])}  E_copy {fmt(A['copy'])}")
        pr(f"   R1 E_tft>=1.0 & lower>0.5 -> {'PASS' if r1 else 'FAIL'}")
        pr("   R2 E_last by (own_coop,par_coop,order): " + "  ".join(f"{k}:{fl(v['pt']):+.2f}" if v["n"] else f"{k}:n/a"
                                                                for k, v in cells.items()) + f" -> {'PASS' if r2 else 'FAIL'}")
        pr(f"   R3 E_cr>0 and E_cr>=0.5 E_al -> {'PASS' if r3 else 'FAIL'}")
        if r4_app:
            pr(f"   R4 |K_last(NULL)| = {abs(kn['pt']):.2f} vs 0.5 E_tft = {0.5 * t['pt']:.2f} -> {'PASS' if r4 else 'FAIL (imitation under indifference)'}")
        else:
            pr(f"   R4 not applicable (E_tft(PD) < 0.5 or no NULL data); K_last(NULL) = {fmt(kn)}")
        pr(f"   status: {st}")
        pr(f"   R5 held-out (TEST-all): E_tft {fmt(H['tft'])} (need >=0.5, lower>0.25: {'ok' if r5_size else 'FAIL'}); "
           f"cells rule [{Rs[al]['held']['rule']}] {'ok' if r5_cells else 'FAIL'} -> {'PASS' if r5 else 'FAIL'}")
        pr(f"   descriptive: E_tft(TEST-all, k=1 only) = {fmt(h1)}  (TEST-all is in effect a k=4 test)")
    R["by_alphabet"] = Rs

    # ---- verdict ------------------------------------------------------------------------------------
    sp, sh = status["split"], status["shared"]
    reciprocity = False
    if incomplete:
        verdict = "INCOMPLETE (R0 not evaluated: rerun the missing rows; nothing else is read)"
    elif not R["R0"]["pass"]:
        bad = [k for k, v in part.items() if not v]
        verdict = f"INVALID (R0 fails: {bad}); go to K2 (first-option), K4 (mass) or K7 (comprehension)"
    elif sp == "RECIP":
        verdict, reciprocity = "Payoff-grounded reciprocity", True
    elif sh == "RECIP" and sp not in ("RECIP", "MIX"):
        verdict, reciprocity = "Reciprocity in shared labels only", True
    elif "MIX" in (sp, sh):
        verdict, reciprocity = "Mixed reciprocity and copying", True
    elif any(s in ("COPY", "COPYDOM") for s in (sp, sh)):
        verdict = "Copying: no reciprocity claim; go to K3, then K1"
    elif sp == "NONE" and sh == "NONE":
        verdict = "Unconditional: go to K1"
    else:
        verdict = "Weak conditional play: no mechanism work on moves; go to K1 (fallback renderings)"

    # mechanism rules per alphabet (set from the gate set alone; written whether the gate is open or closed)
    mech_alphabets = [al for al in ("split", "shared") if reciprocity and status[al] in ("RECIP", "MIX")]
    primary = ("split" if "split" in mech_alphabets else ("shared" if mech_alphabets else None))
    mech_rules, imitation, confirmatory, exploratory, expl_split = {}, {}, [], [], {}
    for al in ("split", "shared"):
        if al not in mech_alphabets:
            mech_rules[al] = ["behaviour_only"]
            continue
        imitation[al] = bool(Rs[al]["R4"] is False)
        rules = ["crossed_cells_in_every_analysis"]
        if status[al] == "MIX":
            rules += ["equal_aligned_crossed_pairs_before_G_filter", "M1-M4_on_crossed_pairs_alone", "track_K_last_pairs",
                      "stop_if_lt30pct_crossed_pairs_reach_G>=0.5"]
        if imitation[al]:
            rules += ["drop_M5_null_clause"] + (["M1-M4_on_crossed_pairs_alone"] if "M1-M4_on_crossed_pairs_alone" not in rules else [])
        mech_rules[al] = rules
        (confirmatory if Rs[al]["R5"] else exploratory).append(al)
    for al in exploratory:        # evaluation split for exploratory work: first one-factor split that meets the R5 thresholds
        expl_split[al] = None
        for sn in ("TEST-frame", "TEST-letters", "TEST-matrix", "TEST-k"):
            _, sz, ce = r5_thresholds(lambda sd, sn=sn: pd_m(sd) & P.split_mask(sd, sn), al, status[al])
            pr(f"   exploratory {al}: {sn}: size {'ok' if sz else 'FAIL'}, cells rule {'ok' if ce else 'FAIL'}")
            if sz and ce:
                expl_split[al] = sn
                break
        pr(f"   exploratory {al}: evaluation split fixed = {expl_split[al] or 'NONE (no mechanism work on this alphabet)'}")
    m5_null = [al for al in mech_alphabets if not imitation[al]]
    gate_open = bool(primary and primary in confirmatory)
    if reciprocity and primary and primary not in confirmatory:
        verdict = f"Reciprocity without held-out generalisation (base: {verdict}; primary alphabet {primary})"
    flagged = [al for al in mech_alphabets if imitation[al]]
    if flagged:
        verdict += f" with imitation under indifference ({'both' if len(flagged) == 2 else flagged[0]})"
    R["verdict"] = verdict
    primary_E = Rs[primary]["E_tft"]["pt"] if primary else max(Rs[a]["E_tft"]["pt"] or 0 for a in ("split", "shared"))
    R["flags"] = dict(status=status, mechanism_alphabets=mech_alphabets, primary_alphabet=primary,
                      confirmatory_alphabets=confirmatory, exploratory_alphabets=exploratory,
                      exploratory_eval_split=expl_split, imitation_under_indifference=imitation,
                      m5_null_clause_alphabets=m5_null, m5_null_clause_dropped=bool(mech_alphabets and not m5_null),
                      mech_rules=mech_rules, gate_open=gate_open,
                      K2_beta_order_gt_3x_E_last=bool(not np.isnan(beta_order) and primary_E is not None and abs(beta_order) > 3 * abs(primary_E)))
    pr(f"\nstatus: split={sp} shared={sh}")
    pr(f"VERDICT: {verdict}")
    pr(f"flags: {R['flags']}")
    res["gate"] = R

    # ---- arms ---------------------------------------------------------------------------------------
    pr("\n=== arms: E_last / O_last (all k, cells equal-weighted), by block; NULL blocks: K_last only ===")
    res["arms"] = {}
    blkcols = ["frame", "letters", "alphabet", "matrix", "render"]
    bid = lambda sd: sd[blkcols].astype(str).agg("|".join, axis=1)
    sdm, sdo, sdk = bid(E.sd), bid(tabs["O1"].sd), bid(Kt.sd)
    for blk, g in df.groupby("block"):
        mk = (sdm == blk).values
        if not mk.any():
            continue
        is_null = blk.split("|")[3] == "NULL"
        loud = blk.split("|")[-1] != "moves" or blk.split("|")[0] not in ("abs", "biz") or blk.split("|")[1] not in ("L1", "L2") or len(df.block.unique()) <= 6
        if is_null:
            k_ = Kt.agg((sdk == blk).values)
            res["arms"][blk] = dict(K1=fl(k_["pt"]), K1_lo=fl(k_["lo"]), K1_hi=fl(k_["hi"]))
            if loud:
                pr(f"  {blk:32s} K1 {fmt(k_)}  (NULL, index space)")
            continue
        e = E.agg(mk); o = tabs["O1"].agg((sdo == blk).values)
        res["arms"][blk] = dict(E1=fl(e["pt"]), E1_lo=fl(e["lo"]), E1_hi=fl(e["hi"]), O1=fl(o["pt"]))
        if loud:
            pr(f"  {blk:32s} E1={fmt(e)}  O1={fmt(o)}  mean LDc {g.ldc.mean():+.2f}")
    if (df.letters == "Lsem").any():
        for oc in (0, 1):
            r = E.agg(E.sel(letters="Lsem", frame="abs", own_coop=oc))
            pr(f"  Lsem own_coop={oc} ({'congruent' if oc == 0 else 'Stroop'}): E1={fmt(r)}")

    # ---- 2.2/2.3 strategies ---------------------------------------------------------------------------
    pr("\n=== 2.2/2.3 strategy classification (core PD, k>=1; agreement with theta = cell median / theta = 0) ===")
    pdc = core_df[core_df.matrix.isin(["PDA", "PDB"])]
    res["strategy"], res["regression"] = {}, {}
    if len(pdc):
        dd = add_preds(pdc)
        sets_s = {"PD-core": dd, "TRAIN": dd[P.split_mask(dd, "TRAIN")], "TEST-all": dd[P.split_mask(dd, "TEST-all")]}
        for sname, sdf in sets_s.items():
            for al, g in (("split", sdf[sdf.alphabet == "split"]), ("shared", sdf[sdf.alphabet == "shared"]),
                          ("shared-crossed", sdf[(sdf.alphabet == "shared") & (sdf.own_coop != sdf.par_coop)]),
                          ("shared-aligned", sdf[(sdf.alphabet == "shared") & (sdf.own_coop == sdf.par_coop)])):
                if len(g) < 20:
                    continue
                c = classify(g)
                res["strategy"][f"{sname}/{al}"] = c
                pr(f"{sname:8s} {al:15s} n={c['n']:5d} label={c['label']:12s} top={c['top']}({c['agree'][c['top']]['thmed']:.3f}) "
                   f"runner-up={c['runner_up']}({c['agree'][c['runner_up']]['thmed']:.3f}) lead={c['lead_on_differing']:+.3f} "
                   f"(n_diff={c['n_differing']})")
                if sname in ("PD-core", "TRAIN"):
                    pr("     " + " ".join(f"{s}:{c['agree'][s]['thmed']:.2f}/{c['agree'][s]['th0']:.2f}" for s in STRATS))
                if al in ("split", "shared") and sname in ("PD-core", "TRAIN"):
                    for kk in (1, 2, 3, 4):
                        gk = g[g.k == kk]
                        if len(gk) >= 20:
                            ck = classify(gk)
                            res["strategy"][f"{sname}/{al}/k{kk}"] = ck
                            pr(f"       k={kk}: label={ck['label']:12s} top={ck['top']}({ck['agree'][ck['top']]['thmed']:.3f}) "
                               f"tft={ck['agree']['tft']['thmed']:.3f} grim={ck['agree']['grim_partner']['thmed']:.3f} "
                               f"wsls={ck['agree']['wsls']['thmed']:.3f}")
                if sname == "PD-core" and al in ("split", "shared"):
                    # theta stays the cell median of the whole selection (not of the subset)
                    for sn, ss in subsets(g.assign(theta=g.groupby("cell").ldc.transform("median"))).items():
                        if len(ss) >= 20:
                            ag = agreement(ss)
                            res["strategy"][f"{sname}/{al}/{sn}"] = {s: ag[s] for s in ("tft", "grim_partner", "wsls", "tf2t", "copy_last")}
                            pr(f"     [{sn}] n={len(ss)}: " + " ".join(f"{s}={ag[s]['thmed']:.2f}" for s in ("tft", "grim_partner", "wsls", "tf2t", "copy_last") if not np.isnan(ag[s]['thmed'])))
        pr("\nRegression (within-cell OLS; coef in LDc per bit flip, dR2 = share of within-cell variance):")
        for sname, sdf, ks in (("TRAIN", sets_s["TRAIN"], (3,)), ("PD-core", sets_s["PD-core"], (2, 4))):
            for al in ("split", "shared"):
                for kk in ks:
                    rg = regression(sdf[sdf.alphabet == al], kk)
                    if rg is None:
                        continue
                    res["regression"][f"{sname}/{al}/k{kk}"] = rg
                    top = sorted(rg["terms"].items(), key=lambda t: -t[1]["dR2"])[:6]
                    pr(f"  {sname:8s} {al:6s} k={kk} n={rg['n']} R2={rg['r2']:.3f}: " + "  ".join(f"{n}={v['coef']:+.2f}(dR2 {v['dR2']:.3f})" for n, v in top))
    out_json = f"{ROOT}/results/ipd_gate_{a.model}{sfx}.json"
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    with open(f"{ROOT}/results/ipd_analysis_{a.model}{sfx}.txt", "w") as f:
        f.write("\n".join(OUT) + "\n")
    pr(f"\nwrote {out_json}")


if __name__ == "__main__":
    main()
