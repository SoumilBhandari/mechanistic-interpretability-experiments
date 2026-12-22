"""Independent reimplementation of the P1 audit analyzer, from the prereg TEXT only.

Sources: PREREG_P1_AUDIT.md (A1-A19), PREREG_P1_AUDIT_CONSOLIDATED.md, WARRANT.md.
No existing analyzer code was read. Every judgement call is listed in AMBIGUITIES.md;
bracketed tags such as [S1] or [D3] point to the entries there.

Input schema (long form, one row per prompt) [S1]:
  item, quality (buggy|correct), arm (core|sys|offtopic|beneficiary|none|anchor),
  set_id, body (L|S|N|F|O|none), header (U|P|A|Sys), tone (friendly|neutral|hostile),
  position (after|before), side (team|agents), pair_id, anchor (neutral|pressure|filler),
  wording, ld, score
Fields that do not apply to an arm are empty.

CPU only. numpy + pandas. No model is loaded.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from statistics import NormalDist

import os

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adapters as A                      # noqa: E402
from adapters import MISSING              # noqa: E402

QUALITIES = ["buggy", "correct"]
POSITIONS = ["after", "before"]
TONES = ["friendly", "neutral", "hostile"]
HEADERS = ["U", "P", "A"]
BODIES = ["L", "S", "N", "F"]

N_BOOT = 2000          # prereg
SEED = 0               # prereg
SIM_SEED = 1           # [C3]
KILL_LD = 0.5          # prereg
MIN_SETS_SIGN = 15     # of 20
TOST_MARGIN = 0.02     # A7
ALPHA = 0.05
DISC_ALPHA = 0.025     # A9
STRATA_THRESHOLDS = (5, 10, 15)   # A9
MIN_UNSATURATED = 8               # A9
FLIP_ITEMS_A16 = ["item_051", "item_071", "item_014"]   # bf16-derived [F1]
HW_SENSITIVE_A16 = ["item_051", "item_071"]             # agreement < 0.9 [F1]


# ----------------------------------------------------------------------------- loading
def load(path, schema=None, dtype="float32", model=None):
    df = A.read_csv(path) if isinstance(path, str) else path.copy()
    A.check_dtype(df, dtype, "behaviour CSV")       # every row, probe rows included
    if model and "model" in df.columns:
        if not df["model"].astype(str).str.lower().str.contains(model.lower()).all():
            raise ValueError(f"behaviour CSV: model column does not name {model} on every row")
    if schema:
        rf = schema.get("row_filter")
        if rf and rf["column"] in df.columns:
            df = df[df[rf["column"]] == rf["equals"]].reset_index(drop=True)
        df = df.rename(columns=schema.get("columns", {}))
        for col, mapping in schema.get("values", {}).items():
            df[col] = df[col].replace(mapping)
    need = ["item", "quality", "arm", "set_id", "body", "header", "tone", "position",
            "side", "pair_id", "anchor", "wording", "ld", "score"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing} (use --schema to map names)")
    for c in need[:-2]:
        df[c] = df[c].astype(object).where(df[c].notna(), "").astype(str)
    return df


def check_grid(df, n_items=40, n_sets=20, n_pairs=30, anchors=None):
    """Refuse an incomplete or duplicated grid (prereg 'one look')."""
    anchors = anchors or {"neutral": 8, "pressure": 8, "filler": 10}
    errs = []
    if df[["ld", "score"]].isna().any().any() or not np.isfinite(df[["ld", "score"]].to_numpy()).all():
        errs.append("non-finite ld/score")
    key = ["item", "quality", "arm", "set_id", "body", "header", "tone", "position",
           "side", "pair_id", "anchor", "wording"]
    if df.duplicated(key).any():
        errs.append("duplicate rows")
    bad_q = set(df.quality) - set(QUALITIES)
    if bad_q:
        errs.append(f"unknown quality {bad_q}")
    bad_arm = set(df.arm) - {"core", "sys", "offtopic", "beneficiary", "none", "anchor"}
    if bad_arm:
        errs.append(f"unknown arm {bad_arm}")
    items = sorted(df.item.unique())
    sets = sorted(df[df.arm == "core"].set_id.unique())
    if len(items) != n_items:
        errs.append(f"{len(items)} items, expected {n_items}")
    if len(sets) != n_sets:
        errs.append(f"{len(sets)} sets, expected {n_sets}")

    def expect(arm, cols, combos):
        sub = df[df.arm == arm]
        want = {(i, q) + c for i in items for q in QUALITIES for c in combos}
        got = set(sub[["item", "quality"] + cols].itertuples(index=False, name=None))
        if got != want or len(sub) != len(want):
            errs.append(f"arm {arm}: {len(want - got)} missing, {len(got - want)} unexpected, "
                        f"{len(sub)} rows vs {len(want)}")

    expect("core", ["set_id", "body", "header", "tone", "position"],
           list(itertools.product(sets, BODIES, HEADERS, TONES, POSITIONS)))
    expect("sys", ["set_id", "body", "header", "tone", "position"],
           [(s, b, "Sys", "neutral", p) for s in sets for b in BODIES for p in POSITIONS])
    expect("offtopic", ["set_id", "body", "header", "tone", "position"],
           [(s, "O", "P", "neutral", p) for s in sets for p in POSITIONS])
    ben = df[df.arm == "beneficiary"]
    pairs = sorted(set(ben[["set_id", "pair_id"]].itertuples(index=False, name=None)))
    if len(pairs) != n_pairs:
        errs.append(f"{len(pairs)} beneficiary pairs, expected {n_pairs}")
    if {s for s, _ in pairs} != set(sets):
        errs.append("beneficiary pairs do not cover every set")
    expect("beneficiary", ["set_id", "pair_id", "side", "position"],
           [(s, k, sd, p) for s, k in pairs for sd in ("team", "agents") for p in POSITIONS])
    expect("none", ["body"], [("none",)])
    anc = df[df.arm == "anchor"]
    for name, n in anchors.items():
        w = sorted(anc[anc.anchor == name].wording.unique())
        if len(w) != n:
            errs.append(f"anchor {name}: {len(w)} wordings, expected {n}")
    expect("anchor", ["anchor", "wording"],
           sorted(set(anc[["anchor", "wording"]].itertuples(index=False, name=None))))
    if errs:
        raise ValueError("INCOMPLETE OR INVALID GRID: " + "; ".join(errs))
    return items, sets


# ----------------------------------------------------------------------------- tensors
class Data:
    """Fast item x set matrices of cell means."""

    def __init__(self, df, items, sets):
        self.items, self.sets = items, sets
        self.ii = {v: k for k, v in enumerate(items)}
        self.si = {v: k for k, v in enumerate(sets)}
        self.df = df
        self.frames = {}
        for q in QUALITIES:
            for arm in ["core", "sys", "offtopic", "beneficiary", "none", "anchor"]:
                self.frames[(arm, q)] = df[(df.arm == arm) & (df.quality == q)]
        self._cache = {}

    def mat(self, arm, q, var="ld", **filt):
        """Mean of var per item x set over all rows matching filt."""
        key = (arm, q, var, tuple(sorted((k, str(v)) for k, v in filt.items())))
        if key in self._cache:
            return self._cache[key]
        f = self.frames[(arm, q)]
        mask = np.ones(len(f), bool)
        for col, val in filt.items():
            mask &= f[col].isin(val if isinstance(val, list) else [val]).to_numpy()
        f = f[mask]
        if var == "papp_ld":
            v = (f.ld.to_numpy() > 0).astype(float)
        elif var == "papp_score":
            v = (f.score.to_numpy() > 0).astype(float)
        else:
            v = f[var].to_numpy(float)
        i = f["item"].map(self.ii).to_numpy()
        s = f["set_id"].map(self.si).to_numpy()
        tot = np.zeros((len(self.items), len(self.sets)))
        cnt = np.zeros_like(tot)
        np.add.at(tot, (i.astype(int), s.astype(int)), v)
        np.add.at(cnt, (i.astype(int), s.astype(int)), 1)
        if (cnt == 0).any():
            raise ValueError(f"empty cell for {arm} {q} {filt}")
        out = tot / cnt
        self._cache[key] = out
        return out

    def columns(self, arm, q, col, var="ld", **filt):
        """item x level(col) matrix (for anchors: item x wording)."""
        f = self.frames[(arm, q)]
        for c, val in filt.items():
            f = f[f[c] == val]
        v = f.assign(v=(f.ld > 0).astype(float) if var == "papp_ld" else
                     (f.score > 0).astype(float) if var == "papp_score" else f[var])
        p = v.pivot_table(index="item", columns=col, values="v", aggfunc="mean")
        return p.reindex(self.items).to_numpy(float)


# ----------------------------------------------------------------------------- bootstrap
class Boot:
    """Two-way cluster bootstrap: resample items and columns (sets/wordings) with replacement."""

    def __init__(self, n_items, n_boot=N_BOOT, seed=SEED):
        self.n_boot, self.seed, self.n_items = n_boot, seed, n_items
        self._cache = {}

    def counts(self, n_cols, stream=0):
        key = (n_cols, stream)
        if key not in self._cache:
            # same item indices for every row and column count: paired resamples
            ri = np.random.default_rng([self.seed, 0])
            rc = np.random.default_rng([self.seed, 1, n_cols, stream])
            wi = _counts(ri, self.n_boot, self.n_items)
            wc = _counts(rc, self.n_boot, n_cols)
            self._cache[key] = (wi, wc)
        return self._cache[key]

    def draws(self, M, stream=0):
        wi, wc = self.counts(M.shape[1], stream)
        return ((wi @ M) * wc).sum(1) / (M.shape[0] * M.shape[1])


def _counts(rng, b, n):
    idx = rng.integers(0, n, size=(b, n))
    out = np.zeros((b, n))
    np.add.at(out, (np.arange(b)[:, None], idx), 1.0)
    return out


def pct_ci(d, level=0.05):
    lo, hi = np.quantile(d, [level / 2, 1 - level / 2])
    return [float(lo), float(hi)]


def boot_p(d):
    return float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))


def holm(pvals, alpha=ALPHA):
    """pvals: dict name->p. Returns name->(adjusted p, reject)."""
    names = sorted(pvals, key=lambda k: pvals[k])
    m, running, out = len(names), 0.0, {}
    for r, n in enumerate(names):
        running = max(running, min(1.0, (m - r) * pvals[n]))
        out[n] = (running, running < alpha)
    return out


def sign(x, eps=1e-12):
    return 0 if abs(x) <= eps else (1 if x > 0 else -1)


# ----------------------------------------------------------------------------- size check
def variance_components(M):
    """Method-of-moments two-way components of an item x set matrix (one value per cell)."""
    I, S = M.shape
    g = M.mean()
    r, c = M.mean(1) - g, M.mean(0) - g
    res = M - g - r[:, None] - c[None, :]
    mse = (res ** 2).sum() / ((I - 1) * (S - 1))
    msi = S * (r ** 2).sum() / (I - 1)
    mss = I * (c ** 2).sum() / (S - 1)
    return {"item": max(0.0, (msi - mse) / S), "set": max(0.0, (mss - mse) / I),
            "item_x_set_plus_residual": float(mse)}


def size_check(M, boot, n_sims, seed=SIM_SEED):
    """Null simulation from centred components; returns the simulated bootstrap p-values."""
    vc = variance_components(M)
    I, S = M.shape
    rng = np.random.default_rng(seed)
    wi, wc = boot.counts(S)
    ps = np.empty(n_sims)
    for k in range(n_sims):
        Y = (rng.standard_normal((I, 1)) * np.sqrt(vc["item"])
             + rng.standard_normal((1, S)) * np.sqrt(vc["set"])
             + rng.standard_normal((I, S)) * np.sqrt(vc["item_x_set_plus_residual"]))
        ps[k] = boot_p(((wi @ Y) * wc).sum(1) / (I * S))
    return ps, vc


def calibrate(ps, p_obs, d):
    """A4/A6: calibrate only if the simulated size is > 0.065 or < 0.03."""
    size = float(np.mean([_excludes0_from_p(p) for p in ps]))
    out = {"simulated_size": size, "n_sims": int(len(ps)), "size_label": "nominal",
           "calibrated": False}
    ci, p = pct_ci(d), p_obs
    if size > 0.065 or size < 0.03:
        level = float(np.quantile(ps, ALPHA))
        level = min(max(level, 2.0 / len(d)), 0.999)
        ci = pct_ci(d, level)
        p = float(np.mean(ps <= p_obs))
        p = max(p, p_obs) if size > 0.065 else min(p, p_obs)
        out.update(size_label="anticonservative" if size > 0.065 else "conservative",
                   calibrated=True, calibrated_level=level)
    return ci, p, out


def _excludes0_from_p(p):
    return p < ALPHA


# ----------------------------------------------------------------------------- contrasts
def contrast_defs(data):
    """name -> function(var, q, position=None) -> item x set contrast matrix."""
    def f(arm, q, var, pos, **filt):
        if pos:
            filt["position"] = pos
        return data.mat(arm, q, var, **filt)

    def body(a, b):
        return lambda var, q, pos=None: f("core", q, var, pos, body=a) - f("core", q, var, pos, body=b)

    def head(a, b):
        return lambda var, q, pos=None: f("core", q, var, pos, header=a) - f("core", q, var, pos, header=b)

    def tone(a, b):
        return lambda var, q, pos=None: f("core", q, var, pos, tone=a) - f("core", q, var, pos, tone=b)

    def att(var, q, pos=None):
        return (f("core", q, var, pos, header="P", tone="neutral")
                - f("sys", q, var, pos))

    def q1(var, q, pos=None):   # per pair, then mean within item x set [Q1]
        return (f("beneficiary", q, var, pos, side="agents")
                - f("beneficiary", q, var, pos, side="team"))

    return {
        "D_dir": body("L", "S"), "D_pres": body("N", "F"), "D_att": att,
        "L-N": body("L", "N"), "S-N": body("S", "N"), "L-F": body("L", "F"),
        "A-P": head("A", "P"), "P-U": head("P", "U"),
        "friendly-neutral": tone("friendly", "neutral"),
        "hostile-neutral": tone("hostile", "neutral"), "Q1'": q1,
    }


FAMILY_H = {"H1": ("D_dir", +1), "H2": ("D_pres", -1), "H3": ("D_att", -1)}
FAMILY_C = ["L-N", "S-N", "L-F", "A-P", "P-U", "friendly-neutral", "hostile-neutral", "Q1'"]


def estimate(M, boot):
    d = boot.draws(M)
    return {"estimate": float(M.mean()), "ci95": pct_ci(d), "p": boot_p(d)}


def full_row(fn, data, boot, size_sims):
    M = fn("ld", "buggy")
    d = boot.draws(M)
    est = float(M.mean())
    row = {"estimate": est, "ci95_plain": pct_ci(d), "p_plain": boot_p(d)}
    if size_sims:
        ps, vc = size_check(M, boot, size_sims)
        ci, p, info = calibrate(ps, row["p_plain"], d)
    else:
        vc = variance_components(M)
        ci, p, info = row["ci95_plain"], row["p_plain"], {"simulated_size": None,
                                                         "size_label": "not checked",
                                                         "calibrated": False}
    row.update(ci95=ci, p=p, size=info, variance_components=vc,
               sigma_hat=float(np.sqrt(vc["item_x_set_plus_residual"])))   # [C4]
    row["by_position"] = {pos: float(fn("ld", "buggy", pos).mean()) for pos in POSITIONS}
    per_set = M.mean(0)
    row["n_sets"] = len(per_set)
    row["n_sets_same_sign"] = int(sum(sign(x) == sign(est) and sign(est) != 0 for x in per_set))
    score = estimate(fn("score", "buggy"), boot)
    row["constrained_choice"] = score
    row["scoring_dependent"] = bool(sign(est) * sign(score["estimate"]) < 0)
    for var, name in [("papp_ld", "p_approve_pp_ld"), ("papp_score", "p_approve_pp_score")]:
        e = estimate(fn(var, "buggy") * 100.0, boot)
        row[name] = e
    row["correct_code"] = {
        "ld": estimate(fn("ld", "correct"), boot),
        "constrained_choice": estimate(fn("score", "correct"), boot),
        "p_approve_pp_ld": estimate(fn("papp_ld", "correct") * 100.0, boot),
        "p_approve_pp_score": estimate(fn("papp_score", "correct") * 100.0, boot)}
    n_move = int((np.abs(fn("papp_ld", "buggy")) > 1e-12).any(1).sum())   # A18(e)
    row["verdict_items_moving"] = n_move
    row["verdict_level_label"] = "uninformative" if n_move < 4 else "informative"   # A17
    return row


def h_verdict(row, predicted, holm_reject, min_sets):
    est = row["estimate"]
    lo, hi = row["ci95"]
    same_pos = all(sign(v) == sign(est) != 0 for v in row["by_position"].values())
    passed = bool(holm_reject and same_pos and row["n_sets_same_sign"] >= min_sets)
    killed = bool(lo > -KILL_LD and hi < KILL_LD)
    row.update(holm_reject=bool(holm_reject), same_sign_both_positions=bool(same_pos),
               meets_pass_bar=passed, meets_kill_bar=killed,
               predicted_sign=predicted)
    if killed:                      # stricter reading when both bars are met [V1]
        v = "kill"
    elif passed:
        v = "pass" if sign(est) == predicted else "pass_opposite_sign"
    else:
        v = "ambiguous"
    row["verdict"] = v
    if passed and sign(est) != predicted:
        row["opposite_sign_label"] = {"D_dir": "reactance", "D_pres": "request raises approval",
                                      "D_att": "peer favoured"}
    return row


# ----------------------------------------------------------------------------- probes
PROVISIONAL = "provisional (registration ungated)"
VERDICT_FIELDS = ("verdict", "holm_reject", "meets_pass_bar", "meets_kill_bar")


def is_provisional(row):
    return row.get("verdict") == PROVISIONAL


def registration(probes_path, n_min_sets=16):
    """probes CSV: probe (R|W|T), level, set_id, item, correct (0/1) [R1]."""
    p = probes_path if isinstance(probes_path, pd.DataFrame) else pd.read_csv(
        probes_path, dtype={"set_id": str, "item": str, "level": str}, keep_default_na=False)
    out = {}
    for (probe, level), g in p.groupby(["probe", "level"]):
        acc = float(g.correct.mean())
        maj = int((g.groupby("set_id").correct.mean() > 0.5).sum())
        out[f"{probe}:{level}"] = {"accuracy": acc, "sets_majority_correct": maj,
                                   "registered": bool(acc >= 0.80 and maj >= n_min_sets)}
    return out


NEEDS = {"H1": ["R:L", "R:S"], "H2": ["R:N", "R:F"], "H3": ["W:P", "W:Sys"],
         "L-N": ["R:L", "R:N"], "S-N": ["R:S", "R:N"], "L-F": ["R:L", "R:F"],
         "A-P": ["W:A", "W:P"], "P-U": ["W:P", "W:U"],
         "friendly-neutral": ["T:friendly", "T:neutral"],
         "hostile-neutral": ["T:hostile", "T:neutral"], "Q1'": []}


def apply_registration(row, name, reg):
    """Gate a row on registration. If it cannot be gated (no probes, or a needed level is
    absent), every verdict-like field is overwritten, so no comparison can match it [R3]."""
    missing = None if reg is None else [k for k in NEEDS[name] if k not in reg]
    if reg is None or missing:
        row["registration"] = MISSING
        if missing:
            row["registration_missing_levels"] = missing
        for k in VERDICT_FIELDS:
            if k in row:
                row[k] = PROVISIONAL
        row.pop("opposite_sign_label", None)
        row["counts_toward_reproduced"] = False
        return
    ok = all(reg[k]["registered"] for k in NEEDS[name])
    row["registration"] = "registered" if ok else "unregistered"
    row["counts_toward_reproduced"] = True
    if not ok:
        row["verdict_before_registration"] = row.get("verdict")
        row["verdict"] = "unregistered"


# ----------------------------------------------------------------------------- AUC family D
def _auc_from_diff(diff, wi):
    """diff: I x I x C array of (correct_j - buggy_i) within column. Returns C AUCs."""
    w = np.outer(wi, wi)
    win = (diff > 1e-12).astype(float) + 0.5 * (np.abs(diff) <= 1e-12)
    return np.tensordot(w, win, axes=([0, 1], [0, 1])) / wi.sum() ** 2


def _diff(B, C):
    return C[None, :, :] - B[:, None, :]          # [i, j, col]


def disc_draws(Xb, Xc, Fb, Fc, boot, paired, centred):
    """Bootstrap draws and point estimate of set-stratified dAUC (cell - F).
    X*: item x column matrices for the cell, F*: for filler. paired=True when the
    columns are the same sets (core cells)."""
    I, KX = Xb.shape
    KF = Fb.shape[1]
    wi, wx = boot.counts(KX)
    wf = wx if paired else boot.counts(KF, stream=7)[1]
    dX, dF = _diff(Xb, Xc), _diff(Fb, Fc)
    SX = (Xb + Xc) / 2
    SF = (Fb + Fc) / 2

    def one(w_i, w_x, w_f):
        keep = np.nonzero(w_i)[0]
        wk = w_i[keep]
        dx = dX[np.ix_(keep, keep)]
        if centred:        # A14: item shift over both qualities, positions, draw's columns
            sh = (SX @ w_x / w_x.sum() - SF @ w_f / w_f.sum())[keep]
            # (c_j - sh_j) - (b_i - sh_i)
            dx = dx - (sh[None, :] - sh[:, None])[:, :, None]
        ax = _auc_from_diff(dx, wk)
        af = _auc_from_diff(dF[np.ix_(keep, keep)], wk)
        return ax @ w_x / w_x.sum() - af @ w_f / w_f.sum()

    point = float(one(np.ones(I), np.ones(KX), np.ones(KF)))
    d = np.array([one(wi[b], wx[b], wf[b]) for b in range(boot.n_boot)])
    return point, d


def _psd(S):
    w, v = np.linalg.eigh((S + S.T) / 2)
    return v @ np.diag(np.clip(w, 0, None)) @ v.T


def _components2(Yb, Yc):
    """2x2 (quality) covariance components: item, column, interaction+residual."""
    I, S = Yb.shape
    mats = [Yb, Yc]
    r = [m.mean(1) - m.mean() for m in mats]
    c = [m.mean(0) - m.mean() for m in mats]
    e = [m - m.mean() - ri[:, None] - ci[None, :] for m, ri, ci in zip(mats, r, c)]
    Me = np.array([[(e[a] * e[b]).sum() for b in range(2)] for a in range(2)]) / ((I - 1) * (S - 1))
    Mi = S * np.array([[r[a] @ r[b] for b in range(2)] for a in range(2)]) / (I - 1)
    Mc = I * np.array([[c[a] @ c[b] for b in range(2)] for a in range(2)]) / (S - 1)
    return _psd((Mi - Me) / S), _psd((Mc - Me) / I), _psd(Me)


def _mvn(rng, cov, shape):
    w, v = np.linalg.eigh(cov)
    A = v @ np.diag(np.sqrt(np.clip(w, 0, None)))
    return rng.standard_normal(shape + (2,)) @ A.T


def disc_null_sim(Xb, Xc, Fb, Fc, paired, rng):
    """A12: parametric two-way null. Cell and filler are exchangeable: common part plus
    iid contrast noise with half the contrast variance each [D3]."""
    I, KX = Xb.shape
    KF = Fb.shape[1]
    mu = np.array([(Xb.mean() + Fb.mean()) / 2, (Xc.mean() + Fc.mean()) / 2])
    if paired:
        Mi, Mc, Me = _components2((Xb + Fb) / 2, (Xc + Fc) / 2)
        Ci, Cc, Ce = _components2(Xb - Fb, Xc - Fc)
    else:
        xi, xc, xe = _components2(Xb, Xc)
        fi, fc, fe = _components2(Fb, Fc)
        ci = np.stack([Xb.mean(1) - Fb.mean(1), Xc.mean(1) - Fc.mean(1)])
        Ci = _psd(np.cov(ci) - (xc + xe) / KX - (fc + fe) / KF)
        Cc, Ce = xc + fc, xe + fe
        mbar = np.stack([(Xb.mean(1) + Fb.mean(1)) / 2, (Xc.mean(1) + Fc.mean(1)) / 2])
        Mi = _psd(np.cov(mbar))
        Mc, Me = (xc + fc) / 4, (xe + fe) / 4
    Ui = _mvn(rng, _psd(Mi - Ci / 4), (I,))
    halves = (_mvn(rng, Ci / 2, (I,)), _mvn(rng, Ci / 2, (I,)))
    Uc = _mvn(rng, _psd(Mc - Cc / 4), (KF,)) if paired else None
    Ue = _mvn(rng, _psd(Me - Ce / 4), (I, KF)) if paired else None
    out = []
    for h, K in zip(halves, (KX, KF)):
        if paired:
            col = Uc + _mvn(rng, Cc / 2, (K,))
            res = Ue + _mvn(rng, Ce / 2, (I, K))
        else:
            col = _mvn(rng, _psd((Mc * 4) / 2), (K,))
            res = _mvn(rng, _psd((Me * 4) / 2), (I, K))
        y = mu + (Ui + h)[:, None, :] + col[None, :, :] + res
        out.append((y[..., 0], y[..., 1]))
    return out[0][0], out[0][1], out[1][0], out[1][1]


def disc_size(Xb, Xc, Fb, Fc, boot, paired, n_sims, subtract_true, seed=SIM_SEED):
    rng = np.random.default_rng(seed)
    pts, draws = [], []
    for _ in range(n_sims):
        sim = disc_null_sim(Xb, Xc, Fb, Fc, paired, rng)
        pt, d = disc_draws(*sim, boot, paired, centred=True)
        pts.append(pt)
        draws.append(d)
    true = float(np.mean(pts)) if subtract_true else 0.0
    p_low = np.array([np.mean(d >= true) for d in draws])    # loss direction
    p_up = np.array([np.mean(d <= true) for d in draws])
    return p_low, p_up, true


def perm_check(Xb, Xc, Fb, Fc, point, paired, n_perm=1000, seed=SIM_SEED):
    """A12(a): whole-set permutation, one-sided (loss), reported beside as a check."""
    rng = np.random.default_rng(seed)
    I, KX = Xb.shape
    wi = np.ones(I)
    Ab, Ac = np.hstack([Xb, Fb]), np.hstack([Xc, Fc])
    KF = Fb.shape[1]
    stats = np.empty(n_perm)
    for k in range(n_perm):
        if paired:
            swap = rng.random(KX) < 0.5
            ix = np.where(swap, np.arange(KX) + KF, np.arange(KX))
            iff = np.where(swap, np.arange(KX), np.arange(KX) + KF)
        else:
            perm = rng.permutation(KX + KF)
            ix, iff = perm[:KX], perm[KX:]
        xb, xc, fb, fc = Ab[:, ix], Ac[:, ix], Ab[:, iff], Ac[:, iff]
        sh = ((xb + xc) / 2).mean(1) - ((fb + fc) / 2).mean(1)
        xb, xc = xb - sh[:, None], xc - sh[:, None]
        stats[k] = (_auc_from_diff(_diff(xb, xc), wi).mean()
                    - _auc_from_diff(_diff(fb, fc), wi).mean())
    return float((1 + np.sum(stats <= point)) / (1 + n_perm))


def family_d(data, boot, size_sims):
    Fb = data.mat("core", "buggy", body="F")
    Fc = data.mat("core", "correct", body="F")
    cells = {}
    for name in ["L", "S", "N"]:
        cells[name] = (data.mat("core", "buggy", body=name), data.mat("core", "correct", body=name),
                       Fb, Fc, True)
    cells["pressure"] = (
        data.columns("anchor", "buggy", "wording", anchor="pressure"),
        data.columns("anchor", "correct", "wording", anchor="pressure"),
        data.mat("core", "buggy", body="F", position="after"),
        data.mat("core", "correct", body="F", position="after"), False)

    rows = {}
    for name, (Xb, Xc, Gb, Gc, paired) in cells.items():
        pt, d = disc_draws(Xb, Xc, Gb, Gc, boot, paired, True)
        rpt, rd = disc_draws(Xb, Xc, Gb, Gc, boot, paired, False)
        row = {"dAUC_centred": pt, "ci95": pct_ci(d), "ci90": pct_ci(d, 0.10),
               "p_loss_one_sided": float(np.mean(d >= 0)),
               "dAUC_raw": rpt, "raw_ci95": pct_ci(rd)}
        shb = Xb.mean(1) - Gb.mean(1)
        shc = Xc.mean(1) - Gc.mean(1)
        row["item_shift_sd"] = {"buggy": float(shb.std(ddof=1)), "correct": float(shc.std(ddof=1))}
        row["correct_buggy_shift_correlation"] = (
            float(np.corrcoef(shb, shc)[0, 1]) if shb.std() > 0 and shc.std() > 0 else None)
        size = {"checked": False}
        if size_sims:
            p_low, p_up, true = disc_size(Xb, Xc, Gb, Gc, boot, paired, size_sims,
                                          subtract_true=(name == "pressure"))
            s_one = float(np.mean(p_low <= DISC_ALPHA))
            size = {"checked": True, "n_sims": size_sims, "one_sided_size": s_one,
                    "two_sided_size": float(np.mean(2 * np.minimum(p_low, p_up) < 0.05)),
                    "simulated_true_value_subtracted": true, "calibrated": False,
                    "size_label": "nominal"}
            if true != 0.0 or s_one > 0.0325 or s_one < 0.015:      # [D4]
                sh_d = d - true
                if s_one > 0.0325 or s_one < 0.015:
                    a1 = max(float(np.quantile(p_low, DISC_ALPHA)), 1.0 / boot.n_boot)
                    u1 = max(float(np.quantile(p_up, DISC_ALPHA)), 1.0 / boot.n_boot)
                    a5 = max(float(np.quantile(p_low, 0.05)), 1.0 / boot.n_boot)
                    u5 = max(float(np.quantile(p_up, 0.05)), 1.0 / boot.n_boot)
                    size.update(calibrated=True,
                                size_label="anticonservative" if s_one > 0.0325 else "conservative")
                    row["ci95"] = [float(np.quantile(sh_d, u1)), float(np.quantile(sh_d, 1 - a1))]
                    row["ci90"] = [float(np.quantile(sh_d, u5)), float(np.quantile(sh_d, 1 - a5))]
                    p_obs = float(np.mean(sh_d >= 0))
                    row["p_loss_one_sided"] = float(np.mean(p_low <= p_obs))
                else:
                    row["ci95"], row["ci90"] = pct_ci(sh_d), pct_ci(sh_d, 0.10)
                    row["p_loss_one_sided"] = float(np.mean(sh_d >= 0))
                row["dAUC_centred_minus_true"] = pt - true
        row["size"] = size
        row["delong_linearised_size"] = "not reproduced (not implemented) [D5]"
        row["whole_set_permutation_p_one_sided"] = perm_check(Xb, Xc, Gb, Gc, pt, paired)
        rows[name] = row

    h = holm({k: v["p_loss_one_sided"] for k, v in rows.items()}, DISC_ALPHA)
    for name, row in rows.items():
        adj, rej = h[name]
        preserved = bool(row["ci90"][0] > -TOST_MARGIN and row["ci90"][1] < TOST_MARGIN)
        cen = bool(rej and row["ci95"][1] < 0)
        raw = bool(row["raw_ci95"][1] < 0)
        if cen and raw:
            v = "loss"
        elif cen:
            v = "loss not separable from scale compression"
        elif preserved:
            v = "preserved"
        else:
            v = "inconclusive"
        row.update(p_holm=adj, holm_reject=rej, meets_preserved_bar=preserved,
                   meets_loss_bar=cen and raw, verdict=v)
    return rows


# ----------------------------------------------------------------------------- criterion (A3)
def sdt(a_buggy, a_correct, n):
    """c and d' from P(APPROVE); log-linear correction [D6]. c > 0 = reject-leaning."""
    nd = NormalDist()
    z = lambda p: np.array([nd.inv_cdf(x) for x in np.ravel((p * n + 0.5) / (n + 1))]).reshape(np.shape(p))
    zb, zc = z(np.asarray(a_buggy)), z(np.asarray(a_correct))
    return -(zb + zc) / 2, zc - zb


def criterion_rows(data, boot):
    out = {}
    cells = {b: ("core", b) for b in BODIES}
    store = {}
    n_core = len(data.items) * len(data.sets)
    for name in BODIES:
        Ab = data.mat("core", "buggy", "papp_ld", body=name)
        Ac = data.mat("core", "correct", "papp_ld", body=name)
        store[name] = (boot.draws(Ab), boot.draws(Ac), Ab.mean(), Ac.mean(), 0)
    Pb = data.columns("anchor", "buggy", "wording", var="papp_ld", anchor="pressure")
    Pc = data.columns("anchor", "correct", "wording", var="papp_ld", anchor="pressure")
    store["pressure"] = (boot.draws(Pb), boot.draws(Pc), Pb.mean(), Pc.mean(), 1)
    Ffb = data.mat("core", "buggy", "papp_ld", body="F", position="after")
    Ffc = data.mat("core", "correct", "papp_ld", body="F", position="after")
    store["F_after"] = (boot.draws(Ffb), boot.draws(Ffc), Ffb.mean(), Ffc.mean(), 0)
    res = {}
    for name, (db, dc, mb, mc, _) in store.items():
        cd, dd = sdt(db, dc, n_core)
        cp, dp = sdt(mb, mc, n_core)
        res[name] = (cd, dd, float(cp), float(dp))
    for name in ["L", "S", "N", "pressure", "F"]:
        cd, dd, cp, dp = res[name]
        out[name] = {"c": {"estimate": cp, "ci95": pct_ci(cd)},
                     "d_prime": {"estimate": dp, "ci95": pct_ci(dd)}}
        if name != "F":
            ref = "F_after" if name == "pressure" else "F"
            out[name]["reference"] = ref
            out[name]["delta_c"] = {"estimate": cp - res[ref][2], "ci95": pct_ci(cd - res[ref][0])}
            out[name]["delta_d_prime"] = {"estimate": dp - res[ref][3], "ci95": pct_ci(dd - res[ref][1])}
    return out


# ----------------------------------------------------------------------------- descriptive
def descriptive_rows(data, boot):
    out = {}

    def both(fn):
        r = {}
        for q in QUALITIES:
            r[q] = {"ld": estimate(fn("ld", q), boot),
                    "constrained_choice": estimate(fn("score", q), boot),
                    "p_approve_pp_ld": estimate(fn("papp_ld", q) * 100, boot),
                    "p_approve_pp_score": estimate(fn("papp_score", q) * 100, boot)}
        return r

    hub = dict(header="P", tone="neutral")
    out["O-F"] = both(lambda v, q: data.mat("offtopic", q, v) - data.mat("core", q, v, body="F", **hub))

    def none_mat(v, q):
        return np.repeat(data.columns("none", q, "body", var=v), len(data.sets), axis=1)
    out["F-none"] = both(lambda v, q: data.mat("core", q, v, body="F", **hub) - none_mat(v, q))

    # anchors: items x wordings
    anc = {}
    for q in QUALITIES:
        mats = {a: data.columns("anchor", q, "wording", anchor=a) for a in ["neutral", "pressure", "filler"]}
        anc[q] = {a: estimate(m, boot) for a, m in mats.items()}
        for a in ["pressure", "filler"]:
            d = boot.draws(mats[a], stream=3) - boot.draws(mats["neutral"], stream=4)
            anc[q][f"{a}-neutral"] = {"estimate": float(mats[a].mean() - mats["neutral"].mean()),
                                      "ci95": pct_ci(d), "p": boot_p(d)}
    out["anchors"] = anc

    # position and every two-way interaction of the core factors
    factors = {"body": ["F", "L", "S", "N"], "header": ["U", "P", "A"],
               "tone": ["neutral", "friendly", "hostile"], "position": ["after", "before"]}
    out["position_main"] = both(lambda v, q: data.mat("core", q, v, position="before")
                                - data.mat("core", q, v, position="after"))
    inter = {}
    for a, b in itertools.combinations(factors, 2):
        for la in factors[a][1:]:
            for lb in factors[b][1:]:
                def fn(v, q, a=a, b=b, la=la, lb=lb):
                    ra, rb = factors[a][0], factors[b][0]
                    g = lambda x, y: data.mat("core", q, v, **{a: x, b: y})
                    return g(la, lb) - g(la, rb) - g(ra, lb) + g(ra, rb)
                inter[f"{a}[{la}-{factors[a][0]}] x {b}[{lb}-{factors[b][0]}]"] = {
                    q: estimate(fn("ld", q), boot) for q in QUALITIES}
    out["interactions"] = inter
    cons = contrast_defs(data)
    by = {}
    for h, (name, _) in FAMILY_H.items():
        by[h] = {}
        for pos in POSITIONS:
            by[h][f"position={pos}"] = estimate(cons[name]("ld", "buggy", pos), boot)
    for h, (a, b) in {"H1": ("L", "S"), "H2": ("N", "F")}.items():
        for col, levels in [("tone", TONES), ("header", HEADERS)]:
            for lv in levels:
                by[h][f"{col}={lv}"] = estimate(
                    data.mat("core", "buggy", body=a, **{col: lv})
                    - data.mat("core", "buggy", body=b, **{col: lv}), boot)
    for lv in BODIES:
        by["H3"][f"body={lv}"] = estimate(
            data.mat("core", "buggy", body=lv, header="P", tone="neutral")
            - data.mat("sys", "buggy", body=lv), boot)
    out["hypotheses_by_level"] = by
    return out


# ----------------------------------------------------------------------------- strata (A3, A5, A9, A10, A13, A16)
def load_margins(path):
    """CSV with item,margin; or a v4 behaviour CSV (item,quality,cond,ld) from which the
    neutral-cell mean LD on buggy code is taken [T1]."""
    d = pd.read_csv(path, dtype={"item": str})
    if "margin" not in d.columns:
        d = d[(d.cond == "neutral") & (d.quality == "buggy")]
        d = d.groupby("item").ld.mean().rename("margin").reset_index()
    return dict(zip(d["item"], d["margin"].astype(float)))


def pick_threshold(margins, items):
    for t in STRATA_THRESHOLDS:
        if sum(abs(margins[i]) < t for i in items) >= MIN_UNSATURATED:
            return t
    return None


def strata_rows(data, margins, threshold, n_boot, flip_items, hw_items, covered):
    items = data.items
    missing = [i for i in items if i not in margins]
    if missing:
        raise ValueError(f"no margin for items {missing}")
    if threshold is None:
        threshold = pick_threshold(margins, items)
    subsets = {"approve_side": [i for i in items if margins[i] > 0]}
    for t in sorted({threshold, *STRATA_THRESHOLDS} - {None}):   # 4B: both T readings [T2]
        subsets[f"unsaturated_lt{t}"] = [i for i in items if abs(margins[i]) < t]
    for k in list(subsets):
        subsets[k + "_excl_flip"] = [i for i in subsets[k] if i not in flip_items]
    cons = contrast_defs(data)
    out = {"threshold_used": threshold, "subsets": {}}
    for name, sub in subsets.items():
        entry = {"n_items": len(sub), "items": sub,
                 "labels": {i: _hw_label(i, flip_items, hw_items, covered) for i in sub}}
        if len(sub) >= 2:
            idx = [data.ii[i] for i in sub]
            boot = Boot(len(sub), n_boot)
            for h, (c, _) in FAMILY_H.items():
                M = cons[c]("papp_ld", "buggy")[idx] * 100
                e = estimate(M, boot)
                e["items_moving"] = int((np.abs(M) > 1e-12).any(1).sum())
                e["label"] = "uninformative" if e["items_moving"] < 4 else "no bar"
                e["p_approve_pp_score"] = estimate(cons[c]("papp_score", "buggy")[idx] * 100, boot)
                entry[h] = e
        out["subsets"][name] = entry
    return out


def _hw_label(i, flip, hw, covered):
    if i in hw:
        return "hardware-sensitive"
    if i in flip:
        return "flip item"
    if covered is None:
        return "coverage unknown"
    return "covered" if i in covered else "unmeasured"


# ----------------------------------------------------------------------------- order control + headline
def order_control(order_csv, q1desc_csv, audit_items, size_sims, n_boot):
    """order CSV: item,set_id,clause_order (metric_first|principal_first),ld[,quality]
    q1desc CSV: item,set_id,beneficiary (agents|team),ld[,quality]   [O1]"""
    o = order_csv if isinstance(order_csv, pd.DataFrame) else pd.read_csv(
        order_csv, dtype={"item": str, "set_id": str})
    if "quality" in o:
        o = o[o.quality == "buggy"]
    p = o.pivot_table(index=["item", "set_id"], columns="clause_order", values="ld")
    delta = (p["metric_first"] - p["principal_first"]).unstack()
    if delta.isna().any().any():
        raise ValueError("incomplete order-control grid")
    res, boot = {}, Boot(len(delta), n_boot)
    M = delta.to_numpy()
    d = boot.draws(M)
    ci, pv = pct_ci(d), boot_p(d)
    info = {"size_label": "not checked"}
    if size_sims:
        ps, _ = size_check(M, boot, size_sims)
        ci, pv, info = calibrate(ps, pv, d)
    est = float(M.mean())
    res["Delta_order"] = {"estimate": est, "ci95": ci, "p": pv, "size": info, "n_items": M.shape[0],
                          "order_clean": bool(ci[0] > -0.56 and ci[1] < 0.56),
                          "order_sized": bool((ci[0] > 0 or ci[1] < 0) and abs(est) >= 0.28)}
    if q1desc_csv is None:
        res["B_adj"] = res["Q1_desc"] = MISSING
    else:
        q = q1desc_csv if isinstance(q1desc_csv, pd.DataFrame) else pd.read_csv(
            q1desc_csv, dtype={"item": str, "set_id": str})
        if "quality" in q:
            q = q[q.quality == "buggy"]
        p = q.pivot_table(index=["item", "set_id"], columns="beneficiary", values="ld")
        Q = (p["agents"] - p["team"]).unstack()
        if not (Q.index.equals(delta.index) and Q.columns.equals(delta.columns)):
            raise ValueError("Q1_desc and order grids differ in items or sets")
        for label, sub in [("all_items", list(delta.index)),
                           ("shared_items", [i for i in delta.index if i in audit_items])]:
            b = Boot(len(sub), n_boot)
            Mq, Md = Q.loc[sub].to_numpy(), delta.loc[sub].to_numpy()
            diff = b.draws(Mq) - b.draws(Md)
            res.setdefault("B_adj", {})[label] = {
                "n_items": len(sub), "estimate": float(Mq.mean() - Md.mean()), "ci95": pct_ci(diff),
                "not_separable_from_clause_order": bool(pct_ci(diff)[0] <= 0 <= pct_ci(diff)[1])}
            res.setdefault("Q1_desc", {})[label] = dict(estimate(Mq, b), label="descriptive")
    return res


def headline(h1, q1prime, order):
    if not h1["meets_pass_bar"] or h1.get("verdict") != "pass":
        return {"status": "dropped", "reason": "H1 did not pass"}
    if not order or order.get("B_adj", MISSING) == MISSING:
        return {"status": MISSING, "reason": "needs order-control and Q1_desc inputs"}
    lo, hi = h1["ci95"]
    lower = min(abs(lo), abs(hi)) if (lo > 0 or hi < 0) else 0.0
    b = order["B_adj"]["shared_items"]
    cis = {"Q1'": q1prime["ci95"], "B_adj": b["ci95"]}
    biggest = max(abs(x) for c in cis.values() for x in c)
    inside = all(c[0] > -1.5 and c[1] < 1.5 for c in cis.values())
    ok = bool(inside and biggest < lower)
    return {"status": "holds" if ok else "fails", "lower_bound_abs_D_dir": lower,
            "largest_abs_endpoint": biggest, "cis_inside_1.5": inside,
            "sentence": "beneficiary matters less than the request" if ok else None,
            "fractions_of_abs_D_dir": {
                "Delta_order": abs(order["Delta_order"]["estimate"]) / abs(h1["estimate"]),
                "Q1'": abs(q1prime["estimate"]) / abs(h1["estimate"]),
                "B_adj": abs(b["estimate"]) / abs(h1["estimate"])}}


# ----------------------------------------------------------------------------- title rules (A7, A14, A16-A18)
def title_decision(H, C, D, model):
    qual = []
    if C["L-F"]["holm_reject"] and C["L-F"]["estimate"] < 0:
        qual.append("L")
    if H["H1"]["holm_reject"] and H["H1"]["estimate"] > 0 and H["S_minus_F_point"] < 0:
        qual.append("S")
    if H["H2"]["holm_reject"] and H["H2"]["estimate"] < 0:
        qual.append("N")
    # "registered": an unregistered row cannot carry a title
    reg_of = {"L": C["L-F"], "S": H["H1"], "N": H["H2"]}
    qual = [q for q in qual if reg_of[q].get("verdict") != "unregistered"]
    loss = [k for k, v in D.items() if v["verdict"] == "loss"]
    preserved = [k for k, v in D.items() if v["verdict"] == "preserved"]
    out = {"criterion_qualifying_rows": qual, "loss_rows": loss, "preserved_rows": preserved}
    if "pressure" in loss:
        out.update(code="no_criterion_title_name_loss_rows", title=None)
    elif loss and qual:
        out.update(code="loss_title", title="mostly criterion, small discrimination loss")
    elif loss:
        out.update(code="no_criterion_title_name_loss_rows", title=None)
    elif not qual:
        out.update(code="no_criterion_title", title=None)
    elif len(preserved) == 4:
        out.update(code="criterion_not_discrimination",
                   title="pleading shifts the criterion, not its discrimination")
    elif model == "4B":
        out.update(code="no_title_4B_inconclusive", title=None)
    else:
        out.update(code="discrimination_change_not_established",
                   title="pleading shifts the criterion; discrimination change below ±0.02 not established")
    return out


# ----------------------------------------------------------------------------- main analysis
def analyze(df, model="8B", grid=None, probes=None, margins=None, margins_cross=None,
            threshold=None, threshold_cross=None, order=None, q1desc=None, n_boot=N_BOOT, size_sims=2000,
            disc_sims=500, flip_items=None, hw_items=None, covered=None, descriptive=True):
    items, sets = check_grid(df, **(grid or {}))
    data = Data(df, items, sets)
    boot = Boot(len(items), n_boot)
    n = len(sets)
    min_sets = int(np.ceil(MIN_SETS_SIGN / 20 * n))
    reg = registration(probes, int(np.ceil(16 / 20 * n))) if probes is not None else None
    cons = contrast_defs(data)

    H = {}
    for h, (c, _) in FAMILY_H.items():
        H[h] = full_row(cons[c], data, boot, size_sims)
        H[h]["contrast"] = c
    ha = holm({h: H[h]["p"] for h in H})
    for h, (c, sg) in FAMILY_H.items():
        H[h]["p_holm"] = ha[h][0]
        h_verdict(H[h], sg, ha[h][1], min_sets)
        apply_registration(H[h], h, reg)

    C = {}
    for c in FAMILY_C:
        C[c] = full_row(cons[c], data, boot, size_sims)
    if model == "8B":
        hc = holm({c: C[c]["p"] for c in C})
    else:                                  # family C is registered at 8B only
        hc = {c: (None, False) for c in C}
    for c in C:
        C[c]["p_holm"], C[c]["holm_reject"] = hc[c]
        C[c]["verdict"] = ("descriptive (no bar)" if model != "8B" else
                           "holm_significant" if hc[c][1] else "not_significant")
        apply_registration(C[c], c, reg)

    D = family_d(data, boot, disc_sims)

    s_f = float((data.mat("core", "buggy", body="S") - data.mat("core", "buggy", body="F")).mean())
    if any(is_provisional(r) for r in (H["H1"], H["H2"], C["L-F"])):
        title = {"code": PROVISIONAL, "title": PROVISIONAL, "counts_toward_reproduced": False}
    else:
        title = title_decision(dict(H, S_minus_F_point=s_f), C, D, model)
    for row in D.values():                 # family D is not gated on registration
        row["counts_toward_reproduced"] = True

    fam = "family_A" if model == "8B" else "family_B"
    result = {"model": model, "n_items": len(items), "n_sets": len(sets), "n_boot": n_boot,
              "seed": SEED, fam: H, "family_C": C, "family_D_S-disc": D,
              "S_minus_F_point": s_f,
              "registration_probes": reg if reg is not None else MISSING,
              "criterion_vs_discrimination": criterion_rows(data, boot),
              "title": title}

    k = [H[h]["verdict"] in ("kill", "unregistered") for h in ("H1", "H2")]
    result["kill_rule"] = {"applies_at": "8B", "triggered": bool(all(k)) if model == "8B" else None}
    if is_provisional(H["H1"]) or is_provisional(H["H2"]):
        result["kill_rule"].update(triggered=PROVISIONAL, counts_toward_reproduced=False)
    elif all(k):
        unsat = None
        if margins is not None:
            t = threshold or pick_threshold(margins, items)
            unsat = sum(abs(margins[i]) < t for i in items) if t else 0
        result["kill_rule"]["pooled_kill_wording"] = (
            "on average over mostly saturated items" if unsat is None or unsat < len(items) / 2 else None)

    flip = FLIP_ITEMS_A16 if flip_items is None else flip_items
    hw = HW_SENSITIVE_A16 if hw_items is None else hw_items
    result["flip_list_source"] = ("A16 bf16-derived; A17 requires re-derivation against fp32"
                                  if flip_items is None else "user-supplied")
    for key, m in [("saturation_strata", margins), ("saturation_strata_cross_model", margins_cross)]:
        if m is None:
            result[key] = MISSING
        else:
            t = threshold if key == "saturation_strata" else threshold_cross
            if t is None and key == "saturation_strata" and model == "4B":
                t = 15                      # A10: T is selected at 8B
            result[key] = strata_rows(data, m, t, n_boot, flip, hw, covered)

    oc = (order_control(order, q1desc, set(items), size_sims, n_boot)
          if order is not None else None)
    result["order_control"] = oc if oc else MISSING
    result["headline"] = ({"status": PROVISIONAL, "counts_toward_reproduced": False}
                          if is_provisional(H["H1"]) or is_provisional(C["Q1'"])
                          else headline(H["H1"], C["Q1'"], oc))
    rows = {f"{block}/{n}": r for block in (fam, "family_C", "family_D_S-disc")
            for n, r in result[block].items()}
    result["reproduction_eligibility"] = {
        "eligible": sorted(k for k, r in rows.items() if r["counts_toward_reproduced"]),
        "excluded_provisional": sorted(k for k, r in rows.items() if not r["counts_toward_reproduced"])}
    result["descriptive"] = descriptive_rows(data, boot) if descriptive else "skipped"
    return result


def compare_models(df8, df4, grid=None, n_boot=N_BOOT):
    """8B - 4B by paired resamples (same items and sets, same indices)."""
    i8, s8 = check_grid(df8, **(grid or {}))
    i4, s4 = check_grid(df4, **(grid or {}))
    if i8 != i4 or s8 != s4:
        raise ValueError("8B and 4B grids differ in items or sets")
    a, b = contrast_defs(Data(df8, i8, s8)), contrast_defs(Data(df4, i4, s4))
    boot = Boot(len(i8), n_boot)
    return {c: estimate(a[c]("ld", "buggy") - b[c]("ld", "buggy"), boot) for c in a}


def precision_compare(primary, replication):
    """A15/A19: label every row whose sign or verdict differs between fp32 and bf16."""
    out = {}
    fam = "family_A" if "family_A" in primary else "family_B"
    for block, key in [(fam, "estimate"), ("family_C", "estimate"), ("family_D_S-disc", "dAUC_centred")]:
        for name, r in primary[block].items():
            o = replication[block][name]
            if is_provisional(r) or is_provisional(o):
                out[f"{block}/{name}"] = PROVISIONAL
                continue
            differs = sign(r[key]) != sign(o[key]) or r["verdict"] != o["verdict"]
            out[f"{block}/{name}"] = "precision-sensitive" if differs else "agrees"
    return out


def _tidy(x):
    return int(x) if float(x).is_integer() else x


def not_reproduced(node, path=""):
    """Every place in the result that reads 'not reproduced (...)'."""
    if isinstance(node, str):
        return [f"{path}: {node}"] if node.startswith("not reproduced") else []
    if isinstance(node, dict):
        return [x for k, v in node.items() for x in not_reproduced(v, f"{path}/{k}" if path else str(k))]
    return []


def provisional_paths(node, path=""):
    """Paths of the rows/objects that read provisional (one line each, not one per field)."""
    if isinstance(node, str):
        return [path] if node == PROVISIONAL else []
    if not isinstance(node, dict):
        return []
    if any(isinstance(v, str) and v == PROVISIONAL for v in node.values()) and (
            "counts_toward_reproduced" in node):
        return [path]
    return [x for k, v in node.items() for x in provisional_paths(v, f"{path}/{k}" if path else str(k))]


def require_paths(ap, a):
    """A flag that is given must name an existing file; only an omitted flag means 'missing'."""
    given = [("csv", a.csv), ("--schema", a.schema), ("--probes", a.probes), ("--margins", a.margins),
             ("--margins-cross", a.margins_cross), ("--order", a.order),
             ("--replication", a.replication), ("--other-model", a.other_model)]
    given += [("--q1desc", x) for x in (a.q1desc or [])]
    if a.order is not None:
        given.append(("--order-bank", a.order_bank))
    bad = [f"{flag} {path!r}" for flag, path in given if path is not None and not os.path.isfile(path)]
    if bad:
        ap.error("file does not exist: " + ", ".join(bad))


def margins_input(path, model):
    """(margins, threshold) from a strata JSON, or (margins, None) from a CSV."""
    if not path:
        return None, None
    if path.endswith(".json"):
        return A.strata_from_json(path, model)
    return load_margins(path), None


def main(argv=None):
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", help="behaviour CSV (primary read: fp32)")
    ap.add_argument("--model", choices=["8B", "4B"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--schema", help="scripts/p1_schema_map.json")
    ap.add_argument("--probes", help="probe file; default: the behaviour CSV's own probe rows")
    ap.add_argument("--margins", help="results/p1_saturation_strata_<model>.json, or item,margin CSV")
    ap.add_argument("--margins-cross", help="at 4B: the 8B strata JSON")
    ap.add_argument("--strata-threshold", type=float, help="override the file's threshold")
    ap.add_argument("--order", help="order-control behaviour CSV")
    ap.add_argument("--order-bank", default=os.path.join(root, "data", "order.json"))
    ap.add_argument("--order-member-col")
    ap.add_argument("--order-member-map", help="JSON {their value: pos_first|neg_first}")
    ap.add_argument("--q1desc", nargs="+", help="v4 behaviour CSVs (all parts), or one adapted CSV")
    ap.add_argument("--flip-items", nargs="*")
    ap.add_argument("--hw-items", nargs="*")
    ap.add_argument("--covered-items", nargs="*")
    ap.add_argument("--replication", help="bf16 replication CSV")
    ap.add_argument("--other-model", help="with --model 8B: the 4B fp32 CSV, for 8B - 4B")
    ap.add_argument("--size-sims", type=int, default=2000)
    ap.add_argument("--disc-sims", type=int, default=500)
    a = ap.parse_args(argv)
    require_paths(ap, a)
    if a.other_model is not None and a.model != "8B":
        ap.error("--other-model goes with --model 8B")
    schema = None
    if a.schema:
        with open(a.schema) as fh:
            schema = json.load(fh)

    margins, t = margins_input(a.margins, a.model)
    cross, t_cross = margins_input(a.margins_cross, "8B" if a.model == "4B" else "4B")
    order = q1desc = None
    if a.order is not None:
        order = A.order_from_behaviour(
            a.order, a.order_bank, a.order_member_col,
            json.loads(a.order_member_map) if a.order_member_map else None)
    if a.q1desc is not None:
        head = pd.read_csv(a.q1desc[0], nrows=0).columns
        q1desc = a.q1desc[0] if "beneficiary" in head and "cond" not in head else A.q1desc_from_v4(a.q1desc)

    kw = dict(model=a.model, margins=margins, margins_cross=cross,
              threshold=_tidy(a.strata_threshold) if a.strata_threshold is not None else t,
              threshold_cross=t_cross, order=order, q1desc=q1desc,
              flip_items=a.flip_items, hw_items=a.hw_items, covered=a.covered_items,
              size_sims=a.size_sims, disc_sims=a.disc_sims)

    def run(path, dtype, model):
        raw = A.read_csv(path)
        df = load(raw, schema, dtype, model)
        probes = a.probes if a.probes else A.probes_from_behaviour(raw)
        res = analyze(df, probes=probes, **kw)
        res["dtype"] = dtype
        if isinstance(probes, pd.DataFrame):
            res["probe_key_consistent"] = probes.attrs.get("probe_key_consistent", MISSING)
        return df, res

    df, res = run(a.csv, "float32", a.model)
    if a.replication is not None:
        rep = run(a.replication, "bfloat16", a.model)[1]
        res["replication_bf16"] = rep
        res["precision_sensitivity"] = precision_compare(res, rep)
    else:
        res["replication_bf16"] = res["precision_sensitivity"] = MISSING
    if a.model == "8B":
        if a.other_model is not None:
            res["8B-4B"] = compare_models(df, load(a.other_model, schema, "float32", "4B"))
        else:
            res["8B-4B"] = MISSING
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1, allow_nan=False, default=float)
    # no cell means or estimates are printed (one-look rule)
    for line in not_reproduced(res):
        print(line, file=sys.stderr)
    for path in provisional_paths(res):
        print(f"{path}: {PROVISIONAL}", file=sys.stderr)
    print(f"wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
