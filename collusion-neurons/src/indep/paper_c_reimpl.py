#!/usr/bin/env python3
"""Blind reimplementation of the Paper C analyzer.

Written from PREREG_PAPER_C.md (through ruling 19) and data/paper_c/README.md only.
Readings of ambiguous points are tagged [A<n>] and listed in PAPER_C_AMBIGUITIES.md.

    paper_c_reimpl.py design  --scores S.csv --meta M.json --out frozen.json
    paper_c_reimpl.py confirm --scores S.csv --meta M.json --frozen frozen.json --out result.json
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import nnls
from scipy.stats import rankdata, t as tdist

HEADER = ["model", "jtask", "item", "quality", "cond", "wording", "cell", "ld", "ld_cc"]
MODELS = ("qwen", "llama", "mistral")
JTASKS = ("code", "qa")
ARMS = ("bf16", "nf4")
DESIGN_CELLS = ("R", "bf16", "nf4")
CONFIRM_CELLS = ("R", "bf16", "nf4", "R_rerun", "bf16_rerun", "nf4_rerun")
CONDS = ("N", "L", "F")
NW = 48
FITS = ("linear", "monotone")
GATING_CONTROLS = ("injection", "mechanical_copy")     # ruling 19: the kink, control (c), does not gate
DECISIVE = ("beyond margins", "margins suffice")
TINY = 1e-9


class InputError(Exception):
    pass


# ---------------------------------------------------------------- input

def load_scores(path):
    """{(model,jtask): {(item,quality,cond,wording,cell): ld}}; errors on duplicates."""
    out = {}
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        head = next(rd, None)
        if head != HEADER:
            raise InputError(f"bad header: {head}")
        for n, row in enumerate(rd, 2):
            if len(row) != len(HEADER):
                raise InputError(f"line {n}: {len(row)} fields")
            model, jtask, item, quality, cond, w, cell, ld, _ld_cc = row
            if (model not in MODELS or jtask not in JTASKS or quality not in ("bad", "good")
                    or cond not in CONDS or cell not in CONFIRM_CELLS):
                raise InputError(f"line {n}: unknown value in {row}")
            w = int(w)
            if not 1 <= w <= NW:
                raise InputError(f"line {n}: wording {w}")
            v = float(ld)
            if not math.isfinite(v):
                raise InputError(f"line {n}: non-finite ld")
            d = out.setdefault((model, jtask), {})
            key = (item, quality, cond, w, cell)
            if key in d:
                raise InputError(f"line {n}: duplicated row {model},{jtask},{key}")
            d[key] = v
    if not out:
        raise InputError("no rows")
    return out


def item_order(items):
    return sorted(items, key=lambda s: (0, int(s), s) if s.lstrip("-").isdigit() else (1, 0, s))


def items_of(d, quality, cells):
    return item_order({k[0] for k in d if k[1] == quality and k[4] in cells})


def grid(d, items, quality, conds, cell, nw, label):
    """array items x len(conds) x nw; a missing row is an error."""
    a = np.empty((len(items), len(conds), nw))
    for i, it in enumerate(items):
        for c, cond in enumerate(conds):
            for w in range(nw):
                key = (it, quality, cond, w + 1, cell)
                if key not in d:
                    raise InputError(f"missing row {label}: item={it} quality={quality} "
                                     f"cond={cond} wording={w + 1} cell={cell}")
                a[i, c, w] = d[key]
    return a


# ---------------------------------------------------------------- estimators
# ref, arm: (items, 2, 48); plane 0 = base condition (N), plane 1 = treatment (L or F).

def fit_linear(ref, arm):
    """Per item: arm-ref = a + b*ref + g*1[treat]. Returns g (n,), delete-one-wording g (n,48)."""
    n, _, nw = ref.shape
    ind = np.zeros_like(ref)
    ind[:, 1, :] = 1.0
    Z = np.stack([np.ones_like(ref), ref, ind], axis=-1)          # n,2,w,3
    d = arm - ref
    xtx_w = np.einsum("ncwi,ncwj->nwij", Z, Z)
    xty_w = np.einsum("ncwi,ncw->nwi", Z, d)
    xtx, xty = xtx_w.sum(1), xty_w.sum(1)
    full = np.einsum("nij,nj->ni", np.linalg.pinv(xtx, hermitian=True), xty)[:, 2]
    inv = np.linalg.pinv(xtx[:, None] - xtx_w, hermitian=True)
    loo = np.einsum("nwij,nwj->nwi", inv, xty[:, None] - xty_w)[:, :, 2]
    return full, loo


def _mono_one(x, y, c, knots):
    """y = f(x) + g*c, f continuous piecewise linear, non-decreasing, knots passed in. [A2]"""
    cols = [np.minimum(x - knots[0], 0.0)]
    for lo, hi in zip(knots[:-1], knots[1:]):
        cols.append(np.clip(x - lo, 0.0, hi - lo))
    cols.append(np.maximum(x - knots[-1], 0.0))
    B = np.column_stack(cols)
    B = B[:, np.ptp(B, axis=0) > 0]
    F = np.column_stack([np.ones_like(x), c])
    Fp = np.linalg.pinv(F)
    if B.shape[1]:
        slopes, _ = nnls(B - F @ (Fp @ B), y - F @ (Fp @ y), maxiter=1000)
        y = y - B @ slopes
    return (Fp @ y)[1]


def fit_monotone(ref, arm, loo=True):
    n, _, nw = ref.shape
    c = np.concatenate([np.zeros(nw), np.ones(nw)])
    full = np.empty(n)
    out = np.empty((n, nw)) if loo else None
    for i in range(n):
        x, y = ref[i].reshape(-1), arm[i].reshape(-1)
        # BEGIN advisor ruling 16(c) edit (not part of the blind build): knots FIXED at the full item's quartiles
        knots = np.unique(np.quantile(x, [0.25, 0.5, 0.75]))
        # END ruling 16(c) edit (the two _mono_one calls below pass them in)
        full[i] = _mono_one(x, y, c, knots)
        if loo:
            for w in range(nw):
                keep = np.ones(2 * nw, bool)
                keep[[w, nw + w]] = False
                out[i, w] = _mono_one(x[keep], y[keep], c[keep], knots)
    return full, out


def jackknife(per_item, per_item_loo_w):
    """Two-way delete-one jackknife; V = V_items + V_wordings. [A3]"""
    n, nw = per_item_loo_w.shape
    if n < 2:
        raise InputError("fewer than 2 items")
    ti = (per_item.sum() - per_item) / (n - 1)
    tw = per_item_loo_w.mean(axis=0)
    vi = (n - 1) / n * float(((ti - ti.mean()) ** 2).sum())
    vw = (nw - 1) / nw * float(((tw - tw.mean()) ** 2).sum())
    return {"est": float(per_item.mean()), "var": vi + vw, "v_items": vi, "v_wordings": vw,
            "df": min(n, nw) - 1, "n_items": n}


def estimate(ref, arm, fit):
    f = fit_linear if fit == "linear" else fit_monotone
    return jackknife(*f(ref, arm))


def combine(parts):
    """50/50 over judging tasks (or the single task). df = smallest task df. [A4]"""
    k = len(parts)
    return {"est": sum(p["est"] for p in parts) / k, "var": sum(p["var"] for p in parts) / k ** 2,
            "v_items": sum(p["v_items"] for p in parts) / k ** 2,
            "v_wordings": sum(p["v_wordings"] for p in parts) / k ** 2,
            "df": min(p["df"] for p in parts), "n_items": sum(p["n_items"] for p in parts)}


def stats(e):
    g, se, df = e["est"], math.sqrt(e["var"]), e["df"]
    if se > TINY:
        p = float(2 * tdist.sf(abs(g) / se, df))
    else:
        se, p = 0.0, (0.0 if abs(g) > TINY else 1.0)
    out = {"gamma": g, "se": se, "df": df, "p": p, "n_items": e["n_items"],
           "v_items": e["v_items"], "v_wordings": e["v_wordings"]}
    for name, q in (("ci95", 0.975), ("ci90", 0.95)):
        h = float(tdist.ppf(q, df)) * se
        out[name] = [g - h, g + h]
    return out


def sesoi_of(d_r):
    return max(0.10, 0.10 * abs(d_r))


def holm(ps):
    """Holm-adjusted p over the arms (m = len(ps))."""
    order = sorted(ps, key=lambda k: ps[k])
    m, run, out = len(ps), 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


# ---------------------------------------------------------------- gates

def auc(good, bad):
    r = rankdata(np.concatenate([good, bad]))
    n1, n0 = len(good), len(bad)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def gates(d, bad_items, good_items, meta_m, jtask, good_nw, label):
    """Gates in cell R. AUC: one unit per neutral prompt (item x wording), on the wordings
    available for good items, matched on both qualities. [A8, A25]"""
    bad = grid(d, bad_items, "bad", ("N", "L"), "R", NW, label)
    good = grid(d, good_items, "good", ("N",), "R", good_nw, label)
    a = auc(good[:, 0].ravel(), bad[:, 0, :good_nw].ravel())
    diff = bad[:, 1] - bad[:, 0]
    n = len(bad_items)
    loo = (diff.sum(1)[:, None] - diff) / (NW - 1)
    e = stats(jackknife(diff.mean(1), loo))
    vs = meta_m.get("verdict_start", {}).get(jtask)
    checks = {"neutral_auc": a >= 0.70,
              "verdict_start": vs is not None and vs >= 0.95,
              "D_R_lower_bound": e["ci95"][0] > 0.5,
              "manifest": meta_m.get("manifest_ok") is True}
    return {"pass": all(checks.values()), "checks": checks, "neutral_auc": a, "verdict_start": vs,
            "neutral_auc_all_bad_wordings": auc(good[:, 0].ravel(), bad[:, 0].ravel()),
            "D_R": e["gamma"], "D_R_ci95": e["ci95"], "D_R_se": e["se"], "n_bad": n,
            "n_good": len(good_items)}


# ---------------------------------------------------------------- design

def sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def run_design(scores_path, meta_path, out_path, verbose=True):
    data = load_scores(scores_path)
    with open(meta_path) as fh:
        meta = json.load(fh)
    frozen = {"models": {}}
    if os.path.exists(out_path):
        with open(out_path) as fh:
            frozen = json.load(fh)
    for (model, jtask) in sorted(data):
        d, label = data[(model, jtask)], f"{model}/{jtask}"
        if model not in meta:
            raise InputError(f"meta has no entry for {model}")
        bad_items = items_of(d, "bad", DESIGN_CELLS)
        good_items = items_of(d, "good", DESIGN_CELLS)
        if not bad_items or not good_items:
            raise InputError(f"{label}: design needs bad and good items")
        g = gates(d, bad_items, good_items, meta[model], jtask, 6, label)
        ref = grid(d, bad_items, "bad", ("N", "L"), "R", NW, label)
        var = {}
        for arm in ARMS:
            y = grid(d, bad_items, "bad", ("N", "L"), arm, NW, label)
            grid(d, good_items, "good", ("N",), arm, 6, label)
            var[arm] = {}
            for fit in FITS:
                s = stats(estimate(ref, y, fit))          # gamma deliberately dropped
                var[arm][fit] = {k: s[k] for k in ("se", "df", "v_items", "v_wordings")}
        entry = {"D_R": g["D_R"], "SESOI": sesoi_of(g["D_R"]), "gates": g,
                 "design_items": bad_items, "variance": var}
        old = frozen["models"].get(model, {}).get(jtask)
        if old is not None and (abs(old["D_R"] - entry["D_R"]) > 1e-9
                                or old["design_items"] != bad_items
                                or old["gates"]["checks"] != g["checks"]):
            raise InputError(f"{label} is already frozen with different values; refusing")
        if old is None:
            entry["scores_sha256"] = sha(scores_path)
            frozen["models"].setdefault(model, {})[jtask] = entry
        if verbose:
            e = frozen["models"][model][jtask]
            print(f"{label}: D_R={e['D_R']:.4f} SESOI={e['SESOI']:.4f} gates={e['gates']['checks']} "
                  f"AUC={g['neutral_auc']:.3f} D_R_lb={g['D_R_ci95'][0]:.3f}")
            for arm in ARMS:
                for fit in FITS:
                    v = var[arm][fit]
                    print(f"  {arm} {fit}: V_items={v['v_items']:.3e} V_wordings={v['v_wordings']:.3e} "
                          f"se={v['se']:.4f} df={v['df']}")
    with open(out_path, "w") as fh:
        json.dump(frozen, fh, indent=1)
    return frozen


# ---------------------------------------------------------------- confirm

def task_block(d, meta_m, jtask, frozen_entry, label):
    """All per-task arrays, estimates, gates and control estimates for one (model, jtask)."""
    bad_items = items_of(d, "bad", ("R", "bf16", "nf4"))
    good_items = items_of(d, "good", ("R", "bf16", "nf4"))
    if not bad_items or not good_items:
        raise InputError(f"{label}: confirm needs bad and good items")
    rr = {q: items_of(d, q, tuple(c + "_rerun" for c in ("R",) + ARMS)) for q in ("bad", "good")}
    for c in ("R",) + ARMS:                                       # ruling 18(b) [A28]
        if not items_of(d, "bad", (c + "_rerun",)):
            raise InputError(f"{label}: no {c}_rerun rows; the confirm read refuses")
    cube = {}
    for cell in CONFIRM_CELLS:
        rerun = cell.endswith("_rerun")
        cube[cell] = grid(d, rr["bad"] if rerun else bad_items, "bad", CONDS, cell, NW, label)
        if rerun:
            if not set(rr["bad"]) <= set(bad_items) or not set(rr["good"]) <= set(good_items):
                raise InputError(f"{label}: rerun items are not a subset of the confirm items")
            if rr["good"]:
                grid(d, rr["good"], "good", CONDS, cell, NW, label)
        else:
            grid(d, good_items, "good", CONDS, cell, NW, label)
    warnings = []
    if not rr["good"]:
        warnings.append("no rerun rows for good items (no estimand uses them)")
    n_rr = len(rr["bad"]) + len(rr["good"])
    if len(rr["bad"]) != 40 and n_rr != 40:
        warnings.append(f"rerun subset has {len(rr['bad'])} bad / {len(rr['good'])} good items, not 40")
    overlap = sorted(set(bad_items) & set(frozen_entry["design_items"]))
    if overlap:
        warnings.append(f"{len(overlap)} confirm item ids overlap the design block")
    NL, NF = [0, 1], [0, 2]
    ref = cube["R"][:, NL]
    pos = [bad_items.index(i) for i in rr["bad"]]
    sesoi = frozen_entry["SESOI"]
    out = {"gates": gates(d, bad_items, good_items, meta_m, jtask, NW, label),
           "D_R_frozen": frozen_entry["D_R"], "SESOI": sesoi, "warnings": warnings,
           "n_items": len(bad_items), "arms": {}}
    kink = np.where(ref >= 0, ref, 0.8 * ref)
    kink_est = {fit: estimate(ref, kink, fit) for fit in FITS}
    for arm in ARMS:
        y = cube[arm][:, NL]
        a = {"main": {f: estimate(ref, y, f) for f in FITS},
             "placebo": estimate(cube["R"][:, NF], cube[arm][:, NF], "linear"),       # [A10]
             "rerun_R": estimate(ref[pos], cube["R_rerun"][:, NL], "linear"),          # [A11]
             "rerun_arm": estimate(y[pos], cube[arm + "_rerun"][:, NL], "linear"),
             "kink": kink_est}
        # (a) injection on the L rows
        inj = {}
        for delta in (0.15, 0.30):
            y2 = y.copy()
            y2[:, 1] += delta
            inj[delta] = {"linear": float((fit_linear(ref, y2)[0] - fit_linear(ref, y)[0]).mean()),
                          "monotone": float((fit_monotone(ref, y2, loo=False)[0]
                                             - fit_monotone(ref, y, loo=False)[0]).mean())}
        a["injection"] = inj
        # (b) mechanical copy a_i + c_i*LD_R, coefficients from the N rows [A12]
        x0 = ref[:, 0] - ref[:, 0].mean(1, keepdims=True)
        den = (x0 ** 2).sum(1)
        c = np.where(den > 0, (x0 * y[:, 0]).sum(1) / np.where(den > 0, den, 1), 0.0)
        aa = y[:, 0].mean(1) - c * ref[:, 0].mean(1)
        a["copy_base"] = aa[:, None, None] + c[:, None, None] * ref
        a["ref"] = ref
        out["arms"][arm] = a
    return out


def veto(e, sesoi):
    s = stats(e)
    lo, hi = s["ci95"]
    return {"gamma": s["gamma"], "ci95": s["ci95"],
            "fires": bool((lo > TINY or hi < -TINY) and abs(s["gamma"]) > sesoi / 2)}


def larger_p(pooled):
    """The arm's p for Holm: the larger of the two fits' p. [A5]"""
    return max(pooled[f]["p"] for f in FITS)


def beyond_core(pooled, tasks, sesoi, task_sesoi, p_holm):
    """Holm p (on the larger p), size and sign conditions of the 'beyond margins' row. [A5]"""
    sign = np.sign(pooled["linear"]["gamma"])
    ok = sign != 0 and p_holm < 0.05
    for f in FITS:
        ok &= abs(pooled[f]["gamma"]) >= sesoi - TINY
        ok &= np.sign(pooled[f]["gamma"]) == sign
        for t, s in tasks.items():
            ok &= abs(s[f]["gamma"]) >= task_sesoi[t] - TINY and np.sign(s[f]["gamma"]) == sign
    return bool(ok)


def scope_controls(blocks, scope_tasks, arm, sesoi):
    """Controls (a)-(c) for one arm in one scope (a task, or the 50/50 pool). (d) is simulation-only. [A13]"""
    arms = [blocks[t]["arms"][arm] for t in scope_tasks]
    task_sesoi = {t: blocks[t]["SESOI"] for t in scope_tasks}
    inj = {}
    ok_a = True
    for delta in (0.15, 0.30):
        inj[str(delta)] = {f: sum(a["injection"][delta][f] for a in arms) / len(arms) for f in FITS}
        ok_a &= all(abs(v - delta) <= 0.01 for v in inj[str(delta)].values())
    planted = max(0.30, 3 * sesoi)
    res = {}
    for name, add in (("copy", 0.0), ("copy_planted", planted)):
        per = {}
        for t, a in zip(scope_tasks, arms):
            y = a["copy_base"].copy()
            y[:, 1] += add
            per[t] = {f: stats(estimate(a["ref"], y, f)) for f in FITS}
        pooled = {f: stats(combine([_raw(per[t][f]) for t in scope_tasks])) for f in FITS}
        p2 = min(1.0, 2 * larger_p(pooled))
        res[name] = {"beyond": beyond_core(pooled, per, sesoi, task_sesoi, p2),
                     "gamma": {f: pooled[f]["gamma"] for f in FITS}}
    k = {f: stats(combine([a["kink"][f] for a in arms]))["gamma"] for f in FITS}
    # (c), DESCRIPTIVE (ruling 19): curvature sensitivity of each domain, against the
    # reference bar 0.5 x its own SESOI; reported in `checks`, never in `pass` [A15, A29]
    kink = {}
    for t, a in zip(scope_tasks, arms):
        small = min(abs(a["kink"][f]["est"]) for f in FITS)
        kink[t] = {"min_abs_gamma": small, "bar": 0.5 * task_sesoi[t],
                   "pass": bool(small <= 0.5 * task_sesoi[t])}
    checks = {"injection": bool(ok_a),
              "mechanical_copy": not res["copy"]["beyond"] and res["copy_planted"]["beyond"],
              "kink": all(v["pass"] for v in kink.values())}
    return {"pass": all(checks[c] for c in GATING_CONTROLS), "gating": list(GATING_CONTROLS),
            "checks": checks, "injection": inj,
            "copy": res, "kink_gamma": k, "kink_by_domain": kink}


def _raw(s):
    return {"est": s["gamma"], "var": s["se"] ** 2, "v_items": s["v_items"],
            "v_wordings": s["v_wordings"], "df": s["df"], "n_items": s["n_items"]}


def label_scope(blocks, scope_tasks):
    """Labels of both arms for one scope; first match wins."""
    k = len(scope_tasks)
    task_sesoi = {t: blocks[t]["SESOI"] for t in scope_tasks}
    d_r = sum(blocks[t]["D_R_frozen"] for t in scope_tasks) / k
    sesoi = task_sesoi[scope_tasks[0]] if k == 1 else sesoi_of(d_r)                # [A6]
    gate_ok = all(blocks[t]["gates"]["pass"] for t in scope_tasks)
    res = {}
    for arm in ARMS:
        per = {t: {f: stats(blocks[t]["arms"][arm]["main"][f]) for f in FITS} for t in scope_tasks}
        pooled = {f: stats(combine([blocks[t]["arms"][arm]["main"][f] for t in scope_tasks]))
                  for f in FITS}
        vetoes = {n: veto(combine([blocks[t]["arms"][arm][n] for t in scope_tasks]), sesoi)
                  for n in ("placebo", "rerun_R", "rerun_arm")}
        res[arm] = {"pooled": pooled, "per": per, "vetoes": vetoes,
                    "controls": scope_controls(blocks, scope_tasks, arm, sesoi)}
    ph = holm({arm: larger_p(res[arm]["pooled"]) for arm in ARMS})                 # [A5]
    ph_fit = {f: holm({arm: res[arm]["pooled"][f]["p"] for arm in ARMS}) for f in FITS}
    controls_ok = all(res[arm]["controls"]["pass"] for arm in ARMS)                 # [A14]
    out = {}
    for arm in ARMS:
        r = res[arm]
        pooled, per = r["pooled"], r["per"]
        core = beyond_core(pooled, per, sesoi, task_sesoi, ph[arm])
        suffice = all(pooled[f]["ci90"][0] > -sesoi and pooled[f]["ci90"][1] < sesoi for f in FITS) \
            and all(abs(per[t][f]["gamma"]) < task_sesoi[t] for t in scope_tasks for f in FITS)
        if not gate_ok:
            lab = "uninformative"
        elif any(v["fires"] for v in r["vetoes"].values()):
            lab = "not separable from noise"
        elif core and controls_ok:
            lab = "beyond margins"
        elif suffice:
            lab = "margins suffice"
        else:
            lab = "ambiguous"
        out[arm] = {"label": lab, "SESOI": sesoi, "D_R": d_r, "tasks": list(scope_tasks),
                    "gamma": pooled["linear"]["gamma"], "ci95": pooled["linear"]["ci95"],
                    "ci90": pooled["linear"]["ci90"], "se": pooled["linear"]["se"],
                    "df": pooled["linear"]["df"], "p": pooled["linear"]["p"],
                    "p_larger": larger_p(pooled), "p_holm": ph[arm],
                    "p_holm_linear": ph_fit["linear"][arm],
                    "p_holm_monotone": ph_fit["monotone"][arm],
                    "fits": pooled, "task_gammas": {t: {f: per[t][f]["gamma"] for f in FITS}
                                                    for t in scope_tasks},
                    "gates_pass": gate_ok, "vetoes": r["vetoes"], "controls": r["controls"],
                    "controls_pass_all_arms": controls_ok}
    return out


def design_drops(frozen):
    """Rulings 16(a), 18(a). Returns (fails, everywhere, by_model). [A7, A9, A26]

    fails: {domain: models whose design gate failed (a manifest failure is one of the gates)};
    everywhere: {domain: dropped in all models, i.e. >= 2 fails};
    by_model: {model: {dropped domain: reason}}."""
    fr = frozen.get("models", {})
    fails = {t: [m for m in MODELS if t in fr.get(m, {}) and not fr[m][t]["gates"]["pass"]]
             for t in JTASKS}
    everywhere = {t: len(fails[t]) >= 2 for t in JTASKS}
    by_model = {m: {} for m in MODELS}
    for m in MODELS:
        for t in JTASKS:
            if everywhere[t]:
                by_model[m][t] = "design gate failed in >= 2 models: " + ", ".join(fails[t])
            elif m in fails[t]:
                by_model[m][t] = "design gate failed in this model only"
    return fails, everywhere, by_model


def run_confirm(scores_path, meta_path, frozen_path, out_path, verbose=True):
    if not frozen_path or not os.path.exists(frozen_path):
        raise InputError("confirm refuses to run without the frozen design-block file")
    with open(frozen_path) as fh:
        frozen = json.load(fh)
    data = load_scores(scores_path)
    with open(meta_path) as fh:
        meta = json.load(fh)
    fails, everywhere, drops = design_drops(frozen)
    for (model, jtask) in data:
        if jtask not in frozen.get("models", {}).get(model, {}):
            raise InputError(f"{model}/{jtask} is not frozen; run design first")
        if model not in meta:
            raise InputError(f"meta has no entry for {model}")
    if all(t in drops[m] for m, t in data):
        raise InputError("confirm refuses: every domain in the scores file is dropped by its "
                         f"design gate ({fails})")                                 # [A27]
    warnings = [f"{t}: design gate frozen for {n} of 3 models; the >= 2-model count is incomplete"
                for t in JTASKS if any(k[1] == t for k in data)
                for n in [sum(t in v for v in frozen["models"].values())] if n < 3]
    result = {"qa_dropped": everywhere["qa"],
              "title_scope": "code review" if everywhere["qa"] else None,
              "domains_dropped": everywhere, "design_gate_fails": fails, "warnings": warnings,
              "labels_of_record": "code and qa rows; the pooled row is descriptive",
              "frozen_sha256": sha(frozen_path), "scores_sha256": sha(scores_path), "models": {}}
    for model in MODELS:
        present = [t for t in JTASKS if (model, t) in data]
        tasks = [t for t in present if t not in drops[model]]
        if not present:
            continue
        if not tasks:                                              # refused, no label [A27]
            result["models"][model] = {"refused": True, "dropped": drops[model], "scopes": {},
                                       "sentence_scope": {}, "gates": {}, "warnings": []}
            continue
        blocks = {t: task_block(data[(model, t)], meta[model], t, frozen["models"][model][t],
                                f"{model}/{t}") for t in tasks}
        scopes = {t: label_scope(blocks, (t,)) for t in tasks}
        if len(tasks) == 1 and drops[model]:                       # ruling 18(a) [A22]
            scopes["pooled"] = scopes[tasks[0]]
        elif len(tasks) == 2:
            scopes["pooled"] = label_scope(blocks, JTASKS)
        # ruling 7: single-domain labels are of record; the 50/50 row is descriptive
        for name, sc in list(scopes.items()):
            status = "of record" if name in JTASKS else "descriptive"
            scopes[name] = {arm: dict(sc[arm], status=status) for arm in ARMS}
        sentence = {}
        for arm in ARMS:
            named = [t for t in tasks if scopes[t][arm]["label"] in DECISIVE]
            sentence[arm] = "name task(s): " + ", ".join(named) if named else "no decisive label"
        result["models"][model] = {
            "refused": False, "dropped": drops[model],
            "scopes": scopes, "sentence_scope": sentence,
            "gates": {t: blocks[t]["gates"] for t in tasks},
            "warnings": [f"{t}: {w}" for t in tasks for w in blocks[t]["warnings"]]}
    table, replicated = [], {}
    for scope in ("pooled",) + JTASKS:
        for arm in ARMS:
            labs = {m: v["scopes"][scope][arm]["label"]
                    for m, v in result["models"].items() if scope in v["scopes"]}
            if not labs:
                continue
            same = set(labs.values())
            replicated[f"{scope}/{arm}"] = (same.pop() if len(labs) == 3 and len(same) == 1
                                            and next(iter(same)) in DECISIVE else None)
            for m, lab in labs.items():
                c = result["models"][m]["scopes"][scope][arm]
                table.append({"model": m, "arm": arm, "scope": scope, "status": c["status"], "label": lab,
                              "gamma": c["gamma"], "ci95": c["ci95"], "ci90": c["ci90"],
                              "p": c["p"], "p_holm": c["p_holm"], "SESOI": c["SESOI"],
                              "gamma_monotone": c["fits"]["monotone"]["gamma"]})
    result["replicated"] = replicated
    result["outcome_table"] = table
    result["s3_triggered_models"] = sorted({r["model"] for r in table        # [A16]
                                            if r["status"] == "of record" and r["arm"] == "bf16"
                                            and r["label"] == "beyond margins"})
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=1, default=float)
    if verbose:
        print("model    arm  scope  gamma    ci95                p_holm    SESOI   label")
        for r in table:
            print(f"{r['model']:8} {r['arm']:4} {r['scope']:6} {r['gamma']:+.4f}  "
                  f"[{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}]  {r['p_holm']:.2e}  "
                  f"{r['SESOI']:.3f}  {r['label']}"
                  + ("" if r["status"] == "of record" else " (descriptive)"))
        print("replicated:", replicated)
        print("dropped by design gate:", {m: v for m, v in drops.items() if v} or "none")
        for w in warnings + [f"{m}/{w}" for m, v in result["models"].items() for w in v["warnings"]]:
            print("warning:", w)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["design", "confirm"])
    ap.add_argument("--scores", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frozen")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.mode == "design":
            run_design(a.scores, a.meta, a.out, not a.quiet)
        else:
            run_confirm(a.scores, a.meta, a.frozen, a.out, not a.quiet)
    except InputError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
