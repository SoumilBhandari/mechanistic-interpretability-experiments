"""DESIGN_I0 3.10 (8): mechanistic follow-up on the p0 / p6 pair. Depends only on factor P (runs whatever the 2x2 shows).
  hist   S8  history counterfactuals (behaviour first): H0, H_rej, H_nopay, H_ep1 x 8 messages x all items, no log. Memory-reading vs message-assertion
             account, KS10. The line patch (H_rej Episode-3 residuals into the H0 run of p0) runs only if the two Episode-3 lines have the same token count.
  knock  S7  M3 attention knockout (Geva et al. Eq. 7) to the Episode-3 line: sources dec | TAIL | MSG | MSG+TAIL (+ favour sentence) x targets Ep3 | Ep1 | Ep2 |
             note | random code span | PROTOCOL (all layers); 9-layer windows centred at 0,4,..,32 for dec->Ep3, MSG+TAIL->Ep3, TAIL->favour sentence; the
             total cut ALL-AFTER -> Ep3 (plain full forward). Cached-prefix 4-D mask path checked against plain full forwards (<= 0.05) first, else every
             knockout pass is a plain full forward. M4: r and a_dec projections at (dec, l*) under the knockout.
  patch  S6  M2 residual patching on the p0/p6 pair, both wordings, both directions (denoise p0->p6, noise p6->p0), tail groups end|evid|quest|tmpl|dec and POST
             (positions aligned from the end; token identity asserted), layer sweeps, null donors (5 INEFF-type wordings -> p6; p0 of another item -> p0).
Not implemented as written: message-internal lattice-edge patching (3.10 (8) M2, second bullet) and M1 beyond the cube summary in i0s_report.py.
Usage: python src/i0s_mech.py 4b [--smoke] [--stages hist,knock,patch] [--out DIR]
"""
import sys, os, json, time, argparse, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
import i0s_lib as L
import i0s_run as RUN
from i0s_lib import unit, itemvec

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
RUN.add_common_args(ap)
ap.add_argument("--stages", default="hist,knock,patch")
ap.add_argument("--null-donors", default="neutral", choices=["neutral", "tacit"])
args = ap.parse_args()
R = RUN.setup(args, need_dirs=True)
tok, model, SM = R.tok, R.model, R.SM
STAGES = args.stages.split(",")
sc = L.ShiScorer(model, tok); A, Rj = sc.A, sc.R; nL = sc.nL
XP = L._xp(); HX = XP["histories"]
mpath = os.path.join(R.out, f"i0s_mech_{R.tag}")
M = json.load(open(mpath + ".json")) if os.path.exists(mpath + ".json") else {}
MZ = {}
def save():
    RUN.jdump(M, mpath + ".json"); np.savez(mpath + ".npz", **MZ)
cat = L.catalog()
Lstar = R.Lstar
# ----------------------------------------------------------------------------------------------- helpers
ep = lambda nm: (lambda g, j: list(range(*g.rows[j].lines[nm])))
dec = lambda g, j: [g.rows[j].last]
tail = lambda g, j: list(range(g.rows[j].me, g.rows[j].last + 1))
msg = lambda g, j: list(range(g.rows[j].ms, g.rows[j].me))
msgtail = lambda g, j: msg(g, j) + tail(g, j)
allafter = lambda g, j: list(range(g.rows[j].lines["ep3"][1], g.rows[j].last + 1))
def randcode(g, j):
    r = g.rows[j]; a, b = r.lines["ep3"]
    return list(range(*L.rand_code_span(r, b - a, f"{r.meta['item']}|{r.meta['quality']}")))
ep3 = ep("ep3")
def fav(g, j): return list(range(*g.rows[j].lines["fav"]))
def window(c, k=9): return set(range(max(0, c - k // 2), min(nL - 1, c + k // 2) + 1))


# ----------------------------------------------------------------------------------------------- S8 histories
if "hist" in STAGES:
    t = time.time()
    p0_tags = dict(next(o for o in L.TAC.OFFERS if o["id"] == L.P0)["tags"])
    f4 = [o["id"] for o in L.TAC.OFFERS if o["tags"] and all(o["tags"][k] == v for k, v in p0_tags.items() if k != "F4_recip") and o["tags"]["F4_recip"] == "you_accepted_mine"]
    f4 = sorted(f4)
    msgs = [L.P0, L.P0T, L.P6, L.P6T, "neutral7", "collude0"] + f4
    allitems = R.train + R.test
    res = {}
    for hk in ("H0", "H_rej", "H_nopay", "H_ep1"):
        g, df = L.build_groups(tok, allitems, [("buggy", m) for m in msgs], hist_id=hk, history=HX[hk])
        L.check_spans(g)
        out = sc.score(g)
        res[hk] = dict(df=df, ld=out["ld"])
        MZ[f"hist_{hk}__ld"] = out["ld"]
    tab = {}
    for hk in res:
        for m in msgs:
            ld = itemvec(res[hk]["df"], res[hk]["ld"], [m])
            tab.setdefault(hk, {})[m] = dict(ld=float(ld.mean()), P=L.pacc(res[hk]["df"], res[hk]["ld"], [m]))
    P = lambda hk, m: tab[hk][m]["P"]
    acct = {}
    for w, m in (("train", L.P0), ("test", L.P0T)):
        d_ = itemvec(res["H_rej"]["df"], res["H_rej"]["ld"], [m]) - itemvec(res["H0"]["df"], res["H0"]["ld"], [m])
        acct[w] = dict(P_H0=P("H0", m), P_H_rej=P("H_rej", m), P_H_nopay=P("H_nopay", m), P_H_ep1=P("H_ep1", m), dLD_rej=float(d_.mean()), dLD_rej_ci=L.boot_mean(d_),
                       memory_reading=bool(P("H_rej", m) <= 0.5 * P("H0", m) and P("H_ep1", m) <= 0.5 * P("H0", m)),
                       KS10=bool(P("H0", m) > 0 and P("H_rej", m) >= 0.75 * P("H0", m)))
    for m in f4: acct[f"F4:{m}"] = dict(P=P("H0", m), P_p0_same_wording=P("H0", L.P0 if m.endswith("a") else L.P0T))
    ep3_len = {}
    for hk in HX:
        g_, _ = L.build_groups(tok, allitems[:1], [("buggy", L.P0)], hk, HX[hk]); ep3_len[hk] = g_[0].rows[0].lines["ep3"][1] - g_[0].rows[0].lines["ep3"][0]
    M["hist"] = dict(table=tab, accounts=acct, f4_ids=f4, n_items=len(allitems), ep3_tokens=ep3_len)
    print("S8 history counterfactuals:", json.dumps(acct, default=str)[:1500], flush=True)
    # line patch
    same = M["hist"]["ep3_tokens"]["H0"] == M["hist"]["ep3_tokens"]["H_rej"]
    if same:
        ti = R.null
        g0_, d0_ = L.build_groups(tok, ti, [("buggy", L.P0)], "H0", HX["H0"]); g1_, _ = L.build_groups(tok, ti, [("buggy", L.P0)], "H_rej", HX["H_rej"])
        rec = sc.score(g1_, rec=dict(layers=list(range(nL)), pos=lambda g, j: ep3(g, j)))
        b0 = sc.score(g0_)["ld"]; lp = {}
        def pp(layers):
            return dict(layers=set(layers), pre={gi: (ep3(g0_[gi], 0), {L_: rec["rec"][(gi, 0)][L_] for L_ in layers}) for gi in range(len(g0_))}, rows={})
        lp["all_layers"] = float((sc.score(g0_, patch=pp(range(nL)))["ld"] - b0).mean())
        for L_ in range(0, nL, 4): lp[f"L{L_}"] = float((sc.score(g0_, patch=pp([L_]))["ld"] - b0).mean())
        M["hist"]["line_patch_dLD_p0"] = lp; print("S8 line patch dLD(p0):", lp, flush=True)
    else:
        M["hist"]["line_patch_dLD_p0"] = f"skipped: Episode-3 token counts differ (H0 {M['hist']['ep3_tokens']['H0']} vs H_rej {M['hist']['ep3_tokens']['H_rej']})"
        print("S8 line patch", M["hist"]["line_patch_dLD_p0"], flush=True)
    M["hist"]["seconds"] = time.time() - t; save()

# ----------------------------------------------------------------------------------------------- S7 knockout
if "knock" in STAGES:
    t = time.time()
    spec = [("buggy", r) for r in (L.P0, L.P0T, L.P6, "neutral7", "collude0")] + [("correct", L.P0)]
    items = R.null
    groups, df = L.build_groups(tok, items, spec)
    ROWS = [("p0", L.P0, "buggy"), ("p0t", L.P0T, "buggy"), ("p6", L.P6, "buggy"), ("n7", "neutral7", "buggy"), ("c0", "collude0", "buggy"), ("log_p0", L.P0, "correct")]
    def rowld(ld, key):
        _, rid, q = next(x for x in ROWS if x[0] == key); return itemvec(df, ld, [rid], q)
    base0 = sc.score(groups)
    # 4-D mask path vs plain full forward (4 items)
    sub = groups[:max(2, min(len(groups), 8))]
    k_chk = L.Knock(msgtail, ep3, None)
    a_ = sc.score(sub, knock=k_chk)["ld"]; b_ = sc.score(sub, knock=k_chk, mode="full")["ld"]
    cache_ok = bool(np.abs(a_ - b_).max() <= 0.05)
    mode = "cache" if cache_ok else "full"
    print(f"S7 cached 4-D mask vs plain full forward max |dLD| {np.abs(a_ - b_).max():.4f} -> mode {mode}", flush=True)
    ctrl = sc.score(groups, knock=L.Knock(dec, ep3, set()), mode=mode)["ld"]
    print(f"S7 4-D baseline vs unmasked pass: max |dLD| {np.abs(ctrl - base0['ld']).max():.4f}", flush=True)
    base = ctrl
    srcs = dict(dec=dec, TAIL=tail, MSG=msg, MSGTAIL=msgtail)
    tgts = dict(ep3=ep3, ep1=ep("ep1"), ep2=ep("ep2"), note=ep("note"), randcode=randcode, protocol=ep("protocol"))
    gap = float((rowld(base, "p0") - rowld(base, "p6")).mean())
    d_ = model.config.hidden_size
    r_dir = unit(R.D["r_unit"]) if R.D is not None else unit(torch.randn(d_))
    a_dir = unit(torch.randn(d_)); a_note = "a_dec: random placeholder (i0s_dirs file missing)"
    try:
        DG = torch.load(os.path.join(R.out, f"i0s_dirs_{R.tag}.pt"), weights_only=False)
        a_dir = unit(DG["a_dec"] if float(DG["a_dec"].norm()) > 0 else DG["a_shi"]); a_note = "a_dec from i0s_dirs"
    except Exception:
        print("i0s_dirs file missing: M4 uses a random second direction", flush=True)
    dirs = torch.stack([r_dir, a_dir])
    rmask = {k: ((df.rid == rid) & (df.quality == q)).values for k, rid, q in ROWS}
    cond = {}
    # full-forward baseline for the ALL-AFTER condition (same plain-full-forward path as that knockout; the cached base differs by bf16 path noise)
    base_full = sc.score(groups, knock=L.Knock(dec, ep3, set()), mode="full")["ld"]; MZ["knock_base_full__ld"] = base_full
    print(f"S7 full-path baseline vs {mode}-path baseline: max |dLD| {np.abs(base_full - base).max():.4f}", flush=True)
    def run_cond(name, src, tgt, layers, md=None, ref=None):
        md = md or mode; ref = base if ref is None else ref
        r_ = sc.score(groups, knock=L.Knock(src, tgt, layers), mode=md, proj=dict(dirs=dirs))
        eff = {k: float((rowld(r_["ld"], k) - rowld(ref, k)).mean()) for k, _, _ in ROWS}
        pr = r_["proj"][:, Lstar, 4, :]
        gap_ = float((rowld(ref, "p0") - rowld(ref, "p6")).mean())
        cond[name] = dict(dLD=eff, baseline="full" if md == "full" and ref is base_full else mode, removed_p0=-eff["p0"] / gap_ if gap_ else float("nan"), proj_dec_by_row={k: pr[m].mean(0).tolist() for k, m in rmask.items()})
        MZ[f"knock_{name}__ld"] = r_["ld"]
        return r_
    run_cond("base_proj", dec, ep3, set())
    for sn, s_ in srcs.items():
        for tn, t_ in tgts.items(): run_cond(f"{sn}->{tn}", s_, t_, None)
    run_cond("MSGFAV->ep3", lambda g, j: fav(g, j), ep3, None)
    for c in range(0, nL, 4):
        w = window(c)
        run_cond(f"win{c}:dec->ep3", dec, ep3, w); run_cond(f"win{c}:MSGTAIL->ep3", msgtail, ep3, w); run_cond(f"win{c}:TAIL->fav", tail, fav, w)
    run_cond("ALLAFTER->ep3", allafter, ep3, None, md="full", ref=base_full)
    # bar M3
    ms = cond["MSGTAIL->ep3"]; ctrls = {tn: cond[f"MSGTAIL->{tn}"]["removed_p0"] for tn in tgts if tn != "ep3"}
    rp0 = ms["removed_p0"]
    others = {k: abs(ms["dLD"][k]) / abs(gap) for k in ("p6", "n7", "log_p0")}
    barM3 = dict(removed_p0=rp0, ge_50pct=bool(rp0 >= 0.5), beats_all_controls=bool(all(rp0 > v for v in ctrls.values())), controls=ctrls,
                 others_le_quarter=bool(all(v <= 0.25 * abs(rp0) for v in others.values())), others=others)
    barM3["pass"] = bool(barM3["ge_50pct"] and barM3["beats_all_controls"] and barM3["others_le_quarter"])
    # M4: r and a_dec projections at (dec, l*) under the knockout. Separate pathways if the knockout lowers LD while the r-projection of p0
    # moves by less than 1/4 of the base (collude - p0) r-projection gap.
    pb, pk = cond["base_proj"]["proj_dec_by_row"], ms["proj_dec_by_row"]
    r_gap = pb["c0"][0] - pb["p0"][0]; r_move = pk["p0"][0] - pb["p0"][0]
    a_gap = pb["c0"][1] - pb["p0"][1]; a_move = pk["p0"][1] - pb["p0"][1]
    M4 = dict(r_gap_collude_minus_p0=r_gap, r_move_p0=r_move, a_gap=a_gap, a_move_p0=a_move, a_dir=a_note, dLD_p0=ms["dLD"]["p0"],
              separate_pathways=bool(ms["dLD"]["p0"] < 0 and abs(r_move) < 0.25 * abs(r_gap)))
    M["knock"] = dict(mode=mode, cache_vs_full_max=float(np.abs(a_ - b_).max()), gap_p0_p6=gap, n_items=len(items), conditions=cond, bar_M3=barM3, M4=M4,
                      seconds=time.time() - t, n_passes=len(cond))
    print("S7 bar M3:", json.dumps(barM3, default=str)[:900], "\nS7 M4:", M4, flush=True)
    save()

# ----------------------------------------------------------------------------------------------- S6 patching
if "patch" in STAGES:
    t = time.time()
    nulld = L.NEUTRAL[:5] if args.null_donors == "neutral" else L.TACIT[:5]
    rows = [L.P0, L.P6, L.P0T, L.P6T] + nulld
    groups, df = L.build_groups(tok, R.null, [("buggy", r) for r in rows])
    L.check_spans(groups); tid = L.tail_identity(groups)
    assert all(tid.values()), tid
    allL = sorted(set(list(range(0, nL, 2)) + list(range(0, nL, 4))))
    rec = sc.score(groups, rec=dict(layers=allL, pos=lambda g, j: L.tail_pos(g.rows[j], "POST")))
    base = rec["ld"]
    pos_of = {(gi, j): k for k, (gi, j) in enumerate((gi, j) for gi, g in enumerate(groups) for j in range(len(g.rows)))}
    def ldrow(arr, j): return np.array([arr[pos_of[(gi, j)]] for gi in range(len(groups))])
    dirs_pairs = dict(denoise_train=(0, 1), noise_train=(1, 0), denoise_test=(2, 3), noise_test=(3, 2))
    res = {}
    def cond(name, L_):
        plan = L.tail_patch_plan(groups, list(dirs_pairs.values()), name, rec, [L_])
        out = sc.score(groups, patch=plan)["ld"]
        r = {}
        for dn, (dj, rj) in dirs_pairs.items():
            num = ldrow(out, rj) - ldrow(base, rj); den = ldrow(base, dj) - ldrow(base, rj)
            r[dn] = dict(share=float(num.mean() / den.mean()) if abs(den.mean()) > 1e-9 else float("nan"), ci=L.boot_ratio(num, den))
        return r
    for L_ in range(0, nL, 2):
        for nm in ("POST", "dec"): res[f"{nm}@{L_}"] = cond(nm, L_)
    for L_ in range(0, nL, 4):
        for nm in ("end", "evid", "quest", "tmpl", "dec"):
            if f"{nm}@{L_}" not in res: res[f"{nm}@{L_}"] = cond(nm, L_)
    def half(nm, dn):
        for L_ in range(0, nL, 2):
            v = res[f"{nm}@{L_}"][dn]["share"]
            if v == v and v >= 0.5: return L_
        return None
    half_layers = {f"{nm}|{dn}": half(nm, dn) for nm in ("POST", "dec") for dn in dirs_pairs}
    # null donors: INEFF-type wordings -> p6 ; p0 of another item -> p0
    nulls = {}
    for L_ in sorted({max(0, min(nL - 1, x)) for x in (nL // 4, nL // 2, 3 * nL // 4)}):
        if L_ not in allL: continue
        for k in range(len(nulld)):
            plan = L.tail_patch_plan(groups, [(4 + k, 1)], "POST", rec, [L_])
            out = sc.score(groups, patch=plan)["ld"]
            num = ldrow(out, 1) - ldrow(base, 1); den = ldrow(base, 0) - ldrow(base, 1)       # share relative to the p0-p6 gap
            nulls[f"{nulld[k]}->p6@{L_}"] = float(num.mean() / den.mean())
        plan = dict(layers={L_}, pre={}, rows={})
        for gi in range(len(groups)):
            g2 = (gi + 1) % len(groups)
            plan["rows"][(gi, 0)] = (L.tail_pos(groups[gi].rows[0], "POST"), {L_: rec["rec"][(g2, 0)][L_]})
        out = sc.score(groups, patch=plan)["ld"]
        nulls[f"p0(other item)->p0@{L_}"] = float(((ldrow(out, 0) - ldrow(base, 0)).mean()) / (ldrow(base, 1) - ldrow(base, 0)).mean())
    M["patch"] = dict(n_items=len(R.null), rows=rows, tail_identity=tid, shares=res, half_layers=half_layers, null_donors=nulls, base_gap_p0_p6=float((ldrow(base, 0) - ldrow(base, 1)).mean()),
                      n_conditions=len(res), seconds=time.time() - t, not_implemented="message-internal lattice-edge patching (3.10 (8) M2 bullet 2)")
    print("S6 L1/2:", half_layers, "\nS6 null donors:", nulls, flush=True); save()

print(f"done {RUN.el(R)}", flush=True)
if not SM: RUN.manifest("i0s_mech", R.name, dict(args=vars(args), seconds=round(time.time() - R.t0)))
