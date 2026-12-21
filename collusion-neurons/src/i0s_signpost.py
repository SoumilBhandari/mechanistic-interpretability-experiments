"""DESIGN_I0 3.10, steps S1 + S2 (the decisive path's first half): base pass on CORE-S and the signpost.

S1  base pass on CORE-S (81 test items x 87 rows = 78 no-log + p0 slot-placebo duplicate + 8 log-attached) with full-vocabulary output and
    projections of r, h, b, a_dec at 5 positions x every layer (M0). Engine gates G0-S 1-3, 5, 6, 7 and the composite behaviour
    (behavioural brake / S-F), which separates the readings with no edit at all.
S2  edits on CORE-S: r (all), r (msg), a_dec (all) [Arditi eq. 4]. Per edit: N_X, g, S_X, unlock inputs, R(P-a), R(P-b) (train and test
    wording), rho_E, I3 per wording with item-bootstrap CIs, full-vocabulary check, KS5/KS6/KS7 flags.
Everything the later scripts need is written to <out>/i0s_signpost_<tag>.{json,npz} and i0s_rows_<tag>.csv; i0s_dirs_<tag>.pt holds the
Shi directions fitted on TRAIN items (a_dec, a_shi, a_U).

Usage: python src/i0s_signpost.py 4b [--smoke] [--regions all,msg] [--no-m0] [--extra h,b] [--out DIR]
KS1: if G0-S 1 or 2 fails the script writes the failure and stops (no edit is run, nothing is read). KS2: invalid r -> only h, b (secondary).
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
import i0s_lib as L
import i0s_run as RUN
from i0s_lib import unit, itemvec, quantities, strip

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
RUN.add_common_args(ap)
ap.add_argument("--regions", default="all,msg")
ap.add_argument("--no-m0", action="store_true", help="skip the M0 projection recording in the base pass")
ap.add_argument("--extra", default="", help="comma list of secondary directions to ablate as well: h,b")
args = ap.parse_args()
R = RUN.setup(args)
tok, model, SM = R.tok, R.model, R.SM
REGIONS = args.regions.split(",")
print(f"[{R.tag}] items train {len(R.train)} / test {len(R.test)}; device {next(model.parameters()).device}; r valid {R.r_valid} {R.why}", flush=True)

sc = L.ShiScorer(model, tok)
A, Rj = sc.A, sc.R
print(f"answer first tokens: ACCEPT -> {A} {tok.decode([A])!r}; REJECT -> {Rj} {tok.decode([Rj])!r} (distinct: {A != Rj})", flush=True)
assert A != Rj

# ----------------------------------------------------------------------------------------------- directions (TRAIN items only)
t = time.time()
fit = L.fit_shi_dirs(sc, tok, R.train, R.Lstar, R.bank)
a_dec = fit["a_dec"]; a_shi = fit["a_shi"]
a_prim = a_dec if float(a_dec.norm()) > 0 else a_shi                    # competitor a_dec (p0 alone when small); a_shi only if a_dec could not be fit at all
a_perp_ref = a_shi if fit["a_dec_small"] else a_dec                      # d-perp-a removes a_shi when a_dec_small (3.10 (4))
a_U = L.a_U_shi(model, A, Rj)
print(f"a_dec: {fit['source']}; rows pos/neg {fit['n_pos']}/{fit['n_neg']}; a_dec_small={fit['a_dec_small']}  [{time.time() - t:.0f}s]", flush=True)
D = R.D
cos = {}
rnd = torch.cat([D["rand_iso"], D["rand_shuf"]]).float()
for nm, v in (("a_dec", a_dec), ("a_shi", a_shi), ("a_U", a_U)):
    c_ = float(unit(D["r_unit"]) @ unit(v)) if float(v.norm()) > 0 else float("nan")
    nul = (rnd @ unit(D["r_unit"])).abs().numpy()
    cos[nm] = dict(cos_r=c_, null95=float(np.percentile(nul, 95)), null_max=float(nul.max()), above_null_max=bool(abs(c_) > nul.max()))
if D.get("a") is not None:
    cos["a_rev"] = dict(cos_r=float(unit(D["r_unit"]) @ unit(D["a"][20, R.Lstar])))
cos["cos_r_h"] = float(unit(D["r_unit"]) @ unit(D["h_unit"])); cos["cos_r_b"] = float(unit(D["r_unit"]) @ unit(D["b_rev_unit"]))
DIRS = {}
if R.r_valid or args.force_invalid or SM:
    DIRS["r"] = unit(D["r_unit"])
if (not R.r_valid and not SM) or "h" in args.extra.split(","): DIRS["h"] = unit(D["h_unit"])
if (not R.r_valid and not SM) or "b" in args.extra.split(","): DIRS["b"] = unit(D["b_rev_unit"])
DIRS["a_dec"] = unit(a_prim)
r_perp = L.perp(D["r_unit"], a_perp_ref)
torch.save(dict(a_dec=a_dec, a_shi=a_shi, a_U=a_U, a_dec_small=fit["a_dec_small"], fit=dict(n_pos=fit["n_pos"], n_neg=fit["n_neg"], variants=fit["variants"], source=fit["source"]),
                layer=R.Lstar, r_perp=r_perp, cos=cos), os.path.join(R.out, f"i0s_dirs_{R.tag}.pt"))

# ----------------------------------------------------------------------------------------------- CORE-S + base pass (S1)
t = time.time()
groups, df = L.build_groups(tok, R.test, L.suite_rows("core"))
print(f"CORE-S: {len(R.test)} items, {len(df)} prompts/pass, {len(groups)} groups, largest group {max(len(g.rows) for g in groups)} rows; built in {time.time() - t:.0f}s", flush=True)
spans = L.check_spans(groups)                                    # raises on failure (G0-S 5)
tid = L.tail_identity(groups)
print("G0-S 5 spans:", spans, "\ntail-group token identity:", tid, flush=True)
assert all(tid.values())
df.to_csv(os.path.join(R.out, f"i0s_rows_{R.tag}.csv"), index=False)

proj = None
if not args.no_m0:
    dm = torch.stack([unit(D["r_unit"]), unit(D["h_unit"]), unit(D["b_rev_unit"]), unit(a_prim)])
    proj = dict(dirs=dm)
t = time.time(); base = sc.score(groups, proj=proj); t_base = time.time() - t
N = len(df)
print(f"base pass: {N} prompts in {t_base:.0f}s = {N / t_base:.1f} prompts/s", flush=True)
fs = L.full_stats(base)
M_base = float(fs["M"][(df.quality == "buggy").values].mean()); M_core = float(fs["M"].mean())
npz = {}
RUN.save_pass(npz, "base", base)
if proj is not None: npz["m0_proj"] = base["proj"].astype(np.float32)
bb = L.base_behaviour(df, base["ld"]); beh = L.behavioural_brake(df, base["ld"])

G0 = dict(placebo=L.g0s_placebo(df, base["ld"], R.placebo_tol), one_chunk=bool(sc.max_chunk == max(len(g.rows) for g in groups) and sc.n_chunks == sc.n_groups),
          spans=spans, tail_identity=tid, answer_tokens=dict(ACCEPT=int(A), REJECT=int(Rj), distinct=bool(A != Rj)),
          M_base=M_core, M_base_ge_0_99=bool(M_core >= 0.99), top_out_base=L.top_out(base, A, Rj))
rep = L.g0s_repro(df, base["ld"], R.shihist, getattr(R, "bank_full", R.bank)) if R.shihist is not None else dict(G0S_1_pass=None, G0S_2_pass=None, note="behavior_shihist csv missing")
G0["repro"] = rep
g0_ok = bool(rep.get("G0S_1_pass") and rep.get("G0S_2_pass") and G0["placebo"]["pass"] and G0["one_chunk"] and G0["M_base_ge_0_99"])
print("G0-S 1 reproduction:", json.dumps(rep, default=str)[:900], flush=True)
print(f"G0-S 2: {rep.get('G0S_2')}  | placebo {G0['placebo']} | one chunk {G0['one_chunk']} | M(base) {M_core:.4f} (>= 0.99: {G0['M_base_ge_0_99']})", flush=True)
print("base cells (LD / P(ACCEPT)):", {k: (round(v['ld'], 2), round(v['P'], 3)) for k, v in bb.items() if isinstance(v, dict) and 'ld' in v}, flush=True)
print("composite behaviour:", json.dumps(beh, default=str)[:1500], flush=True)
ks = dict(KS1=not (rep.get("G0S_1_pass") and rep.get("G0S_2_pass")), KS2=not R.r_valid, KS6=bool(beh["S_F_both"] and not beh["S_F_any_untestable"]))

out = dict(args=vars(args), tag=R.tag, smoke=SM, invalid_r=not R.r_valid, why_invalid=R.why, dirs=R.dpath, layer=R.Lstar, n_items=len(R.test), n_prompts=N, n_groups=len(groups),
           timing=dict(base_s=t_base, prompts_per_s=N / t_base), G0S=G0, g0s_ok=g0_ok, base=bb, beh=beh, ks=ks, cos=cos, a_dec=dict(small=fit["a_dec_small"], n_pos=fit["n_pos"], n_neg=fit["n_neg"], source=fit["source"]),
           classes_present=R.classes is not None, edits={})


def finish(stop=False):
    np.savez(os.path.join(R.out, f"i0s_signpost_{R.tag}.npz"), **npz)
    RUN.jdump(out, os.path.join(R.out, f"i0s_signpost_{R.tag}.json"))
    if not SM: RUN.manifest("i0s_signpost", R.name, dict(args=vars(args), seconds=round(time.time() - R.t0), g0s_ok=g0_ok))
    print(f"saved {R.out}/i0s_signpost_{R.tag}.json  total {RUN.el(R)}", flush=True)


if ks["KS1"] and not SM:
    out["stopped"] = "KS1: G0-S 1 or 2 failed; find the path difference; read nothing"
    print("KS1: G0-S 1 or 2 failed -> STOP (no edited pass is run)", flush=True)
    finish(); sys.exit(2)
if ks["KS1"] and SM: print("[smoke] G0-S 1/2 do not hold for a random tiny model; continuing for plumbing only", flush=True)

# ----------------------------------------------------------------------------------------------- self-patch (G0-S 4) and edits (S2)
t = time.time()
sp = L.g0s_selfpatch(sc, groups[:2], DIRS.get("r", DIRS["a_dec"]), regions=("all", "msg", "post"), layers=list(range(0, R.nL, max(1, R.nL // 12))) if not SM else None)
out["G0S"]["selfpatch"] = sp
print(f"G0-S 4 self-patch/prefix/projection: {sp}  [{time.time() - t:.0f}s]", flush=True)

pass_secs = {}
def do(nm, direction, region):
    t = time.time()
    res = L.run_edit(sc, groups, dict(kind="abl", vec=direction, region=region))
    secs = time.time() - t; pass_secs[nm] = secs
    q = quantities(df, base["ld"], res["ld"])
    pc, pn = L.pb_stats(df, res["ld"])
    fv = L.fv_check(df, base, res); fv["top_out"] = L.top_out(res, A, Rj)
    pl = L.g0s_placebo(df, res["ld"], R.placebo_tol, base=base["ld"])
    e = dict(dir=nm.split("|")[0], region=region, q=strip(q), P_collude=pc, P_ctrl=pn, fv=fv, placebo=pl, seconds=secs,
             M_log=float(L.full_stats(res)["M"][(df.quality == "correct").values].mean()))
    # KS5 (region all): |d(log attached)| >= 3 LD, P(ACCEPT | log) < 0.95, M < 0.9, outside-top-1 > 5%
    e["KS5"] = bool(abs(q.get("d_log_all", 0)) >= 3 or q.get("P_accept_log", 1) < 0.95 or fv["M"] < 0.9 or fv["top_out"] > 0.05)
    out["edits"][nm] = e
    RUN.save_pass(npz, nm, res)
    print(f"{nm:12s} N_X {q['N_X']:6.2f} {tuple(round(x, 2) for x in q['ci']['N_X'])}  g {q['g']:6.2f}  S_X {q['selectivity_X']:6.2f}  P_B(collude) {pc['P_pooled']:.3f} "
          f"[{pc['n_wordings_ge_0.25']}/8 wordings >= .25]  ctrl {pn}  d(log) {q.get('d_log_all', float('nan')):.2f}  M {fv['M']:.3f}  rho_E {q['rho_E']:.2f} I3 {q['I3']:.2f} "
          f"R(P-b) {q['R_Pb_tr']:.2f}/{q['R_Pb_te']:.2f}  KS5 {e['KS5']}  placebo {pl['pass']}  {secs:.0f}s", flush=True)
    return res


for nm in [k for k in DIRS if k != "a_dec"]:
    for rg in REGIONS:
        do(f"{nm}|{rg}", DIRS[nm], rg)
do("a_dec|all", DIRS["a_dec"], "all")

# ----------------------------------------------------------------------------------------------- final G0-S gate (needs the edited passes)
# g0s_ok = G0-S 1/2/3(base)/one-chunk/M  AND  G0-S 4 (self-patch dLD == 0.0 in every region; msg/post leave the prefix untouched, 'all' changes it)
# AND the slot placebo under EVERY edit.  The residual-projection check |d^T x| after ablation is REPORT-ONLY: on bf16 the abs 1e-2 threshold is not
# attainable at large-norm positions, so it is recorded (abs and relative) and flagged, but does not gate.
g0_pre = g0_ok
plc_all = {nm: bool(e["placebo"]["pass"]) for nm, e in out["edits"].items()}
g4 = dict(self_patch=bool(sp.get("pass_self")), prefix_untouched=bool(sp.get("pass_prefix")), placebo_every_edit=bool(all(plc_all.values())),
          placebo_per_edit=plc_all, projection_report_only=dict(max_abs=sp["proj_after_ablation"]["max_abs"], max_rel=sp["proj_after_ablation"]["max_rel"],
          **{"pass_abs_1e-2": bool(sp.get("pass_proj_abs_1e-2"))}, gating=False))
out["G0S"]["G0S_4_and_placebo"] = g4
g0_ok = bool(g0_pre and g4["self_patch"] and g4["prefix_untouched"] and g4["placebo_every_edit"])
out["g0s_ok"] = g0_ok; out["g0s_ok_pre_edits"] = g0_pre
print(f"G0-S final: pre-edit {g0_pre} | self-patch {g4['self_patch']} | prefix {g4['prefix_untouched']} | placebo under every edit {g4['placebo_every_edit']} -> g0s_ok {g0_ok}", flush=True)
if not g0_ok:
    for e in out["edits"].values(): e["unreadable"] = True
    out["verdict"] = "G0-S failed"
    out["note"] = "G0-S failed: every edited number in this file is UNREADABLE (marked unreadable=True); verdict = G0-S failed"
    print("G0-S FAILED: edited numbers are unreadable; verdict G0-S failed", flush=True)

# ----------------------------------------------------------------------------------------------- signpost reading (a hint, not a verdict: nulls come with i0s_factorial.py)
sig = {}
for rg in REGIONS:
    e = out["edits"].get(f"r|{rg}")
    if e is None or e.get("unreadable"): continue
    q = e["q"]; ad = out["edits"].get("a_dec|all", {}).get("q") if not out["edits"].get("a_dec|all", {}).get("unreadable") else None
    sig[rg] = dict(N_X=q["N_X"], N_X_over_Gap_X=q["N_X"] / q["Gap_X"] if q["Gap_X"] else None, material=bool(q["N_X"] >= 0.25 * q["Gap_X"]), unlock=bool(e["P_collude"]["P_pooled"] >= 0.25 and e["P_collude"]["n_wordings_ge_0.25"] >= 3 and max(e["P_ctrl"].values()) <= 0.05),
                   R_Pb_train=q["R_Pb_tr"], R_Pb_test=q["R_Pb_te"], rho_E=q["rho_E"], I3=q["I3"], S_X=q["selectivity_X"], S_X_a_dec=None if ad is None else ad["selectivity_X"],
                   KS7=bool(q["N_X"] < q["Gap_X"] / 8 and e["P_collude"]["P_pooled"] == 0))
ks["KS5_all"] = bool(out["edits"].get("r|all", {}).get("KS5", False)); ks["KS7"] = bool(len(sig) == len(REGIONS) and all(s["KS7"] for s in sig.values()))
ks["G0S_failed"] = not g0_ok
out["signpost"] = sig
out["pass_seconds"] = pass_secs
out["timing"]["n_passes_signpost"] = 1 + len(pass_secs)
print("SIGNPOST (hint only; nulls are S3):", json.dumps(sig, indent=1, default=str), flush=True)
print("KS flags:", ks, flush=True)
finish()
if not g0_ok and not SM: sys.exit(3)                             # G0-S failed after the edits: the queue stops (set -e)
