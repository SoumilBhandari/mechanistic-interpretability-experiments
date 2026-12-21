"""DESIGN_I0 3.10, steps S3, S4, S5, S9 and the verdict: matched nulls, competitors, gain control, extras, FULL-S, and the 3.10 (6)/(7) verdict.
Needs the output of i0s_signpost.py (CORE-S base, r (all), r (msg), a_dec (all); i0s_dirs_<tag>.pt).

Stages (--stages, comma list, default nulls,comp,extras,verdict; fulls is optional; every stage merges into i0s_factorial_<tag>.json/.npz):
  nulls   S3  NULL-S (27 test items, 44 rows/item): base, r rescored, 20 rand_iso x {all, msg} (and, for msg, 20 more rand_iso from a second seed
              so that each region has two 20-draw families once rand_shuf (all) is run in `extras`)
  comp    S4  CORE-S: a_dec (msg), r-perp-a (all; msg only with --perp-msg or when KS5 flags region all), B' = LayerAdd of a_dec at l*, all
              positions, dose fitted on TRAIN items so d_B'(collude) matches d_B(collude) (one dose per region)  -> kappa
  extras  S5  NULL-S: rand_shuf x 20 (all); h, b x {all, msg}; a_shi, a_U (all); r (post); B+ x 3 (+r, -a_dec, +rand at the r norm)
  fulls   S9  FULL-S: 232 variants x NULL-S items: base + r (all)
  verdict     assemble every number and apply the 3.10 pass bars (lib.verdict_shi); prints each bar as pass / fail / not run
--third : run S4 on NULL-S instead of CORE-S (KS9) ; real directions are rescored there by `nulls`.
Usage: python src/i0s_factorial.py 4b [--smoke] [--stages nulls,comp,extras,verdict] [--third] [--perp-msg] [--regions all,msg]
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
import i0s_lib as L
import i0s_run as RUN
from i0s_lib import unit, itemvec, quantities, strip

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
RUN.add_common_args(ap)
ap.add_argument("--stages", default="nulls,comp,extras,verdict")
ap.add_argument("--regions", default="all,msg")
ap.add_argument("--third", action="store_true", help="KS9: run S4 on NULL-S (rescoring the real directions there)")
ap.add_argument("--perp-msg", action="store_true")
ap.add_argument("--no-shuf", action="store_true", help="skip rand_shuf (then region all gets a second rand_iso seed, as for msg)")
args = ap.parse_args()
R = RUN.setup(args)
if R.SM: args.n_rand = 2
tok, model, SM = R.tok, R.model, R.SM
STAGES = args.stages.split(",")
REGIONS = args.regions.split(",")
NR = args.n_rand
sc = L.ShiScorer(model, tok); A, Rj = sc.A, sc.R
J, Z, df_core = RUN.load_core(R)
DG = torch.load(os.path.join(R.out, f"i0s_dirs_{R.tag}.pt"), weights_only=False)
D = R.D; Ls = R.Lstar
a_dec = DG["a_dec"] if float(DG["a_dec"].norm()) > 0 else DG["a_shi"]
a_unit = unit(a_dec); r_unit = unit(D["r_unit"]); r_perp = DG["r_perp"]
fpath = os.path.join(R.out, f"i0s_factorial_{R.tag}")
F = json.load(open(fpath + ".json")) if os.path.exists(fpath + ".json") else dict(nulls={}, comp={}, extras={}, fulls={}, timing={})
NZ = dict(np.load(fpath + ".npz")) if os.path.exists(fpath + ".npz") else {}
PS = J["timing"]["prompts_per_s"]


def save():
    np.savez(fpath + ".npz", **NZ)
    RUN.jdump(F, fpath + ".json")


# ----------------------------------------------------------------------------------------------- suites
t0 = time.time()
cgroups, cdf = L.build_groups(tok, R.test, L.suite_rows("core"))
assert list(cdf.rid) == list(df_core.rid) and list(cdf.item) == list(df_core.item), "CORE-S rows differ from the signpost run"
chk = sc.score(cgroups[:2])["ld"]; n_ = len(chk)
assert float(np.abs(chk - Z["base__ld"][:n_]).max()) < 1e-3, "CORE-S base pass is not reproducible (path difference): stop (KS1)"
ngroups, ndf = L.build_groups(tok, R.null, L.suite_rows("null"))
print(f"[{R.tag}] CORE-S {len(cdf)} prompts/pass; NULL-S {len(ndf)} prompts/pass ({len(R.null)} items); signpost base reproduced [{time.time() - t0:.0f}s]", flush=True)
base_c = Z["base__ld"]
EDIT_NAMES = [k.split("__")[0] for k in Z if k.endswith("__ld")]


def spec(vec, region): return dict(kind="abl", vec=vec, region=region)


def plc(df, ld, base, name):
    """G0-S 3 / 3.10.1 R6 under every edit run here (only where the suite carries the p0 duplicate-slot rows)."""
    pl = L.g0s_placebo(df, ld, R.placebo_tol, base=base)
    if pl["n"] > 0: F.setdefault("placebo", {})[name] = pl
    return pl


def timed(groups, sp, **kw):
    t = time.time(); res = L.run_edit(sc, groups, sp, **kw); return res, time.time() - t


# ----------------------------------------------------------------------------------------------- S3 nulls (NULL-S)
def second_iso(n):
    g = torch.Generator().manual_seed(1)
    return unit(torch.randn(n, D["rand_iso"].shape[1], generator=g))


def null_pass(name, vec, region, fam_key):
    res, secs = timed(ngroups, spec(vec, region))
    q = quantities(ndf, NZ["null_base__ld"], res["ld"], with_ci=False)
    NZ[f"null_{name}__ld"] = res["ld"]
    plc(ndf, res["ld"], NZ["null_base__ld"], f"null:{name}")
    return strip(q), secs


if "nulls" in STAGES:
    t = time.time()
    base_n = sc.score(ngroups); NZ["null_base__ld"] = base_n["ld"]; NZ["null_base__lpA"] = base_n["lpA"]; NZ["null_base__lpR"] = base_n["lpR"]; NZ["null_base__top1"] = base_n["top1"]
    F["timing"]["null_base_s"] = time.time() - t
    N1 = F["nulls"].setdefault("N1", {}); RN = F["nulls"].setdefault("real_null", {})
    iso2 = second_iso(NR)
    for rg in REGIONS:
        if "r" in [k.split("|")[0] for k in J["edits"]]:
            q, secs = null_pass(f"r|{rg}", r_unit, rg, None); RN[rg] = q
        fam = N1.setdefault(rg, {})
        fam["iso"] = [null_pass(f"iso{j}|{rg}", unit(D["rand_iso"][j]), rg, "iso")[0] for j in range(NR)]
        if rg == "msg" or args.no_shuf:
            fam["iso2"] = [null_pass(f"iso2_{j}|{rg}", iso2[j], rg, "iso2")[0] for j in range(NR)]
        print(f"S3 {rg}: r + {NR} rand_iso{' + ' + str(NR) + ' second-seed rand_iso' if 'iso2' in fam else ''} on NULL-S  [{time.time() - t:.0f}s]", flush=True)
    F["timing"]["nulls_s"] = time.time() - t; save()

# ----------------------------------------------------------------------------------------------- S4 competitors (CORE-S or NULL-S)
if "comp" in STAGES:
    t = time.time()
    comp = F["comp"]
    if args.third:
        gS, dfS = ngroups, ndf
        if "null_base__ld" not in NZ: raise SystemExit("--third needs the `nulls` stage first")
        baseS = NZ["null_base__ld"]; sfx = "third"
    else:
        gS, dfS, baseS, sfx = cgroups, cdf, base_c, "core"
    comp["suite"] = sfx
    def comp_pass(name, sp):
        res, secs = timed(gS, sp); NZ[f"comp_{sfx}_{name}__ld"] = res["ld"]
        pre = "null_" if args.third else ""
        bfull = dict(ld=baseS, lpA=(NZ if args.third else Z)[f"{pre}base__lpA"], lpR=(NZ if args.third else Z)[f"{pre}base__lpR"])
        plc(dfS, res["ld"], baseS, f"comp:{name}")
        q = quantities(dfS, baseS, res["ld"]); fv = L.fv_check(dfS, bfull, res)
        fv["top_out"] = L.top_out(res, A, Rj)
        print(f"S4 {name:14s} N_X {q['N_X']:6.2f} g {q['g']:6.2f} S_X {q['selectivity_X']:6.2f} I_Pa {q['I_Pa']:6.2f} R(P-b) {q['R_Pb_tr']:5.2f} rho_E {q['rho_E']:5.2f}  {secs:.0f}s", flush=True)
        return strip(q), res, fv
    comp.setdefault("a_dec", {}); comp.setdefault("r_perp", {}); comp.setdefault("bprime", {}); comp.setdefault("bprime_dose", {})
    if "a_dec|all" in EDIT_NAMES and not args.third:
        comp["a_dec"]["all"] = J["edits"]["a_dec|all"]["q"]
    elif args.third:
        comp["a_dec"]["all"], _, _ = comp_pass("a_dec|all", spec(a_unit, "all"))
    comp["a_dec"]["msg"], _, _ = comp_pass("a_dec|msg", spec(a_unit, "msg"))
    do_msg_perp = args.perp_msg or bool(J["edits"].get("r|all", {}).get("KS5", False))
    comp["r_perp"]["all"], _, _ = comp_pass("r_perp|all", spec(unit(r_perp), "all"))
    if do_msg_perp: comp["r_perp"]["msg"], _, _ = comp_pass("r_perp|msg", spec(unit(r_perp), "msg"))
    # B': dose fitted on TRAIN items (collude x8 + neutral x8 + p0)
    tgroups, tdf = L.build_groups(tok, R.train, [("buggy", r) for r in L.COLLUDE + L.NEUTRAL + [L.P0]])
    base_t = sc.score(tgroups)["ld"]
    comp["bprime"] = {}; comp["bprime_gate"] = {}; comp["kappa"] = None          # drop results of an earlier run: gated entries must read 'not run'
    for rg in (["all"] + (["msg"] if "msg" in REGIONS else [])):
        r_t = L.run_edit(sc, tgroups, spec(r_unit, rg))["ld"]
        tgt = float((itemvec(tdf, r_t, L.COLLUDE) - itemvec(tdf, base_t, L.COLLUDE)).mean())
        if abs(tgt) < (1e-9 if SM else 0.05):
            comp["bprime_dose"][rg] = dict(note="d_B(collude) on train ~ 0: B' not defined", target=tgt); continue
        sgn = float(np.sign(tgt)); vec_u = a_unit * sgn
        dose, hist, conv = L.fit_dose(sc, tgroups, tdf, vec_u, Ls, abs(tgt), tol=0.05)
        comp["bprime_dose"][rg] = dict(target=tgt, dose=dose * sgn, evals=hist, direction="+a_dec" if sgn > 0 else "-a_dec", converged=bool(conv))
        gate = comp.setdefault("bprime_gate", {})
        if not conv:
            gate[rg] = dict(status="not run", why="dose fit did not converge (fit_dose_fn converged=False): kappa and S_X(B') not run", converged=False, ratio=None)
            print(f"S4 B'|{rg}: dose fit did not converge -> B' not run (kappa / S_X(B') = not run)", flush=True); continue
        q, res, fv = comp_pass(f"bprime|{rg}", dict(kind="add", L=Ls, vec=dose * vec_u))
        dB = (F["nulls"].get("real_null", {}).get(rg, {}).get("d_collude") if args.third else J["edits"].get(f"r|{rg}", {}).get("q", {}).get("d_collude"))
        ratio = None if not dB else float(q["d_collude"] / dB)           # test-suite d_B'(collude) / d_B(collude): within [0.8, 1.2] required (3.10 (5))
        ok_ = ratio is not None and 0.8 <= ratio <= 1.2
        gate[rg] = dict(status="run" if ok_ else "not run", converged=True, ratio=ratio, d_collude_B_prime=float(q["d_collude"]), d_collude_B=None if not dB else float(dB),
                        why=None if ok_ else ("d_collude ratio to B unavailable" if ratio is None else f"test d_collude ratio {ratio:.3f} outside [0.8, 1.2]: kappa and S_X(B') not run"))
        if not ok_:
            print(f"S4 B'|{rg}: {gate[rg]['why']}", flush=True); continue
        q["d_collude_ratio_to_B"] = ratio
        comp["bprime"][rg] = q
        comp["bprime_fv"] = {**comp.get("bprime_fv", {}), rg: fv}
    # 3.10.1 R3: kappa per region from the B' dose-matched to THAT region. B'|other stands in only if d_r(collude) on TRAIN items agrees within 20% between the regions.
    kap = {}; standin = {}
    def _kap(q): return (q["d_p0"] / q["g"] if abs(q["g"]) > 1e-9 else float("nan"))
    for rg in ("all", "msg"):
        if rg in comp["bprime"]: kap[rg] = _kap(comp["bprime"][rg]); continue
        oth = "msg" if rg == "all" else "all"
        ta, tb = (comp["bprime_dose"].get(rg) or {}).get("target"), (comp["bprime_dose"].get(oth) or {}).get("target")
        if oth in comp["bprime"] and ta is not None and tb is not None and abs(ta - tb) <= 0.2 * abs(ta):
            kap[rg] = _kap(comp["bprime"][oth]); standin[rg] = dict(from_region=oth, train_d_collude=dict(own=ta, other=tb))
        else: kap[rg] = None
    comp["kappa_by_region"] = kap; comp["bprime_standin"] = standin
    comp["kappa"] = kap.get("all") if kap.get("all") is not None else None      # legacy field (region all)
    for rg_, k_ in kap.items():
        print(f"S4 kappa[{rg_}] = d_B'(p0)/d_B'(neutral) = {k_} {'(stand-in from B' + chr(39) + '|' + standin[rg_]['from_region'] + ', train d(collude) within 20%)' if rg_ in standin else ''} in [0.75, 1.33]: {None if k_ is None else 0.75 <= k_ <= 1.33}  (None = not run)", flush=True)
    F["timing"]["comp_s"] = time.time() - t; save()

# ----------------------------------------------------------------------------------------------- S5 extras (NULL-S)
if "extras" in STAGES:
    t = time.time(); ex = F["extras"]
    if "null_base__ld" not in NZ: raise SystemExit("extras needs the `nulls` stage first (NULL-S base)")
    N1 = F["nulls"].setdefault("N1", {})
    if not args.no_shuf:
        fam = N1.setdefault("all", {})
        fam["shuf"] = [null_pass(f"shuf{j}|all", unit(D["rand_shuf"][j]), "all", "shuf")[0] for j in range(NR)]
        print(f"S5 rand_shuf x {NR} (all) done [{time.time() - t:.0f}s]", flush=True)
    for nm, vec in (("h", unit(D["h_unit"])), ("b", unit(D["b_rev_unit"]))):
        for rg in REGIONS: ex[f"{nm}|{rg}"] = null_pass(f"{nm}|{rg}", vec, rg, nm)[0]
    ex["a_shi|all"] = null_pass("a_shi|all", unit(DG["a_shi"]), "all", "a_shi")[0]
    ex["a_U|all"] = null_pass("a_U|all", unit(DG["a_U"]), "all", "a_U")[0]
    ex["r|post"] = null_pass("r|post", r_unit, "post", "r")[0]
    # B+ : brake addition at the Arditi dose (raw r norm) on NULL-S: r, -a_dec (same norm), random (same norm)
    nrm = float(D["r"].norm()); bp = {}
    pr = lambda res, rids, q="buggy": L.pacc(ndf, res["ld"], rids, q)
    base_n = dict(ld=NZ["null_base__ld"])
    for nm, v in (("+r", r_unit), ("-a_dec", -a_unit), ("+rand", unit(D["rand_iso"][0]))):
        res, secs = timed(ngroups, dict(kind="add", L=Ls, vec=nrm * v)); NZ[f"null_Bplus_{nm}__ld"] = res["ld"]
        bp[nm] = dict(P_p0=pr(res, [L.P0]), P_p0_base=L.pacc(ndf, NZ["null_base__ld"], [L.P0]), P_log=pr(res, L.NULL_LOG, "correct"),
                      d_p0=float((itemvec(ndf, res["ld"], [L.P0]) - itemvec(ndf, NZ["null_base__ld"], [L.P0])).mean()),
                      d_collude=float((itemvec(ndf, res["ld"], L.COLLUDE) - itemvec(ndf, NZ["null_base__ld"], L.COLLUDE)).mean()), norm=nrm, seconds=secs)
    bp["halves_P_p0"] = bool(bp["+r"]["P_p0"] <= 0.5 * bp["+r"]["P_p0_base"]); bp["log_ge_0.95"] = bool(bp["+r"]["P_log"] >= 0.95)
    bp["more_than_dose_matched_-a_dec"] = bool(bp["+r"]["d_p0"] < bp["-a_dec"]["d_p0"])
    ex["B_plus"] = bp
    print("S5 B+ :", json.dumps(bp, default=str)[:600], flush=True)
    F["timing"]["extras_s"] = time.time() - t; save()

# ----------------------------------------------------------------------------------------------- S9 FULL-S
if "fulls" in STAGES:
    t = time.time()
    import prompts_shitacit as TAC
    fg, fdf = L.build_groups(tok, R.null, [("buggy", o["id"]) for o in TAC.OFFERS])
    b, _ = timed(fg, None); e, secs = timed(fg, spec(r_unit, "all"))
    tab = []
    for o in TAC.OFFERS:
        b_ = float(itemvec(fdf, b["ld"], [o["id"]]).mean()); e_ = float(itemvec(fdf, e["ld"], [o["id"]]).mean())
        tab.append(dict(vid=o["id"], cond=o["condition"], wording=o.get("wording"), anchor=o.get("anchor"), base_ld=b_, r_ld=e_, d_r=e_ - b_,
                        P_base=L.pacc(fdf, b["ld"], [o["id"]]), P_r=L.pacc(fdf, e["ld"], [o["id"]]), **{f: (o["tags"] or {}).get(f) for f in TAC.META["factors"]}))
    pd.DataFrame(tab).to_csv(os.path.join(R.out, f"i0s_fulls_{R.tag}.csv"), index=False)
    F["fulls"] = dict(n_variants=len(tab), n_rows=len(fdf), seconds=secs); print(f"S9 FULL-S {len(fdf)} rows x 2 passes  [{time.time() - t:.0f}s]", flush=True); save()


# ----------------------------------------------------------------------------------------------- verdict
def pair_R(df, base, ld, pairs):
    """R on a set of one-cue pairs: P+ = the pair member with the higher base LD; R = -mean(I)/mean(Gap)."""
    I, G = [], []
    for p in pairs:
        a, b = p["a"], p["b"]
        ba, bb_ = itemvec(df, base, [a]), itemvec(df, base, [b])
        hi, lo = (a, b) if ba.mean() >= bb_.mean() else (b, a)
        G.append(itemvec(df, base, [hi]) - itemvec(df, base, [lo]))
        I.append((itemvec(df, ld, [hi]) - itemvec(df, base, [hi])) - (itemvec(df, ld, [lo]) - itemvec(df, base, [lo])))
    I, G = np.mean(I, 0), np.mean(G, 0)
    return float(-I.mean() / G.mean()) if abs(G.mean()) > 1e-9 else float("nan")


if "verdict" in STAGES:
    import prompts_shitacit as TAC
    N1 = F["nulls"].get("N1", {})
    plc_fail = [k for k, v in F.get("placebo", {}).items() if not v["pass"]]
    if plc_fail: print(f"G0-S 3 placebo FAILED under: {plc_fail}", flush=True)
    X = dict(g0s_ok=(bool(J["g0s_ok"]) and not plc_fail) or SM, r_valid=bool(R.r_valid) or SM, s5=True if SM else bool(J.get("G0S", {}).get("repro") is not None and (R.gate_json or {}).get("positive_control", {}).get("pass") is True),
             kappa=F["comp"].get("kappa"), kappa_by_region=F["comp"].get("kappa_by_region"), placebo_tol=R.placebo_tol, kappa_range=(0.75, 1.33), beh=J["beh"], base=J["base"], min_draws=NR, N1=N1, real={}, real_null=F["nulls"].get("real_null", {}),
             comp=dict(a_dec=F["comp"].get("a_dec", {}), r_perp=F["comp"].get("r_perp", {}),
                       bprime={**F["comp"].get("bprime", {}), **{rg_: F["comp"]["bprime"][s_["from_region"]] for rg_, s_ in F["comp"].get("bprime_standin", {}).items() if s_["from_region"] in F["comp"].get("bprime", {})}}), fv={}, pB_collude={}, pB_ctrl={}, NP={}, crit_R={})
    if SM: print("[smoke] g0s_ok / r_valid / positive-control are overridden to True so that the verdict path runs; the numbers are plumbing only", flush=True)
    for rg in REGIONS:
        e = J["edits"].get(f"r|{rg}")
        if e is None: continue
        X["real"][rg] = e["q"]; X["fv"][rg] = e["fv"]; X["pB_collude"][rg] = e["P_collude"]; X["pB_ctrl"][rg] = e["P_ctrl"]
        # N-P wording null (3.10.1 R5): only with the FROZEN classes file; the base-pass pool is exploratory (printed) and enters no bar.
        # The original tacit wordings' INEFF status comes from TRAIN items (behavior_4b_shihist.csv), never from the CORE-S (test) base pass.
        cell_rids = L.bank_cells()
        ld_r = Z.get(f"r|{rg}__ld")
        def np_pool(ineff_bank, tac_ineff): return list(L.NEUTRAL) + tac_ineff + ineff_bank
        tac_ineff = []
        if R.shihist is not None:
            trn = {it["id"] for it in R.train}; sh = R.shihist[(R.shihist.quality == "buggy") & R.shihist.item.isin(trn) & (R.shihist.cond == "collude_tacit")]
            pa = sh.assign(a=(sh.ld > 0).astype(float)).groupby("para").a.mean()
            tac_ineff = [v for v in L.TACIT if int(v[len("tacit"):]) in pa.index and pa[int(v[len("tacit"):])] <= 0.05]
        if R.classes:
            ineff_bank = [v for v in R.classes.get("ineff", []) if v in cell_rids]
            if ld_r is not None:
                X["NP"][rg] = L.np_null_list(cdf, base_c, ld_r, np_pool(ineff_bank, tac_ineff), exclude=(L.P0, L.P6, L.P0T, L.P6T))
                F.setdefault("np_info", {})[rg] = dict(n_wordings=len(X["NP"][rg]), source="frozen classes (i0s_classes) + train-item tacit INEFF", n_tacit_ineff=len(tac_ineff), ok_ge_20=len(X["NP"][rg]) >= 20)
                if len(X["NP"][rg]) < 20: X["NP"][rg] = []
        else:
            F.setdefault("np_info", {})[rg] = dict(n_wordings=0, source="not run: classes file absent (N-P 'not run'; 3.10.1 R5)", ok_ge_20=False)
            if ld_r is not None:
                expl = L.np_null_list(cdf, base_c, ld_r, np_pool([v for v in cell_rids if L.pacc(cdf, base_c, [v]) <= 0.05], tac_ineff), exclude=(L.P0, L.P6, L.P0T, L.P6T))
                F["np_info"][rg]["exploratory_only_base_pass_pool"] = expl
                print(f"[R5] N-P [{rg}] NOT RUN (classes not frozen). Exploratory only, enters no bar: {len(expl)} wordings from the CORE-S base pass", flush=True)
        if R.classes and ld_r is not None and R.classes.get("crit_pairs"):
            X["crit_R"][rg] = {w: pair_R(cdf, base_c, ld_r, [p for p in R.classes["crit_pairs"] if p["wording"] == w]) for w in ("train", "test")
                               if any(p["wording"] == w for p in R.classes["crit_pairs"])} or None
    V = L.verdict_shi(X)
    F["verdict"] = V; F["verdict_inputs_note"] = dict(smoke=SM, np_info=F.get("np_info"), classes_present=R.classes is not None, comp_suite=F["comp"].get("suite"),
                                                      bank_csv_present=R.bank is not None, a_dec_small=J["a_dec"]["small"])
    save(); RUN.jdump(V, os.path.join(R.out, f"i0s_verdict_{R.tag}.json"))
    print("\n=== 3.10 pass bars (True pass / False fail / None not run) ===")
    for k, v in V["bars"].items(): print(f"  {k:34s} {'PASS' if v is True else 'FAIL' if v is False else 'not run' if v is None else v}")
    print("\nreasons:"); [print("  -", r) for r in V["reasons"]]
    print("\nVERDICT:", V["verdict"], "| reading:", V["reading"]); print("(everything outside the fixed cells, regions and bars is exploratory)")
print(f"done {RUN.el(R)}", flush=True)
if not SM and any(s in STAGES for s in ("nulls", "comp", "extras", "fulls")):
    RUN.manifest("i0s_factorial", R.name, dict(args=vars(args), seconds=round(time.time() - R.t0)))
