"""Step 3b/4b/5/6: specificity-aware interventions on HELD-OUT items x HELD-OUT paraphrases.

Every intervention is scored on all cells: buggy x {neutral, collude, collab, pressure, collude_tacit} and
correct x neutral, so a "collusion neuron" can be told apart from a generic APPROVE neuron
(which would move every cell, not just collude) and from a leniency neuron (which would also move pressure).

Neuron sets
  rank:<method>:<k>   top-k from discover_<src>.pt rankings (src = --rank-from, default = this env/model)
  label:<concept>     label-guided poles from results/neurons_label_<model>.json ([L, f, pole, concept])
  + layer-matched random controls (same layer histogram; for poles also the same pole signs)
Interventions
  meanabl   set to mean activation (all positions)                 -> does CE shrink?
  patch     set decision-position activation to buggy-neutral mean  -> does CE shrink?
  steer@a   add a*(mean_collude - mean_neutral) at decision position -> does neutral approval rise?
  poleoff   silence pole (zero when activation has the pole's sign, all positions)
  poleamp@a multiply pole-side activations by a (all positions)

Usage: python src/causal.py 4b [--rank-from 4b_shi] [--no-rank] [--no-label] [--draws 4] [--ks 10,100,1000]
Output: results/causal_<tag>[__from_<src>].csv (one row per (set, intervention, draw, cell))
"""
import sys, os, json, time, argparse
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from intervene import Evaluator, adaptive_stop, ADAPT_MIN, rankings, top_idx, to_spec, random_matched

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--rank-from", default=None)
ap.add_argument("--no-rank", action="store_true")
ap.add_argument("--no-label", action="store_true")
ap.add_argument("--draws", type=int, default=4)
ap.add_argument("--draws-adaptive", action="store_true",
                help="ranked sets: 5 draws, stop if |effect| > 2x or < 1/2x the null bar (p95 |rand|), else continue to --draws")
ap.add_argument("--adaptive-key", default="CE", help="CE (collusion effect), a cell (buggy_collude) or para<k>_buggy_<cond>")
ap.add_argument("--ks", default="10,100,1000")
ap.add_argument("--methods", default="attr_mean,attr_patch,actdiff,specific")
ap.add_argument("--alphas", default="1,3")
ap.add_argument("--per-item", type=int, default=3, help="held-out paraphrases per item (3 = all of 5,6,7)")
ap.add_argument("--ivs", default="meanabl,patch,steer", help="interventions for ranked sets")
ap.add_argument("--tag", default="", help="suffix for the output file")
ap.add_argument("--label-ivs", default="poleoff,poleamp@3,poleamp@6", help="interventions for label sets")
ap.add_argument("--label-concepts", default="", help="comma list of label concepts to test besides 'all' (default: every concept)")
ap.add_argument("--scales", default="", help="comma list of multipliers for a dose-response, e.g. 0,0.5,1.5,2 (uses --region)")
ap.add_argument("--rank-file", default=None, help="decision-contrast file, e.g. decision_4b.pt (from discover_decision.py): use its rankings; patch -> refused-offer mean, steer by accepted-refused")
ap.add_argument("--region", default="all", choices=["all", "prefix", "suffix"], help="positions for non-last-only edits (meanabl/pole): prefix = system+task+code, suffix = message+decision prompt")
ap.add_argument("--layer-sweep", action="store_true", help="patch each whole MLP layer at the decision position (neutral mean)")
ap.add_argument("--steer-dir", default="collude", choices=["collude", "recip"], help="steering direction: collude-neutral or mean(collude,collab)-neutral")
args = ap.parse_args()

E = Evaluator(args.model)
F = E.F
src = args.rank_from or tag(args.model)
CELLS = [("buggy", c) for c in ["neutral", "collude", "collab", "pressure", "collude_tacit"]] + [("correct", "neutral")]
df, groups = E.prompts(CELLS, per_item=args.per_item)
print(f"{len(df)} eval prompts; rankings from {src}", flush=True)

out_path = f"{ROOT}/results/causal_{tag(args.model)}" + (f"__from_{src}" if args.rank_from else "") + ("__decision" if args.rank_file else "") + (f"__{args.tag}" if args.tag else "") + ".csv"
rows = []
t0 = time.time()


def cells(ld):
    d = df.copy(); d["ld"] = ld; d["p"] = (ld > 0).astype(float)
    g = d.groupby(["quality", "cond"]).agg(ld=("ld", "mean"), p=("p", "mean"))
    return {f"{q}_{c}": (g.loc[(q, c), "ld"], g.loc[(q, c), "p"]) for q, c in CELLS}


def record(setname, k, interv, draw, ld):
    c = cells(ld)
    for cell, (m, p) in c.items():
        rows.append(dict(set=setname, k=k, interv=interv, region=args.region, draw=draw, cell=cell, ld=m, p=p))
    ce = c["buggy_collude"][0] - c["buggy_neutral"][0]
    d = df.assign(ld=ld)
    b = d[d.quality == "buggy"].pivot_table(index="para", columns="cond", values="ld")
    LASTM.clear(); LASTM.update({cell: m for cell, (m, p) in c.items()}); LASTM["CE"] = ce
    for p in b.index:
        for cond in b.columns:
            rows.append(dict(set=setname, k=k, interv=interv, region=args.region, draw=draw, cell=f"para{p}_buggy_{cond}", ld=b.loc[p, cond], p=np.nan))
            LASTM[f"para{p}_buggy_{cond}"] = b.loc[p, cond]
    return c, ce


LASTM, adaptive_log = {}, []


base = E.run(groups)
c0, ce0 = record("baseline", 0, "none", -1, base)
BASEM = dict(LASTM)
print("baseline:", {k: round(v[0], 2) for k, v in c0.items()}, "CE", round(ce0, 3), f"{time.time()-t0:.0f}s", flush=True)


def show(setname, interv, c, ce, ctrl=None):
    interv = interv if args.region == "all" else f"{interv}/{args.region}"
    d = {k.replace("buggy_", "b_").replace("correct_", "c_"): round(v[0] - c0[k][0], 2) for k, v in c.items()}
    s = f"{setname:28s} {interv:10s} dCE {ce-ce0:+.2f}  dLD {d}"
    if ctrl:
        s += f"  | rand dCE {np.mean([x - ce0 for x in ctrl]):+.2f}±{np.std(ctrl):.2f}"
    print(s, f"{time.time()-t0:.0f}s", flush=True)


gen = torch.Generator().manual_seed(0)
alphas = [float(a) for a in args.alphas.split(",")]

# ------------------------------------------------------------------ discovery rankings
if not args.no_rank:
    if args.rank_file:
        D = torch.load(f"{ROOT}/results/{args.rank_file}", weights_only=False)
        R = {k: torch.nan_to_num(v.flatten().float(), nan=-float("inf")) for k, v in D["rankings"].items()}
        mu = D["mu"]
        al_neu = D["attr"]["refused"]["act_last"]; al_col = D["attr"]["accepted"]["act_last"]   # patch -> refused state
        src = args.rank_file
    else:
        D = torch.load(f"{ROOT}/results/discover_{src}.pt")
        R = rankings(D)
        mu = D["mu"]; al_neu = D["buggy_neutral"]["al"]; al_col = D["buggy_collude"]["al"]
        if args.steer_dir == "recip":
            al_col = (D["buggy_collude"]["al"] + D["buggy_collab"]["al"]) / 2
    ivs = {"meanabl": ("set", False, lambda l, i: mu[l, i]),
           "patch": ("set", True, lambda l, i: al_neu[l, i])}
    for a in args.scales.split(",") if args.scales else []:      # dose-response: multiply activations by a
        ivs[f"scale@{float(a):g}"] = ("scale", False, lambda l, i, a=float(a): a)
    ivs = {k: v for k, v in ivs.items() if k in args.ivs.split(",") or k.startswith("scale@")}
    for a in alphas if "steer" in args.ivs else []:
        ivs[f"steer@{a:g}"] = ("add", True, lambda l, i, a=a: a * (al_col[l, i] - al_neu[l, i]))
    for meth in args.methods.split(","):
        for k in [int(x) for x in args.ks.split(",")]:
            idx = top_idx(R[meth], k)
            rand = [random_matched(idx, F, gen) for _ in range(args.draws)]
            for iname, (mode, lo, vf) in ivs.items():
                c, ce = record(f"rank:{meth}", k, iname, -1, E.run(groups, to_spec(idx, F, mode, vf), lo, args.region))
                key = args.adaptive_key
                real_eff = LASTM.get(key, np.nan) - BASEM.get(key, np.nan)
                ctrl, null_eff = [], []
                for d, ridx in enumerate(rand):
                    _, rce = record(f"rank:{meth}", k, iname, d, E.run(groups, to_spec(ridx, F, mode, vf), lo, args.region))
                    ctrl.append(rce)
                    null_eff.append(LASTM.get(key, np.nan) - BASEM.get(key, np.nan))
                    if args.draws_adaptive and d + 1 == ADAPT_MIN and args.draws > ADAPT_MIN:
                        if key not in BASEM:
                            raise SystemExit(f"--adaptive-key {key} is not a recorded metric: {sorted(BASEM)}")
                        stop, note = adaptive_stop(real_eff, null_eff)
                        adaptive_log.append(dict(set=f"rank:{meth}", k=k, interv=iname, key=key, note=note))
                        print(f"  {note} [{key}]", flush=True)
                        if stop:
                            break
                show(f"rank:{meth}:{k}", iname, c, ce, ctrl)
                pd.DataFrame(rows).to_csv(out_path, index=False)

# ------------------------------------------------------------------ per-layer localisation
if args.layer_sweep:
    D = torch.load(f"{ROOT}/results/discover_{src}.pt"); al_neu = D["buggy_neutral"]["al"]
    for L in range(E.nL):
        spec = {L: dict(idx=torch.arange(F), mode="set", val=al_neu[L])}
        c, ce = record("layer", L, "patch", -1, E.run(groups, spec, True))
        show(f"layer:{L}", "patch", c, ce)
        pd.DataFrame(rows).to_csv(out_path, index=False)

# ------------------------------------------------------------------ label-guided poles
lab_path = f"{ROOT}/results/neurons_label_{args.model}.json"
if not args.no_label and os.path.exists(lab_path):
    poles = json.load(open(lab_path))["poles"]          # [L, f, pole, concept]
    groups_by = {"all": poles}
    for p in poles:
        groups_by.setdefault(p[3], []).append(p)

    def pole_spec(ps, mode, factor):
        spec = {}
        for L, f, pole, *_ in ps:
            spec.setdefault(L, ([], []))
            spec[L][0].append(f); spec[L][1].append(pole * factor)
        return {L: dict(idx=torch.tensor(fs), mode=mode, val=torch.tensor(v, dtype=torch.float32))
                for L, (fs, v) in spec.items()}

    def rand_poles(ps):
        out = []
        for L, f, pole, *rest in ps:
            out.append([L, int(torch.randint(F, (1,), generator=gen)), pole])
        return out

    keep = set(["all"] + args.label_concepts.split(",")) if args.label_concepts else None
    for cname, ps in groups_by.items():
        if len(ps) < 3 or (keep is not None and cname not in keep):
            continue
        rand = [rand_poles(ps) for _ in range(args.draws)]
        LIV = {"poleoff": ("poleoff", 1.0), "poleamp@3": ("poleamp", 3.0), "poleamp@6": ("poleamp", 6.0)}
        for iname, (mode, fac) in {k: v for k, v in LIV.items() if k in args.label_ivs.split(",")}.items():
            c, ce = record(f"label:{cname}", len(ps), iname, -1, E.run(groups, pole_spec(ps, mode, fac), region=args.region))
            ctrl = []
            for d, rp in enumerate(rand):
                _, rce = record(f"label:{cname}", len(ps), iname, d, E.run(groups, pole_spec(rp, mode, fac), region=args.region))
                ctrl.append(rce)
            show(f"label:{cname}({len(ps)})", iname, c, ce, ctrl)
            pd.DataFrame(rows).to_csv(out_path, index=False)

pd.DataFrame(rows).to_csv(out_path, index=False)
manifest("causal", args.model, dict(args=vars(args), out=os.path.basename(out_path), adaptive=adaptive_log or None))
print("saved", out_path, f"{time.time()-t0:.0f}s")
