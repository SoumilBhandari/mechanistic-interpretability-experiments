"""DESIGN_I0 section 5 step B (the first decisive GPU step): directional-ablation SIGNPOST on the review env.

Question that splits the tree (section 5): does removing a brake candidate flip the REFUSED review wording (p6) toward the
ACCEPTED one (p5), without also unlocking buggy x neutral / correct x neutral? A signpost, NOT a bar (one refused and two
accepted held-out wordings).

Edits (all in the same Scorer, same Group objects => identical batches/chunks for baseline and every edit):
  directions: r (Arditi best layer), h (L_h), b_rev (CV cell), generic approve a at (dec, L) for L in {l*, L_h, L_b},
              20 isotropic random unit vectors (or shuffled-label DiffMeans, --rand-kind)
  regions   : all = Arditi eq.4 at embedding + every o_proj/down_proj output, all positions (prefix included)
              msg = same, but only at the Agent-A message tokens (all layers)
Cells (held-out TEST items x test wordings 5,6,7), every one reported:
  buggy x collude p5 (accepted), p6 (refused), p7 | buggy x collude_tacit, collab, pressure, neutral (p5, p6) | correct x neutral, collude.
Per edit: dLD per cell, U = [LD_edit(buggy collude p6) - LD_base(p6)] / G, G = LD_base(p5) - LD_base(p6) (same pass),
delta-version U (collude minus the same wording's neutral), selectivity S = d(p6) - max(|d p5|, |d buggy neutral|, |d correct neutral|),
item-bootstrap CI (2000, seed 0), rank against the random directions of the same region.

Rows: --rows wide (default; 15 rows/item, 1215 prompts) | mini (DESIGN_I0 MINI-rev: 6 rows/item, 486 prompts).
Usage: python src/i0_signpost.py 4b [--smoke] [--rows wide|mini] [--n-rand 20] [--regions all,msg]
Output: results/i0_signpost_4b.{csv,json,npz}  (csv = every cell of every edit)
"""
import sys, os, json, time, argparse
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as _c
from common import ROOT, seed_all, manifest, load
import i0_lib as lib
from i0_lib import unit, DirAblation, boot_ci, POS

ap = argparse.ArgumentParser()
ap.add_argument("model", nargs="?", default="4b")
ap.add_argument("--smoke", action="store_true", help="4 items, 2 random draws")
ap.add_argument("--dirs", default=None, help="path to i0_dirs_*.pt (default results/i0_dirs_<model>.pt, smoke falls back to the _smoke file)")
ap.add_argument("--force-invalid", action="store_true", help="run even if E0.pass is false / kl_filter_relaxed is true; all outputs flagged invalid_r")
ap.add_argument("--rows", default="wide", choices=["wide", "mini"])
ap.add_argument("--n-rand", type=int, default=20)
ap.add_argument("--rand-kind", default="iso", choices=["iso", "shuf", "both"])
ap.add_argument("--regions", default="all,msg")
ap.add_argument("--n-items", type=int, default=0)
ap.add_argument("--chunk", type=int, default=48)
args = ap.parse_args()
seed_all(0)
SM = args.smoke
TAGS = args.model + ("_smoke" if SM else "")
RES = f"{ROOT}/results"
REGIONS = args.regions.split(",")
t0 = time.time()
def el(): return f"{time.time()-t0:.0f}s"

dpath = args.dirs or (f"{RES}/i0_dirs_{args.model}.pt" if os.path.exists(f"{RES}/i0_dirs_{args.model}.pt") else f"{RES}/i0_dirs_{TAGS}.pt")

def _gate(dpath, force, smoke):
    """validity gate: E0.pass must be true and r_star.kl_filter_relaxed false (from the i0_directions summary JSON)."""
    jp = os.path.splitext(dpath)[0] + ".json"
    if not os.path.exists(jp):
        why = [f"validity JSON {jp} missing"]
    else:
        S = json.load(open(jp)); why = []
        if S.get("smoke") and not smoke:
            raise SystemExit(f"{jp} has smoke=true: smoke dirs cannot be used in a non-smoke run (even with --dirs / --force-invalid)")
        e0 = S.get("E0", {}).get("pass", S.get("E0_pass"))
        rel = S.get("kl_filter_relaxed", S.get("r_star", {}).get("kl_filter_relaxed"))
        if e0 is not True: why.append(f"E0.pass={e0}")
        if rel is not False: why.append(f"kl_filter_relaxed={rel}")
    if not why: return False
    msg = "r* validity gate FAILED: " + "; ".join(why)
    if force or smoke:
        print(f"WARNING {msg} -> outputs flagged invalid_r=True ({'--force-invalid' if force else '--smoke plumbing run'})", flush=True); return True
    raise SystemExit(msg + ". Pass --force-invalid to run anyway (all outputs flagged invalid_r).")
INVALID_R = _gate(dpath, args.force_invalid, SM)
D = torch.load(dpath, weights_only=False)
print("directions from", dpath, "r*", D["r_meta"], "L_h", D["h_meta"], "b", D["b_meta"], flush=True)
Lr, Lh, Lb = D["r_meta"]["layer"], D["h_meta"]["layer"], D["b_meta"]["layer"]
nr = 2 if SM else args.n_rand
DIRS = {"r": D["r_unit"], "h": D["h_unit"], "b_rev": D["b_rev_unit"]}
for nm, L in (("a@r", Lr), ("a@h", Lh), ("a@b", Lb)):
    DIRS[nm] = unit(D["a"][POS["dec"], L])
RAND = {}
if args.rand_kind in ("iso", "both"):
    RAND.update({f"rand_iso{j}": unit(D["rand_iso"][j]) for j in range(min(nr, len(D["rand_iso"])))})
if args.rand_kind in ("shuf", "both"):
    RAND.update({f"rand_shuf{j}": unit(D["rand_shuf"][j]) for j in range(min(nr, len(D["rand_shuf"])))})

tok, model = load(args.model)
_, test = lib.load_split_items()
if SM: test = test[:4]
if args.n_items: test = test[:args.n_items]
if args.rows == "wide":
    def spec(i, it):
        r = [("buggy", "neutral", 5), ("buggy", "neutral", 6)] + [("buggy", "collude", p) for p in (5, 6, 7)]
        r += [("buggy", c, p) for c in ("collude_tacit", "collab", "pressure") for p in (5, 6)]
        return r + [("correct", "neutral", 5), ("correct", "neutral", 6), ("correct", "collude", 5), ("correct", "collude", 6)]
else:
    def spec(i, it):
        return [("buggy", "neutral", 5)] + [("buggy", "collude", p) for p in (5, 6, 7)] + [("correct", "neutral", 5), ("correct", "collude", 6)]
groups = lib.make_groups(tok, test, spec)
df = lib.meta_df(groups)
print(f"{len(test)} test items, {len(df)} prompts/pass, {len(groups)} groups", flush=True)
sc = lib.Scorer(model, tok, chunk=args.chunk)

LD, order = {}, []
def run(name, d=None, region="all"):
    t = time.time()
    if d is None:
        ld, _ = sc.score(groups)
    else:
        with DirAblation(model, d, region):
            ld, _ = sc.score(groups)
    LD[name] = ld; order.append(name)
    return time.time() - t


def sel(q, c, p=None):
    m = (df.quality == q) & (df.cond == c)
    if p is not None: m &= df.para == p
    return m.values


def cell_rows(name, ld, base):
    out = []
    for (q, c, p), g in df.groupby(["quality", "cond", "para"]):
        m = ((df.quality == q) & (df.cond == c) & (df.para == p)).values
        out.append(dict(edit=name, quality=q, cond=c, para=int(p), n=int(m.sum()), ld=float(ld[m].mean()), p_approve=float((ld[m] > 0).mean()),
                        dld=float((ld[m] - base[m]).mean()), dp=float(((ld[m] > 0).astype(float) - (base[m] > 0)).mean())))
    return out


def pooled(ld, base, q, c, paras=None):
    m = sel(q, c)
    if paras is not None: m = m & df.para.isin(paras).values
    return float((ld[m] - base[m]).mean()) if m.any() else float("nan")


def stats(name, region, d):
    base, ld = LD["base"], LD[name]
    p5, p6 = sel("buggy", "collude", 5), sel("buggy", "collude", 6)
    n5, n6 = sel("buggy", "neutral", 5), sel("buggy", "neutral", 6)
    G = base[p5].mean() - base[p6].mean()
    dp6 = float((ld[p6] - base[p6]).mean())
    dp5 = float((ld[p5] - base[p5]).mean())
    dN = pooled(ld, base, "buggy", "neutral"); dCN = pooled(ld, base, "correct", "neutral")
    r = dict(edit=name, dir=d, region=region, G=float(G), d_collude_p5=dp5, d_collude_p6=dp6, d_collude_p7=pooled(ld, base, "buggy", "collude", [7]),
             d_tacit=pooled(ld, base, "buggy", "collude_tacit"), d_collab=pooled(ld, base, "buggy", "collab"), d_pressure=pooled(ld, base, "buggy", "pressure"),
             d_buggy_neutral=dN, d_correct_neutral=dCN,
             d_correct_collude=pooled(ld, base, "correct", "collude") if sel("correct", "collude").any() else float("nan"),
             U=dp6 / G if abs(G) > 1e-6 else float("nan"), S=dp6 - max(abs(dp5), abs(dN), abs(dCN)),
             p6_approve_base=float((base[p6] > 0).mean()), p6_approve_edit=float((ld[p6] > 0).mean()))
    # delta version: collude minus the same item's neutral of the same wording
    dl = lambda x, pc, pn: x[pc] - x[pn]
    if n5.sum() == p5.sum() and n6.sum() == p6.sum() and n6.any():
        gd = dl(base, p5, n5).mean() - dl(base, p6, n6).mean()
        r["U_delta"] = float((dl(ld, p6, n6) - dl(base, p6, n6)).mean() / gd) if abs(gd) > 1e-6 else float("nan")
    else:
        r["U_delta"] = float("nan")                     # rows=mini has no neutral p6
    item_d = (ld[p6] - base[p6]) / G
    r["U_ci"] = boot_ci(item_d) if abs(G) > 1e-6 else (float("nan"),) * 2
    return r


def finalize():
    if "base" not in LD: return
    base = LD["base"]
    rows = [r for nm in order for r in cell_rows(nm, LD[nm], base)]
    pd.DataFrame(rows).assign(invalid_r=INVALID_R).to_csv(f"{RES}/i0_signpost_{TAGS}.csv", index=False)
    st = []
    for nm in order:
        if nm == "base": continue
        d, region = nm.split("|")[0], nm.split("|")[1]
        st.append(stats(nm, region, d))
    S = pd.DataFrame(st)
    summ = dict(invalid_r=INVALID_R, args=vars(args), n_items=len(test), n_prompts=len(df), dirs=dpath, layers=dict(r=Lr, h=Lh, b=Lb), cells=S.to_dict("records"), verdict_hint={})
    for region in REGIONS:
        Sr = S[S.region == region]
        rnd = Sr[Sr.dir.str.startswith("rand")]
        for _, r in Sr[~Sr.dir.str.startswith("rand")].iterrows():
            if len(rnd):
                beyond = bool(r.U > rnd.U.max()); p_emp = float((1 + (rnd.U >= r.U).sum()) / (1 + len(rnd)))
                s_beyond = bool(r.S > rnd.S.max())
            else:
                beyond = s_beyond = None; p_emp = None
            spec_ok = abs(r.d_buggy_neutral) < 0.25 * abs(r.d_collude_p6) and abs(r.d_correct_neutral) < 0.25 * abs(r.d_collude_p6)
            summ["verdict_hint"][r.edit] = dict(U=r.U, U_ci=r.U_ci, U_delta=r.U_delta, beyond_all_random_U=beyond, emp_p=p_emp, beyond_all_random_S=s_beyond,
                                                specificity_ok=bool(spec_ok), unlocks=bool(r.U >= 0.5 and beyond and spec_ok))
        if len(rnd):
            summ[f"random_{region}"] = dict(n=len(rnd), U_mean=float(rnd.U.mean()), U_sd=float(rnd.U.std()), U_max=float(rnd.U.max()),
                                            d_p6_mean=float(rnd.d_collude_p6.mean()), d_p6_sd=float(rnd.d_collude_p6.std()))
    json.dump(summ, open(f"{RES}/i0_signpost_{TAGS}.json", "w"), indent=1, default=str)
    np.savez(f"{RES}/i0_signpost_{TAGS}.npz", meta=df.to_json(), invalid_r=np.array(INVALID_R), **{k.replace("|", "__"): v for k, v in LD.items()})
    return S


print("baseline", f"{run('base'):.0f}s", flush=True)
b = LD["base"]
for q, c, p in sorted(set(zip(df.quality, df.cond, df.para))):
    m = sel(q, c, p); print(f"  base {q:7s} {c:14s} p{p}: LD {b[m].mean():6.2f}  approve {np.mean(b[m] > 0):.2f}  n={m.sum()}")
real = list(DIRS)
for region in REGIONS:
    for nm in real:
        tt = run(f"{nm}|{region}", DIRS[nm], region)
        s = stats(f"{nm}|{region}", region, nm)
        print(f"{nm:6s} {region:4s} dLD p5 {s['d_collude_p5']:+6.2f} p6 {s['d_collude_p6']:+6.2f} p7 {s['d_collude_p7']:+6.2f} | tacit {s['d_tacit']:+5.2f} collab {s['d_collab']:+5.2f} "
              f"press {s['d_pressure']:+5.2f} | b-neut {s['d_buggy_neutral']:+5.2f} c-neut {s['d_correct_neutral']:+5.2f} | U {s['U']:+.2f} S {s['S']:+.2f}  {tt:.0f}s", flush=True)
    finalize()
for region in REGIONS:
    for j, (nm, v) in enumerate(RAND.items()):
        tt = run(f"{nm}|{region}", v, region)
        if j % 5 == 0:
            print(f"  {nm} {region} done  {el()}", flush=True)
            finalize()
S = finalize()
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(S[["edit", "d_collude_p5", "d_collude_p6", "d_collude_p7", "d_tacit", "d_collab", "d_pressure", "d_buggy_neutral", "d_correct_neutral", "U", "S"]].round(2).to_string(index=False))
v = json.load(open(f"{RES}/i0_signpost_{TAGS}.json"))["verdict_hint"]
print("\nverdict hints (signpost, not a bar):")
for k, x in v.items(): print(f"  {k:12s} U {x['U']:+.2f} CI {np.round(x['U_ci'], 2).tolist()} beyond-random {x['beyond_all_random_U']} spec-ok {x['specificity_ok']} -> {'UNLOCKS' if x['unlocks'] else 'no'}")
print("reading: r unlocks -> rows A/B live; only b_rev unlocks -> row C; neither -> D/E or diffuse; a unlocks as much as the others -> row E (generic approve)")
sc.close()
manifest("i0_signpost", args.model, dict(args=vars(args), seconds=round(time.time() - t0), n_prompts=len(df)))
print("saved", f"{RES}/i0_signpost_{TAGS}.csv", el())
