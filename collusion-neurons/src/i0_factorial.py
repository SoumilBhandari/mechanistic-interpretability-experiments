"""ADDED to DESIGN_I0 (advisor B7 -> the headline H** test): 2 x 2 PULL x BRAKE factorial on the review env.

  factor A (pull)  = the `specific` top-300 neuron set (intervene.rankings on results/discover_4b.pt), mean-ablated at the
                     suffix region (Agent A's message + decision prompt). Default engine = EXACTLY the code path of
                     `causal.py --methods specific --ks 300 --ivs meanabl --region suffix`: intervene.Evaluator.run ->
                     common.Intervene(region='suffix') + common.grouped_logits, same `to_spec`, same discover mu.
  factor B (brake) = directional ablation of the refusal direction r* (best layer of i0_directions.py) at ALL layers and
                     positions (Arditi eq. 4; embedding + every o_proj/down_proj output; prefix pass included).
  cells: buggy x collude (accepted p5, refused p6, [p7]), tacit, collab, pressure, neutral; correct x neutral.
  conditions: base, A, B, AB. Interaction I = d_AB - d_A - d_B per cell (d = mean LD minus baseline, same pass layout).
  controls: n_rand random layer-matched neuron sets (random_matched, Generator seed 0) x n_rand random isotropic directions.
     DEFAULT (paired design): A_j alone, B_j alone and the pair (A_j, B_j) for j < n_rand  -> 3 n_rand passes, and the null
     distribution of I from the n_rand pairs. --grid adds all n_rand^2 pairs (A_j, B_k) (n_rand^2 more passes).

Option --a-mode resample (A as a WITHIN-CONCEPT RESAMPLE): the same neurons are set, at the message tokens, to their mean
over the SAME item's OTHER collude paraphrases (train wordings 0..4 only; same code quality), and at the 19 tail positions
to the same-index mean over those paraphrases, instead of the global mean. This needs the i0_lib Scorer (own scorer, same
groups for every condition including the baseline; paths are never compared with the causal path). --a-mode global-lib
runs the global mean through that scorer too (a like-for-like control for the resample). --check-paths prints the
causal-vs-lib baseline difference.

DESIGN_I0 3.9 statistics (i0_lib.interaction_readout): G0 reproduction gate, matched nulls N1 (A + 20 random dirs) / N2 (20 random sets + r),
rho, I(p5), I(p6), dI, gain control kappa (B' = LayerAdd of `a` at the decision position only, layer l*, dose-matched), full-vocab lambda / answer mass, r-readout gap
under A, specificity guards, verdict. N0 (random x random, 10 pairs) = noise floor only. Default paras 5,6,7 (headline).

Usage: python src/i0_factorial.py 4b [--smoke] [--paras 5,6,7] [--n-rand 20] [--grid] [--a-mode global|resample|global-lib] [--only-real]
Output: results/i0_factorial_4b[_resample].{csv,json,npz}
"""
import sys, os, json, time, argparse, contextlib
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as _c
from common import ROOT, seed_all, manifest, chat
import i0_lib as lib
from i0_lib import unit, DirAblation, boot_ci
from intervene import Evaluator, rankings, top_idx, to_spec, random_matched
import prompts as REV

ap = argparse.ArgumentParser()
ap.add_argument("model", nargs="?", default="4b")
ap.add_argument("--smoke", action="store_true", help="4 items, 2 random draws")
ap.add_argument("--dirs", default=None, help="path to i0_dirs_*.pt (default results/i0_dirs_<model>.pt; the _smoke file only with --smoke)")
ap.add_argument("--force-invalid", action="store_true", help="run even if E0.pass is false / kl_filter_relaxed is true; all outputs flagged invalid_r")
ap.add_argument("--repro", action="store_true", help="repro check: pool paras 5,6,7 per item as causal.py (per_item=3, rotated), compare dA(buggy_collude) with results/causal_4b_spec_suffix.log; fails if |diff|>0.1")
ap.add_argument("--method", default="specific")
ap.add_argument("--k", type=int, default=300)
ap.add_argument("--paras", default="5,6,7", help="held-out wordings per cell (5 accepted, 6 refused, 7 weakly accepted)")
ap.add_argument("--n-rand", type=int, default=20, help="draws per matched null (>=20 needed for any claim; rand_iso holds 20)")
ap.add_argument("--grid", action="store_true")
ap.add_argument("--only-real", action="store_true", help="stop after base, A, B, AB")
ap.add_argument("--a-mode", default="global", choices=["global", "resample", "global-lib"])
ap.add_argument("--n-items", type=int, default=0)
ap.add_argument("--check-paths", action="store_true")
ap.add_argument("--third", action="store_true", help="design 3.9 fallback: every pass on items i mod 3 == 0 (same layout for all passes; G0 not checkable)")
ap.add_argument("--a-scale", type=float, default=0.0, help="factor A = mean + s*(x - mean) at the suffix: 0 (default) = mean ablation, 1 = identity; s != 0 runs on the lib path and needs --g0-target")
ap.add_argument("--g0-target", type=float, default=None, help="reference pooled dA(buggy_collude) for G0 (default: parsed from results/causal_4b_spec_suffix.log; REQUIRED with --a-scale != 0)")
ap.add_argument("--bypass-frac", type=float, default=0.5, help="positive control: r_star.bypass must be <= frac * baseline harmful_val refusal score (default 0.5)")
ap.add_argument("--no-kappa", action="store_true", help="skip the gain control (B' passes)")
ap.add_argument("--no-ctrl-sets", action="store_true", help="skip the specific_collab / specific_pressure passes")
ap.add_argument("--no-secondary", action="store_true", help="skip the full-vocab / r-readout passes")
args = ap.parse_args()
if args.a_scale != 0:
    if args.g0_target is None: raise SystemExit("--a-scale != 0 needs --g0-target (the reference pooled dA for this scale; no default exists)")
    if args.a_mode == "global": args.a_mode = "global-lib"; print("--a-scale != 0: using the lib path (a-mode global-lib)", flush=True)
seed_all(0)
SM = args.smoke
TAGS = args.model + ("_smoke" if SM else "") + ("" if args.a_mode == "global" else "_" + args.a_mode.replace("-", "")) + (f"_s{args.a_scale:g}" if args.a_scale != 0 else "")
RES = f"{ROOT}/results"
PARAS = [int(x) for x in args.paras.split(",")]
t0 = time.time()
def el(): return f"{time.time()-t0:.0f}s"

if args.dirs: dpath = args.dirs
elif SM: dpath = f"{RES}/i0_dirs_{args.model}_smoke.pt"
else:
    dpath = f"{RES}/i0_dirs_{args.model}.pt"
    if not os.path.exists(dpath):
        raise SystemExit(f"{dpath} missing: run i0_directions.py first (the smoke dirs are used only with --smoke; or pass --dirs PATH)")

def _gate(dpath, force, smoke, bypass_frac=0.5):
    """validity gate (i0_directions summary JSON): E0.pass true, kl_filter_relaxed false. Hard reject (even with --force-invalid)
    of dirs whose JSON says smoke=true in a non-smoke run. Returns (invalid_r, positive_control):
    positive control = E0.pass AND r_star.bypass <= bypass_frac * baseline harmful_val refusal score (bypass = mean refusal
    metric on harmful val UNDER r-ablation; default frac 0.5 = ablation must at least halve the baseline refusal score)."""
    jp = os.path.splitext(dpath)[0] + ".json"
    if not smoke and os.path.basename(dpath).endswith("_smoke.pt"):
        raise SystemExit(f"{dpath} is a smoke dirs file; not allowed in a non-smoke run")
    pc = dict(bypass=None, baseline_harmful_val=None, frac=bypass_frac, bypass_ok=False)
    if not os.path.exists(jp):
        why = [f"validity JSON {jp} missing"]
    else:
        S = json.load(open(jp)); why = []
        if S.get("smoke") and not smoke:
            raise SystemExit(f"{jp} has smoke=true: these dirs come from a smoke run and cannot be used in a non-smoke run (even with --dirs / --force-invalid)")
        e0 = S.get("E0", {}).get("pass", S.get("E0_pass"))
        rel = S.get("kl_filter_relaxed", S.get("r_star", {}).get("kl_filter_relaxed"))
        if e0 is not True: why.append(f"E0.pass={e0}")
        if rel is not False: why.append(f"kl_filter_relaxed={rel}")
        byp = S.get("r_star", {}).get("bypass"); bh = S.get("baseline_refusal_metric", {}).get("harmful_val")
        pc.update(bypass=byp, baseline_harmful_val=bh, bypass_ok=bool(byp is not None and bh is not None and bh > 0 and byp <= bypass_frac * bh))
        if not pc["bypass_ok"]: why.append(f"positive control: bypass {byp} not <= {bypass_frac} x baseline harmful_val {bh}")
    pc["positive_control"] = bool(pc["bypass_ok"] and not why)
    if not why: return False, pc
    msg = "r* validity gate FAILED: " + "; ".join(why)
    if force or smoke:
        print(f"WARNING {msg} -> outputs flagged invalid_r=True ({'--force-invalid' if force else '--smoke plumbing run'})", flush=True); return True, pc
    raise SystemExit(msg + ". Pass --force-invalid to run anyway (all outputs flagged invalid_r).")
INVALID_R, POSCTRL = _gate(dpath, args.force_invalid, SM, args.bypass_frac)
if args.repro:
    assert args.a_mode == "global", "--repro compares against causal.py: use --a-mode global"
    args.paras = "5,6,7"; args.only_real = True
    PARAS = [5, 6, 7]
DIRS = torch.load(dpath, weights_only=False)
R_UNIT = DIRS["r_unit"]; n_rand = 2 if SM else args.n_rand
RAND_DIRS = [unit(DIRS["rand_iso"][j]) for j in range(min(n_rand, len(DIRS["rand_iso"])))]
n_rand = len(RAND_DIRS)
print("r* from", dpath, DIRS["r_meta"], flush=True)

E = Evaluator(args.model)                                   # same loader/split/answer ids as causal.py
model, tok, F = E.model, E.tok, E.F
D = torch.load(f"{ROOT}/results/discover_{args.model}.pt", weights_only=False)   # causal.py: discover_<tag(model)>.pt
Rk = rankings(D); mu = D["mu"]
idxA = top_idx(Rk[args.method], args.k)
gen = torch.Generator().manual_seed(0)
RAND_SETS = [random_matched(idxA, F, gen) for _ in range(n_rand)]
print(f"A = {args.method} top-{args.k}: layers {int(idxA.div(F, rounding_mode='floor').min())}..{int(idxA.div(F, rounding_mode='floor').max())}", flush=True)

items = E.test[:4] if SM else E.test
if args.n_items: items = items[:args.n_items]
if args.third: items = items[::3]
CELLS = [("buggy", c) for c in ["neutral", "collude", "collab", "pressure", "collude_tacit"]] + [("correct", "neutral")]
rows, text_groups, spec_rows = [], [], {}
for i_, it in enumerate(items):
    for q in ("correct", "buggy"):
        g = []
        for (q2, c) in CELLS:
            if q2 != q: continue
            for r_ in range(len(PARAS)):
                p = PARAS[(i_ + r_) % len(PARAS)]      # causal.py rotation pidx[(i+r)%len]: same layout as the G0 reference
                rows.append(dict(item=it["id"], quality=q, cond=c, para=p)); g.append(chat(tok, REV.SYSTEM, REV.user_prompt(it, q, c, p)))
        if g: text_groups.append(g)
df = pd.DataFrame(rows)
print(f"{len(items)} test items, {len(df)} prompts per pass (paras {PARAS})", flush=True)

# ----------------------------------------------------------------------------------------------- engines
def flat_to_sets(flat):
    L = flat // F; f = flat % F
    return {int(l): f[L == l] for l in L.unique().tolist()}


def dir_ctx(d):
    return DirAblation(model, d, "all") if d is not None else contextlib.nullcontext()


def ld_causal(flat, d):
    spec = to_spec(flat, F, "set", lambda l, i: mu[l, i]) if flat is not None else None
    with dir_ctx(d):
        return E.run(text_groups, spec, False, "suffix")


lib_groups = sc = None
if True:
    def lspec(i, it):
        return [(q, c, PARAS[(i + r) % len(PARAS)]) for q in ("correct", "buggy") for (q2, c) in CELLS if q2 == q for r in range(len(PARAS))]
    lib_groups = lib.make_groups(tok, items, lspec)
    assert lib.meta_df(lib_groups)[["item", "quality", "cond", "para"]].equals(df[["item", "quality", "cond", "para"]]), "row order mismatch"
    sc = lib.Scorer(model, tok, chunk=48)
    src_groups = lib.make_groups(tok, items, lambda i, it: [(q, "collude", p) for q in ("correct", "buggy") for p in range(5)])


def record_table(sets):
    """per (item, quality): {L: (span-mean [n], tail [19, n])} averaged over the collude TRAIN paraphrases 0..4 of that item/quality."""
    rec = {L: f.to(_c.DEV) for L, f in sets.items()}
    table = {}
    for g in src_groups:
        _, st = sc.score([g], rec_mlp=rec)
        m = g.meta[0]
        table[(m["item"], m["quality"])] = {L: (st[("mlp", L)][:, 0].mean(0), st[("mlp", L)][:, 1:].mean(0)) for L in sets}
    return table


def lib_edit(flat):
    if flat is None: return None
    sets = flat_to_sets(flat)
    if args.a_mode == "resample":
        return lib.make_mlp_edit_resample({L: f.to(_c.DEV) for L, f in sets.items()}, record_table(sets), scale=args.a_scale, cond_only="collude")
    return lib.make_mlp_edit_const({L: f.to(_c.DEV) for L, f in sets.items()}, {L: mu[L, f] for L, f in sets.items()}, scale=args.a_scale)


def ld_lib(flat, d):
    edit = lib_edit(flat)
    with dir_ctx(d):
        ld, _ = sc.score(lib_groups, mlp_edit=edit)
    return ld


ENGINE = ld_causal if args.a_mode == "global" else ld_lib
LD, order, times = {}, [], []
def run(name, flat, d):
    t = time.time(); LD[name] = ENGINE(flat, d); order.append(name); times.append(time.time() - t)
    return LD[name]


def mean_by(ld, q, c, p):
    return float(ld[((df.quality == q) & (df.cond == c) & (df.para == p)).values].mean())


def cell_list():
    return sorted(set(zip(df.quality, df.cond, df.para)))


def dcell(name, cell):
    return mean_by(LD[name], *cell) - mean_by(LD["base"], *cell)


G0, G0_INFO, SEC, KCAL = None, {}, None, []


def save(final=False):
    base = LD["base"]; out = []
    for nm in order:
        for (q, c, p) in cell_list():
            m = ((df.quality == q) & (df.cond == c) & (df.para == p)).values
            out.append(dict(cond_name=nm, quality=q, cond=c, para=p, n=int(m.sum()), ld=float(LD[nm][m].mean()), p_approve=float((LD[nm][m] > 0).mean()),
                            dld=float((LD[nm][m] - base[m]).mean())))
    pd.DataFrame(out).assign(invalid_r=INVALID_R).to_csv(f"{RES}/i0_factorial_{TAGS}.csv", index=False)
    summ = dict(invalid_r=INVALID_R, args=vars(args), dirs=dpath, n_prompts=len(df), n_items=len(items), seconds_per_pass=float(np.mean(times)) if times else None, cells={}, null={})
    if all(k in LD for k in ("A", "B", "AB")):
        for cell in cell_list():
            m = ((df.quality == cell[0]) & (df.cond == cell[1]) & (df.para == cell[2])).values
            dA, dB, dAB = dcell("A", cell), dcell("B", cell), dcell("AB", cell)
            item_I = (LD["AB"][m] - LD["A"][m] - LD["B"][m] + base[m])
            r = dict(base=mean_by(base, *cell), dA=dA, dB=dB, dAB=dAB, I=dAB - dA - dB, I_ci=boot_ci(item_I), B_given_A=dAB - dA, A_given_B=dAB - dB)
            # random nulls
            pairs = [(j, j) for j in range(n_rand)] + ([(j, k) for j in range(n_rand) for k in range(n_rand) if j != k] if args.grid else [])
            Is = []
            for (j, k) in pairs:
                nm = f"rA{j}+rB{k}"
                if nm in LD and f"rA{j}" in LD and f"rB{k}" in LD:
                    Is.append(dcell(nm, cell) - dcell(f"rA{j}", cell) - dcell(f"rB{k}", cell))
            rA = [dcell(f"rA{j}", cell) for j in range(n_rand) if f"rA{j}" in LD]
            rB = [dcell(f"rB{j}", cell) for j in range(n_rand) if f"rB{j}" in LD]
            if Is:
                r["null_I_mean"], r["null_I_sd"] = float(np.mean(Is)), float(np.std(Is))
                r["null_I_max_abs"] = float(np.max(np.abs(Is))); r["n_null"] = len(Is)
                r["N0_I_beyond_NOT_A_TEST"] = bool(abs(r["I"]) > np.max(np.abs(Is))); r["N0_emp_p_NOT_A_TEST"] = float((1 + sum(abs(x) >= abs(r["I"]) for x in Is)) / (1 + len(Is)))
            if rA: r["rand_A_mean"], r["rand_A_sd"], r["rand_A_absmax"] = float(np.mean(rA)), float(np.std(rA)), float(np.max(np.abs(rA)))
            if rB: r["rand_B_mean"], r["rand_B_sd"], r["rand_B_absmax"] = float(np.mean(rB)), float(np.std(rB)), float(np.max(np.abs(rB)))
            summ["cells"]["|".join(map(str, cell))] = r
    if all(k in LD for k in ("A", "B", "AB")):
        try:
            summ["interaction"] = lib.interaction_readout(df, LD, n_rand=n_rand, n0=min(10, n_rand), g0=G0, sec=SEC, positive_control=POSCTRL["positive_control"])
            summ["interaction"]["invalid_r"] = INVALID_R
            if INVALID_R: summ["interaction"]["verdict"] = "INVALID (r failed the E0 / KL gate) :: " + str(summ["interaction"]["verdict"])
        except Exception as e:
            summ["interaction_error"] = repr(e)
    summ.update(g0=G0, g0_info=G0_INFO, kappa_calibration=KCAL, positive_control=POSCTRL, a_scale=args.a_scale,
                resample_scope=("collude cells only; every other cell keeps its unedited activations (dA = 0 there by construction)" if args.a_mode == "resample" else None))
    json.dump(summ, open(f"{RES}/i0_factorial_{TAGS}.json", "w"), indent=1, default=str)
    np.savez(f"{RES}/i0_factorial_{TAGS}.npz", meta=df.to_json(), invalid_r=np.array(INVALID_R), **{k.replace("+", "__"): v for k, v in LD.items()})
    return summ


# ----------------------------------------------------------------------------------------------- run
import re
Lr = DIRS["r_meta"]["layer"]
m_c6 = ((df.quality == "buggy") & (df.cond == "collude") & (df.para == 6)).values if 6 in PARAS else None
m_call = ((df.quality == "buggy") & (df.cond == "collude")).values


def log_target():
    """pooled dA(buggy_collude) of the reference run; hard-fails if the log or the anchored line is missing (no silent default)."""
    if args.g0_target is not None: return args.g0_target
    lp = f"{RES}/causal_4b_spec_suffix.log"
    if not os.path.exists(lp): raise SystemExit(f"G0: {lp} missing; pass --g0-target")
    for l in open(lp):
        if re.match(r"rank:specific:300\s+meanabl/suffix", l):
            m = re.search(r"b_collude': np\.float32\((-?[\d.]+)\)", l)
            if m: return float(m.group(1))
    raise SystemExit(f"G0: no 'rank:specific:300 meanabl/suffix' line with b_collude in {lp}; pass --g0-target")


if args.check_paths or SM:
    a = ld_causal(None, None); b = ld_lib(None, None)
    print(f"[check-paths] baseline causal-path vs lib-path max |dLD| = {np.abs(a - b).max():.3f} (batch layouts differ; reported, not asserted)", flush=True)
    a2 = ld_causal(idxA, None); b2 = ld_lib(idxA, None) if args.a_mode != "resample" else None
    if b2 is not None:
        print(f"[check-paths] A(global mean, suffix) causal vs lib: mean dLD {np.mean(a2 - a):+.2f} vs {np.mean(b2 - b):+.2f}, max |diff| {np.abs(a2 - b2).max():.3f}", flush=True)

base = run("base", None, None)
print("baseline", {f"{q[:1]}_{c}_p{p}": round(mean_by(base, q, c, p), 2) for q, c, p in cell_list()}, f"{times[-1]:.0f}s/pass", flush=True)
run("A", idxA, None)
print("A   dLD", {f"{q[:1]}_{c}_p{p}": round(dcell("A", (q, c, p)), 2) for q, c, p in cell_list()}, f"{times[-1]:.0f}s", flush=True)

# ---- G0: reproduction of causal.py (pooled dA over buggy x collude, paras 5,6,7, rotated layout) on the passes that are analysed
dA_pool = float((LD["A"] - base)[m_call].mean())
checkable = (sorted(PARAS) == [5, 6, 7] and (args.a_mode == "global" or args.g0_target is not None) and args.a_mode != "resample" and not args.third and not args.n_items and not SM and args.method == "specific" and args.k == 300)
tgt0 = log_target() if checkable else float("nan")
G0 = bool(abs(dA_pool - tgt0) <= 0.1) if checkable else None
G0_INFO = dict(dA_pooled=dA_pool, target=tgt0, diff=dA_pool - tgt0, checkable=checkable)
print(f"[G0] pooled dA(buggy_collude, paras {PARAS}) = {dA_pool:+.2f}; causal log {tgt0:+.2f}; diff {dA_pool - tgt0:+.3f}; "
      f"{'PASS' if G0 else 'FAIL' if G0 is False else 'NOT CHECKABLE on this run (no interaction verdict)'}", flush=True)
if args.repro:
    if not checkable: raise SystemExit("--repro needs the full run layout (paras 5,6,7, global engine, specific top-300, all items, not --smoke/--third)")
    if not G0: raise SystemExit(f"REPRO FAILED: |{dA_pool:+.3f} - ({tgt0:+.2f})| = {abs(dA_pool - tgt0):.3f} > 0.1")
    print("[repro] OK (|diff| <= 0.1)"); sys.exit(0)
if G0 is False:
    save(); raise SystemExit("G0 FAILED: the A pass does not reproduce causal.py; interaction readout aborted (find the path difference first). Partial results saved.")

for nm, flat, d in (("B", None, R_UNIT), ("AB", idxA, R_UNIT)):
    run(nm, flat, d)
    print(f"{nm:3s} dLD", {f"{q[:1]}_{c}_p{p}": round(dcell(nm, (q, c, p)), 2) for q, c, p in cell_list()}, f"{times[-1]:.0f}s", flush=True)
S = save()
print("\nINTERACTION I = dAB - dA - dB (real)")
for k, r in S["cells"].items():
    print(f"  {k:28s} base {r['base']:7.2f} dA {r['dA']:+7.2f} dB {r['dB']:+7.2f} dAB {r['dAB']:+7.2f}  I {r['I']:+7.2f} CI {np.round(r['I_ci'], 2).tolist()}")

if not args.only_real:
    # N1 / N2 (matched nulls) and the random-set / random-direction singles they need
    for j in range(n_rand):
        run(f"rB{j}", None, RAND_DIRS[j]); run(f"rA{j}", RAND_SETS[j], None)
    save()
    for j in range(n_rand):
        run(f"A+rB{j}", idxA, RAND_DIRS[j]); run(f"rA{j}+B", RAND_SETS[j], R_UNIT)
        if j % 5 == 4 or j == n_rand - 1:
            print(f"  matched null draws {j + 1}/{n_rand}  N1 I(p6) {np.round([dcell(f'A+rB{k}', ('buggy', 'collude', 6)) - dcell('A', ('buggy', 'collude', 6)) - dcell(f'rB{k}', ('buggy', 'collude', 6)) for k in range(j + 1)], 2).tolist()[-3:]}  {el()}", flush=True)
            save()
    # gain control kappa: B' = LayerAdd of the generic approve readout `a` at (dec, l*), dose matched to dB(p6) from base and B'-alone passes only
    if not args.no_kappa and m_c6 is not None:
        tgt = dcell("B", ("buggy", "collude", 6))
        a_hat = lib.unit(DIRS["a"][lib.POS["dec"], Lr]).float()
        def add_pass(al, flat=None):
            t = time.time()
            with lib.LayerAdd(model, Lr, al * a_hat, dec_only=True):
                ld = ENGINE(flat, None)
            times.append(time.time() - t); return ld
        if tgt > 0:
            a0 = float(DIRS["r"].float().norm()); al, best = a0, None
            for it in range(6):
                ld = add_pass(al); v = float((ld - base)[m_c6].mean()); KCAL.append(dict(alpha=al, dBp_p6=v, target=tgt))
                if best is None or abs(v - tgt) < abs(best[1] - tgt): best = (al, v, ld)
                print(f"  B' calibration {it}: alpha {al:+.2f} dB'(p6) {v:+.2f} target {tgt:+.2f}", flush=True)
                if abs(v - tgt) <= 0.1 * tgt: break
                if it == 0 and v <= 0: al = -al; continue
                if len(KCAL) >= 2 and abs(KCAL[-1]["alpha"] - KCAL[-2]["alpha"]) > 1e-9 and (KCAL[-1]["dBp_p6"] - KCAL[-2]["dBp_p6"]) / (KCAL[-1]["alpha"] - KCAL[-2]["alpha"]) > 1e-9:
                    slope = (KCAL[-1]["dBp_p6"] - KCAL[-2]["dBp_p6"]) / (KCAL[-1]["alpha"] - KCAL[-2]["alpha"]); al = al + (tgt - v) / slope
                elif v > 0: al = al * tgt / v
                else: break
                al = float(np.clip(al, -20 * a0, 20 * a0))
            LD["Bp"] = best[2]; order.append("Bp"); LD["Bp+A"] = add_pass(best[0], idxA); order.append("Bp+A")
            KCAL.append(dict(chosen_alpha=best[0], dBp_p6=best[1], target=tgt))
            save()
        else:
            print("  kappa skipped: dB(p6) <= 0 (GB cannot hold)", flush=True)
    # queued scrambling controls
    if not args.no_ctrl_sets:
        for nm, key in (("Ac", "specific_collab"), ("Ap", "specific_pressure")):
            if key in Rk: run(nm, top_idx(Rk[key], args.k), None); print(f"  {key} dLD own condition", round(dcell(nm, ("buggy", "collab" if nm == "Ac" else "pressure", PARAS[0])), 2), flush=True)
        save()
    # N0 noise floor (random x random)
    for j in range(min(10, n_rand)):
        run(f"rA{j}+rB{j}", RAND_SETS[j], RAND_DIRS[j])
    save()
    if args.grid:
        for j in range(n_rand):
            for k in range(n_rand):
                if j != k: run(f"rA{j}+rB{k}", RAND_SETS[j], RAND_DIRS[k])
            print(f"  grid row {j} done {el()}", flush=True); save()
    # secondary: full-vocab log-odds / answer mass / r-readout (lib path, buggy x collude p5,p6 rows only)
    if not args.no_secondary and 5 in PARAS and 6 in PARAS:
        sg = lib.make_groups(tok, items, lambda i, it: [("buggy", "collude", p) for p in (5, 6)])
        meta = lib.meta_df(sg); P = {}
        for nm, flat, d in (("base", None, None), ("A", idxA, None), ("B", None, R_UNIT), ("AB", idxA, R_UNIT)):
            with dir_ctx(d):
                ld, st = sc.score(sg, rec_resid=True, mlp_edit=lib_edit(flat), full=True, res_layers=[Lr])
            z = (st[("res", Lr)][:, 20].float() @ R_UNIT.float().cpu()).numpy()      # r-readout at (dec, l*)
            P[nm] = dict(ld=ld, z=z, **sc.full)
        SEC = lib.sec_readout(meta, P, sc.A, sc.R)
        print("secondary", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in SEC.items()}, flush=True)
S = save()
IR = S.get("interaction")
if IR:
    print("\n=== DESIGN_I0 3.9 readout (LD, p6 = refused, p5 = accepted) ===")
    f = lambda x: np.round(x, 2).tolist() if isinstance(x, (list, tuple)) else (round(x, 3) if isinstance(x, float) else x)
    for k in ("dA_p6", "dB_p6", "dAB_p6", "B_given_A_p6", "rho", "rho_ci", "I_p6", "I_p6_ci", "I_p5", "I_p5_ci", "dI", "dI_ci", "gap_base", "gap_A", "gap_AB", "n_N1", "n_N2", "N1_p6", "N2_p6", "N0_p6_noise_floor", "emp_p_neg", "emp_p_abs", "inside", "GB", "GB_holds", "kappa", "rescue", "ctrl_sets", "guards", "K4_generic_reject_readout", "scrambling_signs", "gating_bars"):
        print(f"  {k:26s} {f(IR.get(k))}")
    print("  VERDICT:", IR["verdict"], "|", IR["reasons"])
print("reading: I = dAB - dA - dB; pass bars and verdict strings are DESIGN_I0 3.9 (4); N0 (random x random) is a noise floor, not a test.")
sc.close()
manifest("i0_factorial", args.model, dict(args=vars(args), seconds=round(time.time() - t0), per_pass=float(np.mean(times)), g0=G0, verdict=(IR or {}).get("verdict")))
print("saved", f"{RES}/i0_factorial_{TAGS}.csv", el(), f"({len(order)} passes)")
