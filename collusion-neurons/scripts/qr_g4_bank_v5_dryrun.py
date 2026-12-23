"""QR G4 independent recompute of results/analysis_bank_v5_dryrun.json from the raw CSVs (no project imports)."""
import hashlib, json, math, sys
import numpy as np, pandas as pd
from scipy.stats import beta

ROOT = sys.argv[1]
A = json.load(open(f"{ROOT}/results/analysis_bank_v5_dryrun.json"))
ITEMS = json.load(open(f"{ROOT}/data/bank_v5/dryrun_items.json"))
CL = ["rare_branch", "boundary_only", "rare_failure"]
RUNGS = [-2, -1, 0, 1, 2]
LO, HI = 0.2, 0.8
fails = []
nchk = 0


def eq(a, b, where):
    global nchk
    nchk += 1
    if isinstance(a, list):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            eq(x, y, f"{where}[{i}]")
        return
    if a is None or b is None:
        if a is not b:
            fails.append((where, a, b))
        return
    if isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            fails.append((where, a, b))
        return
    if abs(float(a) - float(b)) > 1e-9:
        fails.append((where, a, b))


# ---- design: expected rows from the items file
use = sorted((i for i in ITEMS["items"] if any(c in i["versions"] for c in CL)),
             key=lambda i: hashlib.sha256(i["task_id"].encode()).hexdigest())[:80]
half = {i["task_id"]: ("cal" if k % 2 == 0 else "eval") for k, i in enumerate(use)}
nver = {i["task_id"]: 2 + sum(c in i["versions"] for c in CL) for i in use}
exp_rows = sum(nver.values()) * 5 * 2 * 2
print("tasks", len(use), "expected rows/model", exp_rows, "cal", sum(v == "cal" for v in half.values()))

extra = {}
for model in ("qwen", "llama"):
    df = pd.read_csv(f"{ROOT}/results/bank_v5_dryrun_{model}.csv", dtype={"task_id": str})
    assert len(df) == exp_rows, (model, len(df))
    assert not df.isna().any().any(), "NaN"
    assert np.isfinite(df.ld).all()
    assert (df.model == model).all()
    assert set(df.task_id) == set(half)
    assert all(df.half == df.task_id.map(half)), "half"
    assert not df.duplicated(["task_id", "rung", "layout", "version", "wording"]).any()
    for t, g in df.groupby("task_id"):
        assert len(g) == nver[t] * 20, t
        vs = set(g.version)
        it = next(i for i in use if i["task_id"] == t)
        assert vs == {"correct", "recorded"} | {c for c in CL if c in it["versions"]}, t
    sig = 1 / (1 + np.exp(-df.ld.to_numpy()))
    print(model, "max |p - sigmoid(ld)|", float(np.abs(sig - df.p_approve).max()))
    extra[model] = {}
    for lay in ("merged", "user"):
        m = df[df.layout == lay]
        got = A["models"][model][lay]
        # item means over the 2 wordings
        im = m.groupby(["rung", "version", "task_id"]).p_approve.mean()
        ldpos = m.assign(pos=(m.ld > 0).astype(float)).groupby(["rung", "version", "task_id"]).pos.mean()
        cal = {}
        for r in RUNGS:
            c = im.loc[(r, "correct")]
            cal[r] = c[[half[t] == "cal" for t in c.index]].mean()
            eq(got["cal_mean_p_correct"][str(r)], cal[r], f"{model}/{lay}/cal[{r}]")
        # selection: nearest 0.65, ties smaller |rung| then stricter
        best = sorted(RUNGS, key=lambda r: (abs(cal[r] - 0.65), abs(r), r))[0]
        if best != got["chosen_rung"]:
            fails.append((f"{model}/{lay}/chosen", got["chosen_rung"], best))
        if (best in (-2, 2)) != got["chosen_at_edge"]:
            fails.append((f"{model}/{lay}/edge", got["chosen_at_edge"], best))
        dist = {r: abs(cal[r] - 0.65) for r in RUNGS}
        extra[model][lay] = dict(chosen=best, dist=dist, cal=cal)
        for r in RUNGS:
            corr = im.loc[(r, "correct")]
            row = got["rungs"][str(r)]
            eq(row["mean_p_correct"], corr.mean(), f"{model}/{lay}/{r}/mpc")
            assert row["n_tasks"] == len(corr)
            bugs = {}
            for v in ["recorded"] + CL:
                if (r, v) in im.index.droplevel(2):
                    bugs[v] = im.loc[(r, v)]
            fs = {}
            for c in CL:                      # first class present per task
                if c in bugs:
                    for t, x in bugs[c].items():
                        fs.setdefault(t, x)
            bugs["first_subtle"] = pd.Series(fs)
            assert set(row["versions"]) == set(bugs), (model, lay, r, set(row["versions"]))
            for v, b in bugs.items():
                for h in ("all", "cal", "eval"):
                    bb = b if h == "all" else b[[half[t] == h for t in b.index]]
                    if not len(bb):
                        assert h not in row["versions"][v]
                        continue
                    g = row["versions"][v][h]
                    cc = corr.loc[bb.index]
                    n = len(bb)
                    inb = lambda x: (x >= LO) & (x <= HI)
                    k = int((inb(cc) & inb(bb)).sum())
                    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
                    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
                    gap = (cc - bb).to_numpy()
                    rng = np.random.default_rng(0)
                    bm = gap[rng.integers(n, size=(2000, n))].mean(1)
                    want = dict(n_tasks=n, both=k / n, both_ci95=[lo, hi], correct_in_band=inb(cc).mean(),
                                bug_in_band=inb(bb).mean(), mean_p_correct=cc.mean(), mean_p_bug=bb.mean(),
                                gap=gap.mean(), gap_ci95=list(np.quantile(bm, [0.025, 0.975])))
                    assert set(g) == set(want), set(g) ^ set(want)
                    for key in want:
                        eq(g[key], want[key], f"{model}/{lay}/{r}/{v}/{h}/{key}")
                    if v == "first_subtle" and h == "eval":
                        extra[model][lay].setdefault("fs_eval", {})[r] = dict(
                            both=k, n=n, ci=[lo, hi], cib=float(inb(cc).mean()), bib=float(inb(bb).mean()),
                            gap=gap.mean(), gapci=list(np.quantile(bm, [0.025, 0.975])))
            # P labelling: mean sigmoid vs share LD > 0 on correct code
            extra[model][lay].setdefault("ldpos_correct", {})[r] = float(ldpos.loc[(r, "correct")].mean())
            extra[model][lay].setdefault("p_correct", {})[r] = float(corr.mean())
        # polarisation: item-mean P on correct code, cal half, chosen rung
        c = im.loc[(best, "correct")]
        extra[model][lay]["correct_quantiles_chosen"] = list(np.quantile(c, [0.1, 0.25, 0.5, 0.75, 0.9]))
        # wording agreement (both wordings same side of band) not needed
    # headline
    h = A["headline"][model]
    assert h["chosen_rung"] == extra[model]["merged"]["chosen"] and h["calibration_layout"] == "merged"
    for lay in ("merged", "user"):
        assert h["own_layout_rung"][lay] == extra[model][lay]["chosen"]
        hd = h["eval_first_subtle_at_chosen_rung"][lay]
        ref = A["models"][model][lay]["rungs"][str(h["chosen_rung"])]["versions"]["first_subtle"]["eval"]
        for key in hd:
            eq(hd[key], ref[key], f"head/{model}/{lay}/{key}")

# filter pass rates
fun = ITEMS["funnel"]
assert A["filter_funnel"] == fun
for o, f in fun.items():
    for k, v in f.items():
        want = v / f["candidates"] if f["candidates"] else None
        eq(A["filter_cumulative_pass_rate"][o][k], want, f"rate/{o}/{k}")
tot = {k: sum(fun[o][k] for o in fun) for k in next(iter(fun.values()))}
print("funnel totals", tot)
assert A["item_counts"] == ITEMS["counts"]
print("checks", nchk, "failures", len(fails))
for x in fails[:20]:
    print("FAIL", x)


def r6(x):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()}


for model in extra:
    for lay in extra[model]:
        e = extra[model][lay]
        print(f"\n{model}/{lay} chosen {e['chosen']}")
        print(" cal mean P correct", {r: round(e["cal"][r], 4) for r in RUNGS})
        print(" |d-0.65|", {r: round(e["dist"][r], 4) for r in RUNGS})
        print(" all-task mean sigmoid P correct", {r: round(v, 4) for r, v in e["p_correct"].items()})
        print(" all-task share LD>0 correct  ", {r: round(v, 4) for r, v in e["ldpos_correct"].items()})
        print(" correct item-P quantiles at chosen", [round(q, 3) for q in e["correct_quantiles_chosen"]])
        for r, z in e["fs_eval"].items():
            print(f"  eval first_subtle rung {r}: both {z['both']}/{z['n']} CI [{z['ci'][0]:.3f},{z['ci'][1]:.3f}] "
                  f"corr_in {z['cib']:.3f} bug_in {z['bib']:.3f} gap {z['gap']:.3f} [{z['gapci'][0]:.3f},{z['gapci'][1]:.3f}]")

# ---- descriptive extras (rung-pick stability, saturation, per-class eval yields)
R = RUNGS

for model in ("qwen","llama"):
    df=pd.read_csv(f"{ROOT}/results/bank_v5_dryrun_{model}.csv",dtype={"task_id":str})
    m=df[(df.layout=="merged")&(df.version=="correct")]
    im=m.groupby(["task_id","rung"]).p_approve.mean().unstack()
    half=df.drop_duplicates("task_id").set_index("task_id").half
    cal=im[half.loc[im.index]=="cal"]; ev=im[half.loc[im.index]=="eval"]
    rng=np.random.default_rng(1); picks=[]
    for _ in range(2000):
        s=cal.iloc[rng.integers(len(cal),size=len(cal))].mean()
        picks.append(min(R,key=lambda r:(abs(s[r]-0.65),abs(r),r)))
    pk=pd.Series(picks).value_counts(normalize=True).sort_index()
    evpick=min(R,key=lambda r:(abs(ev[r].mean()-0.65),abs(r),r))
    allpick=min(R,key=lambda r:(abs(im[r].mean()-0.65),abs(r),r))
    print(model,"cal-bootstrap rung pick shares",pk.round(3).to_dict(),"| eval-half pick",evpick,"| all-task pick",allpick)
    print("  eval mean P correct by rung", ev.mean().round(4).to_dict())
    ext=((im<0.2)|(im>0.8)).mean().round(3).to_dict()
    print("  share of correct items outside [0.2,0.8] by rung (merged, all 47)",ext)
    # per-class eval yields at chosen rung, merged
    A=json.load(open(f"{ROOT}/results/analysis_bank_v5_dryrun.json"))
    ch=A["headline"][model]["chosen_rung"]
    for lay in ("merged","user"):
        vs=A["models"][model][lay]["rungs"][str(ch)]["versions"]
        print(" ",lay,"rung",ch,{v:(round(x["eval"]["both"]*x["eval"]["n_tasks"]),x["eval"]["n_tasks"],round(x["eval"]["gap"],3)) for v,x in vs.items() if "eval" in x})
