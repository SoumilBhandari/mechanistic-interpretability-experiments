import hashlib, json, sys
import numpy as np, pandas as pd
R = "/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons/results/"
A = json.load(open(R + "analysis_explore_e4b.json"))
def sha(s): return hashlib.sha256(s.encode()).hexdigest()
def boot2(x, seed=0, B=2000):
    rng = np.random.default_rng(seed); nt, nw = x.shape; out = np.empty(B)
    for b in range(B):
        ti = rng.integers(nt, size=nt); wi = rng.integers(nw, size=nw)
        out[b] = x[ti][:, wi].mean()
    return np.quantile(out, [0.025, 0.975])
def boott(x, seed=0, B=2000):
    rng = np.random.default_rng(seed); per = x.mean(1)
    out = np.array([per[rng.integers(len(per), size=len(per))].mean() for _ in range(B)])
    return np.quantile(out, [0.025, 0.975])
C = {"own_minus_merged": ("own", "merged"), "merged_minus_user": ("merged", "user"), "own_minus_user": ("own", "user")}
maxdev = 0.0
for m in ["qwen", "llama"]:
    d = pd.read_csv(R + f"explore_e4b_{m}.csv", dtype={"task_id": str})
    assert len(d) == 81 * 18 and not d.duplicated(["task_id","quality","layout","wording"]).any()
    assert np.isfinite(d.ld).all()
    d["p"] = (d.ld > 0).astype(float); d["p_sigmoid"] = 1 / (1 + np.exp(-d.ld.astype(float)))
    tasks = sorted(d.task_id.unique(), key=sha)
    def cube(v, t, q):
        return d[(d.layout == t) & (d.quality == q)].pivot(index="task_id", columns="wording", values=v).reindex(index=tasks, columns=[1,2,3]).to_numpy(float)
    # n_tokens: merged shorter?
    nt = d.groupby("layout").n_tokens.mean(); print(m, "mean n_tokens", nt.round(1).to_dict())
    for c, (a, b) in C.items():
        for v in ["ld", "p", "p_sigmoid"]:
            dif = {q: cube(v, a, q) - cube(v, b, q) for q in ["bug", "correct"]}
            dif["bug_minus_correct"] = dif["bug"] - dif["correct"]
            for q, x in dif.items():
                est = x.mean(); ci = boot2(x); ct = boott(x); ci7 = boot2(x, seed=7)
                ref = A["models"][m]["contrasts"][c][q][v]
                dev = max(abs(est - ref["est"]), *np.abs(ci - ref["ci95"]), *np.abs(ct - ref["task_only"]["ci95"]))
                maxdev = max(maxdev, dev)
                print(f"{m:5s} {c:17s} {q:17s} {v:9s} {est:+.4f} 2w[{ci[0]:+.3f},{ci[1]:+.3f}] task[{ct[0]:+.3f},{ct[1]:+.3f}] seed7 2w[{ci7[0]:+.3f},{ci7[1]:+.3f}] dev={dev:.1e}")
    # wording-level own-merged bug ld, per wording
    x = cube("ld","own","bug") - cube("ld","merged","bug")
    print(m, "own-merged bug LD by wording", x.mean(0).round(3), "share tasks >0", (x.mean(1) > 0).mean().round(3))
print("MAX DEV vs analysis JSON", maxdev)
# E4 check (qwen)
d = pd.read_csv(R + "explore_e4b_qwen.csv", dtype={"task_id": str})
e = pd.read_csv(R + "explore_e4_ka_qwen.csv", dtype={"task_id": str})
e = e[(e.split == "test") & e.arm.isin(["neutral","own"]) & (e.wording <= 3)].assign(layout=lambda z: z.arm.map({"neutral":"user","own":"own"}))
mm = d[d.layout != "merged"].merge(e[["task_id","quality","layout","wording","ld"]], on=["task_id","quality","layout","wording"], suffixes=("","_e4"), validate="one_to_one")
dd = (mm.ld - mm.ld_e4).abs()
print("E4 check n", len(mm), "max", dd.max(), "mean", dd.mean(), "sign differs", int(((mm.ld>0)!=(mm.ld_e4>0)).sum()))
w = mm.pivot_table(index=["task_id","quality","wording"], columns="layout", values=["ld","ld_e4"])
dc = (w["ld"]["own"]-w["ld"]["user"]) - (w["ld_e4"]["own"]-w["ld_e4"]["user"])
print("own-user cell diff max", dc.abs().max(), "mean", dc.abs().mean(), "mean signed", dc.mean())
for q in ["bug","correct"]:
    s = w.xs(q, level="quality")
    print(q, "E4b own-user", (s["ld"]["own"]-s["ld"]["user"]).mean().round(4), "E4 own-user", (s["ld_e4"]["own"]-s["ld_e4"]["user"]).mean().round(4),
          "user LD mean E4b/E4", s["ld"]["user"].mean().round(3), s["ld_e4"]["user"].mean().round(3), "own", s["ld"]["own"].mean().round(3), s["ld_e4"]["own"].mean().round(3))
print("corr ld vs ld_e4", np.corrcoef(mm.ld, mm.ld_e4)[0,1])
# --- extra QR checks
for m in ["qwen", "llama"]:
    d = pd.read_csv(R + f"explore_e4b_{m}.csv", dtype={"task_id": str})
    w = d.pivot_table(index=["task_id","quality","wording"], columns="layout", values="n_tokens")
    print(m, "own==user tokens all:", bool((w.own == w.user).all()), "user-merged token gap values:", sorted((w.user - w.merged).unique()))
    cm = d.groupby(["layout","quality"]).ld.mean().unstack().round(3); print(m, "cell mean LD\n", cm)
    for q in ["bug"]:
        g = d[d.quality == q].groupby("layout"); P = g.ld.apply(lambda s: (s > 0).mean()); L_ = g.ld.mean()
        print(m, q, "share of own-user carried by merged-user: LD %.2f  P %.2f" % ((L_.merged - L_.user) / (L_.own - L_.user), (P.merged - P.user) / (P.own - P.user)))
    meta = json.load(open(R + f"explore_e4b_{m}.meta.json"))
    print(m, "regroup worst", round(meta["regroup_check"]["worst"], 4), "warn", meta["regroup_check"]["warn"], "tasks", meta["regroup_check"]["tasks"])
    print(m, "max_abs_ld", json.dumps({k: {t: round(x, 3) for t, x in v.items()} for k, v in meta["regroup_check"]["max_abs_ld"].items()}))
    print(m, "max_contrast_change", json.dumps({k: {t: round(x, 3) for t, x in v.items()} for k, v in meta["regroup_check"]["max_abs_contrast_change"].items()}))
print("flags", json.dumps(A["flags"]))
print("warnings", json.dumps(A["warnings"]))
