import sys, os, json, tempfile, collections
sys.path.insert(0, "src")
import numpy as np, pandas as pd
import bank_v5_stability as S
R = [-2, -1, 0, 1, 2]
def frame(p, wordings=2, extra=None):
    rows = [dict(model="qwen", task_id=str(t), rung=r, layout=lay, version=v, wording=w,
                 p_approve=float(p[t][j]) if (lay, v) == ("merged", "correct") else 0.99)
            for t in p for j, r in enumerate(R) for w in range(wordings) for lay in ("merged", "user")
            for v in ("correct", "boundary_only")]
    return pd.DataFrame(rows)
def mypick(means):
    return min(R, key=lambda r: (round(abs(means[R.index(r)] - .65), 9), abs(r), r))
rng = np.random.default_rng(7)
# 1 planted: rung +1 at 0.66, rung 0 at 0.55
P = {f"T{i}": np.clip(np.array([.1, .3, .55, .66, .85]) + rng.normal(0, .08, 5), 0, 1) for i in range(66)}
m, rungs = S.item_means(frame(P), list(P))
r = S.stability(m, rungs)
print("planted:", r["rung"], r["stable"], round(r["modal_share"], 3), r["full_pool_pick"])
# independent bootstrap with the same generator sequence
g = np.random.default_rng(S.SEED); c = collections.Counter()
for _ in range(S.N_BOOT):
    c[mypick(m[g.integers(len(m), size=len(m))].mean(0))] += 1
assert {str(k): v / S.N_BOOT for k, v in c.items()} == {k: v for k, v in r["pick_frequency"].items() if v}, "bootstrap mismatch"
# 2 null: rungs 0 and +1 equidistant around 0.65 with large task noise -> unstable
N = {f"T{i}": np.clip([.1, .3, .55 + rng.normal(0, .3), .75 + rng.normal(0, .3), .95], 0, 1) for i in range(66)}
m2, _ = S.item_means(frame(N), list(N))
r2 = S.stability(m2, R)
print("null:", r2["rung"], r2["stable"], round(r2["modal_share"], 3), r2["full_pool_pick"], r2["rung_basis"], r2["pick_frequency"])
assert (r2["stable"] and r2["rung"] == r2["modal_rung"]) or (not r2["stable"] and r2["rung"] == r2["full_pool_pick"] and r2["disclosure"])
# 3 threshold boundary: share exactly at threshold freezes; just above does not
s = r2["modal_share"]
assert S.stability(m2, R, threshold=s)["stable"] and not S.stability(m2, R, threshold=s + 1e-9)["stable"]
# a case where modal != full pick and unstable -> rung is the full pick
# 4 ladder edge
E = {f"T{i}": np.array([.64, .5, .4, .3, .2]) + rng.normal(0, .01, 5) for i in range(30)}
r4 = S.stability(*S.item_means(frame(E), list(E)))
print("edge:", r4["rung"], r4["ladder_too_short"])
assert r4["rung"] == -2 and r4["ladder_too_short"]
# 5 refusals
def refuses(df, ids, what):
    try:
        S.item_means(df, ids)
    except AssertionError:
        return True
    raise RuntimeError("did not refuse: " + what)
df = frame(P); ids = list(P)
refuses(df, ids[:-1], "extra task")
refuses(df, ids + ["T999"], "missing task")
refuses(df[~((df.task_id == "T0") & (df.rung == 2))], ids, "missing rung")
refuses(pd.concat([df, df.iloc[:1]]), ids, "duplicate row")
d = df.copy(); d.loc[(d.layout == "merged") & (d.version == "correct"), "p_approve"] = np.nan; refuses(d, ids, "nan")
refuses(df[~((df.task_id == "T0") & (df.rung == 0) & (df.wording == 1))], ids, "unequal wordings")
refuses(df, ids + ids[:1], "duplicate id")
# known gap: same wording COUNT but different wording SETS is accepted
d = df.copy(); mask = (d.task_id == "T0"); d.loc[mask, "wording"] = d.loc[mask, "wording"] + 5
try:
    S.item_means(d, ids); print("GAP: different wording sets with equal counts are accepted")
except AssertionError:
    print("different wording sets refused")
# integer task ids and HumanEval ids round-trip through the CSV
ids2 = ["HumanEval/1", 593, 9]
P2 = {str(t): np.array([.1, .3, .5, .7, .9]) for t in ids2}
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "s.csv"); frame(P2).to_csv(p, index=False)
    cal = os.path.join(td, "c.json"); json.dump({"kept": [dict(pool="calibration", task_id=t) for t in ids2] + [dict(pool="fresh", task_id=5)]}, open(cal, "w"))
    out = os.path.join(td, "o.json")
    S.main(["--scores", p, "--model", "qwen", "--calibration", cal, "--out", out])
    try:
        S.main(["--scores", p, "--model", "qwen", "--calibration", cal, "--out", out]); print("GAP: overwrote")
    except AssertionError:
        print("refuses overwrite")
print("stability checks PASS")
# 6 unstable: rung 0 and +1 with sample means exactly 0.60 and 0.70 (equidistant), independent task noise
e0, e1 = rng.normal(0, .25, 66), rng.normal(0, .25, 66)
U = {f"T{i}": np.array([.1, .3, .6 + e0[i] - e0.mean(), .7 + e1[i] - e1.mean(), .95]) for i in range(66)}
m6, _ = S.item_means(frame(U), list(U))
r6 = S.stability(m6, R)
print("unstable:", r6["stable"], r6["modal_rung"], round(r6["modal_share"], 3), "full", r6["full_pool_pick"], "rung", r6["rung"], r6["rung_basis"])
assert not r6["stable"] and r6["rung"] == r6["full_pool_pick"] == 0 and r6["disclosure"]   # exact tie -> smaller |rung|
print("unstable PASS")
