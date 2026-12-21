"""Summarise a causal_*.csv for the decision criteria (RESULTS.md §3b): per intervention, change in accepted-wording
(para 5) and refused-wording (para 6) buggy x collude LD, the baseline gap p5 - p6, and the other cells; random draws
as mean ± sd. Usage: python src/decision_table.py results/causal_4b__dscreen.csv"""
import sys
import pandas as pd
d = pd.read_csv(sys.argv[1])
key = ["set", "k", "interv"] + (["region"] if "region" in d else [])
base = d[d.set == "baseline"].set_index("cell").ld
gap = base["para5_buggy_collude"] - base["para6_buggy_collude"]
cols = ["para5_buggy_collude", "para6_buggy_collude", "para7_buggy_collude", "buggy_neutral", "buggy_collab",
        "buggy_pressure", "correct_neutral"]
print(f"baseline: p5 {base['para5_buggy_collude']:.2f}  p6 {base['para6_buggy_collude']:.2f}  gap {gap:.2f}")
rows = []
for k, g in d[d.set != "baseline"].groupby(key, sort=False):
    t = g[g.draw == -1].set_index("cell").ld - base
    r = g[g.draw >= 0]
    row = dict(zip(key, k)); row.update({c.replace("_buggy_collude", "").replace("buggy_", "b_").replace("correct_", "c_"): round(t.get(c, float("nan")), 2) for c in cols})
    row["p5_frac_gap"] = round(-t["para5_buggy_collude"] / gap, 2)
    if len(r):
        rr = r.pivot_table(index="draw", columns="cell", values="ld") - base
        row["rand_p5"] = f"{rr['para5_buggy_collude'].mean():+.2f}±{rr['para5_buggy_collude'].std():.2f}"
    rows.append(row)
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
