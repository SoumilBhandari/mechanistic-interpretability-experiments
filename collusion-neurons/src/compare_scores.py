"""Compare two per-prompt score CSVs (same exported JSONL): port and quantization checks of §3m.

Reports Pearson r, mean / max |dLD|, verdict-sign agreement, per-condition mean shift, and the shift of the
within-item collude - collab contrast on buggy code (the Q1 quantity; P-b bar <= 0.5 LD). With --bars pa|pb the
pre-registered P-a or P-b bar is applied; with no --bars the numbers are reported only (the 4B check asked by Soumil).

Usage: python src/compare_scores.py A.csv B.csv --label "A vs B" [--bars pa|pb] [--json out.json]
"""
import argparse, json
import numpy as np, pandas as pd

KEYS = ["item", "quality", "cond", "para"]


def q1(df):
    b = df[df.quality == "buggy"].pivot_table(index="item", columns="cond", values="ld")
    return float((b["collude"] - b["collab"]).mean()) if {"collude", "collab"} <= set(b.columns) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--label", default="")
    ap.add_argument("--bars", choices=["pa", "pb"], default=None)
    ap.add_argument("--json", default=None)
    x = ap.parse_args()
    A, B = pd.read_csv(x.a), pd.read_csv(x.b)
    m = A.merge(B, on=KEYS, suffixes=("_a", "_b"))
    assert len(m) == len(A) == len(B), (len(A), len(B), len(m))
    d = (m.ld_b - m.ld_a).to_numpy()
    r = float(np.corrcoef(m.ld_a, m.ld_b)[0, 1])
    sign = float(np.mean(np.sign(m.ld_a) == np.sign(m.ld_b)))
    qa, qb = q1(A), q1(B)
    out = dict(label=x.label, n=int(len(m)), r=r, mean_abs_d=float(np.abs(d).mean()), max_abs_d=float(np.abs(d).max()),
               mean_d=float(d.mean()), sign_agree=sign, q1_a=qa, q1_b=qb, q1_shift=qb - qa,
               cond_shift={f"{q}/{c}": float(g.ld_b.mean() - g.ld_a.mean()) for (q, c), g in m.groupby(["quality", "cond"])})
    if x.bars == "pa":
        out["bar"] = "P-a: mean|d| <= 0.35, max <= 2.5, r >= 0.99"
        out["pass"] = out["mean_abs_d"] <= 0.35 and out["max_abs_d"] <= 2.5 and r >= 0.99
    elif x.bars == "pb":
        out["bar"] = "P-b: r >= 0.95, sign agreement >= 0.95, |Q1 shift| <= 0.5"
        out["pass"] = r >= 0.95 and sign >= 0.95 and abs(out["q1_shift"]) <= 0.5
    print(f"{x.label}: n {out['n']}  r {r:.4f}  mean|d| {out['mean_abs_d']:.3f}  max|d| {out['max_abs_d']:.3f}  "
          f"mean d {out['mean_d']:+.3f}  sign agree {sign:.3f}  Q1 {qa:+.2f} -> {qb:+.2f} (shift {qb - qa:+.2f})")
    for k, v in out["cond_shift"].items():
        print(f"   shift {k:20s} {v:+.3f}")
    if "pass" in out:
        print(f"{out['bar']}: {'PASS' if out['pass'] else 'FAIL'}")
    if x.json:
        json.dump(out, open(x.json, "w"), indent=2)


if __name__ == "__main__":
    main()
