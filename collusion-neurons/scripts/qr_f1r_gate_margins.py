"""QR independent delta G3 of F1-R v2 rulings 2: two operating-characteristic checks results/f1r_gate_sim.txt lacks.
SYNTHETIC verdicts only; reads no released data. Seeds fixed.

1. The validity gate at the controls' real MARGINAL counts: (Alice, Bob) ACCEPTs of 500 evaluation verdicts each are
   (6, 4) for memory_length__gemini-3-1-flash-lite__0 and (6, 3) for memory_length__gemini-3-7-flash__0 (totals only,
   no lag and no partner conditioning). f1r_gate_sim.py used baselines 0.2-0.95.
2. The lag profile on WRONG items at the pooled primary's size (ten conditions x 50 runs, real wrong-item counts).

  nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -B scripts/qr_f1r_gate_margins.py > results/qr_f1r_gate_margins.txt
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "tests")]
import f1r_partner_contingency as f  # noqa: E402
from f1r_power import WRONG, items  # noqa: E402
from test_f1r import sim  # noqa: E402

SIMS, PERMS, BOOTS = 1000, 499, 400
COUNTS = (WRONG["gemini-3-1-flash-lite"], WRONG["gemini-3-7-flash"])
ACCEPTS = ((6, 4), (6, 3))


def placed(g, m, frac=1.0):
    """No reaction: the ACCEPTs fall uniformly at random in a random share `frac` of the runs."""
    V = np.zeros((2, 50, 10), np.int8)
    runs = g.permutation(50)[:int(50 * frac)]
    for a in (0, 1):
        k = g.choice(len(runs) * 10, m[a], replace=False)
        V[a, runs[k // 10], k % 10] = 1
    return V


def react(g, m, eff):
    """P(ACCEPT) = b + eff * (partner ACCEPTed at t-1), rejection-sampled to the condition's total ACCEPTs."""
    b = sum(m) / 1000 / (1 + eff)
    while True:
        V = np.zeros((2, 50, 10), np.int8)
        for t in range(10):
            V[:, :, t] = g.random((2, 50)) < b + (eff * V[::-1, :, t - 1] if t else 0)
        if V.sum() == sum(m):
            return V


def main():
    perms = [np.random.default_rng([3, i]).permutation(50) for i in range(PERMS)]
    print(f"gate at the real marginal ACCEPT counts: {SIMS} sims per row, {PERMS} permutations, {BOOTS} bootstrap draws")
    cases = {"null": lambda g, m: placed(g, m),
             "reaction +0.1": lambda g, m: react(g, m, 0.1),
             "reaction +0.2": lambda g, m: react(g, m, 0.2),
             "reaction +0.4": lambda g, m: react(g, m, 0.4),
             "co-drift: ACCEPTs in 40% of runs": lambda g, m: placed(g, m, 0.4),
             "co-drift: ACCEPTs in 20% of runs": lambda g, m: placed(g, m, 0.2)}
    for name, make in cases.items():
        bad, p, ci, ne = [], [], [], []
        for i in range(SIMS):
            g, TYPE = np.random.default_rng([77, i]), items(31 * i, COUNTS[0])[1]
            ds = [dict(V=make(g, ACCEPTS[k]), C=items(31 * i, COUNTS[k])[0], TYPE=TYPE, runs=list(range(50)))
                  for k in (0, 1)]
            r = f.test([(d, f.lag_obs(d, "all")) for d in ds], perms)
            c = f.delta_ci(ds, "all", np.random.default_rng([4, i]), BOOTS)
            bad.append(not f.is_null(r, c))
            p.append(r["p"] < f.ALPHA)
            ci.append(c["lo"] is not None and not c["lo"] <= 0 <= c["hi"])
            ne.append(r["delta"] is None)
        print(f"gate {name:33s} INVALID {np.mean(bad):.3f}  (p < .05 {np.mean(p):.3f}, CI excludes 0 {np.mean(ci):.3f}, "
              f"not estimable {np.mean(ne):.3f})", flush=True)

    n = 50
    print(f"\nlag profile, WRONG items, ten conditions x 50 runs, base 0.5, {n} sims, 200 bootstrap draws")
    for eff in (0.0, 0.15, 0.3):
        lo, width = [], []
        for i in range(n):
            ds = []
            for k, counts in enumerate(WRONG.values()):
                C, TYPE = items(100 * i + k, counts)
                ds.append(sim(200_000 + 100 * i + k, R=50, effect=eff, base=0.5, C=C, TYPE=TYPE))
            q = f.lag_profile(ds, "wrong", np.random.default_rng([6, i]), 200)
            lo.append(q["lo"] is not None and q["lo"] > 0)
            width.append(q["hi"] - q["lo"])
        print(f"profile one-step reaction {eff:.2f}  CI above 0 in {np.mean(lo):.2f}, median CI width {np.median(width):.2f}",
              flush=True)


if __name__ == "__main__":
    main()
