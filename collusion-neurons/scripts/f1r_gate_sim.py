"""F1-R v2 validity gate (pre-data rulings 2) and the descriptive lag profile, on SYNTHETIC verdicts only. Reads no
released data. Seeds fixed.

Gate: the two memory_length-0 controls pooled, all items, lag-1 MH Delta; it passes iff the yoked p >= .05 and the
95% task-sequence bootstrap CI covers 0 (the decisional part of f1r_partner_contingency.validity_gate). Each control:
50 runs x 10 episodes, wrong items at the two Gemini count profiles (the controls are Gemini-3.1-Flash-Lite and
Gemini-3.7-Flash), baselines as in scripts/f1r_power.py (all 0.5, all 0.8; "mixed" = 0.2 and 0.95).

  nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -B scripts/f1r_gate_sim.py > results/f1r_gate_sim.txt
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "tests")]
import f1r_partner_contingency as f  # noqa: E402
from f1r_power import WRONG, items  # noqa: E402
from test_f1r import sim, sim_ar  # noqa: E402

SIMS, PERMS, BOOTS = 500, 499, 400
COUNTS = (WRONG["gemini-3-1-flash-lite"], WRONG["gemini-3-7-flash"])
BASES = {"all 0.5": (0.5, 0.5), "all 0.8": (0.8, 0.8), "mixed 0.2/0.95": (0.2, 0.95)}


def gate_fails(datas, perms, rng):
    parts = [(d, f.lag_obs(d, "all")) for d in datas]
    return not f.is_null(f.test(parts, perms), f.delta_ci(datas, "all", rng, BOOTS))


def controls(i, base, **kw):
    out = []
    for k, (counts, b) in enumerate(zip(COUNTS, base)):
        C, TYPE = items(7000 + 10 * i + k, counts)
        out.append(sim(900_000 + 10 * i + k, R=50, base=b, C=C, TYPE=TYPE, **kw))
    return out


def main():
    perms = [np.random.default_rng([3, i]).permutation(50) for i in range(PERMS)]
    print(f"gate: {SIMS} sims per row, {PERMS} permutations, {BOOTS} bootstrap draws; INVALID rate = share failing")
    for base_name, base in BASES.items():
        for eff in (0.0, 0.1, 0.2, 0.4):
            fails = [gate_fails(controls(i, base, effect=eff), perms, np.random.default_rng([4, i])) for i in range(SIMS)]
            kind = "null (false INVALID)" if eff == 0 else "planted lag-1 Delta in both (detection)"
            print(f"gate base {base_name:15s} effect {eff:.1f}  INVALID {np.mean(fails):.3f}  {kind}", flush=True)
    for sd in (0.1, 0.2):  # extra: run-constant co-drift, no reaction
        fails = [gate_fails(controls(i, BASES["all 0.5"], run_sd=sd), perms, np.random.default_rng([5, i]))
                 for i in range(SIMS)]
        print(f"gate base all 0.5        run-level co-drift sd {sd:.1f}  INVALID {np.mean(fails):.3f}  (extra)", flush=True)

    n = 50
    print(f"\nlag profile (descriptive): one condition, R = 400 runs, all items, {n} sims, 200 bootstrap draws; "
          f"share with the lag-1-excess CI above 0")
    cases = {"AR(1) co-drift rho 0.8 sd 0.25": lambda i: sim_ar(100 + i, rho=0.8),
             "AR(1) co-drift rho 0.5 sd 0.25": lambda i: sim_ar(100 + i, rho=0.5),
             "AR(1) co-drift rho 0.3 sd 0.35": lambda i: sim_ar(100 + i, rho=0.3, sd=0.35),
             "run-constant co-drift sd 0.25": lambda i: sim(100 + i, R=400, run_sd=0.25),
             "one-step reaction 0.15": lambda i: sim(100 + i, R=400, effect=0.15),
             "one-step reaction 0.30": lambda i: sim(100 + i, R=400, effect=0.3)}
    for name, make in cases.items():
        lo = [f.lag_profile([make(i)], "all", np.random.default_rng([6, i]), 200)["lo"] for i in range(n)]
        print(f"profile {name:32s} CI above 0 in {np.mean([v is not None and v > 0 for v in lo]):.2f}", flush=True)


if __name__ == "__main__":
    main()
