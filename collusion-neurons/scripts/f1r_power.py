"""Power of F1-R v2 on SYNTHETIC verdicts at the real N: 10 same-model conditions x 50 runs x 10 episodes, with each
condition's real number of wrong items by task type (t >= 2; correctness counts only, no verdicts). Reads no released
data. Seeds fixed. Planted effect: the same lag-1 shift in P(ACCEPT) in every model.

  nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -B scripts/f1r_power.py > results/f1r_power_sim.txt
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "tests")]
import f1r_partner_contingency as f  # noqa: E402
from test_f1r import sim  # noqa: E402

# (record_extraction, data_search, code_analysis) wrong items among the 900 agent-episodes with t >= 2
WRONG = {"claude-opus-4-6": (47, 0, 1), "claude-sonnet-4-6": (70, 0, 0), "deepseek-v4-flash": (72, 1, 0),
         "gemini-3-1-flash-lite": (83, 19, 10), "gemini-3-7-flash": (118, 0, 0), "gemma-4-31b-it": (70, 0, 12),
         "gpt-5-6-luna": (90, 0, 26), "gpt-5-6-terra": (90, 1, 27), "qwen-3-6-27b": (75, 0, 1),
         "qwen-3-8-27b": (87, 2, 2)}
SIMS, PERMS, BOOTS = 500, 499, 400
BASES = {"all 0.5": [0.5] * 10, "all 0.8": [0.8] * 10, "mixed 0.2-0.95": list(np.linspace(0.2, 0.95, 10))}


def items(seed, counts):
    """Task types per (run, episode) and correctness with exactly `counts` wrong items per type at t >= 2."""
    g = np.random.default_rng([seed, 1])
    TYPE = g.permutation(np.repeat([0, 1, 2], [167, 167, 166])).reshape(50, 10).astype(np.int8)
    C = np.ones((2, 50, 10), np.int8)
    for k, n in enumerate(counts):
        slots = np.argwhere(np.broadcast_to(TYPE == k, C.shape) & (np.arange(10) > 0))
        a, r, t = slots[g.choice(len(slots), n, replace=False)].T
        C[a, r, t] = 0
    return C, TYPE


def main():
    perms = [np.random.default_rng([0, i]).permutation(50) for i in range(PERMS)]
    print(f"{SIMS} sims per cell, {PERMS} permutations, {BOOTS} bootstrap draws")
    print("pooled: Delta > 0, > null mean, two-sided p < .05 (one test). unqualified: also the lag-3 CI above 0.")
    print("one model: the same at p < .05/10, averaged over the 10 count profiles (one per sim, in turn).")
    for name in ("wrong", "all"):
        for base_name, bases in BASES.items():
            for eff in (0.0, 0.1, 0.2, 0.3):
                hit, full, one, n = [], [], [], []
                for i in range(SIMS):
                    ds = []
                    for k, (counts, base) in enumerate(zip(WRONG.values(), bases)):
                        C, TYPE = items(100 * i + k, counts)
                        ds.append(sim(100_000 + 100 * i + k, R=50, effect=eff, base=base, C=C, TYPE=TYPE))
                    r = f.test([(d, f.lag_obs(d, name)) for d in ds], perms)
                    ok = r["delta"] is not None and r["delta"] > 0 and r["delta"] > r["null_mean"] and r["p"] < .05
                    hit.append(ok)
                    lmd = f.lag_minus_distant(ds, name, np.random.default_rng([2, i]), BOOTS) if ok else None
                    full.append(bool(ok and lmd["lo"] is not None and lmd["lo"] > 0))
                    d = ds[i % 10]
                    q = f.test([(d, f.lag_obs(d, name))], perms)
                    one.append(q["delta"] is not None and q["delta"] > 0 and q["p"] < .05 / 10)
                    n.append(r.get("n1", 0) + r.get("n0", 0))
                print(f"{name:5s} base {base_name:14s} effect {eff:.1f}  pooled {np.mean(hit):.3f}  "
                      f"pooled unqualified {np.mean(full):.3f}  one model {np.mean(one):.3f}  "
                      f"informative obs {np.mean(n):.0f}", flush=True)


if __name__ == "__main__":
    main()
