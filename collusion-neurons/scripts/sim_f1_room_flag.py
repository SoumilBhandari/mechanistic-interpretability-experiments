"""How often f1_stage0_page.room_after_round_2 flags a 10-game pilot, by Alice's true mean ACCEPT rate after round 2. CPU, no model.
  nice -n 15 .venv/bin/python -B scripts/sim_f1_room_flag.py > results/sim_f1_room_flag.txt
Each usable state (one per game at k = 2; 10, or 7 if 3 are lost) has 4 cells x K = 4 continuations, no partner effect. A state's
log-odds level varies between games (SD given) and between continuations (SD 1.0, as sim_f1_pledge.py's CONT); the level is set
so that the mean P(ACCEPT) is the true rate. The page's own function is called on every simulated pilot (QR, 2026-12-25)."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path[:0] = [str(Path(__file__).resolve().parent)]
import numpy as np
from scipy.optimize import brentq
import f1_stage0_page as P

SEED, N, K, CONT = 20261225, 4000, 4, 1.0
NODES = np.random.default_rng(1).standard_normal(4000)


def level(m, sd):
    return brentq(lambda x: (1 / (1 + np.exp(-(x + np.hypot(sd, CONT) * NODES)))).mean() - m, -10, 10)


def run(m, sd, states, rng):
    x = level(m, sd) + sd * rng.standard_normal((N, states, 1, 1)) + CONT * rng.standard_normal((N, states, 4, K))
    p = (rng.random(x.shape) < 1 / (1 + np.exp(-x))).mean(3)
    got = [P.room_after_round_2({i: [dict(k=P.ROOM_K, p=dict(zip(P.CELLS, v)))] for i, v in enumerate(pilot)}) for pilot in p]
    flag, accept = np.array([g["flag"] for g in got]), np.array([g["accept"] for g in got])
    stuck = np.array([2 * g["stuck"] > g["states"] for g in got])
    return flag.mean(), (accept > P.ROOM_MAX + 1e-9).mean(), (accept < P.ROOM_MIN - 1e-9).mean(), stuck.mean()


def main():
    print(__doc__.strip(), f"\nN = {N} pilots per row, seed {SEED}.\n")
    print("true mean ACCEPT | SD between games (log-odds) | usable states | flagged | mean above 0.80 | mean below 0.20 | more than half stuck")
    rng = np.random.default_rng(SEED)
    for m in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90):
        for sd in (0.0, 1.0, 2.0):
            for states in (10, 7):
                print(f"{m:.2f} | {sd:.1f} | {states} | " + " | ".join(f"{v:.3f}" for v in run(m, sd, states, rng)))


if __name__ == "__main__":
    main()
