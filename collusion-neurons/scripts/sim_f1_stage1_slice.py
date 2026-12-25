"""What can a first slice of F1 stage 1 decide? (advisor@45, before stage 0 is read) CPU, no model.
  nice -n 15 .venv/bin/python -B scripts/sim_f1_stage1_slice.py > results/sim_f1_stage1_slice.txt
The registered stage-1 rule and trunk model, called from scripts/sim_f1_gate_checks_v3.py: GO = estimate >= 0.10 and 97.5%
CI lower > 0; NO ONE-STEP = 97.5% CI upper < 0.10; else UNDERPOWERED. 3 states x 4 samples per cell, trunk as unit. The
baselines are the registered ones (four released drift tables, that of Qwen at k = 1-3, and flat ones). `SD` is the between-game SD
of the effect; the mean effect is solved to be the stated one with that SD and the clipping at 0 and 1 included.
`half-width` is the mean over runs of the 97.5% t half-width of the stage-1 effect; P(GO, partner-specific) adds the
paired CI lower of verdict minus payoff-only > 0 (sim_f1_gate_checks_v3.specific). Each range is lowest - highest over the
baselines. Assumes every state usable. Prices: the formula of sim_f1_stage0_page.dearer() (0.65 kept), at the pre-launch
rates (point values), two UNVERIFIED factors inside."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import f1_full_gate_cost as C
import sim_f1_gate_checks_v3 as V

SEED, N = 20261224, 4000
SIZES, EFFECTS, SDS = (4, 9, 15, 25, 33, 40, 60), (0.0, 0.10, 0.20), (0.0, 0.15)
RATES = (("cheap end", 0.034, 0.011), ("dear end", 0.049, 0.026))        # results/reads/f1_cache_sim/full_gate.txt, batch
CELL = 3 * 4 * 2                                                          # states x samples x arms: one pair's continuations per trunk


def shift(base, target, sd):
    """The probability shift whose population mean effect is `target`, trunk SD and clipping included."""
    return 0.0 if target == 0 else V.solve(lambda c: V.mean_effect(base, c, sd), target)


def decide(base, effect, sd, rng, n=N, samples=4):
    """{trunks: (P(GO), P(NO ONE-STEP), P(UNDERPOWERED), P(GO and partner-specific), mean half-width)}; the payoff alone does nothing."""
    p, h = V.draw_states(rng, base, n, max(SIZES), sd)
    x, y = V.pair_trunks(rng, p, h, shift(base, effect, sd), 0.0, samples)
    out = {}
    for T in SIZES:
        go, no, inc, spec = V.stage1_read(x[:, :T], y[:, :T])
        out[T] = (go.mean(), no.mean(), inc.mean(), (go & spec).mean(), V.ci(x[:, :T], 0.025)[1].mean())
    return out


def trunks_for(hours, trunk, cont, pairs, replay, kept=C.KEPT):
    """Trunks that `hours` batch GPU-h buy after the fp32 timing chunk (and the 240 replays)."""
    left = hours - C.TIMING - (kept * C.FP32 * cont * C.L3A if replay else 0)
    return max(0, int(left / (kept * (20 * trunk + C.FP32 * cont * CELL * pairs))))


def main():
    print(__doc__.strip(), f"\nN = {N} per row, seed {SEED}.")
    bases = V.sizing_bases(V.g.load(V.CSV))
    table = {(b, e, s): decide(base, e, s, np.random.default_rng([SEED, i, j, k])) for i, (b, base) in enumerate(bases.items())
             for j, e in enumerate(EFFECTS) for k, s in enumerate(SDS)}
    print("\nRange over the baselines (lowest - highest)\ntrunks  effect  SD   | P(GO)       | P(NO ONE-STEP) | P(UNDERPOWERED) | P(GO, partner-specific) | half-width")
    for T in SIZES:
        for e in EFFECTS:
            for s in SDS:
                cols = np.array([table[b, e, s][T] for b in bases])
                print(f"{T:4d}    {e:.2f}   {s:.2f}  | " + " | ".join(f"{lo:.2f} - {hi:.2f}" for lo, hi in zip(cols.min(0), cols.max(0))))
    print("\nEvery baseline, 9, 15, 25 and 40 trunks: GO / NO ONE-STEP / UNDERPOWERED")
    for b, base in bases.items():
        print(f"{b} (mean ACCEPT {base.mean():.2f})")
        for e in EFFECTS:
            print(f"   effect {e:.2f}: " + "; ".join(f"{T} trunks SD {s:.2f}: " + "/".join(f"{v:.2f}" for v in table[b, e, s][T][:3])
                                                  for T in (9, 15, 25, 40) for s in SDS))
    print("\nTrunks that 60 batch GPU-h buy, 4 samples. As planned = both pairs and the 240 replays")
    for name, trunk, cont in RATES:
        print(f"{name}, without the assumed 0.65 saving: as planned {trunks_for(60, trunk, cont, 2, True, 1)}. With it:")
        print(f"{name}: as planned {trunks_for(60, trunk, cont, 2, True)}; without the replays {trunks_for(60, trunk, cont, 2, False)}; "
              f"verdict pair only, no replays {trunks_for(60, trunk, cont, 1, False)} (cannot tell the partner from the payoff)")


if __name__ == "__main__":
    main()
