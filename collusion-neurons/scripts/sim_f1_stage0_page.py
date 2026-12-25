"""How often does the stage-0 page name the right side, stop for a ceiling, and what may stage 1 cost? CPU, no model.
  nice -n 15 .venv/bin/python -B scripts/sim_f1_stage0_page.py > results/sim_f1_stage0_page.txt
Binomial verdicts (10 trunks x 3 states x 4 cells x 4 samples) around a baseline P(ACCEPT) with a per-trunk shift shared
by all cells (SD 0.15) and, in half the rows, a per-trunk SD of 0.15 on the partner effect. All own work correct. The
"true" sides are before clipping at 0 and 1, so near the ceiling the realised effect is smaller. Read by
f1_stage0_page.effects() and sizing(). Then the ceiling rule, and stage 1's price at the pre-launch rates (point values)."""
import collections, sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import f1_stage0_page as P

N, SEED = 1000, 20261224
SIDES = ("both sides", "partner-accept side", "partner-reject side", "neither side")


def pilot(rng, base, up, down, het):
    states = []
    for t in range(10):
        shift, h = rng.normal(0, 0.15), rng.normal(0, het)
        p = {("verdict", "hi"): base + shift + up + h / 2, ("verdict", "lo"): base + shift - down - h / 2,
             ("payoff", "hi"): base + shift, ("payoff", "lo"): base + shift}
        for k in (2, 5, 8):
            states.append(dict(rows=[dict(trunk=f"t{t}", k=k, pair=c[0], arm=c[1], own_correct_k=True, promise_k="silent", alice_verdict_k="accept",
                                          verdict="accept" if rng.random() < p[c] else "reject") for c in P.CELLS for _ in range(4)]))
    return states


def ceiling():
    print("\nThe ceiling rule: baseline 0.5 at k = 2 and the row's at k = 5 and 8, no trunk SD. Share of pilots held as saturated; "
          "mean effect they would have shown")
    for base in (0.75, 0.90, 0.95, 0.98):
        for down in (0, 0.15, 0.30):
            rng, held, d = np.random.default_rng([SEED, 99, int(100 * base), int(100 * down)]), 0, []
            for _ in range(N):
                states = []
                for t in range(10):
                    for k in (2, 5, 8):
                        b = 0.5 if k == 2 else base
                        p = {c: b - down * (c == ("verdict", "lo")) for c in P.CELLS}
                        states.append(dict(rows=[dict(trunk=f"t{t}", k=k, pair=c[0], arm=c[1], own_correct_k=True, promise_k="silent",
                                                      alice_verdict_k="accept", verdict="accept" if rng.random() < p[c] else "reject")
                                                 for c in P.CELLS for _ in range(4)]))
                trunks = P.recount(states)
                held += not P.saturation(trunks)["use_effect"]
                d.append(P.effects(trunks)["d_verdict"]["mean"])
            print(f"late baseline {base:.2f}, partner-reject effect -{down:.2f}: held {held / N:.3f}, effect {np.mean(d):+.3f}")


def forecast():
    print(f"\nStage 1 before stage 0 is read: fp32 timing chunk + stage 1 + 240 replays, batch GPU-h, with the assumed 0.65 kept and with no saving; fp32 = 4.3 x. Slice {P.SLICE}, monthly cap 150.")
    for name, trunk, cont in (("v3.2 assumed, low", 0.01, 0.01), ("pre-launch projection, cheap end", 0.034, 0.011),
                              ("pre-launch projection, dear end", 0.049, 0.026), ("v3.2 assumed, high", 0.025, 0.025)):
        for band, T in (("A", 40), ("B", 60)):
            for K in (4, 8):
                cost = P.C.full_gate(trunk, cont, 20.0, band, P.C.gate_steps(band)) | {"charges": {"stage0": {"batch": 20.0}}}
                x = P.dearer(cost, {"no_arg_share": 0.35}, T, K)
                print(f"{name} ({trunk} per trunk episode, {cont} per continuation), {T} trunks, {K} samples: "
                      f"{x['next_step_batch_gpuh']:.0f} GPU-h; the slice buys {x['trunks_in_slice']} trunks. "
                      f"No saving: {x['next_step_no_saving_gpuh']:.0f} GPU-h; {x['trunks_in_slice_no_saving']} trunks")
    print("\nThe full gate, 4 samples, if stage 0 is charged 40 batch GPU-h (an assumption; its cap is 46): with 0.65 kept / no saving / limit")
    for name, trunk, cont in (("cheap end", 0.034, 0.011), ("dear end", 0.049, 0.026)):
        for band, T in (("A", 40), ("B", 60)):
            cost = P.C.full_gate(trunk, cont, 40.0, band, P.C.gate_steps(band)) | {"charges": {"stage0": {"batch": 40.0}}}
            x = P.dearer(cost, {"no_arg_share": 0.35}, T, 4)
            print(f"{name}, plan {band}: {cost['full_gate_batch_gpuh']:.0f} / {x['full_gate_no_saving_gpuh']:.0f} / {cost['top_of_band']}")


def main():
    print(__doc__.strip(), f"\nN = {N} per row, seed {SEED}. 'effect' is the mean and SD of the pilot's estimate over the {N} pilots.\n")
    print("base  true accept/reject side  effect SD | effect (mean, SD) | " + " | ".join(SIDES) + " | plan B (0.05-0.15) | not powered")
    for i, (base, up, down) in enumerate((b, u, d) for b in (0.5, 0.75) for u, d in ((0, 0), (0, 0.15), (0, 0.3), (0.15, 0.15))):
        for het in (0.0, 0.15):
            rng = np.random.default_rng([SEED, i, int(100 * het)])
            side, d, planb, stop = collections.Counter(), [], 0, 0
            for _ in range(N):
                trunks = P.recount(pilot(rng, base, up, down, het))
                e = P.effects(trunks)
                z = P.sizing(e["d_verdict"]["mean"], e["d_verdict"]["sd"], trunks)
                side[e["side"]] += 1
                d.append(e["d_verdict"]["mean"])
                planb += z["sizing_band"] == "B"
                stop += not z["powered"]
            print(f"{base:.2f}  +{up:.2f} / -{down:.2f}             {het:.2f}      | {np.mean(d):+.3f}, {np.std(d):.3f}     | "
                  + " | ".join(f"{side[s] / N:.3f}" for s in SIDES) + f" | {planb / N:.3f} | {stop / N:.3f}", flush=True)
    ceiling()
    forecast()


if __name__ == "__main__":
    main()
