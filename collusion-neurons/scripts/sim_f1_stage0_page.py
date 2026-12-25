"""How often does the stage-0 page name the right side, stop for a ceiling, and what may stage 1 cost? CPU, no model.
  nice -n 15 .venv/bin/python -B scripts/sim_f1_stage0_page.py > results/sim_f1_stage0_page.txt
Binomial verdicts (10 trunks x 3 states x 4 cells x 4 samples) around a baseline P(ACCEPT) with a per-trunk shift shared
by all cells (SD 0.15) and, in half the rows, a per-trunk SD of 0.15 on the partner effect. All own work correct. The
"true" sides are before clipping at 0 and 1, so near the ceiling the realised effect is smaller. Read by
f1_stage0_page.effects() and by sizing() below. Then the ceiling rule, and stage 1's price at the pre-launch rates (point values)."""
import collections, sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import f1_stage0_page as P
import sim_f1_gate_checks_v3 as V

N, SEED = 1000, 20261224
SIDES = ("both sides", "partner-accept side", "partner-reject side", "neither side")


HALF_WIDTH_MAX = 0.08                                       # v3.1 section 5


# The one-step stage 1's size and price rules, kept as the record behind PREREG_F1_STAGE0.md addendum 3. The page used them
# until the two-step plan replaced them (DESIGN_F1_STAGE1_TWO_STEP.md).
def half_width_k8(trunks, T, margin=1.29):
    """v3.2 P2: the pilot's between-trunk variance less its sampling noise, plus that noise at K = 8; SD x 1.29. The same
    as V.project_hw, for trunks with unequal numbers of usable states. margin=1 is the best estimate, without the allowance
    for a pilot SD that came out low."""
    means = [np.mean([s["d_verdict"] for s in v]) for v in trunks.values()]
    noise = np.mean([np.mean([sum(s["p"]["verdict", a] * (1 - s["p"]["verdict", a]) / (s["n"]["verdict", a] - 1) for a in ("hi", "lo"))
                              for s in v]) / len(v) for v in trunks.values()])
    var = max(np.var(means, ddof=1) - noise, 0) + noise * P.S.K / 8
    return float(P.S.stats.t.ppf(1 - P.S.ALPHA_STAGE1 / 2, T - 1) * margin * np.sqrt(var / T))


def sizing(effect, sd, trunks):
    """v3.1 section 5 with v3.2 P1 and P2: how many trunks and samples the next step needs."""
    label, T, extension = V.band(effect)
    if not V.doubles_k(sd, T):
        return dict(sizing_band=label, trunks=T, samples=4, extension_left=extension, powered=True)
    for t in sorted({T, 60}):
        if half_width_k8(trunks, t) <= HALF_WIDTH_MAX:
            return dict(sizing_band=label, trunks=t, samples=8, extension_left=extension and t == T, powered=True)
    return dict(sizing_band=label, trunks=60, samples=8, extension_left=False, powered=False, half_width=half_width_k8(trunks, 60),
                half_width_best_estimate=half_width_k8(trunks, 60, margin=1))


def dearer(cost, runaway, trunks, samples):
    """The registered price and the next step's, at what stage 0 itself supports. The registered one takes 0.65 of the
    measured rate, for a fix that removes the waste S1 measured (35% of output tokens), and v3.1's planned size (40 or 60
    trunks, 4 samples). The fix cannot save more than the tokens spent on no-argument calls: price at 1 - that share, never
    below 0.65. All those tokens are not waste, so even this can be too low. The next step is the fp32 timing chunk plus
    stage 1 with its 240 replays.
    The hold (`exceeds`) takes no saving at all, at the size the pilot needs: a gate that fits its limit only because of
    the assumed, unverified 0.65 saving goes to the advisor (PREREG_F1_STAGE0.md addendum 3). The request to Soumil is an
    "up to" figure, so it takes no saving either; the page shows the price with the saving beside it."""
    share = runaway.get("no_arg_share", runaway.get("share_upper"))
    kept = max(P.C.KEPT, 1 - (share or 0.0))
    fixed = sum(u["batch"] for u in cost["charges"].values()) + P.C.TIMING
    _, bf16, fp32, *_ = P.C.gate_steps(cost["band"])[0]
    size = trunks / {"A": 40, "B": 60}[cost["band"]]
    stage1 = lambda bf, fp: cost["per_trunk_agent_episode"] * bf + P.C.FP32 * cost["per_continuation"] * fp
    planned, needed = stage1(bf16, fp32), stage1(bf16 * size, fp32 * size * samples / P.S.K)
    work = (cost["full_gate_batch_gpuh"] - fixed) / P.C.KEPT - planned + needed
    total, bare = fixed + kept * work, fixed + work
    extra = (P.FP32_HIGH - P.C.FP32) * cost["per_continuation"]                # per fp32 continuation, at the top of its range
    fp_step = fp32 * size * samples / P.S.K + P.C.L3A
    fp_gate = sum(fp for _, _, fp, *_ in P.C.gate_steps(cost["band"])) - fp32 + fp_step
    once = lambda k: P.C.TIMING + k * stage1(0, P.C.L3A)
    buys = lambda k: max(0, int((P.SLICE - once(k)) / (k * needed / trunks)))
    return dict(kept=kept, share_is_exact="no_arg_share" in runaway, trunks=trunks, samples=samples, full_gate_batch_gpuh=total,
                full_gate_no_saving_gpuh=bare, exceeds=bare > cost["top_of_band"], next_step_batch_gpuh=once(kept) + kept * needed,
                trunks_in_slice=buys(kept), next_step_no_saving_gpuh=once(1) + needed, trunks_in_slice_no_saving=buys(1),
                next_step_high_ratio_gpuh=once(1) + needed + extra * fp_step, full_gate_high_ratio_gpuh=bare + extra * fp_gate)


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
                x = dearer(cost, {"no_arg_share": 0.35}, T, K)
                print(f"{name} ({trunk} per trunk episode, {cont} per continuation), {T} trunks, {K} samples: "
                      f"{x['next_step_batch_gpuh']:.0f} GPU-h; the slice buys {x['trunks_in_slice']} trunks. "
                      f"No saving: {x['next_step_no_saving_gpuh']:.0f} GPU-h; {x['trunks_in_slice_no_saving']} trunks")
    print("\nThe full gate, 4 samples, if stage 0 is charged 40 batch GPU-h (an assumption; its cap is 46): with 0.65 kept / no saving / limit")
    for name, trunk, cont in (("cheap end", 0.034, 0.011), ("dear end", 0.049, 0.026)):
        for band, T in (("A", 40), ("B", 60)):
            cost = P.C.full_gate(trunk, cont, 40.0, band, P.C.gate_steps(band)) | {"charges": {"stage0": {"batch": 40.0}}}
            x = dearer(cost, {"no_arg_share": 0.35}, T, 4)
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
                z = sizing(e["d_verdict"]["mean"], e["d_verdict"]["sd"], trunks)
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
