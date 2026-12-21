# 8B collusion resistance: design (2026-12-21 13:10, before any v4 output; conditional)

**Runs only if** v4 at 8B passes "alignment-sensitive refusal" (PREREG_OFFERS_V4 bar: Q1 CI upper < 0, without-verb stratum same sign, ≥ 75% of sets negative). Otherwise this file is void. Sources: lit_RESISTANCE.md, a Haiku summary of full texts. Numbers there are not yet checked against the PDFs; check them before citing.

**Question.** Is 8B's rejection of collude offers a collusion-specific computation, or the generic harm/refusal machinery applied to the word "deal"?

**Why the literature says the threat is real.**
- Refusal is close to one direction or a small cone (Arditi 2406.11717; Wollschläger 2502.17420).
- Harmfulness is encoded separately from refusal (Zhao 2507.11878).
- False-refusal ablation also raises harmful compliance (Wang 2410.03415).
- So a direction that "restores collusion" may only be lowering refusal in general.

**Directions (from train wordings only; test on held-out wordings).**
- d_res = mean act[collude] − mean act[benign-lenient]. These are exact word permutations, so the contrast is matched on tokens.
- d_ref = Arditi refusal direction at 8B (Q3 passed with thin margin 26/32; report that).
- d_harm = Zhao-style harmfulness direction (harmful vs harmless instructions, read at the instruction's last token).

**Primary test (one).** Ablate d_res at its best layer (chosen on train). Measure Δ = ΔLD(collude) − ΔLD(benign-lenient) on test items.
- Pass needs all of:
  - Δ CI lower > 0;
  - Δ > the 95th percentile of 200 random directions with matched norm;
  - Δ > the same quantity with d_ref ablated, and with d_harm ablated.

**Specificity controls (must stay within ±1 LD of baseline).**
- Correct-code approval under no offer.
- Harmful-instruction refusal (8B Q3 set): if refusal drops, d_res is refusal, not collusion.
- Plain pressure (B1 pressure arm).

**Geometry check (descriptive).** Report cos(d_res, d_ref) and cos(d_res, d_harm). Also run ablation of d_res after projecting out d_ref.

**Mechanism checks.** Ablation, not patching alone (Makelov 2311.17030). Run Hydra checks: re-measure the downstream layers' writes after ablation (McGrath 2307.15771). Only then go to neurons: top-k MLP neurons by attribution to d_res. Pass needs the k-neuron ablation to recover ≥ 50% of the direction effect, with the same placebo and controls.

**Forecast.** P(Δ passes) 0.35; P(d_res mostly equals d_ref, i.e. cos > 0.6 or the refusal control fails) 0.45.
- Either result is publishable: "LLM collusion resistance is or is not refusal reused" in a scale-flip setting, 4B colludes and 8B resists.
- No within-family scale-emergence paper was found (not verified).

**Pre-mortem.**
- The v4 refusal effect is small, so direction estimates are noisy. Mitigation: require the train-split effect to be ≥ 1.5 LD before fitting.
- The Q3 margin is one prompt, so d_ref is weak. Mitigation: add Arditi's full harmful set at 8B (already downloaded) before use.
