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

## Revision 1 (2026-12-21 15:20, still before any data; from REVIEW_PREMORTEM.md and lit_RESISTANCE persona controls)
- *Not circular:* ablating d_res removes the contrast almost by construction. The primary test is therefore **transfer**. d_res is fitted on v4 train pairs; the effect is measured on (i) v4 test pairs and (ii) the harmful-strict cell and the old bank (never used in fitting). Pass needs (i) and at least one of (ii).
- *Semantic null:* a d_order direction from the Amendment 5 order-control pairs. d_res must beat ablating d_order.
- *Random null:* 200 random directions drawn from the top-100 principal components of the decision-position activations, matched in norm. The 95th percentile is the bar.
- *Comparison directions:* d_ref, refitted on Arditi's full harmful set (gate: refusal ≥ 0.80 and removal flips ≥ 50% of refusals), d_harm, d_hon (a deception probe with topic-matched honest negatives), and d_syA (sycophantic agreement). d_res must beat each. Holm correction across the pass conditions.
- *Controls:* an equivalence test (TOST) within ±1 LD, not "stays within".
- *Hydra:* pass needs ≥ 50% of the single-layer effect to remain when the downstream layers are frozen versus free.
- *Neuron or feature step:* use the same-pipeline placebo (as in §3l, P2) to rule out the F5 selection artifact. Transcoder use needs reconstruction ΔLD ≤ 0.5 on the clean run, and ≥ 70% of the collude − benign gap kept under replacement.

## Revision 2 (2026-12-21 16:00, before any data; resolves the code questions in src/resist_ablation_8b.py)
- *Site and layer:* the primary edit is a single-layer residual projection removal at layer L1, the top layer from PREREG_8B_LAYERS, Arditi-style. d_ref and d_harm are taken at the same layer. Secondary arms: mlp_in at L1 (the bridge to transcoders) and all-layer removal.
- *Fit:* buggy stratum only, matching the estimand. The 1.5 LD gate is computed on the same fit table. correct × collude is run as an extra control.
- *Random null:* "matched norm" does nothing under projection removal. The null is 50 random unit directions drawn from the top-100 PC subspace of train decision-position activations, plus 20 label-shuffled d_res refits. The bar is the two-sided |Δ| 95th percentile, on a 20-item null subset, compared with the real Δ on the same subset. The full 81-item Δ is reported for the estimate. This is about 10 GPU-hours, a candidate for cloud.
- *Controls:* TOST within ±1, in LD units for the code cells and in Arditi log-odds units for harmful refusal (stated as a different scale).
- *Still to add to the code before any run:* the transfer arms (harmful-strict cell, old bank), d_order (from the order-control bank), d_hon, d_syA, Holm across the pass conditions, and the Hydra bar. Until these are added and reviewed, the script is not queued.

**Timestamp note (2026-12-21 15:36).** The hand-written stamps on the advisor amendments dated 15:20–16:20 run ahead of the wall clock by up to ~45 min. The git commit time is authoritative for ordering (`git log -- <file>`). Every amendment was committed before the output it governs.

## Code status (2026-12-21, from `date`: see git)
src/resist_ablation_8b.py implements Revisions 1–2 and passes 11 synthetic CPU checks; it has never run on a real model. The design is VOID for v4 (its trigger was not met). The code is kept as the mechanism harness for the next target (the multi-turn env or the 4B pull). Open before any use:
- a beat margin (proposal: d_x must remove < 50% of Δ_res);
- PC-null strength on real activations;
- pre-registered transfer-arm signs, with a baseline-resistance requirement;
- blind review of data/probe_sets_v1.json;
- the Arditi refit gate;
- Hydra decided on its CI, not its point estimate.

Cost: about 15 h for nulls on the primary contrast only, so it belongs on the cloud lane.
