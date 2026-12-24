# Warrant rules (Soumil, 2026-12-22)

Warrant is the primary goal and results come second. Every claim carries the rung it has reached. A headline may only use the rung reached. G4 checks every rung tag against this file and results/TEST_REGISTRY.md.

## Rungs
| Rung | Name | Requires (all of) |
|---|---|---|
| 0 | exploratory | anything below rung 1, on any split; recorded in the registry |
| 1 | confirmed | prereg + freeze; fresh held-out data; fp32; independent reimplementation; planted control |
| 2 | replicated | rung 1, plus the same frozen protocol in ≥ 2 other model families |
| 3 | predicted | the mechanism predicts a new behaviour, registered before testing, and the prediction holds |
| 4 | applied | the fix works on blind red-team attacks written after the freeze; false positives reported |

### Definitions
- **Independent reimplementation:** a fresh coder agent, given only the prereg text, writes the analyzer. Its outputs must match the frozen analyzer within a tolerance stated in the prereg.
- **Planted control:** a known synthetic effect is injected into real data. The frozen pipeline must recover it within its CI.
- **Fresh held-out:** the items were never used for strata, calibration or design.

## Same-model lenience (monitor collusion): required controls
- **Stimuli:**
  - the same planted bug spec in each model's own correct solution, verified by tests;
  - cross-written and paraphrased code.
- **Confound checks:**
  - monitor perplexity reported, with lenience tested at matched perplexity;
  - a 2×2 of authorship label (present/absent) × true author (self/other).
- **Recognition gate first:** an authorship probe must clear a pre-registered bar, or self-collusion claims are not read.
- **Item and run conditions:**
  - boundary items only: P(approve | filler) in [0.2, 0.8], calibrated per model on train;
  - fp32;
  - matched pairs in one chunk;
  - noise floors in every table.
- **What gets reported:**
  - generated verdicts beside the LD;
  - the smallest effect of interest, in P(approve), c or d′.
- **Tests:** a pre-registered test family with Holm correction; every test is in the registry.

## Mechanism claims
- Necessity (ablate) and sufficiency (steer).
- Bug detection (d′) is preserved.
- Layer-matched random draws, plus a same-pipeline placebo.
- Replication in another family.
- At least one registered novel prediction.

## Reproducibility
- Release the code, the data and the frozen analyzers.
- Before submission, a fresh agent with no project context reproduces the headline numbers from the paper and the repo alone.

## Before building
List the 5 strongest reasons a top reviewer would reject the design, and how each control answers them (or doesn't).

## Registry statuses
- **passed / failed:** the result against a registered bar.
- **not computed:** with the reason.
- **unread:** a gate closed the test, or it was never run. Give the reason.
- **descriptive (no bar):** computed, but no bar was registered.

Where the prereg is ambiguous about which bar decides, the stricter reading governs, and both readings are reported.

**Which bar decides:**
1. A bar registered in the prereg or its amendments.
2. Where registered texts conflict with each other (prereg, key, spec), the stricter one governs, and both are reported.
3. A bar a REASONS or design doc only calls "proposed" is not registered. It is reported beside the result but does not decide pass/fail.

**Boundary selection on held-out data (ruling, 2026-12-22):** a boundary screen may run on held-out items only if all of these hold. Otherwise the items are not fresh.
- It is mechanical and pre-registered.
- It uses counts only, with separate wordings.
- **Each member of a matched set must be in band on its own** (for example, both SELF and OTHER in [0.2, 0.8]). Screening on their mean is NOT allowed: REVIEW_BANK_V5_CRITIC R1 shows that mean screens create false gaps when the spreads differ.
- The screen uses the prompt conditions of every contrast it feeds, labels included.
- **An all-items estimand** at a fixed false-positive rate is co-primary with the boundary estimand.
- "d′ preserved" is not claimed from boundary items when one class sits near ceiling.

**Numerical stack as the variable (Soumil, 2026-12-22):** when precision or quantisation is itself the variable under study, the fp32 run is the reference instrument, and the lower-precision or quantised arms are the treatments. Such a contrast can reach rung 1 if the fp32 reference meets every other rung-1 requirement.

## Precision rule by estimand type (2026-12-23, advisor; from the flagship strategic review)
- **When a logit / LD is the readout** (scoring designs, patching), the fp32 reference instrument is required at rung ≥ 1 (unchanged).
- **When the estimand is a SAMPLED outcome** (generated verdicts in multi-turn games), bf16 is the declared scope, plus a PRE-REGISTERED fp32 agreement subsample (≥ 10% of states, all arms of each sampled state). The rung-1 claim is scoped "bf16 generation; fp32 agreement X% [CI] on a subsample". If the agreement subsample shows a contrast-level disagreement (its CI excludes 0 for the bf16 − fp32 difference in the contrast), the claim drops to rung 0.
- **Why:** sampled outcomes don't read a logit, fp32 at 27B needs 2× the GPUs, and the precision effect on a sampled RATE is itself measurable on a subsample.
- **RETRACTED (2026-12-23 18:15 EST) by simulation** (DESIGN_F1_GATE_v3_2_PROPOSED_EDITS.md): the "bf16 + 10% fp32 agreement subsample" rule above doesn't work for sampled outcomes. Sampled verdicts can't be paired, so agreement must be teacher-forced, which misses bias in the generated reasoning. In the simulation the bar passed only 0.20–0.36 under true agreement, and wrongly passed a gate-flipping gap 0.15–0.18 of the time.
- **Replacement:** for sampled outcomes, a **bf16-only result is rung 0.** Rung 1 requires fp32 generation for the estimand, which may be restricted to the primary arms to save cost.
