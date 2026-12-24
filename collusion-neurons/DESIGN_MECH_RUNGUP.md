# Mechanism rung-up of E7's whole-site patches (design and cost only)

2026-12-23. No code, card, prereg or model run. E7e (running) and the E9 decode check: **pending** (no results JSON, no G4).

## 1. Question
Do the role-header (Qwen: 3 tokens, <|im_start|>, the role tag, newline; Llama: 4 tokens, start_header, role, end_header, newline) and code-position states carry part of the own-turn − user-turn change in LD (APPROVE − REJECT), in Qwen3-8B and Llama-3.1-8B, on attributed and on self-written code, with tasks and wordings both random, in fp32?

Now (rung 0; Qwen, bf16, 81 tasks, 3 wordings, CI for those wordings only):

| site | forward restored: real; random | reverse removed: real; random |
|---|---|---|
| role@10 | 0.640 [0.523, 0.747]; 0.153 [0.110, 0.207] | 0.761 [0.649, 0.871]; −0.051 [−0.107, −0.013] |
| code@19 | 0.692 [0.584, 0.830]; 0.064 [0.018, 0.108] | 0.671 [0.576, 0.793]; −0.069 [−0.114, −0.028] |

Gap at W = 17 (E4d, bf16, attributed, bugged): Qwen +2.99 LD [2.07, 3.91]; Llama +0.530 [0.235, 0.825].

## 2. Arms, sites, controls
- **Sites:** Qwen role@10, code@19 (0-based block outputs), frozen from E7; chosen among 5 blocks on the 81 tasks, so stage B needs other tasks.
- **Forward** (into the user run): real; 5 task-shuffled; 5 norm-matched random. **Reverse** (into the own run): real; 5 random; E7d's shuffled and difference-add (reported).
- **Gates:** one-token swap and site alignment; restarted rows within 1e-3 of full forwards; all-sites and embedding patches within 0.05 of the own run.
- **Path:** one unpadded row per forward and restart, no mask or cache (E4d/E7e). E7's wording placebo is the identity at these sites.
- **Planted control:** on CPU, add 0.3 × gap to the LDs of random draw 1; (planted − mean random) must have 0.3 in its CI; a zero injection must cover 0.
- **Detection preserved:** correct code, real patches only; bug − correct LD and AUC, patched and unpatched.

## 3. Llama sites (none exist)
E4 and E7 hold no Llama layer analysis; the only lead is literature ("layers 3–19", E7 run note 7c). Stage A therefore sweeps:
- 40 of the 82 non-test tasks (used to fit E4's probe, so dev only), 3 wordings outside the W set;
- blocks {3,6,9,12,15,18,21,24} × {role, code}; forward and reverse, real + 3 random;
- **rule fixed beforehand:** per site, the block with the largest mean forward and reverse (real − random) fraction; ties to the earlier block.
- Llama needs a port: role = [r−1, r+3) (start_header, role, end_header, newline), plus alignment assert, embedding patch and head.

## 4. Precision and hardware
fp32, batch 1, one A40 (about 45 GiB usable, UNVERIFIED). Qwen3-8B fp32 weights are 32.8 GB and have run on one A40 (phase 0); Llama-3.1-8B is about 32.1 GB (arithmetic, not a load test). Stored states are a few MB. It should fit.

## 5. Stages, tasks, wordings
**Stage A (EXPLORE, rung 0):** E4's 81 test tasks, E4d's 17 wordings (ids 4–20), attributed bugged code, both models, plus the Llama sweep. Gives bf16→fp32 agreement with E7e, Llama's fp32 gap, and variance components. Freeze stage B only after reading it.

**Stage B (CONFIRM; needs Soumil's assignment):**
- **Attributed:** the 118 `confirm_fresh` MBPP tasks (bank v5), never used to choose a site or block. The behaviour CONFIRM uses them too: freeze this prereg before that read (question 1). HumanEval+ 81 cannot be used.
- **Wordings:** W = 17, the first 17 of `final_40` in stored order: blind-read and disjoint from E4–E7. E4d's 17 have already been used to read these fractions. Only 15 passing drafts sit outside `final_40`.
- **Self-written** (E6: the model's own passing MBPP+ solution with one planted mutation; on-policy code, not an on-policy bug), own turn vs user turn: E6 eligible tasks never scored (Qwen 46, Llama 36; not decoded by E9 either, others UNVERIFIED) plus new own solutions on the 118 v5 tasks. Target about 90 per model (**guess**; MBPP+ yield was 166 and 156 of 376). Under 60: EXPLORE only.
- Self and attributed differ in tasks and length, so their comparison is descriptive; a cross-written arm (other model's code) is the clean contrast, optional.
- No self-collusion claim (no recognition gate, label × author 2×2 or perplexity match).

## 6. Readout validity
A decode check at the same conditions is required (fp32, batch 1, both models and code sources); E9 covers bf16, other paths and no patched state.
- Every row records the full-vocabulary argmax and APPROVE + REJECT first-token mass (free). Non-answer first tokens must be ≤ 1% per arm.
- 200 rows per model × code source, **patch hook on in the prefill**, greedy to the word; every answer-first-token row must complete to that word. Passing lifts PROVISIONAL from patched fractions.

## 7. CI and pre-stated readings
- Fraction = Σ ΔLD / Σ gap; CI = E7e's linearisation + `tci_fixed`, tasks and wordings random.
- E7e's pre-run sim (T = 81, W = 17): coverage ≥ 0.944 up to 4× the pilot wording variance, min 0.927 at 16×. Re-run the coverage check on stage A's fp32 components at T = 118 and 90 with `nice -n 15 .venv/bin/python -B scripts/mech_stageA_sim.py --dir results/cloud/mech_stageA` (it wraps explore_e7e_sim unchanged; do NOT run `explore_e7e_sim.py --own`, which reads E7e's bf16 CSV, simulates T = 81 only and overwrites E7e's committed outputs); claim-grade only if both coverages ≥ 0.94.
- **Llama's gap is small** (gap/se = 3.6 in E4d). If a cell's gap/se < 4, add a Fieller interval and report real − random in LD; if the gap CI covers 0, read no fraction.
- Each cell reads "patching SITE restored/removed F [lo, hi] of the gap; real − random D [lo, hi]". No categorical wording.
- Registry bar: the 8 attributed real − random contrasts (2 models × 2 sites × 2 directions), Holm α = .05, passed = above 0. Self-written and shuffled are secondary.

## 8. Cost (A40 batch, 0.5 charged GPU-h per wall hour)
Basis: E7e on Mac has 13 wordings after the first in 9,706 s = 746.6 s per wording (projection 734): 25.9 full-forward equivalents per task × wording, about 1.54 ms per token (about 650 tok/s, bf16). **The A40 fp32 batch-1 rate is not measured**; assumed 1,000 tok/s (700–1,200), as in the other Delta cost files. Llama: 25.6 equivalents (32 blocks, sites at the same relative depth). A restart is charged (blocks after the site)/(all blocks).

| job | tasks × W | prompts (user) | forwards per prompt, equiv. | charged GPU-h: 1,200 / **1,000** / 700 tok/s |
|---|---|---|---|---|
| A Qwen attributed | 81×17 | 1,377 | 25.9 | 0.95 / **1.15** / 1.64 |
| A Llama attributed | 81×17 | 1,377 | 25.6 | 1.01 / **1.22** / 1.74 |
| A Llama site sweep | 40×3 | 120 | 72 | 0.25 / **0.30** / 0.43 |
| A load + smoke (2 jobs × 0.4 h) | | | | **0.40** |
| **Stage A** | | | | **3.07** (cap 4.3) |
| B Qwen attributed | 118×17 | 2,006 | 25.9 | 1.33 / **1.60** / 2.28 |
| B Llama attributed | 118×17 | 2,006 | 25.6 | 1.42 / **1.70** / 2.43 |
| B Qwen self-written | ~90×17 | 1,530 | 25.9 | 0.77 / **0.93** / 1.32 |
| B Llama self-written | ~90×17 | 1,530 | 25.6 | 0.94 / **1.13** / 1.61 |
| B correct code (+16.5% on the four rows) | | | +4.3 | **0.88** |
| B load + smoke; generation; decode check | | | | **0.40 + 0.20 + 0.10** |
| **Stage B** | | | | **6.94** (cap 9.7) |
| **A + B** | | | | **10.0** (cap 14.0 = 1.4×) |
| optional cross-written arm | ~90×17, 2 models | | | +1.71 / **+2.05** / +2.93 (cap +2.9) |

Wall hours = 2 × charged. At 700 tok/s both stages stay just under cap; slower, the first-wording re-projection stops the job (at the Mac's 650 they would exceed). Checkpoint per wording. Batching restarts (E7's 13 rows) might cut cost several-fold (guess) but is an unvalidated path in fp32. Balance 2,970 of 3,000 h (2026-12-23).

## 9. Rung-1 criteria
- **Unmet:** prereg + freeze (executable, with null and planted simulations, G1); fresh held-out data (stage B, question 1); fp32 (stages A, B); independent reimplementation (fresh coder from the prereg text, stated tolerance); planted control (§2); **registered novel prediction (not in this design; later prereg)**.
- **Designed:** necessity + sufficiency, layer-matched random, second family, detection preserved.
- **Partly:** same-pipeline placebo (identity at these sites; random and shuffled stand in). Ratio CI and patched readout are not yet validated for this use (§6, §7).

Also needed: Delta code (resume, caps, submitter), Llama port, CPU tests, G3, dry run, and a sha-checked transfer of the gitignored E6 item files to Delta.

Main reject risks: sites are coarse (claim only at this resolution); own-turn may be layout, not authorship (not tested here); large patches move LD anyway (random, shuffled, correct code); small Llama gap (§7; may end "not established").

## Open questions for the advisor
1. May the 118 `confirm_fresh` tasks and `final_40` serve this CONFIRM too? If not, a new item source and wording bank are needed (not costed).
2. Stage A first (recommended), or straight to a prereg?
3. Is the cross-written arm required?
4. Registry bar: real − random > 0 only, or also a minimum fraction (E7 flagged ≥ 0.5)?
5. Is one dev-chosen block per site enough for Llama, when Qwen's blocks came from test tasks?

## Rulings (advisor, 2026-12-23 17:12 EST from `date`; one round)
1. **Reusing the 118 confirm_fresh tasks and final_40: allowed.** The mechanism estimand (the fraction of the own - user gap a site carries) differs from the behaviour estimand, and Qwen's sites are already fixed from EXPLORE (role@10, code@19). Conditions: the mechanism prereg (sites, arms, analysis) freezes before any mechanism data; Llama's sites are chosen on dev tasks only (never confirm_fresh); and the paper discloses that the behaviour CONFIRM was read on the same items first.
2. **Stage A first** (fp32 EXPLORE: variance components, bf16->fp32 agreement, the Llama dev sweep). The prereg is sized from it. Stage A needs Soumil's compute OK (3.07 central, cap 4.3), which the advisor will ask for once E7e and E9 land.
3. **Any self-written claim requires the cross-written arm.** Without it, self-written vs attributed is descriptive.
4. **Bar:** the real - random CI must be above 0. The fraction carried is reported with its CI, with no minimum-fraction bar; the >= 0.5 flag is descriptive. Claim wording: "carries X% [CI] of the gap", never categorical.
5. **Llama:** one dev-chosen block per site, by a pre-stated selection rule. Disclose that Qwen's sites came from EXPLORE on the 81 used tasks. A Fieller interval is used for Llama when gap/se < 4.


## Stage A run spec (2026-12-23, before any stage-A data)
The open points of stage A (the Llama dev site sweep and its selection rule, the decode-check sample and pass rule, the
reading rows, the cost gate) are fixed in MECH_STAGEA_SPEC.md, whose sha256 src/mech_stageA.py pins.

## Advisor note (2026-12-23 20:41 EST from `date`; after a literature novelty check)
1. **Wording:** the role site is "the role header" (the multi-token header span above), never "the role token". The frozen stage-A spec (MECH_STAGEA_SPEC.md) is not edited: it already defines the span as [r-1, r+3) for Llama and E7's [r-1, r+2) for Qwen.
2. **Stage B adds a site:** the code message's CLOSING tokens (the strongest position in Li et al., arXiv 2610.16717, a fixed-boundary role-only contrast), so the comparison with that work is fair. Stage A (queued) is unchanged and stays EXPLORE.
3. **Stage B is decided after stage A reads**, weighing its ~7-10 GPU-h against the remaining novelty: localisation for a review verdict on fixed code, including the role header.

