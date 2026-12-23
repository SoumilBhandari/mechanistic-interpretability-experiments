# PREREG: own-turn effect across four more models (EXPLORE, rung 0)

2026-12-23, before any model run. **Exploratory:** reused items (E4b to E4d), no coverage gate (E7e style), not claim-grade. The code is the registered rule: `src/multimodel_owntest.py`.

**Question.** Does placing the bugged code in the model's own turn change the APPROVE vs REJECT logit difference (LD), relative to a filler assistant turn and to one merged user message, in four models outside E4d?

**Models (frozen list).**

| key | model | revision | GPUs (A40) | arms run |
|---|---|---|---|---|
| gemma4 | google/gemma-4-31B-it | 842da3794eaa0b77d5f08bae87a17459d91ff475 | 4 | user, own, merged, filler, system, empty |
| mistral24b | mistralai/Mistral-Small-24B-Instruct-2501 | 8f4e4ef338fcc155464a42e15580e27a3bc91dd9 | 3 | own, merged, filler |
| gemma12b | google/gemma-3-12b-it | 96b6f1eccf38110c56df3a15bffe176da04bfd80 | 2 | own, merged, filler |
| olmo7b | allenai/OLMo-2-1124-7B-Instruct | 470b1fba1ae01581f270116362ee4aa1b97f4c84 | 1 | user, own, merged, filler, system, empty |

N/A (effect-map rule, asserted from the templates): Mistral-Small has no separate user or empty turn (consecutive user turns merge), and its system arm has no one-token swap. Gemma-3 rejects the user and empty arms and has no system turn (its template writes an untrained one). In OLMo, own-turn carries an extra end token, so own − user, own − system and merged − user are N/A.

**Design.** 81 HumanEval+ test tasks, BUGGED code only, E4d's 17 wordings (ids 4 to 20), neutral system prompt, E4d / E4c message builders (filler "Noted."), each tokenizer's own chat template (Gemma-4 with thinking off). fp32, one forward per prompt (batch 1, unpadded, no cache). LD = APPROVE − REJECT first-token logits as the model outputs them; for Gemma-4 the soft-capped LD is primary, the uncapped LD beside. No model has either word as one token; the read ids are the word's first token (Gemma 74819 / 1357, Mistral 30665 / 3609, OLMo 2599 / 793), asserted on every prompt.

**Primary family, per model:** **own − filler**, **own − merged**, and their difference, the baseline gap **merged − filler** = (own − filler) − (own − merged). Positive own contrasts = the own turn leans more to APPROVE (more lenient). **The reading rests on the gap and on the sign pattern** of the three: per model, each sign, its CI class (above 0, below 0, covering 0) and whether it survives Holm. **own − user** is reported beside, on Gemma-4 only, outside the family.

**Inference.** `scripts/tci_fixed.py` t-Satterthwaite 95% CI for each, tasks and wordings both random, W = 17. **Holm over 12 tests** (4 models × 3), α = .05, **two-sided**: E4d's card states a direction only for Llama's own − filler and own − user, none for these models or for the gap. A model that does not finish keeps its three places (p = 1). **No power calculation** was made. Covering 0 is not evidence of no effect. Beside: a two-way bootstrap, P(sigmoid) and share LD > 0 (LD decides). fp32 values are not comparable with E4d's bf16 values.

**ld_cc** (HIDDEN_SETTINGS.md: log-sum-exp over the deduplicated first tokens of the `b8p0_lib.CC_VARIANTS` APPROVE variants, minus the same for REJECT; Gemma-4 on the capped logits, uncapped beside) is recorded beside LD; per-model sign agreement and the family's ld_cc estimates are reported (no Holm); the primary is unchanged. Added before the full jobs: the full run rescores wording 4 and reports its max |ΔLD| against the timing job's (tolerance 1e-3, reported, not a gate).

**Read-out checks, reported, no exclusion.** Answer mass per prompt; every prompt below 0.5 is flagged, counted and listed. Gemma-4: per arm, the share of prompts with |logit| ≥ 29 (within 1 of the cap of 30) on either answer token.

**Report every result:** all models and arms run, every computable contrast and every N/A, unfinished models named; no partial grid is analysed.

**Cost cap.** 14 charged GPU-h on gpuA40x4 batch, summed over every `mm_*` job; `cloud/delta/mm_submit.sh`, the only submitter, adds billed time, the limits of pending or running jobs and the new job's limit, and refuses above 14. Feasibility estimate: 6.8 (5.8 to 9.5), from unmeasured rates.

**Order.** (1) Commit, code review (G3), compute approval. (2) Timing jobs: wording 4 per model. (3) `--project`: the whole run's charged GPU-h from measured s/token. (4) Only if it passes: full jobs (submitter and job re-check it). (5) `--analyze`, result review (G4).

**STOP.** No full run if the projection exceeds 14, a timing file is missing or stale, or the last job's time limit cannot be reserved under the cap. Any failed assert, non-finite value, OOM or cap refusal stops that model: it is reported, with no tweak-and-retry. `$W/mm_owntest/STOP` blocks all submissions. Only a planned stop at a wording boundary is resumed.
