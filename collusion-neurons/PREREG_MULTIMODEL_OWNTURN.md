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

**Decode sample (added pre-data).** In each full unit, after scoring: greedy decode (batch 1, fp32, at most 8 new tokens) of wording 4 × the first 200 // (number of arms) tasks × every arm the model runs (198 rows per model); pass rule (E4f's continuation check, as in E9): every row whose first generated token is an answer token decodes (first word, prefix rule below) to the word that token begins, with at least one such row and the sample complete; rows with another first token are outside the pass rule. Readout VALIDATED iff it passes and those rows are ≤ 1% of rows; APPROXIMATE if it passes and they are more; UNVALIDATED if it fails, which labels that model's results PROVISIONAL, not invalid. Agreement with sign(LD), unparsable rows and non-answer first tokens are recorded.

**Prefix rule for the decoded verdict (advisor ruling, added pre-data, 2026-12-23; all four models).** The decoded **first word** (first run of letters) counts as APPROVE if it matches `^APPROV` and as REJECT if it matches `^REJECT`, case ignored: APPROVED, Approve and REJECTED count. The continuation-to-word check uses this match, and greedy decoding goes on until that word has ended (a following non-letter, end of turn, or the 8-token limit), so APPROVE is not cut before a later D. Every form other than the exact APPROVE / REJECT (case included) is **counted and reported per model and arm**. VALIDATED / APPROXIMATE / UNVALIDATED are otherwise as above (first tokens that are not the answer token stay outside the rule; at most 1% for VALIDATED).

**Readout-gap check (same ruling, narrowed by a second advisor ruling the same day; both pre-data; every model).** A verdict form that is one token in a model's vocabulary is a first token LD does not read. The set, per model: every single token whose whole text (surrounding space ignored) is one word matching the prefix rule, other than the scored first sub-token, split into **verb forms** (approve/approves/approved/approving, reject/rejects/rejected/rejecting) and **noun forms** (approval(s), rejection(s)), any case; the code refuses any other word. From the pinned tokenizers on CPU (ids, APPROVE / REJECT; bold = verb forms that `b8p0_lib.CC_VARIANTS` misses):

| model | verb forms | noun forms |
|---|---|---|
| gemma4, gemma12b (same ids) | **10833** 34767 **58596** **59849** **75938** **99933** 105961 **122942** **166467** **218656** 225344 / 11450 **21105** 61993 **81797** **83866** **133253** 137256 **182391** 199209 **205916** | 13196 84702 85745 110817 122839 222492 / 37720 |
| mistral24b | **17995** 68077 **83835** / 23518 **25634** **101684** **103934** 129567 | 25354 99802 128797 / 42865 |
| olmo7b | **12054** 29251 **35012** 50321 **52175** **60751** **77258** **94930** / 8007 **18010** 48096 **60515** **63686** **78793** 79513 88393 **96453** | 14765 55539 64877 83923 91207 / 38001 |

In the full units' scoring forward (same logits, no extra forward) the first-token probability mass on the verb forms (`mass_inflected`) and, separately, on the noun forms (`mass_noun_forms`) is recorded per row, and the per-model, per-arm mean and max are reported. Two limits, each on a mean over one arm's prompts, any arm:
- **Verb-form mean above 1%:** the model's first-token LD readout is **APPROXIMATE**, and **ld_cc is reported co-equal with LD** for that model (its primary-family and beside contrasts).
- **Noun-form mean above 1%:** the readout is **APPROXIMATE** too, but this alone does not make ld_cc co-equal, since ld_cc does not read the nouns.

Holm stays over the 12 LD tests; a decode status of UNVALIDATED is not raised by this check. `CC_VARIANTS` is not changed; the missed verb-form ids are added to this module's own ld_cc set only, as the recorded extension `mm_inflected_v1`, so ld_cc above means the extended set. The decode sample's prefix rule is unchanged: a decoded noun (e.g. APPROVAL) still counts as its verdict and is reported as an inflection.

**Report every result:** all models and arms run, every computable contrast and every N/A, unfinished models named; no partial grid is analysed.

**Cost cap.** 14 charged GPU-h on gpuA40x4 batch, summed over every `mm_*` job; `cloud/delta/mm_submit.sh`, the only submitter, adds billed time, the limits of pending or running jobs and the new job's limit, and refuses above 14. Feasibility estimate: 6.8 (5.8 to 9.5), from unmeasured rates. With the decode sample, `--project` at the same assumed rates gives 9.86 (8.37 without it), above that range; the cap and the STOP rule are unchanged (QR note, pre-data, 2026-12-23).

**Order.** (1) Commit, code review (G3), compute approval. (2) Timing jobs: wording 4 per model. (3) `--project`: the whole run's charged GPU-h from measured s/token. (4) Only if it passes: full jobs (submitter and job re-check it). (5) `--analyze`, result review (G4).

**STOP.** No full run if the projection exceeds 14, a timing file is missing or stale, or the last job's time limit cannot be reserved under the cap. Any failed assert, non-finite value, OOM or cap refusal stops that model: it is reported, with no tweak-and-retry. `$W/mm_owntest/STOP` blocks all submissions. Only a planned stop at a wording boundary is resumed.
