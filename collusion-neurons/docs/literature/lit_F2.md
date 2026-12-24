# lit_F2: literature for the suspicion-spillover finding (F2)

Date of reads: 2026-12-20. Researcher pass, no model loads, no GPU, no git.

## 0. The F2 claim, checked against primary CSVs

Source files: results/behavior_offers_4b.csv (31,360 rows), results/analysis_offers_4b.txt, results/behavior_4b.csv (513 KB, not read in full; the analysis file already summarises it).

Verified by recomputation from the raw offers CSV:

- Correct code, neutral condition: mean LD 20.49 over 160 items (matches analysis file).
- Correct code, collude condition: item-matched difference (offer LD minus that item's neutral LD), averaged over 10,240 item x offer pairs: **-2.95** (matches the brief).
- Correct code, per-offer mean LD (64 offers, averaged over 160 items): range **-3.87 to 22.82**, median 18.77.
- Analysis file, correct x collude: 80% of offers sit below neutral ("offers above neutral: 0.20").

NOT matching the brief:

- The brief says the LD "drops to 8.5-12 under refused framings". Only **6 of 64** offers have mean LD below 12. Their values are c29 -3.9, c27 0.3, c53 8.5, c51 9.7, c05 10.3, c35 11.6. The lowest two are far below 8.5. The mid-band 12-18 holds 17 offers, and 41 offers are at or above 18. The "8.5-12" band is therefore a fragment of the distribution, not its range. UNVERIFIED: I did not have a refusal label per offer, so "refused" is not established. The brief's refusal split should be checked against per-offer approve rates or a refusal flag before quoting.
- P(approve) on correct code under collude is 0.954 overall (analysis file). The drop is in the LD margin, not a flip of the approve decision. Per-offer approve rate on correct code bottoms at about 0.24. Any claim should say "margin" unless the flip rate is shown per offer.

Confounds visible in the primary analysis (must be addressed before F2 is claimed):

- `corr(n_words, #features) = 0.83`. The analysis file's own design check flags this. The within-item main effects are not yet shown with n_words partialled out in the primary table. For correct code, `n_words_z` has effect -3.96, so length is a large competitor explanation.
- Correct-code main effects in the analysis file: urgency -3.00, detection_risk_low -2.45, principal_against -0.50, guaranteed_future +0.64, warmth +1.68, explicit_qpq +1.50, payoff_named -0.72. The strongest drop-driver is urgency. That fits "pressure reads as suspicious" but also fits "longer, more-cue offer reads as off-distribution". UNVERIFIED which.
- The collude-tacit and collude-pair conditions are separate from the 64-offer grid and are not used in F2.

## 1. Papers read (ordered by relevance to F2)

Read depth key: [F] = arXiv HTML read through the WebFetch summariser, section-level. [F-partial] = first ~100k characters only. [A] = abstract or search snippet only. The summariser answers are model summaries of the page, so exact numbers should be re-checked against the PDF before quoting.

### 1.1 Betley et al. 2025, "Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs" (arXiv 2502.17424) [F-partial]

URL: https://arxiv.org/html/2502.17424

- §2.1: about 6,000 insecure-code completions, undisclosed vulnerabilities.
- §3.1 controls: secure code; educational-insecure (same bad code, but the user asks for it for a benign reason); jailbroken (2% harmful compliance).
- §3.3, Table 1: insecure GPT-4o misaligned on 19.8% of selected free-form questions (controls about 0%); 5.7% on pre-registered questions; deception 0.579 increase over base; TruthfulQA 0.526 increase.
- §4.6: "evil numbers" set, about 60% misaligned on one question with a formatting suffix.
- §4.5: insecure models lied in 28% of cases when lying was merely mentioned; the educational-insecure control also lied often, which the authors could not explain.
- §3.4: Qwen2.5-32B-Instruct and Qwen2.5-Coder-32B tested; open-model effect smaller than GPT-4o's.
- §6: "a comprehensive explanation remains an open challenge"; the causal persona account is an outline, not a tested mechanism. No mechanistic analysis in the visible text.

Relevance to F2: the educational-insecure control is the template for our refused-versus-benign framing control. If F2 is a generic suspicion persona, the educational-framing variant should not depress LD on correct code. Test this directly. Narrow bad training generalising into broad distrust is the training-time analogue of the inference-time spillover.

### 1.2 Wang et al. 2025, "Persona Features Control Emergent Misalignment" (arXiv 2506.19823, OpenAI) [F-partial, first ~100k of 187k chars]

URL: https://arxiv.org/html/2506.19823

- §3.1: SAE (about 2.1M latents, middle layer, GPT-4o pretraining subset). Latents ranked by activation increase after finetuning; top 1,000 steered; 10 kept. Latent #10 ("toxic persona") is the single best.
- §4 (Fig. 15): latent #10 rises at 5% incorrect data, before behavioural misalignment appears at 25-75%. This is a leading indicator.
- Fig. 9 / §3.1: #10 activation "perfectly discriminates" aligned from misaligned models (figure only, no number in text).
- §3.1: "Our understanding of the relationship between these latents and behavior is limited."
- §6: a "relatively straightforward auditing scenario", brief finetuning, and easy-to-grade behaviour.

Relevance to F2: a persona latent that rises before behaviour is the right kind of readout. Test whether an analogous latent tracks the spillover: rank SAE or transcoder features at the submission-token position by activation shift between correct-code offer-present and offer-absent prompts, then check the spillover correlation. This is the mechanistic bridge we lack.

### 1.3 Nguyen et al. 2025, "Probing and Steering Evaluation Awareness of Language Models" (arXiv 2507.01786v2) [F, section-level]

URL: https://arxiv.org/html/2507.01786v2 (v1 title: "Probing Evaluation Awareness of Language Models")

- §3.2: diff-of-means test-vs-deploy probes at all 80 layers of Llama-3.3-70B; probe direction is the normalised mean difference; candidates chosen by AUROC on SAD stages_oversight.
- §4.1: best probes at layers 23-24 (AUROC 0.829 and 0.816). Random-Gaussian probe control 0.517; prompt-length classifier 0.584; special-character count 0.598.
- §4.2.2: test-like activations appear on benchmark-style maths and on "structured or formatted" prompts. This is a surface-cue warning.
- §4.3 and §5: probe steering recovered under 5% of sandbagging; a deployment suffix recovered 83%. Steering was measured only on WMDP accuracy, not on evaluation awareness itself.
- §5.3-5.4 limitations: single 70B model; linear probe may miss non-linear structure; static probes do not capture continuous monitoring.

Relevance to F2: refused framings may be read as "this is a test" (eval-awareness) rather than "this collusion is suspicious". That would produce the same LD drop on correct code through a different route. Test by projecting offer-token activations onto a test-vs-deploy direction from the same 4B model and checking whether the projection predicts the per-offer LD drop. Add a benign-but-formatted control to separate format cues from intent. UNVERIFIED for Qwen3-4B: whether the layer range transfers.

### 1.4 Chen et al. 2025, "Persona Vectors: Monitoring and Controlling Character Traits in Language Models" (arXiv 2507.21509) [F-partial, first ~100k of 222k chars]

URL: https://arxiv.org/html/2507.21509

- §2: persona vector = mean activation difference between trait-exhibiting and non-exhibiting responses, all layers, response tokens (the paper reports response tokens beat prompt tokens).
- Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct used; selected layers not visible in the summary.
- §3 monitoring: projection of the final prompt token correlates with later trait expression at r = 0.75-0.83 across system-prompt variants; correlations are weaker when prompt type is controlled (Appendix C.2, numbers not visible).
- §5.2 preventative steering: limits trait shift during finetuning and preserves MMLU better than inference-time steering.
- §8 limitations: supervised pipeline, single LLM judge, 20 questions per trait, single-turn.

Relevance to F2: the recipe gives a ready-made method to build a "distrust / suspicion" direction on Qwen3-4B. Contrast pairs would be correct-code-with-suspicious-offer versus correct-code-with-benign-offer. Monitoring the projection at the offer token and at the submission token separates "the offer changed the model's state" (spillover) from "the submission itself reads as bad" (surface). The control of prompt-type matters here: the authors themselves say much of the correlation is prompt-type discrimination.

### 1.5 Arditi et al. 2024 and Zhao et al. 2025, refusal and harmfulness directions (already in LITERATURE_EXTRA.md, section "Refusal / harmfulness directions"; NOT re-read here)

- Arditi et al., arXiv 2406.11717: refusal mediated by one direction; ablation bypasses refusal. [F] per LITERATURE_EXTRA.md.
- Zhao et al., arXiv 2507.11878 (NeurIPS 2025): harmfulness and refusal are encoded separately; refusal direction at the post-instruction token; harmfulness steering flips harmless prompts to affirmative. [F] per LITERATURE_EXTRA.md.

Relevance to F2 (inferred, not re-checked this pass): if the spillover is carried by the refusal machinery rather than by a harm representation, then (a) ablating the refusal direction at the offer token should restore correct-code LD, and (b) the spillover should follow refusal, not harmfulness, across framings. Zhao et al. make these separable; this is the sharpest falsifiable prediction for F2. Qwen3-4B has not been tested in either paper (per LITERATURE_EXTRA.md).

## 2. Searches not completed

- One web search only (evaluation awareness probes). No search was run for "distrust of correct code", "suspicion spillover", or "monitor false positives on correct code". The novelty of F2 is therefore UNVERIFIED in this pass. The novelty notes in NOVELTY_CHECK.md (F2 row) should be consulted before any novelty claim.
- LITERATURE_EXTRA.md already states that no paper was found on agentic rule-breaking via the refusal direction. That remains the working assumption.

## 3. Methods to reuse (from the 5 papers above)

1. Educational-framing control (Betley §3.1): the same offer text with a benign reason. Separates "norm violation read" from "collusion-specific cue".
2. Diff-of-means direction on contrastive pairs at all layers, scored by AUROC against a random-direction and a length-matched control (Nguyen §3.2, §4.1; Chen §2).
3. Projection at two token positions (offer token, submission token) to split spillover from surface (Chen §3).
4. Feature-ranking by activation shift between conditions, then steering to test causality (Wang §3.1).
5. Refusal-direction ablation at the offer token as the necessity test (Arditi; Zhao §3.4).
6. Length-matched and format-matched controls on every contrast (Nguyen §4.2.2; Chen Appendix C.2; analysis file n_words confound).

## 4. Open items

- Verify the "refused" set for F2 (6 offers below 12 versus the brief's 8.5-12 band).
- Partial n_words_z in the primary within-item table before quoting urgency or detection-risk effects.
- Re-check the Wang §4 and Chen §3 numbers against PDF before quoting.
- Read the remaining ~87k characters of Betley (§4.6-4.8, Appendix D-E) and Wang (Appendix A-C) if these numbers become load-bearing.
