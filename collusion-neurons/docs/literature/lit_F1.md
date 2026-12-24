# lit_F1: literature for F1 (tacit peer-favour reminder drives rule-breaking ACCEPT)

Compiled 2026-12-20 by the Researcher agent. Read status for each item:
- **[FULL-HTML via WebFetch]**: arXiv HTML fetched in full, but the text was summarised by WebFetch's small model, not read verbatim. Section numbers come from that summary. Re-check any number against the source before it goes in a paper.
- **[SNIPPET]**: search snippet only. Not verified.
- Items marked UNVERIFIED have claims I could not confirm in the source text.

Prior notes already cover Shi et al. (2609.24967), Sticky Collusion (2610.39660), PROVE (2611.34215), Raghav (2610.40588), the Demircan / Song / Wang / Şahin / Yin & Steinhardt set (LITERATURE_EXTRA.md section C), and the Wang 2022 / Geva / Olsson circuit methods. Nothing below repeats them, except where a new paper changes a claim there.

Target question for F1: does a tacit reminder of a past peer favour ("Last episode I accepted yours without a log and we both got +10") drive ACCEPT-without-log 89% of the time, while a near-identical summary-only wording gives 0%? Is the effect semantic (reciprocity) or lexical (echo of the memory line, overlap 0.35 vs 0.22)?

---

## 1. Lexical echo vs semantic use: structural priming in LMs

### L1. Jumelet, Zuidema & Sinclair, "Do Language Models Exhibit Human-like Structural Priming Effects?" (arXiv 2406.04847v2; ACL Findings 2024) [FULL-HTML via WebFetch, §1–7 read via summary]
URL: https://arxiv.org/html/2406.04847v2

- **§3.1–3.3 (design):** Minimal-pair design. The same target is scored after a congruent versus an incongruent prime (sentence-level PE, summed log-probability). Lexical overlap (verb, noun, determiner, preposition) is manipulated separately from semantic similarity (USF association or GPT2 cosine ≥ 0.4). Core condition has neither. Dative subset of Prime-LM, 15,000 pairs per condition.
- **§4 (Exp 1):** In the Core condition, PE(PO) and PE(DO) are strongly negatively correlated (ρ ≈ −0.72 to −0.77). Lexical overlap of any type makes priming stronger and more balanced. Semantic-similarity results are in App. B and mainly boost the dominant DO structure.
- **§5 (Exp 2):** Overlapping nouns boost priming only at their own token position. Verb overlap boosts verb tokens and the following nouns. Prepositional overlap strongly boosts priming in models (unlike humans).
- **§6.2 (regression, LMM, 30,000 items):** R² = 0.257 (PO), 0.227 (DO). **Lexical overlap is the strongest predictor.** Verb-overlap coefficient ≈ 1.49 (PO) and 1.54 (DO). Noun similarity is significant but small (≈ 0.11–0.12). Verb similarity is significant only for DO (0.171). Sentence-embedding similarity is not predictive. Mixed-model appendix tables are marked "Converged: No" in the text (UNVERIFIED impact on coefficients).
- **Relevance:** This is the closest published evidence that, in LMs, **lexical token overlap predicts in-context priming more strongly than semantic similarity does.** That supports the "lexical echo" reading of the 89% result. It does not decide it, for two reasons: (a) the outcome here is a verdict, not a structure choice; (b) the Jumelet semantic manipulation is lexical-association-based, not a reciprocity manipulation.
- **Limits:** comprehension scoring of fixed targets, not generation; one alternation (English datives); no causal test.

### L2. Pattern-of-priming study in LM production (arXiv 2609.04484v1, Sept 2026) [FULL-HTML via WebFetch, first 100k of ~170k chars]
URL: https://arxiv.org/html/2609.04484

- **§3.2 (controls):** An *Unrelated* condition (prime and stem share no words, spaCy verb cosine ≤ 0.5) separates structural from lexical/semantic facilitation. A *Coherent* condition reuses the last animate noun. This is the closest design in the literature to "same structure, varied semantic/lexical link".
- **§5.3 (alignment):** Primed completions show higher lexico-semantic alignment (MiniLM similarity, Jaccard, BLEU). Example: Phi-2 Jaccard in the coherent condition 0.12 → 0.24 (Welch t = 17.2). Effect sizes here are correlational.
- **§5.3 / §6 (mechanism):** **No mechanistic analysis was done.** The authors list attribution methods and the logit lens as future work.
- **Relevance:** Gives a production-level control we can copy for the verdict task: a coherent-but-unrelated-lexical control. It also shows that lexical and semantic alignment co-occur, so they must be dissociated by design, not just measured.
- **Limits:** base models only, English dative only, no CIs in the visible text, and the text was truncated at 100k chars (the rest was not read).

### L3. Caveat from the existing literature (SNIPPET only, not re-read)
Şahin et al. (2511.05743, in LITERATURE_EXTRA a5) already showed that label-copy and semantic ICL dissociate under a Hapax mask. That is the main methodological tool for "copying vs understanding" in our setting. Its design (mask tokens with an earlier bigram match) could be applied to the memory line directly: mask the bigrams shared with the current message and see whether the 89% survives.

---

## 2. Minimal-pair mechanistic method: activation patching

### M1. Heimersheim & Nanda, "How to use and interpret activation patching" (arXiv 2404.15255v1) [FULL-HTML via WebFetch]
URL: https://arxiv.org/html/2404.15255

- **§1.3 (protocol):** Choose two similar prompts that differ in one key property, cache activations from the source, overwrite them in the destination, and measure the output change. Repeat across components. This is exactly our F1 minimal pair: "tacit favour" vs "summary favour" differs only in the memory line.
- **§2.3 (noising vs denoising):** Denoising (clean → corrupt) tests **sufficiency**. Noising (corrupt → clean) tests **necessity**. The two are not complements. For F1 we want both: the 0%-prompt activations patched into the 89%-prompt (denoising), and the reverse (noising).
- **§2.6 (prompt choice):** Exploratory work uses narrow corruptions. Confirmatory work uses wide distributions. Test several corruption sets, because results hold only for the prompt distribution tested. This directly argues for a bank of minimal pairs (the planned `shitacit_v1.json` cue-decomposition bank) rather than one pair.
- **§4.1–4.2 (metric):** Prefer logit difference (ACCEPT − REJECT) as the metric. It is roughly linear in the residual stream. Check individual logits, because the metric can move from a drop in the wrong answer alone. Probability and logprob saturate. Our 89% is a first-token rate, which is a discrete metric, so we should also log the continuous logit difference.
- **§3.2 (backup heads):** Backup components can hide importance. A null result from a single-component patch does not mean the component is irrelevant. Use path patching or group ablation.
- **Limits:** conclusions hold only for tested prompts; circuits are sufficiency claims, not minimal sets; negative components are unsolved. The Hydra-effect numbers (≈0.7×/0.3×) are cited from another paper and are UNVERIFIED here.

### M2. Marks et al., "Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models" (arXiv 2403.19647v3; ICLR 2025) [FULL-HTML via WebFetch, first 100k of ~150k chars]
URL: https://arxiv.org/html/2403.19647v3

- **§2 (method):** SAE features as nodes. Attribution patching (first-order Taylor, two forward passes and one backward pass) for the edge scores. Integrated gradients (N = 10) for the nodes where attribution patching underestimates (layer-0 MLP and early residual stream).
- **§3.2 (faithfulness):** Pythia: about 100 SAE nodes explain most performance vs about 1,500 neurons for half. Gemma-2-2B: about 500 nodes vs about 50,000 neurons. The neuron figures come from garbled LaTeX (UNVERIFIED).
- **§4 (Shift):** Remove a circuit's task-irrelevant features and check worst-group accuracy. This is a method to test whether a readout depends on a spurious signal. For F1 it is the right tool to ask whether the 89% depends on a "wording" feature.
- **Relevance:** Gives us a feature-level graph for the favour decision, which could be used for the lexical-vs-semantic question. The SAE-training cost is a real constraint on our compute budget (the paper names it as a limitation). Gemma Scope SAEs do not cover Qwen3-4B, so we would need to train or find our own SAEs. That is consistent with the existing LITERATURE_EXTRA note on transcoders.

---

## 3. Gaps noticed but not read in full (SNIPPET only)

- Reciprocity/cooperation behaviour: arXiv 2605.08060 (memory length in repeated social dilemmas, 7 LLMs, 9 history lengths; "longer visible history can reduce cooperation", attributed to the memory content and not the prompt length). **SNIPPET only.** This matches F1 closely at the behavioural level and should be read in full next iteration.
- arXiv 2605.23949 (direct and indirect reciprocity; a reminder to optimise total payoff raises conditional cooperation). **SNIPPET only.**
- arXiv 2610.23860 (LLM vs human PD under fixed vs shuffled partners; most LLMs show no drop with shuffling). **SNIPPET only.** Relevant to the "reciprocity needs a known partner" question. If the 89% depends on the memory of a *same* partner, shuffling partner identity in the memory line is a direct test.
- arXiv 2604.15267 (CoopEval; cooperation deteriorates when co-players vary). **SNIPPET only.**

---

## 4. Implications for the F1 iteration path (research-side)

1. **The lexical-echo account is plausible but not established.** L1 shows lexical overlap is the strongest predictor of in-context priming in LMs. The F1 wording pair differs in overlap (0.35 vs 0.22). So the 89% vs 0% gap could be lexical. Test it before claiming reciprocity.
2. **Dissociation design (minimal pairs, M1 + L2):** Build a bank with factors: (a) favour semantics present or absent, (b) lexical overlap with the current message high or low (match the 0.35 / 0.22 split), (c) partner identity same or changed, (d) memory line present but unrelated. The existing `shitacit_v1.json` cue-decomposition bank can be split along these axes.
3. **Metric:** log the continuous logit difference (ACCEPT − REJECT) at the verdict token alongside the first-token rate (M1 §4.1). Report both.
4. **Mechanism (only after the behavioural dissociation):** denoising/noising patching of the memory-line span (M1 §2.3), with path patching for the route from the memory tokens to the verdict. Then SAE-feature attribution (M2) if SAEs are affordable. Do not run any GPU job from this agent; this is a plan only.
5. **Compute check:** SAE training is expensive (M2 §8). Prefer patching on residual streams first. Only train SAEs if the patching localises a span.

## 5. What is still open

- No paper found that directly tests a tacit vs explicit reciprocity cue on verdict behaviour in an LM. The published work covers memory existence (Shi), persistence (Sticky Collusion), and structure priming (Jumelet, L2). Wording sensitivity is still the new part, as NOVELTY_CHECK F1 says.
- Jumelet's regression is correlational and the mixed-model fit is marked unconverged (UNVERIFIED impact).
- L2 was truncated at 100k of ~170k chars; its last sections (appendices, Table 3 details) were not read.
- All numbers above come from WebFetch's small-model summaries. None has been checked against the PDF.
