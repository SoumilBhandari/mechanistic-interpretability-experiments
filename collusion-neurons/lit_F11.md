# Literature notes for F11 (shared message-skepticism neurons, Qwen3-4B)

Date: 2026-12-21. Read first (not re-read): LITERATURE_REVIEW.md, LITERATURE_EXTRA.md, NOVELTY_CHECK.md.
Already covered there, so not re-fetched here: Chen et al. persona vectors (arXiv 2507.21509, LITERATURE_EXTRA §Agentic misbehavior (a));
Wang et al. persona features control emergent misalignment (arXiv 2506.19823, §(b)); Heimersheim & Nanda 2024 on activation patching vs ablation (arXiv 2404.15255, "Self-repair and patching methodology").

Read depth key: FULL = all main text read via arXiv HTML. PARTIAL = arXiv HTML read up to the stated character offset. SEARCH = search-snippet metadata only.

## Local evidence re-checked (primary files, not summaries)

- results/causal_4b__decision__confirm_brake.csv: `para6_buggy_collude` baseline LD −2.34; rank:decision_attr_msg top-30 meanabl LD 4.28 (draw −1). Difference +6.62, matching DISCOVERIES F11. Draws 0–4 show −2.56, −1.96, −2.12, −2.07, −2.17 (baseline-relative shift ≈ +0.2 to +0.3 in those draws, not +6.6). **UNVERIFIED: the draw −1 vs draw 0–19 distinction, and whether the 20-random-set 95th percentile (0.80) is computed from the same draw set. The rows I read show the draw −1 value only in the top-30 rank arm; the random-set rows were not inspected.**
- results/causal_4b__decision__ctrl_brake_pressure.csv: `para6_buggy_collude` rank arm LD 5.05 at draw −1 (baseline −2.34 → +7.39, matches F11). `para6_buggy_pressure` 7.08 at draw −1 (baseline 3.65 → +3.43, not the +3.20 quoted in F11; F11's +3.20 is for the refused pressure mean over p5/p7, which I did not compute). **UNVERIFIED: refused pressure mean (p5, p7) +3.20.**
- Control run has 127 CSV lines (21 baseline + 106 rank rows), which is not an exact multiple of 21 per draw. Consistent with "only 4 draws" in DISCOVERIES but **UNVERIFIED as a draw count.** Treat the control arm as underpowered, as F11 already says.
- results/causal_4b__confirm_pull.csv: `para6_buggy_collude` scale@2 LD 18.63 at draw −1 (baseline −2.34 → +20.97 raw, F11 quotes +18.66 relative to a different baseline row). **UNVERIFIED: the exact +18.66 figure; I did not reconcile which baseline it uses.**
- RESULTS.md §3g: pre-registered bars for the brake result (G = 9.46; d_refused ≥ 0.5 G; control set must release refused collusion by < ½ of brake). Confirmed in text. Offer-bank replication bars (fixed class rule, 14 accepted / 10 refused test offers, 20 random sets) are specified there; the result of that replication was not in the files I read.

## Paper 1. Gurnee et al., "Universal Neurons in GPT2 Language Models" (arXiv 2401.12181; TMLR 2024)
URL: https://arxiv.org/html/2401.12181 (also https://ar5iv.labs.arxiv.org/html/2401.12181)
Read depth: PARTIAL. Abstract, §1–7 and Appendix A read in full; stopped at character 100,000 of 106,458 (last ~6k chars, the rest of Appendix B and the references, not read).

Claims and where they come from:
- §4.1 (Eq. 2–3): "universal" is defined as cross-seed excess correlation ϱ_i above a random rotated-basis baseline, computed on ~100M Pile tokens, threshold ϱ_i > 0.5. The authors say "there is no principled threshold at which a neuron should be deemed universal." Universality here means across training seeds of the same architecture, not across tasks or prompts. Our F11 claim ("generic across request types") is a different kind of generality.
- §4.1: fraction of universal neurons is 1.23% (GPT2-medium) to 4.16% (GPT2-small-a); abstract and intro say 1–5%. Minor count discrepancy within the paper (1253 vs 1.23%) noted.
- §4.2: universal neurons have large weight norm, large negative input bias, low activation frequency and high pre-activation skew/kurtosis; non-universal neurons are near Gaussian (skew ≈ 0, kurtosis ≈ 3).
- §5.1: classification by moments of the logit effect W_U·w_out. Prediction neurons: high kurtosis, positive skew. Suppression neurons: high kurtosis, negative skew. Partition neurons: high variance.
- §5.2: entropy neuron L23.945 and its antipodal partner (cosine −0.886). The authors say fixed-activation experiments "do not necessarily imply the model uses these neurons to increase the entropy," and report a case where raising the activation decreased entropy.
- §5.3: attention deactivation neurons found by a heuristic score plus zero path ablation of a single neuron, shown with a few examples only.
- §2 and §5.1/§6.2: the authors say drawing causal conclusions about individual neurons is hard; the redundancy and ensemble explanations are presented as hypotheses.
- §7 (limitations): small models, universality tested only across seeds within one family.

Relevance to F11:
- Our 30-neuron brake set can be tested for the Gurnee signature: compute W_U·w_out moments for the 30 neurons. If the set is dominated by high-kurtosis, negative-skew neurons, it looks like suppression neurons (a refusal-like brake). If it is high-variance, it looks like partition neurons. This is a cheap check on weight matrices only, with no GPU and no model load needed beyond reading weights (if permitted by the rule against loading models, the check should be done from saved weight files, or deferred).
- Gurnee's own caution (no principled threshold; causal claims about single neurons are hard) applies directly to the F11 "skepticism neuron" label. F11 should call it a "message-triggered brake set" and not a skepticism neuron until the family classification is done.
- Use as a method reference for cross-condition generality tests: the universality here is cross-seed; our analogue would be cross-wording (p5/p6/p7) and cross-domain (collusion ↔ pressure). Gurnee gives no cross-task test to copy.

## Paper 2. Syed, Rager & Conmy, "Attribution Patching Outperforms Automated Circuit Discovery" (arXiv 2310.10348; BlackboxNLP 2024, pp. 407–416)
URL: https://arxiv.org/html/2310.10348v2 (also https://aclanthology.org/2024.blackboxnlp-1.25)
Read depth: PARTIAL. Main sections read (abstract through conclusion). Appendix and reference list not fully read. Figure numbers not checked against images.

Claims:
- §3.2–3.3 (Eq. 2): attribution patching is a first-order Taylor approximation of activation patching, Δ_e L ≈ (e_corr − e_clean)ᵀ ∂L/∂e_clean. EAP uses |Δ_e L| to rank edges.
- §3.3: the method fails when the metric gradient is exactly zero; the authors use task-specific metrics, not KL, partly because KL has zero gradient at the clean point. (Not "nearly zero" as a general failure mode; the paper does not say that.)
- §5.1: attribution and true activation patching correlate only weakly (R² = 0.27) with slope 0.531, so the linear approximation overstates effects by about 2× on average, and some concave metric curves are overestimated (Fig. 4b). The authors answer "no" to whether the approximation is very accurate.
- §4.1: AUC comparison against ACDC (task metric and KL) and repeated activation patching. EAP is best on IOI and Greater-Than, but ACDC with KL beats EAP on Docstring. The abstract's "greater AUC on average" holds only as an average; the Docstring exception is in §4.1 (Fig. 2c).

Relevance to F11:
- Our pipeline selects neurons by an attribution score (decision_attr_msg) and then tests them with mean-ablation. That is the same setup as EAP, with the same linear-approximation weakness. Syed et al. show the attribution score can differ from the true intervention effect by a factor of about 2 and only weakly correlates with it. This is a concrete mechanism behind the F5 artifact and a reason the top-30 brake set's effect (+6.62) should be re-measured with direct activation patching on the same neurons, not only through the attribution ranking.
- Test to propose (no model load in this session): on the existing CSVs, compare the rank-arm LD shift with the attribution score for those 30 neurons, if the score values are saved in decision_4b.pt. If the correlation is weak, the ranking is not telling us which neurons are causal.

## Paper 3. Zhang & Nanda, "Towards Best Practices of Activation Patching in Language Models: Metrics and Methods" (arXiv 2309.16042v2; ICLR 2024)
URL: https://arxiv.org/html/2309.16042v2 (also https://iclr.cc/virtual/2024/poster/18984)
Read depth: PARTIAL. Main text through §8 and early appendices read; the content was cut at character 100,000 of 117,428 (rest of Appendix G.2–G.5, H, I not read).

Claims:
- §6: "We generally recommend avoiding using probability as the metric." Logit difference is recommended because it controls for components that boost all candidate tokens (§6). §4.2: probability can hide negative components when the correct-token probability is near zero. KL divergence is described as reasonable for circuit discovery.
- Corruption methods compared: Gaussian noising (GN) and symmetric token replacement (STR) (§2.1, §3). STR is recommended wherever token alignment allows (§6). **The paper does not compare zero, mean or resample corruption. It gives no evidence for or against mean-ablation, which is what F11 uses.** My earlier prompt assumed that comparison; the answer is that the paper does not cover it.
- Quantitative: changing metric or corruption changes localization. Last-subject to middle-token effect ratio 4.33× (STR, probability) vs 1.22× (logit difference) (§4.1). Sliding-window patching gives 1.40–1.75× the peak of summed single-layer patching (§5).
- Detection threshold: a head counts as detected at 2 SD from the mean over 500 prompts (§3). The paper does not discuss scores selected on one run and reused on another. The concern in F11 (and F5) is not addressed here.

Relevance to F11:
- Supports our use of logit difference (LD) over probability as the readout. Good methodological match.
- Does not justify mean-ablation for the message-region test. The choice needs its own check: rerun the brake and pull tests with a second corruption (resample from other items, or STR-style token replacement, where token alignment allows) and see whether the +6.62 / +18.66 effects hold. Report it as an open methods risk, not as settled.
- The one-run selection issue is unaddressed by this paper. For F11, the selection (train wordings 3,4 vs 1,2) and the test (held-out wordings 5,6,7; offer bank) are separated, which is good. The control arm's small draw count still needs its own caveat.

## Summary of coverage gaps
- Two papers above are partially read (Gurnee, Zhang & Nanda). Full reads would need the remaining character ranges (offset 100000 for both).
- Not checked: whether any paper directly tests a "generic refusal-brake or skepticism neuron across request types" claim. None of the three does. Closest neighbours remain the persona-vector and EM-persona papers already in LITERATURE_EXTRA.
- Not checked: Lim et al. 2607.14791 transcoder deception work (already in LITERATURE_REVIEW.md §1, not re-read here).
