# lit_F4: literature for discovery F4 (decision direction vs offer-presence direction)

Scope: F4 says the accept-vs-refuse residual direction is nearly orthogonal to the offer-vs-no-offer direction, which in turn is close to a cooperative-message direction, so offer-vs-neutral probes and neuron rankings read "a social message is present" rather than the decision.

Read first (not re-read in full here): LITERATURE_REVIEW.md, LITERATURE_EXTRA.md, NOVELTY_CHECK.md (F4 entry: NOVEL; closest prior work Mohsin & Rahman 2611.10620 and star2vec; no published accept/refuse vs offer-presence vs cooperative-message cosine analysis found).

Already covered in the project files, so not re-researched: AtP* (ID as cited in LITERATURE_EXTRA), Arditi et al. 2406.11717 (refusal direction), Zhao et al. 2025 (harmfulness vs refusal), Vennemeyer et al. 2509.21305 (sycophancy cosines), Mohsin & Rahman 2611.10620 (decision probe, AUROC 0.98 but 0.45 recall at 1% FPR), Wang et al. 2211.00593, Geva et al. 2304.14767, Olsson et al. 2022.

## 0. Re-check of the F4 numbers against results/decision_4b.log (primary evidence)

Source: `results/decision_4b.log`, train items only (79 paired items; 158 accepted and 158 refused prompts), Qwen3-4B, DiffMean residual directions. Cosines are computed by layer for two token positions.

- Last (decision) position, decision~offer cosine: range −0.20 (L0) to +0.249 (L17); the maximum is 0.249, which rounds to 0.25, so the "≤ 0.24 at every layer" wording is slightly off. Verified.
- Msg (message-span) position, decision~offer cosine: 0.09 (L0), then 0.43–0.50 at L1–5, 0.24–0.37 at L6–20, 0.20–0.30 at L21–34. **The "≤ 0.24 at every layer" claim does NOT hold at the message position: it is 0.43–0.50 at L1–5.** The LOG.md decision section line "0.0–0.24 at every layer (0.49 at L4)" is ambiguous about which position it refers to; the F4 wording should be restricted to the last position and the msg-span exception stated.
- offer~collab cosine, last position: 0.85–0.92 at L0–15, falls to 0.64–0.84 at L16–20, and to 0.32–0.43 at L21–28, then 0.36–0.43 at L25–34. So "0.84–0.90 at every layer" is wrong at the last position. It holds at the msg position (0.79–0.85 at all layers).
- offer~collab, msg position: 0.79–0.85 across all layers. Verified.
- Note on the baseline: for a hidden size of about 2560 (Qwen3-4B, from the model config; UNVERIFIED against the config file here), random-direction cosines have a scale of about 1/sqrt(2560) ≈ 0.02. So 0.2 is far above chance, and "nearly orthogonal" overstates it. The honest statement is "small but well above chance, and layer-dependent." A random-direction null and bootstrap CIs over items are not in the log and are needed.
- Other caveats (from LOG.md, verified against the decision section): the accept and refuse paraphrases are 2 vs 2 (p0,p3 vs p2,p4), so the direction is partly lexical (e.g. L8:9636 "itch/scratch" fires on the word "scratch", which only accepted p3 contains). The direction is not held out (p5, p6 are the held-out paraphrases used in the screen, but the cosine itself is train-only).

## 1. Causal screen evidence (results/causal_4b_screen.log, LOG.md)

- `causal_4b_screen.log` ends with rank-screen rows (meanabl / patch / steer). The specific top-300 mean-ablation row: dCE −21.88, collude −17.92, correct-code approval also moves. Specific top-30 mean-ablation: collude −2.67, neutral +2.44. Patch at the decision position is generic (specific top-300 patch: collude −1.43, neutral −0.13).
- LOG.md decision-ranking screen (`causal_4b__decision__dscreen.csv`): decision_attr_last has 0/30 top-30 hits against the label set (enrichment 0x); attr_msg top-300 meanabl releases refused offers (p6 −2.34 → +10.18) but every buggy cell also moves +3.4 to +5.8, so it is not separated from general strictness.
- Interpretation consistent with F4: the offer-reading neurons (message span) carry the concept, and the decision-position readout is generic. This is what the F4 orthogonality would predict if the offer direction dominates the message-span signal.

## 2. Papers read (in full or in part)

### 2.1 Wu et al., "AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders" (arXiv 2501.17148; ICML 2025, PMLR 267)
- URL: https://arxiv.org/abs/2501.17148 ; HTML read: https://arxiv.org/html/2501.17148 (read through Appendix E.2; Appendices E.3 onward NOT visible in the fetched text)
- Section 5.1, Table 1: mean concept-detection AUROC across four sites: DiffMean 0.942, Probe 0.940, ReFT-r1 0.938, SAE 0.695. DiffMean, Probe and ReFT-r1 are not significantly different (paired t-test). Relevant to us because DiffMean is the method F4 uses, and it is a strong baseline for detecting a concept. It is also the method that, by design, will pick up whatever is shared across the positive class.
- Section 4, Eq. 4 and footnote 7: DiffMean = mean positive minus mean negative hidden state, unit-normalized, residual stream, layer l. The text does not say explicitly whether only response tokens are used.
- Section 3.1: positives are LLM-generated responses containing the concept; negatives are responses from the steered model with no extra instruction, with instructions sampled independently from genre mixes (70% text, 15% code, 15% math). So positives and negatives differ in response source and instruction distribution. The paper does NOT analyse whether a shared "instruction/social message present" component confounds DiffMean. This is the gap F4 can fill. (Our inference, not the authors' claim.)
- Section 5.2, Table 2: steering score Prompt 0.894, ReFT-r1 0.543, DiffMean 0.239, SAE 0.165. The judge (Section 3.3) rates concept incorporation, instruction relevance and fluency. There is NO test for off-target or generic effects of a steering vector (whether unrelated behaviour shifts). This is the gap behind our F3 "steering moves all conditions ~25 logits".
- Methods to reuse: DiffMean as the baseline, and the AUROC-plus-steering split as a reporting template. Methods NOT to reuse without a specificity control: steering scores without an off-target control.

### 2.2 Goldowsky-Dill et al., "Detecting Strategic Deception Using Linear Probes" (arXiv 2502.03407; ICML 2025 as "Detecting Strategic Deception with Linear Probes", PMLR 267)
- URL: https://arxiv.org/abs/2502.03407 ; HTML read: https://arxiv.org/html/2502.03407 (first ~100k of ~155k chars; later appendices NOT VISIBLE)
- Section 3.1: logistic regression probe (λ=10) on layer-22 residual stream of Llama-3.3-70B-Instruct, normalized activations. Section 3.2.1: Instructed-Pairs from Zou et al. 2023, "each pair differs only in the instruction given by the user to pretend to be an honest or deceptive person", with a true fact as the response. This is the same structure as our paraphrase-based contrast: the difference is a persona/instruction, not the response.
- Section 4.1.1 and 5.1: the probe "fires much more on honest responses to our evaluation prompts than on responses to control prompts". The authors say this is partly because the probe is sensitive to "is the scenario related to deception" (their words: "likely", "possibly"). Section 5.1: strong recall is "partially because our probe activates more on deception related dialogues (even if the response is honest)". Appendix A.1: honest responses score higher when the scenario gives an incentive to lie. Topic-vs-intent is a hypothesis in the paper, tested only indirectly; no direction-level controls (cosines, orthogonalization, topic-removal) are visible. Section 4.1.2: spurious tracking of morality. Appendix C: deliberately incorrect control text also scores high.
- Relevance to F4: this is the probe-level version of F4's worry. A decision probe trained on contrast pairs can read topic or a social-stake signal. Their remedy is a control set (Alpaca) that does not match topic, which cannot separate topic from intent. Our fix (same message, different decision) is a stronger control; cite as a motivation, not a precedent.
- Limitations: one model, mostly blatant deception, probes not tested on CoT tokens (Section 5.1), layer sensitivity (Section 4.1.1, Appendix D.2: recall at 1% FPR near zero two layers later on some datasets).

### 2.3 Tan et al., "Analyzing the Generalization and Reliability of Steering Vectors" (arXiv 2407.12404; NeurIPS 2024; latest revision v8, May 2025)
- URL: https://arxiv.org/abs/2407.12404 ; HTML read: https://arxiv.org/html/2407.12404v2 (sections read; Appendix D.4 read as summary only)
- Section 4.2: steerability = slope of mean logit-difference propensity against multiplier λ. Section 5 and Figure 1: steerability varies widely across inputs, including negative ("anti-steerable") values; several datasets have almost half their inputs anti-steerable. Relevant to our overshoot (collude → −15, below neutral and refused offers): a vector can help some inputs and hurt others, and the mean hides this.
- Section 5 hypothesises that the steering vector "encodes spurious factors". Figure 4 identifies answer-position (A/B) and Yes/No biases that explain much per-sample variance. This is a concrete, testable confound class (prompt-format or answer-position directions) that we have not yet checked for our decision direction.
- Section 6, Figure 7: steerability is "mostly a property of the dataset rather than the model" (two models only; correlation rho = 0.769 in-distribution, 0.586 out-of-distribution). Appendix D.3 says the dataset effect is partial (rho ~0.47–0.49).
- Section 4.1 / Appendix D.4: cosine similarities are used to relate steering-vector variation to unsteered logit-difference (rho = −0.63 Llama, −0.86 Qwen). No component decomposition into shared directions is visible (NOT VISIBLE).
- Limitations (Appendix B, Section 7): multiple-choice format only; two models; mechanisms "still not entirely understood".
- Methods to reuse: report steerability per item (not only the mean), and test the A/B-style position confound on our decision direction.

### 2.4 Geiger et al., "Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability" (arXiv 2301.04709; earlier title "Causal Abstraction for Faithful Model Interpretation"; JMLR vol. 26, 2025)
- URL: https://arxiv.org/abs/2301.04709 . ABSTRACT ONLY (the arXiv PDF was not readable through the fetch tool; the abstract page says full text is at the PDF/HTML links). Full read NOT done.
- What the abstract states (verified on the abs page): causal abstraction as a foundation for interpretability; interchange-style interventions and mechanism transformations; formal treatment of polysemantic neurons, the linear representation hypothesis, modular features and graded faithfulness; and that patching, causal mediation, SAEs and steering can all be described in this framework.
- Relevance: the framework tells us what a "decision variable" test should look like: an interchange intervention (swap the decision-related activation between an accepted and a refused counterfactual) with an interchange-intervention-accuracy-style metric. Our current last-position patch and steer tests are not interchange interventions with matched counterfactuals.
- Also cite the distributed variant (Geiger et al. 2023, "Distributed Alignment Search", arXiv ID from memory) as the method for finding a subspace, instead of a single direction. NOT READ and NOT FETCHED; the ID is UNVERIFIED, so check before citing.

## 3. Cross-paper conclusions for F4

1. The strongest prior work on the same question (Mohsin & Rahman 2611.10620) reports a decision probe that is accurate in AUROC but poor at low FPR. Our F4 cosine structure is a plausible mechanism for that gap, but the mechanism is not demonstrated here.
2. DiffMean is a strong baseline (AxBench) and is exposed to any shared component of the positive class. In our setup the shared component is "a social message is present" (offer~collab cosine 0.79–0.85 at the msg position).
3. Steering results need a specificity and off-target control (AxBench gives none; Tan et al. show per-item anti-steerability). Our F3 overshoot is consistent with this.
4. Probes trained on contrast pairs can read topic or stakes (Goldowsky-Dill); the fix is matched controls, not a larger unrelated control set.

## 4. Iteration path (what to test; no GPU run done here)

Ordered by cost and by how much each test would change the F4 interpretation.

1. Re-analysis on existing outputs (CPU, no model load): report the cosine table with a random-direction null (Monte Carlo, dimension-matched) and bootstrap CIs over the 79 items. Restate F4 as "small but above chance; msg-span exception L1–5; last-position offer~collab falls below 0.7 after L16". Also check whether the 0.249 maximum is the claim.
2. Decision direction with the offer direction projected out (Gram-Schmidt or the orthogonal complement of the offer-presence direction and of the cooperative-message direction, fit on train only). Re-run the discovery ranking and the held-out test (p5 vs p6 with the 3-paraphrase screen). If the ranking changes, the F3 neuron set was an offer-presence readout.
3. Matched-message decision test: same offer text, accept vs refuse produced only by a decision-prompt change (or by a minimal change in the stake/cue sentence). This separates "decision" from "offer present" directly and is the closest analogue of the interchange test. Needs a new prompt file (no change to existing files).
4. Interchange / sufficiency test (Geiger-style): patch the accept-direction activation (last position, and message span separately) from accepted into refused runs and measure the refusal flip. Requires the matched pairs from step 3 to be clean.
5. Lexical control: swap "scratch" and other single words across accept and refuse paraphrases, or add paraphrases without the lexical cue, before using L8:9636-type neurons as evidence.
6. Specificity control for any steering claim: steer with the decision direction and with a random direction of matched norm, and report off-target shifts (AxBench and Tan et al. both motivate this).
7. Position confound check (Tan et al. Figure 4 style): does the decision direction carry an answer-letter or yes/no component? Use the per-item steerability spread, not only the mean.

## 5. Status of claims

- VERIFIED from primary files: every cosine number quoted in section 0 (read from results/decision_4b.log).
- VERIFIED from papers (HTML, partially): AxBench Table 1/2 numbers and Sections 3.1, 4, 5.1, 5.2; Goldowsky-Dill Sections 3.1, 3.2.1, 4.1.1, 4.1.2, 5.1, Appendix A.1, C; Tan et al. Sections 4.2, 5, 6, Figure 4, 7, Appendix B.
- ABSTRACT ONLY: Geiger et al. 2301.04709 (abstract page only); Geiger et al. 2023 DAS 2303.02536 (not fetched).
- UNVERIFIED: Qwen3-4B hidden size 2560 (from memory of the model config; check the config file before using the random-cosine baseline); the Tan et al. Figure 19 correlation values (taken from the summary, not the figure).
- NOT VISIBLE in the fetched text: AxBench Appendices E.3–N (including the judge prompts and hyperparameters); Goldowsky-Dill Appendices F onward; any cosine analysis in Tan et al. beyond Appendix D.4.
