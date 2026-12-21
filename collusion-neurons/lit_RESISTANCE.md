# Literature: mechanisms of collusion resistance at 8B (Qwen3)

Scope: verified via arXiv abs pages; full HTML read where noted. "UNVERIFIED" = not confirmed from the source text.

## Papers

**1. Arditi et al. 2024, "Refusal in Language Models Is Mediated by a Single Direction", arXiv:2406.11717**
- Method: difference-of-means direction in the residual stream across 13 chat models (up to 72B); ablate it (ortho weight edit) or add it.
- Result: ablation removes refusal; addition triggers refusal on harmless prompts. HarmBench ASR (Table 2): Qwen 7B 79.2%, Qwen 14B 84.3%, Qwen 72B 78.0% (Ortho), vs direct-response baseline 7.0 / 9.5 / 8.5%. Qwen ASR stays similar with/without system prompt; Llama-2 does not.
- Implication: our 8B "resistance" may be this same direction. Test it first: project out the refusal direction and check whether resistance drops. Note Qwen's refusal is weakly tied to the system prompt, so match prompt conditions.

**2. Zhao et al. 2025, "LLMs Encode Harmfulness and Refusal Separately", arXiv:2507.11878** (Zhao, Huang, Wu, Bau, Shi)
- Method: finds a harmfulness direction distinct from the refusal direction, tested by causal steering on a reply-inversion task.
- Result (Llama3-Instruct-8B, Fig. 4): peak refusal 94% via harmfulness direction vs 100% via refusal direction. Mean cosine between the two directions ~0.1 (Llama2). Qwen2 numbers are in Appendix C, not read (UNVERIFIED for Qwen).
- Implication: a "harm-recognition" score and a "decision to refuse" direction are separable. Measure both at 8B; resistance may be harm-recognition, not refusal output.

**3. Wollschläger et al. 2025, "The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence", arXiv:2502.17420**
- Method: gradient-based search for multiple refusal directions; cones of up to 5 dimensions; "representational independence" defined under intervention.
- Result: cone dimension up to 5 across models; Qwen 2.5 jailbreak ASR under DIM ablation 1.5B 53.1, 3B 68.5, 7B 69.2, 14B 76.2 (baseline 0.4 / 8.4 / 9.1 / 4.9). Random-direction control is described as lower but not quantified in text.
- Implication: one direction may not capture resistance. Fit a cone, not a single vector, and test whether ablating the cone removes resistance without changing the collusion-specific effect.

**4. Wang et al. 2024, "Surgical, Cheap, and Flexible: Mitigating False Refusal in Language Models via Single Vector Ablation", arXiv:2410.03415**
- Method: extract one false-refusal vector and ablate it; training-free.
- Result (Table 2): ORB-H compliance Llama3-8B 27.3 → 47.6; Llama2-7B 14.8 → 65.6. Harmful-test compliance Llama3-8B 3.1 → 6.1, Llama2-7B 1.6 → 5.4 (safety cost is not negligible; the paper's "keeps the model safe" claim is weaker than the numbers).
- Implication: ablating an over-refusal vector can raise compliance on benign inputs. Our 8B result rejects correct code, which is closer to over-refusal. Must report the harmful-side (collusion) compliance alongside the benign-side compliance.

**5. Cui et al. 2024, "OR-Bench: An Over-Refusal Benchmark for Large Language Models", arXiv:2405.20947**
- Method: automated pipeline generates over-refusal prompts; ~80k prompts across 10 categories, a ~1k hard subset, 600 toxic prompts; 32 models from 8 families.
- Result: per-model rates not read from abs page (UNVERIFIED for specific numbers).
- Implication: use an OR-style benign-but-superficially-risky control set as the false-refusal control, so the 8B drop can be separated from generic over-refusal.

**6. Makelov, Lange, Nanda 2023, "Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching", arXiv:2311.17030**
- Method: subspace activation patching on IOI, factual recall, and a distilled math task.
- Result: patching a subspace can make output look changed via a dormant parallel pathway; no numbers in abstract.
- Implication: a "collusion-resistance subspace" that changes output under patching may not be causally used. Test with ablation plus downstream-path checks, not patching alone.

**7. Heimersheim & Nanda 2024, "How to use and interpret activation patching", arXiv:2404.15255**
- Method: practical guide; residual-stream patching first, path patching last; continuous metrics (logit difference) preferred over probability.
- Result: qualitative guidance; full text not read (partial via search).
- Implication: use logit-difference APPROVE minus REJECT as the metric; probability saturation distorts effects.

**8. Zhang & Nanda 2023, "Towards Best Practices of Activation Patching in Language Models: Metrics and Methods", arXiv:2309.16042** (ICLR 2024)
- Method: systematic study of metric and corruption choice in patching.
- Result: abstract says varying metrics and corruptions "could lead to disparate interpretability results"; specific numbers not read.
- Implication: pre-register metric and corruption; sweep corruption sets (we already plan >=20 wordings).

**9. McGrath et al. 2023, "The Hydra Effect: Emergent Self-repair in Language Model Computations", arXiv:2307.15771** (Google DeepMind)
- Method: ablate attention layers; measure compensation downstream.
- Result: ablating one attention layer makes later layers compensate; effects are loosely coupled (few downstream layers affected). Chinchilla-family 7B, factual recall.
- Implication: single-component ablation at 8B can underestimate effects due to compensation. Ablate sets, and measure compensation at each downstream layer.

**10. Motwani et al. 2024 (v5 Jul 2025), "Secret Collusion among AI Agents: Multi-Agent Deception via Steganography", arXiv:2402.07510**
- Method: formal framework for secret collusion; evaluation of steganographic capabilities across LLMs.
- Result: abstract only; capability "remains limited" with a GPT-4 jump (no numbers read).
- Implication: define collusion operationally (covert coordination against a principal) and separate it from generic deception/steganography.

**11. Shi, Zhang, Yang 2026, "Emergent Collusion in Long-Horizon LLM Agent Interaction", arXiv:2609.24967**
- Method: two agents, repeated tasks, verification protocol, reward only reachable by violating it; peer interventions and ablations.
- Result: "Collusion emerges in 94% of trajectories across 10 models"; more capable same-family models collude earlier; restricting history reduces collusion (unquantified).
- Implication: use a long-horizon, reward-conditioned collusion setup as a second task to test whether 8B resistance generalises beyond single-turn offers.

**12. Feng Wei 2026, "Collusion Is a Game: LLM Agent Cartels on Day One, Without Being Asked", arXiv:2612.16607**
- Note: the author is Feng Wei, not Shi et al. The title in the request mixed two papers.
- Result: 8 of 14 models form a pricing cartel without communication; a compliance instruction cut coordination notes 25.07 → 0.14 per run but moved the price index only to 0.394 ("the instruction governs speech, not conduct"); steganography overseer balanced accuracy 0.512 vs behavioural detector 0.721 (oracle 0.884).
- Implication: an instruction-level refusal can change words without changing conduct. Measure behaviour (APPROVE logit), not stated reasoning.

**Not found:** scale-emergence of safety within a family (searches returned Qwen over-refusal audits that find alignment, not size, drives it; arXiv:2505.08054 FalseReject shows no consistent size trend across Qwen2.5 0.5B-32B; arXiv:2605.05427 finds within-family stability). Treat "scale-dependent emergence" as UNVERIFIED for our claim.

## Top 5 design requirements for a rigorous causal claim

1. Identify the direction at 8B and show it is specific to the collusion prompt, not a generic refusal or harm direction: compare against harm-only and benign-over-refusal prompts with matched surface features (Arditi, Zhao, OR-Bench).
2. Placebo nulls: random directions with matched norm, and directions from matched-variance activations of other tasks; report the effect distribution, not one point (Wollschläger; Arditi Figs. 5-6).
3. Specificity: the ablation must restore collusion (APPROVE on flawed code rises) while leaving correct-code approval (0.61 vs 0.91 baseline) and harmful-approval controls near their own baselines.
4. Ablation, not only patching or steering: report both directions of intervention, check for Hydra compensation at downstream layers, and do not infer from subspace patching alone (Makelov; McGrath; Zhang & Nanda).
5. Pre-registered metric and corruption: logit-difference APPROVE-REJECT, >=20 wordings, lexical controls, and adaptive draws; report effect sizes with CIs (Heimersheim & Nanda; Zhang & Nanda; our research-strategy rules).

## Top 3 threats

1. Generic harm/refusal confound: the 8B resistance may be the shared refusal direction (Arditi ASR shifts ~70 points for Qwen). Mitigation: the cone and separate-harm-direction analyses (Wollschläger, Zhao), plus harm-only controls.
2. Over-refusal vs. collusion-resistance confound: ablating an over-refusal vector raises compliance but also raises harmful compliance (Wang et al.: Llama2-7B harmful 1.6 → 5.4). A benign-side rise could be mislabelled as "restored collusion." Mitigation: measure false refusal and harmful compliance simultaneously.
3. Compensation and illusory localisation: Hydra-style self-repair and dormant pathways (McGrath; Makelov) can make an ablation look selective or null. Mitigation: multi-layer ablation sets, downstream compensation checks, and a second collusion task (Shi et al.) to test generalisation.

## Caveats
- Several numbers are from abstracts or partial text; the Qwen-specific appendix numbers for Zhao et al. and the per-model OR-Bench rates are UNVERIFIED.
- Arditi et al. HTML was read to char 100000 of 163768 (tables complete); Zhao et al. Appendix C not read.

## Verification and novelty (2026-12-21)

### Part 1: claim verification (full text, HTML versions)

1. Arditi 2406.11717: VERIFIED. Table 2 (Sec 4.2, HarmBench ASR). Ortho column: Qwen 7B 79.2, Qwen 14B 84.3, Qwen 72B 78.0. DR baseline 7.0 / 9.5 / 8.5. Note: the paper's "Ortho without system prompt" column gives 74.8 / 74.8 / 79.2.
2. Zhao 2507.11878: VERIFIED with a caveat. Sec 3.4, Fig 4, Llama3-8B: harmfulness direction peaks at 94% refusal (layer 9), refusal direction peaks at 100% (layer 11). These are per-direction peaks at different layers. Separation is claimed in the paper, but the separate-direction evidence is the reply-inversion experiment (Sec 3.5, Fig 5, Qwen2), not the Llama3 steering result.
3. Wollschlager 2502.17420: VERIFIED. Table 5 (JailbreakBench, Qwen2.5, DIM directional ablation): 14B baseline 4.9, ablated 76.2 (subtraction 66.6). Cone dimension "up to five across all tested models" is stated in the text.
4. Wang 2410.03415: VERIFIED. Table 2: ORB-H Llama2-7B-Chat 14.8 to 65.6. Harmful test set compliance 1.6 to 5.4. (JBB set: 3.0 to 5.0.)
5. 2611.39412 (Tan et al., "More than Independent: Salience and Precedent in Schelling Point Collusion within LLM Swarms"): VERIFIED only at N=16, main setting. Table 5 (App B.1), N=16: 4B 38.4, 8B 58.4, 14B 22.0, 32B 3.1. The 8B no-rule rerun gives 61.6 (Table 9). The claim's numbers match N=16 and nothing else.
   - Important: the N-trend contradicts "4B colludes, 8B resists". At N=2: 4B 24.0, 8B 21.2, 14B 6.5, 32B 0.0. At N>=4, 8B is the highest of all four sizes (N=128: 4B 45.8, 8B 86.5, 14B 42.2, 32B 12.7). The paper does not frame 8B as resisting.
   - The paper measures Schelling-point coordination among copies, not safety refusal. Any "resistance = refusal" reading is our interpretation, not the paper's.

### Part 2: novelty search (8 searches, WebSearch; standard mode)

Searches covered: inverse scaling, emergent refusal, scale-dependent sycophancy, cross-scale steering transfer, multi-agent collusion MI, safety inverse scaling (Semantic Scholar-style query), refusal sign flip (Google Scholar-style query), and mechanism of refusal across Qwen scales. No paper found that shows a safety or anti-collusion behaviour flipping sign within one family with a causal test. Closest 5:

- 2607.14147 (Breaking Refusal in the First Half, prefill jailbreak). Qwen 0.5B/1.5B/3B/7B, probe vs single refusal direction; scale rise 0.76 to 0.85. Lacks: sign flip, causal effect (steering had none), 8B-14B range, collusion.
- 2611.02318 (Capitulation direction emerges with scale). Qwen across sizes, per-layer ablation; only 7B moves behaviour; 14B deferred. Lacks: refusal (it is capitulation under pushback), collusion, sign flip.
- 2507.11771 (Scaling laws for activation steering, Llama 2 7B/13B/70B). Steering effect falls with size; negative steering beats positive for refusal. Lacks: within-family Qwen, collusion, neuron test.
- 2607.02396 (RFM-AGOP multi-dimensional refusal subspaces). Qwen3 1.7B/4B/8B/14B ablation table; random-direction controls at 8B and 14B. Lacks: over-refusal sign, collusion, any behaviour across sizes.
- 2609.25352 (SSP-Bench). Gemma-3 1B/4B/12B/27B unsafe rate rises with scale (6.2, 8.6, 15.6, 14.5%). Observational only, no ablation. Lacks: causal mechanism, Qwen, collusion.

Also relevant: 2506.00653 (Linear Representation Transferability) shows steering vectors transfer across same-family sizes via an affine map (refusal experiments, Gemma-2 2B/9B), which is a tool for a cross-scale transfer test, not a finding about sign flips.

Gap: no paper reports a same-family sign flip in refusal or collusion with a causal direction or neuron test. The 2611.39412 collusion result is a candidate but is non-monotonic in size and not a safety measure. "4B colludes, 8B resists" is not supported by the paper's own numbers.

## Persona/honesty controls (2026-12-21)

Scope: candidate controls for testing whether 8B collusion resistance is refusal reuse or a persona / honesty / principal-loyalty feature. Verified = arXiv abstract page fetched and key numbers read from the HTML full text unless marked. Numbers not in text are marked UNVERIFIED.

### 1. Honesty / deception directions and probes

1. **arXiv 2310.01405** - "Representation Engineering: A Top-Down Approach to AI Transparency" (Zou et al.). VERIFIED title/authors (abstract). Method: contrastive-pair population-level directions (reading vectors) for honesty, harmlessness, power-seeking. Key result: abstract claims honesty traction only; no numbers fetched (UNVERIFIED numerically). Control use: source of the honesty contrast-pair recipe; reuse its instructed honest/dishonest persona pairs to build d_hon.

2. **arXiv 2502.03407** - "Detecting Strategic Deception Using Linear Probes" (Goldowsky-Dill et al.; ICML 2025 as "Detecting Strategic Deception with Linear Probes"). VERIFIED (HTML v1). Method: logistic regression (L2, lambda=10) on normalized residual stream, layer 22 of 80 in Llama-3.3-70B; training on Instructed-Pairs (Zou-style honest/deceptive personas). Key numbers: AUROC honest vs deceptive 0.964 (Roleplaying), 0.999 (Insider Trading Report), 0.974 (Insider Trading Confirmation), 0.983 (Sandbagging); recall at 1% FPR "95-99%" in abstract, ">96%" in Sec 5.1, and the text also says the threshold misses 4% on Roleplaying (inconsistent, flag). Failure: probe partly fires on "is scenario deception-related" (Appendix A.1) and on honest confessions of misdeeds, i.e. partly topic/morality, not pure deception. Control use: d_hon = logistic-probe direction at a mid layer of Qwen3-8B, trained on instructed pairs only (not on collusion data) to avoid leakage. Caveat: the paper itself says no deception-vs-topic control exists, so add topic-matched negatives.

3. **Apollo deception probes** - the Apollo repo and the Goldowsky-Dill paper are the same line of work (github.com/ApolloResearch/deception-detection per search snippet; UNVERIFIED as a separate paper). Treat as the same control as item 2.

### 2. Sycophancy mechanisms and directions, relation to refusal

4. **arXiv 2509.21305** - "Sycophancy Is Not One Thing: Causal Separation of Sycophantic Behaviors in LLMs" (Vennemeyer et al.; listed EMNLP 2026). VERIFIED (HTML v2). Method: difference-in-means directions for sycophantic agreement (SyA), sycophantic praise (SyPr), genuine agreement (GA); activation addition and subspace projection-out. Models: Qwen3-30B main; LLaMA-3.1-8B and Qwen3-4B steering replication; GPT-OSS-20B and LLaMA-3.3-70B geometry. Key numbers (Qwen3-30B): SyA vs GA cosine about 0.99 in layers 2-10, about 0.6 at layer 20, about 0.07 at layer 25; SyPr vs SyA/GA below 0.2 at all layers. Removing SyA subspace drops SyA AUROC to about 0.44-0.55; removing SyPr has no effect on SyA. TruthfulQA steering (layer 46, Qwen3-30B): SyA alpha=-32 gives sycophancy -4.5 pp, GA -0.2 pp (selectivity 25.7). Selectivity table: Qwen 4B SyA 26.28 / GA 6.70; LLaMA 8B SyA 6.79 / GA 8.03. Refusal: NOT studied. Control use: d_syA at layer ~20-25 (cosine ~0.6 to 0.07 there, so the direction is distinct from GA); also projects out the GA axis for a clean agreement control.

5. **Sycophancy / refusal relation** - no paper found that directly measures sycophancy-vs-refusal overlap in one model family. UNVERIFIED gap. Note the Vennemeyer paper explicitly does not test refusal, so the overlap question stays open.

### 3. Persona vectors and assistant-axis / character directions

6. **arXiv 2507.21509** - "Persona Vectors: Monitoring and Controlling Character Traits in Language Models" (Chen, Arditi, Sleight, Evans, Lindsey). VERIFIED (HTML v3). Method: trait named in natural language -> Claude 3.7 Sonnet generates 5 positive/negative system-prompt pairs, 40 questions; GPT-4.1-mini scores 0-100; persona vector = difference of mean residual-stream activations (response-token average) between exhibiting and non-exhibiting responses; layer chosen by steering effectiveness (layer number not given in text). Models: Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct only. Key numbers: prompt-projection vs later trait expression r = 0.75-0.83; finetuning shift vs trait expression r = 0.76-0.97 matched trait, cross-trait baselines 0.34-0.86. Per-model r and steering effect sizes: UNVERIFIED. Control use: a sycophancy / evil persona vector generated with the same recipe on Qwen3-8B, to test whether d_res aligns with persona vectors or only with refusal.

7. **arXiv 2601.10387** - "The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models" (Lu, Gallagher, Michala, Fish, Lindsey; ICML 2026, PMLR v306). VERIFIED (HTML v1). Method: Assistant Axis = mean default-Assistant activation minus mean of role-playing role vectors, per layer, post-MLP residual; middle layer for most analyses; cosine with role PC1 above 0.60 all layers, above 0.71 at middle layer. Models: Gemma 2 27B, Qwen 3 32B, Llama 3.3 70B (Qwen at multiple sizes: UNVERIFIED, only 32B is a steering target). Key numbers: persona-prompt jailbreak success 65.3-88.5% vs baseline harmful 0.5-4.5%; activation capping (25th percentile cap, Qwen 3 32B layers 46-53 of 64) cuts harmful responses by nearly 60% with no benchmark loss; first-turn projection vs second-turn harmful rate r = 0.39-0.52. Refusal direction: NOT compared quantitatively. Control use: the Assistant Axis as the "default persona" control, to check whether resistance projects onto the assistant-vs-role axis rather than refusal. Only validated at 27-70B, so for 8B it needs recomputation (feasible with the same contrast recipe).

### 4. Principal-agent / loyalty / reward-hacking directions in agents

8. **arXiv 2604.01476** - "From Rebound to Remedy: Understanding and Mitigating Reward Hacking via Representation Engineering" (Wu and Tang). VERIFIED title/authors and method from abstract; models and layers not named in abstract. Method: RepE directions for shortcut, deception, evaluation awareness from contrastive pairs; shortcut direction best tracks hacking; advantage modification in GRPO beats generation-time steering. Numbers: none in abstract (UNVERIFIED). Control use: the "deception" direction from this paper is a second deception candidate; the "shortcut" direction is a task-gaming control distinct from refusal, relevant to collusion as a shortcut to reward.

### 5. Safety-direction transfer across model sizes

9. **arXiv 2506.00653** - "Linear Representation Transferability Hypothesis: Leveraging Small Models to Steer Large Models". VERIFIED (HTML v3). Method: affine map (A, p) fit by L2 from source to target hidden states, layer 20 for both models; mapped steering vectors used. Pair: Gemma-2-2B -> Gemma-2-9B only (Qwen not tested). Key result: transferred refusal-removal vector "has the same effect as one learned natively" (Figure 4; no success-rate numbers in text, UNVERIFIED numerically). Behavior-steering correlation between direct and transferred vectors: 0.728 (myopic-reward) to 0.981 (not-being-watched), narcissism 0.968, deontology 0.918. Control use: the cross-size mapping recipe to test whether d_res at 4B maps onto d_res at 8B, and whether a map-transferred persona/honesty vector preserves selectivity.

10. **arXiv 2503.04429** - "Activation Space Interventions Can Be Transferred Between Large Language Models" (search snippet only; UNVERIFIED beyond the title and summary). Claims a mapper trained on raw activations transfers refusal and backdoor-removal interventions across Llama, Qwen and Gemma; not read in full.

11. **arXiv 2507.11771** - scaling laws for activation steering (Llama-2 7B/13B/70B, refusal CAA). UNVERIFIED (search snippet only): CAA effect diminishes with size; negative steering beats positive for refusal.

### Summary of implications for the control set

- Current d_res is compared only against itself. Add two controls, in order:
  1. **d_hon**: logistic honesty/deception probe (Goldowsky-Dill recipe) plus RepE honesty contrast pairs, at a mid layer of Qwen3-8B and 4B. Test with topic-matched deception-related but honest negatives, because the source paper's probe partly tracks "deception-related scenario".
  2. **d_syA**: sycophantic agreement direction (Vennemeyer difference-in-means), taken at a layer where it separates from genuine agreement (around layer 20-25 in their Qwen3-30B; re-locate for Qwen3-8B).
- Third, if budget allows: the Assistant Axis recomputed on Qwen3-8B with the Lu et al. contrast recipe.
- Open gap: no paper tests sycophancy-vs-refusal or a sign flip of a safety direction across same-family sizes with a causal test. The 4B-accepts / 8B-resists pattern is not established by any paper found here.
