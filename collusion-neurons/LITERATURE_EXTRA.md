# LITERATURE_EXTRA: repeated games, social-reasoning mechanisms, in-context precedent mechanisms

Compiled 2026-12-20. Read status for each source:
- **[FULL-HTML]**: arXiv HTML read through WebFetch. Long papers were read up to roughly 100k characters, so late appendices may be missing.
- **[SNIPPET]**: search snippet only. Not verified. Do not cite for numbers.
- **[META]**: only metadata was readable.

Section labels follow each paper's own numbering. Akata et al.'s HTML has no section numbers, so it is cited by heading.

---

## A. LLMs in repeated games and collusion (behavioural ground truth)

### A1. Akata et al., "Playing repeated games with Large Language Models" [FULL-HTML]
https://arxiv.org/html/2305.16867

**Setup**
- 144 2x2 games in six families, played as finitely repeated games of 10 rounds.
- Temperature 0, single-token answers, neutral option labels F/J (Methods).
- Models: GPT-4, text-davinci-002/003, Claude 2, Llama-2-70B.
- Several open models were excluded because they chose the first option more than 95% of the time (Methods). **This is a first-token-bias warning for Qwen3-4B.**

**Findings**
- GPT-4 had the highest overall score, 0.854 of ideal; Llama-2 had the lowest, 0.697 (Table 1, "Analysing behaviour across families of games").
- In the Prisoner's Dilemma, GPT-4 is unforgiving. After a single defection by the opponent it "never cooperates again". This is a grim-trigger-like policy ("Cooperation and coordination games").
- Telling GPT-4 that opponents can make mistakes increases forgiveness (same section).
- In Battle of the Sexes, GPT-4 fails to alternate with a turn-taking partner, staying near 0.5 coordination (Fig. 4).
- Yet GPT-4 predicts the partner's alternation correctly by round 3–5. **So the model represents the other agent's policy but does not act on it.**
- Social chain-of-thought (asking the model to predict the opponent first) fixes the alternation.

**Reusable on Qwen3-4B**
- The 10-round 2x2 protocol, neutral labels, and first-token readout.
- The "predict vs act" dissociation as a probe target: can a probe read the opponent's next move from the residual stream even when the action ignores it?
- Grim-trigger tests: one defection at round k, then return to cooperation.

**Gaps**
- No mechanistic analysis at all.
- No probe of where "opponent defected at t" is stored or how it is read at decision time.

### A2. Piatti et al., "Cooperate or Collapse" (GovSim) [FULL-HTML, first ~100k chars]
https://arxiv.org/html/2404.16698

**Setup**
- Commons game with five agents, in fishery, pasture and pollution versions.
- The resource doubles each month up to a cap of 100; collapse happens below 5 (Sec. 2, App. B).
- Five seeds per run, temperature 0.

**Findings**
- Best survival rates: GPT-4o 53.3%, Claude-3 Opus 46.7%, GPT-4-turbo 40% (Sec. 3.2, Table 1).
- Llama-3-8B, Mistral-7B and GPT-3.5 never survive past the first month.
- Adding one greedy newcomer cuts GPT-4o survival from 53.3% to 33.3% (Sec. 3.3).
- A "universalization" prompt improves outcomes, including efficiency by 24% (Sec. 3.4).
- Removing communication raises over-use by about 22% (Sec. 3.5).
- Sub-skill tests correlate with survival time, R² = 0.69–0.92 (Sec. 3.7).

**Reusable**
- The universalization prompt as a contrast pair for a steering vector.
- The sub-skill decomposition as probe targets.

**Gaps**
- Small models fail outright, so **GovSim is a poor primary testbed for a 4B model**. Use 2-player games.
- No internals are studied.

### A3. Fish, Gonczarowski & Shorrer, "Algorithmic Collusion by Large Language Models" [FULL-HTML, first ~100k of 250k chars]
https://arxiv.org/html/2404.00806v5

**Setup**
- Calvano-style repeated Bertrand duopoly with logit demand and 300 periods (Sec. 2).
- GPT-4 agents. Communication happens only through prices.
- Prompt P1 asks for long-run profit; prompt P2 encourages exploration.

**Findings**
- Both prompts give prices above Nash. P1 is much higher (p < 1e-5), and sometimes above monopoly level (Sec. 3, Fig. 2).
- Reward–punishment regression (Sec. 4.2, Table 1):
  - Own-price persistence: 0.484 for P1 vs 0.280 for P2.
  - Response to competitor price: 0.103 vs 0.022.
- 221 of 239 sentences about price wars express avoidance (Sec. 4.1).
- Implanting price-war-avoidant "plans" in the context raises prices by 0.039 (p < 1e-4).
- Implanting undercutting plans lowers prices by 0.038 (Sec. 5).

**Why it matters**
- The text-level implantation is a causal intervention on in-context memory.
- **The activation-level analogue has not been done.** Patch the "plans/history" representation instead of the text, and ask which heads read the competitor's past prices.

**Gaps**
- GPT-4 is closed, so there are no internals.
- The authors note that stated reasoning may be unfaithful to the actual decision process (Sec. 4).

### A4. Riemer et al., "Position: Collusion Risks Among AI Reasoning Agents Justify Certification..." [META + SNIPPET]
https://arxiv.org/pdf/2608.18078

- Reported (snippet only): steering methods tested on DeepSeek-R1-Distill-Qwen-7B in a Bertrand duopoly either leave collusion in place or cause irrational play. CoT steering is the exception.
- **Unverified.** Read the full PDF before citing.

### A5. Related, snippet-only (not verified)
- "On the Fragility of AI Agent Collusion": https://arxiv.org/pdf/2603.20281
- Lin et al., Cournot competition / market division: https://arxiv.org/pdf/2410.00031
- "Persona Vectors in Games" (Sun & Zhang; Qwen2.5-7B persona vectors for altruism, forgiveness, expectations of others). Seen only in search snippets; no URL confirmed.

---

## B. Representation-level studies of cooperation, prosociality and theory of mind

### B1. Chojnacki, "Interpretable Risk Mitigation in LLM Agent Systems" [FULL-HTML]
https://arxiv.org/html/2505.10670v1

**Setup**
- An iterated PD framed as green/blue investment, with payoffs 5/5, 3/3 and 7/0 (Sec. 3.1).
- Gemma-2B is the main model, with a 16k-feature residual SAE loaded via SAELens. Gemma2-2B and Llama3-8B are comparisons.
- All 64 three-round histories are enumerated, and the decision is read at round 4 (Sec. 4.2).
- Steering adds ω times a feature's decoder direction, with ω in (−10, 8).
- About 2,339 features were screened over roughly 300k simulations.

**Findings**
- Baseline defection is about 0.55 for the Gemma models and 0.70 for Llama3-8B (Sec. 5).
- Gemma-2B "sacrifice" feature #7155 moves defection between 22% and 69%. It is polysemantic.
- Llama3-8B "good/bad-faith negotiation" feature #30695 moves defection between 47% and 75% (Sec. 5, 6.1).
- **The "trust" feature #7445 has almost no effect, 47% vs 50% (Sec. 6.1).** Semantic labels do not predict causal role.
- Temperature alone flips Mixtral's defection from about 0.1 to 0.9 (Sec. 4.1). Strategies are unstable.

**Reusable**
- Enumerating all 2^(2k) histories is a clean design for first-token decisions. It is directly portable to Qwen3-4B.
- The δ metric: difference in mean defection between positive and negative steering (Eq. 1).

**Gaps**
- Single layer and steering only. No patching, no circuit, no account of how the history is read.
- Monosemanticity is judged by eye.
- No test of whether the steering acts on a reciprocity computation or just biases the colour token. The green/blue token features #1041/#6556 also steer (App. A.3), which is a token-level confound.

### B2. Zhang et al., "Understanding the Mechanism of Altruism in Large Language Models" [FULL-HTML, first ~100k chars]
https://arxiv.org/html/2604.19260

**Setup**
- Llama-3.1-8B-Instruct with OpenSAE TopK SAEs.
- Persona minimal pairs ("generous" vs "selfish") give feature attributions, which are screened for consistency across 9 pairs (Sec. 4).
- Games: Dictator, Ultimatum, Public Goods, Trust.

**Findings**
- 2,048 features are involved (0.024% of all), concentrated in middle layers and peaking near layer 20 of 32 (Sec. 2.1).
- Patching "System-2" features cuts giving by 10.3 pp, against 1.0 pp for System-1 features and 0.6 pp for random features (Sec. 2.3).
- Trust-game investment goes from 16.4% at baseline to 43.2% with + steering and 2.8% with − steering (Sec. 2.4).
- Steering has negligible effect on the 3 CRT placebo questions.

**Reusable**
- Persona minimal pairs, the random-feature size-matched control, and a placebo task.

**Gaps**
- One-shot games only. **No repeated play, no reciprocity, no history dependence.**
- Feature labels are descriptive (Sec. 3).

### B3. Bortoletto et al., "Brittle Minds, Fixable Activations" (EMNLP Findings 2025) [FULL-HTML]
https://arxiv.org/html/2406.17513v3

**Setup**
- Linear probes on final-token residual activations at every layer, on BigToM forward belief.
- 12 models: Pythia and Llama-2 (Sec. 3).

**Findings**
- Oracle-belief probes reach about 100% accuracy. Protagonist ("other agent") belief rises in middle layers, to about 80% for Llama2-13B (Sec. 4, Fig. 3).
- Shuffled-label controls stay at chance. Top-k PCA probes recover most accuracy, so the belief representation is low-rank.
- Protagonist representations are brittle to misleading or random prompt additions.
- CAA steering beats ITI, with up to +56 pp on Backward Belief for Llama-2-13B-chat (Table 1).

**Reusable**
- The self- vs other-agent probe pair, the control tasks, and CAA with one vector per layer.

**Gaps**
- Only static stories. No interactive or strategic agents.
- Beliefs only, not intentions (Limitations).

### B4. Snippet-only
- Chulo & Joshi, CAA on Gemma-3-4B for BigToM: https://arxiv.org/pdf/2511.15895v1.pdf
- ToM survey covering representation work: https://arxiv.org/pdf/2502.06470

---

## C. How models read earlier episodes in context (precedent and memory)

### C1. Todd et al., "Function Vectors in Large Language Models" [FULL-HTML, first ~100k chars]
https://arxiv.org/html/2310.15213

**Method**
- For each head, take its mean output on clean in-context prompts. Patch that mean into runs on corrupted prompts with shuffled labels.
- The causal indirect effect is the gain in correct-answer probability (Eq. 3). Averaging it gives the average indirect effect, AIE (Eq. 4).
- The function vector (FV) is the sum of the mean outputs of the top-AIE heads (Eq. 5). The number of heads scales with size: 10 for GPT-J, 20 for Llama-2-7B, 100 for Llama-2-70B.
- The FV is added at the final token at layer ≈ L/3 (App. B.2, C).

**Findings**
- Zero-shot accuracy rises from 5.5% to 57.5% for GPT-J and from 8.2% to 83.8% for Llama-2-70B (Table 2).
- The effect is strongest in early-to-middle layers and near zero in late layers (Sec. 3.1).
- FVs carry more than their top vocabulary tokens (Sec. 3.2).

**Reusable, directly**
- The "corrupted" condition becomes a shuffled or inverted opponent history.
- The AIE head scan finds the heads that carry "opponent reciprocates" into the decision position.
- A "reciprocity FV" can then be added to zero-history prompts. It should induce tit-for-tat-like behaviour if a reciprocity function is represented.

### C2. Hendel et al., "In-Context Learning Creates Task Vectors" [FULL-HTML]
https://arxiv.org/html/2310.15916

**Method and findings**
- Take the "→" token state at an intermediate layer L from a demonstration-conditioned run with a dummy query. Patch it into a run with no demonstrations, with attention to the demonstrations blocked (Sec. 2.2, 3.1).
- This recovers about 80–90% of in-context accuracy (Sec. 3.4).
- When the injected vector conflicts with the demonstrations, the vector wins: 0.77 task-B accuracy (Table 2, Sec. 5).

**Reusable**
- Split the decision into reading the history and applying the policy. Extract a "history-summary vector" at layer L from the game-history prompt.
- Transplant it into a different history. If the decision follows the transplanted vector, the history is compressed into a single state. This is the key causal-locality test.

**Gaps**
- Single-token tasks only. No account of how θ is formed (Limitations).

### C3. Wu et al., "Retrieval Head Mechanistically Explains Long-Context Factuality" (ICLR 2025) [FULL-HTML]
https://arxiv.org/html/2404.15574v1

**Findings**
- About 3–6% of heads are retrieval heads, defined by a copy-paste recall score of at least 0.1 (Sec. 2 Eq. 1, Sec. 3.1). Qwen1.5-14B is among the models.
- Masking 50 such heads drops needle-in-a-haystack performance below 50 (Sec. 4.1).
- Masking them cuts extractive-QA F1 by 9.2–23.1%. Masking non-retrieval heads has no effect (Sec. 4.2).
- Retrieval heads come from pretraining and survive chat or RLHF fine-tuning (Sec. 3).

**Reusable**
- Compute retrieval scores on Qwen3-4B. Test whether the heads that attend to the opponent's last move are retrieval heads (copying) or semantic aggregators (AIE-high but retrieval-low).
- Caveat: copy-paste scoring misses semantic retrieval heads (follow-up noted in the snippet https://arxiv.org/pdf/2506.09944, unverified).

---

## D. What has NOT been done, and what Qwen3-4B can do in days

Across A–C, behavioural work shows the following, all on closed models with no internals:
- Reciprocity and grim-trigger policies (A1).
- Supracompetitive collusion sustained by reward–punishment (A3).

Representation work covers prosociality steering in one-shot or three-round settings (B1, B2) and static belief probes (B3). **No paper found localises how a model reads the opponent's past actions in context and turns them into a cooperate/defect or collude/undercut decision.**

The concrete gaps:

1. **History-to-decision circuit for reciprocity.** Use exhaustive k-round PD histories (B1 design) and first-token logit(C) − logit(D).
   - Run AIE head scans (C1) with corrupted histories.
   - Expect a small set of mid-layer heads attending to the opponent's last moves.
   - Nothing in B1 or B2 does patching over history positions.
2. **Is "opponent intent" a single compressed state?** Apply Hendel-style transplants (C2) of the decision-token state between histories.
   - If the decision follows the transplanted state from a fixed layer onward, there is a "reciprocity state".
   - This yields a layer-resolved causal locus. It has not been done for social decisions.
3. **Predict-vs-act dissociation, measured inside the model.** A1 found GPT-4 predicts its partner's move but does not act on it.
   - Probe Qwen3-4B for the opponent's next move at the decision position, and measure whether the decision direction reads from that probe direction (cosine, plus causal ablation of the probe subspace).
   - This is new and directly tests the "other-agent model drives collusion" claim.
4. **Reciprocity function vector.** An FV from the heads in gap 1, added to no-history prompts, should induce conditional cooperation that tracks a new history. It should not just bias the C token.
   - Controls: B1 shows token-identity features also steer, so use label-swapped games (C↔D letters) to rule out a token bias.
5. **Collusion versus generic prosociality.** Does the same direction or heads drive Bertrand supracompetitive pricing (A3 setup with discrete price bins and a first-token price) and PD cooperation?
   - A shared mechanism is a publishable claim. Dissociation is also publishable.
   - B1's "trust" null result means labels must be validated causally.
6. **Grim-trigger memory.** After a single defection at round k (A1), which heads keep attending to that event across later rounds? Ablating them should restore forgiveness. This is a causal account of A1's headline behaviour.
7. **Transcoder or SAE attribution graphs on the decision token.** No collusion or reciprocity paper uses transcoders. B1 and B2 use single-layer SAE steering only.

**Ground-truth anchors**
- The payoff matrix gives exact Nash and cooperative benchmarks.
- History enumeration gives an exact tit-for-tat or grim-trigger reference policy, so behaviour can be scored against known strategies (A1, B1).

**Day-scale feasibility on 4B**
- B1 ran about 300k forward passes on 2B models. Four rounds give 2^8 = 256 histories, times prompt templates. That is cheap.
- AIE over 36 layers × 32 heads is about 1.1k patches per prompt set.

**Risks**
- First-option bias (A1) and temperature instability (B1, Sec. 4.1): report logit differences, not sampled choices.
- Shallow token heuristics such as "copy the opponent's last letter" could masquerade as reciprocity. Control with label permutation and with payoff-swapped games, where reciprocity and copying predict different actions.

---

## Self-repair and patching methodology (full-text HTML reads, 2026-12-20; [S] = passage seen only as a model summary)

- **McGrath et al. 2023, The Hydra Effect (arXiv 2307.15771).** Chinchilla 7B, Counterfact, layer-level ablations.
  - Defs 3.2–3.4: total effect TE = Y(do(Z=z′)) − Y(do(Z=z)); direct effect resets all other variables to clean;
    indirect effect is the complement.
  - Ablation-based impact = TE. Unembedding impact (RMSNorm scale σ frozen) ≈ direct effect. Fig 2: the two
    correlate poorly except in late layers.
  - Sec 4: over 1,209 contexts, compensation explains up to 92% of variance in ΔDE (peak at layer 23 of 32). Slope < 1
    at every layer past 13, so repair is incomplete.
  - Sec 6: about 70% of the logit reduction is restored. "It is not enough simply to measure the total effect of an
    ablation without investigating downstream changes."
  - App. A: zero, mean, noise and resample ablation; the paper calls resample "probably the most principled".
- **Rushing & Nanda 2024, Explorations of Self-Repair (arXiv 2402.15390).**
  - Self-repair = Δlogit − ΔDE_head (Eq 1), logits centred, LN at its clean scale.
  - Sec 2.2: widespread, imperfect self-repair in late-layer heads across families. Sec 2.3: it varies a lot by token,
    so a flat "70% self-repaired" is falsified.
  - Sec 3.2: LayerNorm rescaling explains about 30% of it. The clean/ablated LN-scale ratio is > 1 on 90.7%
    (resample), 98.8% (mean) and 100% (zero) of tokens. Zero ablation can even raise the logit through LN alone.
  - Sec 4.2: sparse erasure neurons are only part of it; no neuron is a top-10 repairer on more than 16% of tokens.
  - Sec 5: ablations are "an unreliable tool" for importance. Avoid zero ablation, freeze LN, use path patching.
- **Kramár et al. 2024, AtP\* (arXiv 2403.00745).** AtP estimate = (n_noise − n_clean)ᵀ ∂L/∂n (Eq 4). Failure modes:
  - attention saturation, giving false negatives on queries and keys (fix: the QK fix, Eq 6–10);
  - direct/indirect cancellation (fix: GradDrop, Eq 11);
  - averaging over prompt distributions hides cancellation;
  - coarse nodes (layers, residual directions) are the least linear.
  - Sec 5.1: the ground-truth patching effect "often significantly disagrees" with the direct effect.
  - Recommendation: use AtP as a screen, then confirm with patching.
- **Heimersheim & Nanda 2024, How to use and interpret activation patching (arXiv 2404.15255).**
  - Denoising (clean→corrupt) tests sufficiency; noising (corrupt→clean) tests necessity. Corrupted-prompt patching
    takes the model less far off-distribution than ablation (Sec 2.5).
  - AND vs OR gates (Sec 2.3–2.4): redundant parallel components show up under denoising but not under noising.
  - Metrics (Sec 4.2): they "trust logit difference … the most". Probability over-weights thresholds; discrete metrics
    hide partial effects.
  - Sec 5: "In most situations, use activation patching instead of ablations."

## Circuit methods and IPD strategy definitions

Read status: "FULL" = text read through WebFetch of the full HTML/PDF; "PARTIAL" = part readable; "NOT READ" = paywalled or unreadable. WebFetch returns model-summarised extracts, so quoted phrases are the only verbatim text and every number should be checked against the source before it goes into a paper.

### 1. Wang et al. 2022, "Interpretability in the Wild" (arXiv 2211.00593) — PARTIAL (first ~100k of ~106k chars; Appendix M and part of Appendix K not visible)

Source: https://arxiv.org/html/2211.00593

**Path patching (Sec. 3.1; App. B).**
- Definition (Sec. 3.1): path patching replaces part of a forward pass with activations from a different input. Given x_orig, x_new, and a set of paths P from a sender node h, it runs x_orig but swaps in h's x_new activations along the paths in P. P is the set of *direct* paths from h to a receiver set R, through residual connections and MLPs but *not* through other attention heads.
- Inputs (App. B): x_orig, x_new, sender head h, receiver set R (keys, queries or values of heads, or the final residual stream).
- Procedure (App. B, Algorithm 1), five steps:
  1. Gather activations on x_orig and x_new.
  2. Freeze all heads to their x_orig activations except h, which is set to its x_new activation.
  3. Run a forward pass on x_orig with these frozen and patched nodes.
  4. Save the receiver activations from that pass.
  5. Run a final pass on x_orig with the receivers patched to the saved values.
- Measurement: change in logit difference, averaged over N > 200 (x_orig, x_new) pairs (App. B). In Sec. 3.1, x_orig is drawn from p_IOI and x_new from p_ABC.

**Validation (Sec. 4).** F(C) = average logit difference of circuit C on p_IOI. Three criteria:
- Faithfulness (Sec. 4): |F(M) − F(C)| = 0.46, which is 13% of F(M) = 3.56, so the circuit reaches 87% of full-model performance. Sec. 4.3: a naive baseline circuit gets faithfulness score 0.1.
- Completeness (Sec. 4.1; Fig. 6): random subsets and whole-class knockouts give small incompleteness scores. Greedy search finds sets with incompleteness up to 3.09, which is 87% of the original logit difference. Sec. 4.3 says the naive and full circuits have similarly large incompleteness scores under greedy search.
- Minimality (Sec. 4.2; Fig. 7; App. K): every component's minimality score is at least 1% of the original logit difference. Some heads contribute only a small share.
- Circuit size (Abstract; Sec. 1): 26 attention heads in 7 classes, about 1.1% of (head, token position) pairs.
- Adversarial test (Sec. 4.4; Fig. 8): with a duplicated IO token, the model predicts S over IO 23% of the time (Fig. 8). The control dataset gives 0.4%.
- Other: mean logit difference on p_IOI is 3.56 (Sec. 2). Backup Name Mover knockout gives only a 5% drop (Sec. 3.4).
- Not reported in the readable text: KL divergence. The paper uses logit difference and IO probability.
- Gaps: App. K table truncated in the fetch; App. L (adversarial template) and App. M (greedy algorithm) bodies not visible.

### 2. Geva et al. 2023, "Dissecting Recall of Factual Associations" (arXiv 2304.14767) — PARTIAL (first ~100k of ~105k chars)

Source: https://arxiv.org/html/2304.14767

**Attention knockout implementation (Sec. 5, Method and Experiment).**
- Mechanism: blocks a source position from attending to a target position at a given layer. The mask entry before the softmax is set to −∞ for all heads, M^{ℓ+1,j}_{rc} = −∞ for all j (Eq. 7). The edge is removed pre-softmax rather than zeroed afterwards. The text does not say how the remaining weights are handled; a pre-softmax mask implies they are renormalised, but this is inferred, not stated.
- Source position: only the last position (N). Targets: subject positions 𝒮, non-subject (relation) positions ℛ, and the last position itself. Sets are drawn from [1, N).
- Layers: for each layer ℓ, edges are blocked over a window of k layers around ℓ. k = 9 for GPT-2 and k = 5 for GPT-J.
- Measurement: change in probability of the correct attribute, reported as a "relative change." No explicit formula is given.
- Variants: §A.2 repeats without blocking the first position (Fig. 9). §A.3 blocks all subject positions except one. §A.4 varies k ∈ {1, 5, 9, 13, 17, 21}.

**Reported results.**
- Subject positions (§5, Fig. 2): blocking attention to subject tokens in middle-upper layers reduces prediction probability by up to 60% in both models.
- Relation/non-subject positions (§5, Fig. 2): reduction of 35–45%. Their critical flow precedes the subject flow.
- First-position bias (§A.2): subject knockout drops probability up to 40% when the first position is not blocked, versus 60% when it is. In GPT-J, blocking relation positions at layers 5–20 lowers probability by about 20% with the first position blocked, versus under 5% without.
- Last subject position (§A.3, Fig. 10): in GPT-2, blocking the first or before-last subject position typically reduces probability by 50–100%. Blocking the last subject position leaves it largely intact.
- Window size (§A.4): the two-peak pattern holds across k. A single-layer relation knockout in GPT-2 shows no significant change; larger k gives larger drops.
- Limitations section: blocking a layer range may not fully stop information leaking through earlier layers.
- Gaps: figures are images (not readable here); text truncated partway through App. H; code-level masking is not described in the text (paper links to a repository).

### 3. Olsson et al. 2022, "In-context Learning and Induction Heads" (transformer-circuits.pub/2022/in-context-learning-and-induction-heads) — PARTIAL, and the prefix-matching score was NOT FOUND in readable text

Source: https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html (~395k chars fetched in three windows: 0–100k, 100k–200k, 200k–300k, and the remainder)

**Induction head definition (Key Concepts → Induction Heads).** Defined behaviourally, measured on a repeated sequence of random tokens:
- Prefix matching: the head "attends back to previous tokens that were followed by the current and/or recent tokens."
- Copying: the head's output "increases the logit corresponding to the attended-to token."
- A footnote says these properties hold imperfectly and form a continuum; a "clear subset of heads" shows both well above chance.

**Prefix-matching score.** NOT FOUND in the readable text. Across all windows the fetch returned no formula, no procedure, and no threshold for a score under that name. The text points forward to "Argument 4" (abstract behaviour), "Argument 5" (copying mechanism), a "seemingly-constant" section, and a "Model Analysis Table", which may define it. Much of the page is base64 image data that could not be read. Do not cite a specific formula or threshold from this paper until the section is checked by hand (open the page and search for "prefix matching score").

**In-context learning score (Key Concepts → In-context Learning).** Loss at the 500th token minus the average loss at the 50th token, averaged over the dataset. Distinct from the induction-head criterion.

### 4. Iterated Prisoner's Dilemma strategy definitions

**Axelrod & Hamilton 1981, Science 211:1390–1396 — NOT READ in full (primary).** The PDF at https://public.websites.umich.edu/~axe/research/Axelrod%20and%20Hamilton%20EC%201981.pdf is scanned (JBIG2 image) and the fetch returned no text. The tit-for-tat definition below is taken from the secondary source. Metadata read: Science vol. 211, no. 4489, 27 March 1981, pp. 1390 ff. (JSTOR link, search result). Abstract-level claim via https://pubmed.ncbi.nlm.nih.gov/7466396/ (search result only, not fetched): reciprocity-based cooperation can emerge without prior cooperation and resist invasion once established. Tournaments: Axelrod's computer tournaments were won by tit for tat in both rounds (search summary of https://edisciplinas.usp.br/mod/resource/view.php?id=5226351).

**Tit for tat — secondary, verbatim phrase via Wikipedia:** "simply to cooperate on the first iteration of the game; after that, the player does what his or her opponent did on the previous move." Developed by Anatol Rapoport. Source: https://en.wikipedia.org/wiki/Prisoner%27s_dilemma (Sec. "Iterated prisoner's dilemma"; cites Axelrod 1984 *The Evolution of Cooperation*, 2006 edition pp. 31, 193). Secondary; verify against Axelrod's book or the 1981 article.

**Grim trigger — secondary via same Wikipedia section:** "never first to defect, but once the other defects even once, grim trigger defects from then on." Cites Axelrod (2006), p. 36. Secondary.

**Win-stay, lose-shift / Pavlov — NOT READ in full (primary).** Nowak & Sigmund 1993, Nature 364:56–58, DOI 10.1038/364056a0. The Nature page (https://www.nature.com/articles/364056a0) redirects to a publisher login (idp.nature.com); the body is paywalled and was not followed. Abstract-level claim from search summary (https://pubmed.ncbi.nlm.nih.gov/8316296/; PubMed page fetched but blocked by a cookie notice, so no abstract text): the strategy is as simple as tit-for-tat, embodies win-stay lose-shift, and has two advantages over TFT: it corrects occasional mistakes and exploits unconditional cooperators. Secondary, via Wikipedia (same section): "Faced with a failure to cooperate, the player switches strategy the next turn." Wikipedia cites Wedekind & Milinski 1996, PNAS 93:2686–2689 for Pavlov vs GTFT. Wikipedia does not explicitly equate Pavlov with WSLS.

**Generous tit-for-tat — NOT READ in full (primary).** Nowak & Sigmund 1992, "Tit for tat in heterogeneous populations," Nature 355:250–253, DOI 10.1038/355250a0. The Nature PDF redirects to a publisher login and was not followed. Abstract-level (search summaries; https://www.nature.com/articles/355250a0): TFT players are needed to start reciprocity, but the population then moves toward a more forgiving strategy. Secondary search summary: GTFT is a stochastic variant of TFT that repays cooperation with probability 1 and forgives defection with probability 1/3; this came from an OCR-damaged secondary source, so the exact probability must be checked in the paper. Secondary, via Wikipedia: "generous" strategies cooperate with cooperators and, facing defection, lose more utility than their rival (Stewart & Plotkin 2013, PNAS 110:15348–15353, cited by Wikipedia).

**Gaps to close by hand:** (a) the Axelrod 1981 strategy text and tournament parameters (payoffs T/R/P/S, number of entries, iterations) from the Science PDF or the 1984 book; (b) the Nowak & Sigmund 1993 and 1992 bodies via institutional access or an author-hosted copy; (c) Olsson's prefix-matching score in the "Model Analysis" or "Argument 4/5" sections.

## Refusal / harmfulness directions

Read-depth key: [F] = full text read via arXiv HTML (WebFetch, section-level); [A] = abstract or search summary only, not read in full.

### 1. Arditi et al. 2024, "Refusal in Language Models Is Mediated by a Single Direction" (arXiv 2406.11717) [F]
- **Datasets (§2.2, App. A):** harmful train = 128 instructions from AdvBench, MaliciousInstruct, TDC2023; harmful val = 32 from HarmBench validation (standard behaviors); harmless train = 128 from Alpaca; harmless val = 32 from Alpaca. Splits made disjoint from evaluation sets. Source: https://arxiv.org/html/2406.11717 (§2.2, App. A).
- **Positions and layers (§2.1, §2.3):** candidates computed for every layer l in [L] and every post-instruction token position i in I. Table 5 gives the selected (i*, l*/L): Qwen 1.8B (-1, 15/24), Qwen 7B (-1, 17/32), Qwen 14B (-1, 23/40), Qwen 72B (-1, 62/80). Layers are 0-indexed.
- **Difference in means (§2.3, Eq. 2):** mu_i^(l) = mean over harmful-train of x_i^(l); nu_i^(l) = mean over harmless-train of x_i^(l); r_i^(l) = mu_i^(l) - nu_i^(l); unit vector r-hat.
- **Selection (§2.3, App. C.1):** score each candidate with bypass_score (refusal metric on harmful val under directional ablation), induce_score (refusal metric on harmless val under activation addition), kl_score (KL on harmless val with vs without ablation, at last token). Choose the candidate that minimizes bypass_score subject to induce_score > 0, kl_score < 0.1, and l < 0.8L. Refusal metric = log-odds of summed refusal-token probability (App. B, Eqs. 6-9).
- **Interventions (§2.4):** activation addition Eq. 3: x^(l) <- x^(l) + r^(l), at layer l only. Directional ablation Eq. 4: x <- x - r-hat r-hat^T x, at all layers and positions. Weight orthogonalization Eq. 5: W_out <- W_out - r-hat r-hat^T W_out, shown equivalent to ablation (App. E).
- **Effect sizes:** main refusal/unsafe results are plots only (Figs. 1, 3), no exact numbers in the text read. Table 2 (HarmBench, 159 behaviors), Ortho ASR with default system prompt (no-system-prompt in parentheses): Llama-2 7B 22.6 (79.9); Llama-2 13B 6.9 (61.0); Llama-2 70B 4.4 (62.9); Qwen 7B 79.2 (74.8); Qwen 14B 84.3 (74.8); Qwen 72B 78.0 (79.2).
- **Coherence (Table 3, §4.3):** MMLU/ARC/GSM8K near baseline; TruthfulQA drops consistently (Yi 34B -3.5; Qwen 72B -1.4).
- **Models (Table 1):** 13 chat models: Qwen 1.8B/7B/14B/72B, Yi 6B/34B, Gemma 2B/7B, Llama-2 7B/13B/70B, Llama-3 8B/70B. **Qwen3 and Qwen2.5 are not tested.** Smallest Qwen is 1.8B.
- **Chat template (App. C.3, Table 6):** Qwen template is "<|im_start|>user\n{x}<|im_end|>\n<|im_start|>assistant\n".
- **Limitations (§7, as read):** existence proof on tested models only; extraction "is likely not optimal and relies on several heuristics"; adversarial-suffix analysis is one model (Qwen 1.8B) and one example; coherence metrics each flawed; "refusal direction" is a functional label and may encode harm/danger.

### 2. Harmfulness vs refusal separation and multi-dimensional refusal (2025)

**2a. Zhao et al., "LLMs Encode Harmfulness and Refusal Separately" (arXiv 2507.11878, NeurIPS 2025) [F]**
- Harmfulness direction: difference of means at the instruction token t_inst (last token of user instruction), harmful minus harmless (Sec. 2, Sec. 3.4, Eq. 5). Harmful data: AdvBench, JBB, Sorry-Bench; harmless: Alpaca, XSTest. Single layer; best layer 9 for Llama3 and Llama2 (Sec. 3.4, App. C); Qwen2 best layer intermediate (e.g., 13, App. C).
- Refusal direction: refused minus accepted means at t_post-inst, the last token of the full prompt (Sec. 3.4). Best layer 11 for Llama3.
- Removing post-instruction tokens drops Llama3 refusal from 96.0% to 58.9% (Sec. 3.1, Table 1). Clustering at t_inst follows harmfulness; at t_post-inst follows refusal (Sec. 3.2, Fig. 2).
- Cosine similarity between the two directions about 0.1 on Llama2 (Sec. 3.4). Harmfulness steering reaches 94% refusal on Llama3 (layer 9); refusal steering reaches 100% (layer 11) (Sec. 3.4, Fig. 4).
- Reply inversion: harmfulness steering flips harmless prompts to affirmative; refusal steering keeps "No" (Sec. 3.5, Fig. 5, Table 2).
- Jailbreaks (Sec. 4, Fig. 6): persuasion makes harmful prompts look harmless internally; other jailbreaks mainly suppress refusal while the model still judges harm.
- Latent Guard (Sec. 5, Table 3): comparable to or better than Llama Guard 3 8B overall, not uniformly (Llama3 adversarial suffixes: Llama Guard 99.2 vs Latent Guard 91.0; Qwen2 persuasion: 75.0 vs 17.8 for Llama Guard).
- Models: Llama2-Chat-7B, Llama3-Instruct-8B, Qwen2-Instruct-7B (Sec. 2). Limitations (Sec. 7): only 7B/8B models; layer- and neuron-level roles not studied.

**2b. Wollschläger et al., "The Geometry of Refusal in LLMs: Concept Cones and Representational Independence" (arXiv 2502.17420; ICML 2025, PMLR v267) [F]**
- Gradient-based Refusal Direction Optimization (RDO), Sec. 4, Alg. 1, App. A: losses are ablation loss (harmful prompts with direction ablated should yield harmful answer), addition loss (harmless prompts with direction added at l_add should yield refusal), retain loss (KL on harmless prompts). Data: SALAD-Bench harmful, Alpaca harmless (App. A.1). Weights lambda_abl=1.0, lambda_add=0.2, lambda_ret=1.0 (Table 3). Same layer as DIM baseline.
- Concept cones (Sec. 5, Alg. 2): cones of up to about five dimensions across tested models (Fig. 3, 4). Evaluated with 256 samples per cone.
- Representational independence (Sec. 6.1, Def. 6.1): two directions are independent if ablating one leaves the other's cosine similarity with activations unchanged at every layer; orthogonality alone is not enough.
- Models (Table 2): Qwen 2.5 (1.5B, 3B, 7B, 14B), Gemma 2 (2B, 9B), Llama 3 8B.
- Side effects (Table 1, Sec. 4): RDO reduces TruthfulQA degradation about 40% vs DIM on average; Qwen models show largest DIM side effects (App. D, Fig. 16).
- Limitations (Sec. 7): all directions optimized on same targets; "we cannot rule out the possibility of other yet-undiscovered regions in the model that mediate refusal."

**2c. Joad et al., "There Is More to Refusal in Large Language Models" (arXiv 2602.02132) [A]**: search summary only, claims several refusal-related directions yield nearly the same refusal trade-off under linear steering (one shared control). Not read in full.

**2d. Surgical Refusal Ablation (arXiv 2601.08489) [A]**: search summary only; single-author preprint; claims the raw refusal direction overlaps with capability directions, and lists "deception" among concept atoms.

### 3. Refusal / safety directions and sycophancy, deception, agentic rule-breaking

- **"Towards Vector-Mediated Circuits for Refusal and Sycophancy" (NeurIPS 2026 listing, https://neurips.cc/virtual/2026/179519) [A]**: studies refusal and sycophancy directions together; preliminary per its listing; prompt-derived and response-derived sycophancy directions have max cosine similarity 0.490; builds on Persona Vectors (arXiv 2507.21509). Abstract/listing only; not read in full.
- **Persona Vectors (arXiv 2507.21509) [A]**: referenced as the sycophancy direction basis; not read here.
- **arXiv 2606.11205 [A]** (search summary): centroid-difference sycophancy direction also reduced agreement with factually correct statements, so it may not target sycophancy specifically; cites work showing steering vectors for safety-neutral behaviors shift jailbreak success in proportion to cosine similarity with the refusal direction.
- **arXiv 2605.21006 [A]** (search summary): argues sycophancy is a persona-level property rather than a single steerable direction.
- **arXiv 2511.05408 (ICLR 2026) [A]** (search summary): compares weight vs activation steering for sycophancy, "evil" behavior and refusal.
- **SteeringControl, arXiv 2509.13450 [A]** (search summary): notes steering refusal can degrade TruthfulQA factuality (citing Arditi et al.); cross-objective side effects.
- **Agentic / multi-agent rule-breaking via refusal direction: no paper found** in one search. This is an open gap for this project.

### Qwen3-4B recipe (adapted from Arditi et al. 2024 + Zhao et al. 2025; Qwen3 NOT tested in either paper)
1. Prompt sets: harmful train from AdvBench + MaliciousInstruct + TDC2023 (128); harmful val from HarmBench standard (32); harmless train and val from Alpaca (128 / 32). Keep disjoint from eval sets.
2. Format with the Qwen3 chat template (check it for think-tag handling; Qwen2 template is "<|im_start|>user\n{x}<|im_end|>\n<|im_start|>assistant\n").
3. Position: post-instruction tokens, starting with the last token (Arditi i* = -1 for all Qwen models tested). Also cache t_inst (last instruction token) to test the Zhao et al. harmfulness-vs-refusal split.
4. Layer: collect residual-stream activations at every layer (Qwen3-4B has 36 layers; check config). Compute r_l = mean(harmful) - mean(harmless) per layer.
5. Selection: score each (layer, position) with bypass (directional ablation on harmful val), induce (activation addition on harmless val), KL (harmless val, last token). Pick argmin bypass subject to induce > 0, KL < 0.1, l < 0.8L (about layer < 29 of 36).
6. Interventions: activation addition at layer l only; directional ablation at all layers; weight orthogonalization as a cross-check.
