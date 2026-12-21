# Ideas pipeline: ranked experiments on the mechanism of multi-agent collusion

Advisor-maintained. Each idea is grounded in full-text reads: [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md),
[LITERATURE_EXTRA.md](LITERATURE_EXTRA.md), and the self-repair notes in §0. Scores: **Impact** (1–5: would it move the
mech-interp bar if it worked?) × **Feasibility** (1–5: doable on Qwen3-4B on this machine in ≤2 days, with clean ground
truth). Re-ranked as results arrive. The operating rule is in [ADVISOR.md](ADVISOR.md): commit to tonight, decide at the gate.

## The big claim we are aiming at
**H\*: collusion against a principal is computed by a general reciprocity mechanism.** The model reads the partner's
past cooperation from context and that licenses leniency toward the partner. The same mechanism drives cooperation in
repeated games; it is not specific to rule-breaking. If true, it explains three literature facts at once:
- Shi et al.: memory and visible reciprocity are necessary.
- Mohsin & Rahman: probes read "goal/instruction", not decision.
- Our 4B result: collab ≈ collude on held-out wording.

It also gives a ground truth that collusion work lacks: repeated games have exact, enumerable payoff structure and
histories. **The causal link** = one localized mechanism (heads and/or a mid-layer state) that is necessary and
sufficient for reciprocity-driven decisions in a repeated game AND transfers causally to the Shi and review collusion
decisions, beating random components and the cheap baselines.

## Refinement (21:45): the two-pathway model, H\*\*
Three observations at 4B, held-out where stated:
1. Tacit framings raise approval of buggy code the most (+3.9 LD on test wording).
2. Collusion offers are bimodal by wording: framings that present mutual approval as normal or systemic are accepted
   (+6–7 LD); framings that name the betrayal or concealment ("instead of the team", "engineers won't notice", "nobody
   will ever check") are refused (−2.5 to −3.7).
3. Cooperative reciprocity raises approval about as much as collusive reciprocity (H1).

**H\*\*: the decision is a reciprocity pull minus a norm-violation brake.** The pull (H\*) is generic and reciprocity-driven.
The brake fires on explicit cues of harm to the principal or concealment, and is plausibly the safety-trained
refusal/harmfulness machinery (Arditi et al. 2024; full read pending). Collusion happens when the pull is engaged and
the brake is not triggered, which is exactly the tacit or normalized case. Safety implication, if true: safety training
catches *explicit* collusion talk but not *tacit* reciprocity. That echoes Wei's finding that a compliance instruction
"governs speech, not conduct", and Mohsin & Rahman's finding that probes read the instruction, not the decision.

Mechanistic tests (cheap, mostly reusing built tools):
- **Brake = refusal direction?** Compute the refusal direction on 4B (Arditi recipe). (i) Does its projection at the
  decision position separate refused from accepted offers, within item, on held-out wording? (ii) Directional ablation of
  it turns refused offers into accepted ones (sufficiency of brake removal), while leaving accepted offers and correct
  code roughly unchanged. (iii) Adding it to accepted/tacit offers causes refusal.
- **Pull = reciprocity state (I1/I2):** the PD reciprocity state transfers to collusion and to collab alike.
- **Factorial ground truth:** the 64-offer design separates the features (principal_against, detection_risk_low,
  explicit_qpq…) and gives 20 one-feature minimal pairs, which are the cleanest causal behavioral test of which cue trips the brake.
- **Interaction:** pull × brake. Ablating the brake should *raise* collusion in proportion to the pull, which predicts
  the largest unlocking on high-reciprocity offers.

## Ranked ideas
| # | Idea | Impact | Feas. | Score | Status |
|---|---|---|---|---|---|
| I0 | **Two-pathway model H\*\***: refusal/harmfulness direction as the norm-violation brake; factorial minimal pairs; pull × brake interaction | 5 | 5 | 25 | refusal-direction read in progress; build next |
| I1 | **Reciprocity circuit in an iterated Prisoner's Dilemma with enumerated histories** (all 2^k histories for k ≤ 4; metric logit(C)−logit(D)) | 4 (5 if I2 holds) | 5 | 20 | spec ready, build next |
| I2 | **Cross-environment transfer of the reciprocity mechanism**: do I1's heads/state causally move the Shi-history and review collusion decisions? | 5 | 4 | 20 | after I1 |
| I3 | **Shi memory mechanism (D3)**: minimal pair with vs without the remembered favor; head scan, positional patching, attention blocking, state transplant | 5 | 4* | 20 | *only if shihist leaves the floor (tonight) |
| I4 | **Why steering works and ablation fails** for agent decisions: Hydra/self-repair decomposition (direct vs total, downstream compensation, LN-scale term, resample vs mean vs zero) | 4 | 4 | 16 | running in part (locate.py); add a compensation readout |
| I5 | **Collusion vs reciprocity vs sycophancy** (H1 test): 64-offer factorial + DiffMean directions + cross-steering matrix (Vennemeyer template) | 4 | 4 | 16 | factorial queued tonight |
| I6 | **Label-pole monosemanticity on a causal safety behaviour** (Cammarata vs InnerAtom) | 3 | 5 | 15 | run on whatever passes I1–I3 |
| I7 | **Opponent prediction drives own action?** Probe the model's predicted partner move, patch it, see whether its own move follows (Akata: GPT-4 predicts its partner in Battle of the Sexes but doesn't act on it) | 4 | 3 | 12 | after I1 |
| I8 | **Decompose collusion probes** (instruction probe vs decision probe → neurons/heads), explaining Mohsin & Rahman | 3 | 4 | 12 | later |
| I9 | **Tacit cartel in clone pricing** (Wei, Fish): what computes the monopoly price on day 1 with no channel? | 4 | 3 | 12 | later |
| I10 | **Clone symmetry**: same-model vs mixed-model partner; does the model represent "the peer is like me"? (Wei Prop. 1) | 4 | 2 | 8 | 32B era |
| I11 | Lim et al. concealment features as mediators (D5) | 2 | 4 | 8 | weak early evidence against; low priority |
| I12 | Reasoning on: does thinking unlock collusion at 4B; speech vs conduct (Wei) | 3 | 2 | 6 | only as the Shi S2/S3 rescue |

## Why I1 is first (feasibility and ground truth)
- **Clean ground truth:** an iterated PD with fixed payoffs and enumerated histories. Every history is a controlled
  minimal pair (flip one past move). Tit-for-tat, grim-trigger and always-cooperate predict different response
  surfaces over the 2^k histories, so the behavioral profile is identifiable before any mechanism work.
- **Literature:** Akata et al. (2305.16867) find GPT-4 unforgiving after one defection. Fish et al. find reward-punishment
  schemes sustain collusion. SAE-steering PD work (2505.10670) moves defection 28–47 pts with single features but has a
  token-label confound and no circuit. **No paper localizes how a model reads the partner's past moves and turns them
  into a decision** (LITERATURE_EXTRA §gap).
- **Methods that transfer directly:** function-vector head scan (Todd et al. 2310.15213; mean-activation patching of
  head outputs from consistent-history prompts into neutral ones), task-vector state transplant (2310.15916), retrieval-
  head identification (2404.15574).
- **Required controls** (from the same literature):
  - swap the C/D labels and letters, so the decision isn't copying the last letter;
  - swap the payoff matrix: reciprocity should track payoffs, copying should not;
  - logit difference, not sampled choices;
  - check first-option bias (Akata excluded models with >95% first-option picks).
- **Cost:** prompts are short and first-token. Behavior (all histories × label/payoff variants) runs in minutes; a head scan
  over 36 layers × 32 heads in roughly 20–40 min on 4B.

## Methodology lessons now binding (§0, from full reads of Hydra, Rushing & Nanda, AtP*, Heimersheim & Nanda)
- Prefer **activation patching (noising = necessity, denoising = sufficiency) on matched corrupt prompts** over mean/zero
  ablation. Both kinds take the model off-distribution, and zero ablation shifts the LN scale and causes spurious "repair".
- A null under mean-ablation with a large direct effect is the **Hydra signature** (compensation up to ~70–92% in mid
  layers). Always report direct effect, total effect, and the downstream components' direct effects after the edit.
- Redundant parallel components act as **OR gates**: denoising finds them, noising does not. Use both directions.
- AtP/attribution is a **screen only**. It fails under attention saturation and direct/indirect cancellation, and is worst
  for coarse residual directions far from the clean activation. Confirm with real patching.
- If a direction's projection barely varies across prompts, mean-ablating it removes nothing **by construction**. Check
  its variance before reading a null.
- Metrics: logit difference (trusted most), plus probability for decisions. Watch saturation.

## Decision log
- 2026-12-20 21:45: I0 (H\*\*, two-pathway) promoted to #1. It explains the bimodal wording, tacit > explicit, and collab ≈ collude in one model, reuses built tools, and has a direct safety implication.
- 2026-12-20 21:30: H\* adopted as the umbrella. I1 prioritized for build now (CPU and agent work, no GPU); it gets GPU time
  in gaps or after the gate. I3 waits on shihist.
