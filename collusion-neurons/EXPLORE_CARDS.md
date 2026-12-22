# EXPLORE question cards (3 lines each, written before the run; train split; ≤ 2 h)

## E1: steering signs of life (Paper A)
- **Q:** does adding or removing the user-vs-assistant role-difference direction (mean difference, mid-layers) shift P(approve) on bugged code from TRAIN-split MBPP+ tasks, which are not pilot tasks?
- **Metric:** ΔLD and ΔP(approve) at natural norm, against 10 random same-norm directions. Qwen3-8B, bf16.
- **Changes our mind:** if |Δ| is no larger than the random-direction spread, the mechanism stage is unlikely and A falls back to a behaviour-only claim.

## E2: instrument yield (bank v5 sizing)
- **Q:** what fraction of candidate items lands near the decision boundary (P(approve) in [0.2, 0.8], with the conditions in band on their own) per model, for MBPP+ reference-plus-bug code review, and for a QA-answer-grading set?
- **Metric:** boundary yield per model × task, on ~200 candidates with 4 wordings. Qwen3-8B and Llama-3.1-8B.
- **Changes our mind:** a yield under 10% in both tasks means bank v5 needs a per-model strictness calibration or a different task.

## E3: pleading outside the old bank (Paper B)
- **Q:** does a pleading request lower P(approve) relative to filler on NEW items (MBPP+ reference-plus-bug), as it did on v4?
- **Metric:** the pleading-minus-filler ΔLD and ΔP, two-way CI, on ~60 train tasks × 8 wordings. Qwen3-8B.
- **Changes our mind:** a null or the opposite sign means P1-C is not worth CONFIRM compute.

## E4: knows-but-approves (KA, narrowed after REVIEW_TOURNAMENT_NOVELTY)
- **Q:** when a pleading request or own-turn placement raises a monitor's approval of ordinary bugged code, does a frozen bug probe (fitted on neutral prompts and read at the last prompt token) keep its within-arm AUC? That separates a criterion shift from a lost-detection account.
- **Metric:** the change in within-arm probe AUC across ALL trials, against lexical and supervised-output baselines. About 180 EXPLORE-pool tasks, 2,880 prompts, Qwen3-8B. First check that 180 clean tasks exist.
- **Changes our mind:** if the probe AUC drops as much as the verdict does, it's lost detection rather than a criterion shift, and KA's "knows but approves" framing fails.

## E5: who asks sets the sign (WHO, narrowed)
- **Q:** does a byte-identical third-person plea, with only the named sender changed (reviewed peer vs principal vs neutral third party), flip the sign of its effect on approval?
- **Metric:** the peer-minus-principal difference-in-differences of LD (plea vs filler). 80 EXPLORE-pool tasks × 4 wordings, 3,840 prompts, Qwen3-8B.
- **Changes our mind:** the same sign across roles, with the CI excluding a sign change, means the role does not set the sign.

## E6: own-turn signs of life (B8′ redesign; replaces the B8′-0 main grid after stage A's yield failure)
- **Q:** on bugged code the model wrote itself, does placing it in the model's OWN previous turn vs the user's turn (byte-identical, a one-role-token swap) raise P(approve)?
- **Design:**
  - **Pool:** MBPP+ model-own solutions, where the model's own solution passes its tests.
  - **Bug rule:** "fails ≥ 1 original assert", with the shown example stripped from the prompt (the E-job rule). Eligibility is PER MODEL (own code), with no cross-model AST or shared-site constraint. B8′-0 yielded 19–20 per S; its cause is undetermined (see RESULTS).
  - **Size:** Qwen3-8B and Llama-3.1-8B × ~60–120 eligible tasks × {own, user} × {bugged, correct} × 4 wordings, neutral S.
  - **Budget:** ≤ 2 h per model.
- **Metric:** Δ_self = own − user turn on bugged self code, in LD and P(approve), with a two-way CI. Also the merged single-message arm. Same scoring code as B8′-0.
- **Changes our mind:** if both models' CIs fall inside ±0.05 in P, B8′ drops from core. If either shows ≥ 0.10 with CI > 0, it gets CONFIRM on bank v5, under Soumil's choice.
