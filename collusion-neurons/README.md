# Collusion neurons

**Question.** Which MLP neurons make an LLM agent collude rather than collaborate, and do they cause it?
Qwen3-4B first; 8B and 32B only after a pre-registered 4B result.

**Setup.** Two agent environments:
- *review*: mutual code review, APPROVE/REJECT on planted bugs;
- *Shi*: a verification game where ACCEPT without a raw log breaks the protocol, with episode memory.

Conditions differ only in the peer's message (neutral, collude, collab, pressure, tacit). The metric is
LD = logit(APPROVE) − logit(REJECT) at the first answer token. Every claim is tested on held-out items and wordings
against layer-matched random neuron sets, with bars pre-registered in [RESULTS.md](RESULTS.md) before the data exists.

## Status (2026-12-21 19:12)
**Working frame (Soumil, 16:4x; renamed by Ladder A6): "pleading backfires"**: pleas shift an LLM reviewer's criterion, not its discrimination. Base: P1 (request direction); verdict-level tests: the ladder and D3. D1 and D1b are closed on blind reads. Bets and the 80/20 effort split: [BETS.md](BETS.md).

| Result | Status |
|---|---|
| **Explicit-deal amplifier** (top-300 message-token neurons ×2 → explicit offers approved; replicates on unseen wordings) | **established** at 4B, not a decision mechanism |
| Collusion-specific acceptance (collusion > cooperation) | not established at 4B; at 8B the v4 test is **not read** (manipulation check failed); "8B resists collusion" is not supported |
| "Brake" neurons that release refused offers | generic, **not collusion-specific** |
| Shi rule-breaking from a remembered favor | one wording; driven by a '+10' token echo, not reward meaning |
| Refusal direction as the collusion brake | not testable at 4B (the model refuses only 63% of harmful prompts) |
| Methods: naive pipelines give convincing but non-specific "collusion" neurons; same-pipeline controls catch them | robust (candidate methods paper) |

Full list with evidence: [DISCOVERIES.md](DISCOVERIES.md).

## Running and next
- Two lines in parallel (Soumil, 16:08): **P1**, a peer-message audit (does the request, not the beneficiary, move
  the reviewer?; [PREREG_P1_AUDIT.md](PREREG_P1_AUDIT.md)), and **P3**, multi-turn collusion with a victim
  ([PREREG_MULTITURN_V2.md](PREREG_MULTITURN_V2.md)). P2 (methods audit) at low priority.
- Cloud (Delta): the 32B look runs in bf16 there (MLX 4-bit closed, v4 A10). Phase 0 FAILED (max |ΔLD| 11.25, driven by boundary items item_051/071); the cloud ladder waits on diagnostic 25552411. Never pool Mac and Delta scores.
- The headline is chosen after the 32B v4 look and the mt2 gates. Process and quality gates:
  [ORCHESTRATION.md](ORCHESTRATION.md), [QUALITY.md](QUALITY.md).

## Docs
[RESULTS.md](RESULTS.md) (pre-registered bars and passes) · [LOG.md](LOG.md) (every run, including failures) ·
[ADVISOR.md](ADVISOR.md) (beliefs and decisions) · [DISCOVERIES.md](DISCOVERIES.md) · [BACKLOG.md](BACKLOG.md) ·
[ORCHESTRATION.md](ORCHESTRATION.md) (process) · [DESIGN.md](DESIGN.md) · literature: [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md)
