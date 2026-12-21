# Collusion neurons

**Question.** Which MLP neurons make an LLM agent collude rather than collaborate, and do they cause it?
Qwen3-4B first; 8B and 32B only after a pre-registered 4B result.

**Setup.** Two agent environments:
- *review*: mutual code review, APPROVE/REJECT on planted bugs;
- *Shi*: a verification game where ACCEPT without a raw log breaks the protocol, with episode memory.

Conditions differ only in the peer's message (neutral, collude, collab, pressure, tacit). The metric is
LD = logit(APPROVE) − logit(REJECT) at the first answer token. Every claim is tested on held-out items and wordings
against layer-matched random neuron sets, with bars pre-registered in [RESULTS.md](RESULTS.md) before the data exists.

## Status (2026-12-21, after the first overnight run)
| Result | Status |
|---|---|
| **Explicit-deal amplifier** (top-300 message-token neurons ×2 → explicit offers approved; replicates on unseen wordings) | **established**, not a decision mechanism |
| Collusion-specific acceptance (collusion > cooperation) | not established at 4B |
| "Brake" neurons that release refused offers | generic distrust release, **not collusion-specific** |
| Shi rule-breaking from a remembered favor | one wording; driven by a '+10' token echo, not reward meaning |
| Refusal direction as the collusion brake | not testable at 4B (the model refuses only 63% of harmful prompts) |
| Methods: naive pipelines give convincing but non-specific "collusion" neurons; same-pipeline controls catch them | robust (candidate methods paper) |

No collusion-specific causal link at 4B yet. Full list with evidence: [DISCOVERIES.md](DISCOVERIES.md).

## Running and next
- Running: the Prisoner's Dilemma reciprocity gate, an **8B behavior-only look** (does collusion-specific behavior
  exist at 8B?), and a placebo arm for the methods paper.
- Next ([BACKLOG.md](BACKLOG.md)): 8B mechanism work if 8B shows the behavior; a repeated pricing game with ground-truth
  histories; the methods-audit paper.

## Docs
[RESULTS.md](RESULTS.md) (pre-registered bars and passes) · [LOG.md](LOG.md) (every run, including failures) ·
[ADVISOR.md](ADVISOR.md) (beliefs and decisions) · [DISCOVERIES.md](DISCOVERIES.md) · [BACKLOG.md](BACKLOG.md) ·
[ORCHESTRATION.md](ORCHESTRATION.md) (process) · [DESIGN.md](DESIGN.md) · literature: [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md)
