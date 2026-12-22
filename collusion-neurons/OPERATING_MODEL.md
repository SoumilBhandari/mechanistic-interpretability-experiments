# Research operating model v2 (Soumil, adopted 2026-12-22)

Warrant stays first. This model changes WHERE rigour is spent. Rulebook version: v2.0. A new rule gets an impact check against frozen studies within the hour, and applies prospectively only.

## Lanes
| | EXPLORE | CONFIRM |
|---|---|---|
| Data | train split only | sealed held-out split |
| Budget | ≤ ~2 h compute per question | as costed, ledgered |
| Paperwork | **question card**: 3 lines written BEFORE the run (question, metric, what would change our mind). No prereg, no amendments | executable prereg (code + tests), shared frozen stats library, reimplementation, planted control, fp32 |
| Output | registry row at rung 0 and a HIGHLIGHTS.md line, with numbers verified against the raw files | rung ≥ 1 |
| Methods | prompting, probing and steering before neurons | per prereg |

**Stage 0:** a run of ≤ 30 min on the real model (saturation, comprehension, format) comes before any amendment after G1.

**Fast lane:** jobs under 15 min run at the next job boundary. A job whose output can't yet be read never gets top priority.

**Problem selection** (per direction, and required for core switches):
1. ≥ 10 candidate questions;
2. a tournament ranking;
3. an Opus full-text novelty check on the top 3;
4. an EXPLORE signs-of-life test.

Soumil assigns CONFIRM compute. Every direction is time-boxed to 2 weeks, with one kill-or-extend decision by Soumil against a proxy task.

**Coordination:** agents work from the repo at HEAD. Operational issues are settled without Soumil. Anything sent to Soumil has passed G4 and cites file and sha.

**Write early:** keep HIGHLIGHTS.md current, and start private paper drafts while results come in.
