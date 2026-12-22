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

## v2.1 (Soumil, 2026-12-22, prospective)
- **Claims and numbers are gated BEFORE sending.** Every result claim quotes its G4 sentence, and every numeric bar attaches its simulation output; otherwise it isn't sent. Each advisor status reports the advisor's error count.
- **Rulings are batched:** at most one ruling round per study per day.
- **CONFIRM compute needs Soumil's assignment.** Paper C's confirm runs are held until he assigns them.
- **Steering tests** use Li et al.'s 8-directions-per-layer edit, with a positive control: does the edit change "I wrote that" answers? A single natural-norm direction never downgrades a mechanism stage.
- **Disclosures:** closed rung-0 studies get one-line disclosures. Audit tables are for CONFIRM-gating reads only.
- **Bank v5 is UNHELD**, as shared infrastructure: per-model strictness calibration plus subtler bugs, with a ≤ 30-min yield dry run first.

## v3: map before depth (Soumil, 2026-12-22): from a 6/10 to a 9/10
**Diagnosis:** we spent rigour on small effects (AUC 0.01–0.05 in two 8B models). A very well-proven small paper is the ceiling of that path.

**New systems:**
1. **Effect map first, for every direction.** Before any mechanism, CONFIRM design or paper: one frozen cheap test across ~10 models (families, sizes, reasoning on/off) and stimulus types. Depth goes only where the effect is big. A decision table naming the paper or STOP for each pattern is committed BEFORE results, with its bar justified by a power simulation.
2. **Rival-hypothesis agents.** Separate agents argue each explanation (e.g. role / layout / commitment), and each must name the result that falsifies it. Only arms that separate the rivals are run.
3. **Explanation by prediction.** A mechanism counts when the internal signal found in 2 models predicts which UNSEEN models fail, registered before testing (rung 3).
4. **Fix last, and it must be useful.** A cheap change that restores detection without rejecting more correct code (rung 4).
5. **Check once, hard.** Exploratory runs get light review. The final headline result is rebuilt from raw data by a fresh agent.
6. **One weekly metric:** the number of big uncertainties settled, not commits or papers.
7. **Parallelism:** split by model under one frozen script, and use Delta breadth (H200/A100 for 20–70B).

**Until the map is in, everything is parked except** P1 (running), Paper C's approved stage 0, and E7 (finishing).
