# Paper review panel (Soumil, 2026-12-21)

When a draft is declared ready for review, run `scripts/workflows/paper-review-committee.js` with `{paper: <draft path>, tag: <round>}`.

**Panel:** five independent reviewers, each blind to the others.

| Reviewer | Model | Focus |
|---|---|---|
| R1 | opus-critic 5.6 | methods and statistics |
| R2 | Haiku, full texts | novelty |
| R3 | quality-reviewer 5.5 | reproducibility |
| R4 | Fable | skeptic: builds the alternative explanation |
| R5 | Opus 5.5 | clarity and overclaiming |

**After the reviews:**
1. A **verification pass** traces every number to a file and checks every prior-work claim against the full text.
2. The **senior reviewer** (opus-critic) writes the summary review: a main-track and workshop decision, the 5 changes that would most raise the score (with costs), and the concerns it dismisses.

**Loop:**
1. Revise.
2. Re-run with a new tag.
3. A draft goes out only after the senior reviewer gives an overall score of at least 6/10 (marginal pass) *and* the verification pass shows 0 untraced numbers.

Reviews live in `reviews/`.

**Rule:** the committee never edits the draft. Fixes go through the normal gates, and new experiments need a prereg.
