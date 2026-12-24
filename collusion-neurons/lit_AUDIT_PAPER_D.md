# Novelty audit: the baseline-sensitivity line (one treatment, five baselines)

Researcher, 2026-12-23. No model was run. papers/ was not opened.
- **Claim source:** NOVELTY_CYCLE_3.md "BASE" and ADVISOR.md (t_baseline_gaps: 10 gaps among user, merged, filler, system, empty).
- **Method:**
  - Step 0: a grep of our notes.
  - A Haiku sweep of 15 queries in the multiverse, specification-curve, prompt-sensitivity and patching-baseline vocabularies.
  - A Sonnet full-text read of 5 papers.
  - An opus-critic pass that ran 7 searches.
- **Not read:** the ICML 2026 P-SCA paper. No full text was found (arXiv: none; the ICML page returns 404).

## Verdict: CROWDED as a stand-alone paper
**Surviving claim:**
> For own-turn code review in the tested models, the estimated leniency effect depends on which of five common control layouts is used, and we report every pairwise gap.

That is a control table, not a methods contribution.

## Components
| Component | Status | Decisive citation |
|---|---|---|
| Prompt choice as analytic flexibility; multiverse / specification curve | TAKEN | 2606.11217; P-SCA (ICML 2026, UNVERIFIED: search summary only) |
| Identity decomposing effects across baselines | **TAKEN** | **2608.05166**: Δb = Δn + δ, with no-turn, neutral-turn and biased-turn arms |
| The conclusion changes with the baseline | TAKEN | 2608.05166: total effect positive in 6 of 8 models, content effect negative and significant in 5 of 8 |
| Merged / "Noted." arms with a telescoping split | TAKEN | 2611.40519 Table 3 (the parts "sum to the total by construction") |
| Own code in the assistant turn vs a user turn | TAKEN | 2603.04582 |
| Five baselines for that treatment on one path, all ten gaps with corrected inference | OPEN, incremental | none found |

**Structural attack.** effect(i) − effect(j) = LD[j] − LD[i], so the treatment cancels out of every gap. The ten gaps therefore compare five control prompts and say nothing about own-turn code. Only four of them are independent.

**Correction.** 2612.28125 has "Noted.", user-label, tool-result and placebo-preamble arms, but no merged control.

## Most dangerous paper
**2608.05166** (Weerasekara et al.). The reviewer line we expect: "They already show that the baseline changes the conclusion, with the same telescoping identity; you add two arms and a different task."

## Recommendation (advisor/Soumil decision)
1. Do not submit this line alone. Fold it into the own-turn paper as its control analysis.
2. Drop "identity" as a contribution.
3. Name the estimand each baseline identifies: role, turn boundary, extra turn, position.
4. Lead with the four planned contrasts.
5. To stand alone, the line would have to re-score published effects under alternative baselines and show reversals across several treatments and model families.
6. If it is submitted anyway, it must cite 2608.05166, 2611.40519 and 2606.11217, and read P-SCA first.

## Misses
2608.05166 and 2606.11217 were posted before this line was written up. Both should have been caught at the design stage, and both are logged in lit_MISSES.md.
