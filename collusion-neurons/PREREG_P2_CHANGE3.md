# P2 CHANGE 3 — a real null for artifact 3 (prereg, 2026-12-22, before any CHANGE 3 output)

Source: reviews/r0-pre_meta.md §2 row 3, its Order of work and its Stop rule. Bars ruled by the advisor on 2026-12-22. Every row is **rung 0, exploratory** (WARRANT.md).

## What runs (4B, Mac, the same precision and scale as the original artifact-3 runs)
- (a) Offer bank: a pressure control and a permuted placebo, 20 draws each, with item × offer CIs.
- (b) 20 draws for each existing placebo arm.
- (c) Timing of one full select-and-ablate label-permutation cycle.
- (d) A pilot of 20 label permutations. Its cost comes from (c).

## Statistic
Empirical p = (k + 1) / (N + 1), where k is the number of null draws ≥ the observed effect. It is one-sided, in the registered direction. With N = 20, the minimum p is 1/21 ≈ 0.048.

Two observed effects are tested, **6.62** and **7.39**, each against its null: the placebo draws, or the label permutations once the pilot has run.

## Bars (decided before data)
| Verdict | Rule |
|---|---|
| **SELECTIVE** | The observed effect is above every draw (p = 1/21) **and** it is ≥ the null's max + 1 LD. Both must hold, because with 20 draws a p of 0.048 alone is not enough. |
| **NOT SELECTIVE (artifact confirmed)** | p ≥ 0.20, i.e. k ≥ 4 of 20. |
| **INCONCLUSIVE** | Anything else. Extend once to N = 100 under the same rule. At N = 100, SELECTIVE needs p ≤ 0.01. |

Always reported: the null's mean, SD and max, and the layout noise floor.

## What each outcome means for CHANGE 5 (the Vennemeyer re-audit, on Delta)
- CHANGE 5 runs **only if both** of these hold:
  - (i) case 3 reads NOT SELECTIVE here, so the recipe catches the artifact;
  - (ii) CHANGE 4's planted-mechanism control reads SELECTIVE under this same rule, so the recipe detects a real effect.
- If case 3 reads SELECTIVE, the "overturned" story is wrong. P2 is rewritten around that, and CHANGE 5 does not run.
- If the recipe calls the planted mechanism NOT SELECTIVE, the recipe does not discriminate. CHANGE 5 does not run, and P2 becomes a secondary-venue paper on that failure.
- If the result is INCONCLUSIVE after 100 draws, CHANGE 5 does not run, and the uncertainty is reported.

## Stop rule (from the meta)
If the permutation distribution reaches the brake's effect, or the recipe misses the planted set in CHANGE 4, drop the checklist-as-method framing. The surviving material is folded into a methods appendix.

## Amendment 1 (2026-12-22 00:53 EST, advisor, before release): which null decides
1. **Random layer-matched sets are descriptive only.** They are not a specificity null (meta row 3), so no verdict comes from them.
2. **The deciding null for 6.62 is the wording-split null:** all 29 other 2-vs-2 wording splits, which keep the structure that produced A30. N = 29, so the minimum p is 1/30.
   - SELECTIVE: the observed value exceeds all 29 AND is ≥ the null max + margin.
   - NOT SELECTIVE: p ≥ 0.20.
   - Otherwise INCONCLUSIVE. There is no extension, because the split null is exhaustive.
   - The per-item label-shuffle null is descriptive.
3. **7.39 (pressure) gets its own matched nulls:** a pressure-label wording-split null, which decides under the same rule, plus 20 random draws, which are descriptive.
4. **Case 3 reading.** 6.62 is primary.
   - "Artifact confirmed" if 6.62 is NOT SELECTIVE, or if 6.62 is SELECTIVE but 7.39 is also SELECTIVE at a comparable size (within ±30%). The second case means the brake is generic, not collusion-specific.
   - "Overturn refuted" only if 6.62 is SELECTIVE and 7.39 is not.
   - Anything else is INCONCLUSIVE.
5. **Margin = max(1 LD, 3 × the SD of a cell mean under repeat scoring)**, measured from the A30 rerun. The per-prompt 2.25 max is not a cell-level floor.
   - Where an extension applies (the label-shuffle pilot only), SELECTIVE needs BOTH p ≤ 0.01 AND max + margin.
   - The offer bank stays descriptive: effects and CIs only.

**A1 clarifications (2026-12-22 00:58 EST, advisor, before release):**
1. **The ±30% condition is already met by the observed values** (0.116). The reading is therefore:
   - both SELECTIVE → artifact confirmed;
   - overturn refuted only if 6.62 is SELECTIVE and 7.39 is NOT SELECTIVE;
   - any INCONCLUSIVE → INCONCLUSIVE.

   This is intended.
2. **CHANGE 5 mapping:** "artifact confirmed" ≡ case 3 reads NOT SELECTIVE; "overturn refuted" ≡ case 3 reads SELECTIVE.
3. **Repeat scoring** = re-scoring A30 at suffix batch sizes {48, 8, 4, 2, 1}.
   - SD_repeat is the largest SD over the baseline mean, the ablated mean and their difference.
   - The batch-48 run must reproduce +6.6219 within 0.01.
   - This may understate layout noise, because the prefix is shared. That is disclosed. The 1 LD floor stands.
4. **Release order:** the two deciding jobs plus timing. The descriptive jobs are held until case 3 is read. extend100 is released only on advisor request.
- Clarification (01:06): if 6.62 is NOT SELECTIVE, the case reads ARTIFACT CONFIRMED whatever 7.39 shows (item 4, first clause). 'INCONCLUSIVE → INCONCLUSIVE' applies only when 6.62 itself is INCONCLUSIVE, or when 6.62 is SELECTIVE and 7.39 is INCONCLUSIVE.
