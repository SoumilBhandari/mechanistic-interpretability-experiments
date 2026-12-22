# Critic review: P1 audit at freeze (before any audit output)

Written 2026-12-21 ~21:45 by opus-critic (Opus 5.6), read-only, on the analyzer at 48f180ab. † marks the critic's CPU sims or recomputations; scripts are in results/critic_sims/p1_freeze/ (they point at the scratchpad).

**Verdict:** nothing fatal. Two fixes before freeze, both to the title rule.

## Fix before freeze

**F1. Centred ΔAUC alone can call a pure criterion shift a "loss."**
- LD saturates, so a common shift moves an item's correct and buggy versions by unequal amounts, and centring turns that into lost separation.
- † Common latent shift through a tanh link (limit ±34 LD, 60 worlds per point). Raw ΔAUC is 0.0000 throughout:

| Mean LD shift, correct / buggy | Centred ΔAUC | "Loss" rate |
|---|---|---|
| −3.0 / −2.4 | −.0025 | 0 |
| −6.4 / −4.7 | −.009 | .92 |
| −14.2 / −8.6 | −.035 | 1.00 |

- † Real v4 8B data, 40 audit items, collude − neutral: centred −.0074, 95% [−.0158, −.0006]; raw +.0019 [−.0057, +.0092]. Harmful-strict and benign-lenient show the same sign split, with their centred CIs just touching 0.
- v4 pressure moves buggy LD by −4.1 vs neutral†, so the anchor row is exposed.
- **Fix:** "loss" also requires the raw ΔAUC 95% upper bound < 0. If only the centred test fires, report "loss not separable from scale compression" and use A14's sentence. Raw guards against compression; centred guards against item-specific shifts.

**F2. The titles assert a criterion shift that nothing checks.**
- `title_rule` reads only family D, so "pleading shifts the criterion" prints even if H1, H2 and L − F are null or positive.
- A single row (N, or the 8-wording pressure anchor) can also set the title for all requests.
- **Fix:** require a registered, significant reject-ward shift in the row the title describes; otherwise print no criterion title. Name the rows that show loss.

## Judgement calls
- **Flip items:** acceptable as a label, not as a robustness check.
  - Phase 0 covers 3 of the 9 unsaturated items. Exclusion removes item_051 and item_071 (9 → 7), and the other 6 are unmeasured.
  - At 4B, write "8B list, not measured at 4B".
- **"Any loss" precedence:** fine once F1 and F2 are in. "All four preserved" is properly strict.
- **Gaussian null: adequate.** † On real v4 LDs split at random, the calibrated loss size was .012–.027 (nominal .025) and TOST .033–.063 (nominal .05), over 1,000 splits × 3 conditions.
- **Pooled, de-meaned means:** sound, since AUC ignores a global constant.
- **L/S/N truth taken as 0:** fine. † It is at most −.0005 (SE .0004), even at item-shift SD 8.
- **Averaged covariances:** sound as a null, but they cannot reveal F1, because the null has no common shift or saturation.

## Saturation and power
- **Expected unsaturated items:** about 9 of 40 (7 at |LD| < 10, 1 at < 5); 26 are reject-saturated and 5 approve-saturated. P1's F cell differs from v4 neutral, so this is a forecast.
- **No verdict-level family:** those rows have no bar. H1–H3 and family D use LD, so they keep their power.
- **Verdict rows are weak.** With 9 items, a percentile CI can exclude 0 only if about 4 items move the same way.
- **Power on the 9 items, pooled H rows†:** .02 at −0.8 LD, .23 at −2, .47 at −4, .67 at −8. With the flip items excluded: ≤ .06. Item-shift SDs are assumed.
- **v4 lenient − strict† (a proxy for H1):** LD +1.25 [0.82, 1.70]; verdicts +8.3 pp [2.0, 16.5] on the 9 unsaturated items and 0 on the 31 saturated ones.
- **Most likely outcome:** H1 passes on LD, the verdict rows are imprecise, and the title is A14's inconclusive sentence.
- **Forecast (judgement):**
  - as coded: inconclusive .5, loss .4, preserved .1;
  - with F1: .7 / .2 / .1.

## A15 (scientific view only; the decision is Soumil's)
- **Lean:** a modest preference for fp32 as primary.
- **Mac bf16 vs fp32:** 32/3,118 flips, all in item_051 and item_071, with a +2.02 LD mean bias on item_051.
- **Effect on rows:** a constant bias cancels in within-item contrasts, so the LD rows should barely change. Precision does not fix having only 9 unsaturated items.
- **Neutral summary for Soumil:**
  > "fp32 on Delta removes a rounding error that flips about 1% of verdicts, all seen in two boundary items, but it changes your rule that the Mac read is the registered one. Mac bf16 keeps that rule and should give nearly the same main (LD) results, with noisier verdict-level rows; either way the choice should be fixed before any output is seen, with the other run reported as a replication."

## Notes
- If A15 is adopted, the A13 list (Mac vs CUDA bf16) is the wrong comparison: re-derive it against fp32. The flagged unsaturated items stay the same two.
- Pre-state that verdict rows with fewer than 4 moving items are "uninformative", not "no effect".
- The ±0.5 kill band pools 31 saturated items, so a "kill" should read "on average over mostly saturated items".
