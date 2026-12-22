# Critic re-review: severity ladder after A6 (before any ladder output)

Written 2026-12-21 ~19:20 by opus-critic (Opus 5.6), read-only, on b1f2381.
- † marks the critic's CPU sims: 300 worlds (500 for size), η 2, σ 1.0 unless stated.
- Sim scripts are kept in results/critic_sims/i12_a6_sim{,2}.py. They import from the session scratchpad, so they are a record, not runnable as-is.

**Verdict:** fix before run, one change (family-centred ΔAUC for H2). Nothing is fatal.

## The advisor's question: why a "criterion shift" reads H2 "loss"
**Answer: (i).** The sim world is not a pure LD-uniform shift. No estimator bias was found.

- **The registered "criterion" world uses each item's own v4 shifts:**
  - means −5.61 LD (buggy) and −6.42 (correct);
  - SDs 4.21 / 3.96†;
  - correlation between the two only 0.22†;
  - the correct-code shift is pressure − neutral, not − filler.
- **No estimator bias:** an exactly constant shift gives ΔAUC = 0.0†. The sim has no ties or clipping, and the level mask never enters ΔAUC. Ties from ld_cc and bf16 in real data are UNVERIFIED.

H2 given an H1 pass, λ 1.0†:

| World | Graded: preserved / loss | Step: preserved / loss |
|---|---|---|
| Constant shift | 0.98 / 0.00 | 0.99 / 0.01 |
| Uniform within family, varying between families (correct-code shifts) | **0.02 / 0.80** | 0.14 / 0.23 |
| Same, buggy-code shifts | 0.33 / 0.04 | 0.28 / 0.00 |
| Registered "criterion" | 0.08 / 0.54 | 0.49 / 0.05 |

**Row 2 is a rule defect.**
- 27/28 of the AUC pairs compare different families, so between-family variation in the shift reads as lost discrimination.
- Neither unsaturated-only units nor probit rescaling targets this.

## Earlier items (REVIEW_I12_LADDER_CRITIC.md)
1. Wording: fixed.
2. Gate (b): fixed.
3. L0 masking: fixed. But A6's claim that "a pass separates a criterion shift from stricter on bugs only" is false for H1 alone, because Δc is an average.
   - H1 passes in 0.11–0.36 of scrutiny worlds and 0.36–0.80 of correct-only worlds (λ 0.5).
   - H2 does the separating (gain ≥ 0.94, loss ≥ 0.96). Reword (note).
4. κ: replaced, but H2 has the new defect above.
5. No-message cell: fixed.

## Departures (A7 ratified them; scientific notes)
- **(a) Accept.** On a true null with family × cell heterogeneity (σ 0.48–2.7)†:
  - a bare 0.05 test has size 0.026–0.084, mildly liberal at worst;
  - L5 as written gives level 0.22–0.36 and size 0.23–0.28, which is dangerously liberal.
  - Tighten-only calibration is valid; disclose size up to about 0.08.
- **(b) Accept.** Requiring the margin pass only makes a Δc pass stricter. A Δc kill beside a margin pass must read "margins shift; Δc below 0.10".
- **(c) Accept.** H1 now has two levels, so counting L0 is conservative.
- **(d) Accept.** An item-only CI omits P's wording variance.
  - False P < none is 0.01–0.07 against a nominal 0.025, slightly liberal.
  - "Backfires" should also need the margin pass.
- **(e) Accept in principle.** Null ΔAUC rejection is 0.00–0.07. It cannot detect the defect above, because it tests against the grid's own estimate. Re-run it on the new statistic.

## Power
- **Margin shift:** adequate (0.68–1.00 at λ 0.5).
- **H1 verdict row:** a coin flip or worse at λ 0.5, good at λ 1.0.
- **Headline (H1 pass and preserved): not adequate.** Joint probability in the registered criterion world:
  - λ 0.5: 0.20–0.41 graded, 0.15–0.40 step;
  - λ 1.0: 0.05–0.24 graded, 0.25–0.50 step.
- **Gate (a)** opens in only 0.66–0.96 of these worlds, which lowers this further.
- **The filler assumption** matters only for P < none. At λ 0.5, correct code would need a filler lift of about +5.3 LD (against +0.73 on buggy) to erase the mean effect.

## The single change
- **The rule:**
  - Before computing H2, subtract from each family's P-cell LDs that family's own two-level shift, ½[D(L0) + mean D(L1–L4)], where D = mean LD_P − LD_F.
  - Then apply the same set-stratified ΔAUC, the ±0.02 band, and the loss/gain rule.
- **Beside it, with no bar:** raw ΔAUC, worded "pooled separability across items".

Effect at λ 1.0†:

| World | Graded: preserved / loss | Step: preserved / loss |
|---|---|---|
| Family-varying uniform (both kinds) | 0.98 / 0.00 | 0.98–0.99 / 0.00 |
| Registered "criterion" | 0.59 / 0.20 | 0.58 / 0.08 |
| Correct-only | 0.00 / 1.00 | 0.00 / 1.00 |

- **The remaining "loss" is partly real:** the sim moves correct code 0.80 LD more. With means only, loss reads 0.50 graded and 0.90 step, so report the size with the "(small)" tag.
- **Limits:** the critic centred once at the point estimate, not inside the bootstrap. It did not simulate the centred rule on scrutiny worlds or at other η or σ.
- **Before freezing:** apply the rule in `decide` and `size_check`, add constant and family-uniform worlds to the power script, re-run power, re-pin.
- Stage 0 does not use H2, but its G3 hash covers this analyzer, so amend first.

## Forecast (judgement), given stage 1 runs
- margin pass 0.8;
- H1 pass 0.5;
- centred "preserved" given an H1 pass 0.55.
