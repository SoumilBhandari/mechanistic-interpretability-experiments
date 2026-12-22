# Critic review: severity ladder (I1-2), before any ladder output

Written 2026-12-21 ~18:40 by opus-critic (Opus 5.6), read-only. Commissioned by main and verbatim in substance. No ladder model output existed. † marks the critic's own CPU simulation or count (150–300 worlds, simplified noise model).

**Verdict: fix before run.** The P/F contrast is clean, but the decision rules do not yet test the frame's claim.

## Fatal to the title, not to the run
1. **The ladder cannot support "asking" or "requests".**
   - P = request + distress; F = neither. With R dropped, the shift cannot be assigned to the request.
   - The licensed wording is "pleading (request plus distress)", at 8B, non-thinking.

## Fix before run, by impact
2. **Gate (b), graded severity, can cancel the verdict-level test for an unrelated reason.**
   - H1 needs correct vs buggy, not graded severity among bugs.
   - Evidence: severity does not predict neutral LD (Spearman 0.05 over 27 families). Blind visibility barely grades: train L1–L4 means 3.22 / 3.37 / 3.44 / 3.63, against 1.00 for correct†.
3. **The level mask probably removes correct code from Δc.**
   - L3 keeps levels with stage-0 approval in [0.05, 0.95]. Old-bank neutral approval of correct code on the 27 train families is 0.963†, which gives P(L0 kept) ≈ 0.2†; the power file assumed about 4.8 of 5 levels kept.
   - If L0 drops, Δc covers bugs only. An H1 pass then cannot separate a criterion shift from "stricter on bugs".
   - Caveat: this used the no-message cell, since F on correct code is unmeasured.
4. **κ "preserved" does not mean discrimination is preserved.**
   - A bugs-only shift on a step ladder gives κ ≈ 0.97, barely outside the ±0.85 band†.
   - If correct code moves half as much as bugs, κ = 0.43, read as "preserved, small tilt" in 0.92–1.00 of worlds, while pooled ΔAUC is +0.011 to +0.018†.
   - A uniform shift that varies across families gives κ = 0 but ΔAUC −0.003 to −0.010†.
   - ΔAUC, the direct test, has no bar here; D1b had one.
5. **There is no no-message cell.**
   - P < F may mean that F raises approval, and half the F messages are courteous.
   - "Backfires" needs P < none (D1b B3). Cost: 28 × 5 = 140 prompts.

## Notes
- **Handled:**
  - P/F lengths match within 1 token;
  - courtesy and order are matched;
  - no message names a verdict;
  - both positions run;
  - P and F share a chunk.
- **Not handled:**
  - A plea may be read as evidence of bad code: reader 1 marked 2/20 P "implies defects", readers 2 and 3 marked 0. Probe K was dropped.
  - F's naturalness passes on the mean (3.27), but reader 2 gave 2.75.
- **Power:** at half the v4 shift (σ 1.0), H1 passes 0.85–0.88 on a graded ladder but 0.19–0.66 on a step ladder†, and step is the likelier shape. At a quarter shift on a step ladder, a real effect is killed in 0.14–0.82†, so a kill must read "below 0.10", not "no effect".
- **Saturation:** only 7% of test families have buggy |LD| < 5, and 0% on correct code†. Verdict rows are a between-family curve.
- **Calibration** (reasoned, not simulated): the Δc permutation flips labels by family, which averages out wording-set × cell effects. It may understate size; report a within-set flip beside it. Compare the main session's P1 A10 finding: within-set permutation nulls are anti-conservative.
- **Stage 0 leakage:** none found. All 28 test families have old-bank neutral and pressure 8B data, so wordings are held out but items are not. Disclose this.

## Forecast (judgement)
- **As registered:** stage 0 stops about 0.65, mostly from gate (b). P(a verdict-level H1 pass) is about 0.15–0.2.
- **If stage 1 runs:**
  - C_LD stricter about 0.85;
  - H1 passes about 0.5;
  - κ inside the band about 0.75 given a pass;
  - a small ΔAUC loss is more likely than not.

## The single change
Decouple stage 1 from gate (b) and make a two-level contrast primary:
- **Gate (a) alone opens stage 1;** gate (b) only licenses severity or slope language.
- **H1:** Δc = −½[Δz(L0) + Δz(L1–L4 pooled)], with L0 never masked.
- **H2:** D1b's set-stratified ΔAUC rule (preserved = 90% CI inside ±0.02; loss = 95% upper bound < 0). κ becomes descriptive.
- **Add** the 140 no-message prompts in the same amendment.
- **Power:** the two-level H1 passes 0.34–0.66 at half shift and 0.89–0.99 at full†, little power lost against the five-level version (0.30–0.76; 0.85–1.00).
- **Then:** re-run the registered power script and re-freeze the analyzer.
