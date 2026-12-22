# Critic check: P1 family D under item-varying shifts (before any audit output)

Written 2026-12-21 ~19:35 by opus-critic (Opus 5.6), read-only. Sim script, C kernel and outputs are in results/critic_sims/ (p1_familyD_centring_sim.py, p1d_cauc.c, p1d/*.txt); the scripts point at the session scratchpad. † = critic's sims.

**Verdict: a defect, the same as the ladder's.** It mostly costs "preserved" rather than producing a false "loss".
- Item-centring fixes it for shifts shared by an item's two versions.
- It does not help when the shift is mostly item × quality, which is what v4 suggests (r = 0.22).

## Statistic
- Within each set (sender P, neutral tone), all 40 correct × 40 buggy items are paired, over 2 × 2 positions, then averaged over 20 sets.
- The anchor uses 8 after-code wordings against F after-code.
- Every item appears in both qualities, so 39/40 pairs are cross-item.

## Decision rates†
- Shown as preserved / loss, averaged over the L/S/N rows; the remainder is inconclusive.
- Setup: 300 worlds, boot 2,000, wording SD 1, mean shift −5 LD, v4 8B item baselines.
- Rule: the analyzer's `auc_contrast` + `decide_disc` (Holm), plain percentile, not calibrated.

| World | Raw | Centred |
|---|---|---|
| (a) constant | .89/.00 | .92/.00 |
| (b) SD 4, r = 1.0 | **.13/.05** | .91/.00 |
| (b) SD 8, r = 1.0 | **.00/.18** | .91/.00 |
| (b) v4 correct-code shifts, both versions | **.14/.18** | .92/.00 |
| (b) v4 buggy-code shifts, both versions | .34/.00 | .92/.00 |
| (b) SD 4, r = 0.5 | .09/.05 | .27/.02 |
| (b) SD 4, r = 0.2 | .07/.06 | .15/.02 |
| (c) SD 4, r = 0 | .07/.06 | .10/.02 |
| v4 shifts, each quality its own | .55/.02 | .48/.03 |
| (d) correct −1 LD extra | .37/.45 | .40/.55 |
| (d) correct −1 extra + item SD 4 | .05/.24 | .39/.55 |
| (d) correct −2 extra + item SD 4 | .01/.60 | .02/1.00 |
| (d) 10% of items, correct −20 | .07/.32 | .09/.33 |
| (d) same + item SD 4 | .01/.37 | .09/.32 |
| (d) item × set × quality noise, SD 8 | .00/.54 | .00/.54 |

- At r < 1 the shift is not uniform within an item. The centred ΔAUC is then truly negative (−.003 to −.006), so "inconclusive" there is not a mislabel.
- No material power loss; large gains when item shifts vary.

## Null size of the centred statistic†
1,000 worlds, two-sided, nominal .05:

| Wording SD | L/S/N | Anchor |
|---|---|---|
| 0.48 | .032–.062 | .009–.055 |
| 1.0 | .043–.060 | .040–.057 |
| 2.7 | .058–.071 | .058–.073 |

- A12 calibration must be re-run on the centred statistic.
- The anchor's centred null mean is not 0 (down to −.003), so its simulated true value must be subtracted. Doing so cut its worst size from .16 to .0675 (9 datasets × 400 sims).

## Estimand
Centred ΔAUC measures separability net of each item's own shift, so a threshold that moves differently by item counts as criterion. "Preserved" therefore does not mean one fixed cut-off across items separates as well as before; raw ΔAUC addresses that question.

## Recommended A14 (critic's text)
> Family D is decided on item-centred ΔAUC. In every bootstrap draw, each item's cell − F LD shift (mean over both qualities, positions and the draw's columns; anchor: its wordings minus F after-code sets) is subtracted from that item's cell LDs. The set-stratified ΔAUC, ±0.02 TOST, and Holm loss rule then apply unchanged. Size and calibration (A12) are recomputed on the centred statistic, subtracting the anchor's simulated true value. Raw ΔAUC is reported beside, no bar, as "pooled separability across items". The correct–buggy correlation and SDs of item shifts are reported per row. Claims read "discrimination net of item-specific shifts".

## Limits
- The v4 correct-code shifts are old-bank pressure − neutral.
- The worlds give all four rows the same shift type.
- Calibrated decision rates were not simulated.
- The analyzer changed mid-run (ff03c543 → 30ab520f); the main table was identical under both.
- Real P1 behaviour is UNVERIFIED.
