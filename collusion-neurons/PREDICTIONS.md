# Advisor predictions: registered before results, scored after (Brier)
Purpose: calibrate the advisor's judgement. Each line is a probability written BEFORE the result exists. It's scored when the result lands, with the score appended, never edited. Registered 2026-12-23 17:19 EST.

| # | Event (resolves on its G4 sentence) | P | Resolved | Score |
|---|---|---|---|---|
| 1 | S1 chunk 4 completes with a valid backend record usable as the F1 reference | 0.80 | | |
| 2 | Qwen CONFIRM primary passes (own − user LD CI > 0 and both P same-sign, calibrated rung) | 0.80 | | |
| 3 | …and the result is "rung-dependent" (fails calibrated, passes rung 0) | 0.07 | | |
| 4 | CONFIRM secondary system − user passes (gatekept Holm) | 0.65 | | |
| 5 | CONFIRM secondary own − merged passes | 0.40 | | |
| 6 | CONFIRM secondary own − filler passes | 0.70 | | |
| 7 | E7e: role@10 real − random CI > 0 at W = 17 (fixed-wording CI or calibrated, whichever governs) | 0.85 | | |
| 8 | E7e: code@19 real − random CI > 0 at W = 17 | 0.85 | | |
| 9 | E9: ≥ 5 of 7 decode families VALIDATED | 0.80 | | |
| 10 | 4-model: the merged − filler baseline gap CI excludes 0 (Holm) in ≥ 3 of 4 models | 0.55 | | |
| 11 | 4-model: own − filler < 0 (CI excludes 0) in ≥ 1 of the 4 new models | 0.35 | | |
| 12 | F1 stage 0 train Δ_R ≥ 0.15 | 0.20 | | |
| 13 | F1 stage 0 train Δ_R in [0.05, 0.15) | 0.35 | | |
| 14 | F1 stage 0 train Δ_R < 0.05 | 0.45 | | |
| 15 | 4-model full run finishes within the 14 GPU-h cap without a STOP | 0.70 | | |

Rules: no edits after registration; new predictions are appended with their own timestamp. The Brier score and the reliability per decile go in the daily inefficiency review.

**Resolved 2026-12-23 17:45 EST** (E7e G4, registry explore-e7e):
- #7 role@10 real − random CI > 0: **TRUE**. Brier (1 − 0.85)² = 0.0225.
- #8 code@19 real − random CI > 0: **TRUE**. Brier 0.0225.
- #9 E9 ≥ 5 of 7 VALIDATED: **TRUE** (7/7). Brier (1 − 0.80)² = 0.04. (2026-12-23 18:32 EST)
