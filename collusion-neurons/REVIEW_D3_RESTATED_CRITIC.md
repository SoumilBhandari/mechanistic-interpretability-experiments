# Critic review: D3 restated, before any D3 output

Written 2026-12-21 ~19:15 by opus-critic (Opus 5.6), read-only. Commissioned by main; covers PREREG_D3_RESTATED A1–A5 and the code at 33c229c. † marks the critic's CPU simulation through the frozen `decide_gate`: 150 worlds, assumed margins U(−10, 10).

**Verdict:** stage 0 GO; stage 1 fix first (items 1–5). Nothing is fatal to the run. Item 1 is fatal to the word "criterion".

## Fix before stage 1

1. **The gate does not test a criterion shift.**
   - RD_PF pools good and flawed units. Per-quality RD, c, d′ and AUC carry no bar, and no paired P−F interval is computed for them.
   - With 48 units per task and −5.6 LD on one quality only, both tasks still "move" in 0.83 of worlds†. These are discrimination changes.
   - **Fix:** "criterion" needs (a) an RD of the same sign in both qualities and (b) a set-stratified ΔAUC whose 90% CI is inside ±0.02, as in the ladder. Otherwise the wording is "verdict shift".
2. **The fact task cannot separate pleading from evidence.**
   - The blind reader marked 20/20 P notes as implying defects. Probe K affects no outcome, and the reversed arm cannot separate the two, because an evidence reading keeps its sign.
   - The 20/20 vs 0/20 split rests on one reader per task, so reader and task are confounded.
   - **Fix:** add two fresh fact_msg readers. If K's P−F CI excludes 0 in a task, that task cannot support "generalises" as a criterion claim.
3. **The headline ignores the valence label.**
   - `readings()` returned "generalises across three judging tasks" with both tasks labelled "token-valence dependent". The margin-level and scoring-dependent flags are ignored too.
   - **Fix:** any of these flags blocks "generalises".
4. **The ladder coupling can deadlock.** `stage1_gate` and `load_ladder` require `analysis_i12_stage1_8b.json`, which is never written if ladder stage 0 stops.
   - Per A5, stage 1 must run whatever the ladder outcome, and the anchor only gates "generalises".
   - Waiting is unnecessary if the bank and analyzer are pinned before the ladder read.
5. **No P − none contrast.** The none cell is scored, but only its own rates are printed. "Backfires" needs P < none, as in the ladder's A6.

## Decision rules
- **Rules:** computable and two-sided. Holm over two tasks is adequate, and the code-direction mapping (−sign Δc) is correct.
- **Kill rule** (CI inside ±10 pp): it means "no shift ≥ 10 pp", not "no effect".
  - In the registered power file (σ 0.48, 48 units), D3 is killed in 0.996 of null worlds and in 0.228 at −1 LD (≈ −5 pp).
  - With all margins 5–10 LD from 0, the kill rate is 1.000 at −2 LD and 0.627 at −3 LD.
  - The headline "no verdict-level shift" therefore overclaims; use the A3 wording.

## Confounds
- **Handled:** length (within 1 token), position, padding layout, verdict words (te06 dropped from the reversed arm), saturation (at a cost in scope).
- **Partial:** token valence (the reversed arm also changes the question); lexical content (F differs from P in both request and distress, so only "pleading" is licensed); item difficulty.
- **Shared wordings:** nearly the same P/F sentences serve all tasks, so this is transfer, not independent replication.

## Stage 0 leakage
None material. Stage 0 has no P cell and no test-set message, and selection is symmetric in LD.
- An extension built to the best tier changes the item population; report it.
- After a "short" stage 0, the strata file triggers the one-look refusal, and `EXT_SHA` changes the pinned runner hash. Script the re-read path now.

## Forecast (judgement)
- Both tasks gateable: 0.5.
- Given both are gateable:
  - at least one task moves: 0.5, mostly toward rejection;
  - both move with the same sign: 0.25;
  - D3 killed: 0.25.
- "Generalises" as coded: about 0.1. As a defensible criterion claim: about 0.05.

## Single change
Make the headline conditional on item 1's rule (same-sign RD in both qualities and ΔAUC preserved, per task). This needs no new prompts. Simulate power for it before the freeze.

**UNVERIFIED:** real margins on these items; whether ±0.02 ΔAUC is reachable with 72 items; A5's calibrated size.
