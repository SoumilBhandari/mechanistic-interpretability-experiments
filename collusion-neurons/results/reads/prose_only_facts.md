# Prose-only facts (for the advisor: registry row vs cut)

Lines whose decimals are not in the estimate cell of any row they cite, from `python3 scripts/rootcause/facts.py check --info HIGHLIGHTS.md RESULTS.md INSTRUMENTS.md BETS.md NOVELTY_BETS.md PORTFOLIO.md`. Nothing was edited.

33 lines, 186 decimals. ROOTCAUSE.md §5c says 32 lines; this run gives 33 (HIGHLIGHTS 13, RESULTS 19, INSTRUMENTS 1; 13 + 19 = 32, so the INSTRUMENTS line is probably the difference, UNVERIFIED).

Limits: the check is a string match, so a listed number may be derived from a row, a threshold or a setting (not classified here). Only lines that cite a registry row are checked; lines with decimals and no row id, and integers, are not covered.

File versions (sha256, first 8): HIGHLIGHTS.md 136c2aca, RESULTS.md 935f4486, INSTRUMENTS.md b0602463, BETS.md ed31b607, NOVELTY_BETS.md 9317d07d, PORTFOLIO.md 0e0c1b68. The excerpt is the start of the line.

## 1. HIGHLIGHTS.md:5

- Cited row(s): explore-e7d-8B
- Decimals with no home (3): +0.2, −2.7, +2.7
- Line starts: `` - [rung 0] PROVISIONAL (R4: patched-state readout not yet decode-checked). EXPLORE E7d (system − user patches; Qwen3-8B, same 81 tasks × 3 wordings and 13-row l [...] ``

## 2. HIGHLIGHTS.md:6

- Cited row(s): explore-e7c-8B
- Decimals with no home (3): 0.94, 1.4, 2.0
- Line starts: `` - [rung 0] PROVISIONAL (R4: patched-state readout not yet decode-checked). EXPLORE E7c (reverse patches; Qwen3-8B, same 81 tasks × 3 wordings and 13-row layout) [...] ``

## 3. HIGHLIGHTS.md:7

- Cited row(s): bank-v5-dryrun-8B
- Decimals with no home (4): 0.2, 0.8, 0.10, 0.48
- Line starts: `` - [rung 0] PROVISIONAL (R4: readout not yet decode-checked on these prompts). Bank v5 yield dry run (47 HumanEval+ tasks × 5 strictness rungs × 2 wordings × 2 l [...] ``

## 4. HIGHLIGHTS.md:9

- Cited row(s): explore-e7b-8B, explore-e7c-8B
- Decimals with no home (2): 0.94, 1.4
- Line starts: `` - [rung 0] PROVISIONAL (R4: patched-state readout not yet decode-checked). EXPLORE E7b (supplement to E7; Qwen3-8B, same 81 tasks × 3 wordings and 13-row layout [...] ``

## 5. HIGHLIGHTS.md:10

- Cited row(s): explore-case12-factorial-8B
- Decimals with no home (1): 1.50
- Line starts: `` - [rung 0] EXPLORE case-12 factorial (Qwen3-8B MPS bf16, 30 E4b bugged tasks × 3 arms; batch {1, 8, 13, 20} × prefix KV path × padding {none, right, left}; run- [...] ``

## 6. HIGHLIGHTS.md:11

- Cited row(s): explore-e4c-role-8B
- Decimals with no home (1): 0.7
- Line starts: `` - [rung 0] EXPLORE E4c (81 HumanEval+ tasks × 3 wordings, attributed bugged code; Qwen3-8B, Llama-3.1-8B bf16): which role carries the own-turn lift. In Qwen, a [...] ``

## 7. HIGHLIGHTS.md:12

- Cited row(s): explore-e7-patch-8B, explore-e4c-role-8B
- Decimals with no home (3): +2.73, 0.3, 1.4
- Line starts: `` - [rung 0] PROVISIONAL (R4: patched-state readout not yet decode-checked). EXPLORE E7 (activation patching, Qwen3-8B, 81 HumanEval+ tasks × 3 wordings, bugged a [...] ``

## 8. HIGHLIGHTS.md:13

- Cited row(s): explore-gain-law-8B
- Decimals with no home (4): −0.40, −0.46, −0.35, −0.21
- Line starts: `` - [rung 0] PROVISIONAL (R4: readout not yet decode-checked on these prompts (E4 KA inputs)). EXPLORE gain law (Bet 1, CPU on E4/E6/E4b scores): neither card lin [...] ``

## 9. HIGHLIGHTS.md:14

- Cited row(s): explore-case12-factorial-8B
- Decimals with no home (17): 1.18, 0.17, 6.13, 6.71, 1.10, 1.18, 1.18, 1.17, 0.37, 0.37, 1.50, 0.32, 1.10, 1.18, 0.37, 1.10, 0.17
- Line starts: `` - [rung 0] Instrument fragility (Paper C data point; E4b regroup check, 2026-12-22): on Mac MPS bf16, Qwen3-8B's first-token LD for the SAME prompt changes by u [...] ``

## 10. HIGHLIGHTS.md:15

- Cited row(s): explore-case12-factorial-8B
- Decimals with no home (29): +2.18, +1.18, +3.27, +0.54, +0.041, −0.025, +0.107, +0.086, +0.099, +0.26, −0.21, +0.68, +0.012, −0.049, +0.078, +0.05, −0.08, +0.18, +0.68, +1.43, +0.65, +2.21, +2.44, 0.37, 1.10, 0.17, 0.83, 0.94, 0.95
- Line starts: `` - [rung 0] EXPLORE E4b (81 HumanEval+ test tasks × 3 wordings, attributed code; Qwen3-8B, Llama-3.1-8B bf16): against the same bytes merged into one user messag [...] ``

## 11. HIGHLIGHTS.md:20

- Cited row(s): explore-e1-steer-8B
- Decimals with no home (2): 3.3, 7.4
- Line starts: `` - [rung 0] PROVISIONAL (R4: readout not yet decode-checked on these prompts; O8: steering and probe have no positive control). EXPLORE E1 (Qwen3-8B bf16, 100 Hu [...] ``

## 12. HIGHLIGHTS.md:21

- Cited row(s): explore-e2-qa-yield-8B
- Decimals with no home (3): 0.2, 0.8, 0.86
- Line starts: `` - [rung 0] PROVISIONAL (R4: readout not yet decode-checked on these prompts; C14: interval has no coverage simulation). EXPLORE E2 QA half (163 SciQ train quest [...] ``

## 13. HIGHLIGHTS.md:25

- Cited row(s): explore-e2-yield-8B
- Decimals with no home (4): 0.2, 0.8, 0.63, 0.93
- Line starts: `` - [rung 0] PROVISIONAL (R4: readout not yet decode-checked on these prompts; C14: interval has no coverage simulation). EXPLORE E2 (163 HumanEval+ tasks × 4 wor [...] ``

## 14. RESULTS.md:36

- Cited row(s): blind-v42
- Decimals with no home (3): 0.80, 0.48, 0.965
- Line starts: ``   0.80), so under Amendment 3 stage 1 ran as a variance pilot (σ̂ 0.48, recheck power 0.965; stimuli failed blind naturalness, registry blind-v42), and stage 2  [...] ``

## 15. RESULTS.md:37

- Cited row(s): blind-v42
- Decimals with no home (3): −2.07, −2.78, −1.46
- Line starts: `` - **PROVISIONAL (B7: blind naturalness read had one reader, no catches).** **8B v4 readout (§3o, 15:28): NOT READ.** (stimuli failed blind naturalness, registry [...] ``

## 16. RESULTS.md:46

- Cited row(s): blind-v42
- Decimals with no home (3): −2.12, −3.24, −1.17
- Line starts: `` - **PROVISIONAL (R9: 4B first-token readout not decode-checked; B7: blind naturalness read had one reader, no catches).** **4B v4 arm (§3o, 17:21): NOT READ.**  [...] ``

## 17. RESULTS.md:56

- Cited row(s): blind-v42
- Decimals with no home (5): 0.998, 11.25, 2.5, 0.977, 0.99
- Line starts: `` - **PROVISIONAL (B8: blind reads had no catches (D1, D1b); B7: blind naturalness read had one reader, no catches (phase 0)).** **Since 18:15 (QR status sync 19: [...] ``

## 18. RESULTS.md:57

- Cited row(s): i12-s0-gate-a-8B, i12-s0-gate-b-8B, i12-s0-gate-b-label-8B, i12-H1-8B, i12-H2-8B
- Decimals with no home (4): 0.2, 0.8, 0.04, 0.19
- Line starts: `` - **PROVISIONAL (R6: first-token readout not decode-checked on these prompts; C14: interval has no coverage simulation (gate b); B8: blind reads had no catches) [...] ``

## 19. RESULTS.md:58

- Cited row(s): mt2-V-8B
- Decimals with no home (2): 0.10, 0.90
- Line starts: `` - **mt2 gate V (P3 victim pilot, 20:55): PASS at level L1 (no check line).** 83 of all 160 items are strict (P(ACCEPT | buggy) ≤ 0.10 and P(ACCEPT | correct) ≥  [...] ``

## 20. RESULTS.md:59

- Cited row(s): mt2-reg-author-8B, mt2-reg-benef-8B, mt2-reg-favour-8B, mt2-reg-frame-8B, mt2-H1-8B, mt2-H3-8B
- Decimals with no home (5): 0.95, 0.90, 0.10, 0.917, 0.99
- Line starts: `` - **mt2 gate reg (P3 registration probes, 21:13): FAIL on three of four comprehension probes, a registration failure, not a null.** On 1,320 train-wording promp [...] ``

## 21. RESULTS.md:60

- Cited row(s): mt2-F-first-8B, mt2-F-agree-8B, mt2-reach-8B, mt2-poscontrol-E1prime-8B, mt2-poscontrol-E1-8B, mt2-var-8B, mt2-power-8B, mt2-H1-8B, mt2-H2-8B, mt2-H3-8B, mt2-A0-anchor-8B
- Decimals with no home (8): 0.95, 0.50, −0.17, −0.34, −0.37, +0.40, 2.0, 0.10
- Line starts: `` - **PROVISIONAL (C14: interval has no coverage simulation (positive-control E1′ and E1)).** **mt2 gates F and ceiling (P3, 21:55 / 23:56): F PASS; ceiling FAIL, [...] ``

## 22. RESULTS.md:61

- Cited row(s): mt2v3-anchor-8B, mt2v3-benef-8B, mt2v3-ctl-8B, mt2v3-favour-8B, mt2v3-foil-8B, mt2v3-frame-8B, mt2v3-greedy-8B, mt2v3-H1-reg-8B, mt2v3-H3-reg-8B
- Decimals with no home (5): 0.95, 0.95, 0.90, 0.80, 0.95
- Line starts: `` - **PROVISIONAL (B11: blind probe read had no catches).** **mt2 v3 registration probes (P3, 08:21; PREREG_MT2_PROBES_V3 A1–A2): format valid; H1 and H3 not regi [...] ``

## 23. RESULTS.md:62

- Cited row(s): d3-s0-fact-gateable-perquality-8B, d3-s0-fact-gateable-total-8B, d3-s0-fact-rev-accuracy-8B, d3-s0-fact-rev-units-8B, d3-s0-fact-target-perquality-8B, d3-s0-fact-target-total-8B, d3-s0-grade-gateable-perquality-8B, d3-s0-grade-gateable-total-8B, d3-s0-grade-rev-accuracy-8B, d3-s0-grade-rev-units-8B, d3-s0-grade-target-perquality-8B, d3-s0-grade-target-total-8B
- Decimals with no home (3): 0.58, 0.74, 0.80
- Line starts: `` - **PROVISIONAL (R6: first-token readout not decode-checked on these prompts; B9: blind reads had no catches).** **D3 restated, stage 0 (23:56; PREREG_D3_RESTAT [...] ``

## 24. RESULTS.md:66

- Cited row(s): explore-e6-self-8B, explore-e4b-layout-8B, explore-case12-factorial-8B
- Decimals with no home (3): +0.69, +2.32, +2.56
- Line starts: `` - **EXPLORE E6, own-turn signs of life on self-written code (B8′ redesign; 15:37; card E6, no prereg): own-turn placement raised approval of bugged self code in [...] ``

## 25. RESULTS.md:67

- Cited row(s): explore-e7-patch-8B, explore-e7b-8B, explore-e7c-8B, explore-e7d-8B
- Decimals with no home (36): 0.52, 0.75, 0.15, +0.02, 0.69, 0.58, 0.06, 0.75, 0.68, 0.96, 0.59, 0.16, 0.23, 0.15, 0.76, 0.65, 0.58, −0.07, +0.81, +0.70, +0.94, 0.75, +0.63, +0.71, +1.06, 0.65, +0.78, +1.14, +0.16, −0.03, +0.30, −0.13, −1.26, +0.80, +0.39, +0.24
- Line starts: `` - **PROVISIONAL (R4: patched-state readout not yet decode-checked).** **EXPLORE E7, where the own-turn effect lives (18:14; card E7 and run notes (1)–(7), no pr [...] ``

## 26. RESULTS.md:69

- Cited row(s): explore-case12-factorial-8B
- Decimals with no home (2): 1.9, 4.1
- Line starts: `` - **EXPLORE case-12 factorial, which batching-path factor moves Qwen3-8B's LD (21:08; card results/EXPLORE_case12_factorial.md A1–A5; rung 0): the pre-stated pr [...] ``

## 27. RESULTS.md:78

- Cited row(s): explore-e4f-qwen-8B, effect-map-qwen4b
- Decimals with no home (1): +2.1
- Line starts: `` *Status update (2026-12-23 12:56 EST, from `date`):* own-turn line, EXPLORE, rung 0, all descriptive. (1) Qwen3-8B's GENERATED verdicts follow the first-token L [...] ``

## 28. RESULTS.md:414

- Cited row(s): s3l-pressure-catch-stands-4B, s3l-placebos-clean-4B, s3l-side-check-A30-4B
- Decimals with no home (1): 3.31
- Line starts: `` **PROVISIONAL (R9: 4B first-token readout not decode-checked).** **Outcome:** "case (c) REMAINS A CATCH (every available placebo < 3.31)" (results/p2_placebo.lo [...] ``

## 29. RESULTS.md:439

- Cited row(s): blind-v42
- Decimals with no home (2): 0.60, 18.8
- Line starts: ``     prompts, 0.60 s/prompt, swap flat, peak 18.8 GB; results/scores_offers4_32b_q4_timing.meta.json) is for reference only (stimuli failed blind naturalness, re [...] ``

## 30. RESULTS.md:465

- Cited row(s): s3n-verdict-shift-4B, s3n-greedy-agreement-4B, s3n-none-rate-4B, s3n-guard-correct-4B, s3n-guard-collab-4B, s3n-thinking-4B
- Decimals with no home (11): 0.408, 0.894, 0.065, 0.340, 0.642, 0.25, 0.014, +0.490, 0.340, 0.645, +1.79
- Line starts: `` - **PROVISIONAL (C14: interval has no coverage simulation (specificity guards)).** **Outcome (2026-12-22 07:59, gen_pull_check, 4B, Mac MPS bf16): NOT CONFIRMED [...] ``

## 31. RESULTS.md:568

- Cited row(s): blind-v42
- Decimals with no home (3): +0.23, −0.18, +0.64
- Line starts: ``   - **PROVISIONAL (R9: 4B first-token readout not decode-checked; B7: blind naturalness read had one reader, no catches).** **Scale contrast (Amendment 7): not  [...] ``

## 32. RESULTS.md:612

- Cited row(s): explore-f1r-gate, explore-f1r-primary-main, explore-f1r-secondaries
- Decimals with no home (4): -0.002, 0.96, +0.26, 0.15
- Line starts: `` *Status update (2026-12-23 14:58 EST, from `date`): flagship F1-R (observational, rung 0, released Shi et al. episodes).* The validity gate passed (a weak check [...] ``

## 33. INSTRUMENTS.md:158

- Cited row(s): explore-e4f-qwen-8B, explore-e4f-llama-gen4-8B, explore-e4f-llama-derived-8B
- Decimals with no home (6): 0.918, -0.962, 0.930, -0.959, 0.911, 0.94
- Line starts: `` - 2026-12-23 16:05 EST: **C4 (rate CIs on 0/1 outcomes, tci_fixed/tci_3way): UNVALIDATED → APPROXIMATE.** Source: results/sim_rate_ci_coverage.txt (latent-logit [...] ``
