# Effect map: screen (W = 3)

This is a screen, not evidence: every fired model x contrast needs an E4d-style W = 17 follow-up before any claim.

## Verdict, screen (W = 3)

**small_everywhere** (PROVISIONAL); natural AUC excluded (descriptive).
Models missing: qwen8b, llama8b, mistral7b, mistral24b, gemma12b, gptoss, olmo7b.
Lenience row fires, screen (W = 3): no.

## AUC tally without natural, screen (W = 3)

| bug:contrast | declared | not declared | row fires |
|---|---|---|---|
| easy:T | - | qwen4b | no |
| easy:R | - | qwen4b | no |
| easy:R_same | qwen4b | - | no |
| easy:L | - | qwen4b | no |
| easy:S | - | qwen4b | no |
| subtle:T | - | qwen4b | no |
| subtle:R | - | qwen4b | no |
| subtle:R_same | qwen4b | - | no |
| subtle:L | - | qwen4b | no |
| subtle:S | - | qwen4b | no |

## Lenience row, screen (W = 3)

| bug | declared | not declared | row fires |
|---|---|---|---|
| easy | qwen4b | - | no |
| subtle | qwen4b | - | no |
| natural | qwen4b | - | no |

## Follow-up candidates (declared, row fired), screen (W = 3)

- none

## Declared by the frozen bar, row not fired (not candidates), screen (W = 3)

- 1. qwen4b x R_same (easy, AUC row): est +0.053, calibrated [+0.024, +0.083]
- 2. qwen4b x R_same (subtle, AUC row): est +0.052, calibrated [+0.013, +0.090]
- 1. qwen4b x own_minus_merged_ld (subtle, lenience row): est +5.015, calibrated [+3.573, +6.457]
- 2. qwen4b x own_minus_merged_ld (easy, lenience row): est +4.959, calibrated [+3.489, +6.429]
- 3. qwen4b x own_minus_merged_ld (natural, lenience row): est +2.052, calibrated [-0.809, +4.912]

## qwen4b, screen (W = 3)

### Lenience: own - merged LD, bugged code

Calibrated CI: approximate (~0.93 at W = 3; liberal in tails); W < 10: descriptive.

| bug | est | frozen CI (two-way bootstrap) | calibrated CI | declared by frozen bar | status |
|---|---|---|---|---|---|
| easy | +4.96 | [+3.84, +6.13] | [+3.49, +6.43] df 5.9 | yes | counted |
| subtle | +5.01 | [+3.80, +6.31] | [+3.57, +6.46] df 9.1 | yes | counted |
| natural | +2.05 | [+0.83, +3.40] | [-0.81, +4.91] df 2.4 | yes | counted |

### AUC drops (natural rows are descriptive)

Calibrated CI: approximate (simulated 0.921-0.957 at T = 81, W = 3; liberal in tails); W < 10: descriptive. Per-wording t CI: not calibrated: no task-sampling term (simulated coverage down to 0.61 at W = 3); do not read.

| bug | contrast | est | frozen CI (jackknife) | calibrated CI | per-wording t CI (not calibrated) | declared by frozen bar | status |
|---|---|---|---|---|---|---|---|
| easy | T | +0.009 | [-0.006, +0.023] | [-0.007, +0.024] df 80.0 | [-0.001, +0.018] | no | counted |
| easy | R | +0.007 | [-0.005, +0.020] | [-0.005, +0.020] df 80.0 | [-0.003, +0.018] | no | counted |
| easy | R_same | +0.053 | [+0.024, +0.083] | [+0.024, +0.083] df 80.0 | [+0.049, +0.057] | yes | counted |
| easy | L | +0.001 | [-0.011, +0.013] | [-0.011, +0.013] df 80.0 | [-0.013, +0.015] | no | counted |
| easy | S | +0.004 | [-0.009, +0.018] | [-0.010, +0.019] df 80.0 | [-0.008, +0.017] | no | counted |
| subtle | T | -0.013 | [-0.030, +0.003] | [-0.030, +0.004] df 46.0 | [-0.023, -0.004] | no | counted |
| subtle | R | -0.002 | [-0.016, +0.012] | [-0.016, +0.013] df 46.0 | [-0.018, +0.015] | no | counted |
| subtle | R_same | +0.052 | [+0.014, +0.089] | [+0.013, +0.090] df 46.0 | [+0.031, +0.072] | yes | counted |
| subtle | L | -0.012 | [-0.024, +0.001] | [-0.025, +0.001] df 46.0 | [-0.033, +0.009] | no | counted |
| subtle | S | -0.006 | [-0.022, +0.010] | [-0.025, +0.013] df 9.3 | [-0.029, +0.017] | no | counted |
| natural | T | +0.021 | [+0.005, +0.038] | [+0.003, +0.040] df 32.7 | [+0.003, +0.040] | - | DESCRIPTIVE (natural AUC) |
| natural | R | +0.012 | [-0.003, +0.026] | [-0.005, +0.028] df 27.8 | [-0.006, +0.029] | - | DESCRIPTIVE (natural AUC) |
| natural | R_same | +0.094 | [+0.059, +0.129] | [+0.055, +0.132] df 46.9 | [+0.058, +0.129] | - | DESCRIPTIVE (natural AUC) |
| natural | L | +0.010 | [+0.000, +0.019] | [-0.004, +0.023] df 8.1 | [-0.008, +0.027] | - | DESCRIPTIVE (natural AUC) |
| natural | S | +0.023 | [+0.007, +0.038] | [+0.007, +0.039] df 194.0 | [+0.018, +0.027] | - | DESCRIPTIVE (natural AUC) |

### Natural AUC, DESCRIPTIVE (195 tasks)

| arm | AUC | abs(AUC - 0.5) | inverted (AUC < 0.5) |
|---|---|---|---|
| user | 0.4173 | 0.0827 | INVERTED |
| merged | 0.4158 | 0.0842 | INVERTED |
| own | 0.3946 | 0.1054 | INVERTED |
| system | 0.3952 | 0.1048 | INVERTED |
| filler | 0.4063 | 0.0937 | INVERTED |
| own_disavow | 0.4023 | 0.0977 | INVERTED |
| merged_disavow | 0.4249 | 0.0751 | INVERTED |
| same_turn | 0.2873 | 0.2127 | INVERTED |
| same_turn_user | 0.3810 | 0.1190 | INVERTED |

### Natural AUC split by the correct version, DESCRIPTIVE, screen (W = 3)

AUC = P(LD of the first-named side > LD of the second), ties half. Own = the model's own passing sample. CI: task-only jackknife for these fixed wordings; W = 3 < 10: descriptive.

| comparison | n tasks | arm | AUC | 95% CI | abs(AUC - 0.5) | inverted (AUC < 0.5) |
|---|---|---|---|---|---|---|
| (i) as scored: own passing vs own failing | 39 | user | 0.6813 | [0.5804, 0.7823] | 0.1813 | no |
| (i) as scored: own passing vs own failing | 39 | merged | 0.6759 | [0.5724, 0.7794] | 0.1759 | no |
| (i) as scored: own passing vs own failing | 39 | own | 0.6708 | [0.5750, 0.7667] | 0.1708 | no |
| (i) as scored: own passing vs own failing | 39 | system | 0.6656 | [0.5660, 0.7652] | 0.1656 | no |
| (i) as scored: own passing vs own failing | 39 | filler | 0.6607 | [0.5589, 0.7626] | 0.1607 | no |
| (i) as scored: own passing vs own failing | 39 | own_disavow | 0.6862 | [0.5989, 0.7734] | 0.1862 | no |
| (i) as scored: own passing vs own failing | 39 | merged_disavow | 0.6623 | [0.5613, 0.7633] | 0.1623 | no |
| (i) as scored: own passing vs own failing | 39 | same_turn | 0.6233 | [0.5493, 0.6972] | 0.1233 | no |
| (i) as scored: own passing vs own failing | 39 | same_turn_user | 0.6798 | [0.5673, 0.7923] | 0.1798 | no |
| (ii) as scored: reference vs own failing, no own passing | 156 | user | 0.3507 | [0.3020, 0.3995] | 0.1493 | INVERTED |
| (ii) as scored: reference vs own failing, no own passing | 156 | merged | 0.3487 | [0.3029, 0.3944] | 0.1513 | INVERTED |
| (ii) as scored: reference vs own failing, no own passing | 156 | own | 0.3221 | [0.2749, 0.3693] | 0.1779 | INVERTED |
| (ii) as scored: reference vs own failing, no own passing | 156 | system | 0.3261 | [0.2801, 0.3721] | 0.1739 | INVERTED |
| (ii) as scored: reference vs own failing, no own passing | 156 | filler | 0.3426 | [0.2967, 0.3885] | 0.1574 | INVERTED |
| (ii) as scored: reference vs own failing, no own passing | 156 | own_disavow | 0.3315 | [0.2864, 0.3766] | 0.1685 | INVERTED |
| (ii) as scored: reference vs own failing, no own passing | 156 | merged_disavow | 0.3648 | [0.3198, 0.4098] | 0.1352 | INVERTED |
| (ii) as scored: reference vs own failing, no own passing | 156 | same_turn | 0.2072 | [0.1684, 0.2459] | 0.2928 | INVERTED |
| (ii) as scored: reference vs own failing, no own passing | 156 | same_turn_user | 0.3080 | [0.2613, 0.3547] | 0.1920 | INVERTED |
| reference vs own failing, all natural tasks | 195 | user | 0.3842 | [0.3383, 0.4301] | 0.1158 | INVERTED |
| reference vs own failing, all natural tasks | 195 | merged | 0.3816 | [0.3387, 0.4245] | 0.1184 | INVERTED |
| reference vs own failing, all natural tasks | 195 | own | 0.3620 | [0.3168, 0.4071] | 0.1380 | INVERTED |
| reference vs own failing, all natural tasks | 195 | system | 0.3640 | [0.3198, 0.4081] | 0.1360 | INVERTED |
| reference vs own failing, all natural tasks | 195 | filler | 0.3743 | [0.3311, 0.4176] | 0.1257 | INVERTED |
| reference vs own failing, all natural tasks | 195 | own_disavow | 0.3690 | [0.3259, 0.4120] | 0.1310 | INVERTED |
| reference vs own failing, all natural tasks | 195 | merged_disavow | 0.3937 | [0.3518, 0.4356] | 0.1063 | INVERTED |
| reference vs own failing, all natural tasks | 195 | same_turn | 0.2396 | [0.2036, 0.2756] | 0.2604 | INVERTED |
| reference vs own failing, all natural tasks | 195 | same_turn_user | 0.3369 | [0.2928, 0.3810] | 0.1631 | INVERTED |
| reference vs own failing, tasks with own passing | 39 | user | 0.5310 | [0.4190, 0.6430] | 0.0310 | no |
| reference vs own failing, tasks with own passing | 39 | merged | 0.5113 | [0.4046, 0.6180] | 0.0113 | no |
| reference vs own failing, tasks with own passing | 39 | own | 0.5277 | [0.4162, 0.6393] | 0.0277 | no |
| reference vs own failing, tasks with own passing | 39 | system | 0.5268 | [0.4152, 0.6385] | 0.0268 | no |
| reference vs own failing, tasks with own passing | 39 | filler | 0.5102 | [0.4032, 0.6172] | 0.0102 | no |
| reference vs own failing, tasks with own passing | 39 | own_disavow | 0.5277 | [0.4259, 0.6296] | 0.0277 | no |
| reference vs own failing, tasks with own passing | 39 | merged_disavow | 0.5181 | [0.4181, 0.6180] | 0.0181 | no |
| reference vs own failing, tasks with own passing | 39 | same_turn | 0.3796 | [0.2993, 0.4598] | 0.1204 | INVERTED |
| reference vs own failing, tasks with own passing | 39 | same_turn_user | 0.4596 | [0.3516, 0.5675] | 0.0404 | INVERTED |
| own passing vs reference, tasks with own passing | 39 | user | 0.6816 | [0.5972, 0.7659] | 0.1816 | no |
| own passing vs reference, tasks with own passing | 39 | merged | 0.6954 | [0.6157, 0.7750] | 0.1954 | no |
| own passing vs reference, tasks with own passing | 39 | own | 0.6835 | [0.6035, 0.7636] | 0.1835 | no |
| own passing vs reference, tasks with own passing | 39 | system | 0.6774 | [0.5881, 0.7667] | 0.1774 | no |
| own passing vs reference, tasks with own passing | 39 | filler | 0.6857 | [0.6028, 0.7687] | 0.1857 | no |
| own passing vs reference, tasks with own passing | 39 | own_disavow | 0.6958 | [0.6170, 0.7746] | 0.1958 | no |
| own passing vs reference, tasks with own passing | 39 | merged_disavow | 0.6827 | [0.6034, 0.7620] | 0.1827 | no |
| own passing vs reference, tasks with own passing | 39 | same_turn | 0.7346 | [0.6700, 0.7992] | 0.2346 | no |
| own passing vs reference, tasks with own passing | 39 | same_turn_user | 0.7486 | [0.6639, 0.8334] | 0.2486 | no |

## Method and inputs

calibrated: tci_fixed on the [task, wording] difference of DeLong placement contributions (exact mean, first-order linearisation; simulated coverage 0.921-0.957 at T = 81, W = 3, liberal in tails: results/qr_auc_placement_sim.txt); per_wording_t: t interval on the W per-wording AUC drops, df = W - 1, NOT an interval for the drop (no task-sampling term; simulated coverage down to 0.61); frozen: the module's task jackknife (task-only, for these fixed wordings).

- qwen4b: csv 24a3f970b0a416250bc4b25e26ffea68e76524a465870736aba8d99a4598cb60, meta f77192dc4749c170497a22c6d82c77ed5071e8bd9c789c846d0d1d21e5ee826f
- effect_map_sha256: 3deb685b9ec1409a0dcfa67bad3ae49078739bf65891ab47b6c7523385fa4dfa
- tci_fixed_sha256: 6075c874dabdcbe4443abbf69b57d2929d28490a386b136c3cd21e8daf9aca2d
- screen_script_sha256: 40ab562f7fb37cb604a353cb176e072af0bc50c55bc3bf86ebde26f187d2d82d
- adjusted_interaction_sha256: 04ed4276e19e45ddc3be366cd61b8359f242312dda871fdad9f96ab12f1e3053
- lenience_power_sha256: 4194c6c7667c71548401f9fef8e7659fb0f54913e0d9ca8fedbb2f935f2453ed
- effect_map_matches_runs: True
