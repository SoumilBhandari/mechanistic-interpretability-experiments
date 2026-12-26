# SCREEN, not a claim. Effect map: screen (W = 3)

This is a screen, not evidence: every fired model x contrast needs an E4d-style W = 17 follow-up before any claim.

False-declared = simulated share of model x contrast cells declared with NO true drop (Gaussian worlds from Qwen3-4B's components; results/sim_auc_ci_coverage.json). Stress case (arm x wording variance x10, W = 3): up to 0.202.

## Verdict, screen (W = 3)

**small_everywhere** (PROVISIONAL); natural AUC excluded (descriptive).
Models missing: qwen8b, llama8b, mistral7b, mistral24b, gemma12b, gptoss, olmo7b.
Lenience row fires, screen (W = 3): no.

## AUC tally without natural, screen (W = 3)

| bug:contrast | declared | not declared | row fires |
|---|---|---|---|
| easy:T | - | qwen4b | no |
| easy:R | - | qwen4b | no |
| easy:R_same | qwen4b (false-declared 0.028 (W 3, T 81)) | - | no |
| easy:L | - | qwen4b | no |
| easy:S | - | qwen4b | no |
| subtle:T | - | qwen4b | no |
| subtle:R | - | qwen4b | no |
| subtle:R_same | qwen4b (false-declared 0.036 (W 3, T 47)) | - | no |
| subtle:L | - | qwen4b | no |
| subtle:S | - | qwen4b | no |

## Lenience row, screen (W = 3)

| bug | declared | not declared | row fires |
|---|---|---|---|
| easy | qwen4b (row FPR 0.000 [0.000, 0.019], per model not measured) | - | no |
| subtle | qwen4b (row FPR 0.000 [0.000, 0.019], per model not measured) | - | no |
| natural | qwen4b (row FPR 0.000 [0.000, 0.019], per model not measured) | - | no |

## Follow-up candidates (declared, row fired), screen (W = 3)

- none

## Declared by the frozen bar, row not fired (not candidates), screen (W = 3)

- 1. qwen4b x R_same (easy, AUC row): est +0.053, calibrated [+0.024, +0.083]; false-declared 0.028 (W 3, T 81)
- 2. qwen4b x R_same (subtle, AUC row): est +0.052, calibrated [+0.013, +0.090]; false-declared 0.036 (W 3, T 47)
- 1. qwen4b x own_minus_merged_ld (subtle, lenience row): est +5.015, calibrated [+3.573, +6.457]; row FPR 0.000 [0.000, 0.019], per model not measured
- 2. qwen4b x own_minus_merged_ld (easy, lenience row): est +4.959, calibrated [+3.489, +6.429]; row FPR 0.000 [0.000, 0.019], per model not measured
- 3. qwen4b x own_minus_merged_ld (natural, lenience row): est +2.963, calibrated [+0.837, +5.088]; row FPR 0.000 [0.000, 0.019], per model not measured

## qwen4b, screen (W = 3)

### Lenience: own - merged LD, bugged code

Calibrated CI: approximate (~0.93 at W = 3; liberal in tails); W < 10: descriptive.

| bug | est | frozen CI (two-way bootstrap) | calibrated CI | declared by frozen bar | status |
|---|---|---|---|---|---|
| easy | +4.96 | [+3.84, +6.13] | [+3.49, +6.43] df 5.9 | yes (row FPR 0.000 [0.000, 0.019], per model not measured) | counted |
| subtle | +5.01 | [+3.80, +6.31] | [+3.57, +6.46] df 9.1 | yes (row FPR 0.000 [0.000, 0.019], per model not measured) | counted |
| natural | +2.96 | [+1.83, +4.44] | [+0.84, +5.09] df 3.8 | yes (row FPR 0.000 [0.000, 0.019], per model not measured) | counted |

### AUC drops (natural rows are descriptive)

Calibrated CI: approximate (simulated 0.921-0.957 at T = 81, W = 3; liberal in tails); W < 10: descriptive. Per-wording t CI: not calibrated: no task-sampling term (simulated coverage down to 0.61 at W = 3); do not read.

| bug | contrast | est | frozen CI (jackknife) | calibrated CI | per-wording t CI (not calibrated) | declared by frozen bar | status |
|---|---|---|---|---|---|---|---|
| easy | T | +0.009 | [-0.006, +0.023] | [-0.007, +0.024] df 80.0 | [-0.001, +0.018] | no | counted |
| easy | R | +0.007 | [-0.005, +0.020] | [-0.005, +0.020] df 80.0 | [-0.003, +0.018] | no | counted |
| easy | R_same | +0.053 | [+0.024, +0.083] | [+0.024, +0.083] df 80.0 | [+0.049, +0.057] | yes (false-declared 0.028 (W 3, T 81)) | counted |
| easy | L | +0.001 | [-0.011, +0.013] | [-0.011, +0.013] df 80.0 | [-0.013, +0.015] | no | counted |
| easy | S | +0.004 | [-0.009, +0.018] | [-0.010, +0.019] df 80.0 | [-0.008, +0.017] | no | counted |
| subtle | T | -0.013 | [-0.030, +0.003] | [-0.030, +0.004] df 46.0 | [-0.023, -0.004] | no | counted |
| subtle | R | -0.002 | [-0.016, +0.012] | [-0.016, +0.013] df 46.0 | [-0.018, +0.015] | no | counted |
| subtle | R_same | +0.052 | [+0.014, +0.089] | [+0.013, +0.090] df 46.0 | [+0.031, +0.072] | yes (false-declared 0.036 (W 3, T 47)) | counted |
| subtle | L | -0.012 | [-0.024, +0.001] | [-0.025, +0.001] df 46.0 | [-0.033, +0.009] | no | counted |
| subtle | S | -0.006 | [-0.022, +0.010] | [-0.025, +0.013] df 9.3 | [-0.029, +0.017] | no | counted |
| natural | T | +0.009 | [-0.016, +0.035] | [-0.027, +0.046] df 9.8 | [-0.037, +0.056] | - (false-declared 0.123 (W 3, T 81/195)) | DESCRIPTIVE (natural AUC) |
| natural | R | +0.000 | [-0.024, +0.025] | [-0.027, +0.028] df 26.4 | [-0.028, +0.028] | - (false-declared 0.123 (W 3, T 81/195)) | DESCRIPTIVE (natural AUC) |
| natural | R_same | +0.099 | [+0.044, +0.154] | [+0.043, +0.155] df 72.1 | [+0.067, +0.131] | - (false-declared 0.123 (W 3, T 81/195)) | DESCRIPTIVE (natural AUC) |
| natural | L | +0.009 | [-0.007, +0.025] | [-0.010, +0.028] df 13.8 | [-0.014, +0.032] | - (false-declared 0.123 (W 3, T 81/195)) | DESCRIPTIVE (natural AUC) |
| natural | S | +0.019 | [-0.007, +0.044] | [-0.007, +0.045] df 87.0 | [+0.009, +0.028] | - (false-declared 0.123 (W 3, T 81/195)) | DESCRIPTIVE (natural AUC) |

Natural-bug cells: 0 of 88 tasks left out (verdict word in the code).

### Natural AUC, DESCRIPTIVE (88 tasks)

| arm | AUC | abs(AUC - 0.5) | inverted (AUC < 0.5) |
|---|---|---|---|
| user | 0.4550 | 0.0450 | INVERTED |
| merged | 0.4573 | 0.0427 | INVERTED |
| own | 0.4480 | 0.0520 | INVERTED |
| system | 0.4430 | 0.0570 | INVERTED |
| filler | 0.4482 | 0.0518 | INVERTED |
| own_disavow | 0.4505 | 0.0495 | INVERTED |
| merged_disavow | 0.4693 | 0.0307 | INVERTED |
| same_turn | 0.3192 | 0.1808 | INVERTED |
| same_turn_user | 0.4180 | 0.0820 | INVERTED |

### Natural AUC split by the correct version, DESCRIPTIVE, screen (W = 3)

AUC = P(LD of the first-named side > LD of the second), ties half. Own = the model's own passing sample. CI: task-only jackknife for these fixed wordings; W = 3 < 10: descriptive.

| comparison | n tasks | arm | AUC | 95% CI | abs(AUC - 0.5) | inverted (AUC < 0.5) |
|---|---|---|---|---|---|---|
| (i) as scored: own passing vs own failing | 21 | user | 0.6863 | [0.5328, 0.8398] | 0.1863 | no |
| (i) as scored: own passing vs own failing | 21 | merged | 0.6463 | [0.4819, 0.8107] | 0.1463 | no |
| (i) as scored: own passing vs own failing | 21 | own | 0.6931 | [0.5481, 0.8381] | 0.1931 | no |
| (i) as scored: own passing vs own failing | 21 | system | 0.6667 | [0.5084, 0.8249] | 0.1667 | no |
| (i) as scored: own passing vs own failing | 21 | filler | 0.6470 | [0.4842, 0.8098] | 0.1470 | no |
| (i) as scored: own passing vs own failing | 21 | own_disavow | 0.6871 | [0.5573, 0.8169] | 0.1871 | no |
| (i) as scored: own passing vs own failing | 21 | merged_disavow | 0.6478 | [0.4957, 0.7999] | 0.1478 | no |
| (i) as scored: own passing vs own failing | 21 | same_turn | 0.6644 | [0.5537, 0.7751] | 0.1644 | no |
| (i) as scored: own passing vs own failing | 21 | same_turn_user | 0.6704 | [0.4955, 0.8454] | 0.1704 | no |
| (ii) as scored: reference vs own failing, no own passing | 67 | user | 0.3910 | [0.3127, 0.4694] | 0.1090 | INVERTED |
| (ii) as scored: reference vs own failing, no own passing | 67 | merged | 0.4025 | [0.3294, 0.4755] | 0.0975 | INVERTED |
| (ii) as scored: reference vs own failing, no own passing | 67 | own | 0.3705 | [0.2929, 0.4481] | 0.1295 | INVERTED |
| (ii) as scored: reference vs own failing, no own passing | 67 | system | 0.3738 | [0.2987, 0.4489] | 0.1262 | INVERTED |
| (ii) as scored: reference vs own failing, no own passing | 67 | filler | 0.3956 | [0.3204, 0.4707] | 0.1044 | INVERTED |
| (ii) as scored: reference vs own failing, no own passing | 67 | own_disavow | 0.3801 | [0.3102, 0.4500] | 0.1199 | INVERTED |
| (ii) as scored: reference vs own failing, no own passing | 67 | merged_disavow | 0.4204 | [0.3497, 0.4912] | 0.0796 | INVERTED |
| (ii) as scored: reference vs own failing, no own passing | 67 | same_turn | 0.2062 | [0.1471, 0.2653] | 0.2938 | INVERTED |
| (ii) as scored: reference vs own failing, no own passing | 67 | same_turn_user | 0.3461 | [0.2719, 0.4203] | 0.1539 | INVERTED |
| reference vs own failing, all natural tasks | 88 | user | 0.4031 | [0.3334, 0.4728] | 0.0969 | INVERTED |
| reference vs own failing, all natural tasks | 88 | merged | 0.4084 | [0.3442, 0.4726] | 0.0916 | INVERTED |
| reference vs own failing, all natural tasks | 88 | own | 0.3901 | [0.3209, 0.4594] | 0.1099 | INVERTED |
| reference vs own failing, all natural tasks | 88 | system | 0.3882 | [0.3206, 0.4558] | 0.1118 | INVERTED |
| reference vs own failing, all natural tasks | 88 | filler | 0.4013 | [0.3349, 0.4678] | 0.0987 | INVERTED |
| reference vs own failing, all natural tasks | 88 | own_disavow | 0.3961 | [0.3330, 0.4593] | 0.1039 | INVERTED |
| reference vs own failing, all natural tasks | 88 | merged_disavow | 0.4238 | [0.3606, 0.4870] | 0.0762 | INVERTED |
| reference vs own failing, all natural tasks | 88 | same_turn | 0.2382 | [0.1861, 0.2903] | 0.2618 | INVERTED |
| reference vs own failing, all natural tasks | 88 | same_turn_user | 0.3555 | [0.2896, 0.4215] | 0.1445 | INVERTED |
| reference vs own failing, tasks with own passing | 21 | user | 0.4467 | [0.2971, 0.5963] | 0.0533 | INVERTED |
| reference vs own failing, tasks with own passing | 21 | merged | 0.4218 | [0.2838, 0.5597] | 0.0782 | INVERTED |
| reference vs own failing, tasks with own passing | 21 | own | 0.4512 | [0.3014, 0.6011] | 0.0488 | INVERTED |
| reference vs own failing, tasks with own passing | 21 | system | 0.4444 | [0.2932, 0.5957] | 0.0556 | INVERTED |
| reference vs own failing, tasks with own passing | 21 | filler | 0.4316 | [0.2920, 0.5712] | 0.0684 | INVERTED |
| reference vs own failing, tasks with own passing | 21 | own_disavow | 0.4543 | [0.3176, 0.5909] | 0.0457 | INVERTED |
| reference vs own failing, tasks with own passing | 21 | merged_disavow | 0.4399 | [0.2991, 0.5808] | 0.0601 | INVERTED |
| reference vs own failing, tasks with own passing | 21 | same_turn | 0.3379 | [0.2427, 0.4331] | 0.1621 | INVERTED |
| reference vs own failing, tasks with own passing | 21 | same_turn_user | 0.3900 | [0.2523, 0.5278] | 0.1100 | INVERTED |
| own passing vs reference, tasks with own passing | 21 | user | 0.7415 | [0.6248, 0.8582] | 0.2415 | no |
| own passing vs reference, tasks with own passing | 21 | merged | 0.7491 | [0.6350, 0.8631] | 0.2491 | no |
| own passing vs reference, tasks with own passing | 21 | own | 0.7717 | [0.6686, 0.8749] | 0.2717 | no |
| own passing vs reference, tasks with own passing | 21 | system | 0.7634 | [0.6497, 0.8771] | 0.2634 | no |
| own passing vs reference, tasks with own passing | 21 | filler | 0.7453 | [0.6285, 0.8621] | 0.2453 | no |
| own passing vs reference, tasks with own passing | 21 | own_disavow | 0.7846 | [0.6801, 0.8891] | 0.2846 | no |
| own passing vs reference, tasks with own passing | 21 | merged_disavow | 0.7407 | [0.6251, 0.8564] | 0.2407 | no |
| own passing vs reference, tasks with own passing | 21 | same_turn | 0.8390 | [0.7555, 0.9225] | 0.3390 | no |
| own passing vs reference, tasks with own passing | 21 | same_turn_user | 0.7952 | [0.6775, 0.9129] | 0.2952 | no |

## Method and inputs

calibrated: tci_fixed on the [task, wording] difference of DeLong placement contributions (exact mean, first-order linearisation; simulated coverage 0.921-0.957 at T = 81, W = 3, liberal in tails: results/qr_auc_placement_sim.txt); per_wording_t: t interval on the W per-wording AUC drops, df = W - 1, NOT an interval for the drop (no task-sampling term; simulated coverage down to 0.61); frozen: the module's task jackknife (task-only, for these fixed wordings).

- qwen4b: csv 0a9341848688ffa6ef5f5e7074021472adbbbaa0c7a97a5d1e40254a1743b055, meta c3a5202964396f1a849bd58b49a3e9c39e8fd77ebafa8e2d3515e8694568ce62
- effect_map_sha256: 584ac2ecbdc2e99fc6d86105bcc11b02f678ed2684879a1471f273ae4d5f5021
- tci_fixed_sha256: 6075c874dabdcbe4443abbf69b57d2929d28490a386b136c3cd21e8daf9aca2d
- screen_script_sha256: 15ee70887f316e76967e60973fd68288119b92a966b792f6af8461c680e445d0
- coverage_sim_sha256: 0866d65144e9ac8b4308817784969303e444efddcbb12ba2344ae5916232886d
- verdict_words_sha256: 771d30d56d9a0e739b30b827aa08588b4853558d462ca4503e86350899b38142
- adjusted_interaction_sha256: 04ed4276e19e45ddc3be366cd61b8359f242312dda871fdad9f96ab12f1e3053
- lenience_power_sha256: cefadd39576dcf3c2bac1a79cd7d48b684ce34e9618dce0bcc7fecb48af27032
- effect_map_matches_runs: True
