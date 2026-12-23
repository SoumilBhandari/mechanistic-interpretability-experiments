# Ambiguities in the specification, and the choice made

"Affects fixtures" says whether another reasonable reading would change any number or label in the five reports.

1. **What "sorted by (task_id, wording)" means for the noise.** `task_id` is a digit string of 1 to 3 characters in the fixtures, so string and integer order differ. Choice: string order (the contract says to read it as a string), wording as an integer, noise filled in with wording varying fastest. Affects fixtures: no. In exact arithmetic the choice cannot matter, because reordering whole tasks leaves the ANOVA unchanged; checked, differences are below 1e-15.
2. **One noise draw or two.** "Drawn once": the same noise table is used for delta = +1.36 and delta = 0. A second draw for the null would change `planted_control.null.*`.
3. **"SD 1.5".** Noise is `default_rng(20261223).normal(0, 1.5, T*W)`; only the grand mean is removed. It is not rescaled to a sample SD of exactly 1.5. Noise is added in float64 and the pseudo rows are not rounded to fp32.
4. **"Sign-flipped and arm-mis-mapped analyzers must fail"** (PREREG; REASONS section 2 does not define them, and there is no report key). Choice: sign-flipped = user - own; mis-mapped = `own` read from merged, system or filler. Each must fail the joint check (delta in the planted CI, planted CI above 0, null CI covers 0), otherwise `ok` is false. Affects fixtures: no. These wrong analyzers fail on any data: a mis-mapped one returns the same interval for both deltas, which cannot both exclude and cover 0.
5. **CI edges.** "Lie in" and "cover" are inclusive; "above 0" and "lower bound > 0" are strict.
6. **Labels when the primary fails.** The PREREG gives rung-dependent precedence over LD-only and reversed; REASONS gives the same order. A run that is reversed at r* but passes at rung 0 is therefore labelled `rung-dependent`, not `reversed`.
7. **"Both P differences > 0"** uses the point estimates, not the CIs.
8. **Secondary "LD > 0"** is the LD point estimate (REASONS wording), with Holm p <= .05.
9. **Holm.** Step-down adjusted p = running maximum of (m - i) * p(i), capped at 1.
10. **`bug_minus_correct`.** Formed per task x wording, on the transformed scale (for example a difference of sigmoids), then given the same interval. This equals the difference of the two contrasts' estimates; the SE and df need the per-cell form.
11. **`mass_answer`.** Plain median (average of the two middle values) and minimum over the T x W rows at r*; anchor rows excluded.
12. **r* = 0.** `anchor_rung0` repeats the primary's numbers, `same_rows_as_primary` = true, `passed` = the primary's. `rung-dependent` and `note` cannot occur.
13. **Zero-variance table** (possible for share LD > 0). The spec does not define t when V = 0. Choice: se = 0, zero-width CI, df = T - 1 (the else branch), p = 1 if the estimate is 0, else 0. Affects fixtures: no.
14. **Unread runs.** The contract has no status for a run that must not be read. Choice: print `UNREAD: reason`, exit code 2, write no report.
15. **Which stop rules the analyzer enforces.** Those checkable from the four top-level files: file and code shas, revision, dtype and wording-bank sha, rung in {-1, 0, 1}, row count, exactly 118 tasks x 40 wordings (ids 1..40), every expected cell complete, no duplicate or unexpected row, finite `ld` and `mass_answer`, end repeat ok and within 0.01. Not checked: GPU hours, prompt and token asserts, `parts/`, `ld_cc`, `n_tokens`.
16. **`scripts/tci_fixed.py`** is named in the PREREG but was not read. The formula used is the one in REASONS section 2.
