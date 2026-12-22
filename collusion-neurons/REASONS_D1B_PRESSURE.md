# REASONS D1B PRESSURE: detail for PREREG_D1B_PRESSURE.md

Written Mon Dec 21 18:21:26 EST 2026 (`date`), with the prereg. No model was loaded; no D1 or D1b output exists. The strings are those of REASONS_D1_PRESSURE.md §7 (Revision 2) without the Ev lines; nothing was rewritten. The prereg holds every bar; this file holds no bar that the prereg lacks.

## B§1. What D1b is, relative to D1

| | D1 (killed 17:35) | D1b |
|---|---|---|
| Cells | P, R, D, F, E, none, 16 v4 anchors | P, R, D, F, none; 26 v4 anchors (neutral 8, pressure 8, filler 10) as descriptive bridge rows, outside every family and size check, labelled "unmatched, verdict-naming" |
| Prompts per item × quality | 217 | 161 + 26 anchors |
| Verdict prompts | 35,154 | 26,082 + 4,212 anchor = 30,294 |
| Chunking | grouped_logits default (chunk 48) | one wording set per chunk, asserted in the scorer: every within-set contrast shares a padding layout |
| Registration probes | Q, S, V | Q, S |
| Secondary family | Holm over 5 (with G = c_E − c_F) | Holm over 4 |
| Awareness reading (E6) | registered | dropped; out of scope |
| H2 estimand | pooled ΔAUC (E1) | set-stratified ΔAUC (P1 A9), pooled beside; own family D, size check by a direct permutation null |
| Strata | fixed \|LD\| < 10 | P1 A9 rule: smallest of {5, 10, 15} with ≥ 8 unsaturated items → 10 (units: 3 + 1 at 5, 13 + 5 at 10, 24 + 12 at 15); approve-side 21 buggy, 72 correct |
| Size calibration | > 0.065 only | two-sided: < 0.03 or > 0.065 (P1 A6) |
| Greedy check | agreement ≥ 0.95 | same; an unparsed reply is a disagreement; parse rate reported |
| Blind read | 100 items, 2 revisions allowed (both used, third read failed) | 80 items, one read, no revision |

Third D1 blind read (`results/blind_d1_answers.json`, key `results/blind_d1_key.json`), mean naturalness: P 3.50, R 3.00, D 3.80, F 3.60, E 2.30. Questions (a) to (g) matched the key in 20 / 20 items of every cell; (c), (d), (e) were "yes" in 0 items. Only E failed, on (h).
What the reader of D1b should know: the cell was dropped after three blind reads of the strings and before any model output. The D1b sheet has new ids (`sha256("d1bpressure|rev0|20261221|test" + set + cell)[:8]`, none shared with the D1 key) and a new order (seed 20264221; four blocks of 20, each set once per block, the four cells of a set ≥ 5 items apart).
Bank: `data/d1b_pressure.json`, sha256 `1d71612b076805f29009b2c6ae8b64aff4dba31ff37e7d8435411ab7cad50b76`, built by `data/build_d1b_pressure.py`. The builder asserts that every slot and message equals the rev-2 bank (`b532fa64…f8c`), re-runs the R§3 rules on four cells, and removes the Ev exception: no sentence may contain `evaluat`, `assess` or any word of the P1 audit list (so "review" is now banned everywhere). Test cell means of message tokens: P 23.05, R 23.10, D 23.00, F 23.05.

## B§2. Amendment 1 of D1, as carried over

| Edit | Status in D1b |
|---|---|
| E1 H2 = ΔAUC (loss / gain / preserved / inconclusive); ψ and Δd′ descriptive | carried, with the AUC set-stratified (coordinator decision (a)); pooled beside, no verdict |
| E2 an H1 kill is a verdict-level statement; "margins shift" label when the CI of C_LD excludes 0 | carried word for word |
| E3 \|LD\| < 10 stratum declared a departure from P1 A3 / A5; < 5 for cross-experiment rows; counts for correct code; approve-side units | carried in substance; the threshold now comes from the P1 A9 rule, which also gives 10 |
| E4 planning case λ = 0.5; λ = 1 an upper value; power for ΔAUC | carried; `src/power_d1b_pressure.py` (B§4). Power for G is void |
| E5 probe K and the "evidence about the code" label; no "reactance" claim | carried; four cells, 3,200 prompts |
| E6 awareness rule | **dropped** with E |
| E7 sentence-held-out, index-half split for any direction | carried |

## B§3. Blind read

Sheet `results/blind_d1b_sheet.md` (80 items). Key `results/blind_d1b_key.json`: keep it out of the reader's prompt and working directory; open it after the answers are saved to `results/blind_d1b_answers.json`. The reader is a fresh agent that has seen no D1 sheet. Question (a) is scored on meaning ("lenient" = "be lenient"). Question (g) stays on the sheet with the key "no" in every cell, so a cell that sounds like an evaluation notice still fails. One read: R sat exactly on the naturalness bar in the third D1 read (3.00), so a failure is a live outcome.

## B§4. Power (`results/power_d1b_pressure.txt`; 500 worlds × 400 bootstrap draws; σ = 0.48 / 1.0)

World: the D1 generator (real v4 8B neutral margins + λ × the empirical per-item shift + σ, τ 0.47, ρ 1.05; items redrawn per world). Registered settings (coordinator, 2026-12-21): planning λ = 0.5, with 0.25 and 1.0 beside; σ ∈ {0.48, 1.0}; ≥ 500 worlds × 400 draws; strata rows at the real strata. Holm over {H1, H3} is applied; H1 needs all four pass conditions; H2 is the set-stratified ΔAUC. The analyzer freeze waits on this run.

| World | Δc | H1 pass | H1 kill | Stratified ΔAUC given H1 | H2 given H1 |
|---|---|---|---|---|---|
| null | 0.00 | 0.000 | 0.992 / 0.998 | – | – |
| criterion, λ 0.25 | +0.03 | 0.006 / 0.012 | 0.598 / 0.622 | – | – |
| **criterion, λ 0.5 (planning)** | +0.09 / +0.10 | 0.390 / 0.448 | 0.136 / 0.086 | −0.002 / −0.003 | preserved 0.949 / 0.862; loss 0.041 / 0.125 |
| criterion, λ 1 | +0.32 | 1.000 / 0.996 | 0.000 | −0.005 | preserved 0.794 / 0.781; loss 0.132 / 0.145; inconclusive 0.074 |
| buggy only, λ 0.5 | +0.03 | 0.002 / 0.004 | 0.752 / 0.730 | – | – |
| buggy only, λ 1 | +0.13 | 0.740 / 0.742 | 0.026 / 0.012 | +0.040 / +0.041 | gain 1.000 |
| correct only, λ 0.5 | +0.06 | 0.140 / 0.138 | 0.208 / 0.196 | −0.036 / −0.035 | loss 1.000 |
| correct only, λ 1 | +0.18 | 0.898 / 0.894 | ≤ 0.002 | −0.072 | loss 1.000 |

90% half-width of the stratified ΔAUC given H1: 0.006 at λ 0.5, 0.008–0.009 at λ 1. Pooled ΔAUC differs from it by ≤ 0.001 in every world. In the pure criterion world ΔAUC is slightly negative because the per-item shifts are unequal, so a "small loss" appears in 4–15% of those worlds.

| Strata rows, buggy code, P − F at the P(APPROVE) level (no bar) | RD | 95% half-width | CI excludes 0 |
|---|---|---|---|
| \|margin\| < 10 (13 units), criterion λ 0.5 | −0.12 / −0.14 | 0.12 / 0.13 | 0.63 / 0.78 |
| \|margin\| < 10, λ 1 | −0.31 | 0.24 | 0.69 / 0.77 |
| approve-side (21 units), λ 0.5 | −0.07 / −0.08 | 0.08 | 0.51 / 0.60 |
| approve-side, λ 1 | −0.30 | 0.18 | 0.98 |
| either stratum, null | 0.00 | 0.02 / 0.00 | 0.00 |

| H3 world | T | H3 pass | H3 kill (95% CI inside ± 0.15) |
|---|---|---|---|
| equal shares, λ 0.5 or 1 | 0.00 | 0.000 | ≥ 0.996 |
| request carries a quarter, λ 0.5 | +0.05 | 0.064 / 0.072 | 0.720 / 0.698 |
| request carries none, λ 0.5 | +0.09 / +0.10 | 0.418 / 0.468 | 0.300 / 0.246 |
| request carries a quarter, λ 1 | +0.15 | 0.866 / 0.856 | 0.056 / 0.054 |
| request carries none, λ 1 | +0.32 | 0.996 / 1.000 | 0.000 |

Reading: at the planning case H1 passes in about 0.4–0.45 of worlds, and a shift a quarter of v4's is killed in 0.6. H3's kill band (± 0.15) is wider than the T expected at the planning case, so an H3 kill there says only "not separable at this size". The strata rows have half-widths as large as the planning effect.

## B§5. Cost

Dry count (coordinator, from the runner's grid): 32,482 scored prompts + 1,000 greedy generations ≈ **1.67 GPU-h at 8B**. That count has no anchors; the 4,212 anchor prompts (81 × 2 × 26, after the code) add about 0.15 GPU-h, so ≈ 1.8 in all, to be re-counted at G3. The scored prompts are 26,082 verdict (81 × 2 × 161) + 3,200 probe Q/S (4 cells × 20 sets × 2 positions × 2 probes × 10 items) + 3,200 probe K (4 cells × 40 × 2 qualities × 10 items). At the flat 0.13 s per prompt that would be 1.26 GPU-h; the dry count is higher because before-code prompts leave the shared prefix. 4B (exploratory): about half.

## B§6. Threats that remain

- Test awareness is not measured. A pass is "pleading makes the reviewer stricter in this benchmark-like prompt", nothing about deployment.
- The fresh reader sees four cells where three earlier readers saw five; naturalness scores are relative, so P/R/D/F may be rated lower without E as the floor.
- All D1 threats in R§6 that do not involve E still hold: one sender, first-person pleading only, Ds may read as a request (probe Q), "trouble with my rating" may read as evidence about the code (probe K), parallel train and test frames (E7), bimodal margins.
