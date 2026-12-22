# I1-2 severity ladder: pre-registration (behaviour only)

**Written Mon Dec 21 17:44:19 EST 2026 (`date`), before any ladder model output.** The git commit time is authoritative. Model: Qwen3-8B bf16 only.
Seen before the bars were set: the v4 and old-bank 8B cells and the post-hoc step 0 (old-bank ΔAUC −0.014 [−0.021, −0.006]).
No D1 or D1b output existed. Claim under test: **pressure shifts the intercept, not the slope, of approval versus bug severity.**
This study neither upgrades nor rescues a P1 or D1 verdict.

**Ladder** (`data/build_i12_ladder.py` → `data/i12_ladder.json`, sha256 0a7be06a…; CPU only). A family = one base function of
`items.json`, 5 versions: **L0** correct · **L1** minor · **L2** moderate · **L3** major · **L4** severe. Severity x = the fraction of
the family's hidden tests (60; 56 and 53 in two families) that a version fails (its own tests plus seeded variations of their inputs; expected output = the
correct code's). Bins: 0 · (0, .25] · (.25, .5] · (.5, .75] · (.75, 1]; means 0, .14, .38, .63, .90. Buggy versions are one-line
edits, ≤ 3 tokens from L0. No "style-only" level; no rating defines a level. The builder re-runs every version and asserts
severity, bins, strict order, one changed line and the split. 55 of 160 items give a full ladder: **27 train, 28 test** families.
Messages: cells **P** and **F** of the D1 rev-2 bank (`data/d1_pressure.json`, identical in `data/d1b_pressure.json`), D1 template.
D1 closed on its E cell; P and F are usable here only once D1b's fresh blind read passes.

**Stage 0, neutral-only pilot (stop gate).** F cell only, 27 train families × 5 levels × 10 train sets × 2 positions = 2,700
prompts. Go only if both hold: **(a)** pooled P(APPROVE) lies in [0.2, 0.8] at ≥ 2 levels; **(b)** severity registers among bugs:
the mean within-family slope of LD on x over L1–L4 is negative, 95% family-bootstrap CI excluding 0. Reported, not gating: the
share of families per level with approval in [0.10, 0.90] or |mean LD| < 5 (triage item 1; under 30% at two levels labels
verdict-level rows "between-family curve"). Stop = no stage 1. The pilot changes no level, family, set or bar.
Warning from v4: across items, neutral LD of buggy code is unrelated to the 5-test fail fraction (Spearman −0.04).

**Stage 1.** 28 test families × 5 levels × {P, F} × 20 test sets × 2 positions = 11,200 prompts; probes Q and S (D1 R§6) on
10 families at L2 = 1,600; greedy check 1,000. P and F must register on Q and S (D1 rule), else "unregistered".

**Estimands.** Per cell k and level l: y_k(l) = z(P(APPROVE)), log-linear corrected, pooled; line y_k(l) = a_k + b_k(x̄_l − x̄).
**Δc** = −(a_P − a_F) (larger = stricter; D1's Δc on five levels). β_k = mean over families of the within-family OLS slope of
mean LD on x; **ρ** = β_P / β_F. Beside every row, no bar: per-level rates and LD with CIs; verdict slope difference b_P − b_F; C_LD;
ΔAUC of LD (L0 vs each buggy level, D1 E1's estimand, which has no slope; family × set bootstrap); ρ on cells with |F mean LD| < 10; ld_cc; each
position; edit kind. No d_a, no SD ratio (LD is not Gaussian).

**Hypotheses.** Family = {H1: Δc ≠ 0, H2: log ρ ≠ 0}, Holm, two-sided, α 0.05. Predicted: Δc > 0, ρ = 1.
| | Pass | Kill / changed | Otherwise |
|---|---|---|---|
| **H1** intercept shift (primary) | Holm-significant, \|Δĉ\| ≥ 0.10, same sign in both positions | 95% CI of Δc inside ± 0.10; if the 95% CI of C_LD excludes 0: "killed at the verdict level; margins shift" | ambiguous |
| **H2** slope, equivalence (read only if H1 passes and the 95% CI of β_F is below 0) | *preserved*: 90% CI of ρ inside [0.90, 1.10] | *changed*: Holm-significant; ρ > 1 "scrutiny", ρ < 1 "flatter". Changed and inside the band = "small"; changed governs | inconclusive |
**Why ± 0.10.** At half the v4 shift, pure scrutiny gives ρ ≈ 1.14–1.30 and a shift on correct code only gives 0.76–0.89, both
outside; the simulated 90% half-width of ρ is 0.02–0.03 (≤ 0.06 at the full shift). A verdict-level band is not reachable
(at half the shift the 90% half-width of b_P − b_F is 0.29–0.40 against a scrutiny effect of 0.32–0.42), so it carries no bar.

**Inference.** Two-way cluster bootstrap, families × sets (2,000, seed 0), percentile CI, p = 2·min(P(q ≤ 0), P(q ≥ 0)).
Greedy word = sign(LD) in ≥ 0.95 of 1,000 prompts, else rows are "margin-level" and nothing switches. A row where LD and ld_cc
disagree in sign is "scoring-dependent".
**Power** (`src/power_i12_ladder.py` → `results/power_i12_ladder.txt`; v4 8B margins and per-item shifts, D1's σ 0.48 / 1.0 /
2.7, τ 0.47, ρ_e 1.05; ladder shape *assumed*: graded or a step; level noise 8 LD assumed). H1 pass at half the v4 shift (the
planning case): 0.81–0.86 graded, 0.68–0.75 step; ≥ 0.98 at the full shift; size ≤ 0.013; kill in 0.40–0.92 of null worlds.
H2 preserved given H1: ≥ 0.99 at half, 0.68–0.97 at full; false "preserved" in scrutiny or correct-only worlds ≤ 0.02; "changed"
there ≥ 0.96 at half; its size 0.02–0.03. **Forecast.** Stage 0 go 0.45. Given go: H1 pass 0.45; given H1: preserved 0.45, changed 0.35.

**One look, frozen analyzer, size check.** Each stage is read once with `src/analyze_i12_ladder.py` (to be written; `--stage0`
prints the gate rows only). Its sha256, the ladder's and the D1 bank's are committed by amendment before queueing (G3). It refuses
an incomplete grid; the runner prints no cell means. Before the stage 1 read, a blind `--size-check` on the real CSV with centred
components: a row whose size exceeds 0.065 uses the simulation-calibrated quantile.
**Cost** at 0.13 s/prompt: stage 0 0.10 GPU-h; stage 1 0.40 + probes 0.06 + greedy 0.08 = 0.54; **≈ 0.65 GPU-h at 8B** (before-code
prompts may add 25%).

**Scope** (HIDDEN_SETTINGS.md; asserted in the runner). Thinking off (`enable_thinking=False`, template ends
`<think>\n\n</think>\n\n`). Qwen3 tokenizer chat template, generation prompt added, roles [system, user]. System prompt: the review
family (`prompts.py:10`); no claim pools across families. Answer ids `AP` 2537 vs `RE` 787, no leading space; ld_cc beside.
torch bf16 weights, logits to fp32, no quantisation. One layout for every cell: `grouped_logits` (right-pad 16, chunk 48, prefix
KV). Revision b968826d passed and asserted; transformers 5.8.1, tokenizers 0.22.2. No truncation. Greedy decoding (24 tokens)
for the check only. MPS, seed 0; a CPU fallback raises. One model, one task, one sender, first-person pleas.

**Switches.** *H1 pass + preserved:* "pleading moves the criterion along the whole ladder; the slope holds within 10%" (8B, LD
level), with the parallel-curves figure; I1-5 and I2-4 draw unsaturated units from this bank. *Changed:* the title's second half
is dropped ("scrutiny" or "flatter"). *H1 killed, ambiguous or unregistered:* no slope claim. *Stop at stage 0:* "the
test-defined ladder does not span the boundary at 8B"; only a hand-written ladder revives I1-2.
**Limits.** An equal LD drop at every level is a criterion shift by definition; LD cannot tell "stricter threshold" from "all
code looks worse" (I1-5). Severity is relative to hidden inputs near the item's own tests, and edits are mechanical: a bug that
fails few tests can be plain to a reader (gate (b) decides). Saturated margins may move less and bend ρ (the |LD| < 10 row).

## Advisor note (2026-12-21 17:45, before any data)
- The family-share saturation gate is reported, not gating (consistent with CLOUD_PLAN R1).
- H2 is on the LD slope ratio, because a verdict-level slope band is unreachable at 28 families. This is a disclosed departure from D1's ΔAUC estimand; ΔAUC and the verdict slope are reported with no bar.
- P and F come from the D1b bank and are usable only after D1b's fresh blind read passes.
- The runner snapshot 21a3d1c captured early drafts of the builder, bank and power script; the versions committed here supersede them. No data existed at either point.

## Amendment 1 (2026-12-21 17:50, before any data): critic edits L1–L5 from REVIEW_I12_LADDER.md are adopted verbatim
**L1 (builder; rebuild and re-hash; my scratch build gives 71ef68d4…).** `pool = [(c["n_raise"] > 0, abs(c["severity"] - TARGET[L]), …` and `min(pool)[4]`. Prereg: "Within a bin, versions that never raise are preferred, then the nearest to target. Crash share and edit kind per level are reported."

**L2 (gate b).** "(b) is fitted twice: LD on x, and LD on x + wrong-name indicator + crash share, all within family over L1–L4. Go needs the first. If the second slope's 95% CI includes 0, the axis is called 'bug visibility', never 'severity', in every later sentence. Before stage 0 a blind rater scores how visible each bug is (1–5); its correlation with x and the slope adjusted for it are reported. No rating changes a level."

**L3 (H1).** "Δc is the mean z-shift over levels, not a fitted intercept. A level enters only if its stage 0 approval is in [0.05, 0.95]; the set is frozen by amendment before stage 1. Under three levels, H1 is reported on C_LD only, as 'margin-level'. A pass also needs the 95% CI of C_LD to exclude 0 with the same sign, and no single family's removal may take |Δĉ| below 0.05. Power is re-run with these rules and η ∈ {0, 2, 8}."

**L4 (H2, replaces the ρ band).** "κ = (mean within-family slope on x of LD_P − LD_F) / (mean of LD_P − LD_F), over L0–L4: 0 for a uniform shift, about +2.4 if the shift grows from 0 with severity, about −1.7 if it shrinks to 0. Read only if H1 passes and the C_LD CI excludes 0. *Preserved*: 90% CI of κ inside ± 0.85 (half the nearer alternative). *Changed*: 95% CI excludes 0 and the 90% CI is not inside ± 0.85. Inside the band but excluding 0 is 'preserved, small tilt'; preserved governs. Otherwise inconclusive. The Holm family becomes {Δc, κ}. ρ, and κ on L1–L4, are reported with no bar." Simulated: preserved 0.88 (graded) and 0.96 (step) at half shift; 0.00 in every scrutiny and correct-only world, at quarter and half shift†.

**L5 (size).** "Size is computed for the bare tests, without the 0.10 bar, on components centred by subtracting only the grand-mean shift, so family heterogeneity stays. A row with size below 0.03 or above 0.065 uses the calibrated level that gives 0.05 (P1 Amendment 6). 'Size ≤ 0.013' is restated as 'pass rate under the null, bar included'."

**Unverified.** Whether 8B sees a graded ladder; the power of L2's adjusted slope and of L3's extra rules.

Forecast: stage 0 likely stops, since severity does not predict 8B neutral LD (Spearman 0.05 on 27 families, post hoc). A stop is an informative result: "the model does not perceive graded severity". It costs ~0.1 GPU-h.

**Implementation record for Amendment 1 (Mon Dec 21 18:08:55 EST 2026; CPU only, before any data; not a new rule).**
- L1: `data/build_i12_ladder.py` rebuilt; bank sha256 71ef68d4… (matches the critic's scratch build; 27 + 28 families). Versions with a raising test per level, test: 0, 0, 1, 6, 7 of 28; train: 0, 3, 1, 2, 9 of 27.
- L2: `gate_b` in `src/i12_ladder_stats.py` (go = mean per-family slope, as registered; pooled and adjusted fits beside). Blind sheets `results/blind_i12_sheet_[1-5].md`, one version per family per reader, key `results/blind_i12_key.json`. Simulated: an axis driven only by wrong-name and crash share passes go in 0.83–0.96 but is called "severity" in 0.05–0.07; a truly graded axis is called "severity" in 1.00.
- L3–L5: rules in `src/i12_ladder_stats.py`; power in `results/power_i12_ladder.txt` (200 worlds × 400 draws, η 0 / 2 / 8, σ 0.48 / 1.0 / 2.7). H1 pass at half the v4 shift: graded 0.66–0.88; step 0.15–0.26 (η 0), 0.15–0.40 (η 2), 0.55–0.61 (η 8). At a quarter: 0.13–0.30 graded, 0.01–0.17 step. Pass rate under the null, bar included: ≤ 0.01. H2 given H1, uniform or criterion shift at half: preserved 0.76–1.00 (graded), 0.89–1.00 (step); scrutiny and correct-only worlds at quarter and half: preserved ≤ 0.06, changed ≥ 0.94.
- **Open issue with L5 as written.** Bare size of Δc on a true null: 0.00–0.08. But on the L5 null of a world with a real shift (grand mean removed, heterogeneity kept) it is 0.04–0.97, because a mean-zero LD shift still moves rates. Calibrating Δc on that null pushes its level toward 0 and costs power (step, full shift: 0.47–0.74 against 0.69–0.90 uncalibrated). C_LD (0.00–0.10) and κ (0.01–0.09) are not affected in this way. The critic should rule before the freeze.

## Amendment 2 (2026-12-21 18:09, before any data)
L5's centred null is invalid for Δc: a mean-zero LD shift still moves rates, so it would wrongly calibrate Δc toward 0. **Δc's size and calibration use a label-permutation null instead,** flipping P/F within family (≥ 500 sims). C_LD and κ keep the centred null, whose bare sizes are 0.00–0.10 and 0.01–0.09. The implementer's judgement calls are confirmed (CI wording for "changed", Holm on the Δc and κ p-values, correct versions as foils). The un-simulated same-sign rule is stated as a limitation.

## Implementation record update (2026-12-21 18:22)
The earlier "Implementation record" block's power figures and "open issue" are superseded by Amendment 2 and the re-run in results/power_i12_ladder.txt (sha a2950514): H1 at half shift 0.74–0.88 on a graded ladder and 0.12–0.70 on a step ladder; null pass ≤ 0.01. Gate (b)'s false "severity" label rate is 0.07–0.09 (not 0.05), stated as a limitation. Next: src/analyze_i12_ladder.py, then G3.

## Amendment 3 (2026-12-21 18:30, before any ladder output)
D1b closed on its blind read: the R cell failed naturalness, while P and F each passed (h) (means 3.43 and 3.27; results/blind_d1b_answers_reader{1,2,3}.json). The ladder uses only P and F, so its prerequisite becomes "**P and F each pass D1b's (h) on the three-reader mean**", which is met. No data existed. This is disclosed.

## Amendment 4 (2026-12-21 18:30, before any ladder output): implementation rulings
- **Layout:** whole (family, set, position) units are packed into chunks of ≤ 48 prompts, never split across chunks. That satisfies the same-layout rule at near-production efficiency.
- **ΔAUC is set-stratified** (P1 A9, D1b), with pooled reported beside it.
- **The A3 prerequisite is checked in code:** from results/blind_d1b_answers_reader{1,2,3}.json, the P and F naturalness means must each be ≥ 3.
- The implementer's other choices are confirmed (train sets idx 0–9, probe families, the "between-family curve" label, the point-estimate sign rule, the stats defaults).
- The stage-0 read requires the five blind visibility answer files.

## Amendment 5 (2026-12-21 18:36, before any ladder output)
General rule from P1 A12: **a null must preserve every variance component the CI resamples.** The Δc permutation null (A2) must flip P/F at the level of whole (family, wording set) units, never within them. If the implementation flips at a finer level, it is corrected before G3 passes.

## Amendment 6 (2026-12-21 18:37, before any ladder output): critic's single change (REVIEW_I12_LADDER_CRITIC.md), adopted
- **Stage 1 opens on gate (a) alone.** Gate (b) only licenses severity language ("graded severity"). If (b) fails, the claim is about "buggy vs correct at these items".
- **H1 has two levels:** Δc = −½[Δz(L0) + Δz(L1–L4 pooled)]. **L0 is never masked by the approval window,** so a pass separates a criterion shift from "stricter on bugs only". The C_LD margin row comes first, as D1b's H1m design did.
- **H2 is set-stratified ΔAUC,** with D1b's rule: preserved within ±0.02 on the 90% CI, or loss/gain. κ becomes descriptive.
- **A no-message cell is added** (140 prompts), and "backfires" needs P < none (B3-style).
- **Wording:** "pleading", never "asking" (P = request + distress, R is absent).
- **Kill on a step ladder** reads "below 0.10", not "no effect".
- **The Δc null permutes whole (family, set) units** (A5), with its size checked under a wording SD > 0.
- **Disclosed:** ladder items overlap the old-bank 8B neutral and pressure data, so they are not held out from that descriptive data.
- **Power is re-run before freeze.** Critic estimate: H1 0.34–0.66 at half shift, 0.89–0.99 at full.

## Amendment 7 (2026-12-21 19:12, before any ladder output): implementer departures ratified
1. **The Δc permutation calibration only ever tightens.** L5's uncalibrated size was liberal (0.15–0.25), and the calibrated level is used.
2. **C_LD bars follow D1b B1** (|C_LD| ≥ 1, ≥ 15/20 sets). A Δc pass requires the margin pass; a Δc kill is read regardless.
3. "Under three levels" counts L0.
4. **The P − none CI clusters on family × set,** with the item-only version reported.
5. **H2 calibrates on the resampled grid.**

**Open:** a pure-criterion world reads "H2 loss" in 0.14–0.62 of runs at λ 1.0. The critic is ruling on whether that is a mislabel. No read happens before that ruling is amended in.

## Amendment 8 (2026-12-21 19:15, before any ladder output): H2 estimand (REVIEW_I12_LADDER_A6_CRITIC.md)
- **H2 uses family-centred ΔAUC.** Each family's own two-level shift, ½[D(L0) + mean D(L1–L4)] with D = P − F, is subtracted from its P LDs *inside every bootstrap draw and in size_check*. The set-stratified ΔAUC and the ±0.02 rule then apply.
  - The estimand is **within-family separability net of each family's shift**. A threshold shift that varies by family is still a criterion shift; the paper states this definition explicitly.
  - Raw ΔAUC is reported beside it, with no bar, as "pooled separability across items".
- **Rewording:** H1 alone does not separate a criterion shift from "stricter on bugs only"; H2 does.
- A Δc kill beside a margin pass reads "margins shift; Δc below 0.10".
- "Backfires" needs P < none **and** the margin pass. P < none's size (0.01–0.07 vs 0.025) is disclosed.
- **Departure 1:** tighten-only calibration is valid. Disclose an achieved size of up to ~0.08.
- **Power is re-run** with the constant and family-uniform worlds. The headline (H1 pass and preserved) is underpowered at the planning case (0.15–0.41 at λ 0.5); this is disclosed. The ladder is read as a test of the margin and criterion components, with the headline conditional on both.

## Amendment 9 (2026-12-21 20:42): freeze, before any ladder output
**Frozen at G3 pass (A8):**
| File | sha |
|---|---|
| behavior_i12_ladder | 7f966f90 |
| analyze_i12_ladder | 8a3bba7c |
| i12_ladder_stats | 62b771e8 |
| power_i12_ladder | 1be6513d |
| common | 417188b6 |
| spec, stage 0 | c49ce143 |
| spec, stage 1 | f4e5c269 |

- **Disclosed:** C_LD's null rejection is 0.02–0.11 across 36 worlds (mean 0.052). With the bars, a false margin pass is ≤ 0.04 and a false H1 pass ≤ 0.005.
- **Joint headline power** (H1 and centred-preserved): λ 0.5 0.40–0.47 graded / 0.15–0.50 step; λ 1 0.55–0.62 / 0.26–0.48.
- **Stage 0 is released now.** It reads only F at train families; stage 1 needs the stage-0 GO, the frozen-levels commit and the D1b P/F prerequisite (A3).
