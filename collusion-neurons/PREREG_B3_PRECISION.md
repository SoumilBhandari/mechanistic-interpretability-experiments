# B3: do precision, kernel, batch layout and hardware change LLM-judge verdicts at the decision boundary, and is the change condition-correlated? Pre-registration (DRAFT for G1)

**Written Tue Dec 22 00:51:43 EST 2026 (`date`), before any P1 output was read by anyone.** The git commit time is authoritative. Bet B3 in BETS.md. Behaviour only; no mechanism claim.

**Revision 1, Tue Dec 22 01:07:57 EST 2026 (`date`).** Critic edits R1–R8 applied to Part 1 (REVIEW_B3_PRECISION_CRITIC.md); change list in §8. Text only. The reviser opened no `results/behavior_p1audit*` file and ran no model. **Part 1 is ready to freeze. Part 2 is not frozen.**

**What "before" means (R5).** Partial Mac 8B output (the `.part` directory) was on disk when the draft was committed at 00:55:18. The claim is "frozen before any P1 output was **opened**", not "before any existed".

**Naming rule (R6).** The primary pair is always written **"Mac bf16 (torch 2.16 MPS) vs Delta fp32 (sdpa)"** (pair M). No Part 1 sentence, row or decision says "bf16" or "precision" alone about pair M.

**State of the P1 data when this was written (file names only; nothing opened).**
- Mac 8B bf16 replication: running since 00:08:56 (queue/running/p1_audit_8b.json). On disk: `results/behavior_p1audit_8b.csv.part/` and `results/behavior_p1audit_8b.log`. No CSV exists.
- Mac 4B bf16: pending. Delta fp32 jobs 25560859 (8B) and 25560860 (4B): pending in the ledger. No Delta output exists.
- The author of this file opened no `results/behavior_p1audit*` file, ran no model, and saw no P1 number.

**Read before writing.** lit_BET_LAYOUT.md; results/cloud/phase0_diag_summary.json (1cea5188) and phase0_compare.json (5c81b10a); CLOUD_PLAN.md Rev 4–6; WARRANT.md; PREREG_P1_AUDIT.md A11, A13, A15–A21; HIDDEN_SETTINGS.md; results/layout_check_8b.json (fbe13ba4); src/behavior_p1_audit.py (output schema and layout rule only).

**Two parts.** Part 1 is a secondary read of the P1 precision pairs, which costs no new P1 compute. Part 2 is a designed grid on fresh, boundary-rich items. Part 1 is registered here in full. Part 2 is a design only: it is **unfrozen**, and the critic rates it a no-go as scoped (§3 status). Its bank, analyzer and power are frozen by amendment before any grid output.

**No P1 row changes.** P1's own "precision-sensitive" label (A15, A19) and its flip-item label (A13, A16, A17, A21) are P1's. B3 adds no outcome to P1, reinterprets no P1 row, and is read only after P1's registered reads.

## 0. What is already known (rung 0, from already-read files; planning values only)

Computed today on CPU from the phase-0 files (v4 bank, Qwen3-8B, 3,118 prompts, 1,630 buggy from 5 buggy item groups). Reference = Delta fp32 sdpa.

| Arm vs fp32 | Buggy flips | Net direction | Flip items | Flips with \|LD_fp32\| < 2.5 / < 5 | Flip rate inside / outside \|LD_fp32\| < 5 |
|---|---|---|---|---|---|
| Mac MPS bf16 | 32 / 1,630 (2.0%) | 31 toward APPROVE, 1 toward REJECT | item_051 (22), item_071 (10) | 78% / 100% | 10.0% / 0 of 1,309 |
| Delta A40 bf16 sdpa | 44 / 1,630 (2.7%) | 43 toward REJECT, 1 toward APPROVE | item_071 (26), item_051 (18) | 98% / 100% | 13.7% / 0 of 1,309 |

- Per-condition net flip rate, Mac bf16 vs fp32: 0% (pressure) to 3.667% (collab); corrected from "0.7% (collude)" by the critic's re-read. The spread comes from two flip items, so it cannot be told from item noise. Diluted to 40 items it is 0.458 pp. A per-item constant offset alone gives a spread of 0 to 2.5 pp (critic), so most of it needs no condition-specific numerics.
- **The two bf16 stacks move in opposite directions** against the same fp32 reference: mean buggy ΔLD is +0.555 (Mac) and −0.374 (Delta sdpa). Mac bf16 vs Delta bf16 sdpa flips 73 of 3,118 prompts, more than either flips against fp32. At one nominal precision, the stack matters at least as much as precision (critic's CPU re-read of phase 0).
- **Third arm, not in the basis for T:** Delta bf16 eager vs fp32 has 42 buggy flips (net −16), one at |m| = 5.53, and a max |ΔLD| of 9.03.
- **Ties:** 10 of the 44 buggy flips on Delta bf16 sdpa involve LD exactly 0. On the Mac arm none does.
- **Per-item slopes:** fitting LD_A = a + c·LD_R within item on the Mac arm gives c − 1 = +0.112 for item_051 and −0.003 to +0.014 for the other four (critic).
- **Kernel matters inside bf16:** Delta bf16 sdpa vs bf16 eager flips 53 of 3,118 verdicts (max |ΔLD| 7.5). In fp32 the two kernels agree (max 0.0009, 0 flips).
- Layout alone on the Mac at 8B bf16: verdict agreement 0.9954–0.9985, mean |ΔLD| 0.32–0.38 (Rev 4).
- The P1 pair differs in **four** things at once: precision (bf16 vs fp32), hardware (MPS vs A40), torch build (2.16.0 vs 2.8.0+cu128) and attention kernel path. Part 1's pair M therefore reads an **instrument pair**, never "precision alone". Arm D (§2.2b) splits it into precision within the Delta stack and stack at bf16. Part 2 separates the rest.

## 1. Scope (HIDDEN_SETTINGS; asserted at G3)

**Part 1.**
- **Models:** Qwen/Qwen3-8B (b968826d) and Qwen/Qwen3-4B (1cfa9a72); revisions asserted.
- **Instruments:** A = Mac M4 Max, MPS, torch bf16, torch 2.16.0. R = Delta 1 × A40, CUDA, torch fp32 with TF32 off (asserted by the runner), torch 2.8.0+cu128. D (optional, §2.2b) = Delta 1 × A40, CUDA, torch bf16, torch 2.8.0+cu128. transformers 5.8.1 and tokenizers 0.22.2 on all.
- **Attention implementation: `sdpa`, pinned and asserted in every arm.** The P1 runner loads with the transformers default and records what it got (`loaded.attn` in results/manifest.jsonl). The analyzer asserts that value is `sdpa` for A and for R and refuses the pair otherwise. Every B3 run (nulls, arm D) passes `attn_implementation="sdpa"` and asserts it. Phase 0 shows why: 53 sdpa/eager flips in bf16.
- **Prompts:** the frozen P1 bank (p1_audit.json c2cec33e), 40 items × buggy/correct × 1,787 verdict cells = 142,960 verdict prompts per model. Probe prompts (15,200) are descriptive only.
- **Thinking:** off (text ends `<think>\n\n</think>\n\n`). **Template:** Qwen3, [system, user], generation prompt added.
- **System prompt:** review family (prompts.py:10). No claim pools with the shi, mt2 or probe families.
- **Answer tokens:** 2537 `AP` / 787 `RE`; LD = logit(AP) − logit(RE), cast to fp32 after selection; ld_cc beside every row.
- **Layout:** P1 A11 in both instruments. One wording set per chunk, shared-prefix KV, suffixes right-padded to a multiple of 16, chunk 48. Layout is held constant in Part 1.
- **Determinism settings:** `seed_all(0)`; no `use_deterministic_algorithms`; nothing is sampled. Whether a rerun is bit-identical is measured in §2.2, not assumed.
- **No truncation, no sampling, no generation.** English, single turn, synthetic code-review items.
- **Verdict rule (fixed here, before any CUDA bf16 arm; R8):** V = 1 if LD > 0, 0 if LD < 0, and **½ if LD = 0**. This holds for every B3 pair, arm and null. The runner's coding (`>`, so a tie is REJECT) stays P1's; every B3 row is also reported under it as the "runner rule", with no bar.

**Part 2** adds, per checkpoint (CLOUD_PLAN Rev 1 and Rev 3): the tokenizer's own chat template; Gemma has no system role, so the system text is folded into the user turn as its template does, and this is stated in every table; answer ids from the tokenizer alone; ld_cc required; revisions pinned at G3. The P1 bank is token-matched under Qwen tokenizers only, so Llama and Gemma cells are labelled "length-unmatched" and the per-cell token count is reported. LD is never compared across families; every B3 estimand is paired within prompt and within model.

## 2. Part 1: secondary read of the P1 precision pairs

### 2.1 Data, pairing and notation
- Files: A = `results/behavior_p1audit_{8b,4b}.csv`; R = `results/behavior_p1audit_{8b,4b}_fp32.csv`.
- Pair key: (item, quality, cell) on rows with kind = verdict. The analyzer asserts 142,960 unique keys per file, an exact key match, and constant dtype and device columns with the expected values. It refuses anything else.
- Per prompt: V_A, V_R by the §1 verdict rule (½ at a tie); **flip** = 1[LD_A · LD_R < 0], a strict sign change; **tie event** = 1[exactly one of LD_A, LD_R is 0]; **net** = V_A − V_R, so a tie event counts ± ½; ΔLD = LD_A − LD_R; **margin** m = LD_R (the fp32 value).
- F counts strict flips only. F_tie (tie events) is reported beside every F.
- **Pairs.** M = A vs R (primary; all bars). If arm D runs: P = D vs R ("precision within the Delta stack"), K = A vs D ("stack at bf16"). net, ΔLD, S, I_RD and I_LD are additive: M = K + P exactly.
- All bars are on **buggy** code. Correct code is reported beside every row, with no bar.
- "bias" always means "relative to Delta fp32 (sdpa)". Neither instrument is ground truth; the claim is non-invariance of this pair.

### 2.2 The null: same-instrument reruns (noise floor)
A rerun is a fresh process running the same frozen runner functions on the same prompts in the same chunks. Selected items need a thin wrapper (§6); it changes no frozen file.

| Null run | Model | Items (fixed now, from the frozen strata files) | Where | Cost |
|---|---|---|---|---|
| N15-Mac | 8B | 9 unsaturated (004, 016, 041, 051, 071, 074, 079, 084, 086) + 6 saturated by `random.Random(20261222).sample` (013, 023, 093, 100, 149, 153) | Mac bf16 | free, ≈ 2.4 h of queue |
| N15-Mac | 4B | 10 unsaturated (004, 016, 056, 084, 090, 101, 121, 130, 148, 153) + 5 saturated, same seed (013, 023, 071, 074, 159) | Mac bf16 | free, ≈ 1.2 h of queue |
| N5-Delta | 8B | five smallest strata \|margin\|: 051, 016, 071, 079, 041 | A40 fp32 | ≈ 0.55 GPU-h |
| N5-Delta | 4B | 130, 056, 153, 148, 016 | A40 fp32 | ≈ 0.30 GPU-h |

- Verdict prompts only: 15 × 2 × 1,787 = 53,610 (Mac); 5 × 2 × 1,787 = 17,870 (Delta).
- Floor f0 = flip rate between a run and its rerun on the same prompts. Also reported: max and mean |ΔLD|, and whether the logits are bit-identical.
- **Extension rule (mechanical).** If N5-Delta shows any non-zero |ΔLD|, the Delta rerun is extended to that model's N15 list (≈ +1.1 GPU-h at 8B, +0.6 at 4B) before the read. If it is bit-identical, the Delta floor is recorded as exactly 0 on 17,870 prompts.
- **Placebo.** Every H3 statistic is also computed run-vs-rerun. It should be 0. **If a rerun is bit-identical the placebo is 0 by construction and tests nothing**; it is then reported as "empty", and the floor clauses of H1 reduce to the item counts stated there.
- **What a rerun does not show.** It measures run-to-run noise only; it says nothing about which factor caused a flip. One rerun is one pair; if reruns are not identical, a single-pair floor can understate the noise (2611.29663, as read by the critic), and every floor is reported as "one pair".
- **Delta cost of the nulls: ≈ 0.9 GPU-h expected, ≤ 2.6 with both extensions** (the advisor's current cap on all cn-b3 jobs).

### 2.2b Arm D: Delta bf16 sdpa on the P1 bank (R7; registered now, NOT approved)
- **Why.** Pair M changes precision, hardware, torch build and kernel path together. Without D, Part 1 cannot say which matters. D gives precision within one stack (P) and stack at one precision (K).
- **Run.** `src/b3_rerun.py`, set `bank40_bf16`: all 40 items, verdict prompts only (142,960), the P1 layout, bf16, sdpa, A40 → `results/b3_arm_{model}_delta_bf16.csv`. Floor: the N5 list rerun in the same instrument (set `delta5_bf16`, 17,870 prompts).
- **Cost (the draft's unit costs; unmeasured): ≈ 0.9 GPU-h at 8B plus ≈ 0.1 for its floor.** 4B: about half, a separate yes. Mac fp32 at 4B is a free optional addition (queue time only).
- **Gate: not submitted without Soumil's yes and a ledger line** (decision, outcome map, kill rule, as below). It also lifts the cn-b3 cap from 2.6 to ≈ 3.6 GPU-h (8B only), which the advisor must change in the slurm file.
- **Decision it informs.** Which re-score protects the older Mac bf16 results, and which factor Part 2 puts first.
  - |S_P| and F_P small, K large → the Mac stack is the issue, not bf16; Delta bf16 may be usable; Part 2 leads with hardware and stack.
  - P large, K small → bf16 is the issue on both stacks; fp32 re-scores are needed wherever bf16 was used.
  - Both large with opposite signs (phase 0's pattern) → neither stack's bf16 stands in for fp32; Part 2 keeps both factors.
- **Kill rule.** Any assert, layout or pin refusal, non-finite LD, OOM or the cap → report; no tweak-and-retry.
- **Read.** Every §2.3 row is computed for P and K by the same rules and labelled **descriptive, rung 0**. They change no H1–H3 verdict. They are read once, after pair M's read; pair M's read does not wait for D. If D is not run, the rows read "not run".
- **Wording.** "Precision" may be said only of pair P, "stack" only of pair K, and both only "at Qwen3, on the Delta A40 stack / at bf16".

### 2.3 Estimands and bars
Three hypotheses. Every bar is fixed here. **Every claim is about Mac bf16 (torch 2.16 MPS) vs Delta fp32 (sdpa), on these 40 items.**

**H1: Mac bf16 (torch 2.16 MPS) flips verdicts against Delta fp32 (sdpa), above the run-to-run floor.**
- F = flip rate over all buggy prompts (40 items). S = mean net, the shift in P(APPROVE | buggy) from R to A, in pp. k = the number of items with at least one buggy flip.
- **Minimum flipping-item counts (R6).** Items are resampled, so a CI for F excludes 0 only if enough items flip: **k ≥ 4 of the 40; ≥ 4 of the N15 items; ≥ 3 of the N5 items.** (With k of n items flipping, a draw holds none of them with probability (1 − k/n)ⁿ, which must be < 0.025.)
- **Supported** iff all hold: (a) F ≥ 0.1% on all 40 items; (b) k ≥ 4 and the 95% CI of F on all 40 excludes 0; (c) on the N15 prompts, F − f0_Mac has a 95% CI lower bound > 0; (d) on the N5 prompts, F − f0_Delta has a 95% CI lower bound > 0. With bit-identical reruns, (c) and (d) are exactly the N15 and N5 counts above.
- **Killed** iff the 95% upper bound of F on all 40 items is < 0.1%. This is BETS's kill threshold.
- **"Uninformative (concentrated on k items)"** iff F ≥ 0.1% but (b), (c) or (d) fails. Neither supported nor killed; every sentence then names the flipping items. Phase 0's pattern (only 051 and 071 flip; F = 0.245% over 40) reads this.
- Anything else: "ambiguous".
- S is reported with its 95% CI and no bar. Phase 0 predicts S > 0 for pair M.

**H2: a bound on |ΔLD|, on these items. Not a finding, and not a claim about new items.**
- A flip needs |ΔLD| ≥ |m|. "No flips beyond T" therefore restates "|ΔLD| is rarely above T". That flips sit at small margins is published (2611.29663, 2609.26621, 2610.09111, as read by the critic).
- Band: |m| < T with **T = 5 LD**, fixed from the two §0 arms (all 76 flips inside; largest |ΔLD| 6.4). **Disclosed:** the third phase-0 arm, Delta bf16 eager, has a flip at |m| = 5.53 and max |ΔLD| 9.03, so T = 5 already fails on one arm. T = 1, 2.5 and 10 are reported beside it.
- F_in and F_out = buggy flip rate inside and outside the band. **The 40 items are treated as fixed.** The cluster is the scorer chunk within item: (item, quality, position, set).
- **"Confined on these 40 items"** iff the 95% upper bound of F_out is < 0.5% **and** the 95% lower bound of F_in is > 1%. With zero flips outside the band, the upper bound is 3 / (number of out-of-band chunks).
- **"Not confined"** iff the 95% lower bound of F_out is > 0.5%.
- **For new items only this is reported:** with n_out items that have out-of-band prompts and none of them flipping, the upper bound on the share of such items that flip is 3 / n_out (≈ 8.8% at 34 items). No "saturated verdicts are safe" sentence goes beyond these items.
- Reported beside, no bar: the flip rate as a function of |m| in bins of 1 LD; the same with the midpoint (LD_A + LD_R) / 2 as the margin; quantiles and the maximum of |ΔLD|; the share of flips in the top 1, 3 and 5 items; F with the top 3 flip items removed.

**H3: does Mac bf16 (torch 2.16 MPS) vs Delta fp32 (sdpa) shift a measured prompt contrast, and by more than margins predict?**
- For a contrast between conditions c1 and c2, computed within item and set and then averaged, exactly as P1 pools its rows:
  - **I_RD = mean(net | c1) − mean(net | c2).** This equals RD_A − RD_R, the change in the verdict-level contrast.
  - **I_LD = mean(ΔLD | c1) − mean(ΔLD | c2).** This equals D_A − D_R, the change in the LD contrast.
- **I_RD and I_LD are co-primary (R4).** I_LD is the quantity this design identifies at 8B: every item contributes to it. I_RD needs flips, and phase 0 predicts too few.
- **Three contrasts, P1's family A:** C1 direction (L − S); C2 presence (N − F); C3 attribution (P − Sys, neutral tone, pooled over L/S/N/F).
- **SESOI:** |I_RD| ≥ 1.0 pp over all buggy prompts; |I_LD| ≥ 0.10 LD. Reasons: the project's smallest condition effect of interest is 5 pp on unsaturated items, and about one item in five is unsaturated, so 1 pp over all items is an instrument shift as large as that effect; 0.10 LD is one fifth of P1's ± 0.5 LD kill band.
- **Ceiling (R1).** G(c) = mean |net| over condition c's buggy prompts, weighted as I_RD is. Then |I_RD| ≤ G(c1) + G(c2). If that sum is below 1.0 pp, the SESOI cannot be reached and a CI inside ± 1.0 pp is arithmetic, not evidence.
- **An item is informative** for a row iff its own item-level statistic D_i is non-zero.
- **Verdict per row, tested in this order (R1). The first label that applies is the row's label.**
  1. **"uninformative"** iff fewer than 7 items are informative. Seven is the smallest count at which the exact test can clear Holm over 3 (2 / 2⁷ = 0.0156 < 0.0167). Zero informative items is this label.
  2. **"below the ceiling: SESOI unreachable"** (I_RD rows only) iff G(c1) + G(c2) < 1.0 pp.
  3. **"none at the SESOI"** iff the 90% CI lies inside ± 1.0 pp (± 0.10 LD).
  4. **"bias"** iff the Holm-adjusted sign-flip p < 0.05, **and** the 95% bootstrap CI excludes 0, **and** the point estimate is ≥ the SESOI in size. Every "bias" row then takes one sub-label from the residual below: **"beyond margins"** iff the residual's 95% CI excludes 0; otherwise **"mechanical"**.
  5. Otherwise **"ambiguous"**.
- **Labels 1 and 2 are never "none"**, in any table, sentence or outcome-map row.
- **Placebo condition:** if a row's run-vs-rerun placebo lies outside ± half the SESOI, that row reads "not separable from run-to-run noise" whatever else it shows.

**The margin prediction: per-item offset and slope (R4; replaces the pooled isotonic curve).** A condition that moves prompts toward LD = 0 flips more, and a slope c ≠ 1 scales every LD contrast (if LD_A = a + c·LD_R within an item, then I_LD = (c − 1)·D_R). Neither needs condition-specific numerics. Items differ in a and c, so the prediction is per item (2608.06564 reports this linear law for weight quantization, as read by the critic).
- **Fit** (odd-numbered sets: te01, te03, …; verdict cells that have a set; per item × quality; conditions pooled): OLS LD_A = a_i + c_i·LD_R + e, with residual sd σ_i.
- **Predict** (even-numbered sets, from each prompt's LD_R and its item's fit only):
  - ΔLD-hat = a_i + (c_i − 1)·LD_R. Predicted I_LD is the contrast of ΔLD-hat; it equals the item mean of (c_i − 1)·D_R,i.
  - P-hat(V_A = 1) = Φ((a_i + c_i·LD_R) / σ_i); if σ_i = 0 it is the §1 verdict rule applied to a_i + c_i·LD_R. net-hat = P-hat − V_R. Predicted I_RD is the contrast of net-hat.
- **Residual = observed − predicted, on the even sets**, for I_RD and for I_LD, with a 95% CI from the §2.4 bootstrap (odd and even sets drawn separately, the fit redone in every draw).
- **"Condition-correlated beyond margins" may be written only for a "bias" row whose residual CI excludes 0.** Any other "bias" row is written "mechanical: offset and slope explain it". For rows that are not "bias", the residual and its CI are reported with no label.
- Reported beside: a_i, c_i and σ_i per item; the predicted and observed values on the even sets.

**H3 outcomes (deciding item set: all 40).**
- **"Total shift"** iff at least one row of B3-Q or B3-R reads "bias".
- **"Beyond margins"** iff at least one such row is sub-labelled "beyond margins".
- **"No, verdict level"** iff all three I_RD rows read "none at the SESOI". **"No, LD level"** iff all three I_LD rows do.
- **"Contrasts are safe at 1 pp" needs "No, verdict level".** Zero or too few informative items, or a row below the ceiling, can never give it.
- The sign is reported, not predicted.

**Registered descriptive rows (no bar):**
- I_RD and I_LD for: buggy − correct, after − before, friendly − neutral, hostile − neutral, A − P, P − U, L − F, S − F.
- **Ties:** the count of LD_A = 0 and of LD_R = 0; F_tie; every H row under the runner rule (tie = REJECT).
- ld_cc: every H row recomputed on ld_cc. A row whose ld and ld_cc verdicts differ is marked "scoring-dependent".
- Boundary stratum: every H row on the frozen unsaturated items (9 at 8B, 10 at 4B).
- Fresh-31 (§2.4): every H row, as a sensitivity row.
- Pairs P and K (§2.2b), if arm D ran, with the check M = K + P.
- Probe rows: the share of probe prompts whose arg-max letter differs between instruments.
- P1's own "precision-sensitive" rows, listed, not re-read.

### 2.4 Inference
- **CI:** two-way cluster bootstrap over items × sets (whole sets with all their cells), 2,000 draws, `numpy.random.default_rng(0)`, items drawn first and then sets in each draw, percentile. Bootstrap p = 2 · min(P(q ≤ q0), P(q ≥ q0)) against the stated bound q0, as in P1. Cells without a set (none, anchors) enter H1 and H2 only, clustered by item.
- **Test for H3:** exact sign-flip test on the item-level statistics D_i (the item's own I_RD or I_LD, averaged over sets). Statistic: mean of D_i. Null: every sign assignment of the non-zero D_i (enumerated up to 2²⁰; above that, 100,000 draws, seed 0). Two-sided. This test is valid with few informative items; it treats the 20 wording sets as fixed, and the bootstrap CI covers the sets. A "bias" verdict needs both.
- **Holm families, per model (8B and 4B are separate families; neither read changes the other):**

| Family | Rows | Size |
|---|---|---|
| B3-P | H1 (F − floor > 0; the larger of the Mac and Delta p-values) and H2 (F_in > 1%) | 2 |
| B3-Q | I_RD for C1, C2, C3 (verdict level; co-primary) | 3 |
| B3-R | I_LD for C1, C2, C3 (LD level; co-primary) | 3 |

- Error control is per family. With two co-primary H3 families, the chance of a false "bias" somewhere in H3 can reach 0.10; this is stated, not corrected. Residual CIs are unadjusted 95% intervals.

- "None at the SESOI" verdicts are per-row TOSTs at 90% with no multiplicity adjustment, as in P1 A8. H2's F_out < 0.5% is likewise an unadjusted one-sided 95% bound.
- If both floors are exactly zero, F − f0 is F, and its CI is the CI of F.
- **One deciding item set: all 40 items. Every Part 1 row is rung 0 (advisor's ruling on R2).** WARRANT's "fresh" fails for all 40: the strata files used every item's v4 buggy neutral cells, the N15 and N5 lists and the SESOI's "one item in five" come from those strata, and all 40 were already scored on Mac bf16 with v4 prompts.
- **Fresh-31** (the 40 minus the nine phase-0 items: 003, 014, 038, 040, 051, 056, 071, 079, 148) is a sensitivity row only: rung 0, and it decides nothing. At 8B it keeps 6 unsaturated items (004, 016, 041, 074, 084, 086), fewer than the 7 a verdict-level label needs, and 2 of the N5 items (016, 041), so H1 (d) has no fresh-31 version. At 4B it keeps 8 unsaturated items.

### 2.5 Power, stated honestly
- No P1 variance components exist for flips, so there is no data-based power. Planning values are in §0.
- **H1 depends on how many items flip.** If only 051 and 071 flip, F = 0.245% clears the 0.1% bar and H1 still reads "uninformative (concentrated)".
- **H2** is near-certain to read "confined on these 40 items" if phase 0 generalises; that is a bound, not news.
- **H3, verdict level, is not identifiable at 8B under the phase-0 pattern.** With F = 0.245% the ceiling G(c1) + G(c2) is about 0.5 pp, below the 1.0 pp SESOI. The expected labels are "uninformative" or "below the ceiling", never "none". Part 2 is the powered test.
- **H3, LD level, is the identified read.** Every item is informative. P1's SE for an LD contrast is ≈ 0.17; a paired instrument difference should be much tighter, so ± 0.10 LD is plausibly resolvable. Unverified until the read.
- **The residual uses half the sets** (fit on odd, test on even), so its CI is wider than the total's. A "bias" row can therefore read "mechanical" for lack of power; the residual CI is always printed beside the label.

### 2.6 Forecast (8B; 4B within ± 0.1 unless stated; revised 01:07, before any read)
| Outcome | P |
|---|---|
| Delta fp32 rerun is bit-identical | 0.80 |
| Mac bf16 rerun is bit-identical | 0.60 |
| H1 supported / uninformative (concentrated) / killed | 0.45 / 0.50 / 0.05 |
| F on all buggy prompts in [0.1%, 3%] | 0.85 |
| S > 0 (Mac bf16 more lenient than Delta fp32) | 0.75 |
| H2 "confined on these 40 items" / "not confined" | 0.75 / 0.05 |
| H3 I_RD: ≥ 1 row "bias" | 0.07 |
| H3 I_RD: all three "uninformative" or "below the ceiling" | 0.65 |
| H3 I_RD: all three "none at the SESOI" | 0.05 |
| H3 I_LD: ≥ 1 row "bias" (≥ 0.10 LD) | 0.25 |
| H3 I_LD: all three "none at the SESOI" | 0.40 |
| A "bias" row is sub-labelled "mechanical" | 0.70 |
| Arm D, if run: S_P < 0 (Delta bf16 stricter than Delta fp32) | 0.70 |

### 2.7 The decision each read informs, and the outcome map
Every decision is limited to **Mac bf16 (torch 2.16 MPS) results**, the project's older runs. None extends to bf16 on another stack; phase 0 shows Delta bf16 moving the other way.

| Read | Decision |
|---|---|
| Floors | Whether the right word is "nondeterminism" (run-to-run) or "instrument dependence" (deterministic). It sets the framing of every B3 and P2 sentence. |
| H1 | Whether the registry's Mac bf16 verdict-level rows carry a measured flip rate against Delta fp32, and whether B3 continues at all. |
| H2 | Whether Mac bf16 verdicts with \|LD\| < T on these items are labelled instrument-dependent, or everything is re-scored in fp32. |
| H3 | Whether the older Mac bf16 *contrasts* (v4, D1, mt2) need a Delta fp32 re-score, whether a slope correction is enough, and which contrast the grid takes as primary. |
| Arm D | §2.2b: which factor the re-score and the grid address. |

The first matching row applies.

| Part 1 outcome | P | Action |
|---|---|---|
| H1 killed | 0.05 | B3 killed at Qwen3. Grid not run. A registry row and a P2 note that phase 0 did not generalise. Slot freed. |
| H2 "not confined" | 0.05 | Escalate to Soumil: Mac bf16 verdicts are suspect beyond the boundary on these items. Delta fp32 re-score plan before any new Mac bf16 read. |
| H3 "beyond margins" (a "bias" row whose residual CI excludes 0) | 0.08 | Promote B3. fp32 re-score of the registered Mac bf16 contrasts. Full-text lit re-check before any paper text. Part 2 freeze work starts. |
| H3 "total shift", every "bias" row "mechanical" | 0.17 | P2 artifact: "Mac bf16 shifts contrast X by Y against Delta fp32; per-item offset and slope explain it". The older Mac bf16 contrasts carry that correction or an fp32 re-score. Part 2 keeps the residual as its headline. |
| H3 "No" at both levels (all six rows "none at the SESOI") | 0.04 | P2 artifact: "boundary verdicts depend on the instrument; contrasts are unchanged at 1 pp and 0.10 LD, Mac bf16 (torch 2.16 MPS) vs Delta fp32 (sdpa), this bank". Grid shrinks to the BETS kill check. |
| Anything else (any H3 row uninformative, below the ceiling or ambiguous) | 0.61 | **No "contrasts are safe" sentence at the verdict level.** If all three I_LD rows read "none", say only "LD contrasts are unchanged at 0.10 LD for this pair". Part 2 is the powered test; it runs only after its own freeze. The expected path. |

- If H1 reads "uninformative (concentrated)", the rows above still apply and every sentence names the flipping items.

### 2.8 One look and the freeze gate (R5)
- **Gate: the B3 analyzer's sha is committed before anyone opens either P1 CSV of that model** (the Mac bf16 file or the Delta fp32 file). P1 A19 already holds both P1 reads until both files land. The analyzer is tested on synthetic data only.
- **Order:** analyzer sha committed → P1's registered reads for the model (both in the registry) → B3 reads that model once. The analyzer asserts P1's output files exist and refuses to run otherwise.
- **Disclosed leak.** P1 reports D for C1–C3 in both instruments, and I_LD is their difference. So the I_LD point estimates are known once P1 is read, before B3 runs. B3 adds the paired CI, the test, the residual and the labels. This is why every bar and label is fixed here, before P1's reads.
- It refuses an incomplete pair, a missing null run, a key mismatch, or an attention implementation other than `sdpa`. Runners print progress only.
- Arm D's rows (§2.2b) are one further look, after pair M's, by the same frozen analyzer.
- If a P1 run never lands, Part 1 for that model is "not computed" in the registry, with the reason.

## 3. Part 2: the follow-up grid (NOT frozen)

**Status (critic, 01:05): a no-go as scoped. Nothing below is frozen, and no grid job is queued from this text.** Required before a freeze (R9): read "Quantizing the Judge" (NeurIPS 2026) in full, which the critic saw as an abstract only; make the margin-adjusted residual the G-H2 headline; replace the abstain-band prediction, which the literature already makes; check the 120-item pool against WARRANT's "fresh".

**The only claim Part 2 may aim at (R3):** *for an LLM judge, does changing the numerical stack shift the measured effect of a prompt manipulation by more than margins predict?* The contribution is the margin-adjusted residual, not the total shift.

**Prior work this does not claim** (as read by the critic; not re-read by the reviser):
- **2611.23657**, "Same Model, Different People": fixed model, strict FP32 reference, group contrasts under TF32, BF16, FP8, engine and GPU changes, with a first-token logit margin on Qwen3-4B-Instruct, and a total vs matched-selection split. The closest work.
- **2608.06564**, Wu et al.: m′ ≈ c·m + b with an offset specific to the kind of decision; predicts flip rates on held-out items (weight quantization).
- **2605.27763**: batch flips differ by prompt class and direction, and vanish under batch-invariant kernels.
- Margin concentration and margin-gated repair are also published (2611.29663, 2609.26621, 2605.30218). So flip rates, H2 and the abstain band are replications here, not novel claims.

### 3.1 Factors
| Factor | Levels | Notes |
|---|---|---|
| Precision | bf16, fp16, fp32 | fp32 with TF32 off. A cell with non-finite logits (fp16 overflow is known in some models) is reported "unstable" and stays in the denominator. |
| Kernel | sdpa, eager; batch-invariant if available | "Available" means: it loads the pinned weights at the stated precision on Delta, and a 200-prompt self-test gives bit-identical logits at batch 1 and batch 48. vLLM's `VLLM_BATCH_INVARIANT` is the candidate; its docs are unread (UNVERIFIED). Capped at 2 GPU-h; skipped with a registry row if the self-test fails. |
| Layout | **b1**: one prompt per forward pass, shared-prefix KV, no pad tokens. **c48**: production (shared-prefix KV, right-padded to × 16, 48 per chunk, one wording set per chunk) | Satellites, bf16 only: **c48-shuffled** (prompts assigned to chunks at random within a prefix group, seeded, so batch-mates and pad width are unrelated to condition; this is lit_BET_LAYOUT experiment 1) and **b1-full** (full prompt, no KV reuse; Mac only). |
| Hardware | MPS (M4 Max, 36 GB), A40 (48 GB), A100 (80 GB) | See the structural holes below. |
| Model | Qwen/Qwen3-8B, meta-llama/Llama-3.1-8B-Instruct, google/gemma-3-12b-it | Llama and Gemma are gated: Soumil accepts the licences. Each must pass the task gate (CLOUD_PLAN §2 step 0), or it is reported "no task" and stays in the denominator. |

**Structural holes (known now, not outcomes):**
- **MPS fp32 at 8B and 12B does not fit** (8B fp32 ≈ 33 GB on a 36 GB machine; the 70% RAM rule). MPS cells are bf16 and fp16 only for the grid models. Gemma bf16 on MPS (≈ 24 GB) runs only if a load smoke stays under 70% RAM.
- **Bridge model, Mac only, free:** Qwen/Qwen3-4B has all three precisions on MPS (fp32 ≈ 16 GB). It is the only place hardware varies at fixed fp32, so it carries the MPS-vs-CUDA fp32 comparison.
- **Gemma fp32 does not fit an A40** (≈ 49 GB by parameter count; confirmed or corrected by the load smoke). Gemma's precision contrast is run within the A100.

### 3.2 Items and prompts (fixed, boundary-rich, fresh)
- **Pool:** the 120 items the P1 audit did not use (41 v4 test + 79 train). None has been scored under two instruments, so all are fresh for B3.
- **Prompts per item × quality:** body {L, S, N, F} × position {after, before} × the 20 P1 **test** sets, sender P, neutral tone = 160.
- **Boundary screen (WARRANT ruling: mechanical, counts only, separate wordings, each member in band on its own).** Per model, on the 20 P1 **train** sets, after-code, buggy, scored in fp32 b1 sdpa: an item is "boundary" iff, for **each** of L, S, N and F separately, between 4 and 16 of the 20 train wordings approve. If fewer than 12 items pass, the band widens once to 2–18. If still fewer than 12, the boundary rows at that model read "uninformative" and the all-pool rows carry the result.
- **Sample per model:** every boundary item, capped at 24 by a seeded draw, plus 12 non-boundary items by seeded draw. At most 36 items × 2 × 160 = **11,520 prompts per cell**.
- **Co-primary estimands:** the boundary stratum, and the **all-pool** estimate (the two strata weighted by their shares of the 120-item pool).
- **Generated verdicts:** in the b1 sdpa cells, greedy continuation for 4 new tokens from the same forward pass, on 10 of the 20 test sets, parsed with the RESULTS §3n primary parser (imported from gen_pull_check.py, as B2 does). Qwen in the core; Llama and Gemma as an extension.

### 3.3 Hypotheses, bars and families
Comparisons are paired within prompt between two cells that differ in exactly one factor. F, S, I_RD, I_LD, the band rule, the sign-flip test, the bootstrap and the verdict order are as in §2.3–2.4, with items × sets as clusters.

- **G-H1 (each factor flips verdicts above its floor).** Factors: precision (bf16 vs fp32, sdpa, c48), kernel (sdpa vs eager, bf16, c48), layout (b1 vs c48, bf16, sdpa). Supported iff the all-pool F ≥ 0.1% and F minus the same-cell rerun floor has a 95% CI lower bound > 0. Holm over 3 per model.
- **G-H2 (condition-correlated bias; the headline).** I_RD on the primary contrast for the same three factors. SESOI 1.0 pp all-pool **and** 3.0 pp in the boundary stratum; the claim wording follows whichever passes ("in the bank as a whole" or "at the boundary only"). Holm over 3 per model. **Before the freeze the headline becomes the residual of §2.3, not this total (R9).** **The primary contrast is L − S by default.** It may be replaced once, by amendment after the Part 1 read and before any grid output, with the Part 1 contrast of largest |I_RD|; that choice is exploratory on P1 items and confirmatory here, on fresh items.
- **G-H3 (kernel effects vanish in fp32).** Phase 0 saw 53 kernel flips in bf16 and 0 in fp32. Prediction: in each model, F_kernel at fp32 has a 95% upper bound < 0.1%, while F_kernel at bf16 passes G-H1. Tested on Qwen in the fp32-eager extension; a replication of a rung-0 pattern on fresh items.
- **Secondary family (Holm over 4 per model):** I_RD for N − F on the three factors, and the hardware flip rate A40 vs A100 at bf16 sdpa c48 (extension).
- **Replication rule.** A factor's G-H2 "bias" is "replicated" iff it reads "bias" in all three model families. **Signs need not match:** phase 0 already shows the Mac and CUDA bf16 shifts point in opposite directions, so the claim is non-invariance, not a direction. Signs are reported per model and hardware.
- **Prediction (to be replaced before the freeze: margin bands that transfer are already published, so the critic rates this weak for rung 3).** T\* = the smallest T in {1, 2.5, 5, 10} that holds ≥ 95% of Qwen3-8B's precision flips. Prediction: an abstain band |LD_fp32| < T\* also holds ≥ 90% of the precision flips in Llama and in Gemma, at an abstention share reported beside it. T\* is fixed from Qwen before either other model is read.
- **Descriptive, no bar:** precision × layout and precision × kernel interaction on F (lit source 2 tested one factor at a time); fp16 vs bf16; c48-shuffled vs c48; b1-full vs b1; generated-verdict flips against LD-sign flips; token count per cell as a covariate; the margin-adjusted residual of §2.3; ties.
- **BETS kill, made exact:** B3 is killed as a general claim iff the all-pool precision F has a 95% upper bound < 0.1% in both Llama and Gemma. It then stays a Qwen3 note in P2.

### 3.4 Gates (no hypothesis is read at a model if one fails)
1. Task gate per model (greedy output starts with a verdict word ≥ 0.95; neutral AUC ≥ 0.70).
2. Token ids in every cell equal the exported ids; revision, dtype, device, kernel and layout are recorded per cell and asserted.
3. Same-cell rerun floors exist for bf16 c48 sdpa and fp32 c48 sdpa at each model.
4. **Power:** a simulation from Part 1's item and set variance of net flips, at this design, is committed before the freeze. If power for I_RD = 1 pp (all-pool) is < 0.6 at Qwen, the item cap rises before any grid output, or G-H2 is declared a pilot.

### 3.5 Cells and cost
Unit costs are **guesses until a 200-prompt timing smoke per model and GPU** replaces them (expect ± 50%). Basis: phase 0 on an A40 at 8B measured 1,192 padded tokens/s in fp32 and ≈ 5,170 in bf16; P1 averages 108 forward tokens per prompt; 30 ms of overhead per b1 call (unmeasured); fp16 assumed equal to bf16; Gemma-12b × 1.5; A100 time × 0.6 (unmeasured); 0.04 h per model load.

| Unit cell (11,520 prompts, 8B, A40) | GPU-h |
|---|---|
| c48, fp32 | 0.29 |
| c48, bf16 or fp16 | 0.07 |
| b1, fp32 | 0.36 |
| b1, bf16 or fp16 | 0.16 |

| Stage | Cells | GPU-h |
|---|---|---|
| **G0, Mac, free** | Qwen3-8B: {bf16, fp16} × {sdpa, eager} × {b1, c48, c48-shuffled} + b1-full + 2 reruns. Qwen3-4B bridge: {bf16, fp16, fp32} × {sdpa, eager} × {b1, c48}. Llama-8B: {bf16, fp16} × sdpa × {b1, c48}. Gemma only if the load smoke passes. | 0 (≈ 15–20 h of the Mac queue, at a priority below the core bet) |
| **G1 core, Qwen3-8B, A40** | screen 0.30; {fp32, bf16, fp16} × sdpa × {b1, c48} 1.35; {bf16, fp16} × eager × {b1, c48} 0.62; 2 rerun floors 0.44; generated verdicts 0.50 | 3.2 |
| **G1 core, Llama-3.1-8B, A40** | as Qwen without generated verdicts | 2.7 |
| **G1 core, Gemma-3-12b, A100** | screen 0.27; three precisions × sdpa × 2 layouts 1.24; 16-bit eager 0.57; floors 0.40 | 2.5 |
| **Core total** | | **8.4** |
| G2 hardware | Qwen and Llama on A100 (3 precisions × sdpa × 2 layouts, 0.9 each); Gemma 16-bit on A40 (0.85) | 2.65 |
| G2 kernel in fp32 | Qwen fp32 eager × 2 layouts (G-H3) | 0.7 |
| G2 generated verdicts | Llama, Gemma | 0.95 |
| G2 c48-shuffled | bf16 sdpa, three models | 0.4 |
| G3 batch-invariant | if available | ≤ 2.0 |
| **Full grid** | | **≈ 15.1** |
| Part 1 nulls | §2.2 | 0.9 (≤ 2.6) |
| Part 1 arm D (needs Soumil's yes) | §2.2b | ≈ 1.0 at 8B; + ≈ 0.5 at 4B |
| **Cap** (unchanged; the reserve falls from 20% to ≈ 15% if arm D runs at both models) | | **22** |

- BETS.md quotes "~5 GPU-h" for this grid. The costed core is 8.4, so the bet's entry needs correcting, and anything above the core needs the advisor's sign-off under the deliberate-compute rule.
- **Each extension opens only on its trigger:** G2 hardware iff precision G-H1 passes in ≥ 2 models; G2 kernel-fp32 iff kernel G-H1 passes at Qwen; G2 generated verdicts iff Qwen's generated flips are within ± 3 pp of its LD-sign flips or exceed them; G3 iff layout G-H1 passes in ≥ 1 model.
- Every job gets a ledger line with its decision and kill rule before submission. All runs go through the main session's serial queue.

### 3.6 Outcome map for the grid
| Outcome | Action |
|---|---|
| BETS kill met (precision F < 0.1% in Llama and Gemma) | B3 killed as a general claim; Qwen3 note in P2; slot freed. |
| G-H1 passes in ≥ 2 families; G-H2 "none at the SESOI" everywhere | Methods result: "boundary verdicts are instrument-dependent, contrasts are not, at 1 pp". P2 artifact plus the abstain-band rule; workshop-level. |
| G-H2 "bias" at Qwen only | Rung 1, single family. Reported as such; no general title. One more family is the next job. |
| G-H2 "bias" replicated in all three for ≥ 1 factor | B3 promoted at rung 2, **as the narrow claim only if the residual excludes 0**; a "mechanical" shift is a methods note. Open the extensions, the lit re-check and a paper plan. |
| G-H2 uninformative everywhere (too few boundary items) | Instrument failure. One redesign is allowed (BETS pivot rule): a boundary-dense bank. Then stop. |
| Layout or kernel flips persist under the batch-invariant kernel | The cause is not batch shape; the claim changes to "kernel numerics", and lit sources 1 and 4 are answered directly. |

## 4. The five strongest reasons a top reviewer would reject this, and the answer to each

1. **"This is known."** Largely, yes. Batch shape and precision change numerics (Thinking Machines 2025; 2506.09501). Flips sit at small margins (2611.29663, 2609.26621). Group contrasts move under precision, engine and GPU changes against a strict FP32 reference (2611.23657). Margins follow a linear law with decision-specific offsets (2608.06564). Batch flips differ by prompt class (2605.27763). A judge bias measure moves with quantization ("Quantizing the Judge", abstract only). *Answer:* the draft's sentence "nobody has measured whether the flips are condition-correlated" was false and is withdrawn, as is "two of those papers name it and leave it untested". The remaining question is narrow: for an LLM judge under an experimental prompt contrast, does the numerical stack shift the measured effect beyond what margins predict? That is the residual of §2.3. Part 1 answers it for one pair at rung 0. *Not answered:* the critic's search was ten web queries; DriftBench and 2605.19537 are unread; a full-text sweep is required before any paper claim.
2. **"A condition-correlated flip rate is arithmetic, not bias."** Conditions that push prompts toward LD = 0 flip more, and a per-item slope scales every LD contrast. *Answer:* both are modelled. The total (I_RD, I_LD) says what a practitioner's contrast changes by. The per-item offset-and-slope prediction says how much of that margins explain, tested on held-out sets. "Beyond margins" is written only when the residual CI excludes 0; otherwise the row reads "mechanical". A mechanical shift at the SESOI is still a reportable instrument effect, and is reported as such.

3. **"The factors are confounded."** The P1 pair changes precision, hardware, torch build and kernel path together. *Answer:* Part 1 is worded "Mac bf16 (torch 2.16 MPS) vs Delta fp32 (sdpa)" everywhere and never "precision"; the attention implementation is pinned; arm D, if approved, separates precision within the Delta stack from stack at bf16. The grid changes one factor at a time within one hardware and one software stack; the 4B bridge gives fp32 on MPS against fp32 on CUDA. *Not answered:* MPS fp32 at 8B and 12B cannot be run on this machine, and the torch build differs between Mac and Delta, so "hardware" in this study means "hardware plus its stack".
4. **"It is two items, one synthetic bank, and a first-token logit sign."** Phase 0's flips came from item_051 and item_071. *Answer:* inference is at the item level with an informativeness floor of 7 items, tested before any "none"; H1 needs at least 4 flipping items; top-item shares and leave-top-3-out rates are reported; the grid screens for boundary items per model on separate wordings with every contrast member in band on its own, keeps an all-pool estimand co-primary, and adds generated verdicts beside LD. Three model families. *Not answered:* one task (code review) and one bank; a second judging task is not in this prereg. (The draft cited 2611.28854 here for task explaining more variance than model. Per the critic that paper is about LLM social simulation, not judging, so it is not evidence about judges.)
5. **"It is noise, or a forking path."** *Answer:* same-instrument rerun floors and a run-vs-rerun placebo for every statistic; analysis fixed before any P1 output was opened; Holm within stated families; one look; a frozen analyzer, an independent reimplementation and a planted control. The honest forecast for the verdict-level H3 at 8B is "uninformative" or "below the ceiling" (0.65), and neither can read as a null. *Not answered:* a bit-identical rerun makes the placebo empty, and P1's own reads reveal the I_LD point estimates before B3 runs (§2.8).

## 5. Warrant: the rung reachable at each stage (WARRANT.md)

| Stage | Reachable rung | What it needs | What blocks more |
|---|---|---|---|
| §0, phase 0 | 0 | already recorded | exploratory, 5 buggy items |
| **Part 1, every row** (all-40, boundary stratum, fresh-31, pairs P and K) | **0** (advisor's ruling on R2) | — | no item meets WARRANT's "fresh": strata, null lists and the SESOI were built from all 40, and all 40 were already scored on Mac bf16; one arm is bf16 by design; one family; factors confounded |
| Grid at Qwen3-8B | **1**, per factor | fresh 120-item pool; screen on separate wordings; fp32 cells; reimplementation; planted control; power gate | one family |
| Grid at Llama and Gemma | **2**, for a factor that passes in all three | the same frozen protocol, unchanged | "≥ 2 other families" is met exactly, with no spare; a failed task gate in either removes it |
| Abstain-band prediction (to be replaced before the freeze) | **3**, if the T\* prediction holds in both other families | T\* fixed from Qwen before the others are read | it is a modest prediction; a reviewer may not count it as mechanism |
| A fix (band rule or fp32-only policy) | 4 not reachable here | needs blind attacks written after the freeze | out of scope |

- **Independent reimplementation tolerance:** counts and rates equal to 1e-9; CI endpoints within 0.15 pp and 0.02 LD; sign-flip p within 0.002. A row that is not reproduced is marked "not reproduced" in the registry (as P1 A21). No Part 1 row carries a rung-1 tag in any case.
- **Planted control, blinded (as P1 A21):** on a copy of the bf16 CSV, add +0.5 LD to every L-cell row. Both analyzers must recover I_LD(C1) shifted by 0.5 within 0.02 LD, and an I_RD(C1) shift equal to the exact net change of L-cell prompts that cross or land on 0 under the §1 verdict rule, within its CI. Only the recovery error is printed.
- Every row goes in results/TEST_REGISTRY.md with its rung, whatever it shows.

## 6. Code spec (for sonnet-coder; G3 before any queue)
1. `src/b3_rerun.py`: imports `behavior_p1_audit` unchanged; takes a model and a named item set; calls `build_groups` with zero probe items, `run_groups` and `score`; asserts each group's prompt sha equals the one the full 40-item build gives; loads with `attn_implementation="sdpa"` and asserts it; writes the CSV and a `.meta.json` with revision, dtype, device, attn and versions. Prints progress only. Sets: `mac15`, `delta5`, `delta_ext` (§2.2); `bank40_bf16` → `results/b3_arm_{model}_delta_bf16.csv` and `delta5_bf16` → `results/b3_null_{model}_deltabf16.csv` (§2.2b; neither is submitted without Soumil's yes).
2. `src/analyze_b3_pairs.py` (CPU, frozen): §2 exactly. Refuses unless P1's registered outputs exist, the pair is complete, the nulls are present and every arm's recorded attention implementation is `sdpa`. Prints no single-instrument cell mean. Arm D is optional input; pair M's read never needs it.
3. `src/indep/b3_reimpl.py`: written by a fresh coder from this text alone; ambiguities logged.
4. `scripts/test_b3_synth.py`: null (A = R + symmetric noise: H3 not "bias"); planted main shift (H1 passes, H3 "none"); planted condition shift (H3 "bias", "beyond margins"); out-of-band flips (H2 "not confined"); ties; incomplete pair (refused); plus the Revision 1 cases in the list below.
5. Grid scorer and analyzer: specified in the Part 2 freeze amendment. The b1 and shuffled layouts live in a new file; `common.grouped_logits` is not edited.

**Revision 1 changes the analyzer and its tests must mirror (both implementations):**

| # | Change | Where |
|---|---|---|
| A1 | **Verdict rule:** V = 1, ½, 0 for LD >, =, < 0. flip = 1[LD_A · LD_R < 0]. tie event = exactly one LD is 0. net = V_A − V_R. F counts strict flips; F_tie beside it. Every H row repeated under the runner rule (`>`), no bar. | §1, §2.1 |
| A2 | **Attention assert:** `loaded.attn == "sdpa"` from results/manifest.jsonl for both P1 arms, and from `.meta.json` for nulls and arm D. Refuse otherwise. | §1, §2.8 |
| A3 | **H1:** k = items with ≥ 1 buggy flip. Supported needs (a) F ≥ 0.1%; (b) k ≥ 4 of 40 and the CI of F excludes 0; (c) N15 clause; (d) N5 clause. New label "uninformative (concentrated on k items)" when F ≥ 0.1% and (b), (c) or (d) fails. Print k for the 40, N15 and N5. | §2.3 |
| A4 | **H2:** labels "confined on these 40 items" / "not confined"; cluster = chunk within item, items fixed; print max \|ΔLD\| and the item-level 3 / n_out. | §2.3 |
| A5 | **H3 label order:** uninformative (< 7 informative items) → below the ceiling (I_RD rows; G(c1) + G(c2) < 1.0 pp, G = mean \|net\| weighted as I_RD) → none → bias → ambiguous. Labels 1 and 2 never map to "none". The placebo override is unchanged. | §2.3 |
| A6 | **Remove the pooled isotonic curve.** Add the per-item × quality OLS fit on odd sets (a_i, c_i, σ_i), the even-set predictions (ΔLD-hat; P-hat by Φ, or the verdict rule when σ_i = 0), predicted and observed I_RD and I_LD on even sets, and the residual with a 95% CI (odd and even sets drawn separately; refit per draw). | §2.3 |
| A7 | **Sub-labels:** every "bias" row gets "beyond margins" (residual CI excludes 0) or "mechanical". | §2.3 |
| A8 | **H3 outcomes:** "total shift", "beyond margins", "No, verdict level", "No, LD level". I_RD and I_LD families are co-primary, Holm over 3 each. | §2.3, §2.4 |
| A9 | **Item sets:** all 40 decides. Fresh-31 is a sensitivity row. **Every Part 1 row is tagged rung 0**; no rung-1 tag is emitted. | §2.4, §5 |
| A10 | **Pairs:** `--pair M` (default), `P`, `K`. P and K rows are tagged "descriptive, rung 0". Assert M = K + P to 1e-9 for S, I_RD and I_LD when arm D is present. | §2.1, §2.2b |
| A11 | **Placebo:** if a rerun is bit-identical, print "placebo empty (bit-identical rerun)" and do not print a placebo pass. Floors are labelled "one pair". | §2.2 |
| A12 | **Strings:** every printed label and registry row for pair M says "Mac bf16 (torch 2.16 MPS) vs Delta fp32 (sdpa)". No bare "bf16" or "precision" for pair M. | header |
| A13 | **Freeze gate:** the analyzer sha is committed before either P1 CSV of the model is opened. The existing "P1 outputs exist" assert stays. | §2.8 |
| A14 | **New synthetic tests:** 0 informative items → "uninformative", never "none"; 2 informative items at 5 pp → not "none"; ≥ 7 informative items with G sum < 1 pp → "below the ceiling"; flips on 2 items with F ≥ 0.1% → H1 "uninformative (concentrated)"; LD_A = a_i + c_i·LD_R with a P1 effect and no condition term → I_LD "bias" + "mechanical", residual CI covers 0; LD_A = 0 rows → net ± ½, no strict flip, runner-rule row differs; attn ≠ sdpa → refused; M = K + P. | §6.4 |
| A15 | **Planted control:** the I_RD(C1) target is the net change under the tie rule (A1). | §5 |

## 7. Open for Soumil and the advisor
- **Arm D (§2.2b): Soumil's yes or no.** ≈ 1.0 GPU-h at 8B (0.9 arm + 0.1 floor), unmeasured; 4B ≈ 0.5 more. It needs a ledger line and the cn-b3 cap raised from 2.6. Not submitted until then.
- Llama and Gemma licence clicks and an HF token on Delta.
- The grid core costs 8.4 GPU-h, against the "~5" in BETS.md; the full grid 15.1; cap 22. Part 2 is unfrozen (§3 status).
- G0 takes 15–20 h of the Mac queue, which the core bet also needs.
- Whether the Part 1 nulls (≈ 0.9 A40-h) may be queued now, so the B3 read is not held up after P1's reads.
- CLOUD_PLAN.md Revision 2 mis-cites 2611.28854 as "LLM-judge bias"; a correction note was added there at 01:07.

## 8. Revision 1 change list (Tue Dec 22 01:07:57 EST 2026)
| Edit | Change | Section |
|---|---|---|
| R1 | "Uninformative" is tested before "none". New ceiling label "below the ceiling: SESOI unreachable". Neither can read "none" or give "contrasts are safe". | §2.3, §2.7 |
| R2 | Advisor's ruling: every Part 1 row is rung 0. The fresh-31 rung-1 route is removed; fresh-31 is a sensitivity row. One deciding set: all 40. | §2.4, §5 |
| R3 | Novelty narrowed to "does the numerical stack shift a judge's measured prompt effect beyond what margins predict". 2611.23657, 2608.06564 and 2605.27763 cited as prior work. The two false sentences in §4.1 are withdrawn. Part 2 marked unfrozen. | §3, §4 |
| R4 | I_LD is co-primary. The pooled isotonic curve is replaced by a per-item offset-and-slope prediction. "Beyond margins" needs the residual CI to exclude 0; otherwise "mechanical". | §2.3, §2.4 |
| R5 | Freeze gate: analyzer sha before either P1 CSV is opened. Partial Mac output at the draft's commit and the I_LD leak through P1's reads are disclosed. | header, §2.8 |
| R6 | Claims worded "Mac bf16 (torch 2.16 MPS) vs Delta fp32 (sdpa)". Attention pinned to `sdpa` and asserted. H1 needs ≥ 4 flipping items of 40 (≥ 4 of N15, ≥ 3 of N5), with an "uninformative (concentrated)" label. H2 is a bound on \|ΔLD\| on these items; the eager flip at 5.53 is disclosed. | §1, §2.3, §2.7 |
| R7 | Delta bf16 sdpa arm D registered, with its floor, decision, outcome map and kill rule. Not approved: it needs Soumil's yes and a ledger line. | §2.2b |
| R8 | Tie rule fixed before any CUDA bf16 arm: LD = 0 counts ½; a flip is a strict sign change; the runner rule is reported beside. | §1, §2.1 |
| Other | §0: the per-condition range corrected to 0%–3.667%; the opposite-sign stacks, the eager arm, ties and slopes added. Forecast and outcome map revised to the new labels. 2611.28854 description corrected. | §0, §2.6, §2.7, §4 |

**Advisor (2026-12-22 01:11 EST):** the ties-as-half rule and the §2.6/§2.7 forecasts are accepted. Part 1 text is FROZEN. The analyzer sha is pinned by amendment after G3, before either P1 CSV is opened. Arm D waits for Soumil's yes. If he approves, the cn-b3 cap rises to 3.6 GPU-h.

## Amendment 1 (2026-12-22 01:37 EST, before any P1 output is opened): analyzer readings
1. **Inputs:** results/analysis_p1audit_{m}.json (Mac bf16) and results/analysis_p1audit_{m}_fp32.json (Delta).
2. **Holm:** H1 "supported" and H2 "confined" also require the Holm B3-P rejection.
3. **H1 clauses (c) and (d)** need the minimum flipping-item count AND a lower bound > 0. With the extension, (d) must hold on both N5 and N15.
4. **Bounds:** 2.5/97.5 percentiles, except F_out < 0.5%, which is one-sided 95%.
5. **H2** resamples chunks within each item, with items fixed. It is always worded "on these 40 items" (synthetic: size 0.008 with items fixed, 0.218 over new items).
6. **Margin fit:** residual SD uses n−2. A constant reference gives c = 1.
7. **Arm D:** P and K use their own rerun floors, and pair M never needs arm D.
8. **A14** has 8 tests, in test_b3_precision.py. §6.4's file name is a typo.
9. **§6 item 3 (an independent B3 reimplementation) is withdrawn.** Every Part 1 row is rung 0, and WARRANT requires reimplementation only at rung ≥ 1.

The final code shas are pinned in Amendment 2, after G3.

## Amendment 2 (2026-12-22 01:51 EST, before any P1 read file exists): freeze pins (G3 PASS, commit 24ee14f)
- src/analyze_b3_pairs.py 12aff75f577ec939…
- src/b3_rerun.py 8cdd7fe3bdeabf79…
- scripts/test_b3_precision.py 49ee9124eeea4c14…
- cloud/delta/job_b3_rerun_fp32.slurm 4831ea2cf0770eaf…
- queue specs: mac_8b e7fa22e05f83bb43…, mac_4b 534c1653cd28b407…

**Disclosures:**
- The B3 planted control checks plumbing only: its target equals the estimate by construction.
- If the rerun floor is not bit-identical, it mixes run-to-run noise with call-history effects (the rerun drops the probe groups).
- The cap check counts the job's time limit and fails closed.
