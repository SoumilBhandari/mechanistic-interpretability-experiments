# Critic review: PREREG_B3_PRECISION.md (commit e1cd25d)

**2026-12-22, about 01:05 EST. Critic: opus-critic.** Read against WARRANT.md, lit_BET_LAYOUT.md, results/cloud/phase0_diag_summary.json, the phase-0 CSVs, the v4 8B CSVs, the P1 strata files and PREREG_P1_AUDIT.md. I opened no `results/behavior_p1audit*` file (I saw only two names in a directory listing) and ran no model. My calculations are CPU re-reads of phase-0 data and one simulation on synthetic data.

## Verdict: MODIFY, then freeze Part 1

- **Do not freeze the text as it stands.** One rule produces a false null (R1), the rung-1 rows cannot reach their verdict (R2), and the novelty statement is wrong (R3).
- **Freeze after R1–R6.** They are text edits and need no model output. R7 is a small extra run that can be registered now.
- **The real deadline is the first P1 read, not the Mac landing.** Partial Mac output has existed since before the draft was committed at 00:55:18. The claim to make is "frozen before any P1 output was opened".
- **Part 2 is a no-go as scoped** until its novelty claim is rewritten.

## Part 1: findings

### 1. The instrument pair is confounded, and the confound decides the sign
- The draft says "instrument pair", which is right. But the H1 and H3 decision tables then speak of "every bf16 verdict-level row" and "whether bf16 contrasts are shifted". This pair cannot support that.
- Phase 0 shows why. Against the same fp32 reference, the two bf16 stacks move in opposite directions on buggy code:

| bf16 arm vs fp32 | Buggy flips | Net flips | Mean ΔLD, buggy |
|---|---|---|---|
| Mac | 32 | +30 | +0.555 |
| Delta sdpa | 44 | −42 | −0.374 |
| Delta eager | 42 | −16 | −0.308 |

- Mac bf16 vs Delta bf16 sdpa flips 73 of 3,118 prompts, more than either flips against fp32 (32 and 45). At fixed nominal precision, the stack matters at least as much as precision.
- What the pair does support is the project's own question: do the older **Mac bf16** results survive fp32? Scope the decisions to that.
- The attention implementation is not pinned. `common.load` defaults to `attn_implementation=None` and records what it gets. §1 neither names nor asserts it, although phase 0 shows 53 sdpa/eager flips in bf16.

### 2. H3 at the verdict level is not identifiable at 8B under the phase-0 pattern
- **The SESOI is out of reach.** If only items 051 and 071 flip, at their phase-0 rates, F over 40 items is 0.245%. Since |I_RD| ≤ F(c1) + F(c2), a 1.0 pp shift would need far more flipping than that. The phase-0 spread between conditions (0 to 3.667 pp over 5 items) is 0.458 pp when diluted to 40 items.
- **So "none at the SESOI" would be true by arithmetic**, not evidence that contrasts are safe.
- **Fresh-31 is worse.** Of the 9 unsaturated 8B items, 3 are phase-0 items (051, 071, 079). Six remain: 004, 016, 041, 074, 084, 086. The rule needs 7 informative items, so a verdict needs a flip on an item classed as saturated. At 4B, 8 unsaturated items remain, so it is possible there.

### 3. The verdict order gives false nulls (the most serious defect)
- §2.3 tests "none at the SESOI" **before** "uninformative". With no informative item, every D_i is 0, the CI is [0, 0], and the row reads "none".
- §2.5 promises the opposite: fewer than 7 informative items reads "uninformative", never "no bias".
- Simulation of the written rules (synthetic; 40 items × 20 sets; 200 runs; 1,000 bootstrap draws; strictest Holm step):

| Informative items | Effect per item | True all-item I_RD | Reads "none" |
|---|---|---|---|
| 0 | 0 | 0 | 100% |
| 2 | 5 pp | 0.25 pp | 83% |
| 2 | 10 pp | 0.50 pp | 33% |
| 4 | 5 pp | 0.50 pp | 38% |
| 9 | 0 | 0 | 100% |

- The outcome map turns all-"none" into "contrasts are safe at 1 pp" and shrinks the grid. The likeliest data pattern would therefore trigger a wrong decision.

### 4. H1 and H2 depend on item counts the draft does not state
- **H1:** when items are resampled, a flip-rate CI excludes 0 only if at least 4 items flip (for 40, 31, 15 or 12 items). On the 5-item N5 list it needs 3. If only 051 and 071 flip, H1 is **not supported** even though F = 0.245% passes the 0.1% bar. The 0.90 forecast ignores this.
- **H1(c) has no fresh-31 version.** Only 016 and 041 of the N5 items are fresh.
- **If both reruns are bit-identical, the floor tests add nothing.** H1 becomes "F ≥ 0.1% on enough items".
- **H2 is close to an identity.** A flip requires |ΔLD| ≥ |m|, so "no flips beyond |m| = 5" restates "|ΔLD| is rarely above 5".
- **T = 5 was fixed on two arms and fails on the third.** Delta bf16 eager has a flip at |m| = 5.53 and a max |ΔLD| of 9.03. §0 leaves this arm out of the basis for T.
- **The H2 cluster is wrong.** "3 / (number of out-of-band chunks)" treats chunks of one item as independent. With about 34 saturated items, an item-level rule of three gives about 8.8%, not < 0.5%. "Confined" can only be a statement about these items.

### 5. "Just arithmetic" is only half answered
- The draft is right to separate the total shift from the margin-adjusted one. But the total decides H3, so a "bias" verdict can be pure thresholding.
- **The isotonic curve is pooled over items, and items differ.** Mean ΔLD on the Mac is +2.02 for item_051 and +0.43 for item_071. A pooled q(m) can report "condition-specific" when only the item mix differs.
- **I_LD has its own arithmetic.** If LD_A = a + c·LD_R within an item, then I_LD = (c − 1)·D_R, which is non-zero whenever P1 finds an effect. The phase-0 Mac slope for item_051 gives c − 1 = +0.112; the other four buggy items lie between −0.003 and +0.014. Wu et al. (2608.06564) report this linear law for quantization.
- A per-item constant offset already gives a condition spread of 0 to 2.5 pp on the phase-0 Mac arm, against 0 to 3.667 observed. Much of the apparent correlation needs no condition-specific numerics.

### 6. SESOI
- 1.0 pp over all items follows from 5 pp on about 1 item in 5. The logic is sound, but the bar is unreachable at 8B (finding 2).
- 0.10 LD is usable, because every item contributes. It needs the scale correction in finding 5.

### 7. Nulls
- Rerunning the same process tests run-to-run noise only. It says nothing about which factor caused a flip.
- The placebo is empty if reruns are bit-identical. Say so in advance.
- One rerun per instrument is one pair. 2611.29663 shows a single-pair floor failing an unchanged configuration. This matters only if the reruns are not identical.

### 8. Holm structure
- Family sizes are fine. Requiring p, CI and SESOI together is conservative.
- **The deciding set is incoherent.** "H3 supported" is decided on all 40 items, which §5 rates rung 0. Fresh-31 carries rung 1 but decides nothing.
- **Family B3-R decides nothing**, yet I_LD is the only H3 quantity that is well identified at 8B.

### 9. Rung 1 for fresh-31 is not coherent as written
WARRANT requires items "never used for strata, calibration or design", and says the stricter reading governs.
- The strata files used the v4 buggy neutral cells of **all 40** items.
- The N15 and N5 lists, and the "one item in five" behind the SESOI, come from those strata.
- All 40 items were already scored on arm A's own instrument (Mac bf16, v4 prompts).
- Rung 1 also lists fp32. Here one arm is bf16 by design, so a ruling is needed.

**Strict reading: every Part 1 row is rung 0.** "Fresh for the flip hypothesis" is a fair description, but it is not WARRANT's definition.

### 10. The one-look rule leaks
- P1 reports D for C1–C3 in both instruments. I_LD is their difference, so its point estimates are known once P1 is read, before B3 runs.
- §2.8 also asks for an analyzer frozen before any P1 CSV exists. No B3 code exists, and the Mac file lands in hours.
- The workable gate: the analyzer sha is committed before **either** P1 file is opened by anyone. P1 A19 already holds both reads until both files land.

## Part 2: novelty

**Is a condition-correlated numerical bias still unclaimed? In general, no. For LLM judges under an experimental prompt contrast, I found no one who has done it.** That is a narrow gap.

lit_BET_LAYOUT.md missed the closest work. "Full" means I read the main text or the large part of it that bears on the claim; appendices were not all read.

| Source | What it already shows | Read |
|---|---|---|
| **2611.23657**, "Same Model, Different People" | **Closest.** Fixed model, strict FP32 reference, group contrasts under TF32, BF16, FP8, engine and GPU changes. Includes Qwen3-4B-Instruct scored by a first-token logit margin. FP8 serving moved a 24B model's demographic-parity gap from 0.0567 to 0.0417, paired interval [−0.0238, −0.0064]; at matched selection the change was −0.0026 [−0.0094, 0.0044]. That is our total vs margin-adjusted split. States that the sign of the error near the threshold drives group effects. | Full |
| **2608.06564**, Wu et al. | m′ ≈ c·m + b, with an offset specific to the **kind of decision**; predicts flip rates on held-out items. Weight quantization, not bf16. | Main text, part |
| **2605.27763**, batch-conditioned refusal | Tests whether batch flips differ by prompt class and direction: 28/31 unsafe in one study; 159 vs 81 net safe across 15 models; 22/55 flips fall to 0/55 with batch-invariant kernels. | Main text |
| **"Quantizing the Judge"** (NeurIPS 2026) | Judges under fp16, INT8 and NF4, both orders. INT8 flips 8.5–11.1% of verdicts; NF4 changes position consistency by −11.2 to +14.0 points. **A judge bias measure that moves with precision.** | **Abstract only** |
| 2610.09111, Kasa et al. | 180 text classifiers under batch shape, padding, precision and device, against a repeatability floor. Changes sit at small margins. | Abstract and excerpts |
| 2611.15671 | Restart, engine, batch and kernel floors for two decision models. | Main text, part |
| 2611.29663 | Pre-registered serving-feature flips against restart and reorder floors; batch-invariant control; margin predicts flips (AUC 0.89). | Full |
| 2609.26621 (TMLR) | BF16 vs FP16 divergence is a top-two-margin event; margin-gated FP32 repair. | Main text, part |
| 2605.30218, MarginGate | Low-margin steps carry most batch-flip risk; margin-triggered verification. | Abstract and excerpts |
| 2601.02370 | Names precision and hardware among error sources that together make annotation error non-classical, which can reverse signs downstream. Argued, not measured for precision. | Excerpts |

**The two sources you named**
- **Thinking Machines 2025** (read to the start of the attention section, plus the experiment numbers): batch size, not concurrency, drives the nondeterminism. 80 unique completions in 1,000, first divergence at token 103. No verdicts, no conditions.
- **2506.09501v2** (read through the start of §3.3): variance over 12 configurations; BF16 worse than FP16, FP32 near zero. No judges and no directional or condition analysis. §4's claim that it tested no factor interactions is UNVERIFIED by me.

**Judge papers.** 2609.33044 measures judge flips and says it does not isolate root causes. 2606.26185 and 2606.13685 attribute flips to batching without testing it.

**What this does to B3's claims**
- **H2 and the abstain band are not novel.** Margin concentration and margin-gated repair are published. A band that transfers across models is a weak "novel prediction" for rung 3.
- **"Nobody has measured whether the flips are condition-correlated" (§4.1) is false** and must go.
- **"Two of those papers name it and leave it untested" is also wrong.** 2606.26185 and 2606.13685 name batching as a likely cause. I found no statement in them about condition correlation.
- **Defensible claim:** "For an LLM judge, does changing the numerical stack shift the *measured effect of a prompt manipulation*, beyond what margins predict?" The margin-adjusted residual is the contribution, not the total.
- Prereg reason 4 cites 2611.28854 for task explaining more variance than model. That paper is about LLM **social simulation**, not judging. CLOUD_PLAN.md line 81 calls it "LLM-judge bias", which is wrong.

**Search limits.** Ten web queries, a few arXiv API queries (nothing usable) and reference-chasing. DriftBench (MLSys 2026) and 2605.19537 were found but not read.

## Required edits, ranked

**Before the freeze (text only)**
1. **R1. Fix the verdict order.** Test "uninformative" (fewer than 7 informative items) first. Then add: if F(c1) + F(c2) < 1.0 pp, the row reads "**below the ceiling: SESOI unreachable**". Neither label may count as "none" in the outcome map.
2. **R2. Correct the rung.** Tag all Part 1 rows rung 0, or get Soumil's written ruling on "fresh" and on the bf16 arm before the freeze. Name one deciding item set. State that fresh-31 has 6 unsaturated items at 8B and that H1(c) has 2 fresh items.
3. **R3. Rewrite §4 reason 1 and the H3 framing** around the narrow claim above. Cite 2611.23657, 2608.06564, 2605.27763 and "Quantizing the Judge".
4. **R4. Make the identified quantity decide.** Promote I_LD to co-primary, with I_LD − (ĉ − 1)·D_R beside it, where ĉ is the within-item slope fitted on odd sets and tested on even sets. Replace the pooled isotonic curve with a per-item offset-and-slope prediction. "Condition-correlated beyond margins" requires the residual CI to exclude 0; otherwise a "bias" row reads "mechanical".
5. **R5. Fix the freeze gate.** Analyzer sha committed before anyone opens either P1 file. Disclose that partial Mac output existed at the draft's commit, and that P1's reads reveal the I_LD point estimates.
6. **R6. Repair H1 and H2.** State the 4-item (and 3-of-5) requirement and add an "uninformative" outcome below it. Use items as the H2 cluster, or word H2 as "on these items". Disclose the eager flip at 5.53. Call H2 a bound on |ΔLD|, not a finding. Pin and assert the attention implementation in both arms. Limit decisions to "Mac bf16 vs Delta fp32".

**Register now, run when convenient**

7. **R7. Add a Delta bf16 sdpa arm on the P1 bank.** About 0.9 GPU-h at 8B by the draft's own unit costs (unmeasured), about half that at 4B. It gives precision within one stack (Delta bf16 vs fp32) and stack at one precision (Mac vs Delta bf16). Without it, Part 1 cannot say which factor matters. Mac fp32 at 4B is a free addition.
8. **R8. Decide ties in advance for any CUDA bf16 arm.** In phase 0, 10 of the 44 buggy flips on Delta bf16 sdpa involve LD exactly 0, which the `>` rule sends to REJECT. Counting ties as half moves the net from −42 to −36.5. On the Mac arm no flip involves a tie.

**Before Part 2 freezes**

9. **R9.** Read "Quantizing the Judge" in full. Make the margin-adjusted residual the G-H2 headline. Replace the abstain-band prediction with one the literature does not already make. Check that the 120-item pool meets WARRANT's "fresh", not only "never scored under two instruments".
10. **R10.** Correct the 2611.28854 description here and in CLOUD_PLAN.md.

## What holds up
- The "instrument pair" wording, pairing by prompt, the item-level sign-flip test, and reporting total and margin-adjusted shifts separately.
- The §0 table: I reproduced 32 and 44 buggy flips, the net directions, and the item split. One correction: the Mac per-condition range starts at 0% (pressure), not 0.7% (collude).
- The honest forecast that verdict-level H3 is under-powered at 8B. The rules need to match it.
