# Critic review: DESIGN_PAPER_C_T2.md (sha256 8cb7e181aff49210…, including the 08:41 task-wall ruling)

**2026-12-22, about 09:00 EST. Critic: opus-critic (Opus 5.6).** Read against WARRANT.md, REVIEW_B3_PRECISION_CRITIC.md, REVIEW_B2_QUANT.md and QUALITY.md G1. No model was run and no `p1audit` file was opened.
† = my own CPU calculation. Scripts and outputs are in `results/critic_sims/paper_c_t2/`: `reread.py` (stored rung-0 data), `sim_margin.py` (synthetic data), `yield_reference.py` (mutation yield, sandbox only).

## Verdict: MODIFY
- **No-go** for a prereg from this text. **Go** for S0a (CPU) and for the cut design below.
- **The claim is still open but narrower than the design says.** A paper it does not cite (2612.10185, 7 Dec 2026) already publishes the total-shift version under quantisation.
- **Four things cannot work as written:** the item count, the I_RD headline, Gemma on a Delta A100, and the planted control (a).
- **The most useful fixes are cuts:** 6 pairs → 2, 5 families → 1, no boundary screen, no A100. About 15 → 7 GPU-h (scaled from the design's own unmeasured rates).

## 1. Novelty

**"The stack shifts a judge's measured prompt effect beyond what margins predict": I found no paper that tests this.** Search: 5 web queries plus reference-chasing, so absence is not proven.

| Source | What it takes from us | What it leaves | Read |
|---|---|---|---|
| **2612.10185 SCALE** (new) | **Quantisation changes the size of a prompt-manipulation effect.** Opinion-only vs plain prompt, 4 quantisers, Llama-3.1-8B, Qwen3-8B, Mistral-7B. At 4 bits the opinion-driven sycophancy rate rises by up to 13.74%, 40.73% and 13.10% (relative). Authority framing: little change | No margin adjustment, no judge, 16-bit reference, multiple-choice QA | Main text; appendices A–E and part of F |
| **2608.06564** | m′ ≈ c·m + b per decision kind, fitted on half the items and tested on the other half (1,082 conditions, median error 1.0 pp). **Also beyond-margin differences between decision kinds:** on 24 margin-matched pairs, 17 vs 0 flips; within \|m\| bands, a directional gap survives permutation in 8 of 10 models at 3 bits | The same item under an experimental prompt contrast; judges; precision, kernel or layout as treatments | Full |
| **2611.23657** | Fixed model, strict reference, group contrasts, matched selection (post hoc), a matched-perturbation null, and a recount that removes a group-linked shift (27 vs 4 flips become 16 vs 7) | Groups of people, not prompt manipulations. The word "judge" does not occur | Main text, A.1–A.3, A.10, A.12–A.13; parts of A.11 and B |
| **2605.27763** | Batch flips by prompt class; 22/55 → 0/55 with batch-invariant kernels; net direction depends on the model set (159 vs 81) | No margins, no within-item contrast, no judge as the subject | Full |
| **2611.27155** (new) | Quantised reward models **and three generative judges**, with A/B logit margins. **The Gaussian margin model fails for judges** (23.6% predicted, 37.6% observed in the worst case). NF4 shifts two 7B judges in opposite directions | No prompt manipulation | Main text, App. G, part of H |
| "Quantizing the Judge" | INT8 flips 8.5–11.1%, NF4 23.8–31.3%; position consistency −11.2 to +14.0 points | Unknown | **Abstract only.** OpenReview returned a bot challenge, which I did not bypass |

- **Correct the venue.** The NeurIPS site lists "Quantizing the Judge" as a NewInML affinity-event poster. The same abstract appears as a LIGHT workshop oral under another title. It is not a main-conference paper.
- **The reviewer's line will be:** "2608 already lets b depend on the kind of decision; you call a prompt condition a kind." The answer must be the within-item design and a judge outcome that matters.
- **A better headline is available.** SCALE reports amplification without a margin control. Ask: *does 4-bit quantisation amplify a prompt effect, or only rescale margins?* This is a direct test of a published claim, and it is interesting under either answer.

## 2. Attacks

### A. The margin model (most serious)
1. **The estimator absorbs the effect it looks for.** The line is fitted with conditions pooled, so a shift on L leaks into a_i and c_i. A planted 0.30 LD comes back as 0.25 (D = 2, s = 2), 0.20 (D = 4, s = 2) or 0.17 (D = 4, s = 1)†. **Planted control (a) would therefore fail on a correct pipeline.**
2. **"Mechanical" is a null read from a non-significant residual.** Item 4 gives that label whenever a CI includes 0. It feeds the likeliest outcome (P = 0.45) and the sentence "correction suffices". This is B3's R1 defect again. It needs an equivalence test.
3. **The headline is only a sub-label.** The residual is read only after the *total* I_LD passes Holm. A condition-specific shift that cancels a slope change is never tested.
4. **Curvature.** Smooth saturation is harmless (residual ≤ 0.016 LD†). A kink at 0 (slope 0.8 below, 1 above) gives a false residual of 0.28 at D = 6 and rejects in 100% of runs†. The two-fit rule helps, but it also lowers power.
5. **One regression fixes 1 and most of 4.** Within each item, on N and L rows only: ΔLD = a_i + b_i·LD_ref + γ_i·1[L]. Headline = mean γ. It recovers 0.300 in three of four settings and 0.299 in the fourth, and the kink bias falls to 0.036 at D = 6†. No odd/even split is needed.
6. **P-hat uses a Gaussian residual.** 2611.27155 shows that this misses for judges, so the I_RD residual can be non-zero from tail shape alone.
7. **Lines are unstable under 4-bit.** On the stored Qwen3-4B MLX data, per-item slopes have median 0.52 (IQR 0.29–1.06) on buggy code and 1.46 (1.19–1.71) on correct code†. "One law per decision kind" may not hold here.

### B. Power
- The design's arithmetic reproduces, but it assumes the residual varies only by prompt. **Tasks and wordings vary too.**
- **Wordings set the floor, and more tasks do not lower it.** A wording-level SD of 0.1 LD makes the task-only sign-flip test reject a true null 42% of the time at α = 0.0083†. The CI clusters on wordings and the test does not, so the two can disagree.
- **bf16: feasible.** Phase 0 gives a wording component of 0.054 LD and a residual SD of 0.31†. With 70–100 tasks and 48 wordings the MDE is 0.04 LD, or 0.10–0.12 if tasks differ by 0.3 LD (assumed).
- **4-bit: not as claimed.** On stored 4B data the wording means of the residual have SD 1.0–3.2 LD on buggy code (only 4 wordings, so rough)†. The realistic MDE is about **0.7–1.1 LD**, not 0.24–0.38. A 0.10 LD or 10% SESOI is out of reach.

### C. Yield and I_RD
- **The item target fails even with no task wall.** With the B8′-0 bug rules on the reference solutions, 27 of 80 sampled tasks accept a bug (34%, Wilson 24–45%)†. That is about 127 of 376 tasks (92–168), or about **87 confirm tasks** after a 40-task design block. At ≤ 2 bugs per task it is at most about 130 items. The target is ≥ 150 tasks and ≥ 240 items.
- One rule costs yield for no reason here: the bug must *pass* the shown assert. That rule serves the B8′ line. The gain from dropping it is unmeasured.
- **The boundary stratum is nearly empty.** The screen needs N and L *both* in band, while the manipulation gate needs them apart. Synthetic joint yield is 8% at D = 2 and 2% at D = 4 (s = 2)†. On v4 at 8B, **1 of 81** items is in band for both neutral and benign_lenient†. The design's "1 in 5" is a single-condition figure.
- 225 boundary items are unreachable by more than an order of magnitude. So are 100. **I_RD cannot be a headline.**

### D. Rung 1 and fp32
- **Pairs K and L do not meet it.** Their reference is bf16, and the stricter reading governs. Placing them "beside" an fp32 version that is only a triggered extension is not enough.
- **K has no fp32 effect to find.** In phase 0, fp32 eager and sdpa differ by at most 0.0009 LD with 0 flips†. The kernel matters only inside bf16.
- **Precision and quantisation arms against R can qualify,** because fp32 is the reference and the low-precision arm is the treatment. WARRANT does not say this. Soumil should add one sentence before the freeze.

### E. Dequantised 4-bit in fp32
- It is a valid **weight-error** contrast, but nobody deploys it, so it cannot carry "the stack shifts…".
- The gate is too loose: sign agreement ≥ 0.98 allows 2% disagreement, twice the 1.0 pp I_RD SESOI.
- The two schemes also differ in *which* tensors they touch. The MLX build perturbs the tied head (REVIEW_B2_QUANT point 5). bitsandbytes normally skips the output head (from memory, UNVERIFIED).
- **Native NF4 with fp32 compute probably makes the dense arm redundant**, because it dequantises and then multiplies in the compute dtype (from memory, UNVERIFIED). Assert logit equality on 20 prompts and drop the dense arm.

### F. Gemma on an A100
- **It does not fit.** NCSA's architecture page lists **40 GB** for both the 4-way and the 8-way A100 nodes. The design needs ≈ 49 GB. CLOUD_PLAN.md line 108 and cloud/delta/README.md say 80 GB; confirm with `nvidia-smi`, because the 14B and 32B plans depend on it too.
- Charge factors on NCSA's page: A40 0.5, A100x4 1.0, A100x8 1.5, H200 3.0 (not checked against our account).
- The fp16 arm is unsafe for Gemma 3: users report overflow and empty output in fp16 (search excerpts only).
- **Use Mistral-7B-Instruct instead.** It fits an A40 in fp32 (≈ 29 GB by parameter count). With Qwen3-8B and Llama-3.1-8B it gives SCALE's own three models. Its template and answer ids still need the G3 checks.

### G. One task or two
- **TMLR:** one task and three families can be enough *if the title says code review*. "The LLM judge as a fragile instrument" claims more.
- **ACL/EMNLP main:** a second task is needed.
- **I recommend adding one,** because the code pool is too small anyway. Use correct/incorrect grading of short QA answers with a planted wrong answer. Items are plentiful and need no sandbox. It replaces HumanEval+ as the overflow source.

### H. The task-wall ruling: sound in principle, incomplete
The default wall would have selected on generator failure, so removing it is right. Three gaps:
1. **"C's stimuli are new" is not fully true.** The B8′-0 smoke test already scored *reference* solutions of 5 tasks with both models (`b8p0_smoke.py`, `smoke_groups`; no logits stored). Also, 8 of 174 usable stage A outputs are AST-identical to the reference (5 tasks)†.
2. **It covers one direction only.** C's per-task results come from two of the same judges and would reveal task difficulty to A.
3. **"A does not tune C" is not enforced.** C reuses A's bug operators and strictness versions.

**Fix at no cost in items:** make C's design block *the tasks B8′-0 has already scored* (smoke and stage A calibration), topped up to the design size. Drop confirm items whose code matches an A-bank item. Choose strictness from C's design block only. Neither study opens per-task results of the other before its own freeze.

### I. Executable prereg (G1)
The design does not meet the rule yet and does not claim to. Before G1:
- the analyzer must run end to end under the null and under the alternative;
- **each control must be shown to FAIL once.** The design lists what could fail but no failing run. Use the pooled estimator for (a), an added condition term for (b) and the kink map for (c);
- the simulation must include task and wording variance, and the real yield.

## 3. What to cut without losing T2

| Cut | Why it is safe |
|---|---|
| Pairs P-fp, K, L, Q-mlx (6 → 2) | Keep **bf16 production stack (sdpa, c48) vs R** and **NF4 vs R**. Split bf16 into precision, kernel and layout only if it shows a bias |
| Boundary screen, boundary stratum, families C-F-bnd and C-Q | Nearly empty. With no screen, WARRANT's six screening conditions do not arise. Report all-item I_RD and flips descriptively, with the "below the ceiling" label |
| Condition S and family C-2 | Not needed for the claim. Keep N, L and the placebo F |
| Odd/even split, Φ prediction, ρ | Replaced by the single regression |
| Second bug per task | The cluster is the task; spend prompts on wordings (24 → 48) |
| 19 permutation arms, MLX gs32, Mac bf16/fp16 cells | Answer B2's question, not this one. Keep as rung-0 motivation if already run |
| Gemma-12B and the A100 job | Mistral-7B on an A40 |
| Dense dequantised arms and their gate | Native NF4 with fp32 compute |

**Keep:** the fp32 reference, prereg and freeze, independent reimplementation, planted controls, rerun floor, placebo F, three families, buggy and correct code, a small generated-verdict check.

**Result:** one Holm family of 2 rows per model (γ for bf16, γ for NF4). About 2.4 GPU-h per model, 7 in total†.

## 4. Required edits, ranked

**Before any build**
1. **R1. Replace the estimator** with the within-item regression. γ is the only headline and is tested directly. Keep the monotone fit as a robustness check.
2. **R2. Three-way decision rule.** "Beyond margins": Holm p < 0.05, CI excludes 0, \|γ\| ≥ SESOI. "Margins suffice": 90% CI inside ± SESOI. Otherwise "ambiguous". "Mechanical" is never a default.
3. **R3. Demote I_RD** to descriptive and cut the boundary screen.
4. **R4. Cut to two arms against R.** Remove K and L from every rung-1 row. Get Soumil's written sentence on fp32 as reference.
5. **R5. Replace Gemma with Mistral-7B.** Correct the A100 memory figure in CLOUD_PLAN.md and cloud/delta/README.md after checking.
6. **R6. Rewrite the novelty section** around §1. Add 2612.10185 and 2611.27155 to the literature gate. Label the total shift under quantisation a replication.

**Before the freeze**

7. **R7. Redo power** with task and wording variance. Use 48 wordings and a test that treats wordings as random. Set a separate NF4 SESOI from the design block, or register that row as a pilot.
8. **R8. Run S0a first.** Count yield with and without the shown-assert rule. Under 100 confirm tasks, the second task becomes mandatory.
9. **R9. Add the QA-grading task,** or put "code review" in the title and drop the NLP-conference target.
10. **R10. Amend the task-wall ruling** as in §2H.
11. **R11. Ship the executable prereg** with a failing run for every control.
12. **R12. Get "Quantizing the Judge" in full** by a person opening OpenReview or writing to the author. Until then cite it as abstract-only.

## 5. Go / no-go

| Step | Ruling |
|---|---|
| S0a (CPU yield count, wordings, blind checks) | **Go now** |
| S0b (Mac, design block) | Go after R1–R6 |
| Prereg freeze and Delta jobs | **No-go** until R1–R11 |
| Target | A journal venue is realistic under either decisive answer. An NLP main conference needs a "beyond margins" result **and** the second task. An "ambiguous" result is a reproducibility note, not T2 |

**What holds up:** the residual rather than the total as the contribution; one strict fp32 reference; ties counted as ½; the "uninformative" label placed first; placebo and mechanical controls that can fail; the honest I_RD forecast; one job per model.

**Limits of this review:** the yield comes from 80 sampled tasks. The 4-bit variance comes from Qwen3-4B on the old bank with 4 test wordings and a native build that mixes dtype and kernel. The cost figure inherits the design's unmeasured rates. The simulations use invented item distributions.

---

# Rev 2 pass (critic + G1 combined), design sha256 88d30cb42a23a26a…

**2026-12-22 09:03 EST. opus-critic (Opus 5.6).** No model was run and no `p1audit` file was opened. ‡‡ = my CPU simulation, `results/critic_sims/paper_c_t2/sim_rev2.py` / `.txt` (1,000 synthetic data sets per row, 400 bootstrap draws, invented item distributions).

## Verdict: MODIFY. Write the prereg once the 6 edits below are in it; no further design review is needed.
The claim, the two arms and the estimator stand. The edits are mostly deletions. The executable-prereg check then happens on the code.

## 1. Are R1–R11 applied?

| Edit | Status |
|---|---|
| R1 estimator, R3 I_RD demoted, R4 two arms + WARRANT sentence, R6 novelty, R9 QA task, R10 wall | Applied. R10 needs a pinned id list (edit 6) |
| R2 three-way rule | Applied, but some conditions are not computable (edit 5) |
| R5 Mistral | Applied. The A100 memory correction in the cloud docs is still open; the design says so |
| R7 power | Applied, but the NF4 SESOI is circular (edit 2) and its inputs are never measured (edit 1). **The design-block SESOI was an option I offered in R7. It was a mistake and I withdraw it** |
| R8 yield first | Applied (S0a) |
| R11 executable prereg | Planned, not built. Controls (a) and (d) are mis-specified (edit 5) |
| R12 | Openly deferred; cited as abstract-only |

## 2. The two-way variance test: valid, keep the idea, change the computation
- **Size holds**‡‡. At a nominal 0.025 the bootstrap rejects a true null 0.000–0.023 of the time over 7 single-task settings, including low overlap (D = 6, s = 1) and NF4-like noise. The task-only test reaches 0.42 in the worst one.
- It is conservative when tasks and wordings barely vary (SE 0.019 against a true 0.013), which costs little here.
- **It cannot be reimplemented to the stated tolerance.** With 2,000 draws, two independent runs differ by more than 0.002 in p in 59% of pairs (one data set with p ≈ 0.03)‡‡.
- **A two-way delete-one jackknife (V = V_task + V_wording) does the same job with no random numbers.** Its size is 0.003–0.021 and its SE is within about 0.004 LD of the bootstrap in the bf16-like rows‡‡.
- The design never says that wordings are nested in the judging task. The code and QA wordings are different sets, so the variance must be computed per judging task and then combined.

## 3. NF4 SESOI from the design block: yes, a problem, and worse than a forking path
- **Setting SESOI = MDE rewards noise.** With SESOI = 3.08·SE and a 90% CI half-width of about 1.68·SE, a true zero reads "margins suffice" about 84% of the time *whatever the noise is*. A worse instrument gets the same label with a wider margin.
- The 0.5·|D_R| ceiling would allow "margins suffice" with nearly half of the prompt effect unexplained.
- Power gate 4 can barely fail, because the SESOI is at least the MDE by construction.
- **No replacement is needed.** The three-way rule already handles a weak row: it reads "ambiguous". A large NF4 γ can still read "beyond margins".

## 4. QA task: the right call
- It fixes the cause (too few items). Under a true zero with a task SD of 0.3 LD, P("margins suffice" at ± 0.10) goes from about 0.75 with code only to 0.99 with both tasks‡‡.
- **It opens one hole.** Planted shifts of +0.20 (code) and −0.12 (QA) pool to about 0 and pass equivalence in 100% of runs‡‡. The current text only names the task when signs differ.

## 5. Cost: 9 GPU-h is right only if R and NF4 reuse the shared prefix
- The arithmetic reproduces (3.01 per model, 9.0 in total).
- The 52 ms rate assumes a cached item prefix. Rev 1 defined b1 that way; rev 2 says only "batch 1". At the phase-0 rate (1,192 tokens/s), full forwards of about 300 tokens would take about 0.28 s, which gives **≈ 39 GPU-h, over the cap of 20**.

## 6. G1 readiness: not yet
- **Blocker:** S0b runs on the Mac (36 GiB), with Qwen3-8B and Llama in bf16 only. It has no 8B fp32 reference, no NF4 and no Mistral. So ΔLD at 8B, the variances for §7, the NF4 SESOI and the Mistral gates **cannot be computed from it**.
- **Missing scope block:** thinking mode, system prompt, template, answer ids and decoding are not stated as HIDDEN_SETTINGS.md requires.

## 7. Required edits, ranked

1. **Move the design block to Delta and drop the Mac day.** All three models × {R, bf16-prod, NF4}, 40 code + 40 QA items, buggy/incorrect only, N and L, 48 wordings: 7,680 prompts, ≈ 0.26 GPU-h per model plus loads, ≈ 1 GPU-h in total at the design's rates. It must include the correct-code rows needed for the AUC gate (a few wordings are enough). It prints gates, timing and variance components, **never mean γ**.
2. **Delete the NF4 SESOI and the pilot clause.** One rule for both arms: max(0.10 LD, 0.10·|D_R|), with |D_R| taken from the design block and frozen as a number per model. State the expected NF4 power beside it.
3. **Replace the bootstrap with the two-way jackknife,** computed within each judging task and combined with fixed weights. Delete the N and L rows of one wording together. df = min(tasks, wordings) − 1 over the smaller stratum. Then a p tolerance of 0.002 is reachable.
4. **Stop cancellation between judging tasks.** Weight code and QA 50/50, so the estimand does not depend on yield. "Margins suffice" also needs |γ| < SESOI in *each* task; "beyond margins" needs the same sign in both. Otherwise the label is given per task and the word "judge" is not used unqualified.
5. **Make every label and control computable.**
   - Curvature fit: fix the knots, say whether they are per item, and require both fits for *both* decisive labels.
   - Placebo veto: use "γ_F's CI excludes 0 **and** |γ_F| > SESOI/2". The point rule alone would fire 14% of the time on a true zero at 87 tasks‡‡.
   - Delete "fewer than 7 informative tasks", a leftover from the sign-flip test.
   - Control (a): compare the injected with the uninjected γ (the difference must equal δ). "δ within the CI" fails whenever the arm has a real γ.
   - Control (d): the 42% figure came from another design (150 tasks, 12 wordings, α = 0.0083). Here the task-only test rejects 26% at α = 0.025 with a wording SD of 0.1‡‡. Set the bars as numbers, for example ≤ 0.035 for the pass and ≥ 0.10 for the failing run.
   - State that Holm covers "beyond margins" only; "margins suffice" carries a 5% error per row.
6. **Pin the inputs.** (i) The design-block task ids as a dated list now: smoke + stage A only. "Every task already scored" would swallow the confirm pool if B8′-0's main grid runs first. (ii) R and NF4 = one prompt per pass with the item prefix cached, with a full-forward equality check on 20 prompts. (iii) The scope block from §6.

## 8. Limits
- The simulations use normal errors and invented LD spreads. The task SDs (0.3 and 1.5 LD) are assumed, not measured.
- The curvature fit was not simulated, because the design does not define it.
- I did not re-check the literature or the Mistral licence claims (UNVERIFIED by me).
