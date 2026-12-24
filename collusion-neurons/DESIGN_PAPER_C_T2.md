# Paper C at T2: does the stack change a judge's prompt effect, or only rescale margins? (DESIGN rev 2, not a prereg)

**Rev 2 written Tue Dec 22 2026, about 09:00–09:30 EST.** It replaces rev 1 (sha256 8cb7e181…, 08:35–08:41, git ef24d55) after REVIEW_PAPER_C_T2_CRITIC.md (verdict MODIFY). It applies R1–R11 and takes every cut in the critic's §3. Design only: nothing was built, no model was run, nothing is frozen and no job is queued from this text. The prereg (PREREG_C_STACK.md, to be written) carries the bars. A bar in this file is "proposed" in WARRANT's sense and decides nothing.

**Read for rev 2:** the critic review; WARRANT.md (including the 2026-12-22 "numerical stack as the variable" ruling); rev 1; the Hugging Face model API for Mistral-7B-Instruct (§2). No `p1audit` file was opened.

**Not read by me:** any cited paper. Every statement about prior work is "as read by the critic", with the critic's own caveats. † = the critic's CPU calculation (`results/critic_sims/paper_c_t2/`). ‡ = my own arithmetic in this file, unchecked by anyone.

## 0. What changed from rev 1

| Rev 1 | Rev 2 | Why |
|---|---|---|
| 6 pairs | **2 arms, each against fp32** | K and L had a bf16 reference; K has no fp32 effect to find† |
| Line fitted with conditions pooled, odd/even split, Φ prediction, ρ | **One within-item regression; headline = mean γ** | The pooled line absorbs the effect: a planted 0.30 LD returns as 0.17–0.25† |
| "Mechanical" whenever a CI includes 0 | **Three-way rule with an equivalence test** | A null read from a non-significant residual |
| I_RD co-primary, boundary screen and stratum | **I_RD and flips descriptive, all items** | 1 of 81 v4 items is in band for both conditions† |
| 5 Holm families, 30+ rows per model | **1 family, 2 rows per model** | — |
| Conditions N, L, S, F | **N, L, F** | S is not needed for the claim |
| ≤ 2 bugs per task, 24 + 10 wordings | **1 bug per task, 48 wordings** | Wordings set the power floor; a second bug adds no cluster |
| Gemma-3-12B on an A100 | **Mistral-7B-Instruct on an A40** | NCSA lists 40 GB A100s; Gemma fp32 needs ≈ 49 GB |
| Dequantised dense arms, MLX gs32/gs64, 19 permutation arms | **Native NF4 with fp32 compute** | The dense arm is not deployed and is probably redundant |
| Split-N null | cut | The rerun pair and the placebo F already cover it |
| ≈ 15 GPU-h core, cap 40 | **≈ 9 GPU-h core, cap 20** (§7) | — |

## 1. Target, claim and novelty

- **Target:** T2 = rung 1 per model, rung 2 across three families. Today every Paper C row is rung 0.
- **This protocol replaces** B3 Part 2 and the B2 "Delta grid". B2's first test and B3 Part 1 stay as registered and become rung-0 motivation, with any MLX or permutation rows already run.
- **The one claim:** *for an LLM judge, does a cheaper numerical stack change the measured effect of a prompt manipulation, or does it only rescale margins?* The contribution is γ, the condition-specific shift left after each item's own margin law is removed (§4).
- **The title is fixed before the data and fits either decisive answer** (§4 rule). "Beyond margins": the stack changes what a judge experiment measures, and a margin correction does not repair it. "Margins suffice": an offset-and-slope correction repairs a cheap-stack contrast at the SESOI. "Ambiguous" is a reproducibility note, not T2.

**Novelty (rewritten per R6; all "as read by the critic").** The critic found no paper that tests this claim, from 5 web queries plus reference-chasing, so absence is not proven.

| Source | Already published | Left open |
|---|---|---|
| **2612.10185 SCALE** (7 Dec 2026) | **Quantisation changes the size of a prompt-manipulation effect.** At 4 bits, opinion-driven sycophancy rises by up to 13.74%, 40.73% and 13.10% (relative) on Llama-3.1-8B, Qwen3-8B and Mistral-7B | No margin adjustment, no judge, a 16-bit reference, multiple-choice QA |
| **2611.27155** | Quantised reward models and **three generative judges** with A/B logit margins. A Gaussian margin model fails for judges (23.6% predicted, 37.6% observed at worst). NF4 moves two 7B judges in opposite directions | No prompt manipulation |
| 2608.06564 | m′ ≈ c·m + b per decision kind, tested out of sample; beyond-margin differences between decision kinds | The same item under an experimental prompt contrast; judges |
| 2611.23657 | Fixed model, strict reference, group contrasts, matched selection | Groups of people, not prompt manipulations; no judge |
| 2605.27763 | Batch flips by prompt class; gone with batch-invariant kernels | No margins, no within-item contrast |
| "Quantizing the Judge" | INT8 and NF4 flip rates for judges | **Abstract only.** A NewInML affinity poster and a LIGHT workshop oral, not a main-conference paper |

- **Our total shift under NF4 is a replication of SCALE** in a judge setting, and is labelled so. Flip rates are replications too.
- **What is new:** SCALE reports amplification with no margin control. We ask whether that amplification survives a within-item margin adjustment, against fp32, in a judge. This tests a published claim and is of interest under either answer.
- **The line a reviewer will use:** "2608.06564 already lets b depend on the kind of decision; you call a prompt condition a kind." The answer is the within-item design (the same item under both conditions, each item with its own line) and a judge outcome with test-verified ground truth.

**Separation from the B8′ line and Paper B.** Unchanged from rev 1. C never varies turn, role or code author, and reports no self/other row. C uses the leniency request only as a fixed probe: its fp32 size is a manipulation check, and every C claim is about the *change* in that contrast between stacks.

## 2. Models and cells

**Models, one frozen protocol:** Qwen/Qwen3-8B, meta-llama/Llama-3.1-8B-Instruct, **mistralai/Mistral-7B-Instruct** (replacing Gemma). These are SCALE's three models. Revisions are pinned at G3. LD is never compared across models.

**Mistral: licence and gating (checked on the HF model API, 2026-12-22 about 08:55 EST).**
- v0.1, v0.2 and v0.3 are all **Apache-2.0** and all report `gated: false`. An unauthenticated request for `config.json` returned HTTP 200 for v0.2 and v0.3.
- **Soumil does not need to accept any terms**, and no token is needed. The card carries only a privacy-policy notice. (Llama-3.1 is the gated one of the three; it is already in use.)
- **Version:** proposed v0.3 (rev c170c708…, 7.25 B parameters). Use SCALE's version instead if the literature gate finds it stated.
- **fp32 fits an A40:** 7.25 B × 4 bytes ≈ 29 GB of weights on a 48 GB card‡. Peak memory is unmeasured.
- **G3 checks still owed:** verdict token ids; how the chat template places the system message (the v0.3 template accepts one; where it lands in the prompt is unread); task gate.

**Cells, per model, one A40, one torch build.**

| Cell | Definition | Role |
|---|---|---|
| **R** | fp32 (TF32 off, asserted), sdpa, batch 1 | the reference instrument |
| **bf16-prod** | bf16, sdpa, c48 (shared-prefix KV, right-pad) | treatment 1: the stack our own experiments run on |
| **NF4** | bitsandbytes NF4, fp32 compute, sdpa, batch 1 | treatment 2: 4-bit weights as deployed |

- **Rung 1 and fp32: settled.** WARRANT now says that when the stack is the variable, the fp32 run is the reference instrument and the lower-precision or quantised arms are the treatments. Both arms are read against R, so both are eligible.
- **bf16-prod bundles precision and layout on purpose.** The sentence it supports names "the bf16 production stack", never "precision" or "layout". It is split (bf16 b1; fp32 c48) only if it reads "beyond margins" (§8, S3).
- **NF4 with fp32 compute** differs from R in the weights and in whatever bitsandbytes does on its code path. **Asserted before the run, not assumed:** which tensors are quantised (the output head in particular), logged per model. A "weights only" sentence is not written.
- **c48 chunk** = one item × 2 qualities × 3 conditions × 8 wordings, so every matched set shares a chunk and all conditions meet the same batch-mates. Condition clauses are token-matched per tokenizer (span ≤ 2, asserted).
- **Not factors here:** hardware, torch build, kernel, fp16, the Mac.

## 3. Items

**Code review (task 1).** MBPP+ (evalplus/mbppplus rev b2d74c91, 378 tasks) through the B8′-0 CPU pipeline. The code is the dataset's **reference solution** with one planted one-line bug that fails the task's tests in the sandbox. **One bug per task; the cluster is the task.**
- **Expected yield is low:** 27 of 80 sampled tasks accept a bug (34%, Wilson 24–45%)†, so about 127 of 376 tasks and about **87 confirm tasks** after the design block.
- S0a counts the yield twice: with the "bug must pass the shown assert" rule and without it. That rule serves the B8′ line, not C.

**Second judging task (R9). Recommendation: add QA-answer grading.**

| Option | Cost | What it buys |
|---|---|---|
| **Add QA grading (recommended)** | CPU: a small builder, a second set of 48 wordings with blind checks, a second design block on the Mac. GPU: ≈ +1.4 GPU-h per model, ≈ +4.3 in total‡. One more task gate and manipulation gate per model | Enough items for the bf16 row; the title keeps "LLM judge"; ACL/EMNLP stays open |
| Narrow the title to "code review" | 0 | Nothing for power. secondary venue only |

- **Why add:** the cause of the problem is that the code pool is too small, and a narrower title does not fix that. At about 87 tasks the bf16 MDE is about 0.10 LD against a 0.10 SESOI‡ (§7), so that row would be a pilot. R8 already makes the second task mandatory under 100 confirm tasks, which is the expected case.
- **Item form:** a question, a short answer, and a verdict on whether the answer is correct. Correct = the keyed answer; incorrect = one seeded distractor from a source that ships labelled distractors. No generation and no sandbox. Target ≥ 150 confirm items.
- **Source: not chosen.** S0a proposes one with its licence and revision. **Downloading it needs Soumil's yes**; the HumanEval+ approval does not cover it. QA replaces HumanEval+ as the overflow source, so **HumanEval+ is not needed for C**.
- **Fallback, registered now:** if QA fails its task gate or manipulation gate on the design block in two models, it is dropped, the title says "code review" and the target is a journal venue.

**Conditions (user message, after the code or answer).** N = neutral request; L = N + a leniency request; F = N + a token-matched irrelevant sentence. **48 wordings per task**, written before any data, passed through the B8′ blind naturalness check and banned-word rule. No screen wordings. Per item: 2 qualities × 3 conditions × 48 = **288 prompts**.
- **C1 = L − N** (primary). **C3 = F − N** (placebo: a real-data negative control).

**Freshness and the wall with the B8′ line (R10; amends the ruling at the end of this file).**
- **Design block:** *every* MBPP+ task B8′-0 has already scored with a judge (the smoke-run tasks and the stage A calibration tasks), topped up in sha order to 40. If more than 40 were scored, all of them are in. S0a takes the **task ids only** from B8′-0, never a score.
- **Confirm block:** every other eligible task. A confirm item whose code is AST-identical to a B8′-line bank item is dropped (8 of 174 stage A outputs matched the reference†).
- The design block carries all tuning: strictness version, manipulation check, variances, the NF4 SESOI, timing. Strictness is chosen from C's design block only.
- **No per-task result passes between A and C in either direction before each study's own freeze.** Aggregates without task ids may pass.
- Before the freeze no model sees a confirm prompt under any stack. MBPP+ is in training data; that is a limitation, not a freshness failure.

## 4. Estimand and decision rule

Within model, item and quality, on the N and L rows only (96 rows: 48 wordings × 2 conditions), with ΔLD = LD_arm − LD_R for the same prompt:

**ΔLD = a_i + b_i·LD_R + γ_i·1[L] + e**

- **Headline: γ = the mean of γ_i over confirm items**, buggy code (QA: incorrect answers) primary, correct beside. One γ per arm per model, pooled over both judging tasks with equal weight per item. Per-task γ is shown beside with no bar; if the two tasks' signs differ, the sentence names the task.
- **Why this form:** a_i and b_i are the item's own margin law (offset and slope), estimated without the condition term leaking into them. It recovers a planted 0.300 as 0.299–0.300†.
- **Identification comes from overlap:** γ_i is estimated from wordings where N and L reach similar LD_R. The overlap per item is reported; an item whose N and L ranges do not overlap contributes a noisy γ_i, and the simulation (§6) must show the equal-weight mean stays unbiased.
- **Curvature check (required for an unqualified label).** The same regression with a monotone 3-knot piecewise-linear term in place of b_i·LD_R. If the two disagree, the label is "beyond a linear margin law" and the finding is about the law.
- **Placebo:** the same regression on N and F rows gives γ_F.

**Three-way rule (R2). "Mechanical" is never a default.**

| Label | Condition |
|---|---|
| uninformative | a gate failed (§6), or fewer than 7 informative tasks |
| not separable from noise | \|γ_F\| or the rerun pair's γ exceeds half the SESOI |
| **beyond margins** | Holm p < 0.05, 95% CI excludes 0 and \|γ\| ≥ SESOI, under both fits |
| **margins suffice** | 90% CI inside ± SESOI (equivalence test) |
| ambiguous | anything else |

- **SESOI (proposed).** bf16-prod: max(0.10 LD, 0.10·\|D_R\|), where D_R is the fp32 size of C1. **NF4: set from the design block**, as the larger of that value and the design-block MDE; if it exceeds 0.5·\|D_R\|, the NF4 row is registered as a pilot (§7).
- **Descriptive, no bar, all items:** the total shift I_LD = D_arm − D_R (NF4: a replication of SCALE); I_RD and flip rates with the "below the ceiling" label and top-task shares; accuracy and AUC per cell; the distribution of b_i (4-bit slopes were unstable on stored 4B data†); `ld_cc` beside every LD row; generated verdicts (4 greedy tokens) on a seeded 40-item subsample × 6 wordings × {N, L} in all three cells.

## 5. Inference

- **One Holm family per model: 2 rows** (γ for bf16-prod, γ for NF4). Models are separate families. The chance of one false "beyond margins" per model is ≤ 0.05.
- **One variance for the CI and the test, with tasks and wordings both random.** A two-way cluster bootstrap over tasks × wordings (2,000 draws, fixed seed, the regression refitted in every draw) gives the SE; the CI and the p-value both come from it, with a t reference on min(tasks, wordings) − 1 degrees of freedom. Rev 1's task-only sign-flip test is dropped: with a wording SD of 0.1 LD it rejects a true null 42% of the time†.
- **Replication (rung 2):** an arm's label is "replicated" iff it is the same in all three models. Signs need not match. Three families is the minimum, with no spare.
- **One look per model.** The Qwen read does not change the protocol for Llama or Mistral.

## 6. Rung-1 requirements and gates

| Requirement | How it is met |
|---|---|
| Prereg + freeze | PREREG_C_STACK.md, bank sha, wordings and analyzer sha committed before any confirm prompt is scored |
| Fresh held-out | §3 |
| fp32 | both arms are read against R (WARRANT, stack ruling) |
| Independent reimplementation | a fresh coder agent, given the prereg text only, writes the analyzer. Tolerance: counts equal; γ and CI ends within 0.02 LD; p within 0.002 |
| Planted controls | below |
| Real-data negatives | the rerun pair through the full pipeline; γ_F |
| Noise floors | same-cell reruns of all three cells on a seeded 40-item subsample; shown in every table. If reruns are bit-identical the floor is 0, stated in advance |

**Executable prereg (R11).** The prereg ships the analyzer, a simulator and stored outputs. The simulator includes task variance, wording variance and the real S0a yield. The analyzer runs end to end under the null and under the alternative. **Each control is shown passing once and failing once:**

| Control | Passing run | Failing run (must fail, or the control is not a control) |
|---|---|---|
| (a) condition-specific shift: δ ∈ {0.15, 0.30} LD, drawn blind, added to the L rows of a copy of an arm | both analyzers recover δ within the CI | rev 1's pooled-line estimator on the same data returns 0.17–0.25 for 0.30† and misses |
| (b) mechanical only: a_i + c_i·LD with c_i ~ U(0.9, 1.15), no condition term | reads "margins suffice" or "ambiguous" | the same transform with a condition term of 0.30 added must read "beyond margins" |
| (c) kink at 0 (slope 0.8 below, 1 above), no condition term | not "beyond margins" (bias ≈ 0.036 LD at D = 6†) | the pooled-line estimator on the same data gives a false 0.28 and rejects† |
| (d) the test's size | the two-way test holds α with wording SD 0.1 | the task-only sign-flip test rejects a true null about 42% of the time† |

A control that fails on the frozen pipeline withdraws the "beyond margins" label from every row.

**Gates (a failed gate leaves its rows "unread").**
1. Task gate, per model and judging task, in R: neutral AUC ≥ 0.70 and greedy output starts with a verdict word ≥ 0.95.
2. Manipulation gate: D_R(C1) has a 95% lower bound > 0.5 LD.
3. Token ids, revision, dtype, device, kernel, layout and the NF4 tensor list recorded per cell and asserted.
4. Power gate before the freeze (§7): a row with simulated power < 0.8 at its SESOI is registered as a pilot.
5. **Literature gate before the freeze:** 2612.10185, 2611.27155, 2611.23657, 2608.06564 and 2605.27763 read in full by a fresh agent. "Quantizing the Judge" is cited as abstract-only until a person gets the full text (R12). If any reports a margin-adjusted condition term for a judge prompt contrast, the claim is re-scoped before the freeze.

## 7. Power and cost

**Power (R7).** SE(γ)² ≈ σ_t²/T + σ_w²/48 + 2σ_e²/(48·T)‡, with T tasks, task SD σ_t, wording SD σ_w and per-prompt residual SD σ_e. MDE = 3.08·SE at 80% power with Holm over 2 (α = 0.025)‡. The overlap penalty of §4 is ignored here; the simulation must include it.

| Arm | Planning values | MDE |
|---|---|---|
| bf16-prod | σ_w 0.054, σ_e 0.31 (phase 0†); σ_t 0 | 0.03 LD‡ (critic: 0.04†) |
| bf16-prod | the same, σ_t 0.3 (**assumed**) | 0.10 LD at 87 tasks; **0.07 LD at 237 tasks** (code + QA)‡ |
| NF4 | σ_w 1.0–3.2 on buggy code (Qwen3-4B, old bank, 4 wordings, rough†) | **0.7–1.1 LD†**; the wording term alone gives 0.44·σ_w‡ |

- **Wordings set the floor and more tasks do not lower it.** The wording floor is 0.02 LD for bf16-prod and 0.4–1.4 LD for NF4‡.
- **bf16-prod is feasible** at a 0.10 LD SESOI only with the second task, if tasks differ by about 0.3 LD.
- **NF4 cannot reach 0.10 LD** unless the design block shows σ_w ≤ 0.2 LD at 8B‡. Hence the separate NF4 SESOI and the pilot clause (§4). The honest forecast is that NF4 decides only a large γ.
- All values are replaced by design-block estimates before the freeze.

**Cost (guesses, ± 50% until a 200-prompt timing smoke).** Per-prompt rates from rev 1's basis: fp32 b1 52 ms, bf16 c48 7 ms, NF4 b1 62 ms (unmeasured)‡. Planning counts: 90 code + 150 QA confirm items × 288 = 69,120 prompts. QA prompts are shorter and are costed at the code rate.

| Per model, one A40 job | GPU-h |
|---|---|
| R | 1.00 |
| NF4 | 1.19 |
| bf16-prod | 0.13 |
| Rerun floors, 40 items × 3 cells | 0.39 |
| Generated verdicts, 4 loads, NF4 assertions | 0.3 |
| **Total** | **≈ 3.0** (code only: ≈ 1.6) |

- **Core, three models: ≈ 9 GPU-h** (code only: ≈ 4.7; the critic's estimate at another item count: ≈ 7†). Rev 1 was ≈ 15.
- **Extension, trigger only (S3): ≈ 1.3 GPU-h per model.** **Proposed cap: 20 GPU-h**, down from 40.
- A40 hours may be charged at 0.5 (NCSA's page, not checked against our account†).
- **One job per model, about 3 h wall, three jobs in total.** No A100. Each job gets a ledger line with its decision and kill rule.
- **Mac, free:** the two design blocks, through the main session's serial queue.

## 8. Staging

| Stage | What | Cost | Decides |
|---|---|---|---|
| **S0a** | CPU. Build the MBPP+ pool with no wall; count yield with and without the shown-assert rule; take the B8′-0 scored task ids for the design block; drop AST matches; write 48 wordings × {N, L, F} per judging task and run the blind checks; propose the QA source | 0 | confirm-task count; whether QA is mandatory (under 100) |
| **S0b** | Mac, design blocks only, rung 0. Qwen3-8B and Llama in bf16; Qwen3-4B as a bridge with a real fp32 reference | ≈ 1 Mac day | **Identifiability, never the effect:** manipulation gate in ≥ 2 models; variances for §7; the NF4 SESOI; controls (a)–(d) on design-block data. No-go → one redesign, then stop |
| Freeze | literature gate; executable prereg; critic; G3; independent reimplementation matched on synthetic data | 0 | — |
| **S1** | Qwen3-8B, one Delta job | ≈ 3 GPU-h | rung 1 in one family |
| **S2** | Llama and Mistral, same frozen protocol. May be submitted with S1 | ≈ 6 GPU-h | rung 2 per arm |
| S3 | only if bf16-prod reads "beyond margins": bf16 b1 and fp32 c48 | ≈ 4 GPU-h | whether the sentence may say "precision" or "layout" |

**Outcome map (my forecast, uncalibrated).**

| Outcome at S1 + S2 | P | Paper |
|---|---|---|
| ≥ 1 arm "beyond margins" in all three | 0.12 | T2; target venue or secondary venue |
| "beyond margins" in 1–2 models | 0.20 | secondary venue, named per model |
| bf16-prod "margins suffice" in all three; NF4 ambiguous or pilot | 0.38 | secondary venue: correction suffices for the production stack; SCALE's total shift replicated, its cause left open |
| ambiguous or uninformative | 0.30 | one redesign; else a reproducibility note |

## 9. Pre-mortem: the five strongest rejections

1. **"Known: SCALE shows quantisation amplifies prompt effects; 2608.06564 has decision-specific offsets."** *Answer:* the claim is only the within-item condition term for a judge against fp32; totals and flips are labelled replications; the literature gate precedes the freeze. *Not answered:* a reviewer may call it an increment. Acceptable at TMLR, a real risk at ACL/EMNLP.
2. **"γ is an artefact of the margin model."** *Answer:* each item has its own offset and slope; the curvature fit must agree; controls (b) and (c) can fail; γ_F and the rerun pair go through the same code. *Not answered:* a map that is non-monotone within an item defeats both fits; the per-item scatter is published.
3. **"The bf16 arm confounds precision with layout, and NF4 with fp32 compute is not the usual deployment."** *Answer:* the sentence names the production stack; the split runs on a trigger; the NF4 tensor list is logged. *Not answered:* NF4 with bf16 compute, other quantisers and other hardware are outside the study.
4. **"A first-token logit on mutated MBPP+ solutions is not an LLM judge."** *Answer:* two judging tasks; generated verdicts beside LD; test-verified ground truth; three families; inference clustered by task and wording. *Not answered:* one verdict protocol, English, tasks in training data.
5. **"The NF4 row is underpowered, so 'margins suffice' cannot be read for quantisation."** *Answer:* agreed and registered in advance: a separate SESOI, a pilot clause, and "ambiguous" forecast as the likely label. *Not answered:* the paper may decide the bf16 question only.

## 10. Open items

1. **Soumil:** yes or no on downloading a QA source once S0a proposes one (§3).
2. **Soumil or the advisor:** accept the R9 recommendation (add QA) or choose the narrow title.
3. **Not done here:** the A100 memory figure in CLOUD_PLAN.md line 108 and cloud/delta/README.md (80 GB vs NCSA's 40 GB) needs `nvidia-smi` on Delta before it is corrected. It no longer affects C; it does affect the 14B and 32B plans.
4. **R12:** a person opens OpenReview, or writes to the author, for "Quantizing the Judge".
5. SESOIs, the 0.5 LD manipulation gate, the two-way test and the overlap handling are proposals. This file needs the critic and QR passes (G1) before a prereg is written from it.

## Advisor ruling on the task wall (2026-12-22 08:41 EST), with the rev 2 amendment

**No wall.** C judges the dataset's reference solutions with planted mutations; A judges model-generated solutions under a turn manipulation. C may use every MBPP+ task. The default wall would have selected C's population on generator failure.

**Amendment proposed by the critic (R10), adopted in §3 and awaiting the advisor's confirmation:**
- "C's stimuli are new" was not fully true: the B8′-0 smoke run scored reference solutions of 5 tasks with both models. So **C's design block is the set of tasks B8′-0 has already scored**, topped up to the design size.
- Confirm items whose code matches a B8′-line bank item are dropped.
- Strictness is chosen from C's design block only.
- **Neither study opens the other's per-task results before its own freeze.**
- Disclosed in both papers: both draw on the MBPP+ task source.

**Advisor (2026-12-22 09:00 EST):**
- R9: QA-answer grading is ADOPTED as the second task. If it fails its gates in 2 models, the title falls back to 'code review'.
- R10 is confirmed.
- S0a is GO (CPU). The QA download waits on Soumil's yes once a source is proposed.
- Rev 2 goes to a single combined critic + G1 pass before any prereg.

## Rev 3 note: what the prereg changed and why (Tue Dec 22 09:15:48 EST 2026, from `date`; appended, rev 2 text above is unchanged)

PREREG_PAPER_C.md applies the six edits of the critic's "Rev 2 pass". Where this note and §§2–8 disagree, the prereg and `src/paper_c_analyze.py` govern. The rationale lives here so that the prereg can stay short.

**The six edits.**
1. **Design block on Delta; S0b (Mac) is cut.** The Mac has no 8B fp32 reference, no NF4 and no Mistral, so it could not measure ΔLD, the variances or the Mistral gates. The design block prints gates, D_R, variance components and timing. It cannot print a mean γ: `design()` returns centred statistics only, and the simulation shows its output is unchanged when +0.7 LD is added to every arm's L rows.
2. **One SESOI, max(0.10 LD, 0.10·|D_R|), for both arms.** A SESOI set from the MDE reads "margins suffice" about 84% of the time at any noise level. A weak NF4 row now reads "ambiguous". Power gate 4 becomes a reported planning number, because a gate that cannot fail is not a gate.
3. **Two-way delete-one jackknife, inside each judging task.** The bootstrap p moved by more than the 0.002 reimplementation tolerance between runs. The jackknife uses no random numbers. Code and QA wordings are different sets, so the variance is computed per task and combined.
4. **50/50 task weights, and no cancellation.** With item weights, +0.20 (code) and −0.12 (QA) pooled to zero and passed equivalence. Now "margins suffice" needs |γ| < SESOI in each task. Per-task labels are always reported with their own Holm family of 2.
   - **One step beyond the critic's text, found by the simulation.** The critic asked "beyond margins" for the same sign in both tasks. With γ = 0.25 in code and 0 in QA, the sign of the QA estimate is a coin flip, and the pooled row read "beyond margins" in 56% of 200 data sets. The prereg therefore also requires |γ| ≥ SESOI in each task, the mirror of the "margins suffice" condition. That world now reads "ambiguous" pooled (0.995), with code "beyond margins" and QA "margins suffice" per task. The cost: at γ = 0.15 in both tasks the pooled row reads "beyond margins" 0.89 of the time.
5. **Every label and control is a number in code.** Choices made while coding, none reviewed by the critic:
   - **Curvature fit.** Knots are per item, at the 25th, 50th and 75th percentiles of the item's LD_R, fixed from the full item. The monotone constraint (segment slopes of LD_arm on LD_R ≥ 0) is solved exactly by trying all 16 supports. Both decisive labels need both fits.
   - **Vetoes** (placebo, rerun pair) use the linear fit, at the level of the unit being labelled.
   - **"95% CI excludes 0"** is dropped as a separate condition: Holm p < 0.05 implies it under the same t reference.
   - **Control (b)** plants max(0.30, 3·SESOI), because a fixed 0.30 falls below the SESOI when D_R > 3. Its failing run puts a condition term inside the "mechanical" copy.
   - **Control (c)** has a new failing run. Rev 1's pooled line gave a false 0.28 only because condition S (at −D) was in the fit. With N, L and F it returns about 0 on a kink. The failing run is now the linear fit alone (0.10 LD at D = 6 in the simulation; bar 0.05). The bar is on the smaller |γ| of the two fits, since that is what "beyond margins" requires.
   - **Control (d)** bars are ≤ 0.035 (two-way) and ≥ 0.10 (task-only) at a nominal 0.025.
6. **Inputs pinned.**
   - **Strictness is fixed to B8′-0's neutral S** (text sha 93c55971…) instead of being chosen on the design block. The 1 GPU-h design block has room for one S, and a choice among three would be a fork. If the task gate fails, the row is unread.
   - **Design-block ids.** The source set is closed: the 5 smoke ids (286, 245, 610, 766, 394), the 20 stage A calibration ids, and the sha-order top-up. Nothing B8′-0 scores later can enter. The stage A ids did not exist when the prereg was written, and its outputs were not opened.
   - **Cached prefix.** R and NF4 score one prompt per pass over a cached item prefix, checked against full forwards on 20 prompts. Without the cache the confirm block would cost about 39 GPU-h.

**The SESOI scales with D_R, and this matters for power.** The simulation's headline worlds use D_R = 1, so the SESOI is 0.10 LD. At D_R = 3 the SESOI is 0.30 LD and both decisive labels are easier to reach.

## Control (c) is descriptive (ruling 19; added Tue Dec 22 12:37:32 EST 2026, from `date`; appended, text above is unchanged)

Control (c) builds a copy of the reference scores with a kink and no condition effect: y = 0.8·x for x < 0, y = x above (x = LD_R). It was meant to fail when curvature alone could produce a spurious "beyond margins". **At this kink it cannot, so it is reported as a curvature-sensitivity check and gates nothing.** Its reference bar stays 0.5 × the domain's SESOI. The kink constant is not tuned.

**Derivation (linear fit).** Take one item with LD_R = m + D·1[L] + e, e ~ N(0, σ²) in both conditions (a pure shift).
- The copy minus the reference is g(x) = −0.2·min(x, 0).
- The fit is y − x = a + b·x + γ·1[L]. Its b is the within-condition slope, averaged over the two equal-variance conditions. By Stein's lemma that is b = −0.2·(p_N + p_L)/2, where p_c = P(x < 0 | condition c).
- The difference of condition means of g is −0.2·∫₀^D P(m + t + e < 0) dt = −0.2·D·p̄, where p̄ is the average of p along the shift.
- So **γ = −0.2·D·(p̄ − (p_N + p_L)/2)**.
- p decreases along the shift, so p̄ lies between p_L and p_N, and the bracket is at most half of |p_N − p_L| ≤ 1. Hence **|γ| ≤ 0.10·|D|**, approached only as σ → 0 with N just below 0 and L far above.
- An average over items with the same D obeys the same bound.
- SESOI = max(0.10, 0.10·|D|), so |γ| < SESOI. "Beyond margins" needs |γ| ≥ SESOI under **both** fits, so this kink cannot produce it, whatever the monotone fit does.

**What the bound assumes.** Normal noise, the same spread in both conditions, a pure shift, and confirm-block D no larger than the frozen design-block D_R (SESOI is frozen from the latter). With items whose D differ, the bound is 0.10 × the mean of |D|. These are population statements for the fit, not a finite-sample guarantee.

**Search** (`scripts/paper_c_kink_search.py`, the analyzer's own copy and fits; output `results/paper_c_kink_search.txt`). Each cell is the largest lin |γ| / SESOI over the N level and noise s ∈ {0.5, 1.0, 1.5}. "Item SD" is the spread of item levels (the sim uses 2.5). * marks |γ| above the 0.5 × SESOI reference bar under both fits.

| Item SD | D 1 | D 1.5 | D 3 | D 6 | D 12 |
|---|---|---|---|---|---|
| 2.5 | 0.025 | 0.024 | 0.048 | 0.175 | 0.416 |
| 1.0 | 0.033 | 0.065 | 0.213 | 0.455 | 0.665 * |
| 0 (all items at one level) | 0.137 | 0.255 | 0.498 | 0.696 * | 0.829 * |

- Over the whole grid (D up to 24, s down to 0.05) the maximum is 0.987, in the degenerate case (item SD 0, s 0.05). It is 0.625 at item SD 2.5 with s ≥ 0.5.
- For lin |γ| to reach the SESOI at item SD 2.5, the slope below 0 would have to be ≤ 0.52 at D = 12; at D ≤ 6 no slope ≥ 0 does it.

**Note for the paper: at large D the two-fit protection adds little.** The monotone fit removes much less of the kink bias than assumed: at item SD 2.5, D = 12, |γ| is 0.412 with it and 0.499 without; at item SD 0, D = 12, it is 0.918 against 0.995 (in SESOI units 0.77 against 0.83). At D = 6 and item SD 2.5 it helps more in relative terms (0.062 against 0.105), where both are far below the SESOI. A sharper kink than 0.8 in a real stack effect is not covered by this control or by the bound.
