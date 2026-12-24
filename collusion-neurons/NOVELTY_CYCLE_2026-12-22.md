# Novelty cycle 1: score and rank (2026-12-22)

Step 4 of NOVELTY_BETS.md. No model run, no commit, no E4b/E7 or `results/behavior_p1audit*` file opened. Inputs: 30 ideas (g0, g1, g2), the crowding screen, and four full-text checks.

## Read this first
1. **All four full-text checks came back NARROW** (g1_8, g0_8, g1_1, g1_2). In each one the screen had missed a closer paper. None is a standalone bet now.
2. **The three bets I recommend have not had the step-3 full-text check.** The rule is "no build without the two sentences". Their sentences below are provisional. Bet 1 is CPU-only on scores already read, so it can start now; bets 2 and 3 should get the Opus full-text read before any Mac time.
3. Because the screen missed papers in 4 of 4 checks, every unchecked P(novel) below is already marked down from what the screen alone suggests.

## Scoring
Score = importance (1–5) × P(signs of life) × P(novel) × edge (0–1) × highest reachable rung (1–4). All factors are my judgement, not computed. Duplicates are merged.

| Rank | Idea | Imp | P(sol) | P(nov) | Edge | Rung | Score | Disposition |
|---|---|---|---|---|---|---|---|---|
| 1 | g0_1 own-turn as a gain (shrinkage) law | 3 | 0.55 | 0.65 | 0.9 | 2 | 1.93 | **BET 1 (safe end)** |
| 2 | g1_6 (+g0_4) patching and steering stability across precision | 4 | 0.30 | 0.80 | 0.9 | 2 | 1.73 | **BET 2 (long shot)** |
| 2 | g2_6 four-role tool-use verdict | 4 | 0.45 | 0.60 | 0.8 | 2 | 1.73 | Hand to core: tool-result and system arms for E4c |
| 4 | g0_2 criterion direction, d′ preserved | 4 | 0.45 | 0.45 | 0.7 | 3 | 1.70 | **BET 3 (long shot)** |
| 5 | g2_1 layout as a worst-case attack | 3.5 | 0.40 | 0.60 | 0.8 | 2 | 1.34 | Reserve; wait for E4c |
| 6 | g1_8 narrowed: template error × bias interaction | 3 | 0.30 | 0.80 | 0.9 | 2 | 1.30 | Reserve; one table in B7. Has both sentences |
| 7 | g2_4 canonical re-serialisation defence | 2 | 0.50 | 0.60 | 0.7 | 3 | 1.26 | Hold: the canonical form is nearly the merged arm by construction |
| 8 | g0_5 + g1_4 plea vs own-turn geometry | 3 | 0.40 | 0.65 | 0.8 | 2 | 1.25 | Next cycle; CPU-only on E4 states |
| 9 | g0_4 layerwise signed precision error | 3 | 0.35 | 0.70 | 0.8 | 2 | 1.18 | Folded into Bet 2 as its first stage |
| 9 | g0_6 shared-blind-spot selection | 3.5 | 0.40 | 0.60 | 0.7 | 2 | 1.18 | Next cycle; Llama has only 43 failing tasks |
| 11 | g2_7 own-turn lift by distance | 3 | 0.40 | 0.65 | 0.7 | 2 | 1.09 | Later, after E4c |
| 11 | g2_10 precision noise by context length | 3 | 0.35 | 0.65 | 0.8 | 2 | 1.09 | Later; fp32 at 16k tokens may not fit |
| 13 | g0_8 narrowed: boundary-token factorial | 2.5 | 0.30 | 0.85 | 0.8 | 2 | 1.02 | Fold into E4c as arms |
| 14 | g1_7 + g2_9 own verdict history | 3.5 | 0.40 | 0.50 | 0.7 | 2 | 0.98 | Hold; AMEL (2605.22714) is close |
| 15 | g0_7 + g1_3 read-out multiverse | 3 | 0.40 | 0.50 | 0.8 | 2 | 0.96 | Do as a robustness line in B8′, not a bet |
| 15 | g0_3 boundary-count dose-response | 2.5 | 0.40 | 0.60 | 0.8 | 2 | 0.96 | Fold into E4c |
| 15 | g1_10 + g2_2 threshold transfer across precision or stack | 4 | 0.30 | 0.50 | 0.8 | 2 | 0.96 | Cheap CPU version (g2_2) next cycle; read 2607.12792 first |
| 18 | g1_1 narrowed: eot vs header tokens | 2.5 | 0.25 | 0.80 | 0.8 | 2 | 0.80 | Fold into E4c; premise has the wrong sign in our data |
| 19 | g0_10 acknowledgement semantics | 2.5 | 0.40 | 0.55 | 0.7 | 2 | 0.77 | Fold into the B8′ line beside the E4b filler arm |
| 20 | g1_9 item information at the audit threshold | 3 | 0.60 | 0.30 | 0.7 | 2 | 0.76 | Cut (2608.05086) |
| 21 | g1_5 strictness as a calibratable offset | 3 | 0.50 | 0.35 | 0.7 | 2 | 0.74 | Cut as a bet; its d′/c table joins Bet 3 |
| 22 | g2_5 selective plea at a fixed budget | 3 | 0.60 | 0.30 | 0.6 | 2 | 0.65 | Cut (attack selection, MonitoringBench) |
| 23 | g0_9 polarity and label acquiescence | 2.5 | 0.60 | 0.30 | 0.6 | 2 | 0.54 | Cut |
| 24 | g1_2 narrowed: "Wait," prefill | 2.5 | 0.20 | 0.88 | 0.6 | 2 | 0.53 | Gated on E4c; effect near the noise floor |
| 25 | g2_3 per-wording c vs d′ | 2.5 | 0.60 | 0.25 | 0.6 | 2 | 0.45 | Cut (2606.15610, 2610.32986) |
| 26 | g2_8 strict/lenient chain order | 2 | 0.35 | 0.40 | 0.5 | 2 | 0.28 | Cut |

## Recommended barbell: one safe bet, two long shots

### Bet 1 (safe, CPU only, can start now): g0_1, the gain law
- **Question:** does own-turn placement multiply verdict log-odds toward a model-specific set point by one factor k < 1, so that each item's shift is predicted from its baseline LD?
- **Test:** on E4 (Qwen) and E6 (both models) per-item LDs, regress own − user on baseline LD with disjoint wording halves; compare gain against constant offset on held-out tasks.
- **Signal / kill:** slope < 0 with CI excluding 0 in both models, and a crossing point between the correct and bugged means. Kill if the offset model fits as well.
- **Control that decides it:** the plea arm. The plea also lifts bugged more than correct (+6.74 vs +3.61), so a negative slope alone could be compression. Only the own-turn arm should cross zero.
- **Caveats:** E4 and E6 contrasts are own − user, so layout is confounded; E6's Qwen contrasts carry the ~1 LD batch-shape caveat. A positive result is a rung-0 description until re-scored in shared-shape batches.
- **Open slice (provisional, UNVERIFIED):** papers report mean shifts or a criterion move (2608.16003: criterion in 15/15, d′ in 0/15); none found fits gain against offset per item with correct code tested as carefully as bugged.
- **Why us:** paired correct and bugged items, 20 wordings and LD read-outs already exist.

### Bet 2 (long shot, about 2 h Mac): g1_6 with g0_4 as its first stage
- **Question:** do per-layer patching shares for the own-turn effect change between bf16 and fp32, and does the bf16 − fp32 residual difference project with a sign onto the verdict direction?
- **Test:** Qwen3-8B, 40 own/user pairs spanning |LD| < 2 to > 8. First cache states in both precisions (g0_4); then patch the whole residual at 5 blocks.
- **Signal / kill:** rank correlation of layer shares < 0.9, or a top-layer change concentrated at low |LD|. Kill if shares agree within 0.02; that null becomes a robustness appendix for Paper C.
- **Before running:** confirm Qwen3-8B in fp32 fits in Mac memory without swap (stall on 2026-12-20). If not, stop after the bf16 cache; do not move it to Delta without a ledger entry.
- **Open slice (provisional, UNVERIFIED):** precision work covers outputs and probes (2609.31796, 2609.26621, 2506.09501); no paper found tests whether patching or steering conclusions survive a precision change.
- **Why us:** we have the opposite-sign bf16 flip on two stacks and a patching pipeline with fp32 references.

### Bet 3 (long shot, about 2 h Mac): g0_2, a criterion direction
- **Question:** is there a residual direction that moves a code judge's approve threshold while leaving bug discrimination (AUC, d′) unchanged?
- **Test:** Qwen3-8B. Direction = strictest minus most lenient wording on 60 train tasks; steer at 0.5× to 3× natural norm on 100 held-out tasks, with 10 random same-norm directions.
- **Signal / kill:** monotone LD shift larger than every random draw, with AUC change inside the noise floor. Kill if AUC moves as much, or the effect ranks inside the random draws.
- **Side benefit for the core:** it is the positive control E1 lacked, and it tests more than natural norm.
- **Open slice (provisional, UNVERIFIED):** 2606.15610 separates criterion from resolution by prompting; VerifySteer steers verifier strictness. Neither found reports d′ preservation with random-direction controls on a code judge. This is the bet most likely to be narrowed by the full-text read.
- **Why us:** two models at opposite strictness on the same code (0.63 vs 0.93), plus the steering pipeline.

**Order:** Bet 1 now. Opus full-text reads for Bets 2 and 3 in parallel. Then one 2-h Mac slot each, behind the core queue. All LD contrasts in shared-shape batches.

**Full-text reading list for step 3**
- Bet 1: 2608.16003, 2603.14893, 2601.22548, 2609.18204, and the EMNLP "self-preference as measurement artifact" paper.
- Bet 2: 2609.31796, 2609.26621, 2611.23657, 2605.30218, 2506.09501.
- Bet 3: 2606.15610, VerifySteer, 2610.32986, 2607.11871, 2602.01716.

## Handed to the core (not novelty time)
- E4c arms: tool-result and system role (g2_6); eot-only, header-only and fake-template boundary (g1_1, g0_8); boundary count (g0_3).
- B8′ line robustness: three read-outs on the own-turn effect (g0_7, g1_3). Qwen3-8B led with a verdict token on only 0.506 to 1.000 of pairs in 2610.00054.
- B7 methods paper: template error × manipulation table (g1_8 narrowed).

## Which sources produced survivors
| Source | Ideas | Bets | To core | Cut or held | Next week |
|---|---|---|---|---|---|
| Own surprises (g0 1–5) | 5 | 2 (g0_1, g0_2), plus g0_4 inside Bet 2 | 1 (g0_3) | 1 held | Raise |
| Intersections (g1 6–10) | 5 | 1 (g1_6) | 1 (g1_8) | 3 | Raise |
| Setting transfers (g2 6–10) | 5 | 0 | 1 (g2_6) | 4 | Keep |
| Confound audits (g0 6–10) | 5 | 0 | 3 (g0_7, g0_8, g0_10) | 2 | Keep; they feed the B8′ line controls, not bets |
| Consequence reframes (g2 1–5) | 5 | 0 | 0 | 5 (2 reserve) | Lower |
| Rung-ups from recent papers (g1 1–5) | 5 | 0 | 1 (g1_1) | 4 | Lower; both that were checked had a pre-empted or wrong-sign premise |

## Process fixes for cycle 2
- Score before the full-text check, so the reads go to the top-ranked ideas. This cycle they went to four ideas that all narrowed.
- The screen needs at least two queries per idea, and must search our own lit files first: it missed 2603.04582 for g0_8, which lit_E_RESULTS.md already lists.
- Check each idea's premise against HIGHLIGHTS.md before screening. g1_1 assumed a sign our data contradict.

## Step-3 checks for Bets 2–3
Opus check, 2026-12-22. No model run, no commit, no E7 output opened. Probabilities are my judgement, not computed.

**Verdicts**
| Bet | Verdict | P(already done) | Revised score | What to do |
|---|---|---|---|---|
| 2, precision vs patching and steering | **NARROW, and demote** | ≈ 0.85 for the broad claim (low precision, including quantisation); ≈ 0.10 for the exact slice below | 3 × 0.15 × 0.80 × 0.9 × 2 = **0.65** (was 1.73) | Run as a robustness row for E7 and Paper C, not as a bet |
| 3, criterion direction | **KILL as a bet** | ≈ 0.95 for the general claim; ≈ 0.45 for the code-judge version | 3 × 0.50 × 0.20 × 0.6 × 2 = **0.36** (was 1.70) | Keep only as the positive control that E1 lacked |

Neither long shot survives as a bet, so the barbell needs a new long shot.

**How it was read.** About 20 web searches with varied phrasings. "Main text" below means every section before the references. Appendices were read only where stated. Search recall is limited, so "not found" is not "does not exist".

### Bet 2: what the papers show
| Paper | Read | What it already covers | What it leaves |
|---|---|---|---|
| 2604.19884, Two Failure Modes of Quantization | Main text | Zero-ablation maps in FP16, 4-bit and 2-bit Llama-3.1-8B: the 4-bit map "closely mirrors" FP16, the 2-bit map does not. Also patches FP16 states into quantised models | Weights change, not only the arithmetic. Map agreement is visual: no noise null in the main text |
| 2609.06473, Steering Under Compression | All | Steering at FP16, INT8 and NF4 on four 7–9B models. Vector cosine to FP16 is 0.989–0.998 (INT8) and 0.945–0.990 (NF4). The INT8 cost contrast is −0.010, 90% CI [−0.026, +0.007] | No fp32, no patching. Its reference is itself 16-bit |
| 2609.30275, Cosine Similarity Is Not Evidence | All | The noise-floor argument: judge a cross-precision cosine against a split-half null inside each model. INT4 rotated (0.9647 against 0.9803); no movement detected at INT8 | Its steering-transfer run (45,000 completions) has its rates withheld. **Likely the next to publish** |
| 2610.17093, SFT signature | Main text, plus the appendix passages on GPU and dtype | **An interpretability reading changed with the GPU.** DPO band counts went from 0/4, 2/4, 4/4 to 3/4, 1/4, 3/4 once graphs were rebuilt on one architecture, and the dose claim was withdrawn. The authors say bf16 paths are "presumably" the cause | Co-activation graphs, not patching. No fp32 arm |
| 2609.31796, Same Probe, Different Numbers | All | Qwen3-8B and Llama-3.1-8B, fp32, bf16 and fp16. At the prompt, 0.076% of probe verdicts change. For Qwen3-8B, a bf16 batch-size change moves states by 1.0e-2, against 0.85e-2 for fp32 → bf16 (the latter also changes GPU) | Probes only; no intervention |

Also seen: 2610.40055 (main text): steering maps fitted in bf16 transfer to NF4, adding at most 14% of the toxicity that the difference-of-means baseline leaves. 2604.15409 (all): uses patching to locate FP16 cache divergence, but does not test whether a patching conclusion survives.

- **Open slice:** with weights held identical, no paper found tests whether activation-patching restoration shares, or a steering effect, change between bf16 and fp32 arithmetic by more than they change between two bf16 batch shapes.
- **Why us:** we have a patching pipeline on Qwen3-8B verdicts, and we have measured a batch-shape effect of up to 1.18 LD on that model, so we can supply the null these papers lack.
- **Why demote:** every nearby result predicts a null (4-bit maps look like FP16 maps; INT8 vectors barely move), and a null is an appendix.

**Design faults in the Bet 2 card**
1. **Qwen3-8B in fp32 does not fit.** The checkpoint is 16,381,470,720 bytes in bf16, so fp32 needs 32.76 GB (30.5 GiB) for weights alone. MPS's recommended maximum on this Mac is 28.1 GiB (read today) of 36 GiB total. PREREG_B3_PRECISION.md already says it does not fit. CPU would leave about 5.5 GiB for everything else.
   - **Fix:** keep weights in bf16 and upcast each layer to fp32 when used ("LayerCast", 2506.09501). The checkpoint is bf16, so the upcast loses nothing. Weights stay near 15.3 GiB. **UNVERIFIED on MPS:** speed, peak memory and equality with true fp32.
2. **"Patch the whole residual" is trivial.** Swapping every position at one block restores 100% at every layer by construction. Use E7's sites (role tag, code, later tokens) at blocks ≤ 22.
3. **No batch-shape null.** On Qwen3-8B, batch shape moves bf16 states about as much as precision does. Without a second bf16 shape, a difference cannot be credited to precision.
4. **The rank test is too coarse.** With 5 blocks, one swap of neighbours gives a rank correlation of exactly 0.9, so near-ties decide the outcome.
5. **"Agree within 0.02" is an equivalence claim** and needs a margin fixed in advance and a CI. 40 pairs may not support 0.02 (power not computed).
6. **Low-|LD| concentration is not a finding.** Shares divide by a small gap there, and margin concentration is already published. Use a ratio of means.
7. **Own − user mixes role with layout.** This is acceptable for a numerics test, but it says nothing about role.

**Revised 2-h test (only if E7 finds a site)**
- **0–15 min, gate:** on Qwen3-4B, which fits in true fp32, LayerCast must match fp32 LD within 0.01. Then load 8B with LayerCast; stop if swap grows or one forward takes more than 4× bf16.
- **15–110 min:** Qwen3-8B, 24 bugged tasks × 1 wording, own → user patches at blocks 10, 16 and 22 × role tag and later tokens. Four runs: bf16 shape A, a repeat of A, bf16 shape B, LayerCast shape A. Add one steering row: one fixed verdict direction at block 22, two doses. Cut to 16 tasks if slow.
- **Statistic:** |share(fp32) − share(bf16 A)| minus |share(bf16 B) − share(bf16 A)|, task bootstrap, corrected over the 6 cells.
- **Signal:** CI above 0 in any cell, or a cell crosses E7's 50% line under fp32 but not under shape B. **Kill:** neither happens; report the bound as one appendix row.

### Bet 3: what the papers show
| Paper | Read | What it already covers | What it leaves |
|---|---|---|---|
| **2610.15415, Sensitivity or Criterion?** | Main text and Appendix D | **The bet's core claim, on Qwen3-8B among others.** Steering moves c (Qwen3-8B on When2Call: −0.18 → −0.32), at least three times the largest of 3 same-norm controls. Distilling from the steered copy moves c with AUC equivalent to unchanged within ±0.02. Margin-matched random directions do not reproduce it | Act/don't-act decisions, not judging. For When2Call steering, strength is **chosen** to keep d′ within 25%, so preservation there is partly built in. The AUC test covers the distilled models, not live steering |
| **2612.27167, Object-side RepE** (v2, 21 Dec 2026) | Main text, Appendices A, B (part) and J | **Steers a code reviewer's APPROVE − REJECT margin.** Qwen 3.5 27B, 120 patches, baseline AUC 0.87. "Competent" author: false approvals 21.7% → 38.3%, false rejections 33.3% → 13.3%; 3 random directions do nothing | Reports no d′, c or steered AUC. From its error rates I get d′ 1.21 → 1.41 and c +0.18 → −0.41 (my arithmetic, no CI) |
| 2605.20745, VerifySteer | All | Strict and lenient vectors on Qwen3-8B; the effect peaks near layer 22. Uniform steering trades error detection against certification | Maths steps. No d′ or AUC under steering, no random-direction control reported |
| 2607.11871, Inside the Unfair Judge | Main text, parts of the control appendix | Two-way steering of judge scores; random directions (5 draws) give shifts about ten times smaller; a rank-preservation floor is imposed | Bias cues, not strictness. Rank with baseline is not discrimination |
| 2610.37868, Human-Residual Steering | Main text, part of the appendix | Learned low-rank edits recalibrate frozen judges to human rating distributions | Trained and input-dependent. Agreement also rises, so it is not a pure criterion shift |

Also seen: 2610.11986 (**abstract only**; the full text could not be fetched) reports a steering-induced criterion shift in a vision-language model with random controls. 2602.03422 (passages only) notes that steering can shift a Yes/No threshold without necessarily hurting ranking.

- **Open slice:** no paper found reports AUC under live steering of a code judge, at doses not selected for stable d′, against margin-matched random directions and a plain logit bias.
- **Why us:** we have paired correct and bugged code, LD read-outs and a steering pipeline; but this is a transfer of 2610.15415 to a new task, not a new question.
- **Why kill:** 2610.15415 finds that a scalar bias on the answer token does as well as steering on 19 of 20 pairs, and that most of the distilled shift on its Yes/No set flips when the question is reversed. The likely result here is "the direction is an APPROVE bias", which is already known in kind.

**Design faults in the Bet 3 card**
1. **Unchanged AUC is the default, not evidence.** Adding a constant to every LD leaves AUC exactly unchanged. A logit-bias baseline is required.
2. **Same-norm random directions are too weak.** In 2610.15415 they moved Qwen3-8B's margin 15.8× less than the real direction. Scale them to match the margin shift.
3. **10 random draws cannot reach p < 0.05;** the floor is 1/11. Use at least 19.
4. **Binary d′ is unreliable for Qwen here.** E2 found 1 of 163 tasks near the boundary. Use LD AUC. Single-point d′ can also move by itself: +0.720 in 2610.15415 while AUC moved −0.0117.
5. **Strictest − most lenient wording encodes request polarity** (REVIEW_DIRECTIONS.md, item 1), and one pair of wordings breaks our ≥ 20-wordings rule.

**Replacement: a positive control for E1 and E8, about 1–1.5 h (time UNVERIFIED), not a bet**
- **Fit:** Qwen3-8B bf16, block 22, 60 train tasks, 10 strict and 10 lenient wordings.
- **Test:** 100 held-out tasks × correct and bugged, wordings rotated over a held-out set. 24 rows per shared-shape batch: baseline, ± two doses, 19 margin-matched random directions. Add a reversed question ("should this be rejected?") on 50 tasks at the top dose. The logit-bias baseline is computed offline.
- **Pass:** the LD shift changes sign with the dose and exceeds all 19 random directions at the same norm. That shows the pipeline can move verdicts, so E1's null becomes readable.
- **Label:** if the shift flips under the reversed question, call it an APPROVE-word bias, not a criterion.

### For the core
- **2612.27167 should be cited in the B8′ line** and checked against its claims. It shows that a code reviewer's impression of the *author* shifts APPROVE − REJECT, including before any written review. Our own-turn effect must be separated from an author-impression effect.
- **2610.17093 and 2609.31796 support Paper C's batch-shape rule.** 2609.30275 gives the matching argument for reporting a noise floor.

### Not verified
- Not read: 2504.04215 (refusal direction under 8-bit), cited by three of the papers above.
- On the step-3 reading list but not read in this check: 2609.26621, 2611.23657, 2605.30218 (Bet 2); 2606.15610, 2610.32986, 2602.01716 (Bet 3). For 2506.09501 I read only the LayerCast passages.
- All of these are arXiv papers; I did not check peer-review status.
