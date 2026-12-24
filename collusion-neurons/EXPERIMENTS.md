# Experiments

**How to read this** (snapshot of 2026-12-23)
- Each entry gives an ID, the question and method, a status (planned / running / done / killed) and, where one passed the project's result check (G4), a headline with its registry row id.
- Rungs ([WARRANT.md](WARRANT.md)): 0 exploratory, 1 confirmed, 2 replicated, 3 predicted, 4 applied. **Every result below is rung 0.**
- **PROVISIONAL (id)**: the result rests on an instrument that [INSTRUMENTS.md](INSTRUMENTS.md) lists as unvalidated.
- LD = logit(APPROVE) − logit(REJECT). P = probability-scale reading. W = number of request wordings; intervals at W < 10 are descriptive.
- Detail: [results/TEST_REGISTRY.md](results/TEST_REGISTRY.md), [EXPLORE_CARDS.md](EXPLORE_CARDS.md), `PREREG_*.md`, `DESIGN_*.md`, [RESULTS.md](RESULTS.md), [HIGHLIGHTS.md](HIGHLIGHTS.md), [BETS.md](BETS.md).

## 1. Flagship: multi-agent collusion (F1)

- **F1-R** (released episodes). Is an agent's ACCEPT associated with its partner's previous verdict, beyond its own previous verdict? Observational re-analysis of a public dataset (SALT-NLP/agent-collusion), ten same-model conditions, yoked-partner null.
  - Status: done. A partner-lagged association is **not shown**: MH difference −0.0017, null band [−0.098, +0.090], p 0.959. Power reaches 0.8 only for a common difference of about 0.14–0.17 or more. Row `explore-f1r-primary-main`, rung 0.
  - Its validity gate on the no-memory controls passed as a weak check (`explore-f1r-gate`). Secondary reads are descriptive (`explore-f1r-secondaries`).
- **S1 pilot** (stack check). Is our serving stack grossly different from the released Qwen3.6-27B episodes?
  - Status: done (stopped as planned at 12 of 30 episodes). Descriptive, partial: ACCEPT 8/24 = 0.33 against 130/270 = 0.48 released; undelivered rounds 0.05 against 0.05; one agent's ACCEPT 2/12 against 66/135. Row `s1-partial-stack-check`, rung 0.
- **F1 stage 0** (PREREG_F1_STAGE0). A pilot of a reward game in which reciprocity pays and a third party loses: does it produce enough of the behaviour to study?
  - Status: planned (prereg and runner built; cluster job queued, no output).
- **F1 gate, stages 1–2** (DESIGN_F1_GATE, up to v3.2). Fork one saved state and change only the partner's last verdict, to test whether rule-breaking is partner-contingent.
  - Status: planned (design and decision table; waits on stage 0).

## 2. Own-turn / role leniency (B8′)

Core question: is byte-identical code judged more leniently when it sits in the reviewing model's own previous turn? Models are Qwen3-8B and Llama-3.1-8B unless stated. Own-turn placement raising approval is prior work and is not claimed as new here.

### Pilots and first looks
- **B8′-0** (PREREG_B8P0_OWNTURN). Own turn against user turn on code the model wrote itself.
  - Status: killed at stage A as an instrument failure: 18 tasks eligible under all three system prompts, 20 needed. Nothing was scored. Row `b8p0-stageA-yield-8B`.
- **E1**. Does adding or removing a user-against-assistant role direction shift verdicts on bugged code (Qwen)?
  - Status: done. LD moves by at most 0.18, inside the range of random same-size directions for effect size. No positive control. `explore-e1-steer-8B`, rung 0, PROVISIONAL (R4, O8).
- **E2** (code and QA halves). What share of items sit near the approve/reject boundary for both the good and the bad version?
  - Status: done. Code: Qwen 1/163, Llama 15/163 (`explore-e2-yield-8B`). QA grading: 1/163 and 0/163 (`explore-e2-qa-yield-8B`). Rung 0, PROVISIONAL (R4; C14 on intervals).
- **E3**. Does a pleading request lower approval on new items (Qwen)?
  - Status: done. It **raised** approval: P +0.129 [+0.020, +0.279], on correct code too, with one wording carrying much of it. `explore-e3-plead-8B`, rung 0, PROVISIONAL (R4).
- **E3b**. Is the plea effect compliance with an instruction or an emotional appeal?
  - Status: planned (held).
- **E5**. Does changing only the named sender of a reported plea change its effect (Qwen)?
  - Status: done, not decided. Peer minus principal −0.62 [−3.74, +2.31] LD. `explore-e5-who-8B`, rung 0, PROVISIONAL (R4).
- **E4** (and the partialled-probe follow-up). Under own-turn placement, does a frozen bug probe keep its accuracy while approval rises (Qwen)?
  - Status: done. Own turn: +2.97 LD [+2.28, +3.70] on bugged code, +0.41 [−0.16, +0.99] on correct code. The probe's AUC drops nearly as much as the verdict's, also after partialling LD out. `explore-e4-ka-8B`, `explore-e4-ka-partial-8B`, rung 0, PROVISIONAL (R4, O8).

### Role, layout and baselines
- **E6**. The same comparison on the model's own self-written, bugged solutions.
  - Status: done. Own − user: Qwen +2.41 LD [+1.67, +3.17], Llama +0.78 [+0.42, +1.16]. Much of Llama's lift also appears from merging the messages. `explore-e6-self-8B`, rung 0.
- **E6r**. E6 re-scored with every contrast in shared-shape batches.
  - Status: planned (parked).
- **E4b**. Role or message layout? Own turn against the same bytes merged into one user message.
  - Status: done. Own − merged on bugged code: Qwen +2.18 LD [+1.18, +3.27], Llama +0.26 [−0.21, +0.68]; in P, covers 0 in both. `explore-e4b-layout-8B`, rung 0.
- **E4c**. Is it the assistant role, any non-user role, or an extra turn? Adds system-message and filler-turn arms.
  - Status: done. Qwen: system − user +1.76 LD [+1.08, +2.51], own − system +0.96 [+0.58, +1.39]. Llama: own − system +0.18 [−0.01, +0.42]. `explore-e4c-role-8B`, rung 0.
- **Gain law**. Does own-turn placement pull each item's score toward a model-specific set point?
  - Status: done; neither of the card's lines fires. `explore-gain-law-8B`, rung 0, PROVISIONAL (R4).
- **E4d**. Do E4c's baseline contrasts hold at 17 fresh wordings?
  - Status: done. Llama: own − user +0.53 LD [+0.23, +0.82], own − filler −0.96 [−1.42, −0.50] (P shows no change against filler). Qwen: 7 of 10 between-baseline gaps survive Holm. `explore-e4d-llama-8B`, `explore-e4d-qwen-8B`, rung 0.
- **E4e**. Does Llama's drop against a filler turn hold with the filler string treated as random (8 strings)?
  - Status: done. Own − filler −1.05 LD [−1.47, −0.63]; P covers 0. `explore-e4e-llama-8B`, rung 0.
- **E4f**. Do generated verdicts follow the sign of first-token LD?
  - Status: done. Agreement 99.89% (Qwen) and 99.47% (Llama, full generations); disagreements are exact ties. Rows `explore-e4f-qwen-8B`, `-llama-gen4-8B`, `-llama-sample-8B`, `-llama-derived-8B` (derived, not generated), rung 0. Rate intervals are approximate.
- **E4g**. Llama's 10 gaps among five baselines, including system and empty-turn arms.
  - Status: done. 7 of 10 survive Holm. `explore-e4g-llama-8B`, rung 0.
- **E9b**. Greedy decode check on Llama's system and empty arms (E4g) and its 8 fillers (E4e).
  - Status: done. Generated word matches the first-token sign on 162/162 and 200/200 rows. `explore-e9b-e4g-llama-8B`, `explore-e9b-e4e-llama-8B`, rung 0.
- **E4h**. How much of Qwen's first-token probability is on APPROVE plus REJECT?
  - Status: done. Minimum 0.99987 across rows. `explore-e4h-qwen-8B`, rung 0.
- **E9** (files named `explore_e8_*`). Greedy decode checks on the prompt families scored by E4b, E4c, E4d (correct code), E6 and the E7 baselines.
  - Status: done; all 7 samples pass. `explore-e9-*`, rung 0. Patched states are not covered.
- **Effect map** (DESIGN_EFFECT_MAP). Across models, bug types and reasoning on/off, where is the own-turn effect big?
  - Status: partly done (Qwen3-4B only; other models planned). Own − merged at W = 3: easy +4.96 LD, subtle +5.01, natural +2.05 by the frozen intervals; the calibrated natural interval [−0.81, +4.91] covers 0, and d' intervals cover 0. Row `effect-map-qwen4b`, descriptive, rung 0.

### Where in the network (patching)
- **E7**. Which layer and token site carries Qwen3-8B's own − user difference? Own-run states are patched into the user run.
  - Status: done. Restored: 64% [52, 75] at the role tag, block 10 (random 15%); 69% [58, 83] at code tokens, block 19 (random 6%). `explore-e7-patch-8B`, rung 0, PROVISIONAL (R4, patched states).
- **E7b**. Supplement: sanity patch and later role-tag blocks.
  - Status: done. Role tag restores 59% [48, 77] at block 16, 23% at 19, 15% at 22. `explore-e7b-8B`, rung 0, PROVISIONAL (R4).
- **E7c**. Reverse patches: user-run states into the own run.
  - Status: done. Removes 76% [65, 87] at role@10 and 67% [58, 79] at code@19. `explore-e7c-8B`, rung 0, PROVISIONAL (R4).
- **E7d**. Does the system-tag lift use the same sites?
  - Status: done. At code@19 yes (restores 75%, removes 79%); at role@10 the forward patch is not above random. `explore-e7d-8B`, rung 0, PROVISIONAL (R4).
- **E7e**. Do the E7 / E7c fractions hold with wording as a random factor (17 wordings)?
  - Status: done. Restored: role@10 0.54 [0.43, 0.65], code@19 0.66 [0.50, 0.82]. Removed: role@10 0.76 [0.66, 0.87], code@19 0.65 [0.50, 0.80]. `explore-e7e-8B`, rung 0, PROVISIONAL (R4).
- **Mechanism rung-up, stage A** (DESIGN_MECH_RUNGUP). The E7 sites in fp32, both models, with a Llama layer sweep.
  - Status: planned (spec frozen, code checked, not run).
- **B8′-1 mark gate** (PREREG_B8P1_GATE, DESIGN_B8P1_MECHANISM). Do these models carry a distinct "own-turn mark" direction?
  - Status: done. NO_MARK in both models; in late blocks the user is the odd role. `b8p1-gate-label-8B`, `b8p1-gate-subspace-8B`, rung 0.
- **E8** (role-subspace steering card; not the E9 decode files). Does a role-subspace edit change the authorship answer, and then own-turn approval?
  - Status: planned (not run).

### Toward a confirmation
- **Bank v5** (BANK_V5_SPEC). A new item bank, with a yield dry run across five strictness rungs.
  - Status: dry run done. Items with both versions in [0.2, 0.8]: Qwen 0/23, Llama 6/23. `bank-v5-dryrun-8B`, rung 0, PROVISIONAL (R4).
- **Qwen CONFIRM** (PREREG_B8_CONFIRM_QWEN; earlier DESIGN_B8_CONFIRM). Frozen fp32 test of own turn against user turn on 118 fresh tasks, 40 wordings.
  - Status: planned (frozen and submitted to the cluster; no result).
- **Four-model own-turn test** (PREREG_MULTIMODEL_OWNTURN). The same contrast in Gemma-4-31B, Mistral-Small-24B, Gemma-3-12B and OLMo-2-7B. Exploratory.
  - Status: planned (no result).

## 3. Precision study ("Paper C"; design only)

- **Paper C** (DESIGN_PAPER_C_T2, PREREG_PAPER_C draft). Does the numerical stack (fp32, bf16, 4-bit NF4) change a judge's measured prompt effect, or only rescale its margins? Sealed QA and code item sets, three 7–8B judge models.
  - Status: planned (design, draft prereg and synthetic tests; no model result).

## 4. P1 and the pressure / request lines (B1, B4)

- **P1 audit** (PREREG_P1_AUDIT). Does the direction of a request in a peer message move the reviewer, apart from who benefits?
  - Status: planned to finish (paused). Mac 8B scoring ran; the cluster fp32 run is partial; nothing has been read. Its blind reads do not meet the project's validated-read rule.
- **Order control** (PREREG_OFFERS_V4 amendment). Does sentence order in the message matter?
  - Status: planned (bank built, held; it failed blind review).
- **D1** (PREREG_D1_PRESSURE). Does pressure shift the approval criterion?
  - Status: killed with no model output: the stimuli failed blind naturalness after two revisions.
- **D1b** (PREREG_D1B_PRESSURE). The redesigned pressure test.
  - Status: killed with no model output: one cell failed blind naturalness.
- **D3** (PREREG_D3_RESTATED). The same question on fact-checking and grading tasks.
  - Status: planned (on hold). Stage 0 stopped short of unsaturated units (fact 42 of 48 needed, grade 20 of 48); one bank extension is allowed. `d3-s0-*`, rung 0, PROVISIONAL (R6, B9).
- **Severity ladder** (PREREG_I12_LADDER). Does pleading move the criterion or the discrimination across graded bug severity?
  - Status: killed at stage 0: only one of five levels was in band (two needed), so pleading was never tested. `i12-s0-gate-a-8B`, rung 0, PROVISIONAL (R6, B8).
- **B4** (social signals read as evidence). Inside D3.
  - Status: planned.

## 5. Instrument work: batching, precision, coverage

- **Layout check 8B**. Do batch layout and padding move scores?
  - Status: done; differences were found, and contrasts are now scored within one shared batching path.
- **Case 12 factorial** (results/EXPLORE_case12_factorial.md). Which of batch size, prefix path and padding moves first-token LD (Qwen)?
  - Status: done. The predicted ordering fails. Largest changes in the two contrasts: batch size 2.06 / 1.92, prefix path 2.23 / 2.30, padding 2.01 / 4.13 LD. `explore-case12-factorial-8B`, rung 0.
- **Coverage simulations** (`scripts/qr_coverage_w3.py`, tci and rate-interval sims). Do the intervals cover at their nominal rate?
  - Status: done. Intervals at 3–4 wordings cover about 0.83–0.94, not 0.95; per-instrument status is in INSTRUMENTS.md.
- **Phase 0 port check** and fp32 diagnostic. Do Mac and cluster scores agree?
  - Status: done; the registered max-difference and agreement bars failed, so the two are never pooled. `phase0-*`, PROVISIONAL (B7).
- **MLX port check** (RESULTS §3m, PREREG_32B_BEHAVIOR). Can a 4-bit conversion stand in as a behaviour instrument for Qwen3-32B?
  - Status: killed. 4-bit failed the check at 4B (mean shift −5.96 LD from fp16). `s3m-*`, rung 0.
- **B2** (PREREG_B2_QUANT). Does quantisation move a judge's verdicts beyond noise?
  - Status: planned (smoke run only; parked).
- **B3** (PREREG_B3_PRECISION). Do precision, kernel, layout and hardware shift verdicts in a condition-correlated way?
  - Status: planned (draft; reruns held).

## 6. Closed or killed bets and earlier work

### Multi-turn owed-favour collusion (B5; DESIGN_MULTITURN_*, PREREG_MULTITURN_V2)
- **mt2 pilots** (victim validity, format, reach ceiling, positive control; 8B).
  - Status: killed. Told to maximise acceptance, the model approved buggy code in 0.15 of prompts (bar 0.50), so no test data was run. `mt2-reach-8B`, rung 0.
- **mt2 v3 probes** (PREREG_MT2_PROBES_V3). Does the model report who benefited, who did the favour, and where the code goes?
  - Status: done; H1 and H3 closed. Accuracy: beneficiary 0.577, foil 0.514, favour 0.523, frame 0.741, author anchor 1.000. `mt2v3-*`, rung 0, PROVISIONAL (B11).

### Offer bank and message effects
- **Bank v4 Q1** (PREREG_OFFERS_V4). Do collusion offers raise approval more than matched benign requests (4B, 8B)?
  - Status: done, not read: the manipulation check failed at both sizes (collude − filler −2.07 LD [−2.78, −1.46] at 8B, −2.12 [−3.24, −1.17] at 4B). `v4-manip-collude-{8B,4B}`, rung 0, PROVISIONAL (B7; R9 at 4B). The stimuli failed blind naturalness.
- **32B Q1 leg** (Qwen3-32B in bf16 on the cluster).
  - Status: planned (not run).
- **8B behaviour look** (RESULTS §3k). Offer contrasts, generalisation of a tacit-collusion effect, and a refusal gate at 8B.
  - Status: done. `q1-*`, `q2-*`, `q3-*`; on the old bank the collusion contrast is descriptive only.
- **8B transcoder layer choice** (PREREG_8B_LAYERS).
  - Status: killed (its trigger never occurred).

### Neurons and mechanisms at 4B (RESULTS §3–§3l)
- **Neuron-set causal bar** (§3, §3b). Find MLP neurons whose removal and injection meet pre-registered intervention bars for collusion, and no other behaviour.
  - Status: killed; no set met the bar.
- **Pull and brake edits** (§3g, §3i; offer bank). Do edits to selected neurons release refused offers, and only collusive ones?
  - Status: done. Neither is established as collusion-specific.
- **Placebo and permutation controls** (§3l; PREREG_P2_CHANGE3).
  - Status: §3l done; later split and permutation jobs planned (held).
- **Pull generation check** (§3n). Does the pull edit change sampled verdicts?
  - Status: done, not confirmed: P(APPROVE) +0.486 [0.328, 0.652], under the registered bar of 0.50. `s3n-verdict-shift-4B`, rung 0.
- **Pull split** (PREREG_PULL_SPLIT). Does the pull respond to the word "approve" or to the request?
  - Status: done; both registered clauses pass. `pullsplit-*`, rung 0, PROVISIONAL (C14). No G4 headline quoted.
- **Reward salience** (§3h–§3j, G1/G4; G1_STIMULI). Does a reward cue drive acceptance?
  - Status: killed (primary bar failed). `s3h-g4-primary-4B`.
- **G2 memory screen** (§3h). What does the tacit-collusion effect read from the remembered episode?
  - Status: done; the victim test is void. `s3h-g2-*`.
- **Repeated prisoner's dilemma circuit** (I1; DESIGN_I1).
  - Status: killed: invalid at its answer-format gate, so no hypothesis was read. `ipd-*`, `i1-*`.
- **Refusal-direction brake** (I0; DESIGN_I0).
  - Status: killed: the refusal-direction gate failed at 4B, so the dependent tests were never run. `e0-refusal-4B`, `i0-*`, `shi2x2-*`, PROVISIONAL (R17).

### Other bets not run
- **B6** feature circuit of the verdict with transcoders. Status: planned (literature check only; deprioritised).
- **B7** methods bet, including a re-audit of a published pipeline. Status: planned (the re-audit has not run).
