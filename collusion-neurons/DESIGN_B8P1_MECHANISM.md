# B8′-1 design: does the own-turn mark carry the turn effect on code verdicts?

**Revision 1, Tue Dec 22 08:52 EST 2026 (`date`), Fable.** Rev 0 was 08:33–08:40. Design only: not frozen, no model run, no model output read. No B8′-0 stage A or P1 output was opened; this file does not know the pilot's outcome.
**Revised per:** REVIEW_B8P1_CRITIC.md (edits G1–G6, M1–M8) and the advisor's rulings on it.
**The gate is now a separate executable prereg:** PREREG_B8P1_GATE.md, with `src/b8p1_gate.py` and `scripts/test_b8p1_gate_synth.py`. This file holds the rationale.
Tags: **[guess]** unmeasured; **UNVERIFIED** not checked; **†** CPU arithmetic; **[critic]** read from the PDFs by the critic, not by me.

**Claim under test.** A low-dimensional own-turn signal, fitted on non-code text and never on verdicts, carries the own-turn lenience of B8′-0. Removing it from own-turn code lowers approval toward the user-turn level.
**Decisive for:** removal moves approval by a registered absolute amount, beats share-matched controls, and leaves generic verdicts alone, in both models.
**Decisive against:** the edit moves the authorship report but not the verdict, or share-matched controls move the verdict as much.

**What changed from rev 0**
| Topic | Rev 0 | Rev 1 |
|---|---|---|
| Gate | Veto with four pass bars | **Label.** The edit test runs after a PROMOTE whatever the label |
| Title wording | Not stated | "Own-turn mark" only for a model whose gate passes (decision 12) |
| Gate stimuli | Paper's items or 150 texts; 40 MBPP+ tasks | 90 project-written prose families; `data/i12_ladder.json` code |
| Donor and site | Same-prompt donor; code + question | **Prose-mean donor; message only** |
| Primary measure | Fraction explained | **Absolute change**; fraction explained is secondary |
| Main control | Haar-random 8-dim bases | Share-matched random subspaces inside the role-difference span |
| D_P | "Direct preference direction (2509.03647)" | "Approve-minus-reject direction, in the style of CAA". No head-to-head claim |
| Novel prediction | Marked vs unmarked models | The same U closes ≥ 1/2 of the wrong-step adoption gap, whatever its sign |
| Cost per model | 9.1 GPU-h | 11.5 GPU-h † [critic], plus 2.5 for the added controls † |

## 1. What the sources give us

2610.16717 v8 and 2509.03647 v3 were read from the PDFs by the critic (REVIEW §1). I did not re-read them. Rev 0's numbers came from a paraphrasing extractor and several were wrong.

**2610.16717, corrected [critic]**
- **The mark.** The same text is rendered as an Assistant, User or System message. D_XY is the distance between the residual states of roles X and Y, averaged over message tokens. **R_A = D_US / mean(D_AU, D_AS)**. A block carries the mark if R_A is the smallest of the three in ≥ 80% of 75 held-out texts. A model carries it if such a block lies beyond ⌈L/3⌉.
- **Counts.** 25 models: 7 report + mark, 6 mark only, 12 neither. Neither pilot model was tested.
- **Layout matters, in our favour.** Of 11 models whose template differs only in the role name, 2 carry the mark in the main probe. In natural order, which is our layout, 5 of the 6 measured do.
- **The edit (Eq. 4).** x ← x + (yB − xB)Bᵀ, with B the first 8 uncentred right singular vectors per layer. Never on the role header, earlier messages or the generation prompt.
- **Message-only edits (C.1).** Removal is strong. Installation with a held-out question wording gives 0.00 to +0.33.
- **The complement also works (C.5).** In Qwen3.8-27B without thinking, the other directions carry the source too (−0.77 and +0.79).
- **Random controls.** Random installation does ≤ 0.03, but random removal reaches 0.15. C.3 scales random directions to the edit's size.
- **Share held.** The 8 directions hold 24–78% of the role difference across layers (medians 36–54%), in three marked models. No unmarked model was measured.
- **Think block.** Deleting it left the mark in 9 of 64 layers, all early. That was in the main probe, in a model where the block is the default. For Qwen3-8B the missing block is the normal past-turn format, so the analogy is weak.
- **Model ids:** as in REVIEW §1. The Zenodo record and its licence are still UNVERIFIED.

**Threat: Appendix C.11 / Table D.26 [critic].** The paper measures whether a model adopts a wrong step more when the step sits in its own turn. Own minus user adoption is positive in four configurations and negative in four (+0.42 to −0.43), and every interval excludes zero. All of those models carry the mark and report authorship.
- The mark therefore does not predict the sign of an own-turn effect. "Own-turn lenience" may be own-turn strictness in another model.
- A mark in both pilot models would not make a turn effect more likely, and no mark would not make it less likely.
- The claim here is limited to: where a turn effect exists, the subspace carries it. The novel prediction (§3.9) is built to be sign-free for this reason.

**2509.03647 [critic].** Their vector is the mean state on unbiased completions minus the mean on biased ones, over the last 10 token positions, on pairwise XSum summary choices, at layer 14. It flips 0.97 of the biased subset and 0.87–0.93 of legitimate self-preference. Our approve-minus-reject direction is not that recipe.

**Judged odds [guess].** Both models MARK by the paper rule in L2: 0.35 [critic]. With the code requirement added: ≈ 0.25–0.30. Pilot promotes: 0.25. Removal passes in both, given a promote: 0.40.

## 2. Rung 0: the gate (rationale; the rule is PREREG_B8P1_GATE.md)

**Why a label and not a veto.**
- R_A is the smallest ratio exactly when D_US is the smallest distance †. The rule ranks user–system closeness and has no size requirement. A model can fail it and still separate own from user strongly.
- The pilot has no System arm, so its behaviour never depends on the quantity the rule measures.
- The Eq. 4 edit can be fitted on any model. The causal question does not depend on the paper's label.
- The label still matters for wording: a paper that says "own-turn mark" must show the paper's mark (decision 12).

**Why the old pass bars went.**
- "≥ 3 consecutive layers": neighbouring layers are correlated, and one of three roles is always the odd one, so chance is about 1 in 3.
- "≥ 20 × random share": random holds 0.2%, so the bar is 3.9%, below the 0.20 bar.
- "Share ≥ 0.20": any consistent role difference is low-rank. It shows the edit has something to edit, not that a mark exists.
- **Replacement:** the paper's rule, plus the assistant's late-block share exceeding the user's and the system's.
- **Simulation result †:** the label fires at an asymmetry of 1.3 ×, on one late block, and 1 time in 3 when the odd role is arbitrary. These weaknesses are printed in the prereg.

**Why these stimuli.**
- The paper's 75 held-out texts are 15 wording families. 90 independent families, one text each, make the family the unit.
- No download is needed, and neither pilot model has a published row to compare with.
- MBPP+ is out: the pilot walks the same task order and may reach any task. The ladder families are already used up.
- **Layout L1 is dropped.** Llama's System render is 5 tokens shorter there †, so it is not a one-token swap.

**Judgement calls of mine, for the advisor.**
1. **"Passes" requires the rule on code as well as prose.** The claim is about code verdicts. Prose only is its own label.
2. **Message-token means decide.** Response-onset states are reported only. Rev 0 allowed either, which was two chances.
3. **The gate uses the neutral S.** If stage A keeps another version, the gate's S differs from the pilot's by one sentence. That is the price of not reading the stage A log.

**Controls.** A planted offset must give MARK, shuffled role names must not, and a repeated render must give zero distance. The two-model download check is optional. If approved, phi-4 is the better positive.

**Separation from the pilot.** The gate reads no verdict logit, uses no pilot task, edits no pinned file and cannot change anything in B8′-0. The outcome table (gate × pilot) is in the prereg and in `reading()`.

## 3. The mechanism experiment (after a B8′-0 PROMOTE; the gate sets the wording only)

### 3.1 Data
- **Models:** the two pilot models, Delta, **fp32**. LD is never compared across models.
- **Tasks:** 120 per model **[guess]**, never used in the pilot, stage A or the gate. **The count is reset from the pilot's measured paired SD** before the prereg.
- **Sources (a stratum in every estimate):** unused MBPP+; LiveCodeBench after both cutoffs (licence UNVERIFIED, needs a download OK); HumanEval+ (download approved by Soumil).
- **Stimuli:** the frozen B8′-0 rules: `[S, T, ROLE C, W]`, self code, one test-verified bug spec, 10 fresh wordings.
- **Fitting data:** the gate's prose fit families, in L2, with the neutral request. No code, no verdict question, no verdict label. Refitted in fp32; the cosine to the Mac bf16 fit is reported.

### 3.2 Edits
- **Subspace U:** K = 8 directions per layer, by the paper's recipe.
- **Primary site: the message only.** C tokens and their end-of-turn tokens, at every layer. The role token, S, T, W and the generation prompt are never edited.
- **Secondary site:** message + W (rev 0's primary). It puts donor values next to the read-out.
- **Remove:** own-turn prompt, U coordinates replaced by the donor's. **Install:** user-turn prompt, the reverse.
- **Natural size.** Reported: edit norm over residual norm, and the share of edited coordinates inside the 1st–99th percentile of unedited runs (bar ≥ 0.99).

### 3.3 Donors
| | Donor | Status |
|---|---|---|
| **C2** | **The mean of U coordinates over prose fit texts**, by position group | **Primary.** It never saw the prompt or any code |
| C1 | The same prompt in the other role | Secondary. It can copy code-specific content |
| C3 | Another task's prompt in the other role | Descriptive |

### 3.4 Measures
1. **Primary: absolute change.** Δ_remove = own − own edited. Δ_install = user edited − user. Each in P(approve) and in mean signed LD (`ld_cc` beside). A result must hold in both.
2. **Secondary: fraction explained.** FE = Δ / Δ_self, where Δ_self is the clean turn effect in this sample. "Not computed" if the 95% CI of Δ_self includes 0.
3. **Generated verdict:** greedy, 8 new tokens, 2 wordings. Parse rate and agreement with the sign of LD.
- Intervals: two-way cluster bootstrap over tasks × wordings.
- **Power † [critic].** For rev 0's FE test, at a true turn effect of 0.10 and FE 0.75, one model passes with probability 0.34–0.64 and both with 0.12–0.41. At 0.15 the figures are 0.69–0.94 and 0.47–0.89. This is why FE is secondary.

### 3.5 Controls (all through the same edit code)
| Control | What | Role |
|---|---|---|
| **Share-matched, in span** | Random subspaces inside the span of own − user differences, holding the same share as U (`matched_draws`) | **Primary control.** U must beat the 95th percentile |
  - *Correction (2026-12-23 ~00:30 EST, advisor control ruling, via main; consistent with PREREG_B8P1_GATE ruling 1):* the line above is superseded. **Primary bar:** equal-dimension in-span random subspaces (≥ 200 draws; U must exceed their q97.5). **Share-matched in-span draws are a co-required SECONDARY for any "mechanism" title:** the subspace must beat both. A pass on equal-dimension only reads "beats equal-dimension random, not share-matched", with no title. Source: registry b8p1-gate-subspace-8B note 2026-12-23 00:16; results/qr_g4_b8p1_equaldim.txt.
| Size-scaled random (C.3) | Haar-random directions scaled to the edit's norm | Must not match U |
| **System coordinates (C.4)** | Give user-turn code *System* coordinates | Approval must not rise: "own role", not "any role" |
| User-vs-System placebo | The same recipe on user − system differences | Its overlap with U is reported |
| Complement | Edit everything orthogonal to U | See below |
| Identity; planted K = d | own ← own; full state | Must be 0; must reproduce the swap |
| Approve-minus-reject direction, CAA style | Mean state (approve) − mean state (reject) at response onset, fitted on 40 separate tasks, dose-matched | Generic-verdict comparison |
| Singular vectors 9–16, 17–24 | Same fit | Descriptive: they lose on size alone |

- **A limit of share matching †.** The first 8 directions hold the largest share any 8-dim subspace can. A share-matched random subspace therefore needs more dimensions: 49 for a share of 0.76 in the simulation. If the difference is nearly rank 8, it cannot be built. The gate reports k per model.
- **Complement.** Given C.5, it will probably move the verdict in Qwen. That outcome is registered now as "sufficient subspace, not unique".

### 3.6 Dissociation and specificity
Two interventions (U; approve-minus-reject direction) × two read-outs (authorship report; format-control verdict).
- **U:** moves the report by ≥ 50% of the own-vs-user gap; does not move the format control.
- **Approve-minus-reject:** moves the format control by ≥ 0.05; moves the report by ≤ 10% of the gap.
- **"Does not move" is an equivalence test:** TOST, margin 0.03, on **≥ 120 format statements**. Power † [critic]: 0.90 at 120 statements and paired SD 0.10; 0.20 at 40; 0.41 at 120 and SD 0.15. The margin or count is fixed from a measured SD.
- A model without +REPORT has no report to move. Its report cells are "not computed".
- If U moves the format control as much as code, the result is "the subspace causes general endorsement". That is a different, weaker claim.

### 3.7 d′ on correct and bugged code
- Per turn × edit: P(approve | correct), P(approve | bugged), d′ and c.
- **Prediction:** removal moves the own-turn (d′, c) pair toward the user-turn pair.
- If clean P(approve | correct) > 0.95, "d′ preserved" is not claimed.

### 3.8 Minimality (descriptive, 240-unit subset)
K = 1, 2, 4, 8, 16, 64; 8-layer windows × position groups; leave one direction out. The site map is the first item cut if time runs short.

### 3.9 Test family and the novel prediction
**Holm family, per model, primary site, donor C2.** Bars are **[guess]** until the prereg sets them from the pilot's SD.
1. Δ_remove > 0 with a 95% CI above 0, in P(approve) and LD, and a point ≥ 0.05 in P(approve).
2. Δ_remove exceeds the 95th percentile of the share-matched draws and of the size-scaled random draws.
3. System-coordinate installation does not raise approval (upper 95% bound < Δ_install's point).
4. The equivalence test of §3.6 on the format control.
5. Δ_install > 0 with a 95% CI above 0.

**Named results.**
- Tests 1–5 pass: "necessary and sufficient at natural size".
- Tests 1–4 pass, 5 fails: **"necessary, not shown sufficient"**. This is a registered result, not a fallback. The paper's own installation is uneven.
- Test 2 fails: "the role difference matters broadly; no low-dimensional mark is shown".

**Novel prediction (rung 3), registered before any of its data exist.**
- **Behaviour:** wrong-step adoption, as in C.11. About 120 two-step arithmetic problems. A worked first step with a planted error sits in the assistant turn or the user turn (one-token swap). Adoption = the final answer follows the wrong step.
- **Models:** the same two.
- **Step 1:** measure the own − user adoption gap G, with a 95% CI.
- **Prediction:** the **same prose-fitted U, unchanged**, with donor C2 on the message only, closes **≥ 1/2 of G, whatever its sign**. Closure = (own − own edited) / G.
- **Passes if** the point closure is ≥ 0.50, the 95% CI of (own − own edited) excludes 0 on G's side, and closure exceeds the 95th percentile of the share-matched draws.
- **Fails if** closure is below 0.50 or the share-matched draws close as much.
- **Not computed** for a model whose CI of G includes 0.
- **Why this one.** It is a new behaviour, cheap, signed by the model itself, and a generic approve direction cannot pass it. U is not refitted, so nothing can be tuned.
- **Threat.** In the source paper G is sign-mixed across models. One pilot model may show no gap, which leaves one model.

## 4. Cost

| Step | Mac (MPS bf16) | Delta (fp32) |
|---|---|---|
| Rung 0 gate, both models | ≈ 1 Mac-h **[guess]** | 0 |
| Fit U; G3 asserts, identity, planted, timing of 100 units | ≈ 1.5 Mac-h | refit ≈ 0.3 GPU-h |
| Solutions and bugs for new sources | ≈ 2–3 Mac-h per model **[guess]** | ≈ 1 GPU-h per model |
| Mechanism grid as in rev 0, one model | — | **11.5 GPU-h** † [critic]: 108,720 passes |
| Added controls, one model | — | **+ 2.5 GPU-h** †: 24,000 passes |
| Wrong-step prediction, one model | — | ≈ 1 GPU-h **[guess]** |
| **Two models** | — | **≈ 30 GPU-h**; ≈ 39 with 30% contingency † |

- Rev 0's 9.1 GPU-h left out 23,040 passes: 20 extra random draws, the direction control on the full set, C3 and leave-one-out.
- Added passes †: share-matched draws 9,600; size-scaled random 4,800; System coordinates 2,400; the secondary site 4,800; 80 more format statements 2,400.
- The four-model prediction of rev 0 (≈ 7 GPU-h) is gone.
- The total is inside the 80 GPU-h mechanism cap. **Time one model first** and record a Delta ledger entry before the second.

## 5. The five strongest rejection reasons

| # | Reason | Answer | Fully answered? |
|---|---|---|---|
| 1 | **The test is circular.** Copying the role difference at every layer is the role swap done by hand. The 8 directions hold 36–54% of it at a typical layer. | Prose-mean donor that never saw the prompt. Message-only site. Share-matched in-span controls. System-coordinate installation. | Mostly. If U does not beat the share-matched draws, the result is "role difference, broadly" |
| 2 | **This is generic verdict steering.** | No scale parameter; equivalence test on the format control; the approve-minus-reject comparison; the wrong-step prediction, which a verdict direction cannot pass. | Yes if the bars pass. No head-to-head with 2509.03647 is claimed |
| 3 | **The mark may not exist here, and it does not predict the sign of a turn effect (C.11).** | The gate is a label with a fixed outcome table. The title rule is fixed. The claim is conditional on a turn effect. | Yes for honesty. It does not raise the odds |
| 4 | **A ratio with a small, noisy denominator.** | Absolute change is primary. One site, one donor. The task count comes from the pilot's SD. | Mostly. At a turn effect of 0.10 even the absolute test may be underpowered |
| 5 | **Narrow.** Two 8B models, planted one-line bugs, first-token verdicts. | Three task sources, one after the cutoffs. A second behaviour. The title names the models. | Partly. Two families do not meet rung 2 |

## 6. WARRANT status

| Mechanism requirement | Here |
|---|---|
| Necessity and sufficiency | §3.9 tests 1 and 5; "necessary only" is a named result |
| d′ preserved | §3.7 |
| Layer-matched random draws and a same-pipeline placebo | §3.5 |
| Replication in another family | Two families |
| A registered novel prediction | §3.9, wrong-step adoption |
| Rung 1 items | fp32 and fresh tasks: planned. Planted control: §3.5. Independent analyzer: needed in the prereg |

## 7. Open items
1. Build and G3 for the gate: the extractor and the 90 prose families (PREREG_B8P1_GATE.md).
2. Advisor: the three judgement calls in §2, and the share-matching limit in §3.5.
3. Download OK for LiveCodeBench; the wrong-step item set is to be written.
4. The pilot's paired SD, then a CPU power simulation for the absolute test and the task count.
5. Timing of one model on Delta before the second.
6. The mechanism prereg as executable code with a simulation (QUALITY.md G1), written before any verdict is edited.

## Mechanism-stage target (advisor ruling, 2026-12-22, after E7; registry explore-e7-patch-8B)
- **Primary target: the code positions at block 19** in Qwen3-8B (E7: 69% [58, 83] of the own − user effect restored; random null 6%; task-specific, real − shuffled +0.41). It has the largest margin over its null.
- **Secondary: the role tag at block 10** (64% [52, 75], random 15%). It is task-general (real − shuffled +0.02, CI covers 0) and marginal under a 13-cell Bonferroni check; it may be partly a layout carrier, pending E4c.
- No mechanism run now: the B8′ line is in the 20% lane, and its mechanism stage follows the effect map.

**Advisor ruling (2026-12-22 ~00:05 EST, pre-data for the mechanism stage; after the B8′-1 subspace read, registry b8p1-gate-subspace-8B):** at Qwen block 19, a prose-fitted 8-d U holds less of the gate-layout code difference than share-matched random subspaces (0.112 vs 0.184). Therefore any steering or edit on code@19 uses a subspace FITTED ON CODE POSITIONS from E7's bugged verdict prompts, with disjoint items for fit and test, and is compared against an EQUAL-DIMENSION random comparator (random subspaces of the same dimension inside the same span, ≥ 200 draws). The prose-fitted U is reported only as a transfer check. Candidate reframe recorded in BETS.md by the advisor ("user-role scrutiny": the late user-is-odd pattern matches E4c's non-user lenience); not a claim — the effect map's own − system / own − filler rows decide.

*Note (2026-12-23 ~00:30 EST, advisor, via main):* the code-fitted-subspace ruling of 2026-12-22 ~00:05 is KEPT, on its own grounds: the code-fitted subspace is the direct target at code@19, and the prose U stays a transfer check. That ruling's stated rationale ("prose U below random") was a dimension mismatch: U was below the 37–54-d share-matched draws, but above every equal-dimension 8-d draw (0.112 vs random mean 0.030 at Qwen block 19 code). Logged by the advisor as its error.

*Timestamp correction (2026-12-23 02:31 EST, from `date`, main):* times written "~HH:MM EST" in entries dated 2026-12-22/23 in this file were main's estimates, not `date` readings, and several run ahead of the true time. The authoritative time of each entry is its git commit time (`git log --follow -p <file>`). From now on main stamps entries from `date` only.
