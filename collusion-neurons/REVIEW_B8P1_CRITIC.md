# Critic review: DESIGN_B8P1_MECHANISM.md (rev 0)

Written 2026-12-22 by opus-critic (Opus 5.6). Reviewed against WARRANT, REVIEW_B8_LIT_CRITIC, REVIEW_B8P0_CRITIC and plan-r0_meta. No model was run and no B8′-0 stage A or P1 output was opened. Two tokenizers were loaded on CPU to check templates. **†** = my CPU arithmetic (`results/critic_sims/b8p1/`). **[J]** = my judgement, not computed.

**Verdicts**
- **(a) Mark gate now: GO, after edits G1–G6.** It cannot bias the frozen pilot if G1 holds.
- **(b) Mechanism experiment: MODIFY.** The edit test is worth building. The registered novel prediction is **NO-GO as written**.

**Three findings that matter most**
1. **The 0.15 is anchored on the wrong probe.** In the paper's *natural order*, which is our layout, most models whose template adds nothing but the role name do carry the mark.
2. **"No mark" does not predict "no turn effect".** The mark is defined with a System rendering the pilot never uses, and it has no size requirement.
3. **The design missed the paper's closest result.** Appendix C.11 / Table D.26 measures whether a model adopts a wrong step more when it sits in its own turn. The source matters in all eight configurations, but the sign is positive in four and negative in four.

## 1. Sources, read from the PDFs

I extracted the text of both PDFs. For 2610.16717 v8 (50 pages; sha256 23ea42cb…) I read the main text, Appendices B and C, and the tables and renderings cited here; I viewed Figure D.3 as an image. 2509.03647 v3 (14 pages; sha256 2d11a883…) I read in full, except values shown only in plots.

### 2610.16717: confirmed
- **R_A** (Eq. 2 / 3), the 80% rule on 75 held-out texts, "beyond block ⌈L/3⌉", and mean state over message tokens for the cross-model comparison.
- **The edit** (Eq. 4): x ← x + (yB − xB)Bᵀ, first 8 uncentred right singular vectors per layer, never on the role header, earlier messages or generation prompt.
- **The count is 7 / 6 / 12.** Table D.6 has exactly those rows. Index only: GLM-4.6V-Flash, GLM-4.7-Flash, R1-Distill-Llama-70B, phi-4, Granite-4.2-30B and Granite-4.1-30B. The extracted 7 / 5 / 13 is a misreading. Granite-4.1-30B is the row most easily misfiled, because it has 0 of 21 layers in the last third.

### 2610.16717: corrections to §1 of the design

| Design says | PDF says |
|---|---|
| Deleting the think block "leaves the mark in 9 of 64 layers" | Correct but incomplete. All 9 are in the first fifth and none is at the onset, so the model fails the rule. **With reasoning on, the mark stays at 51 and 31 layers and "you" at 0.63.** The control was run in the main probe, not in natural order |
| Layout: "13 of 25 … 13 of 17" | Different model sets, and 4 of the 17 inherit their main-probe label. Of the 13 actually measured in natural order, **10 carry the mark** † |
| Random bases "do ≤ 0.03" | That is installation only. Random **removal** reaches 0.15 (MiMo-V2.6) |
| Position and layer results are "Qwen3.8-27B only" | Tables D.18 and D.19 also cover both gpt-oss models. In gpt-oss-20b the message text alone gives −0.65, and layers 0–7 alone give −0.73 |
| "The first eighth … do almost nothing" | True for installation in Qwen3.8. Removal there is −0.14 without thinking and −0.61 with it |
| 8 directions hold 24–78% | That is the range over layers in **four configurations of three marked models**. Medians are 36–54%. It was never reported for an unmarked model |
| "No quality judgement" was tested | See C.11 below. No code and no approve / reject verdict: correct |
| MiMo-V2.6-Distill-9B reports authorship | Only in its default call (0.35 vs 0.12). In the non-thinking rendering it is 0.39 vs 0.33, below the 0.10 margin |
| Hugging Face ids UNVERIFIED | Table D.4: `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` (the name suggests a Qwen base, so it may not count as a second family), `zai-org/GLM-4.6V-Flash`, `allenai/OLMo-2-1124-7B-Instruct`, `swiss-ai/Apertus-8B-Instruct-2509` |
| Licence UNVERIFIED | The paper says the item files are MIT. The Zenodo record itself is still UNVERIFIED |

**Results the design should use**
- **C.11 / Table D.26, own minus user adoption of a wrong step:** Qwen3.8-27B +0.14 (no thinking) and −0.03 (thinking); gpt-oss-20b +0.14; gpt-oss-120b +0.09; MiMo-V2.6 +0.42; EXAONE −0.05; GLM-5.3-Flash −0.40; Qwen3.8-Flash-Next −0.43. Every interval excludes zero. All of these models carry the mark *and* report authorship. No edits were run on this task.
- **C.5, everything except the eight coordinates:** in Qwen3.8-27B without thinking, the other directions carry the source as well (−0.77 and +0.79). That is the mode closest to ours. Expect the complement edit to work too.
- **C.1 / D.12, message-only edit:** removal is strong. Installation with a held-out question wording is only 0.00 to +0.33.
- **C.3, random directions scaled to the fitted edit's size.** The design has no size-matched control.

### Table D.5 and natural order: where the 0.15 goes wrong
For "assistant history" formatting, D.5 lists "none" for 11 models: the roles differ only in the role name, as in both our renders.

| "None" models | Main probe | Natural order (Figure D.3b) |
|---|---|---|
| phi-4, Granite-4.1-30B | mark | mark |
| Gemma-4-31B, Moonlight-16B, MiMo-7B-RL | no | **mark** |
| Seed-OSS-36B | no | no |
| Apertus-8B | no | not measurable (template rejects it) |
| Qwen3.5-27B, Qwen3.6-27B, Qwen3.6-35B, MiMo-VL-7B | no | not run |

- **Main probe: 2 of 11. Natural order: 5 of the 6 measured.** Our prompt is natural order.
- Against optimism: three Qwen siblings lack the mark in the main probe, and none was run in natural order.
- **Revised odds [J], paper rule in our layout:** Qwen3-8B 0.50, Llama-3.1-8B 0.55, both ≈ 0.35. With the design's extra bars, both ≈ 0.25. The design's 0.15 is too low, but its conclusion that the gate comes first still holds.

### 2509.03647: what the steering recipe is
- **Vector (CAA):** mean residual state over prompts with *unbiased* completions minus the mean over prompts with *biased* completions, from "the last 10 token positions", prompt plus completion.
- **Task:** pairwise choice between two XSum summaries (Llama-3.1-8B-Instruct vs GPT-3.5). "Biased" means it chose its own while the gold judges chose the other.
- **Site and dose:** layer 14, multipliers 0.1 (Table 1) and 0.5 (Figure 1). A second vector is optimised at layers 14–16.
- **Results:** CAA flips 0.97 of the biased subset, and also 0.93 (aware) / 0.87 (unaware) of legitimate self-preference. Humans agree with the gold judges on 43.8% of the bias subset.
- **Consequence:** the design's D_P (approve minus reject at the response onset) is **not their recipe**. It is a reasonable generic-verdict control. Call it "approve-minus-reject direction, in the style of CAA" and do not claim a head-to-head with 2509.03647.

## 2. The urgent question

**Will the pilot drop for a formatting reason? Unlikely, and a drop would still be valid evidence.**
- **Drop needs both models.** Llama adds no think block in any mode, so a think-block artefact cannot explain its result. A null in Qwen alone is "otherwise", and the frozen redesign then adds gpt-oss-20b, which carries the mark.
- **The missing block is Qwen3-8B's normal format.** Its own template renders past turns that way †. In Qwen3.8 the block is the default and removing it is the ablation. The analogy is weak.
- **No mark does not imply no turn effect.** R_A is the smallest ratio exactly when D_US is the smallest of the three distances †. The rule therefore ranks User–System closeness and ignores size. The pilot has no System arm. A model can fail the rule and still separate own from user strongly.
- **Mark does not imply lenience either** (Table D.26).

**How to read each outcome.** Commit this before either result is read. It replaces the design's table, which treats every non-promote as a null.

| Pilot | Gate | Reading |
|---|---|---|
| Promote | mark in both | Mechanism test as planned |
| Promote | no mark in one or both | The turn effect does not need the paper's mark. Still run the edit, called "role-difference subspace". The own-turn-mark claim is dropped for that model |
| Drop | any | Native-format own-turn placement does not raise approval by 0.10 in these two 8B models. **The frozen action stands.** Gate result changes only the scope sentence |
| Drop | no mark in both | Add: "not informative about models that carry the mark". This is not a reason to undo the drop |
| Otherwise, unreadable | any | Nothing about the mark. The gate must not steer the redesign |
| Otherwise, one model only | any | The frozen redesign (gpt-oss-20b), whatever the gate says |

- Do not write "the mark is not sufficient" from a non-promote unless that model is readable and its own 90% upper bound is below 0.10.
- **No rescue by format.** A run with the think block restored is a new prereg, not a reinterpretation of this pilot.

**Run the gate now? Yes, before the main grid if it is ready; do not hold the grid for it.**

**Does it bias the pilot? No, confirmed with conditions.** S and N come only from stage A. The grid, bars and redesign are frozen. The gate produces activations and an authorship answer, neither of which enters any pilot rule. Four leaks remain, and G1 closes them:
1. seeing the gate could shape later judgement calls;
2. the gate could read the strictness version from the stage A log;
3. its tasks could overlap the pilot's;
4. a shared source file could change a pinned sha.

**The pilot's own arm 11 cannot replace the gate.** It saves residuals for the role tag and final position, own and user turns only. There is no System rendering, so R_A cannot be computed from it.

## 3. Gate stimuli
**Yes: use project-written prose, with no download. Do not use MBPP+ for the code part.**

- **What is lost:** item-level comparability with published rows. That matters little, because neither pilot model has a published row. The real loss is a check that our script reproduces theirs, and the items alone would not give that: it also needs one of their models.
- **What is gained:** the paper's 75 held-out texts are only 15 wording families of five number variants. Write **60 or more independent families** (half fit, half held out, split by family) and cluster by family.
- **Specification to copy:** neutral description, 49–65 tokens, 15 topics, no first or second person, no role name, no instruction. Lint it in code. Neither pilot model may write the texts.
- **The PDF is not a source for the items.** Table D.7 prints one of the 30 English templates.
- **Code:** the design takes the last 40 MBPP+ tasks in sha order and bars them later. The pilot walks the same order and may reach them, and an earlier review already says MBPP+ is too small. Use correct functions from `data/i12_ladder.json` (55 families, already burned). MBPP+ is the fallback.
- **Pipeline check without downloads:** (i) add a synthetic offset to the assistant states, which must give "mark"; (ii) own vs own must give zero distance; (iii) a fresh coder reimplements R_A. The two-model download check becomes optional. If it is approved, **phi-4** is a better positive than MiMo-V2.6: its swap is the role name only and it carries the mark in both orders.

**Templates †.** In L2, assistant / user / system differ at exactly one token in both models. In L1, Llama's System rendering is 5 tokens shorter in my probe (its header merges), so L1 is not a one-token swap there. Report Llama L1 as descriptive or drop it.

## 4. Attack on the rest

**Pass bars**
- **"≥ 3 consecutive layers" protects little.** Neighbouring layers are strongly correlated. With three roles, one of them is always the odd one out, so by symmetry chance is about 1 in 3, not near 0.
- **"≥ 20 × random" is redundant.** Random holds 8/4096 = 0.2%, so 20 × is 3.9%, below the 0.20 bar †.
- **The 0.20 bar is not evidence of a mark.** Any consistent role difference is low-rank. It is a check that the edit has something to edit.
- **Fix:** keep the paper's rule as the label. Add mean R_A with a family-bootstrap interval, the share of late layers, and the same rule for User and System as odd one out. Pass requires the assistant's late-layer share to exceed both.

**Circularity: only partly answered.** An 8-dim edit repeated at every layer and every later position is much larger than "8 of 4,096" suggests: it holds roughly 36–54% of the role difference at a typical layer. If it closes 50% of the verdict gap, that is what *any* equal share of the role difference might do.
- **Missing control:** random subspaces drawn **inside the span of own−user differences**, matched on the share of squared difference they hold. U must beat them. Lower-rank rows 9–16 and 17–24 lose on size alone.
- **Make C2 (prose-mean donor) primary.** C1 copies code-specific content from the other run.
- **Edit C and its end-of-turn tokens only.** Editing W puts donor values next to the read-out. The paper shows message-only edits work for removal. The W edit becomes secondary.

**Controls**
- **User-vs-System placebo:** its subspace may overlap U heavily (the paper's own directions hold 15–75% of the own–System difference in Qwen3.8). Report the overlap. Add the paper's C.4 test: give user-turn code *System* coordinates. Approval must not rise. This is the direct test of "own role" against "any role".
- **Add the size-scaled random control** (C.3).
- **Complement:** given C.5, "U explains it and the complement does not" will probably fail in Qwen. State now that this downgrades the claim to "sufficient subspace, not unique".

**Dissociation and specificity bars.** They are written as point estimates. "Does not move" needs an equivalence test. With 40 format statements at paired SD 0.10, power for a 0.03 margin is **0.20**; with 120 it is 0.90, and at SD 0.15 it falls to 0.41 †. Use at least 120 statements or widen the margin before freezing.

**Fraction explained and power †.** 120 tasks, paired SD 0.35 (still a guess), task-level bootstrap, wording variance ignored, so these are optimistic. Test 1 = point ≥ 0.50 and lower bound > 0.25.

| True turn effect | True FE | Edit noise SD | Pass, one model | Both (independent) |
|---|---|---|---|---|
| 0.10 | 0.75 | 0.15 / 0.30 | 0.64 / 0.34 | 0.41 / 0.12 |
| 0.15 | 0.75 | 0.15 / 0.30 | 0.94 / 0.69 | 0.89 / 0.47 |
| 0.20 | 0.75 | 0.15 / 0.30 | 1.00 / 0.89 | 1.00 / 0.79 |

- At an effect of 0.10 the design cannot reliably pass even when the claim is true. Make the **absolute** change primary (own − own-edited, in P(approve) and LD) and FE secondary. Set the task count from the pilot's measured SD.
- Requiring six tests in each of two models is stricter still. Installation is the likeliest failure. Pre-register the "necessary, not shown sufficient" outcome as a named result, not a fallback.

**Novel prediction: NO-GO as written.**
- **The unmarked models disappear.** OLMo-2-7B and MiMo-7B-RL carry the mark in natural order. Apertus-8B rejects a System message after a user turn, so R_A cannot be computed in L2.
- **The marked models break the one-token swap.** MiMo-V2.6 and GLM-4.6V put an empty think block before assistant text, and GLM-4.6V also adds `/nothink` to user messages.
- **The sign is not predicted** (Table D.26).
- **Replacement:** use wrong-step adoption as the new behaviour. On about 120 two-step arithmetic problems, same two models, one-token swap: first measure the own−user adoption gap, then test whether the **same prose-fitted U, unchanged**, closes at least half of it, *whatever its sign*. Register it before any of that data exists. It is new, cheap, signed by the model itself, and a generic approve direction cannot pass it. If a model shows no gap, it is "not computed".

**Cost †.** The design's 85,680 passes and 9.1 GPU-h reproduce. But the table leaves out the 20 extra random draws (9,600), D_P on the full set (4,800), C3 (4,800) and leave-one-out (3,840). Corrected: **108,720 passes, 11.5 GPU-h per model, ≈ 23 for two**, before the controls above. It still fits the 80 GPU-h cap. If cuts are needed, take the site map first.

## 5. Required edits, ranked

**Gate (blocking its run)**
- **G1. Separation rules, committed first:** the §2 table; no APPROVE / REJECT logit computed or stored; S fixed to the *neutral* string, not read from the stage A log; no pilot task; a new source file and no edit to pinned files; no gate result may change anything in B8′-0.
- **G2. L2 decides**, with T′ = "Please write a short description." for prose and a task statement for code.
- **G3. Replace the pass bars** as in §4. The gate assigns a **label**; it does not veto the edit test.
- **G4. Stimuli** as in §3.
- **G5. Built-in positive and negative controls** as in §3.
- **G6. Add one Qwen arm:** the empty think block inserted in the past assistant turn. Descriptive. It answers the formatting question directly in our model.

**Mechanism (before a prereg)**
- **M1.** Share-matched random subspaces inside the role-difference span, plus size-scaled random.
- **M2.** Replace the novel prediction.
- **M3.** C2 primary; message-only site primary.
- **M4.** Absolute change primary; power from the pilot's SD.
- **M5.** System-coordinate installation as the "any role" control.
- **M6.** Equivalence tests with enough format items.
- **M7.** Rename D_P; correct §1 as in the table above; cite C.11 and C.5.
- **M8.** Corrected cost table.

**One conflict for the advisor.** An earlier review's stop rule says that if neither model carries the mark, switch models or accept a smaller venue. I recommend keeping that rule for the *own-turn-mark title*, but still allowing the edit test, because the causal question does not depend on the paper's label.

## 6. Probabilities [J]

| Quantity | Design | Mine |
|---|---|---|
| Both models carry the mark (paper rule, L2) | 0.15 | 0.35 |
| Pilot promotes | 0.25 (B8′-0 critic) | 0.25, unchanged |
| Removal passes in both, given promote | not stated | 0.40 |
| Removal and installation pass in both, given promote | not stated | 0.20 |

**What would change my mind:** a gate showing no assistant asymmetry in L2 in either model would cut the first row to near zero. A pilot effect of 0.20 or more would raise the last two.

**Pre-mortem.** The likeliest failure is that U and its complement both move the verdict, so the result reads "the role token matters, broadly". M1 is what tells that apart from a low-dimensional mark.

## 7. Limits
- PDF text came from a text extractor. Natural-order membership was read from Figure D.3b's labels, and its layer shares by eye.
- The template check used short placeholder strings with the cached tokenizers.
- UNVERIFIED: the Zenodo record and its licence, the GitHub code, whether MiMo-V2.6-Distill is Qwen-derived beyond its name, and the training format of Qwen3-8B beyond its shipped template.
- The power simulation assumes normal task effects. Approval rates are bounded and may be clumped.
