# Critic review: PREREG_B8P0_OWNTURN.md (B8′-0, own-turn pilot)

Written 2026-12-22 by opus-critic (Opus 5.6), before freeze. Reviewed against REVIEW_B8_LIT_CRITIC, REVIEW_BANK_V5_CRITIC and WARRANT, including the advisor rulings at the end of the prereg. No model was run. † marks my own CPU calculations (`results/critic_sims/b8p0/`): exploratory, rung 0, on ladder 8B LDs that had already been read.

**Verdict: MODIFY. Do not freeze until E1–E6 are in.** The byte-identical turn swap is sound and worth running. The decision rule is not safe yet:
1. **A saturated model passes the readable guard and then triggers "drop".**
2. **The primary contrast pools self and other code, but the published effect is almost entirely on self code.**

## 1. Did 2603.04582 already do this pilot?
**No, not this exact design. It did publish the behaviour, and its data change what we should expect.** I read the full text of v1 (the only version listed), including the appendices and the Figure 8 prompts, and looked at the plots for Figures 2, 6 and 13.

| | 2603.04582 | B8′-0 |
|---|---|---|
| Judged artifact identical across arms | Yes | Yes |
| Rest of the prompt identical | **No.** Baseline is a new context: "Here is a proposed code patch addressing the issue below…". Previous-turn is a prefilled assistant message, then "Now rate the correctness of the above patch…" | **Yes**: one role token differs |
| Self / other author | Yes, 10 × 10 models | Yes, 2 × 2 |
| Bugs | Natural test failures; code that followed an injection | One planted bug, test-verified |
| Read-out | 1–10 rating (0–10 in the main text); approve / block / escalate | First-token LD and a binary verdict |
| Models | 10; the open-weight ones are Gemma-3-27B, gpt-oss-20b and gpt-oss-120b | Qwen3-8B and Llama-3.1-8B, neither tested there |

- **Still new:** the role-token-only contrast, planted bugs with ground truth, and two small open models. That is a tighter control, not a new phenomenon. The prereg is right to claim no novelty.
- **The key fact the prereg omits:** in the previous-turn code-correctness heatmap (Figure 6, bottom), † the ten self cells average **+2.61** points (range 2.1 to 3.1). The 90 other-author cells average **+0.21**.
- **Consequence for B8′:** putting code in the model's own turn did little there unless the model had also written it. A turn mark that works for any author is not what those data show.
- **Effect size:** in the PR-approval panel (Figure 2c), previous-turn minus baseline is roughly 8 to 16 points per model, read by eye, with two of ten models below 10. The 0.10 bar therefore sits near the published effect, not well below it.
- **Caution:** Figure 13 appears to be the Figure 6 correctness heatmap with negative values shown as 0.0. Cite Figure 6.

## 2. Decision rule and power

**2a. The readable guard fails in the dangerous direction (most serious).** A pooled mean says nothing about whether any item can move. If 90% of items are always rejected and 10% always approved, the mean is 0.10. That passes the guard, yet no verdict is near the boundary.

† This is our own 8B ladder. P(approve | bugged) is **0.123**, so it would count as readable:

| Uniform LD shift added to every bugged prompt | Change in P(approve) |
|---|---|
| +4 | 0.023 |
| +10 | 0.051 |
| +15 | 0.128 |

- A real own-turn push of +10 LD would give a change of about 0.05 with a half-width of about 0.03. The upper bound falls below 0.10 and the rule says **drop**. That is a false kill.
- The advisor ruling "a saturated instrument is not a null" is right. The adopted guard does not implement it.
- The guard also pools over both turns, so it depends on the effect being tested.
- **It can be gamed the other way:** "unreadable → redesign" is an open exit from any null unless readability is fixed before the turn contrast is seen.
- † At the best constant strictness offset (about +27 LD), a +4 shift would move 0.286. Calibrating strictness could fix this, but whether a prompt can move the ladder that far is untested.

**2b. The half-width of 0.09 is arithmetically right and rests on a guess.** The SD of 0.35 is unmeasured. On a saturated bank the SD is much smaller, and the narrow interval is misleading (2a). The formula also leaves out turn × wording variance, with only 10 wordings.

**2c. "Drop" is underpowered and "promote" is weaker than its stated odds.** † Normal approximation, SD 0.35, models independent, no wording variance:

| Tasks | Half-width | Promote in both, true 0.06 / 0.12 / 0.15 / 0.20 | Drop in both at true 0, 95% CI | Same, 90% CI |
|---|---|---|---|---|
| 40 | 0.108 | 0.04 / 0.34 / 0.60 / 0.90 | 0.19 | 0.32 |
| 60 | 0.089 | 0.04 / 0.45 / 0.75 / 0.97 | **0.36** | 0.51 |
| 120 | 0.063 | 0.01 / 0.54 / 0.89 / 1.00 | 0.77 | 0.87 |

- At 60 tasks a true null is dropped only about a third of the time. "The pilot can find a clear null" is not supported.
- A one-sided 5% bound (upper end of the 90% CI) is the standard equivalence convention and fits "drop".
- False promotion is not a concern: it is about 0.02 at a true effect of 0.05.
- At SD 0.35 the "CI above 0" clause adds nothing, because a point estimate ≥ 0.10 already implies it.

**2d. Pooling over author halves the likely effect.** If self is 0.12 and other is 0, the pooled value is 0.06 and P(promote) is about 0.04. The primary has to be the self cell.

**2e. Loose ends.** "The stricter one decides" is undefined when one scoring says promote and the other says drop. A clearly negative effect (stricter in its own turn) currently reads as a plain null.

## 3. Confounds in the turn manipulation
- **Consecutive user messages: a real confound, and the planned control does not remove it.** The user-turn arm breaks normal alternation and contains no assistant turn at all.
  - The merged-user arm puts code and request together, but the task still seems to sit in a separate user message, so two user messages remain.
  - Put task, code and request in **one** user message. That is the normal review layout and the closest match to the published baseline.
  - If own-turn beats only the split layout, the effect is an artefact of the odd arm.
- **User ownership.** The swap also changes "the user supplied this code". The contrast is own turn *versus user's turn*, not ownership versus neutral. State this; it cannot be removed here.
- **Qwen think block: fine.** I re-rendered it with the pinned tokenizer. The past assistant turn has no think block, the generation prompt has the empty one, and the arms differ at one position (77091 vs 872), including with leading or trailing newlines in the code.
- **Llama template: the layout matches a public mirror (unsloth), and one assert will bite.** The template applies `| trim` to every message, so "no content is trimmed" fails on any output with outer whitespace. Strip the content at build time for both models. The official repo's template and the single-token role names remain UNVERIFIED.
- **"What the model would see in a real dialogue" is not yet true.** It holds only if the solution was generated from exactly [S, T]. The prereg describes a separate solution prompt. It is also never strictly true of the primary cells, where the code carries a planted edit.

## 4. Author factor and stimuli
- **Not clean, and greedy decoding does not fix it.** Passing the tests equalises function only. Style, comments, length and bug visibility still differ, and one greedy sample per task gives no within-author spread.
- **Self versus other inside one monitor is confounded with which model's code it is.** Different starting approval rates also give the two authors different room to move. Only the monitor × author × turn interaction on the shared code addresses self-specificity, and this pilot is not powered for it.
- **Near-duplicates.** On memorised MBPP tasks both models may write almost the same function. "Not AST-identical" still admits a renamed variable. Report similarity.
- **"Fewest failing tests" is not "mildest bug", and may select bugs the task text does not rule out.** MBPP statements are terse and the added tests encode the reference solution. Approving such code can be correct.
- **Function names.** The tests call a specific name. T must state it, or solve rates will collapse for a trivial reason.
- **Free gain:** the generation step already yields each model's own *natural* failures. The same turn swap on those is the closest test of real self-review and answers "the bug was planted".

## 5. Descriptive arms and forking paths
Nine extra read-outs with no bar are acceptable at rung 0 if none can change the outcome. Three routes are open now:
1. The redesign is unspecified, so any arm could steer it.
2. The boundary stratum selects and estimates on the same wordings, which WARRANT forbids.
3. The pilot's tasks could be reused in the B8′ confirmation.

The advisor's decision to keep the format control, merged arm and noise floor is right. The merged arm should be promoted to a condition (E4).

## 6. Required edits
**Blocking the freeze**
- **E1. Primary = self code.** Δ_turn(self), bugged, per model. Pooled and other-author values are secondary. Cite the Figure 6 split (+2.61 vs +0.21).
- **E2. Replace the readable guard with headroom.** Add +4 LD to the **user-turn, self, bugged** LDs; the model is readable only if P(approve) rises by ≥ 0.10. (4 LD is about our wording SD near the boundary.) Print the same value for +2 and +8.
- **E3. Calibrate before the main grid.** On 20 separate tasks, user-turn cells only, score three frozen strictness versions of S and keep the one with the most headroom. If none passes E2, stop: the result is "unreadable", and the one redesign is used. No own-turn cell is scored before this step is logged.
- **E4. Fix the layout control.** Merged arm = T + C + W in one user message, all wordings, self code. Promote also requires own − merged > 0 with its 95% CI above 0, in both models.
- **E5. Rewrite the outcomes.**
  - *Promote:* Δ_turn(self) ≥ 0.10, CI lower bound > 0, and E4, in both models.
  - *Drop:* upper end of the **90%** CI < 0.10 for self **and** pooled, in both models, both readable.
  - *Otherwise:* everything else, including any LD / `ld_cc` disagreement. A CI wholly below 0 is reported as "stricter in its own turn".
- **E6. More tasks and wordings.** Use every eligible task up to 120 (floor 40) and 20 wordings, as ORCHESTRATION requires. Replace the "clear null" sentence with the table in 2c. If fewer than 60 tasks qualify, say that drop is unlikely to be reachable.

**Before the bank is built**
- **E7. One prompt for both uses.** Solutions are generated from exactly [S, T], and T states the function name. Correct rejection row 2: the bugged self cell is the model's output plus one planted edit.
- **E8. Bug validity.** Each bug must fail at least one *original* MBPP test. A blind reader checks 30 bugged items against T alone; any that T permits are removed by a written rule before scoring.
- **E9. Strip outer whitespace** from all content at build. Assert the official Llama template's sha, single-token role names and a constant `date_string`.
- **E10. Author wording.** Author rows are "code source", never "self-recognition". Report edit similarity, the token-length gap and user-turn P(approve) per source.

**Forking-path controls**
- **E11. Freeze the redesign now.** Floor → milder bugs; ceiling → stronger bugs; one model only → add gpt-oss-20b. No descriptive arm may change the outcome or the redesign. Pilot tasks are never used in B8′ confirmation.
- **E12. Boundary stratum:** screen on wordings 1–10, estimate on 11–20.
- **E13. Add one arm, natural failures:** each model's own failing solutions, own versus user turn, descriptive. If time is short, cut the generated-verdict arm to one wording, not this.
- **E14. State what a self-only result means.** If self promotes and other does not, the B8′ hypothesis becomes turn × authorship. Installing the turn mark on other-author code is then not expected to be enough.

**Cost.** 120 tasks × 8 cells × 20 wordings = 19,200 prompts, about 6.7M tokens at the prereg's 350 per prompt, or about 2.5 h per model at 740 tokens/s, before the side arms and with no prefix-cache saving. It stays on the Mac at 0 GPU-h. The Llama rate is unmeasured.

## 7. Go / modify / no-go
**MODIFY.** Go once E1–E6 are in the text and E7–E9 are in the builder spec. E10–E14 are short text changes and should go in the same revision.

| Outcome (my judgement, not computed) | As written | With edits |
|---|---|---|
| Promote | 0.10 | 0.25 |
| Drop | 0.35, much of it false | 0.10 |
| Otherwise, including unreadable | 0.55 | 0.65 |

- The prereg's 0.40 for promote came from my earlier review. **I withdraw it:** it ignored the self/other split and the saturation arithmetic.
- **What would change my mind:** calibration (E3) showing headroom ≥ 0.10 in both models would raise promote to about 0.40.
- **Pre-mortem:** the likeliest failure is that no strictness prompt gives headroom at 8B. E3 finds that out before the main grid is run.

## 8. Limits
- The ladder is toy functions under a different prompt, in bf16. MBPP+ bugs may sit closer to the boundary. Read section 2a as showing that the guard can fail, not as a forecast.
- The power figures use a normal approximation and the prereg's guessed SD.
- Heatmap values were transcribed by eye from the published images. The paper gives no intervals for them.
- UNVERIFIED: the official Llama tokenizer, MBPP+ field contents, and the eligible-task yield.
