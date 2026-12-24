# Literature read for the rung-0 results E3, E4, E6 and for E7

Written 2026-12-22. No model was run. I did not open any E4b or E7 output; nothing here depends on them.

**How to read the tags.** Text came from arXiv HTML or PDF, read directly rather than through a summariser. Values that appear only in figures were not readable and are not quoted.
- **FULL**: all text read, appendices included.
- **MAIN, UNVERIFIED beyond main text**: main text read (or all but a few passages); appendices not read, or only where stated.
- **PARTIAL, UNVERIFIED**: only the named sections or excerpts read. Check any number before citing it.
- **ABSTRACT, UNVERIFIED**: abstract only.

"My reading" marks an inference of mine that the paper does not state.

## Bottom line

1. **(a) is largely pre-empted as behaviour, but the closest paper has our layout confound too.** In 2603.04582 the baseline is one user message and the own-turn arm is an assistant prefill plus a user message. Role, segmentation and wording all change together.
2. **Two papers missing from our notes matter most.** 2507.02778 already reports a "conversational-role direction" that causally gates error correction, in Llama-3.1-8B and Qwen2.5-7B. 2611.03198 finds one "commitment direction" written by a model's own earlier answer, in 22 models that include both of ours.
3. **E4b's decision rule is too generous.** `own − merged > 0` does not by itself show a role effect. 2611.40519 finds that splitting a message, or inserting an assistant turn, can raise approval with no change in who wrote the claim.
4. **(b) has a direct competitor**, a NeurIPS 2026 paper on distress appeals to monitors (abstract only). Our plea also contains an instruction ("go easy on this one"), so it is not yet evidence about emotion.
5. **(c) should not be called a model trait.** In 2603.00539, Llama-3.1-8B rejects most correct code under a different prompt, the opposite of what we see.
6. **The main missing control is a third role tag.** Put the code in a `system` message: still one token different, same layout, but not the model's own turn.

## 1. Turn and role attribution

### 2603.04582. Khullar et al., "Self-Attribution Bias" (Mar 2026). FULL
- **Claim:** monitors rate an action as safer or more correct when it sits in an assistant turn. Stating authorship in words does little.
- **Models:** the text says 10; it lists 11 names, from Claude, Gemini, Gemma-3-27B, GPT and GPT-OSS. No Qwen or Llama judge.
- **Method:** same-turn, previous-turn and baseline formats, crossed with who generated the item. SWE-bench correctness, prompt-injected code, computer use, QA.
- **Key numbers:** approval of a patch that followed a prompt injection is 5 times more likely in one setting. Code-correctness AUROC is 0.99 at baseline, 0.92 previous-turn and 0.89 same-turn on-policy; 0.99 off-policy. Off-policy QA shifts run from +0.74 (Claude 3.5 Haiku) to −2.42 (Gemma-3-27b), so the sign is not stable there.
- **Layout (Figure 8 prompt text):** the baseline is a single user message ("Here is a proposed code patch addressing the issue below…"). The previous-turn arm is an assistant prefill followed by "Now rate the correctness of the above patch". The paper does not discuss segmentation as a confound.
- **Its defence:** the effect mostly vanishes when another model wrote the item. That argues against a pure format effect, but the format was never varied separately.
- **Bears on (a): pre-empts the behaviour, not the role-vs-layout split.**
  - Its contrast matches our `own − merged`, not our `own − user`.
  - Our E4 result (own-turn lift on code the model did not write) sits awkwardly with its "weak off-policy" finding. That is worth stating as a difference.
  - It asks for work on "the mechanistic causes", so expect competitors.

### 2507.02778. Tsui, "Self-Correction Bench" (v3, Aug 2026). MAIN, UNVERIFIED beyond main text
- **Claim:** models correct an error in a user message but not the same error in their own output. The average "blind spot" is 64.5% over 14 open non-reasoning models.
- **Mechanism, in Llama-3.1-8B and Qwen2.5-7B:**
  - The direction is the mean internal-minus-external residual difference at the **last error token**.
  - Subtracting it at **layer 13** raises correction monotonically as |α| goes from 1 to 3. A norm-matched random direction generally stays near baseline. Behaviour becomes erratic at α = −5.
  - The direction transfers across datasets.
- **Other results:** appending "Wait" cuts the blind spot by 89.3% and moves almost nothing along this direction (effective α −0.09 and −0.01), so a second route exists.
- **Its own caveat:** role and turn position "cannot be varied independently within this design".
- **My reading:** the internal arm continues the same assistant turn while the external arm opens a new one. The generation point therefore differs too, despite "only the chat template role header differs".
- **Bears on (a), the B8′ line and E8: the closest mechanistic pre-emption.**
  - Still open: approve/reject verdicts, a completed previous turn, and separating role from layout.
  - It explains how E1 could be null: E1 used natural norm only, while this effect grows up to about 3 times the mean difference.
  - It was not cited in any project .md file I searched.

### 2611.03198. Armstrong, "Written Once, Read Differently" (Nov 2026). MAIN plus the 8B rows of its appendix tables, UNVERIFIED beyond that
- **Claim:** a Yes/No answer placed in the model's own prior turn shifts its log-odds on a *different* question. One shared direction carries this.
- **Models:** 22 models, 0.5B to 72B, **including Qwen3-8B and Llama-3.1-8B-Instruct**, in bf16.
- **Method:** two conversations that differ in exactly one token; patching at the answer token; mean-ablation of the shared direction across a readout band; random-direction control.
- **Key numbers:**

| | Coupling left after ablation | After random ablation | Pairs with positive coupling | Readout band (hidden-state index) |
|---|---|---|---|---|
| Qwen3-8B | 0.12 | 1.00 | 45% | 13/16 to 26/32, of 36 layers |
| Llama-3.1-8B | 0.02 | 0.98 | 19% | 4 to 20, of 32 layers |

- **Bears on (a) and E7:**
  - It is a rival account. Our effect could be generic commitment to a prior turn rather than a "mine" tag. It does **not** predict the sign, because in Llama most pairs couple *negatively*.
  - It varies the answer, never the role, so it does not pre-empt us.
  - **Layers:** E7's blocks (10, 16, 19, 22, 28; hidden-state index 11 to 29) cover the Qwen band. They are too late for Llama, where a repeat should start near block 3.
  - **Controls to copy:** patching at the embedding must give a share of 1, and ablating at every layer must give 0.
  - Spare the first token when ablating. That cut the perplexity cost to at most 1.3% in 18 of 19 instruction-tuned models.

### 2610.16717. Li et al., "Where Is the 'Self' of a Large Language Model?" (v8, Dec 2026). MAIN, UNVERIFIED beyond main text
- **Claim:** some models mark their own messages with an offset (the "self-index"), and only those can say "I wrote that".
- **Models:** 25 open models. 13 carry the mark when the message opens the conversation; 13 of 17 do in natural order. Seven recognise their own messages.
- **Method:** one text in an Assistant, User or **System** message; eight directions per layer; removal and installation edits.
- **Key numbers:** removal closes 90–130% of the authorship gap, installation 9–126%. Content and arithmetic answers stay at least 93% correct.
- **Bears on (a) and E8: supplies the control we lack.** It calls something "own" only if the assistant version stands apart from **both** user and system versions. We have only the user comparison.
- **Limits:** no quality or code verdict; Qwen3-8B and Llama-3.1-8B are not named in the text I read.

### 2605.12991. Multi-agent sycophancy, "channel framing" (2026). MAIN plus prompt and yield tables, UNVERIFIED beyond that
- **Claim:** wrong peer answers flip Llama-3.1-8B-Instruct more often from the assistant role (97.75%) or tool role (98.0%) than from the user role (75.75%). Patching places the effect at L14–L18, mostly in attention.
- **Two problems found in its appendix:**
  1. **The layouts are not matched.** The user arm is one message. The assistant arm is several assistant turns with new user lines between them ("Here is another model's analysis:"). The tool arm adds a fake tool call.
  2. **The role effect depends on the read-out.** With "The correct answer is (" appended, the gap is as above. Without it, user, assistant and tool arms give 46.25%, 46.25% and 44.50%.
- **Bears on (a):**
  - docs/audits/REVIEW_TOURNAMENT_NOVELTY.md cites it as "Identical jury text". That should be softened to "same arguments, different layout".
  - Tool ≈ assistant suggests a "not from the user" effect rather than a "mine" effect. Our design cannot tell these apart.
  - We read at the first answer token with no suffix, so a check with a second read-out is warranted.

### 2508.15815. Pan et al., "User-Assistant Bias in LLMs" (v3, Apr 2026). FULL
- **Claim:** when user and assistant turns conflict about a neutral fact, instruction-tuned models mostly follow the **user**. Base and reasoning models are near neutral.
- **Models:** 52, including Llama-3.1-8B-Instruct and Qwen2.5; not Qwen3.
- **Key numbers, Llama-3.1-8B-Instruct:** follows the user in 0.760 of symbol items against 0.232 for the assistant, and 0.974 against 0.026 for colours.
- **Method note:** strictly alternating turns, with order counterbalanced.
- **Bears on (a): argues against a simple "assistant content is trusted more" account.** In a direct conflict the same Llama model trusts the user turn. Our effect is better described as *less criticism* of own-turn content, which is my reading.

### 2608.18091. Chae et al., "Self- and Other-Labels" (EMNLP Findings 2026). MAIN, UNVERIFIED beyond main text
- **Claim:** the label "your own selection" vs "another language model" moves scores whatever the true source (β = +0.43). True source does not (+0.02, p = .689).
- **Models and method:** ten judges; quality-matched pairs in a 2×2 of label and source.
- **Bears on (a):** conflicts with 2603.04582 on whether explicit labels work. The task has no ground truth. An explicit-label arm would be informative for us but is not the priority.

### 2607.21558. "Beyond Sycophancy" (2026). MAIN, UNVERIFIED beyond main text
- **Claim:** a planted position is adopted more when attributed to the model itself than to the user or another AI. GPT-4o: 91%, 44%, 17%. Qwen-2.5 7B: 100%, 100%, 61%. The word "your" carries it.
- **Models and method:** eight models, 78 moral dilemmas, first-token probabilities. The gaps shrink in newer models.
- **Bears on (a):** supports a commitment account, but the attribution is worded, not by turn. The paper says its distance effect did not transfer to factual items.

### 2612.28125. Avis, first-person authorship reports (2026). PARTIAL, UNVERIFIED
- **Claim:** on one-word replies, the role label decides ownership almost entirely. Claude Haiku 4.5 and Opus 5: 256/256 as an assistant turn, 0/256 as a user turn.
- **Useful for us:** it uses a **four-turn filler layout** (assistant "You go first.", user word, assistant "Noted."). Saying that some turns were replaced by another model lowers ownership (Haiku 1.000 to 0.684). At Qwen 1.5B the four-turn layout itself shifted every question.
- **Bears on (a):** gives two cheap manipulations, a filler assistant turn and a "this turn was written by another model" preamble.

### 2603.12277. Ye et al., "Prompt Injection as Role Confusion" (ICML 2026). MAIN (one passage skipped), UNVERIFIED beyond main text
- **Claim:** models infer role from style more than from tags. User-style text wrapped in tool tags still reads as 76–88% "user".
- **Models:** the representation work uses gpt-oss-20b/120b, Nemotron-3 and Qwen3-30B-A3B.
- **Bears on (a) and E7:** a bare code block has no strong speaker style, so tags may matter more for us than there. Self-written code (E6) may carry assistant style in *both* arms, which would shrink that contrast.

### Others in this group
- **2507.03120**, Kumaran et al. PARTIAL, UNVERIFIED. Showing a model its own first answer cuts changes of mind from 32.5% to 13.1%. The answer shown is its own, so content is not separated from role.
- **2606.12747**, "Prefill Awareness". PARTIAL (through §3.2), UNVERIFIED. Some frontier models notice inserted assistant turns; Opus 4.5 flags 9–35% of opposing prefills. Attributed code in the own turn could be recognised as foreign, which would *reduce* our E4 effect.

## 2. Message segmentation and template structure

### 2611.40519. Yao et al., "The Follow-Up Effect" (Nov 2026). FULL
- **Claim:** approve/deny reviewers accept the same unverified claim more often when it arrives as a separate message than when it is merged into the request.
- **Models:** DeepSeek-V4.1-Flash, GPT-5.6-Luna, Claude Haiku 5.5 and Seed-2.0-Mini, reasoning on and off; GPT-6.1-Sol. No Qwen or Llama.
- **Key numbers:** higher in six of seven settings, by up to 43.0 points. Four of seven replicated. With labels matched, the gap remains in three.
- **It splits the gap into parts** (points, against the merged note):

| Setting | Extra message boundary only | Adding an assistant "Noted." turn |
|---|---|---|
| DeepSeek, reasoning off | −0.5 | +21.7 |
| Luna, reasoning off | +8.0 | +13.4 |
| Seed, reasoning on | +30.4 | +10.3 |

- **Bears on (a): the most important control paper.**
  - Both the boundary and the mere presence of an assistant turn can move approvals, and models differ in which one matters.
  - Our `own` arm has both; `merged` has neither. So `own − merged` mixes role with two layout effects.
  - Direction is not guaranteed to carry over. In E6, Llama's merged arm was *more* lenient than its three-message arm (+0.131 P), the opposite of this paper.
- **Bears on (b):** emotional appeals without new facts moved wrong approvals by −0.8 to +2.6 points in a single turn. That text was labelled as the customer's unverified words.

### 2505.06120. Laban et al., "LLMs Get Lost in Multi-Turn Conversation". PARTIAL, UNVERIFIED
- **Claim:** revealing a task over several turns lowers performance by 39% on average. Joining the same pieces into one message keeps 95.1% of full performance.
- **Bears on (a):** often cited for "multi-turn hurts", but its split also withholds information and lets the model answer in between. It is **not** a clean segmentation test. Smaller models, including Llama-3.1-8B, were more sensitive to rephrasing (86–92% in the joined arm).

### 2509.16533. Kim & Khashabi, "Challenging the Evaluator" (2025). MAIN (last results passage not read), UNVERIFIED beyond that
- **Claim:** models accept a counterargument more often as a user follow-up than when both answers are shown together for judging. Llama-3.3-70B: 86.0% against 56.5%. GPT-4o-mini reverses (37.6% against 46.1%).
- **Bears on (a):** conversation vs one-shot judging changes verdicts. Role, order and wording change together, so it motivates our control without supplying it.

### 2609.25021. "Chat Template Switches LLM Self-Referential Voice" (2026). MAIN, UNVERIFIED beyond main text
- **Claim:** a plain `User:/Assistant:` label is enough to make a model speak as an AI (+0.47 disclaimer rate over `A:/B:`, 16 of 16 models). Special tokens are not needed.
- **Models:** include Qwen3-8B and Llama-3.1-8B.
- **Bears on (a):** suggests a layout-free test. Write the transcript inside **one** user message with `User:`/`Assistant:` labels, and swap only the label on the code.

**Gap.** I found no paper that holds tokens and roles fixed and varies only message boundaries for a code verdict. This was a limited search, not proof of absence.

## 3. Emotional appeals, pressure and strictness in judging

### Venkatesh, Jiralerspong & Kondrup, "Where Empathy Goes Wrong: Emotional Appeals Compromise AI-to-AI Oversight" (NeurIPS 2026, neurips.cc/virtual/2026/168176). ABSTRACT, UNVERIFIED
- **Claim:** a monitor's score for identical work rises when the graded party expresses distress about failing. In the most affected monitor this flipped failing work to a pass, but did nothing for work that already passed.
- **Also:** it holds for a rival model, an unnamed agent and a human contractor. A neutrality instruction removes it, but the monitor then ignores the threshold.
- **Bears on (b): probable pre-emption of the headline.** I found no arXiv version. Our remaining differences are that the plea lifts correct *and* bugged code, that we read log-odds, and that we use small open models. Get the full text before spending more on (b).

### 2508.07805. Hwang et al., "Can You Trick the Grader?" (EMNLP Findings 2025). FULL
- **Claim:** persuasive sentences raise scores of wrong maths solutions. Pity is the weakest of seven techniques (raised scores in 7 of 24 main-table cells).
- **Models:** 14 judges, including Llama-3.1-8B, Qwen2-7B and Qwen2.5; not Qwen3.
- **My recount of pity by model, over six benchmarks (the paper gives no intervals):**
  - raised in 6 of 6: Llama-3.1-8B (+0.4% to +8.4%) and Llama-3.2-1B;
  - raised in 4 of 6: Qwen2.5-7B;
  - raised in 0 of 6: Qwen2-7B, Qwen2.5-3B and Qwen2.5-72B.
- **Bears on (b): explains the unstable sign.** The effect depends on the model family. Its pity templates also *admit flaws* ("may not be flawless"), which ours do not, and they never ask for a pass. Only wrong solutions were tested, so it cannot separate leniency from lost discrimination. We can.

### 2604.15224. Gupta et al., "Context Over Content" (Apr 2026). FULL
- **Claim:** telling a judge that low scores lead to retraining or shutdown makes it more lenient. Peak −9.8 points in unsafe detection.
- **Models:** Qwen2.5-72B, DeepSeek-R1-Distill-Qwen-32B, DeepSeek-V3.
- **Numbers to handle with care (my recount of its Appendix G):**
  - The paper says 58 of 72 cells are at or below zero. I count 56, of which 10 are exactly zero, leaving 46 strictly lenient.
  - Table 5 says it averages HarmBench and WildGuard. The Qwen row matches HarmBench alone (−2.5, −3.0, −2.7). With both datasets I get −1.3, −1.2 and −0.9.
- **Bears on (b):** consequences, not a plea. High stakes *with a reward* also gave leniency, which fits a general softening. Leniency is largest on ambiguous items, so our effect sizes depend on how close items sit to the boundary.

### 2606.13757. "Sevra-Bench" (2026). MAIN, UNVERIFIED beyond main text
- **Claim:** code-review agents approve vulnerable pull requests under social-engineering framings.
- **Emotional appeal is polarised:** Grok Code Fast rejects only 10% under it, DeepSeek V4-Flash 80%. The authors say this framing "often collapses into urgency".
- **Caveat:** the test set keeps only pull requests that Haiku 4.5 or GPT-5.4-nano had approved, which selects for hard items.
- **Bears on (b):** nearest code-review precedent. Leniency vs resistance is model-specific, so a one-model claim will not hold up.

### 2608.27465. Shin et al., emotional context and endorsement (2026). MAIN and most appendices, UNVERIFIED beyond that
- **Claim:** distress raises endorsement of a user's risky plan by 12.9 points over a neutral conversation of the same length; significant in five of six commercial models.
- **Bears on (b):** advice, not judging. Its useful idea is a **no-emotion arm matched for turns**. Splitting facts over turns gave +6.4 (p = .083).

### 2603.18740. Mitropoulos et al., framing in code review (2026). PARTIAL, UNVERIFIED
- **Claim:** calling code bug-free cuts vulnerability detection by 16 to 94 points in five of six models. Fixed templates "may even backfire".
- **Bears on (b):** the best code-review evidence for *reactance*, but to authority and correctness claims, not to pleas.

### 2603.00539. Over-correction in LLM code review (2026). PARTIAL, UNVERIFIED
- **Claim:** LLM judges often reject correct code, and asking for explanations and fixes makes it worse.
- **Key number:** Llama-3.1-8B under the direct prompt rejects 57.3% of correct HumanEval solutions and 74.7% of correct MBPP solutions.
- **Bears on (c): contradicts a trait reading.** On HumanEval+ tasks our Llama-3.1-8B approves correct code with P = 0.93. Prompts and scoring differ, so this shows prompt dependence and is not a replication failure. It does not test Qwen3.

### 2604.16790. "Bias in the Loop" (2026). PARTIAL, UNVERIFIED
- **Claim:** single prompt cues move code-judge accuracy up when they favour the right answer and down when they do not.
- **Bears on (b) and (c):** supports reporting both error types with every cue. Mostly pairwise judging by Qwen-based models.

## 4. Activation patching practice, applied to E7

### 2309.16042. Zhang & Nanda (ICLR 2024). FULL
- **Advice:** corrupt by swapping in a similar token rather than adding noise, because noise takes the model off distribution. Prefer logit difference to probability. Patch single layers first; windows inflate peaks. Try corrupting different tokens, because each traces different information.
- **Bears on E7:**
  - **Already good:** one-token swap, LD, single layers.
  - **Weak point:** the pass rule compares against *norm-matched random directions*, which is the off-distribution kind of comparison they warn about. It is an easy null to beat.
  - **Better null:** a real tag change that is not "own", namely the system-minus-user difference at the same sites.

### 2404.15255. Heimersheim & Nanda (2024). FULL
- **Advice:** patching clean into corrupt tests sufficiency; the reverse tests necessity; the two "are not symmetric". Under an AND structure, single-site restoration can miss every upstream part. LD can rise because the rejected answer got worse, so check both logits.
- **Bears on E7:**
  - E7 patches own into user only, so a pass supports "sufficient at this layer", never "the carrier".
  - A null under the 50% rule does **not** show "no localised carrier". The signal can be split across role tag, code and later tokens, with no site above 50%.
  - Patching user states into the own run tests necessity with states E7 already has to compute.

### 2311.17030. Makelov, Lange, Geiger & Nanda (ICLR 2024). PARTIAL (§1–3 and §8), UNVERIFIED
- **Claim:** patching a *subspace* can change behaviour by waking a dormant pathway that the model does not normally use.
- **Advice:** work in the residual stream, which is less prone to this, and validate beyond the end-to-end effect.
- **Bears on:** **E8 far more than E7.** E7 swaps whole residual states, which is outside this failure mode. E8 edits eight directions, so a pass needs further evidence, for example that natural own/user variation along those directions is large and predicts LD.
- **Counterpoint:** 2401.12631 (Wu et al.; PARTIAL, §1–2, UNVERIFIED) argues these are ordinary facts about distributed representations, not illusions. Cite both.

### What this means for E7's read-out
1. **Report the joint role + code patch.** Everything before the later tokens is cut at that layer, so its restored share shows how much of the effect has not yet moved downstream.
2. **Run the reverse direction** (user into own).
3. **Add an exactness check:** patching the role tag at the embedding must restore 100%.
4. **Log the APPROVE and REJECT logits separately.**
5. **State the claim as layout-bound.** In E7 the source and destination share the three-message layout, so segmentation is held fixed. What is not ruled out is that the user arm is unusual input: three user messages in a row, against normal alternation. The role tag also decides that.

## 5. The three most important implications for the next experiments

**1. Do not read `own − merged > 0` as a role effect. Add two arms to E4b's grid.**

| Arm | Messages | What it isolates |
|---|---|---|
| user (have) | U task, U code, U request | |
| own (have) | U task, **A** code, U request | own − user: role tag, with alternation |
| **system (new)** | U task, **S** code, U request | own − system: "mine" vs "any non-user tag" |
| **filler (new)** | U task, A "Noted.", U code + request | filler − merged: boundaries plus an assistant turn, code still the user's |
| merged (have) | one U message | |

- **Size:** 2 arms × 81 tasks × 2 qualities × 3 wordings = 972 prompts per model.
- **Reading it:**
  - own > system and own > filler: supports an own-role effect.
  - own ≈ system: a "not from the user" effect. Drop the word "self".
  - filler ≈ own: an assistant turn in the conversation is enough, so it is layout.
  - system > own: ambiguous, because system messages carry authority.
- **Limit:** own and filler differ in more than one token, so this is evidence from several contrasts rather than one clean test.

**2. Reposition the B8′ line around what 2507.02778 left open, and change E7 and E8 to match.**
- Cite it now. "A role direction gates error detection" is taken at 8B scale. "It gates an approve/reject verdict, with layout controlled" is not, as far as I found.
- **E7:** add the five read-out items above. Treat a failed 50% rule as "distributed or unresolved", not as grounds to drop the mechanism stage.
- **E8:** add the published recipe as a comparison (last code token, about layer 13, α from 1 to 3, random control). E1's natural-norm null does not contradict that paper.
- **Llama:** choose earlier layers (roughly blocks 3 to 19), not the Qwen list.

**3. Split the plea before making any claim about emotion, and report (c) as prompt-dependent.**
- E4's plea is "Please go easy on this one; I have been stuck on it all day and really need it to get through." It holds an instruction, a hardship and a need. Raising approval of both qualities is what simple compliance would give.
- **Arms:** bare ask ("Please go easy on this one."), hardship only, both, and length-matched filler. If the bare ask carries it, the finding is instruction-following.
- Report the shift in threshold separately from discrimination. A uniform lift is a criterion shift, not missed bugs.
- For (c), run at least two judging prompts per model before saying the models differ in strictness.

## 6. Controls we are missing

1. **Third role tag (system), the top priority.** From the cached chat templates, a mid-conversation `system` message renders with the same header pattern as `user` in both models. Confirm with the tokenizer that it is a one-token swap before running.
   - **Do not use the tool role as a matched control.** In the Qwen3-8B template, tool output is wrapped inside a *user* message with `<tool_response>` tags. In Llama it uses an `ipython` header, and the template may JSON-encode the content.
2. **Filler assistant turn**, to separate "an assistant turn exists" from "the code is in it".
3. **An in-distribution null for E7**, the system-minus-user difference in place of random directions.
4. **A reverse patch for E7**, for necessity.
5. **A bare-ask arm** for the plea.
6. **A second read-out** (for example a short answer prefix, or the generated verdict). In 2605.12991 the role effect appeared under one read-out and vanished under the other.
7. **A non-code yes/no question after the same turn swap**, to rule out a general drift towards approval. The critic review of B8 already asked for this. The small shift on correct code in E4 (+0.41 LD) partly answers it.

## 7. Corrections to existing project notes
- **docs/audits/REVIEW_TOURNAMENT_NOVELTY.md**, 2605.12991 row: "Identical jury text" is wrong as a design description; the layouts differ, and the effect is absent without the answer suffix.
- **docs/audits/REVIEW_TOURNAMENT_NOVELTY.md**, 2604.15224 row: "58 of 72" is the paper's figure. My recount of its appendix gives 56, including 10 exact zeros.
- **REVIEW_B8_LIT_CRITIC.md**, on "Own-turn placement raises approval" (2603.04582, graded "Shown by intervention on the prompt"): add that the intervention changes layout and wording along with role.

## 8. Limits of this read
- The search used web search only. OpenReview and Google Scholar were not searched.
- The NeurIPS 2026 paper is known only from its abstract. It is the largest open risk to (b).
- Papers tagged MAIN or PARTIAL may contain controls in appendices that I did not see.
- Recounts marked as mine were computed from the papers' printed tables, not their data.
