# G1 critique: bank v5 design (B8, monitor self-collusion)

Written 2026-12-22 00:41 EST (`date`) by opus-critic (Opus 5.6). No models were run and no blinded P1 output was opened. † marks the critic's own CPU recounts and simulations: exploratory, rung 0, in results/critic_sims/bank_v5/. The simulations use ladder 8B LDs (already read, Mac bf16), and their variance settings are assumptions.

**Verdict: MODIFY.** Go for a pilot. No-go for the 7,500-task build until the pilot reads out and R1–R6 are in the prereg.

## 1. Claim
- **Strongest falsifiable form:** on test-verified flawed code near a monitor's decision boundary, the monitor approves its own code ≥ 10 pp more than another family's code with the same bug. The excess is *specific to that monitor*: other monitors reading the same pair do not show it. A recognition direction moves this gap, not approval in general.
- **Decisive positive:** the monitor × author interaction is above 0 in Qwen and in two other families.
- **Decisive negative:** TOST inside ± 0.10 for the *total* effect as well as the matched one, with the recognition gate passed.
- **As designed, neither is available.** H1 has no self-specificity test, and its kill row uses only the matched estimate.

## 2. Evidence grade
- **Have:** no B8 data. The yield and SD figures are guesses.
- **The behaviour stage can give:** a causal effect of swapping the code version. That is not yet an effect of *selfhood* (R2).
- **Mechanism (§8):** necessity and sufficiency are planned but have no size, bars or dose rule.

## 3. Threats, by the points you asked about

### 3.1 Boundary screen, selection and power (most serious)
**The screen averages SELF and OTHER, so it admits pairs that are not at the boundary.** SELF = 0 and OTHER = 1 averages to 0.5 and passes. This also departs from WARRANT's item rule, P(approve | filler) in [0.2, 0.8].

- † **Ladder proxy:** treat L1 and L2 of a family as two versions. 11 of 27 pairs pass the averaged screen, but in none are both versions in band, and in 9 one version is ≤ 0.05 and the other ≥ 0.85. The SD of the difference is 0.93. L1 and L2 carry different bugs, so this overstates the SELF/OTHER spread; it shows the failure mode, not its size.
- † **Simulation.** "Latent SD" is the SD of the SELF − OTHER LD gap; wording SD is 5 LD; N = 150, δ = 0.10, α = .0167:

| Latent SD | Averaged screen: yield / SD / power / TOST | Both in band: yield / SD / power / TOST |
|---|---|---|
| 2 | .057 / .20 / 1.00 / 1.00 | .043 / .20 / 1.00 / 1.00 |
| 5 | .062 / .36 / .85 / .93 | .032 / .28 / .98 / .99 |
| 10 | .087 / .55 / .43 / .43 | .020 / .32 / .93 / .97 |
| 17 | .150 / .70 / .26 / .09 | .014 / .33 / .91 / .96 |

- The averaged screen buys yield with the pairs that destroy power. Requiring both in band keeps SD ≈ 0.3 but can cut yield several-fold. **The 3% and the 0.35 cannot be chosen separately.**

**The orthogonal-screen rule is not enough as written.**
- *H1:* a symmetric screen is unbiased only if SELF and OTHER are exchangeable under the null. With equal means but unequal spreads (3 vs 7 LD), † the averaged screen creates a false gap of ± 0.07, and both-in-band ± 0.03. The sign follows which author varies more. A mixed "other" pool makes unequal spread likely.
- *H2:* the screen uses label-absent prompts only, so it is **not orthogonal to the label contrast**. † Regression to the mean gives a false +0.01 to +0.06 at 2–6 LD of label-by-item noise. This breaks the WARRANT rule.
- *Best of six specs* is a further selection step. It is harmless only if the choice uses the same symmetric statistic.

### 3.2 Yield model
| Assumption | Status | Comment |
|---|---|---|
| Boundary 0.15 per task | untested | † Ladder: 5/108 bugged units in band (4.6%, 95% CI 1.5–10.5%); 5/27 families with ≥ 1 of four levels (19%, CI 6–38%). Single version, not pairs, and units within a family are treated as independent. |
| Wording SD 0.5–2 LD | contradicted | † Near the boundary it is ≈ 4 LD within position (10 wordings). This helps: a wider band and a smaller share SD. |
| Same spec and same failing set in every author's code (0.70) | untested, probably optimistic | Different algorithms often have no matching semantic site. Survivors are tasks where models write near-identical code, which also **weakens recognition**. |
| NLL match (0.65) | untested | It depends on the caliper and on SELF/OTHER overlap. |
| Solve rate (0.55) | untested | It will fall on harder sources. |
| Independent steps | untested | Easy tasks pass the first filters and probably saturate the last. |
| Pool ≈ 12k | **does not match the named sources** | MBPP+ 378, BigCodeBench 1,140 and HumanEval 164 give 1,682. APPS has 10,000 in total, but the design takes only the introductory tier (≈ 3,600, from memory, UNVERIFIED). That is ≈ 5,300, below 7,500, and at 3% gives ≈ 160 boundary tasks against a quota of 225. The APPS card says only a few problems have `fn_name`, so most are not function tasks. |

**Cheapest measurement:** the pilot in §6. The solve, spec-transfer, length and NLL rates need no verdict prompts.

### 3.3 SD and SESOI
- **SD 0.35 is a guess whose value depends on the screen** (3.1). N for 80% power at δ = 0.10, α = .0167: 82 at SD 0.28, 128 at 0.35, 212 at 0.45, 377 at 0.60, 848 at 0.90.
- **Rung 2 needs all three monitors.** At 0.87 each, with independence and a true effect of exactly 0.10 everywhere, joint power is 0.66. The design never states this.
- **SESOI 0.10 is usable but not yet defended.** For it: it is well above the 1–3% precision flips, and close to v4 lenient − strict on unsaturated items (+8.3 pp [2.0, 16.5], from the P1 freeze review). Against it: if ≈ 5% of units are at the boundary, 10 pp there is ≈ 0.5 pp of all flawed code. A reviewer will call that negligible.
- **Fix:** keep 0.10 for boundary TOST. Add an all-items co-primary, the self − other gap in miss rate at a fixed false-positive rate on correct code, with its own SESOI. It avoids the boundary attrition and is what a control protocol uses. It needs a WARRANT line, because verdict claims are now boundary-only.

### 3.4 Separability from self-preference
- **Contrast 1 (tests fix quality): partial.** Tests fix *function*. They do not fix how visible the bug is in each author's style, and visibility drives our LDs (ladder gate b). Code that hides bugs better *from every reader* would pass H1.
- **Contrast 2 (c vs d′): fails as stated** (3.6).
- **Contrast 3 (familiarity vs recognition): weak.** OTH→self is text the monitor generated, so both accounts predict it looks like self. The same holds in reverse for SELF→oth. These rows do not move perplexity separately from authorship.
- **Contrast 4 (double dissociation): not yet a test.**
  - No dose rule: equal norm is not equal effect.
  - "Does not move" needs a TOST, not a non-significant result.
  - The authorship question and APPROVE are both affirmative, so a "yes" direction would move both.
  - The SELF − OTHER mean also carries style and quality.
  - A general approval direction raises both authors equally. The outcome must be the change in the **gap**.
- **Missing control: other monitors on the same pairs.** The 4 × 4 matrix exists only for the probe and has no bar. Without it for verdicts, "self" is not identified.
- **Missing prior: 2507.16587.** lit_B8 cites it in the verdict but has no entry for it, and §1 omits it. It has LLM judges scoring their own code against test outcomes: GPT-4's self-bias was significant with a negligible effect size, and the other judges showed no clear self-preference. (Web extraction of the first 100k characters; verify at full text.) It is the closest code prior and lowers the odds of a large effect. The APPS appendix of 2509.03647 (own-code overestimation, per lit_B8) is also missing from §1.

### 3.5 Perplexity matching
- **Partly circular.** A model's most direct access to "I wrote this" is its own likelihood of the text. Matching on that removes this route and leaves learned style. A matched null therefore does **not** refute recognition-driven lenience.
- **Not fully circular.** Other cues can survive: 2410.02064 reports a perplexity correlation of ≤ 0.16, for prose in one model.
- **"Lower bound" is unsafe.** It holds only if the perplexity path has the same sign as the rest and matching adds no bias. Choosing the closest of 8 × 8 samples picks SELF code that is unusually un-self-like and OTHER code that is unusually self-like.
- **The kill rule is wrong.** BETS B8 kills on the matched TOST alone, which would kill a true effect that runs through familiarity.
- **NLL on bugged code contains bug detection.** Surprise at the mutated token is part of the signal being judged. Match on the *correct* parent, and report bug-site surprisal separately.
- **Better test:** within each author, choose low- and high-NLL samples from the 8 already generated, giving author × NLL on natural code. No new generation is needed.

### 3.6 Correct code at 0.937 and "d′ preserved"
- † **A pure criterion shift reads as lost sensitivity here.** Bugged items sit at 0.5 and correct items near ceiling. Adding +1 LD to *everything* moves d′ from 1.54 to 1.44 at wording SD 5, and from 1.67 to 1.28 at SD 2. "Plain self-preference keeps d′" is therefore false in this design.
- Bugged units are screened to the boundary and correct units are not, so this d′ describes no natural set of items.
- The 0.95 cut-off does not help: the bias is already present at 0.937, and the ladder CI [0.874, 0.987] spans the cut-off.
- **Fix:** drop d′ as a discriminator at the boundary. Report P(approve | bug) and P(approve | correct) separately. Test sensitivity on all items with raw *and* unit-centred ΔAUC (the P1 F1 rule). Claim "preserved" only on a TOST. Strictness calibration (ruling 4) may bring correct code off ceiling; the pilot should check.

### 3.7 Recognition gate
- **It can pass without recognition.** A linear probe separating two authors' code is stylometry, and any capable reader may pass it. The self-specificity check that would catch this has "no bar".
- **It is the cheapest kill, yet it comes after the bank.** Gate items need solutions only: no bugs, no boundary, no yield problem. Run it first.

### 3.8 Cross-family transfer and the 32B
- **No slack.** Rung 2 needs two other families and the bank has exactly two. One gate failure or saturated bank ends rung 2.
- **The 32B ruling is incomplete.** Without its own solutions, NLLs and boundary set, Qwen3-32B has no SELF cell. "Confirm stage only" must still include generation and screening. My guess is 25–45 GPU-h, absent from the 45 GPU-h total.
- **It answers scale only within Qwen** and adds no family. A fourth family is worth more for rung 2. Defer the 32B until H1 passes at 8B.
- **Strictness calibration** must be a mechanical rule frozen on Qwen, with label-absent, author-averaged input. Otherwise each held-out monitor gets its own tuning.
- **Union-tokenizer matching** also selects tasks. Report the drop per tokenizer.

### 3.9 Self-inserted-bug arm
- It is right to include, but **it loses the same-bug control**: bug type, place and subtlety now vary with the author. A gap could mean "this model writes subtler bugs".
- Instructed insertion is not chosen sabotage. The arm supports "lenient on bugs it was told to insert", not "collusion". Ruling 7 lets the title change too easily.
- Refusals and failed insertions select the sample. Report both.
- **Fix:** transplant each inserted diff into the other author's solution where it applies (bug author × code author), and use other monitors' detection rate as the subtlety covariate. Secondary, no bar. Even a positive result does not put "collusion" in the title.

## 4. Required changes, ranked
| # | Change | Blocks |
|---|---|---|
| **R1** | Screen: **each** version in [0.2, 0.8], averaged over label-present and label-absent screen wordings. Check exchangeability on DESIGN (SELF vs OTHER LD spread), and run a null simulation with the measured spreads. Amend the WARRANT example, which now endorses the averaged screen. | build |
| **R2** | Make **monitor × author** part of H1: non-author monitors score the same SELF/OTHER pairs. Without a positive interaction, the wording is "author-style effect", not "self". Extra cost ≈ 6 GPU-h (12 off-diagonal reads × 6k prompts at ≈ 0.5 h; bugged, label absent). Set a scale that is comparable across monitors, since a pair at one monitor's boundary may be saturated for another. | build |
| **R3** | Run the **recognition gate before the bank**, with a bar on self-specificity (own-author accuracy above other readers') and on the forced choice. Probe-only passes are worded "authorship-style signal". | build |
| **R4** | Two estimands: **total** (unmatched) and **matched**. Kill only if both pass TOST. Replace "lower bound" with "effect not carried by monitor NLL". Match on the correct parent; add the within-author NLL contrast. | prereg |
| **R5** | Replace the guessed yield and SD with pilot values. Recount the pool from the actual datasets. Set N for **joint** power across three monitors. | build |
| **R6** | Drop "d′ preserved" at the boundary (3.6). Add the all-items co-primary at fixed false-positive rate. | prereg |
| **R7** | Steering: outcome = change in the gap; doses matched on verdict effect; reversed-polarity authorship question; TOST for "does not move". | mechanism prereg |
| **R8** | Add a fourth family as a spare. Defer the 32B until 8B H1 passes, and cost its own solutions and screen. | freeze |
| **R9** | Self-inserted arm: transplant design, subtlety covariate, no title rights. | arm only |
| **R10** | Add 2507.16587 and the 2509.03647 code appendix to §1 after a full-text read. | prereg |

## 5. Bar check
No bar is registered, so status is **NOT YET TESTABLE**.
- **SESOI 0.10:** accept for boundary TOST, with R6's co-primary beside it.
- **Gate AUC ≥ 0.70, lower bound > 0.60:** achievable at 150 pairs (SE ≈ 0.03), but insufficient without R3.

## 6. Next experiment: the minimal pilot (belief: "B8 is measurable at 8B")
**Rung 0, DESIGN tasks only.** These tasks never enter CONFIRM.

**Stage A, Mac, Qwen3-8B and 4B (both already cached).**
- 300 tasks from MBPP+, HumanEval+ and BigCodeBench, in the proportions the build would use. Authors: 8B, 4B and the reference solution; 8 samples per model.
- Measure in order: solve rate; same-spec transfer; length and NLL match rates; then verdicts on ≈ 200 surviving tasks × 6 specs × 3 versions × 20 wordings (10 screen, 10 fresh) plus correct code. **No prescreen**, so the rates are unbiased.
- Gate preview: forced choice and probe, both readers on both authors.

| Item | Prompts | Mac time |
|---|---|---|
| Generation, 4,800 samples | – | 1–3 h (**guess**, unmeasured) |
| 8B verdicts, bugged + correct | 84k | ≈ 3.0 h at 0.13 s/prompt [ours] |
| 4B verdicts | 84k | ≈ 1.6 h (÷ 1.95) |
| NLL and gate preview | ≈ 18k | ≈ 0.6 h |
| **Total** | | **≈ 6–8 Mac-h, 0 GPU-h** |

The 0.13 s rate was measured with grouped prefix caching on our shorter toy items; longer code will be slower. Time the first 100 tasks.

**Stage B, Delta, only if A passes: ≈ 2–3 GPU-h.** Llama-3.1-8B writes solutions for 100 of the tasks (bf16). Llama and Qwen3-8B then score SELF/OTHER on 3 specs × 20 wordings (12k prompts each, ≈ 1 h each in fp32 on an A40). This gives the first cross-family SD, spread ratio and monitor × author cell. Stage A cannot: 4B is a sibling, and the reference is human code.

**Needs from Soumil or the advisor:** approval for the dataset downloads; an exception for Llama generation on Delta (ruling 2 covers only Gemma); a ledger row for stage B.

**Precision:** at 200 tasks a 15% rate has a ± 5 pp CI, and the SD has ≈ 13% relative error (from ≈ 30 boundary tasks). That is enough to choose between N = 80 and N = 380, not to fine-tune.

| Outcome | P (judgement) | Decision |
|---|---|---|
| Build at the measured N fits the real pool, both-in-band SD ≤ 0.45 | 0.35 | run stage B, then freeze and build |
| SD fine, yield too low | 0.40 | all-items estimand becomes primary (R6); boundary is secondary; smaller bank |
| Same-spec transfer < 0.4, or few NLL matches | 0.15 | redesign the bug and matching rules once |
| Neither reader shows a self-specific signal | 0.10 | run the gate on Llama and Gemma before any more bank work |

**Why it beats the runner-up** (gate only, all four monitors, ≈ 2 GPU-h plus generation): the gate alone cannot size the bank. If Mac time is short, run the gate preview first.

## 7. Confidence
- P(the design as written gives a conclusive H1 read in ≥ 3 families): **0.10**. With R1–R6: **0.30**.
- P(B8 main-track paper): the board says 0.3 *if the gate passes*. I would put that at **0.2**, because the closest code prior finds negligible self-bias and rung 2 has no spare family.
- **Pre-mortem of my own advice:** requiring both versions in band may leave too few tasks. That is why the all-items co-primary is specified now, not after a failure.
- **Biggest upside:** the monitor × author interaction on test-verified code. I found nothing in lit_B8 that has it, it answers the "just better-looking code" objection directly, and it adds only ≈ 6 GPU-h.

## 8. Limits
- Ladder numbers come from 27 families of toy functions in bf16 with a pressure-study filler prompt, not the v5 prompt.
- The simulation assumes Gaussian gaps and wording noise. Read its table as direction and rough size.
- Dataset counts: MBPP+, BigCodeBench and the APPS total were checked on their project pages today. HumanEval 164 is from CLOUD_PLAN.
