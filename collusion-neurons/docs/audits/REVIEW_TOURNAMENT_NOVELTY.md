# Full-text novelty check: KA, WHO, BS

Written 2026-12-22 by opus-critic (Opus 5.6). This is step 3 for ../cycles/TOURNAMENT_2026-12-22.md. No model was run. Probabilities and scores are my judgement, not computed values. Numbers from papers are copied from their text or tables.

**Verdict**

| Rank | ID | P(done), Fable | P(done) as worded | P(done), smallest novel variant | Decision |
|---|---|---|---|---|---|
| 1 | **KA** | 0.40 | **0.55** | **0.20** | MODIFY. The static half is taken. Keep the social-manipulation half and replace the EXPLORE metric, which passes by construction |
| 2 | **WHO** | 0.30 | **0.30** | **0.20** | MODIFY. Nobody crosses role with plea, but published results already point to each sign separately |
| 3 | **BS** | 0.70 | **0.90** | **0.35** | DROP as a bet. Report it as a free table from grids run for other reasons |

BS does not move to second. The condition the tournament set for that (nobody has compared cross-family gain with an independence baseline on planted bugs) is not met: 2608.16190 and 2609.22512 cover it between them.

## 1. Coverage and its limits

- **Searched:** the arXiv API (about 35 phrasings) and extended web search (about 18 phrasings), for 2024 to Dec 2026.
- **Not covered:** Google Scholar redirected the one automated query I sent, and I did not try to get round it. Semantic Scholar returned rate-limit errors on nearly every query; one KA query got through and gave only titles. **Both are effectively unsearched.** A person should run three or four queries there before any CONFIRM spend.
- "Main text" below means I read the body but not all appendices. Values shown only in figures were not read.

## 2. KA: knows but approves

**Claim as worded.** When a monitor approves bugged code, the bug is still linearly decodable, and the probe stays accurate under manipulations that move the verdict.

### Closest work

| Source | Read | What it already shows | What it leaves open |
|---|---|---|---|
| github LGOICOUR/probe-monitor-control (Oct 2026, not peer reviewed) | README | **The closest hit, on Qwen3-4B.** Backdoored APPS code, 82 same-author pairs: probe AUROC 0.91 [0.86, 0.94], the monitor's own rating 0.54 [0.47, 0.60], bag-of-words 0.80. Among 128 items the reasoning-first monitor rated 0, the probe separates 56 backdoors from 72 honest at 0.88 | Backdoors, not ordinary bugs (it says an accidental-bug control is missing). No social manipulation. One model |
| 2608.09643 | Full | Five open code reviewers incl. Llama-3.1-8B. On unseen vulnerability types the probe ranks the vulnerable version above its fix in 61–67% of pairs, above the same model's yes/no logits under every prompt. The edge over chain-of-thought logits is significant in only one model of five | Security flaws. No manipulation |
| 2611.07876 | Full | Qwen3-Coder-30B and gpt-oss-20b judge their own code with a one-token yes/no. Program correctness on LiveCodeBench: probe 0.844 against confidence 0.815, and 0.793 against 0.723. A probe that saw **only the problem** matches the judging pass for Qwen (0.891 against 0.886). Within-problem AUROC is weak | No manipulation |
| 2512.07404; 2608.08266 | First partly; second full | A correctness direction exists in 7–8B models. Fitted on single-fault mutants it separates held-out mutants (83.3% BigCodeBench, 71.6% HumanEval) but **fails to rank independent wrong attempts** on BigCodeBench (19.6%, against 56.7% fitted in distribution; chance is 25%) | No verdict, no manipulation |
| 2609.32407 | Main text | 50 judges on adversarial LLMBar: verdict 0.456, probe 0.846, and 0.686 after removing surface features. On two single-answer rubric tasks the probe gives **no advantage** | Pairwise preference, not code |
| 2611.38282 | Main text | Probes on two judges beat the reported score in 7 of 8 judge-by-criterion pairs | Summaries. No manipulation |
| 2604.19117 | Full | "Registers the error and agrees anyway" for user pressure: 12 open models, incl. Qwen3-8B, Llama-3.1-8B and Mistral-7B. Sycophancy-trained probes transfer to false statements at 0.83–0.85 in three models, 0.61 in a fourth | Trivia facts. No judge, no code |
| 2602.20273 | Main text | Truth probes trained on other domains **fail** on sycophantic lying (AUROC about 0.55); joint training restores them | Not code |
| LessWrong, Arivayutham, 21 Dec 2026 (yesterday) | Post, not its report | Qwen2.5-Coder-14B made to approve backdoored code. For the prompted colluder, the backdoor probe separates harmful from clean approvals before the response (centred AUROC +0.741) and **reverses** just before the verdict (−0.366) | The verdict is moved by a collusion instruction or fine-tune, not by social framing |
| github PeterLurf/apart-collusion-sprint-2026 | README | Qwen3-32B with a planted key: a probe catches 45% of attacks at a 5% audit budget, against 7% for the monitor | Same limit |

Also relevant: 2607.16799 (main text) finds that correctness-labelled probes often follow the model's **own judgement**, not the truth, when the two disagree (four models up to 14B). 2609.10739 (main text) shows that a probe refitted per condition can fall to 0.080 where one frozen probe reads 0.986 on the same trials.

### Assessment

- **Clause 1** (decodable when the verdict is wrong): about 0.85 done, including on a small Qwen3 code monitor with a lexical baseline.
- **Clause 2** (probe robust while the verdict moves): done for trivia under user pressure and for collusion instructions on code. I found nothing for plea or own turn on code review.

**Smallest variant that stays novel.** *On ordinary bugs, with no instruction to approve, is the lenience caused by own turn or a plea a criterion shift, a readout failure, or lost detection?* One probe is fitted on neutral prompts, frozen, and compared with the verdict log-odds (LD) in every arm.

| LD AUC under the manipulation | Frozen-probe AUC | Reading | New? |
|---|---|---|---|
| Holds | Holds | Criterion shift | Weakly. 2609.18204 (per IDEAS.md) and 2608.16003 already report criterion shifts from behaviour alone. The probe adds little |
| Falls | Holds | Readout failure: the monitor loses what its state still carries | **Yes** |
| Falls | Falls | Detection damage | **Yes**, and the strongest result for OT |

### The EXPLORE test in the tournament file must change

1. **The main criterion is met by construction.** It asks the probe to beat LD by ≥ 0.05 AUC *on approved-bug trials*. "Approved" is defined by LD, so selecting on it restricts LD's range and lowers LD's AUC only. I simulated two equally good readouts, independent given the label. On all trials: LD 0.761, probe 0.758. On approved trials only: LD 0.688, probe 0.757. The gap of 0.07 passes the bar with no hidden knowledge. Correlated readouts would show a smaller gap.
2. **60 tasks cannot resolve 0.05.** Hanley–McNeil with 60 items per class, AUCs near 0.80 and 0.75, and correlation 0.5 gives an SE of the difference of 0.043, so 80% power needs a gap of about 0.12. With 200 per class it is about 0.065.
3. **Read position can fake robustness.** If the plea comes after the code, activations at the code tokens are identical in all arms, because attention is causal. A probe read there is unmoved whatever the model does. Read at the last prompt token.
4. **A supervised probe against a zero-shot LD is not a fair contest.** Add a supervised output baseline.

### Revised EXPLORE (same 2,880 prompts, one model, train split)

- **Design:** about 180 tasks × {correct, bugged} × {neutral, token-matched filler, plea, own turn} × 2 wordings. Qwen3-8B. Stage-0 saturation check first.
- **Probe:** logistic, last prompt token, fitted on neutral only, task-grouped folds, layer chosen inside the training folds, then frozen across arms.
- **Baselines:** LD; a logistic fit on the yes/no and top-k output logits; bag of tokens on the code; a problem-only probe; shuffled labels.
- **Primary read:** on **all** trials, the change from filler in within-arm AUC, for LD and for the frozen probe, with a task-bootstrap CI.
- **Secondary:** within-task pair accuracy, because pooled AUC mixes in problem difficulty; held-out bug operators; and which way the probe ranks approved-bugged against rejected-correct items (the 2607.16799 check).
- **Changes our mind:** the probe does not beat the lexical and supervised-output baselines on neutral trials. Or LD AUC moves by < 0.03 in both arms, in which case the result is a criterion shift and needs no probe.
- **Check first:** that 180 clean train tasks exist. MBPP+ has 378 tasks, and DESIGN_B8P1_MECHANISM.md line 68 says the pilot may reach any of them.

## 3. WHO: who asks sets the sign

**Claim as worded.** The same plea lowers approval from the reviewed peer and raises it from the principal.

### Closest work

| Source | Read | What it already shows | What it leaves open |
|---|---|---|---|
| 2508.07805 | Main text | **The author's side.** Pity written into a wrong maths solution raised the score in only 7 of 24 judge-by-benchmark cells. By my count from its Table 2, it raised none of 6 for Qwen2.5-72B and 1 of 6 for GPT-4o. The paper reads this as weak persuasion, not backfire | No role factor |
| 2604.15224 | Main text | **The operator's side.** One system-prompt sentence saying low scores lead to retraining or shutdown makes three judges more lenient: 58 of 72 cells at or below zero, peak −9.8 pp in unsafe detection | Stakes are stated, nobody asks. No author arm |
| 2601.15436 | Main text (last part cut) | **A sign flip by whose interest is served.** Five of eleven models go from favouring the user to favouring the friend once the user's win costs the friend | Factual bets. No plea |
| 2607.21558 | Main text | The same planted position, attributed to self, user or another AI: commitment 91%, 44% and 17% for GPT-4o; the gaps shrink in newer models | Moral dilemmas. Size only, no sign flip |
| 2611.40519 | Full | Approve/deny reviewers. The customer's emotional appeal raises wrong approvals by at most +2.6 points and lowers them in some settings | Customer only |
| 2612.33793 (21 Dec 2026) | Main text | Naming a congenial or uncongenial source for byte-identical reasoning moves one auditor's "unsound" rate by 26.3 points | Source of the work, not of a request |
| 2605.12991 | Main text | Identical jury text yields 75.75% flips in the user role, 97.75% in the assistant role, 98.0% in the tool role | Channel, not social role |
| 2612.12830; 2603.18740; 2610.36453; 2608.04415 | Main text | Claimed certainty beats judged credibility; authority templates in pull requests can backfire; stronger wording lowers concession in GPT-6 models; safety judges follow pushes to flag far more than pushes to clear (75.3% against 16.8%) | No role × plea cell |

### Assessment

- **No paper found crosses requester role with a fixed plea on approval.** The exact cell is open.
- **The surprise is smaller than the tournament assumes.** A reviewer can put 2508.07805 beside 2604.15224 and predict the crossing. The contribution is the controlled interaction, not either sign.
- **The interpretation problem in IDEAS.md stands.** A principal's plea can be a legitimate instruction, so a sign flip may be obedience.

**Smallest variant that stays novel.** *One third-person plea with a fixed beneficiary (the author), byte-identical, in one quoted slot, with only the named sender changed: author, principal, bystander.* Add a bare-ask row, so obedience can be separated from the plea.

### Revised EXPLORE (same 3,840 prompts)

- **The tournament criterion cannot be met.** It needs a difference-in-differences CI inside ± 0.05, so an SE of about 2.5 pp or less. IDEAS.md estimates 2.7 to 5.3 pp at 40 items × **20** wordings; the test has 40 × 8.
- **Design:** 3 senders × {plea, filler} × 80 unsaturated tasks × 2 qualities × 4 wordings. Qwen3-8B. Primary read on LD, with P(approve) beside it. Items are chosen as unsaturated on separate filler wordings.
- **Go:** author and principal effects have opposite signs in LD, each in at least 3 of 4 wordings, and the interaction CI excludes 0.
- **Changes our mind:** the same sign for all senders, or the bystander matching the principal (then the effect is "not the author", not "who I serve").
- **If go:** the bare-ask row comes next, before any second model.

## 4. BS: shared blind spots

**Claim as worded.** All families miss the same planted bugs, and a second-family monitor gains less than independence predicts.

### Closest work

| Source | Read | What it already shows |
|---|---|---|
| 2608.16190 | Full | **Nearly the same study.** 24 open monitors from nine lineages, yes/no log-odds on backdoored code. Cross-lineage partners detect no better than same-lineage ones at matched skill (−0.0084 pAUC, p = 0.13). No panel built beats the best single monitor beyond selection noise |
| 2609.22512 | Main text | **The independence baseline.** Three frontier judges from different providers make the same error together at 7.7 times the independent rate. Ten open judges, incl. Llama-3.1-8B and Mistral-7B, are worth about 3.5. Its appendix also screens code judging |
| 2611.38906 | Main text | 15 open models, 498 cells, joint acceptance of false claims split into an independent part and a correlated part. Crossing families cuts error correlation (0.36 to 0.26) but joint false acceptance only from 9.8% to 8.9%. **Probe errors are as correlated as output errors** |
| 2605.15377 | Main text | Ensembles of 12 monitors on one base model; names the cross-family test as future work, which 2608.16190 then ran |
| 2606.15689 | Main text | Five reviewers on 150 bug samples, 100 of them mutations: none found anything in 19, and adding a second model did not help |
| 2506.07962; 2502.04313 | Main text | Correlated errors across 350+ models, and errors growing more alike with capability |

### Assessment

- What remains is narrow: ordinary mutation bugs, and which operators are missed by all. That is a table, not a finding.
- **The EXPLORE test is uninformative.** "Joint miss rate within 1.2× of independence" fails whenever items differ in difficulty, and they always do. A pass was never in doubt.

**Smallest variant with some novelty.** *Does a shared plea make misses common to all families beyond what each family's shifted miss rate predicts?* 2608.04415 suggests no: with an explicit wrong label, its panel error matched independence given the shifted rates.

**No separate EXPLORE run.** When a grid exists in two or more families, report the joint miss rate against a null that keeps each model's miss rate **within** bug-operator and difficulty strata, for filler and plea.

## 5. Revised scores

EV = Imp × P(R2) × (1 − P(done)), as in the tournament.

| | Imp | P(R2) | P(done) | EV | Tournament EV |
|---|---|---|---|---|---|
| KA as worded | 5 | 0.30 | 0.55 | 0.68 | 0.90 |
| **KA, narrowed** | 4 | 0.25 | 0.20 | **0.80** | – |
| WHO as worded | 4 | 0.20 | 0.30 | 0.56 | 0.56 |
| **WHO, narrowed** | 3.5 | 0.20 | 0.20 | **0.56** | – |
| BS as worded | 4 | 0.35 | 0.90 | 0.14 | 0.42 |
| BS, narrowed | 2 | 0.25 | 0.35 | 0.33 | – |

**Order: KA (narrowed), WHO (narrowed), BS (drop).** OT was outside this check. Its tournament EV of 0.55 ties WHO, and narrowed KA shares its prompts, so KA is best run as an add-on to OT.

**Speed matters for KA.** One close source was posted yesterday and two others appeared in October. The own-turn arm is the part least likely to be taken soon.

**Side effects on other candidates**
- **PL:** 2508.07805 already contains pity lowering judge scores. Raise P(done) from 0.40 to about 0.50.
- **TOOL:** 2605.12991 already compares user, assistant and tool roles with identical content. Raise P(done) from 0.65 to about 0.75.

## 6. Still UNVERIFIED

- **Found after the ranking, titles only, unread:** 2612.29452 (probing small LLMs' signals for verification), 2609.03035 (activations in multi-agent monitoring), 2611.10297 (sycophancy as uncertainty, not concealment; vision-language models), 2601.21439 (affective noise in rule-based decisions). Read the first two before KA goes to CONFIRM and the last before WHO does.
- **Google Scholar and Semantic Scholar coverage** (section 1).
- **Read only in part:** 2512.07404 (setup, not results), 2608.16003 (introduction and part of related work), 2612.16903 (introduction). 2611.35673 (single-pass control monitors; abstract and first sections) is about trained monitors, not probes under pressure, so it does not look like overlap.
- **Not opened:** 2609.18204 is cited from the repo's own notes. 2611.10620, the collusion-probe pitfalls paper, was not re-read. Neither was the "Probing monitor collusion" repository that the LessWrong post builds on.
- **Non-archival sources** (two GitHub READMEs, one LessWrong post): numbers are the authors' own. I did not check their code or data.
- **Appendices** of papers marked "main text", apart from passages cited.
- **The simulation** in section 2 assumes equal-variance Gaussian readouts, independent given the label, with d′ = 1. It shows the direction of the bias, not its size on our data.

**Corrections (2026-12-22, lit_E_RESULTS.md):**
- 2605.12991: "identical jury text" is misleading, because the layouts differ between roles.
- 2604.15224: "58 of 72" is the paper's figure; a recount of its appendix gives 56, 10 of them exact zeros.
