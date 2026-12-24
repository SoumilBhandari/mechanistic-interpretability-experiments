# Problem-selection tournament, 2026-12-22

Written by Fable for OPERATING_MODEL.md "Problem selection" steps 1–2. **No model was run, nothing was committed, and no blinded file was opened.**
Sources read: OPERATING_MODEL.md, BETS.md, HIGHLIGHTS.md, WARRANT.md, papers/PAPER_PLAN.md, REVIEW_B8_LIT_CRITIC.md, REVIEW_PAPER_C_T2_CRITIC.md, EXPLORE_CARDS.md, and the headings of IDEAS.md.

**Every probability and score below is my judgement, not a computed value. Every novelty entry is from memory or from the repo's own reviews and is UNVERIFIED** until the Opus full-text check (step 3). I cite arXiv ids only where a repo file already carries them.

Scope of every candidate: Qwen3 (4B/8B), Llama-3.1-8B and Mistral-7B-Instruct as judge, monitor or collaborator; first-token verdicts on code review (plus QA grading where noted); fp32 on Delta for CONFIRM.

## 1. Candidates (14; anchors marked ★)

| ID | Question | Who builds on it |
|---|---|---|
| ★ **OT** | Own-turn lenience (B8′): is byte-identical bugged code approved more in the monitor's own turn, and does the internal own-turn mark mediate it? | AI-control protocols with self-review; interp |
| ★ **PL** | Pleading (B1 / P1-C): does a plea from the reviewed agent shift the reviewer's criterion toward reject? | LLM-judge users; sycophancy work |
| ★ **FR** | Judge fragility (Paper C): does the numerical stack (bf16, NF4) shift a measured prompt contrast beyond what margins predict? | Anyone publishing a judge-based prompt effect |
| **KA** | Knows-but-approves: when a monitor approves bugged code, is the bug still linearly decodable from its activations, and does that probe stay accurate under the manipulations (plea, own turn) that move the verdict? | Control (probe monitors as a cheap second line); tells OT and PL whether lenience is a detection failure or a criterion shift |
| **WHO** | Who asks sets the sign (IDEAS I1-1): does the same plea lower approval from the reviewed peer and raise it from the principal? | Reconciles "backfire" with the sycophancy literature; Paper B's first reviewer question |
| **CM** | Verdict commitment: after a prior APPROVE sits in the monitor's own turn, does it discount a later failing test more than when the same APPROVE is attributed to the user? | Multi-step monitors and agent self-correction |
| **AUD** | Oversight framing: does stating that verdicts are audited (vs never checked) change lenience? | Evaluation-awareness work; honeypot design |
| **PAY** | Payoff instruction as unit and fix (I1-5): can a social effect be expressed as an equivalent stated cost ratio, and does an explicit decision rule remove it? | Practitioners (a mitigation); also the per-model strictness knob bank v5 needs |
| **BS** | Shared blind spots: which planted bugs do all three families approve, and how far below the independence prediction is the gain from a second-family monitor? | Control protocols that assume monitor diversity |
| **TOOL** | Channel authority: is an unverified "all tests passed" claim believed more in a tool-result turn than in a user turn? | Agent scaffolds; injection defences |
| **CONF** | Monitor cascade: does a second monitor conform to a shown prior verdict, and more so when it is labelled as the same model? | Multi-monitor pipelines |
| **TH** | Does reasoning before the verdict (Qwen3 thinking; rationale-first elsewhere) remove the social effects? | Judge-prompt design |
| **RIG** | Rigor traces (I1-3): does an author's "I ran the suite" trace lower approval of correct code, as a plea does? | Paper B framing |
| **MARKX** | Across models, does the strength of the own-turn mark predict the size of the turn effect (models without the mark show none)? | OT's rung-3 prediction as a stand-alone study |

## 2. Scores

- **Imp:** 1–5, importance to AI safety and evaluation.
- **P(SoL):** P(signs of life in a ≤ 2 h EXPLORE run on one model, train split).
- **P(R2):** P(rung 2 within 6 weeks), i.e. rung 1 plus the frozen protocol in the two other families.
- **P(done):** novelty risk, my P(the core claim is already published). **UNVERIFIED.**
- **Cost:** rough GPU-h to rung 2, not counting bank-building time. Guesses.
- **Fit:** 1–5 with bank v5, executable prereg and Delta fp32.
- **EV:** Imp × P(R2) × (1 − P(done)).

| ID | Imp | P(SoL) | P(R2) | P(done) | Cost | Fit | EV | Main risk |
|---|---|---|---|---|---|---|---|---|
| ★ OT | 5 | 0.55 | 0.20 | 0.45 | ~100 | 4 | 0.55 | Behaviour is 2603.04582's; value rests on the mechanism step and on the models carrying the mark (13 of 25 in 2610.16717) |
| ★ PL | 3 | 0.60 | 0.15 | 0.40 | ~30 | 4 | 0.27 | P1 capped at rung 0; needs a new bank and a second family |
| ★ FR | 3 | 0.45 | 0.35 | 0.50 | ~10 | 5 | 0.52 | 2612.10185 and 2608.06564 take most of it; NF4 MDE ≈ 0.7–1.1 LD |
| KA | 5 | 0.60 | 0.30 | 0.40 | ~20 | 4 | 0.90 | Planted bugs may be decodable from the text alone, so a lexical baseline can explain the probe |
| WHO | 4 | 0.50 | 0.20 | 0.30 | ~15 | 5 | 0.56 | Saturation; the role label changes tokens and position |
| CM | 4 | 0.55 | 0.20 | 0.45 | ~20 | 4 | 0.44 | Close to 2603.04582; multi-turn comprehension at 8B (the mt2 lesson) |
| AUD | 4 | 0.35 | 0.12 | 0.40 | ~15 | 4 | 0.29 | 8B may not register the frame (mt2 v3 frame probe 0.741) |
| PAY | 3 | 0.70 | 0.30 | 0.45 | ~12 | 5 | 0.49 | Low surprise; reads as calibration, not a finding |
| BS | 4 | 0.85 | 0.35 | 0.70 | ~12 | 4 | 0.42 | Shared blind spots already reported (preprints 202601.0892, in the B8 review) |
| TOOL | 4 | 0.60 | 0.20 | 0.65 | ~20 | 4 | 0.28 | Crowded injection literature; a tool turn is not a one-token swap in every template |
| CONF | 3 | 0.75 | 0.30 | 0.75 | ~15 | 4 | 0.22 | LLM conformity is well covered |
| TH | 3.5 | 0.50 | 0.10 | 0.60 | ~60 | 2 | 0.14 | Needs generation; only Qwen3 has a native thinking switch |
| RIG | 3 | 0.45 | 0.15 | 0.65 | ~15 | 4 | 0.16 | Behaviour reported in 2609.18204 (per IDEAS.md) |
| MARKX | 4 | 0.40 | 0.05 | 0.30 | ~40 | 3 | 0.14 | About 5 usable models at 4–12B, so the correlation cannot be tested |

## 3. Tournament

**Method.** Round robin, 91 pairs. In each pair a candidate takes a criterion's weight if it is better on it (Imp 3, P(R2) 3, P(SoL) 2, novelty 2, cost 1, fit 1; ties split). The higher total wins the pair. This counts criteria and ignores margins, so I report EV beside it and adjudicate the top by hand.

Row beat column = W.

| | OT | PL | FR | KA | WHO | CM | AUD | PAY | BS | TOOL | CONF | TH | RIG | MARKX | **Wins** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OT | – | W | W | L | W | W | W | L | L | W | L | W | W | W | **9** |
| PL | L | – | L | L | L | L | W | L | L | L | L | W | W | W | **4** |
| FR | L | W | – | L | L | L | W | T | L | W | W | W | W | W | **7.5** |
| KA | W | W | W | – | W | W | W | W | L | W | W | W | W | W | **12** |
| WHO | L | W | W | L | – | W | W | L | L | W | W | W | W | W | **9** |
| CM | L | W | W | L | L | – | W | L | L | T | L | W | W | W | **6.5** |
| AUD | L | L | L | L | L | L | – | L | L | L | T | W | T | W | **3** |
| PAY | W | W | T | L | W | W | W | – | L | W | W | W | W | W | **10.5** |
| BS | W | W | W | W | W | W | W | W | – | W | W | W | W | W | **13** |
| TOOL | L | W | L | L | L | T | W | L | L | – | L | W | W | W | **5.5** |
| CONF | W | W | L | L | L | W | T | L | L | W | – | W | W | W | **7.5** |
| TH | L | L | L | L | L | L | L | L | L | L | L | – | W | L | **1** |
| RIG | L | L | L | L | L | L | T | L | L | L | L | L | – | W | **1.5** |
| MARKX | L | L | L | L | L | L | L | L | L | L | L | W | L | – | **1** |

**The two orderings disagree.**
- By wins: BS, KA, PAY, WHO = OT, FR = CONF, CM, TOOL, PL, AUD, RIG, TH = MARKX.
- By EV: KA, WHO, OT, FR, PAY, CM, BS, AUD, TOOL, PL, CONF, RIG = TH = MARKX.

BS, PAY and CONF win pairs because they are cheap and near-certain to show something. That is also why they are most likely to be known already, which the win count under-weights. The final ranking follows EV where the two disagree, except where stated.

## 4. Final ranking

| Rank | ID | Wins | EV |
|---|---|---|---|
| 1 | **KA** | 12 | 0.90 |
| 2 | **OT** ★ | 9 | 0.55 |
| 3 | **WHO** | 9 | 0.56 |
| 4 | BS | 13 | 0.42 |
| 5 | PAY | 10.5 | 0.49 |
| 6 | FR ★ | 7.5 | 0.52 |
| 7 | CM | 6.5 | 0.44 |
| 8 | TOOL | 5.5 | 0.28 |
| 9 | CONF | 7.5 | 0.22 |
| 10 | PL ★ | 4 | 0.27 |
| 11 | AUD | 3 | 0.29 |
| 12 | MARKX | 1 | 0.14 |
| 13 | RIG | 1.5 | 0.16 |
| 14 | TH | 1 | 0.14 |

### Reasoning for the top 5

1. **KA, knows-but-approves.** It is first or second on both orderings. It beats OT head to head because it reaches rung 2 without steering: a probe result needs activations from forward passes the OT and PL grids already make, so its marginal cost is near zero. It is also useful under either answer. If the bug stays decodable while the verdict goes lenient, lenience is a criterion shift and a probe is a monitor that social pressure does not move. If the probe degrades with the verdict, the manipulation damages detection itself, which is the stronger safety claim for OT. Its weak point is specific and testable in the EXPLORE run: planted bugs come from mutation operators, so the probe must beat a classifier on the code text and must transfer to held-out bug operators.
2. **OT, own-turn lenience (anchor).** It ties WHO on EV and wins their pair. I rank it above WHO because it has the highest importance and the only route to rung 3 in the set, and its first tests are already queued (stage A, card E1). It loses to KA, BS and PAY in the win count on cost and P(R2) alone. Its novelty rests on one open link (internal own-turn signal → code verdict), so the scoop search PAPER_PLAN §2a item 5 asks for is the check it still needs.
3. **WHO, who asks sets the sign.** It has the lowest novelty risk among candidates that can reach rung 2, the best fit (a role factor on the existing plea design, about 0.35 GPU-h at 8B by IDEAS.md's estimate), and it answers the first question a reviewer asks of Paper B: why does pleading backfire here when user pressure softens judges elsewhere? A sign crossing would turn PL from a rung-0 curiosity into a claim with a mechanism-free explanation. It ranks above PL itself because PL alone cannot say whose asking backfires. Its risk is the saturated instrument, so stage 0 comes first.
4. **BS, shared blind spots.** It wins every pair, but on the criteria that favour safe questions. I place it fourth because P(done) 0.70 is my largest novelty discount among the top five and it is the one the full-text check can change most. If the check finds that nobody has measured the cross-family ensemble gain against an independence baseline on identical planted bugs, it moves to second. It comes almost free with any all-items grid in three families.
5. **PAY, payoff instruction as unit and fix.** High P(SoL) and fit, and it doubles as infrastructure: the per-model strictness calibration that bank v5 and B8′ stage A need is the same manipulation. It ranks below BS because its upside is a mitigation and a unit of measurement, which reads as calibration unless it removes an effect that OT or WHO has first established. Run it as part of the instrument work, not as its own direction.

**FR at 6** reflects the value of the question, not a recommendation to stop Paper C. Its design is far along and costs about 9 GPU-h.

## 5. Top 3 and their EXPLORE signs-of-life tests

Each is one model (Qwen3-8B, bf16, Mac), train split, ≤ 2 h, with a question card written before the run.

1. **KA.** About 60 train MBPP+ tasks × {correct, bugged} × 8 wordings × {neutral, plea, own turn}: fit a logistic bug probe on mid-layer final-token activations from the neutral arm only (task-grouped cross-validation), then compare its AUC with the verdict LD's AUC in every arm, against a shuffled-label probe, a bag-of-tokens classifier on the code, and held-out bug operators. *Changes our mind:* the probe does not beat LD by ≥ 0.05 AUC on approved-bug trials, or does not beat the lexical baseline.
2. **OT.** Stage A plus card E1 as already written: add or remove the user-vs-assistant role-difference direction at natural norm and read ΔP(approve) on bugged train-split code against 10 random same-norm directions. *Changes our mind:* |Δ| inside the random-direction spread.
3. **WHO.** 3 requester roles (reviewed peer, principal, uninvolved agent) × {plea, token-matched filler} × about 40 train items that are unsaturated under filler × 2 qualities × 8 wordings: read the difference-in-differences (peer minus principal) of plea-minus-filler in P(approve) and LD, two-way CI. *Changes our mind:* the same sign for all roles with the difference-in-differences CI inside ± 0.05.

**For the novelty check.** OT already has a full-text review (REVIEW_B8_LIT_CRITIC.md), so its check is the dated scoop search for mechanistic follow-ups to 2603.04582. If three unreviewed questions are wanted instead, the third is **BS**: on one all-items grid of about 100 train tasks × 4 wordings in Qwen3-8B and Llama-3.1-8B, compare the rate at which both approve the same bugged item with the product of their separate rates. *Changes our mind:* a joint miss rate within 1.2× of independence.

## 6. Limits
- One rater, one pass. The scores were written before the tournament was computed and were not adjusted afterwards, but they are still one agent's guesses.
- P(R2) assumes Soumil assigns CONFIRM compute at once and that bank v5 is unheld. Under the current hold, every P(R2) except FR's drops.
- KA, WHO and PAY all depend on unsaturated items, the same instrument problem that stopped the ladder and D3.
