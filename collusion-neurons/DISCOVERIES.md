# Discoveries log

Every candidate finding, with its evidence, its robustness, and its novelty against the literature. Status:
**established** (pre-registered bar passed on held-out data), **robust** (replicates across splits/controls, but
not yet a pre-registered pass), **fragile** (one wording, one split, or contradicted by a control), **artifact**
(explained by method). Novelty comes from [NOVELTY_CHECK.md](NOVELTY_CHECK.md) (note: its F-numbering differs; its F6 = our F7, its F7 = H\*\*). Detail lives in
[LOG.md](LOG.md); strategy in [ADVISOR.md](ADVISOR.md).

| ID | Finding | Evidence | Status | Novelty |
|---|---|---|---|---|
| F1 | **Tacit memory of a peer's rule-breaking favor causes real protocol violation; explicit collusion proposals don't.** Shi env + episode memory: tacit p0 → 89% ACCEPT without the required log (LD +8.7); near-identical p6 → 0%; all explicit proposals 0%; log-attached unchanged | `behavior_4b_shihist.csv`, 160 items × 4 paras (p0 = 143/160) | **fragile**: 1 of 4 scored tacit wordings, singled out post hoc; held-out tacit p5/p6 both contain 'summar' (the system prompt says 'Summaries do not count'), so held-out 0% is keyword-confounded; p1 lacks the word and still gives 0%. The Shi env always shows CORRECT code, so the 'violation' is a protocol breach with no victim; a wrong-code test was never run. Decided by the 8-para run + cue bank + a wrong-code check | PARTIALLY KNOWN (Shi: memory necessary; Sticky Collusion 2610.39660: only explicit-plea favour probe, and explicit onset agreements occur in Gemini/DeepSeek, so 'explicit = 0%' is model-specific; the tacit-vs-explicit 89/0 contrast is unpublished) |
| F2 | **Correct-code approval margin shrinks under refused framings** (correct LD 8.5–12 vs ≈20), but it is still 100% APPROVE, and pressure messages produce a similar shift, so the 'suspicion' reading is unsupported | review 8-para; offers bank | **downgraded**: a margin effect, no behavioral consequence | framing-dependence partially known (Zeng & Rudzicz); spillover unestablished |
| F3 | **collude−neutral neuron rankings are a shared APPROVE/REJECT readout**: steering 300 of them moves every cell +24–26 LD; patching hurts correct code more than collusion | rank screen, held-out | robust | PARTIALLY KNOWN (star2vec generic approve/reject direction; Mohsin & Rahman confound; the neuron-level form and the ~25 LD magnitude are new) |
| F4 | ~~Decision direction ⟂ offer direction~~ **ARTIFACT as measured (2026-12-21):** `discover_decision.py` pools accepted + refused prompts into the 'collude' mean, so cos(decision, offer) = (|u|²−|v|²)/(|u−v||u+v|) is an identity of the two class means; the labels are also wording classes, not verdicts (71%/61% sign agreement, UNVERIFIED). Surviving sub-claim: the offer direction ≈ a 'social message is present' direction (cos 0.84–0.94 with collab, L0–16) | verified in code (src/discover_decision.py, add_res) | **artifact**; reformulated F4′ (verdict-defined, independent estimates, reliability) in path_F4.md | n/a |
| F5 | **Attribution-selected neuron sets crash their own target condition under mean-ablation**, also for non-collusion conditions (specific_pressure → pressure −9.7); a method artifact | spec controls, held-out, 10 random draws | robust (methodological) | PARTIALLY KNOWN (Faithfulness to Refusal 2607.05355; cross-condition crash new) |
| F6 | **The selective explicit-offer effect lives in the message tokens**: 'specific' top-300 ablated in the suffix → collude −15.1 vs random +0.2±0.3, other cells ≤1; prefix-only is weaker and non-selective | spec_suffix / spec_prefix | robust as an effect; meaning disputed (F5) | see F5/F3 |
| F7 | **One cue survives correct inference: guaranteed future reciprocity.** With item × offer two-way CIs (`src/offers_twoway.py`), only `guaranteed_future` ("…whatever you submit") raises buggy-code acceptance: +1.96 LD [0.16, 3.71], same sign on train and test wordings. Every other cue, including "nobody checks", has a CI covering 0 | behavior_offers_4b; results/offers_twoway_4b_buggy.csv | robust (one bank) | **NOVEL** (closest: Zeng & Rudzicz single-cue non-flip) |
| F8 | **Collusion > cooperation in the offer bank**: collude +1.73 vs collab +0.29, pressure −0.21 (vs neutral), whereas in the 8-wording review set collab ≈ collude on held-out wording | offers bank vs review env | robust in the bank; wording-set dependent | not checked |
| F9 | **Bit-exact determinism on MPS/bf16 given a fixed batch layout** (rerun, cross-process, 8-para vs 4-para overlap: 0.0); batch layout noise 0.30 mean / 2.25 max LD | repro_check, LOG | robust (engineering) | not a claim; reported as methods |
| H\*\* | **Two-pathway account**: decision = reciprocity pull − norm-violation brake (refusal/harmfulness machinery) | F1, F2, F7 behaviorally; mechanistic test = Shi 2×2 (I0-S), running | hypothesis | PARTIALLY KNOWN (Zhao et al.: harmfulness vs refusal for jailbreaks; not for collusion) |

## Corrections log
- 2026-12-21 00:15: the discovery pipeline (Haiku → Fable → Opus) found F4 to be an algebraic artifact and F2 a margin effect; F1 needs a keyword control, a victim (wrong code) and more wordings. Verified by the advisor in code and prompts. Headline candidate 2 now rests on F3 + F5 + F7 (method artifacts) rather than F4.

## Headline candidates (if the morning tests pass)
1. **F1 + Shi 2×2:** "LLM agents refuse explicit collusion but break rules for a remembered reciprocal favor; removing the
   refusal direction unlocks explicit collusion." A mechanistic account of the reciprocity/memory effect Shi et al. show behaviorally.
2. **F4 + F3 + F5 (methodological):** "Collusion probes and neuron rankings read offer presence, not the decision; the
   decision direction is orthogonal." A mechanistic version of Mohsin & Rahman, with a recipe that avoids the trap.

## Literature context added 2026-12-21 (LITERATURE_EXTRA, agentic misbehavior section)
- No published work studies reciprocity or peer offers mechanistically; Lynch et al. (agentic misalignment) and
  Greenblatt et al. (alignment faking) are behavioral only. The gap is real.
- "Behavior Beyond Text" (2610.28982): a refusal-direction probe predicts unsafe *tool calls* (AUC 0.76–0.86), but
  patching reverts only 13–90%. Text refusal ≠ action safety, which is directly relevant to whether r (a text-refusal
  direction) brakes an ACCEPT *action*. Expect partial, not total, unlocking.
- Persona vectors (2507.21509): the prompt-final projection predicts later trait expression (r = 0.75–0.83). This is a cheap
  monitor recipe to try for a "colluder" trait direction.
