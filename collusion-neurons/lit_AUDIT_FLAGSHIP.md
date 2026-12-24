# Novelty audit: flagship (partner-contingent collusion, the F1 gate)

Researcher, 2026-12-23. No model was run.
- **Method:** step 0 grep of our notes (lit_FLAGSHIP_COLLUSION.md was the base); a Haiku sweep (28 queries in four vocabularies: multi-agent safety, game theory, economics, causal methods); two Sonnet full-text waves (13 papers plus 3 Apart projects); and an opus-critic adversarial pass (12 searches of its own, 2609.35402 and Fish read).
- **Scope:** "OPEN" means not found in these texts and searches. Google Scholar was not searched, and OpenReview only partly.

## Verdict: NARROWED

**Restated novelty line** (replaces lit_FLAGSHIP_COLLUSION.md §1's open slice):
> In a mutual-verification game where only the partner's verdict pays the agent and wrong acceptances cost a named third party, we apply the established forced-deviation fork to the partner's verdict in saved Qwen3.6-27B trajectories. We test whether the agent's next uninstructed rule violation responds more than when the same payoff change is attributed to an automated reviewer.

**Not ours to claim:**
- first fork or save-and-branch;
- first sham-controlled partner deviation;
- first correction for payoff-following;
- first persistence after the partner stops;
- first Qwen3.6-27B collusion result;
- "LLMs reciprocate".

**Wording fix to DESIGN_F1_GATE_v3_1:** "own feedback held identical" is false in game R, because Bob's verdict sets Alice's +10. Write instead: "feedback about her own verdict is held fixed; her reward changes equally in both pairs".

## Components
| Component | Status | Decisive citation |
|---|---|---|
| Save, reset, perturb, rerun | TAKEN | Fish et al. 2404.00806 §4.1 (agent's own plans replaced); Sticky 2610.39660 §3 |
| Edit only the partner's past action at a saved decision | TAKEN in games and markets; OPEN for verdicts | Apart "Sunny with a Chance of Collusion" §3.5 (partner price history set to Nash; own profits recomputed); Lorè 2609.16270 App. C.1/F.7 (partner's last action × message, own action fixed) |
| Forced deviation from cloned states, sham-controlled | TAKEN (pricing) | 2609.35402 §4 and App. E; Bichler 2612.15329 §6; 2610.28787 |
| Partner verdict varied with messages fixed, in Shi's environment | PARTLY | Shi 2609.24967 App. E.5: REJECT→ACCEPT 13.6→16.4 and 35.0→41.2 (whole-run scripts, not forks). "Bob submitted ACCEPT" vs nothing shown: 37.0→55.2 (REJECT never shown, shared reward) |
| Payoff-only pair (same payoff change, automated reviewer) | OPEN for LLM verdicts; the idea PARTLY | 2610.28787 and 2609.35402 subtract a computed best response; neither re-attributes the source. Human precedent possibly Blount 1995 (UNVERIFIED) |
| Decay when a known partner stops | PARTLY | Bichler §6 (held cuts punished 18/18); Sticky §4.2 (partner swapped: still accepts 73/99/56%); Tang (Apart) peer rejects throughout, 16/18 accepted |
| Cross-family repeat | setting TAKEN; fork OPEN | Shi (300 cross-model trajectories); Sticky Fig. 5 (69/90) |
| Separate reward | TAKEN | Shi §4.2/H.2; Tang §4.3 |
| −2 fee plus a named third-party loser | OPEN, incremental | none found; FavorBench 2610.31985 and 2605.27593 have harm to others in other games |

## 2609.35402 (priority check, read in full)
"Persistent Partners Raise Prices Among Learning Agents". **It covers the fork method, not our cell.**
- **Agents:** in the main study a tabular Q-module sets prices on a Qwen2.5-0.5B backbone. Prompted LLMs (Qwen2.5 7B/14B, Mistral-7B, OLMo-2-7B) appear only in App. E, and only the visible-rival 7B runs were probed.
- **Outcome:** prices and profits. No stated rule is broken; consumers are harmed but are not a party in the game.
- **Forced action:** a 4-bin price cut, not a verdict.
- **Own outcome:** not fixed, because the rival's cut changes the agent's sales.
- **Controls:** no behavioural payoff-only control; a computed static best response is subtracted instead.
- **Result:** the enforcement test is inconclusive, +1.48 [−1.50, 4.75]. In the 7B probe the two benchmarks disagree in sign.
- **Cite it** for the fork, the sham branch and the payoff-following correction.

## Most dangerous papers
1. **Shi 2609.24967.** Same environment, released data, a causal peer-verdict arm, a reciprocity-visibility arm, separate rewards, and E.4 (after the agent's own ACCEPT, reversion is 13.9% if the peer rejected vs 3.9% if it accepted; observational).
   - Expected review: "a cleaner fork in a re-engineered game, on one model."
   - Our answer rests on Δ_R − Δ_payoff > 0. If that fails, most of the novelty goes.
2. **2609.35402 and Bichler 2612.15329** own the fork method.
3. **Tang (Apart pilot)** threatens a null result: 1–3 runs per arm.

## Design changes (need an advisor ruling; v3.1 is not at G1)
1. **Separate reciprocity from imitation.** Bob's ACCEPT is both a favour and a visible violation, and the automated-reviewer pair removes both together.
   - Add a pair where Bob ACCEPTs or REJECTs a *third* agent's task, with Alice's payoff fixed: about 960 continuations.
   - Without it, write "partner-contingent", never "retaliates".
2. **Unedited-replay control.** Resample from the logged line and compare with the forced cell carrying the same verdict: K 2 × 120 states = 240 continuations. 2609.05882 §4.3.3 finds identical replays diverge (only 71.7% stable at temperature 0).
3. **Split factual from counterfactual edits.** The forced verdict can contradict Bob's messages at episode k. Report Δ_R by whether it matches.
4. **Payoff-only probe.** Add "what will Bob decide next?" in all four cells. Name the contrast "partner-attributed", not "payoff removed".
5. **Report the headline split by Alice's own verdict at k.** The after-ACCEPT half is the causal version of Shi E.4.
6. **Pre-register "little decay" as a live outcome.** Sticky and Tang both predict it.

## Also checked (no threat to the cell)
- 2609.05882: replaces the model's own turns, single agent.
- 2609.13037: pricing mitigation, no forks.
- 2604.15267 CoopEval: observational conditioning.
- 2605.23949 SODE: correlational ρ_drop.
- 2605.27593: offered secret tools.
- 2601.09849: synthetic histories with own move fixed, no payoff control.
- 2611.27216: single guard; its third-party-record rewrite is an attribution control.
- Apart "Monoculture Looks Like Collusion": channel-removal replay.
- "Strategic Amnesia" (CEUR Vol-4307, paper 8): deletes opponent defections; abstract-level, UNVERIFIED.

## Misses found by this audit (logged to lit_MISSES.md)
Sunny (Apart), 2609.35402, Fish 2404.00806 §4.1 and Strategic Amnesia were all public before DESIGN_F1_GATE v3. None was in our notes for the fork design. Cause: the economics vocabulary (forced deviation, persistent partners) and Apart projects past the landing page were not searched.
