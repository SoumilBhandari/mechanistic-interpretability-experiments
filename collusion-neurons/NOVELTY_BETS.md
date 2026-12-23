# Novelty bets: the 20% lane (Soumil, 2026-12-22)
**80% is the current core work:** Papers A and C, plus the B and D follow-through.
**20% is novelty bets:** questions picked BECAUSE they sit in unsaturated space, found by a weekly engine.

## Why a separate engine
Our core questions sit next to crowded fields, so full-text reads keep shrinking their novelty. The engine looks for questions with little competition and a clear edge for us: rung-up, confound audit, consequence reframe, intersection, setting transfer.

## Weekly cycle and model stack
| Step | What | Model |
|---|---|---|
| 1. Generate | ~30 one-line questions from 6 fixed sources (our surprises, confound audits of top recent papers, rung-ups, intersections, consequence reframes, setting transfers), each tagged with its angle | Fable (reasoning and design) |
| 2. Crowding screen | per idea: papers in the last 12 months on its closest formulation; drop ideas that are crowded with no clear angle | Haiku (fast research) |
| 3. Novelty check | the top ~4: read the 5 closest papers in FULL TEXT; write the open-slice sentence and the why-us sentence, or kill it | Opus critic (verification) |
| 4. Score and rank | importance × P(signs of life) × P(novel) × edge × the highest reachable rung; a barbell portfolio | Fable |
| 5. Signs of life | a 2-h EXPLORE card per survivor (question card first) | main queue (Mac) |
| 6. CONFIRM | only on Soumil's assignment; non-archival preprint at rung 1, with his OK | — |
| 7. Learn | log which sources produced survivors; reweight next week's generation | advisor |

**Rules:**
- No build without the two sentences.
- Every build goes through the G1 assumption ledger.
- Novelty bets get ≤ 20% of Mac time and human attention.

## Cycle 1 lesson (2026-12-22)
The Haiku crowding screen missed a closer paper in 4 of 4 full-text checks, so its recall is too low. **Fix:** step 2 keeps Haiku for the cheap first pass, then a Sonnet or Opus second pass on the top ~10 BEFORE scoring, and P(novel) stays provisional until step 3. Reweight the next cycle's sources by survivors: the surprise-mining and precision intersections did best.

## Cycle 1 outcome (2026-12-22): 0 surviving bets
- Bet 1 (gain law): closed, descriptive.
- Bet 2: demoted to a robustness row.
- Bet 3: killed.

**Cycle 2 changes:**
- sources reweighted toward confound audits, consequence reframes (monitor attacks and defenses) and setting transfers (agentic tool-use transcripts, multi-agent);
- a Sonnet/Opus second-pass screen on the top 10;
- 2 full-text checks per finalist.

Cycle 2 runs 2026-12-23.

## Seeds for cycle 2 (from today's surprises)
- **E4c, Llama:** an inserted assistant acknowledgement ("Noted.") raises approval of BOTH correct and bugged code, by more than placing the code in the assistant turn. Is "conversational acknowledgement" a generic leniency lever for monitors (an attack surface)?
- **E4c, Qwen:** a system-role tag alone gives ~2/3 of the own-turn lift, raising the question of authority vs role for monitors.
- **A cross-cutting pattern (2026-12-22):** adding ANY extra message raises monitor approval. Evidence:
  - Llama: a "Noted." assistant turn gives +1.35 LD over the user baseline;
  - Qwen3-4B: a filler sentence gives +4.61 LD over no message on buggy code, and the "collusion" offer gives less than filler.

  [Update: the "Noted." effect is Llama-only (Qwen −0.86, CI covers 0).] Hypothesis: monitors' leniency tracks conversational padding or presence, not content. This is a candidate bet for cycle 2, and possibly an attack surface ("message stuffing"). Lexical and length controls are needed.
