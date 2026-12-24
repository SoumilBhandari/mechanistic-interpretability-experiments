# Novelty bets: the 20% lane (Soumil, 2026-12-22)
**80% is the current core work:** the own-turn / role leniency line (B8′) and Paper C, plus the Paper B and baseline-sensitivity follow-through.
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

  [Corrected 2026-12-23: the earlier "Llama-only (Qwen −0.86)" compared filler − empty. Like-for-like filler − user is Qwen −1.92 [−2.70, −1.14] at W = 17 (it LOWERS approval) vs Llama +1.35. So "Noted." is a lever in opposite directions by family, not Llama-only.] Hypothesis: monitors' leniency tracks conversational padding or presence, not content. This is a candidate bet for cycle 2, and possibly an attack surface ("message stuffing"). Lexical and length controls are needed.

## Cycle 2 outcome (2026-12-23): 0 stand-alone bets; 2 flagship design arms
- **C17 and O4: KILLED in full text** (C17's premise is false: the Qwen3.6 template drops past reasoning).
- **O6 (guard models across message roles):** the open slice holds, but it's not buildable. Only Granite Guardian 3.3 renders a real tool slot. HELD.
- **C1 (partner's last verdict × own feedback held fixed) and C19 (a partner who passes my wrong work):** open slices, but they're CONTROLS for the flagship, so they move to the F1 Stage 2 gate design, not this lane.
- **Learn:** the second-pass screen still missed closer papers for 4 of 5 finalists (O4 ×3, C17, C1, C19). Snippet and abstract screens are not enough in these areas. Fixes for cycle 3:
  - send ≤ 3 finalists straight to a full-text check, with the generator required to name the 2 closest papers it knows for each idea;
  - weight generation toward ideas that need OUR instruments (patching, the baseline identity, the fork estimand), where crowding is structurally lower.
- **Files:** NOVELTY_CYCLE_2026-12-23.md and NOVELTY_CYCLE_2026-12-23_screen.md.
- **Seed (2026-12-23, effect map, Qwen3-4B, W = 3, descriptive):** natural-bug AUC is below 0.5 in every arm (0.29–0.43). The model approves ITS OWN failing natural code more than the reference correct code. It's a possible self-preference signal in monitors. It needs a check that natural failing items aren't easier-looking by surface features (length/style), plus a W ≥ 17 follow-up.

## Cycle 3 outcome (2026-12-23): 0 stand-alone bets
- **K1 (self-consistency causal and role-dependent): killed.** 2611.27216 flips the agent's own earlier action on a fixed history; 2611.03198 patches and ablates the forced own Yes/No effect in 22 models, including Qwen3-8B and Llama-3.1-8B. The own-turn vs merged cross survives only as a flagship fork control arm.
- **S1 (role@10 as instruction authority): killed.** 2610.05295 and 2609.37737 cover it, and it's infeasible as written: Qwen renders tool output inside a user turn.
- **K3 (a logit-margin readout on forks):** moved into the F1 gate design.
- **Learn:** both killers were partly in our OWN lit notes. Step 0 of every cycle now greps the repo's lit_* files for each candidate before naming finalists. F1-R's write-up cites 2611.27216 and 2611.03198.
