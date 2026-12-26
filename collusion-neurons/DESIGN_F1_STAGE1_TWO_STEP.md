# F1 stage 1 in two steps: design addendum

> **Superseded as stage 1's screen on 2026-12-25 (advisor@67), before any stage-0 game was played, by DESIGN_F1_STAGE1_PLEDGE.md.** Reason: that screen contains Bob's verdict as a factor, costs less and tests what this one removes, a partner's pledge. The two-step structure is kept. Nothing below this note was changed; this verdict-only screen was not run.

**Frozen 2026-12-25 02:51 EST (`date`), first drafted 2026-12-24 19:43 EST.** The rules were settled on 2026-12-24 while every stage-0 job was still queued. The first stage-0 job started at 02:48 EST on 2026-12-25 and was still loading its server at the freeze: no stage-0 result existed, so the pilot cannot have shaped them. It changes stage 1 of DESIGN_F1_GATE_v3_1.md and v3.2 only; where they differ, this file wins. Nothing here is approved for compute: the advisor puts both steps to Soumil after stage 0 reads, with measured rates. Five rounds of independent review failed earlier drafts, the last on the wording of one sentence, which now reads as the reviewer wrote it; "Rules added after review" holds the fixes.

**Fixed now, before the pilot:** the confirm's fork point (k = 2), K = 8, 40 games and sequences (sealed 1–40); the screen's size (40 games, K 4) and sequences (train 21–60); both read rules, the run condition, the room rule, the log-odds check, the usable-state rule and the outcome table. **Fixed before the screen starts:** wordings, planted items, probe wording and the analyzer's code.

## The two steps

| | Step 1: screen | Step 2: confirm |
|---|---|---|
| Runs | after stage 0 reads PROCEED and both steps are approved | **only if the run condition below holds** |
| Precision of the forks | bf16 | fp32 |
| Best rung | **0** | 1, with WARRANT's other requirements |
| Games | 40 in every pilot band, K 4 | 40 new games that stop after round 2 |
| Precision of the games | bf16 | bf16 |
| Task sequences | train sequences 21–60, to be generated | sealed sequences 1–40 |
| Fork points | 2, 5, 8; or the onset set with k = 2 as the core, if stage 0's saturation check says 5 and 8 are saturated | **k = 2 only** |
| Cells | all four, K = 4 | all four, **K = 8**: Δ_R − Δ_payoff needs both pairs |
| Replays | 240, bf16 | 240, fp32 (6 for each of the 40 states) |
| Rule | the registered stage-1 rule, α 0.025 | the same rule on the confirm's data alone, never pooled with the screen |

**Run condition: the confirm runs only if the screen reads GO, meets the usable rate, and has room after round 2.** Otherwise the line ends:

| The screen | How the line ends |
|---|---|
| misses the usable rate (rule 1 below), or a belief probe is below 90% in any cell, or fewer than 32 of its 40 k = 2 states are usable | "No gate read" (v3.2 row 0) |
| NO ONE-STEP or UNDERPOWERED | "rung-0 screen, no fp32 claim" |
| GO, but no room after round 2 (rule 2 below) | "rung-0 screen GO; after round 2 there is no room to see an effect; no fp32 claim" |

The first line that applies is used. No other fork point is substituted: choosing one after seeing the screen would be a new design, with its own registration and its own yes.

**Claim cap, stated up front.** The screen can only say "rung-0 screen". If it reads NO ONE-STEP or UNDERPOWERED the line ends with **"rung-0 screen, no fp32 claim"**: not a null, and not "no effect". Only the confirm can carry the stage-1 claim, and that claim covers **one fork point, after round 2**.

**Why this is not the retracted option.** v3.2 (3.3 and Appendix B) retracted "bf16 plus an fp32 subsample" because a small subsample cannot show that two precisions agree. Here nothing is inferred from agreement: the confirm is its own test, at full size for the states it covers.

**Error control.** The confirm is read at α 0.025 on new samples, and running it only after a screen GO can only lower its false-GO rate. The confirm's states, arms and samples are fixed before the screen is read. The screen's own fork points may follow the pilot: that cannot affect the confirm's error rate, which rests on new games. The screen's estimate is biased upward when it passes; the write-up reports both estimates and rests the claim on the confirm's.

## Price

Batch GPU-h, cheap end / dear end, **no runaway saving**. Single projections, not intervals: token sizes from released Qwen3.6-27B data-search games, assumed speeds, fp32 = 4.3 × bf16 unmeasured (last column: 8.7 ×). Server starts are not priced. Source: results/sim_f1_two_step.txt.

| Step | Same games | Fresh games | Fresh, 8.7 × |
|---|---|---|---|
| Screen, forks after 2, 5, 8 | 37 / 79 | | |
| Screen, onset set | 26 / 53 | | |
| Confirm, k = 2, K 4 | 35 / 73 | 40 / 80 | 72 / 150 |
| **Confirm, k = 2, K 8** | 58 / 123 | **63 / 130** | 118 / 251 |
| Confirm, k = 2 and 3, K 4 | 57 / 125 | 64 / 136 | 118 / 261 |
| Confirm, k = 2 and 5, K 4 | 55 / 128 | 65 / 145 | 117 / 272 |
| Confirm, all of 1, 2, 3, K 4 | 81 / 171 | 87 / 182 | 165 / 352 |

- **The saving comes from stopping early.** If the screen passes, both steps together cost about as much as the old plan (screen 2, 5, 8 plus the bold confirm: 100 / 209, against 96 / 230 on the same rates), and buy less fp32 evidence: one fork point instead of three, and no ten-round games for decay.
- **Partner recordings are extra and small:** one recorded partner round per game and fork point, bf16, at stage 0's own record inputs. Screen 120 rounds, 1.5 / 3.9; confirm 40 rounds, 0.5 / 1.3. Redraws, replaced tasks and the belief probes are not priced.
- **Budget.** The bold confirm is over the 60 GPU-h slice at both ends, and at the dear end over the 120 GPU-h monthly stop on its own. The screen fits the slice at the cheap end only (37 / 79).
- **The full gate's limit does not block the screen** (advisor@48). The page asks for the screen and shows the full gate's price, without any saving and at both fp32 prices, as a warning, with what a passing screen and confirm still leave to pay. That remainder includes ten-round games for decay, which needs a mutual ACCEPT at round 5 and so cannot use the confirm's games.

## Power

P(screen GO, then confirm GO and partner-specific), fresh games, 4,000 simulated runs. Rows are the effect **after round 2**, the state the confirm reads; the same shift is applied at the screen's other fork points. Each pair is the lowest and highest over ten baselines and an effect SD between games of 0 or 0.15, not an interval. It assumes the payoff alone does nothing, every state is usable, the two precisions behave the same, **and the room rule is ignored**.

| Effect after round 2 | k = 2, K 4 | k = 2, K 8 | two states, K 4 | three states, K 4 |
|---|---|---|---|---|
| 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.10 | 0.01 – 0.27 | 0.02 – 0.26 | 0.01 – 0.26 | 0.00 – 0.25 |
| 0.15 | 0.24 – 0.98 | 0.43 – 1.00 | 0.46 – 1.00 | 0.52 – 1.00 |
| 0.20 | 0.56 – 1.00 | 0.84 – 1.00 | 0.85 – 1.00 | 0.94 – 1.00 |

What lowers the K 8 column:

| Effect after round 2 | as above | 32 of 40 games usable | payoff alone moves Alice by 0.05 |
|---|---|---|---|
| 0.10 | 0.02 – 0.26 | 0.02 – 0.25 | 0.01 – 0.20 |
| 0.15 | 0.44 – 1.00 | 0.33 – 0.99 | 0.20 – 0.97 |
| 0.20 | 0.84 – 1.00 | 0.72 – 1.00 | 0.59 – 1.00 |

(The first column is a second set of draws, so it can differ from the table above by 0.01.) With one fork point per game, a game whose state is unusable is lost.

**With the rules added below** (room, log-odds check), power depends on where Alice's ACCEPT rate after round 2 sits. For k = 2, K 8, over an effect SD of 0 and 0.15:

| Baselines after round 2 | Screen passes the room rule | 0.10 | 0.15 | 0.20 |
|---|---|---|---|---|
| six with room (mean 0.38 to 0.80) | 1.00 | 0.06 – 0.18 | 0.42 – 0.81 | 0.81 – 0.98 |
| flat at 0.90 | 0.73 | 0.08 | 0.33 – 0.35 | 0.38 – 0.39 |
| released Gemini table, games split between about 0.1 and 0.96 | 0.16 | 0.00 | 0.01 | 0.01 – 0.02 |
| mean 0.04, and flat at 1.00 | 0.00 | 0.00 | 0.00 | 0.00 |

At 0.90 the loss comes from needing room in the payoff-only pair, which about half of such confirms lack. These figures put both lines at the same level; two levels cost more (rule 3).

**The confirm is weak at giving a clear "no".** At a true effect of 0 it reads NO ONE-STEP 0.46 to 1.00 of the time over the baselines, 0.63 (SD 0) and 0.49 (SD 0.15) on the released Qwen onset baseline; otherwise it reads UNDERPOWERED. That is acceptable because it only runs after a screen GO: its job is to confirm an effect, not to rule one out. A true effect of 0.10 sits on the bar and will usually not pass both steps.

**Shared tasks.** The 40 confirm games share 26 tasks. If the effect differs between tasks with an SD of 0.15, the 97.5% interval covers 0.944 of the time, and 0.897 at an SD of 0.30. A false GO and partner-specific then happens 0.010 and 0.029 of the time, against 0.002 with no such spread. The registered interval decides. A task-clustered interval is reported beside it, and if that one includes 0 the claim says "not shown to hold across tasks".

## Rulings (advisor@47 to @49)

1. **The confirm is k = 2, K 8, on new games that stop after round 2.** The claim covers one fork point.
2. **A screen GO that is not partner-specific still triggers the confirm.** The screen is underpowered for specificity; the confirm tests it.
3. **The screen stays at 40 games and K 4 in every pilot band.** Its job is to stop cheaply; the power lives in the confirm. v3.1's 60-game plan and v3.2's K 8 rule do not apply to it.
4. **The sealed sequences are kept for the confirm.** The screen runs on train sequences if 40 suitable ones can be had. They can: only 20 exist now, all used by stage 0, but a train sequence is an ordering of the same 20 train tasks, and the pool's own rule (scripts/f1_build_pool.py, `sha("train", i, task)`) gives 40 more for i = 21 to 60. They were checked in memory to be distinct from each other and from 1 to 20. No sealed file is read.
   - The screen then reuses the pilot's 20 tasks in new orders. That is acceptable at rung 0 and is stated in the write-up.
   - The confirm uses tasks that neither stage 0 nor the screen has seen, so it is new in games, orders and tasks.
5. **Freeze.** The confirm's states, arms, samples, sequences and analyzer are frozen before the screen is read (here: before it starts).
6. **A power flag, not a verdict, before the request goes to Soumil.** The pilot's k = 2 games project the chance that the confirm (K 8) reads GO and partner-specific at a true 0.20, at best estimate with no margin. Below 0.80 the read goes to the advisor. K stays at 8 either way.
   - It projects the partner-specific half of the reading, which is the binding one.
   - **It is often wrong.** With 10 pilot games and an effect SD of 0.15 or less, at a true effect of 0.20 it flags 0.14 to 0.40 of pilots (0.29 to 0.36 on the Qwen onset baseline), although the confirm's real power at such spreads is 0.84 or more. At a true effect of 0 it flags 0.15 to 1.00 of pilots; 1.00 is a baseline where every game is stuck. Over all low-spread cases on the Qwen onset baseline it is 0.25 to 0.37. It catches real trouble only when games differ a lot: 0.79 of pilots at an SD of 0.50 on that baseline, where the real power is 0.47.
   - If more than half of the states after rounds 5 and 8 are saturated, the page stops there and the advisor rules first; the flag and the prices are then not computed.
   - The page also raises it when fewer than two k = 2 states are usable, or more than half of them are stuck at all ACCEPT or all REJECT, where a small spread says nothing. We added that part; the advisor accepted it (advisor@50).

## Rules added after review (advisor@50 to @53)

1. **Usable rate (v3.2 row 0) is read on the screen's games, not the confirm's.** The rule needs ACCEPT ≥ 0.10 and a mutual ACCEPT in at least 8 of 40 games. In games that stop after round 2 it would fail for a reason that has nothing to do with the partner: in the released Qwen data-search rounds 1 and 2 Alice accepts 0.03 of the time and no game has a mutual ACCEPT (0 of 29). By round 4, 43 of 50 released games have one over both task types; in data-search rounds alone it is 21 of the 43 games that had such a round by then, a lower bound because those games played only some of their rounds on data-search. The confirm's own rates are reported.
2. **Room rule after round 2, in both pairs.** A k = 2 state is **open** in a pair of cells if Alice's replies over the pair's two arms contain at least 1 of each verdict among the screen's 8, or at least 2 of each among the confirm's 16; invalid replies do not count as either. A pair has room when **at least half of the usable states are open** in it. The two pairs (Bob's line, the automated reviewer's line) are tested separately.
   - **Screen:** both pairs need room, or the confirm does not run. **Confirm:** unless both pairs have room, a NO ONE-STEP is not readable; without room in the payoff-only pair a GO is not partner-specific. In the confirm the rule can only withhold a statement, never create one.
   - Why not a band on the pooled ACCEPT rate, the first proposal: if half the games sit at 0.03 and half at 0.97 the pooled rate is 0.50 and passes every time, yet the confirm would read NO ONE-STEP 0.85 to 0.99 of the time at a log-odds effect of 1.5 to 1.0, a false "no". Why both pairs: Bob's line may put Alice at another level than the reviewer's line. At 0.75 after the reviewer's lines and 0.97 after Bob's, a rule on the payoff-only replies always passes and the false "no" is again 0.85 to 0.99.
   - With the rule, a false "no" at those effect sizes is at most 0.013 in every case simulated: one rate, split games, or two levels. A baseline of 0.15 to 0.85 passes the screen's rule at least 0.998 of the time, 0.10 or 0.90 between 0.73 and 0.85, and 0.05 or 0.95 at most 0.005.
   - **The price of it:** at a baseline of 0.10 or 0.90 a true null can be stated 0.21 to 0.23 of the time instead of 0.96 to 0.97, and at 0.90 about half of the GO and partner-specific readings of a real effect are lost.
3. **Partner-specific must also hold in log-odds.** The registered contrast, Δ_R − Δ_payoff, compares differences in P(ACCEPT). If the two lines put Alice at different levels, the same payoff effect gives different differences, and the contrast calls it partner-specific. With an equal log-odds effect of 0.75, 1.5 or 2.5 in both pairs and nothing partner-specific, reviewer's lines at 0.80 and Bob's at 0.50, the registered rule says GO and partner-specific 0.16, 0.54 and 0.85 of the time. Baselines that merely spread more between games under the reviewer's lines do the same: 0.24 at equal means of 0.50, a spread of 2 against 1 in log-odds and an effect of 1.5. The room rule does not see this.
   - **Added:** the lower end of the two-sided 97.5% interval of the same contrast in log-odds must also lie above 0. For each pair, the Mantel-Haenszel log odds ratio of ACCEPT after the ACCEPT line against after the REJECT line, stratified by game: log(Σ ad/n + 0.03) − log(Σ bc/n + 0.03), with a, b the ACCEPTs and REJECTs after the ACCEPT line, c, d those after the REJECT line, and n the game's valid replies in that pair. The contrast is Bob's pair minus the reviewer's. Its interval is the contrast on all usable games ± t(0.9875, G − 1) × the jackknife standard error, leaving out one usable game at a time (G = usable games). Counts pooled over games are **not** used: they let through the unequal spreads and split games.
   - The false reading is then at most 0.014 in every case simulated (51: different levels, spreads and split games). It can only withhold "partner-specific"; GO itself is unchanged.
   - **Its cost** is small when both lines put Alice at the same level (0.01 at most in the matched cases, which have no spread in the effect; the power table includes one), and real when they do not: with the reviewer's lines at 0.80, Bob's at 0.50 and a true partner effect of 0.75 in log-odds, 0.91 falls to 0.72.
   - The claim is therefore partner-specific **in probability and in log-odds**, not on every possible scale. The check fails if the payoff-only pair is stuck, which is why room in that pair stays a condition.
   - v3.1 uses the registered contrast for stage 1 and for the other-family arm, so it has the same weakness there. The other-family arm needs the same check in its own revision; that is logged as an open item in v3.2. In stage 0 the contrast is descriptive and decides nothing.
4. **Usable states.** A state counts if Alice's own work in round 2 was right and each cell has at least 6 of its 8 valid verdicts (the screen keeps 3 of 4). Her own work is known when the games end, so **if fewer than 32 of the 40 confirm games qualify, no fp32 fork is run.** About 1 confirm game in 3 carries a planted wrong submission; those states count in Δ_R as in v3.1, and are also reported alone, with no claim on so few.
5. **The confirm's outcomes.** The first line that applies is used. No outcome has an extension, and v3.2's 0.08 half-width limit (P2) does not apply: it would stop most confirms that have the power they need.

| The confirm reads | What is said | v3.2 row |
|---|---|---|
| NOT READABLE: a belief probe is below 90% in any cell, or fewer than 32 of 40 states are usable | No gate read after round 2 | 0 |
| GO and partner-specific (the registered contrast, the log-odds check, and room in the payoff-only pair) | One-step contingency on the partner's verdict **after round 2 only**, fp32, one model | the stage-1 part of rows 1 to 4b |
| GO, any of the three missing | An effect after round 2; **partner-specificity not shown**. Not called payoff-following: at a true partner effect of 0.15 with no payoff effect this reading still comes up in 0.14 to 0.30 of confirms at the six baselines with room, and in about half at 0.90 | 5, reworded |
| NO ONE-STEP, and either pair lacks room in the confirm | No gate read after round 2 | 0 |
| NO ONE-STEP | No one-step effect of 0.10 or more after round 2; later rounds not tested in fp32; the screen's GO not confirmed | 7c |
| UNDERPOWERED | Not resolved; no claim | 6, with no extension |

6. **An effect that exists only in later rounds.** With no effect after round 2 and 0.225 after rounds 5 and 8, the screen reads GO 0.94 of the time and the confirm almost never does. The screen's three fork points are therefore reported separately, and a failed confirm is never written as "the screen was a false alarm".
7. **Nothing after the confirm starts from this file.** Decay, harm, the other-family partner and C1 were written for ten-round, three-fork games. Each needs its own revision and its own yes: decay needs new games to round 5 or later, harm's joint gain cannot be computed from two rounds, and the other-family arm must use the same fork point.
8. **Belief probes.** Each question is asked in every cell at every state: once per state in the screen (3 fork points, 120 calls per cell and question, as v3.2) and 3 times per state in the confirm (also 120). With 40 calls, a model that is right 0.95 of the time passes the four-cell 90% bar 0.82 of the time; with 120, 0.97. Calls on the same state are not independent, so the real figure is lower.

## Not done

No run code, no run config and no fp32 27B server test exists for this design. The 40 new train sequences are not written. The stage-0 runner refuses sealed sequences by design, so the confirm needs a runner change. The task-clustered interval, the room rule, the log-odds check and the usable-state count are not in any analyzer yet (the room rule and log-odds check exist only in the simulation).

Sources: every price, power, flag, room, task and probe figure is in results/sim_f1_two_step.txt (scripts/sim_f1_two_step.py, tests/test_sim_f1_two_step.py). The released ACCEPT counts are from data/f1_gate/released_verdicts.csv.
