# Literature MISS LOG (backfill, 2026-12-23)

A miss is a closer prior paper found after the stage that should have caught it (idea, design, build, write-up).

**Rule used here.** For an idea, "caught" means the first pass found it (generator, screen or first sweep). If a later check found a closer paper, that is a miss, even if it was the same day and before any build.

**Sources.** Repo .md files and `git log --all -S<id>`. papers/ and data/paper_c/ were not opened. No web search was run.

**Dates.** All are December 2026, EST. Git history was curated on 2026-12-23, so commit dates may be coarse or batched. A commit time is when a note was saved, not when the paper was found. "INFERRED" marks my guess.

## Misses

| # | Paper | Line | Idea began | First in our notes | Should have been caught | How found | Why missed |
|---|---|---|---|---|---|---|---|
| 1 | 2603.04582 Khullar, Self-Attribution Bias | B8 to B8' | 22 00:31, d6323d7, BETS.md:3 | 22 00:40, b6e20ea, REVIEW_B8_LIT_CRITIC.md:6 | Idea (first sweep, 31ba85a) | Opus critic, full text | Vocabulary mismatch (sweep asked "self-recognition"). INFERRED |
| 2 | 2610.16717 Li, Where Is the Self | B8 / B8' | 22 00:31 | 22 00:40, b6e20ea | Idea | Critic, part read | Vocabulary mismatch ("self-index"). INFERRED |
| 3 | 2611.03198 Armstrong, Written Once, Read Differently | the B8′ line, E7/E8 | 22 00:40, b6e20ea (B8') | 22 16:44, 474f1c9, lit_E_RESULTS.md:16 | Idea | Full-text read to interpret E3/E4/E6 results | Vocabulary mismatch ("commitment direction"). INFERRED |
| 4 | 2507.02778 Tsui, Self-Correction Bench | the B8′ line, E1/E8 | 22 00:40 | 22 16:44, lit_E_RESULTS.md:36 | Idea | Same read | Vocabulary mismatch ("self-correction blind spot"). INFERRED. Posted 2025, so not recency |
| 5 | 2611.40519 Yao, Follow-Up Effect | the B8′ line, E4b layout | 22 00:40 | 22 09:38, bc00fae, docs/audits/REVIEW_TOURNAMENT_NOVELTY.md:84, filed "Customer only" | Idea; its layout point by E4b design (15:57) | Tied to our line at 16:44 (lit_E_RESULTS.md:119). The advisor had flagged the layout confound at 15:57 without it | Mis-scoped question: read for customer appeals, not for layout |
| 6 | 2612.27167 Object-side RepE (v2, 21 Dec) | the B8′ line, own-turn vs author impression | 22 00:40 | 22 17:03, f7212df, NOVELTY_CYCLE_2026-12-22.md step 3 | Idea | Chance: critic check of an unrelated bet (criterion direction) | Vocabulary mismatch. INFERRED. Recency possible (v1 date not recorded) |
| 7 | 2603.04582 (again) | Cycle 1, g0_8 | 22, 387e99d | Already in lit_E_RESULTS.md (474f1c9, 16:44) | Idea (screen) | Full-text check | Own notes not grepped (NOVELTY_CYCLE_2026-12-22.md:93) |
| 8 | Not named in repo | Cycle 1, g1_8 | 22 | Not recorded | Idea | Full-text check | Snippet-only screen. INFERRED |
| 9 | Not named in repo | Cycle 1, g1_1 | 22 | Not recorded | Idea | Full-text check | Snippet-only screen. INFERRED. Its premise also had the wrong sign in our data |
| 10 | Not named in repo | Cycle 1, g1_2 | 22 | Not recorded | Idea | Full-text check | Snippet-only screen. INFERRED |
| 11 | 2608.14992 | Cycle 2, O4 | 23 (NOVELTY_CYCLE_2026-12-23.md) | 23, NOVELTY_CYCLE_2026-12-23_screen.md step 3 | Idea (two screens) | Critic full-text check | Snippet/abstract reading (NOVELTY_BETS.md, cycle 2 outcome) |
| 12 | 2605.30521 | Cycle 2, O4 | 23 | Same | Idea | Same | Same |
| 13 | 2606.00566 Same Payload, Different Channel | Cycle 2, O4 | 23 | Same | Idea | Same | Same |
| 14 | 2610.34809 | Cycle 2, C17 | 23 | Same | Idea | Same | Same. C17 also had a false premise, already noted in PREREG_F1_STAGE0.md |
| 15 | 2601.19082 | Cycle 2, C1 | 23 | Screen step 2b, C20 row (snippet); tied to C1 only at step 3 | Idea | Same | Snippet reading; also not carried from the C20 row to C1 |
| 16 | 2610.39660 Sticky, App. G.1 "Favour" probe | Cycle 2, C19 | 23 | Paper known since 20 23:42; the appendix probe first noted at step 3 | Idea | Same | Keyword search of the full text, not a read (screen step 2b) |
| 17 | 2611.27216 Tian, Correct Precedents | Cycle 3, K1 (killer) | 23, NOVELTY_CYCLE_3.md step 1 | 23 20:28, bda297f, NOVELTY_CYCLE_3.md:82 | Idea | Critic full-text check | No search run: step 1 named papers from notes and memory only. Outside the taxonomy |
| 18 | 2611.03198 (again) | Cycle 3, K1 (killer) | 23 | Since 22 16:44, lit_E_RESULTS.md | Idea | Same | Own notes not grepped (NOVELTY_CYCLE_3.md:75) |
| 19 | 2605.22714 AMEL | Cycle 3, K1 (killer) | 23 | Since 22 16:58, NOVELTY_CYCLE_2026-12-22.md row 14 | Idea | Same | Own notes not grepped (NOVELTY_CYCLE_3.md:75) |
| 20 | 2610.05295 Yu, Readable Before Actionable | Cycle 3, S1 (killer) | 23 | 23 20:28, bda297f | Idea | Same | No search run at step 1. Outside the taxonomy |
| 21 | 2609.37737 Wen | Cycle 3, S1 (killer) | 23 | 23 20:28, bda297f | Idea | Same | Same |

## Checked, not counted as discovery misses

| Paper | Line | What happened |
|---|---|---|
| 2604.06996 Pombal | B8 | Caught by the first sweep (31ba85a, 22 00:34), but it reported v1 content. v3 has code, recognition and perplexity. Critic corrected it at 00:40; the lit entry was rewritten on the 23rd. A reading error, not a find error |
| 2605.22714 AMEL | Cycle 1, g1_7 + g2_9 | Caught at scoring time. Missed later for K1 (row 19) |
| Tang, "Joint but Not Coordinated" | Flagship | **Before the design.** First note 22 17:55 (95090a5, lit_FLAGSHIP_COLLUSION.md:12). Design saved 18:55 (029d0c5). The flagship lock commit is 17:49 (1239592), so it came just after the lock. The first lit read was probably still running. INFERRED |
| 2610.39660 Sticky | Flagship | **Before the design.** In NOVELTY_CHECK.md since 20 23:42 (315c337); read in full 23:44 |
| 2611.34215 PROVE | Flagship | **Before the design.** In notes since 20 23:42 (7086c68) |

Also seen: the B8 sweep also lacked 2601.22548, 2609.30048 and 2608.26159, which the critic then used. INEFFICIENCIES.md row 6 says the sweep "missed 4 closer papers"; that these are the other three is INFERRED. They are not in the counts below.

## Patterns

Primary cause over the 21 misses:

| Cause | Count | Rows |
|---|---|---|
| Abstract/snippet-only or keyword-only reading | 9 | 8-16 (8-10 INFERRED) |
| Vocabulary mismatch (all INFERRED) | 5 | 1-4, 6 |
| Own notes not grepped | 3 | 7, 18, 19 |
| No search run (not in the taxonomy) | 3 | 17, 20, 21 |
| Mis-scoped question | 1 | 5 |
| Venue not searched | 0 recorded | |
| Recency | 0 confirmed (row 6 possible) | |
| Citation chain not followed | 0 recorded (never tested; no file logs a citation-chain step) | |

- Every recorded cause that is not a guess is about process: snippets, our own notes, or no search. None is that the paper was unavailable.
- How the misses were found: a full-text read or critic check in every case. One was also chance (row 6).
- The same paper was missed twice for two lines (2603.04582, 2611.03198). A paper in the notes is not found again unless someone greps by idea.

## Idea-stage recall so far

recall = closest papers caught by the first idea-stage pass / all closest papers eventually found. The unit is one (paper, line) pair.

**Caught: 16**
- B8: 2604.06996 (1).
- Cycle 1: AMEL for g1_7 (1).
- Flagship: Tang, Sticky, PROVE (3).
- Cycle 2, papers the screens had that step 3 still used (11): C1 has Shi, Sticky, 2609.16270; C17 has Sticky section 4.3, 2603.04582; C19 has Shi, FavorBench; O4 has 2612.36207, 2609.37616; O6 has 2610.07089, 2603.12277.

**Missed: 21** (B8 / the B8′ line 6, cycle 1 4, cycle 2 6, cycle 3 5).

**Recall = 16 / (16 + 21) = 16 / 37 = 43%.**

Read this as rough, and more likely high than low:
- The 11 cycle 2 catches are my pick of which screen papers count as "closest". Without them recall is 5 / 26 = 19%.
- Cycle 3 counts only the five named killers. The K1 and S1 tables list more covering papers, several also unnamed at step 1.
- Misses are written down more often than on-time catches. Cycle 1 records no catches for its four checked ideas.
- Three cycle 1 papers are unnamed and counted as one each.

## Added 2026-12-23 (Researcher audits; recount format)
| date | paper (arXiv id + title) | found at (stage) | should have been caught at (idea / design / build / write-up) | search that would have found it |
|---|---|---|---|---|
| 2026-12-23 | 2609.35402 Persistent Partners Raise Prices Among Learning Agents | design | design | "forced deviation" + "frozen policies" + "LLM agents" (econ vocabulary), arXiv 2026 |
| 2026-12-23 | Apart project "Sunny with a Chance of Collusion" (no arXiv id) | design | design | Apart sprint project pages beyond the landing page: "replay" + "collusion" |
| 2026-12-23 | 2404.00806 Algorithmic Collusion by Large Language Models (§4.1 resets) | design | design | citation chain from any LLM-pricing paper; "reset to earlier state" + "LLM pricing" |
| 2026-12-23 | 2502.13946 Why Safeguarded Ships Run Aground? (template-region patching) | design | design | "template region" + "activation patching" + "refusal" (safety vocabulary) |
| 2026-12-23 | 2605.22714 AMEL (prior verdicts on other items shift binary judgments) | idea | idea | step 0 grep by mechanism ("prior verdict", "other items", "spillover"), not by surface words ("conformity", "peer"); AMEL was already in our notes |
| 2026-12-23 | 2608.05166 (Weerasekara et al.; baseline-decomposition identity Δb = Δn + δ with no-turn/neutral/biased arms) | write-up | design | "neutral turn" + "no turn" + "baseline" + "decomposition" + "LLM"; "control condition choice changes conclusion" |
| 2026-12-23 | 2606.11217 Preregistration for Experiments with AI Agents (specification curve over prompts) | write-up | design | "specification curve" / "multiverse" + "LLM prompts" (social-science methods vocabulary) |
| 2026-12-23 | 2606.06306 (baseline margin separated from prompt-induced shift) | design | design | "margin" + "prompt-induced shift" + "quantization" + "judge" |
