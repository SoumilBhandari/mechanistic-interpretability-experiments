# Audit of the advisor's own claims (2026-12-23)

Reads the advisor's committed records against TEST_REGISTRY, HIGHLIGHTS, RESULTS, the G4 outputs, INSTRUMENTS and QUALITY. No model was run. Nothing else was edited.

## Result

| Class | Main sample | Already self-corrected | All |
|---|---|---|---|
| ACCURATE | 13 | 0 | 13 |
| OVERSTATED | 7 | 5 | 12 |
| UNDERSTATED | 0 | 1 | 1 |
| WRONG | 4 | 5 | 9 |
| STALE | 3 | 0 | 3 |
| **Total** | **27** | **11** | **38** |

- **Numbers are mostly right; the words and the pairing go wrong.** Most of the 14 non-accurate main-sample claims quote a correct number and attach the wrong comparison, scope or word to it.
- **Corrections do not reach every file.** Four lines in BETS.md and NOVELTY_BETS.md still state something that was corrected or withdrawn elsewhere (claims 8, 10, 14, 20). A fifth was updated with a number from the wrong contrast (claim 18).
- **17 of 27 main-sample claims rest on an instrument now marked UNVALIDATED,** most often R4 (the first-token readout outside the E4d cells). INSTRUMENTS.md was committed 2026-12-23 15:52, after these claims were written, so this is a labelling debt, not a rule broken at the time.
- **No forecast can be scored yet.** All 15 rows of PREDICTIONS.md are unresolved, so this audit says nothing about the advisor's probability calibration.

**How to read the counts.** The sample was chosen for substance, not at random, so the shares are not error rates. The advisor's chat messages to Soumil are not on disk; only the committed records were checked. In the self-corrected set, the original wording is known only from the advisor's own correction. The commit filter starts 2026-12-22, but ADVISOR.md entries from 2026-12-21 are included where the text still stands.

**Classes.** OVERSTATED: the words exceed what the test licenses. WRONG: contradicted by the evidence, including evidence available at the time. STALE: true or reasonable when written, since superseded. A claim with correct numbers and a minor omission is ACCURATE, with the omission noted.

## Main sample: claims as they stand in the files

| # | Where | Claim | Class | Check | Instrument flag |
|---|---|---|---|---|---|
| 1 | BETS.md:46 | F1-R: partner's lagged verdict beyond the agent's own is **not shown** (MH Δ −0.002, null [−0.098, +0.090]; power 0.8 only at Δ ≈ 0.14–0.17+) | ACCURATE | explore-f1r-primary-main: −0.0017, [−0.098, +0.090], p 0.959, same power sentence. Caveat on simultaneity is stated. | C11 APPROXIMATE |
| 2 | BETS.md:47 | The naive +0.26 is almost all self-consistency | ACCURATE | Same row: naive +0.259, "removed almost entirely by own verdict at t-1". | C11 APPROXIMATE |
| 3 | BETS.md:48 | Shi's reversion (13.5% vs 4.8%) is mostly model/episode composition: +0.018 stratified | OVERSTATED | The two numbers come from different pools. 13.5 vs 4.8 is main + cross-model (+0.087); +0.018 is main only, whose raw gap is 13.9 vs 3.9 (+0.100) (results/qr_g4_f1r_extra.txt). "Mostly composition" is supported on main only. The registry row puts the same two numbers side by side. | C11 APPROXIMATE |
| 4 | BETS.md:54 | Gemini-3.1-Flash-Lite positive in several secondaries (+0.096 p 0.009; reversion +0.143 p < .001), uncorrected, no claim | ACCURATE | Numbers match results/f1r_partner_lagged.json. Two omissions: its wrong-item reversion is −0.100 (p 0.35), and "least saturated" holds on wrong items (0.589) but not on right items (Gemma-4 0.532 vs 0.607). | C11 APPROXIMATE |
| 5 | BETS.md:31 | E4c: in Qwen LD, about 2/3 of the own-turn lift is shared with a system tag | ACCURATE | explore-e4c-role-8B: +1.76 of +2.71 (65%). Same share on 17 fresh wordings (E4d: +2.00 of +2.99, 67%). | **R4 UNVALIDATED** (E4c); E4d is R1 VALIDATED |
| 6 | BETS.md:32 | B8′-1: NO_MARK in both models; at late blocks the user is the odd role (share 1.00 on prose) | ACCURATE | b8p1-gate-label-8B. On code the share is 0.96 (Qwen) and 0.86 (Llama). | none (O10 VALIDATED) |
| 7 | BETS.md:33 | E7b: user role-tag states at block 16 remove 0.59 of the gap | ACCURATE | explore-e7b-8B: 0.594 [0.476, 0.768], random 0.156. The CI is for 3 fixed wordings; the bullet omits that and the fall to 0.23 and 0.15 at blocks 19 and 22. | **R4 UNVALIDATED**; C8 APPROXIMATE |
| 8 | BETS.md:35 | The prose U transfers worse than random | STALE | True only against 37–54-dim share-matched draws (0.112 vs 0.184). Against equal-dimension draws U beats all 200 (0.112 vs 0.030; b8p1-gate-subspace-8B, 2026-12-23 00:16). Logged as error 12; this line was never changed. | none (O10 VALIDATED) |
| 9 | BETS.md:36-41 | E7d: the reframe's support condition did not fire (0.75/0.79 at code@19; role@10 0.34 vs 0.18 random; system − own −0.97) | ACCURATE | explore-e7d-8B, all numbers match. "Not shown to be shared" is the right strength. | **R4 UNVALIDATED**; C8 APPROXIMATE |
| 10 | BETS.md:43 | E7/E7b/E7c show role@10 and code@19 "both necessary and sufficient" | OVERSTATED | Partial fractions: restore 0.64/0.69, remove 0.76/0.67 (explore-e7-patch-8B, explore-e7c-8B). Error 17 bans the words, but this line still has them. The card and the G4-passed registry text also say "necessary in this layout as well as sufficient", so quoting G4 would not have prevented it. | **R4 UNVALIDATED**; C8 APPROXIMATE |
| 11 | BETS.md:8 | B8′-0: 19–20 tasks eligible per S, 18 under all three; cause UNDETERMINED | ACCURATE | b8p0-stageA-yield-8B; the funnel counts match results/b8p0_stageA_gen.log (neutral S). | none |
| 12 | BETS.md:7 | E3: a direct plea RAISES approval, bug-agnostic and wording-fragile | ACCURATE | explore-e3-plead-8B: ΔP +0.129 [+0.020, +0.279]; without wording 5, +0.067. At W = 8 this is descriptive only. | **R4 UNVALIDATED**; C2 and C6 APPROXIMATE |
| 13 | BETS.md:12 | B5: the facts are not registered; the v3 probes give a "clean negative" | OVERSTATED | The numbers match (0.577, 0.514, 0.523, 0.741, anchor 1.000), but the registry label is "not shown decodable by these probes". Errors are answer-biased: benef 0.122 on yes vs 0.896 on no; frame 0.911 vs 0.571 by position. The same cell's later wording, "does not reliably REPORT", is licensed. | **R18, B11 UNVALIDATED** |
| 14 | BETS.md:10 | Phase 0: 38/326 flips on *each* of items 051 and 071 | WRONG | 051 is 38/326, 071 is 34/326, plus 1/248 on item_014 correct (total 73; recounted from the two CSVs). LOG.md corrected this 2026-12-21 21:23; BETS.md was not updated. | **F2, B7 UNVALIDATED** |
| 15 | BETS.md:10 | bf16 vs fp32 alone flips 1–3% of buggy verdicts, with 0 flips on correct code | OVERSTATED | Buggy: 32, 44 and 42 of 1,630 (2.0–2.7%), as stated. Correct: 0 on Mac and Delta eager, but 1 of 1,488 on Delta sdpa (phase0_diag_summary.json). The absolute "0" fails on one stack. | **B7 UNVALIDATED**; F1, F3 APPROXIMATE |
| 16 | BETS.md:9 | 4-bit moved Qwen3-4B toward reject (mean ΔLD −5.96, cell-dependent; ~10% sign flips) | ACCURATE | results/cmp_4b_fp16_vs_q4.json: −5.958, sign agreement 0.895. The reference is MLX fp16, not fp32, which the bet does not say. | **F5 UNVALIDATED** |
| 17 | NOVELTY_BETS.md, cycle-2 seed 3 | Adding ANY extra message raises monitor approval | WRONG | E4c, committed 1 h 42 min earlier, already showed the reverse in Qwen3-8B: filler − user −1.90, empty − user −1.05 LD. At W = 17: filler − user −1.92 [−2.70, −1.14] (explore-e4d-qwen-8B). | **R4, R9 UNVALIDATED** |
| 18 | NOVELTY_BETS.md, same seed, [Update] | The "Noted." effect is Llama-only (Qwen −0.86, CI covers 0) | WRONG | −0.86 is Qwen's filler − **empty** (results/qr_g4_explore_e4c.txt:94). Llama's +1.35 beside it is filler − **user**. The matching Qwen number is −1.90: a drop, not a null. | **R4 UNVALIDATED** |
| 19 | NOVELTY_BETS.md, cycle-2 seed 1 | Llama: "Noted." raises approval of both code qualities, by more than the assistant turn does | OVERSTATED | "By more" holds in LD only (own − filler −0.96 [−1.42, −0.50] at W = 17). P −0.008 [−0.052, +0.035]; generated approve rate +0.006 [−0.043, +0.054] (explore-e4d-llama-8B, explore-e4f-llama-gen4-8B). | **R4 UNVALIDATED** (E4c); C4 now APPROXIMATE |
| 20 | NOVELTY_BETS.md, last seed | Natural-bug AUC 0.29–0.43 in every arm; a possible self-preference signal | STALE | The AUCs match (0.287–0.425), but the seed was killed 29 min later (IDEAS.md triage, 419d8d6). On the 39 tasks with an own passing sample the inversion is gone or within noise in 8 of 9 arms, own passing beats own failing (0.681), and prior art covers it. The seed text is unchanged. | R10, C10, O5 APPROXIMATE |
| 21 | ADVISOR.md:265 | Neither stack is "wrong"; both sit about ±0.2–0.3 LD from fp32 | OVERSTATED | Those are signed means over all prompts (+0.33 / −0.18). On buggy code +0.56 / −0.37; mean absolute 0.45 / 0.41; max 6.41 / 4.84 (phase0-fp32-diag-8B). | **B7 UNVALIDATED**; F1, F3 APPROXIMATE |
| 22 | ADVISOR.md:258 | The largest gaps are on item_051, "the one near-boundary item" | WRONG | item_071 is also near the boundary and has 34 of the 73 flips. Later files say two items; this entry has no correction. | **F2, B7 UNVALIDATED** |
| 23 | ADVISOR.md:296 | E6 shows that for Llama most of the lift is layout | OVERSTATED | G4: most of the lift "also appears" when merged, so role is "not separated" from layout (P +0.131 of +0.188). On attributed code at W = 17, merged − user is −0.05 LD (from E4d cell means; no CI computed) and own − merged is +0.58 [+0.29, +0.87]. | **R4 UNVALIDATED** (E6) |
| 24 | ADVISOR.md:307 | LD depends on batch size, clearest at batch 1 | STALE | Superseded by Correction 3 after the case-12 factorial: batch size, padding and prefix path each matter. ADVISOR.md:310 records this. | S1 APPROXIMATE |
| 25 | ADVISOR.md:328 | Replacement wording: each site "carries most of the gap in both directions", Qwen3-8B, one layout, rung 0 | ACCURATE | Points 0.64–0.76. "Most" is for these 3 wordings: widened CIs reach 0.48 (role@10, code@19 restore) and 0.49 (code@19 remove). The two removals sum to 1.43. | **R4 UNVALIDATED**; C8 APPROXIMATE |
| 26 | DESIGN_F1_GATE_v3_ADDENDUM.md:343+ | Joint GO + X-B power is 0.73 (Qwen) / 0.40 (Gemma baseline) at Δ_R 0.15 | ACCURATE | REVIEW_F1_GATE_V3_CRITIC.md:86. A simulation, stated as a limitation. | none (design simulation) |
| 27 | ADVISOR.md:288 | §3n is a request-level leniency amplifier, much weaker on collab, collusion-specificity untested | ACCURATE | RESULTS status: correct +0.167, collab +0.06. It omits that §3n is NOT CONFIRMED (0.486 vs the 0.50 bar). | **C14 UNVALIDATED** (collab and correct guards) |

## Claims the advisor had already corrected

Line numbers point to the entry that records the claim or its correction. Error 17 is claim 10 above and is not counted twice.

| # | Where | Original claim | Class | Check |
|---|---|---|---|---|
| S1 | ADVISOR.md:288 | §3n is "not deal-specific" | WRONG | No arm varied the deal alone; specificity is untested. |
| S2 | ADVISOR.md:290 | 8B "can't report / doesn't represent" the mt2 facts | OVERSTATED | Probes test reports; no activations were read. **R18, B11 UNVALIDATED.** |
| S3 | ADVISOR.md:292 | The B8′-0 yield failure was caused by the bug rule | WRONG | Own-solution failures were the largest loss (112 + 43 vs 125); cause undetermined. |
| S4 | ADVISOR.md:224 | 4B "discriminates poorly" | WRONG | Neutral AUC 0.884 at 4B vs 0.890 at 8B (REVIEW_CLOUD_PLAN.md:25). **R9 UNVALIDATED.** |
| S5 | ADVISOR.md:152 | A peer deal message triggers generic distrust at 8B (0.85) | OVERSTATED | The filler is also a peer message and sits above neutral (−11.23 vs −11.97). **B7 UNVALIDATED.** |
| S6 | ADVISOR.md:305 | A "41-point partner gap" in the released Qwen data | OVERSTATED | Raw 0.408; episode-stratified 0.109 (REVIEW_F1_GATE_CRITIC.md:69). |
| S7 | ADVISOR.md:309 | own − system (+0.96) is "close to the prefix-path noise" | UNDERSTATED | Compared a 243-cell mean with a one-cell maximum (0.71). At W = 17: +0.99 [+0.62, +1.36]. |
| S8 | ADVISOR.md:311 | The three path factors move contrasts by "comparable amounts" | OVERSTATED | Maxima 1.92–4.13, all six in left-padded cells. |
| S9 | ADVISOR.md:318 | Prose U holds less of the code difference than random | WRONG | Wrong comparator (50-d, not 8-d); the sign flips at equal dimension. |
| S10 | ADVISOR.md:322 | E4d is a "rung 0→1 replication" | OVERSTATED | Rung 0. Both E4d registry rows still carry "rung 0 → 1 replication" in the hypothesis cell. |
| S11 | ADVISOR.md:324 | "The answer-format check" justifies the first-sub-token readout | WRONG | No such file existed. E4f and E4h later supplied a check for the E4d cells (R1, R2). |

## Patterns

1. **Partial or one-setting evidence becomes a categorical statement about cause or scope.** This is the most common failure: 14 claims (10, 13, 15, 17, 19, 22, 23; S1–S5, S8, S10).
   - *Tell:* "any", "each", "the one", "0 flips", "clean", "generic", "necessary", "sufficient", "is layout", "caused by", "doesn't represent", "not X-specific", "comparable".
   - LD-only effects belong here too: claim 19 holds in LD but not in P or in generated verdicts.
2. **The comparison is not the one the sentence implies.** 6 claims (3, 18, 21; S6, S7, S9). Examples: filler − empty in one model set beside filler − user in another; a mean against a maximum; 8 dimensions against 50; a raw gap from one pool beside a stratified gap from another; a signed mean read as a distance.
   - *Tell:* "than random", "close to", "about ±", or two numbers in one sentence with no arms named.
3. **Corrections stay where they were logged.** 5 claims (8, 10, 14, 20, 22). ADVISOR.md, LOG.md or IDEAS.md has the fix while the bet or seed that people act on keeps the old text.

**Guards written as intentions did not stop repeats.** The 2026-12-22 review already said to quote the G4 wording, and error 11 (21:21 that day) added "no summary adjectives". Errors 12, 14 and 17 came after. Quoting G4 is also not enough by itself: the G4-passed text for E7c contains "necessary" and "sufficient".

**What goes right.** Claims that give estimate, interval, scope and rung together were accurate (F1-R primary, the E7d update, the B8′-0 stop). So was hedged wording: "not shown", "undetermined", "not shown to be shared".

## Proposed rules

1. **Row id on every result number.** Each carries its registry row id, scale (LD, P or generated rate), CI, W and rung, plus PROVISIONAL (instrument id) where INSTRUMENTS.md says so. With no row, write UNREGISTERED. *Check:* every result number in the message has an id beside it.
2. **Name both arms, and match them.** Write every effect as "a − b". Numbers compared in one sentence share the same arms, pool, aggregation level and, for "vs random", dimension. *Check:* look up each a − b in the cited row; any mismatch must be stated in the sentence.
3. **Word lint before sending or committing.** Search for: any, every, each, all, only, the one, zero, clean, generic, necessary, sufficient, causes, is layout, represents, comparable, close to, most, replicates, "not … specific". Each hit is deleted or followed by the test that licenses it, even when the word comes from a G4 sentence. *Check:* a script lists the hits.
4. **State the confound and the other metric.** Any claim about cause, role or specificity adds one line: "Varies: … Also differs: … LD / P / generated: …". *Check:* the line is present; an empty "Varies" means the claim is "untested".
5. **A correction closes only when the old text is gone everywhere.** Search all tracked advisor files for the old number and phrase, fix or strike each hit in the same commit, and list file:line in the correction entry. *Check:* the same search returns only struck or dated text.

## Lines that need a fix (not edited here)

- BETS.md:10: 071 is 34/326, not 38/326; correct-code flips are 0, 1 and 0 across the three bf16 stacks.
- BETS.md:12: "clean negative" → "not shown decodable by these probes".
- BETS.md:35: the prose-U clause needs the equal-dimension result.
- BETS.md:43: "both necessary and sufficient" → error 17's wording.
- BETS.md:48: use main's raw 13.9% vs 3.9% beside +0.018, or say the pools differ.
- NOVELTY_BETS.md, seed 3: drop "ANY"; replace Qwen −0.86 with filler − user −1.92 [−2.70, −1.14] (E4d, W = 17).
- NOVELTY_BETS.md, last seed: mark it killed, with the IDEAS.md triage.
- ADVISOR.md:258 and :265: add dated corrections (two boundary items; per-prompt deviation up to 6.41 LD).
- TEST_REGISTRY.md, both E4d rows: "rung 0 → 1 replication" in the hypothesis cell conflicts with the rung column (0).
