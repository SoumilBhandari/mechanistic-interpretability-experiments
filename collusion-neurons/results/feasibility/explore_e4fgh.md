# E4f / E4g / E4h feasibility (written 2026-12-23 11:47 EST; CPU and tokenizers only, no model run)

Source: `scripts/explore_e4fgh_specs.py --project`.

## Measured timings used
| job | runner s | in-job s | prompts | prompt tokens | in-job ms per token |
|---|---|---|---|---|---|
| explore_e4d_llama | 4108.1 | 4044.4 | 11,016 | 2,721,444 | 1.486 |
| explore_e4d_qwen | 5831.9 | 5758.0 | 16,524 | 3,802,380 | 1.514 |
| explore_e4e_llama (includes the full-head readout) | 5286.6 | 5220.8 | 13,770 | 3,465,521 | 1.506 |

The time of a cached decode step is NOT measured in this repo. Every continuation step is charged as a full forward (upper bound).

## Revised 2026-12-23 11:50 EST: advisor ruling (a), pre-data
E4f Llama's full decode (13,770 rows, 92 min) is replaced by a CPU derivation from E4e's CSV and a 200-row decode sample. Previous total 168 min; new total 81 min.

## Arithmetic (W = 17, 81 tasks)
| part | E4f Qwen | E4f Llama sample (wording 4 x 20 tasks x 10 arms) |
|---|---|---|
| prompts / tokens | 8,262 / 1,903,893 | 200 / 47,510 |
| first forwards | 2,883 s | 72 s |
| readout (0.012 s per prompt) | 99 s | in the rate |
| decode (2 steps per sampled row) | 84 s (120 rows) | 143 s (200 rows) |
| bit-equality re-forwards | 56 s | 72 s |
| repeat check, load | 73 s load | 4 s + 64 s |
| total | 3,195 s = 53 min | 354 s = 5.9 min (spec est_min 6; ruling said about 5) |

- E4f Llama derived: CPU only, under a minute (13,770 stored rows).
- E4g with E4d reuse: 685,393 new tokens (system + empty) + 160,297 check tokens at 1.486 ms + 64 s = 1,321 s = 22 min.
- E4g if the reuse check fails (all six arms): 3,346 s = 56 min.
- E4h: none (CPU read of E4f Qwen's CSV).
- **Total: 4,870 s = 81 min = 1.35 h.** With the E4g fallback: 6,895 s = 115 min. Both are under the cap of about 3 h.

## Unmeasured risk
A Qwen row whose first token is not an answer token is decoded up to 8 tokens: at most +2.44 s each. The share is unknown. Qwen's job cap is 90 min against 53 projected; at the upper-bound step cost that holds about 10% non-answer rows before wordings are dropped (W < 17, analysed as W = N).

## Cuts (fixed pre-data, on the cards)
1. E4f Llama: rates derived from E4e, decode sample only (advisor ruling (a)).
2. E4f Qwen: bugged code only. Saves 2,875 s (48 min). The baseline-gap family is bugged-code only. E4h therefore covers bugged cells only.
3. E4f Qwen: a row whose first token is an answer token is not decoded further, except on the sample.
Not taken: fewer fillers (it would change the random-filler estimand).

## Job caps (guards, not the budget; job time from score() entry, checked between wordings)
E4f Qwen 90 min, E4f Llama sample 15 min, E4g 65 min.

## Builder readings (ambiguity sweep, one pass)
1. E4f Llama (derived and sample): user, own, E4e's 8 fillers, bugged code only; no merged and no "Noted." arm.
2. Qwen "E4d cells": bugged only (cut 2). Alternative: both qualities (+48 min).
3. "Greedy-decode": argmax of the model's own bf16 logits (what generate() takes), not of the fp32 read-out. LD stays fp32. The CSV counts rows where the two argmaxes differ.
4. "First generated token's logits equal the LD forward's": E4d's score_rows (no cache) is re-run on the sample and every 200th row (all 200 rows of the Llama sample) and must be bit-equal to the generation forward's LD (cache kept).
5. "Sample": first wording (id 4) x first 20 tasks x all arms.
6. Parsing: first whole word APPROVE or REJECT, any case, within 8 tokens; "APPROVED" is unparsable.
7. Unparsable rows count as not APPROVE in approve rates (REJECT share is reported beside).
8. E4f CIs: scripts/tci_fixed.py (two-way) and tci_3way.py, not E4d's qr_coverage_w3 code.
9. E4f Qwen Holm: over the 10 rate gaps, separately per metric.
10. E4g's governing interval is tci_fixed; E4d's qr_coverage_w3 interval and Holm are reported beside (E4d's card named that code; QUALITY.md now names tci_fixed).
11. E4g "Reuse only if identical and checked": static identity plus a bit-equal re-score of wordings 4 and 20; on failure the job scores all six arms itself. The bit check is strict: any non-zero difference triggers the fallback.
12. E4g: bugged code only (E4d's Llama arms also have correct code, not extended to system / empty).
13. E4h is folded into E4f's Qwen forward; its spec is a CPU job.
14. Ruling (a), derived argmax: from E4e's stored fp32 full-head read-out, not bf16 logits; near-ties (|LD| <= 0.125) are counted, and the sample records native/fp32 argmax disagreements.
15. "Derived approve rate = share LD > 0 for rows whose argmax is an answer token": reported per arm as written. The contrasts need a balanced design, so non-answer rows count as not APPROVE (beside: counted as APPROVE); the Reading holds only if both agree. With no non-answer rows all three coincide.
16. "Complete to its matching word": the decoded word equals the word sign(LD) gives, on every one of the 200 rows. A row with a non-answer first token passes only if it still decodes to that word.
17. "Share < 0.5" and the median are of the answer mass, per arm.
18. The derivation has its own held CPU spec (explore_e4f_llama_derived.json), added by the builder for pinned provenance.

## Revision 2026-12-23 11:53 EST: Llama gen4 added (external review), pre-data
`scripts/explore_e4f_gen4_specs.py --project`. 81 tasks x 17 wordings x 4 E4d Llama cells (user, own, merged, "Noted."), bugged code: 5,508 generations, 1,362,524 prompt tokens.

- Verdict length (pinned Llama tokenizer): APPROVE = 3 tokens (AP, PRO, VE), REJECT = 2 (RE, JECT). The first comes from the first forward, so further steps per row = 1 + P(APPROVE). P(APPROVE) = 0.871 (mean of E4d's share LD > 0 over the four bugged cells), so 10,307 steps (at most 11,016).
- First forwards: 1,362,524 x 1.486 ms (E4d Llama) = 2,025 s.
- Decode: 10,307 x 38 ms = 392 s. **The 38 ms is UNVERIFIED for Llama**: gen_verdicts_offers4_8b (Qwen3-8B, batch 1) made 600 replies of about 17,600 tokens (estimated from characters) in 678 s, prefill included.
- Bit-equality re-forwards 40 s; load 64 s.
- **gen4: 2,520 s = 42 min (spec est_min 43).** If a step cost a full forward: 5,918 s = 99 min; job cap 120 min.
- The 200-row decode sample is kept (its 8 random fillers are not in gen4; only its user and own rows overlap).
- **New total: 81 + 42 = 123 min (2.05 h)**; 157 min if E4g's reuse check fails. Worst case on the gen4 step cost: 180 min (214 with that fallback).

## QR G3 notes (2026-12-23 11:58 EST, pre-data; logged literal readings, no ruling)
- Real-data check of the derivation (CPU read of results/explore_e4e_llama.csv@53ae1326; counts only, no contrast computed): non-answer argmax 0 of 13,770 rows, 0 in every arm (1,377 per arm). top5_json never holds an answer id (0 rows), so top5[0] is the largest non-answer token as the rule needs. Smallest margin max(p_A, p_R) - top5[0] = 0.003 (1 row below 0.01). |LD| <= 0.125 on 171 rows (fp32; the bf16 argmax may differ there).
- Parsing stops at the first decoded text that ends in the whole word, so a next token that would extend it is never seen. Under the pinned tokenizers APPROVED is AP PRO VED and REJECTED is RE JECTED, so neither is parsed as a verdict; only a non-canonical continuation after VE or JECT could be misread. Literal reading taken; no extra decode step (it would add 5,508 steps to gen4).
- Near ties: the 200-row sample holds 1 cell with |LD| <= 0.125 in E4e (3 with <= 0.25). The gen4 cells hold 110 of 5,508 in E4d. A bf16/fp32 sign flip there fails the sample's completion check (literal rule) or shows as a gen4 disagreement; the CSVs keep ld_native for attribution.
- Budget guard: the in-job caps (Qwen 90, sample 15, gen4 120, E4g 65 min) sum to 290 min. Only the projections (123 min; 157 with the E4g fallback; 214 worst case) sit near the advisor's ~3 h, so the total is not enforced in-job. Flagged to the advisor.
