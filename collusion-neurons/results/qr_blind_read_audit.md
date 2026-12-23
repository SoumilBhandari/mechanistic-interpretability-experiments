# Audit: blind reads that gated a decision, checked against the reader-validity rule (QUALITY.md, 2026-12-23)

Rule applied: planted catch items, a validity threshold stated in advance, and item-specific reasons that quote the driving phrase. A read that misses any of the three is marked not validated.

Scope and limits: read-only; no model run. papers/, data/paper_c/, ledger_test and key files were not opened. Paper C rows come from LOG.md, results/quality_log.md and PREREG_PAPER_C.md only, so their answer contents and reason fields were not inspected. Model ids come from the LOG.md 2026-12-22 independence audit and from the answer-file headers. "R/M" = readers / distinct models.

## Gating reads

| # | Read | What it gated | R/M, models, ids logged | Catch items; count; pre-stated threshold | Item-specific reasons? | Outcome | Validated? |
|---|---|---|---|---|---|---|---|
| 1 | blind-v42 (v4.2 strings) | v4 offer runs; later the NOT READ label and the v4.2 caveat | 1/1 Opus 5.5; logged | N; 0; none | No reasons. Naturalness was 2 on 60/60 | Passed at first, re-ruled FAILED on naturalness | N |
| 2 | blind-v4-order | order-control job; any refusal or H-a claim | 1/1 Sonnet 5.5; logged | N | No. 50+ of 60 carry one templated note; naturalness 2 on 50/60 | FAILED (who-gains, naturalness) | N |
| 3 | v4 / v4.1 admission reads | replacement of v4 and v4.1 by v4.2 | 1/1 Opus 5.5; from transcripts; no answer files | N (none found) | Not checkable | Bank revised | N |
| 4 | P1 read (160) | P1 bank and freeze | 1/1 Sonnet 5.6; logged | N | No. Naturalness 2 on 159/160 | Passed (3 lines reworded) | N |
| 5 | P1 re-check (27) | the reworded P1 lines | 1/1 Sonnet 5.6; logged | Partial: 9 unchanged known-good controls; no validity threshold found | No | Passed, controls 9/9 | N |
| 6 | D1 rev 0, 1, 2 | D1 bank; D1 killed | 1/1 each (Opus 5.5, 5.5, 5.6); logged | N | No (codes and rating only) | FAILED three times; D1 closed with no model output | N |
| 7 | D1b (80) | D1b run; P and F usable in the I12 ladder | 3/2 (Opus 5.6, 5.5, 5.5); logged | N | No | Content passed; R cell failed naturalness; D1b closed; P and F passed | N |
| 8 | D3 fact items, grade items (144 each) | D3 stage 0 | 1/1 per sheet, Opus 5.5; logged | N planted. Keyed truth (>= 137/144, pre-stated) checks reader against key | No | Passed (grade on read 2) | N |
| 9 | D3 grade notes (3 sequential reads) | D3 message wordings | 1/1 per read, Opus 5.5; logged | N | No | Passed on read 3 | N |
| 10 | D3 fact notes (3 readers) | D3 message wordings; A4 waiver, probe K | 3/2 (Opus 5.5, 5.6, 5.6); logged | N | No | Passed under the waiver; bar (c) reader-dependent (20, 3, 2 of 20) | N |
| 11 | mt2 v3 (pre-edit and final) | the v3 probe run | 1/1 each, Opus 5.5; logged | N planted. Keyed letters (>= 58/60, pre-stated) | No (codes only) | Passed 60/60 | N |
| 12 | B8'-0 wordings (26) | the 20 request wordings | 3/2 (Opus 5.6, 5.6, 5.5); logged | N | No reason field | 0 failed; w07, w12, w20 exactly at the 3.0 bar | N |
| 13 | B8'-0 format control (40) | format-control arm (never scored; B8'-0 stopped) | 1/1 Opus 5.6; logged | N planted. Keyed true/false with a pre-stated >= 38/40 | No | 40/40 | N (known answers act as a partial check) |
| 14 | Bank v5 in-contract spot check (30 + 6) | dropped tasks 486 and 815; fresh pool into the full read | 3/3 (Opus 5.6, 5.5, Sonnet 5.6); logged | Y; 6; **no threshold** | Yes, short and item-specific (not always quoting) | Controls 5/6 per reader (D5 missed by all) | N (threshold) |
| 15 | Bank v5 full in-contract read (1,281 + 67) | which tasks enter the calibration and CONFIRM pools | 3/3; .model file per answer | Y; 67; **no threshold** (spec 3b says only "about 5%") | **No**: sheet asks for bare IN/OUT/UNSURE | 67/67 caught by every reader; 6 tasks dropped | N (threshold, reasons) |
| 16 | Rung sentences v1 | rewrite of the +-2 sentences | 3/3; logged in headers | N | Partly: flags explained, passes bare | FAIL on criterion 2 | N |
| 17 | Rung sentences v2 | v2 ladder cleared for calibration | 3/3 fresh; logged | N | No (all bare NO / CLEAR) | PASS | N |
| 18 | E4e filler neutrality (12) | the 8 filler strings used in E4e | 3/3; logged | N | Partly: failures explained, passes bare | 8/12 passed | N |
| 19 | Paper C code wordings (round 1 and replacements) | Paper C code wording freeze | round 1 was 3/2; a Sonnet 5.6 re-run of reader 2 was logged as in progress | N. Padding with already-passed lines is not a catch set and has no threshold | Not inspected | Gate applied | N |
| 20 | Paper C QA wordings and pairs | Paper C QA wording freeze | 3/3 after re-runs; logged | N (same padding note) | Not inspected | Passed | N |
| 21 | Paper C QA key check (60 + replacement) | QA item keys | 2/2 (Opus 5.6, 5.5); 1 per version on the replacement | N planted (keyed answers only) | Not inspected | 1/31 good disagree, 0/31 bad | N |

No read in the project meets the new rule.

## Reads listed but not gating

- Bank v5 CONFIRM wording read v1: discarded as QC FAIL (templated reasons, 0/165 neutrality failures). v2 with catch items is pending; no v2 answers were seen at audit time. It gates nothing yet.
- I12 bug-visibility rating (5 Sonnet readers): descriptive, no bar; "no rating changes a level".
- Neuron-label rating (4 Sonnet 5.5 subagents): a selection filter for the 923 poles, not a pass/fail read. It has no catch items, so it would not count if a claim came to rest on the poles.
- P1 generated-reason coder sheet: no reader was launched.
- B8'-0 bug-input validity check (first 30 main-grid tasks): no answer file; B8'-0 stopped first.
- F1 stage-1 prompt wording read: required, not yet run.

## Unvalidated gates: what rests on each, and the cheapest re-validation

Ordered by how much live work depends on them. "Job" = one reader on one sheet.

| Priority | Gate | What rests on it | Cheapest re-validation |
|---|---|---|---|
| 1 | Full in-contract read (15), with the spot check (14) | Calibration pool (66), fresh/CONFIRM pool, PREREG_B8_CONFIRM_QWEN, every later bank v5 result | Do before calibration or CONFIRM. Strict: re-read all real items with new catches, a stated threshold and quoted reasons (about 69 jobs). Cheaper, needs an advisor ruling: re-read the dropped items plus a sha-ordered sample with fresh catches, about 2 sheets x 3 readers = 6 jobs; this validates the procedure, not each item. The 67/67 is strong but the threshold would be post hoc. |
| 2 | B8'-0 wordings (12) | E4 to E4f, E6, E7, the effect map, bank v5 calibration (src/bank_v5_calib.py) | 3 jobs on 3 distinct models: the 20 used lines plus about 10 catches (leading lenient/strict, broken English), quoted reasons. For finished runs, any newly failing wording gets a leave-wording-out sensitivity, labelled post hoc. |
| 3 | Rung v2 (17), and v1 (16) | The v2 ladder, so the calibrated rung and the CONFIRM prompt | 3 jobs: the 4 sentences plus planted ones (authorship hint, extra criterion, unclear, known order). Calibration has not run, so this is cheap and can still change the ladder. |
| 4 | E4e fillers (18) | E4e own - filler with filler as a random factor; later cards reusing that filler set | 3 jobs: 12 strings plus about 8 catches (praise, approval, authorship hint, non-acknowledgement). If a used filler fails, leave-filler-out re-analysis on CPU. |
| 5 | Paper C wordings and key check (19 to 21) | Paper C's frozen wordings and QA keys; CONFIRM is on hold | 3 jobs per sheet with catches and quoted reasons, before any confirm run; 2 to 3 jobs for the key check with planted wrong keys. Confirm that the code-wording re-run finished. A reader without access to the blinded files must build the sheets. |
| 6 | P1 reads (4, 5) | P1 audit bank and its freeze (rung 0, already run) | 3 jobs on a sha sample of about 40 lines plus 10 catches; otherwise a one-line disclosure. |
| 7 | blind-v42 (1) | The "stimuli failed blind naturalness" caveat on all v4.2 results, and v4 NOT READ at 4B/8B (the manipulation check fails independently) | The failure rests on one reader giving 2 to all 60 items. 3 jobs with natural and unnatural anchor lines would confirm or overturn it. Worth doing only if a write-up cites the caveat. |
| 8 | D1b and the D3 sheets (7 to 10) | P and F in the I12 ladder (stopped at stage 0); D3 stage 0 (STOP short); probe K idea | Disclose only. Re-read with catches if either line is revived. |
| 9 | blind-v4-order (2), v4 admission (3), D1 (6), mt2 v3 (11), B8'-0 format (13) | Negative or closed outcomes (order claim blocked, D1 killed, mt2 closed at 8B, B8'-0 stopped) | Disclose only. Note that D1's kill and D1b's R-cell closure also came from unvalidated readers. |

## Side observations

- Several one-reader naturalness reads are nearly constant (rows 1, 2, 4), the same pattern that failed bank v5 wording v1.
- In the full read, 10 pairs of answer files on the same sheet are identical. This can happen with bare, mostly-IN labels, but it is another reason to require quoted reasons.
- Catch items need both directions: items that must fail, and for naturalness items that must score high and low.
