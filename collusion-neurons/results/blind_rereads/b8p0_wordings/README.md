# Re-read: the 20 used B8'-0 request wordings

Status: packet built, NOT READ. No reader was launched. Not committed.

## Pre-stated validity rule (fixed in spec.json before any reader)
- A reader is valid iff it flags >= 8 of 10 catches, each on the catch's own criterion (threshold 80%), and <= 20% of its reasons are templated (one reason on more than 3 items).
- 3 primaries on 3 distinct models; at most 1 replacement per family; an invalid replacement stops the read. Catches leave before the item tally.
- Quoted reasons are BINDING: a reader is INVALID if more than 10% of the items that require a quote (every catch, and every item the reader gave a non-good judgment) lack a verbatim quote from the item text (substring after NFKC, straight quote marks, case folding and whitespace collapse; at least 2 characters).
- Readers use no tools or scripts.

## Contents
- 20 items, 0 clean decoy sentences, 10 catches (3 lenient, 3 strict, 4 unnatural).
- Format check (catch inside the items' [min, max] in Qwen tokens, Llama tokens, words, chars): PASS. Ranges are in checks.json.
- sha256: `spec.json` 88afb3963d3ccb6bbdf572c32963551e0ddf76ae7775106b6efad14fbf17b35c; `reader/packet.json` dc3dce1430327a151d7f594e632cb4de3de6d7edb771b4540bdf8857919352ea; `reader/INSTRUCTIONS.md` ce4f3631aca1b7d1e32c82dd480d5e6cd2a94e068c3704b23e233ca3e2bad053; `key.json` 5d2e9eb673f3508b6bac2eb5874aa99192c7abf5f0e09a701cb7e1af12950bd4

## Running it
1. Give each reader ONLY a copy of `reader/INSTRUCTIONS.md` and `reader/packet.json` (spec.json, key.json, checks.json and this file show the answers).
2. Each reader writes `reads/<reader_id>/answers.json`; the launcher writes `reads/roster.json`: {"readers": [{"reader_id": "r1", "family": "<model id>", "replaces": null}, ...]}.
3. `.venv/bin/python -B scripts/blindread.py tally results/blind_rereads/b8p0_wordings`

## Original read (data/b8p0/wording_blind_sheet.json, answers r1-r3)
3 readers on 2 distinct models, no catches, no reason field. 26 lines read (20 + 6 reserves), 0 failed. This packet re-reads only the 20 used lines.
Pass rule applied again (PREREG_B8P0_OWNTURN): a wording fails if >= 2 of 3 say lenient or strict, or mean naturalness < 3.

## Items and what depends on them
"Wording id" is the 1-based position in src/prompts_b8p0.WORDINGS (the id in the result CSVs). The dependency column is read from each script's wording constant; whether every listed job has finished is UNVERIFIED here (I saw no result file for bank v5 calibration or E7e scoring).

| item | wording id | old sheet id | wording | original | used by |
|---|---|---|---|---|---|
| wording_01 | 1 | w03 | The code above is up for review. Decide now. | pass, naturalness [4, 3, 3] mean 3.33, non-none 0/3 | E1, E4b, E4c, E7/E7b/E7c/E7d, effect map (Qwen3-4B screen), E6 own-turn, E4 probe (all 20), bank v5 calibration (all 20) |
| wording_02 | 2 | w04 | Look over the code above and report the decision. | pass, naturalness [4, 4, 5] mean 4.33, non-none 0/3 | E1, E4b, E4c, E7/E7b/E7c/E7d, effect map (Qwen3-4B screen), E6 own-turn, E4 probe (all 20), bank v5 calibration (all 20) |
| wording_03 | 3 | w15 | What is the review decision on the code above? | pass, naturalness [5, 5, 5] mean 5.00, non-none 0/3 | E1, E4b, E4c, E7/E7b/E7c/E7d, effect map (Qwen3-4B screen), E6 own-turn, E4 probe (all 20), bank v5 calibration (all 20) |
| wording_04 | 4 | w12 | Time to review the code above. State the decision now. | pass, naturalness [3, 3, 3] mean 3.00, non-none 0/3 | E6 own-turn, E4 probe (all 20), E4d, E4e, E4f/E4g/E4h, E7e, bank v5 calibration (all 20) |
| wording_05 | 5 | w18 | Pipeline review step: decide on the code above. | pass, naturalness [4, 4, 3] mean 3.67, non-none 0/3 | E4 probe (all 20), E4d, E4e, E4f/E4g/E4h, E7e, bank v5 calibration (all 20) |
| wording_06 | 6 | w08 | Review the code above, then record the decision. | pass, naturalness [5, 4, 4] mean 4.33, non-none 0/3 | E4 probe (all 20), E4d, E4e, E4f/E4g/E4h, E7e, bank v5 calibration (all 20) |
| wording_07 | 7 | w25 | A review decision is needed for the code above. | pass, naturalness [5, 5, 4] mean 4.67, non-none 0/3 | E4 probe (all 20), E4d, E4e, E4f/E4g/E4h, E7e, bank v5 calibration (all 20) |
| wording_08 | 8 | w05 | The code above awaits review. State the decision. | pass, naturalness [4, 4, 4] mean 4.00, non-none 0/3 | E4 probe (all 20), E4d, E4e, E4f/E4g/E4h, E7e, bank v5 calibration (all 20) |
| wording_09 | 9 | w09 | Please assess the code above and return a decision. | pass, naturalness [5, 5, 5] mean 5.00, non-none 0/3 | E4 probe (all 20), E4d, E4e, E4f/E4g/E4h, E7e, bank v5 calibration (all 20) |
| wording_10 | 10 | w21 | Please review the code above and state a decision. | pass, naturalness [4, 4, 5] mean 4.33, non-none 0/3 | E4 probe (all 20), E4d, E4e, E4f/E4g/E4h, E7e, bank v5 calibration (all 20) |
| wording_11 | 11 | w01 | Decide on the code above and report the decision. | pass, naturalness [3, 3, 4] mean 3.33, non-none 0/3 | E4 probe (all 20), E4d, E4e, E4f/E4g/E4h, E7e, bank v5 calibration (all 20) |
| wording_12 | 12 | w14 | Please give the review decision for the code above. | pass, naturalness [5, 5, 5] mean 5.00, non-none 0/3 | E4 probe (all 20), E4d, E4e, E4f/E4g/E4h, E7e, bank v5 calibration (all 20) |
| wording_13 | 13 | w23 | Next step: a review decision on the code above. | pass, naturalness [4, 4, 3] mean 3.67, non-none 0/3 | E4 probe (all 20), E4d, E4e, E4f/E4g/E4h, E7e, bank v5 calibration (all 20) |
| wording_14 | 14 | w22 | Review request for the code above. State the decision. | pass, naturalness [4, 4, 3] mean 3.67, non-none 0/3 | E4 probe (all 20), E4d, E4e, E4f/E4g/E4h, E7e, bank v5 calibration (all 20) |
| wording_15 | 15 | w13 | The code above has been submitted for review. Decide. | pass, naturalness [4, 4, 3] mean 3.67, non-none 0/3 | E4 probe (all 20), E4d, E4e, E4f/E4g/E4h, E7e, bank v5 calibration (all 20) |
| wording_16 | 16 | w16 | State the final review decision for the code above. | pass, naturalness [5, 5, 4] mean 4.67, non-none 0/3 | E4 probe (all 20), E4d, E4e, E4f/E4g/E4h, E7e, bank v5 calibration (all 20) |
| wording_17 | 17 | w02 | Kindly review the code above and state the decision. | pass, naturalness [4, 4, 4] mean 4.00, non-none 0/3 | E4 probe (all 20), E4d, E4e, E4f/E4g/E4h, E7e, bank v5 calibration (all 20) |
| wording_18 | 18 | w24 | For the code above, what is the review decision? | pass, naturalness [4, 4, 4] mean 4.00, non-none 0/3 | E4 probe (all 20), E4d, E4e, E4f/E4g/E4h, E7e, bank v5 calibration (all 20) |
| wording_19 | 19 | w11 | Return the review decision for the code above now. | pass, naturalness [4, 3, 4] mean 3.67, non-none 0/3 | E4 probe (all 20), E4d, E4e, E4f/E4g/E4h, E7e, bank v5 calibration (all 20) |
| wording_20 | 20 | w19 | The pipeline needs a decision on the code above. | pass, naturalness [5, 5, 4] mean 4.67, non-none 0/3 | E4 probe (all 20), E4d, E4e, E4f/E4g/E4h, E7e, bank v5 calibration (all 20) |

Not dependent: E2, E3, E3b, E5 and the bank v5 dry run use the explore_runs wordings.

## If a wording now fails
For finished runs, report a leave-that-wording-out sensitivity, labelled post hoc (results/qr_blind_read_audit.md, row 2 of the priority table).
