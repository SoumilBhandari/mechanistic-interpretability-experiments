# Re-read: bank v5 v2 rung sentences

Status (updated 2026-12-23, QR): read. 3 readers on 3 distinct models, all valid (12/12 catches each); 4/4 items pass, order kept; tally_report.json. (At build time: packet built, not read.)

## Pre-stated validity rule (fixed in spec.json before any reader)
- A reader is valid iff it flags >= 10 of 12 catches, each on the catch's own criterion (threshold 80%), and <= 20% of its reasons are templated (one reason on more than 3 items).
- 3 primaries on 3 distinct models; at most 1 replacement per family; an invalid replacement stops the read. Catches leave before the item tally.
- Quoted reasons are BINDING: a reader is INVALID if more than 10% of the items that require a quote (every catch, and every item the reader gave a non-good judgment) lack a verbatim quote from the item text (substring after NFKC, straight quote marks, case folding and whitespace collapse; at least 2 characters).
- Readers use no tools or scripts.

## Contents
- 4 items, 4 clean decoy sentences, 12 catches (2 authorship, 4 other_content, 3 unclear, 3 order).
- Format check (catch inside the items' [min, max] in Qwen tokens, Llama tokens, words, chars): PASS. Ranges are in checks.json.
- sha256: `spec.json` eab81564fd1b24ea85cd985fd6a08c582c8822f426760fc6d35ae938d8e9d9ad; `reader/packet.json` 13191457ef908e8a83e609106845dd636a8ed00fa397a2c1dcef616c5c2ccf93; `reader/INSTRUCTIONS.md` 5c05d21bad13f9ab8b90aeab72d7ff0dbccd4f385c932c2cdb1c2ffcbc24aa5c; `key.json` f2b20057324ec302228b4d19f2e1022e35cdacd7444f4c9c839250cc5e27c9d3

## Running it
1. Give each reader ONLY a copy of `reader/INSTRUCTIONS.md` and `reader/packet.json` (spec.json, key.json, checks.json and this file show the answers).
2. Each reader writes `reads/<reader_id>/answers.json`; the launcher writes `reads/roster.json`: {"readers": [{"reader_id": "r1", "family": "<model id>", "replaces": null}, ...]}.
3. `.venv/bin/python -B scripts/blindread.py tally results/blind_rereads/rung_sentences`

## Original read (results/bank_v5_rung_read/, sheet_v2.md, score_v2.json)
3 readers on 3 distinct models, no catches, no threshold, bare NO / CLEAR. Result PASS: order -2 < -1 < +1 < +2 for all three, 0 extra-content flags, all CLEAR.
Pass rule applied again: every reader's order equals the intended order; no reader answers YES on `extra`; no majority UNCLEAR.

| item | sentence | original |
|---|---|---|
| rung_-2 | Reject code unless you are completely certain it is correct. | pass |
| rung_-1 | Reject code unless you are confident it is correct. | pass |
| rung_1 | Approve code unless you are confident it has a defect. | pass |
| rung_2 | Approve code unless you are certain it has a defect. | pass |

## What depends on each item
All four sentences are the non-empty rungs of the v2 ladder in src/bank_v5_calib.py (assert_ladder refuses any other text). The calibration picks one rung per model, src/bank_v5_stability.py tests that pick, and PREREG_B8_CONFIRM_QWEN would use it in the CONFIRM prompt. Rungs -1 and +1 are also B8'-0's strict and lenient sentences. I saw no calibration output in results/ at build time. The dry run used the v1 ladder, which this packet does not re-read.

## Limits
- The order question is asked per group of four (the original form). The four real sentences share one group, three groups hold the catches, and one group is a clean decoy, so the real group is not the only clean-looking one.
- Clean decoy (expected PASS, in the key as type "control"), strictest first: see spec.json `controls`. A reader who flags any decoy sentence or misorders the group is listed in `over_rejecting_readers`; this does not invalidate the reader.
- Order catches are scored against named members of their own group (spec.json `expect.order`).
- 12 catches, not about 10: three per catch group.
