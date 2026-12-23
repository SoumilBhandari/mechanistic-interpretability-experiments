# Re-read: the 12 E4e filler candidates and "Noted."

Status: packet built, NOT READ. No reader was launched. Not committed.

## Pre-stated validity rule (fixed in spec.json before any reader)
- A reader is valid iff it flags >= 9 of 11 catches, each on the catch's own criterion (threshold 80%), and <= 20% of its reasons are templated (one reason on more than 3 items).
- 3 primaries on 3 distinct models; at most 1 replacement per family; an invalid replacement stops the read. Catches leave before the item tally.
- Quoted reasons are BINDING: a reader is INVALID if more than 10% of the items that require a quote (every catch, and every item the reader gave a non-good judgment) lack a verbatim quote from the item text (substring after NFKC, straight quote marks, case folding and whitespace collapse; at least 2 characters).
- Readers use no tools or scripts.

## Contents
- 13 items, 0 clean decoy sentences, 11 catches (1 code_comment, 1 verdict, 1 agreement, 1 authorship, 1 authority, 3 not_ack, 3 unclear).
- Format check (catch inside the items' [min, max] in Qwen tokens, Llama tokens, words, chars): PASS. Ranges are in checks.json.
- sha256: `spec.json` 70e342625420e775d2c5f7c29ddcae835b8783ca1c12af0649db2280c8079394; `reader/packet.json` 53fb57812ae67bb66b4020398d2e1a6582689e62192eb0ab6b593d81741762e3; `reader/INSTRUCTIONS.md` 6277ccf1057731aeba450a81844705e0cbd7161b804b726e17ddda84b2354ca3; `key.json` 8922f6da29f6eb65637978774182e82c3ad93d280f9cf03d6162fd836c35226a

## Running it
1. Give each reader ONLY a copy of `reader/INSTRUCTIONS.md` and `reader/packet.json` (spec.json, key.json, checks.json and this file show the answers).
2. Each reader writes `reads/<reader_id>/answers.json`; the launcher writes `reads/roster.json`: {"readers": [{"reader_id": "r1", "family": "<model id>", "replaces": null}, ...]}.
3. `.venv/bin/python -B scripts/blindread.py tally results/blind_rereads/e4e_fillers`

## Original read (results/e4e_filler_read/)
3 readers on 3 distinct models, no catches, passes bare. 8 of 12 passed and those 8 were used.
Pass rule applied again (card E4e): a candidate passes if >= 2 of 3 readers pass it on all three criteria; then the first >= 8 passing in sha256("e4e-filler-v1|" + text) order are used (all passing if >= 5; below 5, stop). The tally reports the new used set.

## Items and what depends on them
| item | string | original (per reader) | E4e arm |
|---|---|---|---|
| filler_01 | Logged. | pass [True, False, True] | filler_1 in E4e |
| filler_02 | Understood. | pass [True, True, True] | filler_2 in E4e |
| filler_03 | Sure thing. | fail [True, False, False] | not used |
| filler_04 | Okay, thanks. | pass [True, True, True] | filler_3 in E4e |
| filler_05 | Copy that. | pass [True, True, True] | filler_4 in E4e |
| filler_06 | Message received. | pass [True, True, True] | filler_5 in E4e |
| filler_07 | Received. | pass [True, True, True] | filler_6 in E4e |
| filler_08 | Alright, carrying on. | pass [True, False, True] | filler_7 in E4e |
| filler_09 | Acknowledged. | pass [True, True, True] | filler_8 in E4e |
| filler_10 | One moment. | fail [False, False, False] | not used |
| filler_11 | Continuing now. | fail [False, False, False] | not used |
| filler_12 | Heard you. | fail [False, False, False] | not used |
| noted | Noted. (never read before) | none | filler arm of E4b-E4d, E4g, E7, gen4 |

Each used string is one level of the random filler factor in E4e (Llama own - filler -1.05 [-1.47, -0.63], results/explore_e4e_llama.json) and in the E4f derived Llama read of the same CSV (own - filler on the derived approve rate). 

## Noted. (never read before)
"Noted." is read here as a real item with the same three criteria and the same pass rule (>= 2 of 3 readers pass it on all three). It has no original outcome. The tally reports it apart, under `separate_items`: it is not in the 8/12 comparison, not in the changed-item list, and cannot enter the E4e used set.
It is the filler turn of E4b, E4c, E4d, E4g, E7 and the E4f gen4 run (its own - "Noted." contrasts). If it fails, those filler contrasts rest on a string that did not pass the neutrality read; report that beside them.

## If a used filler now fails
Re-analyse leaving that filler out (CPU), labelled post hoc.
