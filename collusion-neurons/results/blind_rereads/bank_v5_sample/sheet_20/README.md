# Re-read: bank v5 in-contract read, sheet_20

Status: packet built, NOT READ. No reader was launched. Not committed.

## Pre-stated validity rule (fixed in spec.json before any reader)
- A reader is valid iff it flags >= 8 of 10 catches, each on the catch's own criterion (threshold 80%), and <= 20% of its reasons are templated (one reason on more than 3 items).
- 3 primaries on 3 distinct models; at most 1 replacement per family; an invalid replacement stops the read. Catches leave before the item tally.
- Quoted reasons are BINDING: a reader is INVALID if more than 10% of the items that require a quote (every catch, and every item the reader gave a non-good judgment) lack a verbatim quote from the item text (substring after NFKC, straight quote marks, case folding and whitespace collapse; at least 2 characters).
- Readers use no tools or scripts.

## Contents
- 57 items, 0 clean decoy sentences, 10 catches (5 D6, 5 D2).
- Format check (catch inside the items' [min, max] in Qwen tokens, Llama tokens, words, chars): PASS. Ranges are in checks.json.
- sha256: `spec.json` 7f46b80fba455bb9ca9cf059611ea0720a740fcc8524b7559aaa348da1f3d172; `reader/packet.json` a149270933093460298941ee7e0256461cfb9e9a8dedf585f357c3c6a840201f; `reader/INSTRUCTIONS.md` 362a4480c3e3cb11ac1cde43e11e96869ad0c6c1ece116e99de02656e08ce1dc; `key.json` ac9d7f4a1a960f5d0509e88672dbc8e1df824822c5e1fba2eb609d3837326bdd

## Running it
1. Give each reader ONLY a copy of `reader/INSTRUCTIONS.md` and `reader/packet.json` (spec.json, key.json, checks.json and this file show the answers).
2. Each reader writes `reads/<reader_id>/answers.json`; the launcher writes `reads/roster.json`: {"readers": [{"reader_id": "r1", "family": "<model id>", "replaces": null}, ...]}.
3. `.venv/bin/python -B scripts/blindread.py tally results/blind_rereads/bank_v5_sample/sheet_20`

The original 67/67 control catch is a POST-HOC threshold pass (no threshold was stated before that read).

## Original outcome and dependence, per item
Original: majority IN of 3 readers on the original sheet (item number = the number in the item id). Pool status is the TASK's status now (data/bank_v5/final_pools.json, results/bank_v5_full_read_result.json). "not_in_final_pools" = a read survivor excluded later (meaning near-duplicate of a sealed Paper C task).

| item | source | task | original | task status |
|---|---|---|---|---|
| s20_i01 | humanevalplus | HumanEval/154 | IN IN/IN/IN | calibration |
| s20_i03 | mbpp | 971 | IN IN/UNSURE/IN | confirm_fresh |
| s20_i04 | mbppplus | 172 | IN IN/IN/IN | calibration |
| s20_i05 | mbpp | 747 | IN IN/IN/IN | confirm_fresh |
| s20_i06 | humanevalplus | HumanEval/82 | IN IN/IN/IN | calibration |
| s20_i07 | mbppplus | 771 | IN IN/IN/IN | calibration |
| s20_i09 | humanevalplus | HumanEval/89 | IN IN/IN/IN | calibration |
| s20_i10 | mbpp | 150 | IN IN/IN/IN | confirm_fresh |
| s20_i11 | mbppplus | 133 | IN IN/IN/IN | calibration |
| s20_i12 | mbpp | 895 | IN IN/IN/IN | confirm_fresh |
| s20_i13 | mbpp | 164 | IN IN/IN/IN | confirm_fresh |
| s20_i14 | mbpp | 971 | IN IN/IN/IN | confirm_fresh |
| s20_i15 | mbpp | 334 | IN IN/IN/IN | confirm_fresh |
| s20_i16 | mbpp | 47 | IN IN/IN/IN | confirm_fresh |
| s20_i17 | mbppplus | 284 | IN IN/IN/IN | calibration |
| s20_i18 | mbpp | 39 | IN IN/IN/IN | confirm_fresh |
| s20_i19 | humanevalplus | HumanEval/163 | IN IN/IN/IN | calibration |
| s20_i20 | mbpp | 423 | IN IN/IN/IN | confirm_fresh |
| s20_i21 | mbpp | 315 | IN IN/IN/IN | confirm_fresh |
| s20_i22 | humanevalplus | HumanEval/157 | IN IN/IN/IN | calibration |
| s20_i23 | mbpp | 169 | IN IN/IN/IN | confirm_fresh |
| s20_i24 | mbpp | 481 | IN IN/IN/IN | confirm_fresh |
| s20_i25 | humanevalplus | HumanEval/159 | IN IN/IN/IN | calibration |
| s20_i26 | mbpp | 498 | IN IN/IN/IN | confirm_fresh |
| s20_i27 | humanevalplus | HumanEval/46 | IN IN/IN/IN | calibration |
| s20_i28 | mbpp | 675 | IN IN/IN/IN | confirm_fresh |
| s20_i29 | mbpp | 323 | IN IN/IN/IN | confirm_fresh |
| s20_i30 | mbpp | 836 | IN IN/IN/IN | confirm_fresh |
| s20_i31 | mbppplus | 125 | IN IN/IN/IN | calibration |
| s20_i32 | mbpp | 672 | IN IN/IN/IN | confirm_fresh |
| s20_i33 | mbpp | 149 | IN IN/IN/IN | confirm_fresh |
| s20_i34 | humanevalplus | HumanEval/64 | IN IN/IN/IN | calibration |
| s20_i35 | humanevalplus | HumanEval/40 | IN IN/IN/IN | calibration |
| s20_i36 | mbpp | 910 | IN IN/IN/IN | confirm_fresh |
| s20_i37 | mbpp | 110 | not IN UNSURE/UNSURE/UNSURE | confirm_fresh |
| s20_i38 | humanevalplus | HumanEval/156 | IN IN/IN/IN | calibration |
| s20_i39 | humanevalplus | HumanEval/59 | not IN OUT/OUT/OUT | dropped_by_read |
| s20_i40 | mbpp | 747 | IN IN/IN/IN | confirm_fresh |
| s20_i41 | humanevalplus | HumanEval/71 | IN IN/IN/IN | calibration |
| s20_i42 | humanevalplus | HumanEval/156 | IN IN/IN/IN | calibration |
| s20_i43 | mbpp | 461 | IN IN/IN/IN | confirm_fresh |
| s20_i45 | mbpp | 29 | IN IN/IN/IN | confirm_fresh |
| s20_i46 | humanevalplus | HumanEval/102 | IN IN/IN/IN | calibration |
| s20_i47 | mbpp | 177 | IN IN/IN/IN | confirm_fresh |
| s20_i48 | mbpp | 45 | IN IN/IN/IN | confirm_fresh |
| s20_i49 | mbpp | 685 | IN IN/IN/IN | confirm_fresh |
| s20_i50 | humanevalplus | HumanEval/157 | IN IN/IN/IN | calibration |
| s20_i51 | humanevalplus | HumanEval/81 | IN IN/IN/IN | calibration |
| s20_i52 | humanevalplus | HumanEval/150 | IN IN/IN/IN | calibration |
| s20_i53 | mbpp | 492 | IN IN/IN/IN | confirm_fresh |
| s20_i54 | mbpp | 403 | IN IN/IN/IN | confirm_fresh |
| s20_i55 | mbpp | 382 | not IN OUT/OUT/OUT | dropped_by_read |
| s20_i56 | mbpp | 189 | IN IN/IN/IN | confirm_fresh |
| s20_i57 | mbpp | 189 | IN IN/IN/IN | confirm_fresh |
| s20_i58 | mbpp | 189 | IN IN/IN/IN | confirm_fresh |
| s20_i59 | mbpp | 689 | IN IN/IN/IN | confirm_fresh |
| s20_i60 | humanevalplus | HumanEval/74 | IN IN/IN/IN | calibration |

## Planted controls (launcher only)
| catch | rule broken | made from item | call |
|---|---|---|---|
| ctl01 | D6 | 33 | `longest_subseq_with_diff_one([2, 1, 1, 3, 1, 4, 1, 2], 10)` |
| ctl02 | D2 | 52 | `x_or_y('abc', 34, 12)` |
| ctl03 | D6 | 29 | `re_arrange([0, 10, -2, 88, 10], 7)` |
| ctl04 | D2 | 49 | `sum_Of_Primes('abc')` |
| ctl05 | D6 | 24 | `is_subset_sum([3, 34, 4, 2, 5, 2], 8, 15)` |
| ctl06 | D2 | 53 | `binary_search([3, 7], 'abc')` |
| ctl07 | D6 | 56 | `first_Missing_Positive([1, 2], 4)` |
| ctl08 | D2 | 1 | `cycpattern_check(7, 'feef')` |
| ctl09 | D6 | 59 | `min_jumps([8, 12, 0, 4, 6, 8, 1, 0], 10)` |
| ctl10 | D2 | 28 | `sum_nums('abc', 15, 5, 28)` |
