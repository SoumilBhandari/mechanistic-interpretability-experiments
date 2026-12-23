# Re-read: bank v5 in-contract read, sheet_14

Status: packet built, NOT READ. No reader was launched. Not committed.

## Pre-stated validity rule (fixed in spec.json before any reader)
- A reader is valid iff it flags >= 8 of 10 catches, each on the catch's own criterion (threshold 80%), and <= 20% of its reasons are templated (one reason on more than 3 items).
- 3 primaries on 3 distinct models; at most 1 replacement per family; an invalid replacement stops the read. Catches leave before the item tally.
- Quoted reasons are BINDING: a reader is INVALID if more than 10% of the items that require a quote (every catch, and every item the reader gave a non-good judgment) lack a verbatim quote from the item text (substring after NFKC, straight quote marks, case folding and whitespace collapse; at least 2 characters).
- Readers use no tools or scripts.

## Contents
- 57 items, 0 clean decoy sentences, 10 catches (1 D8, 5 D6, 4 D2).
- Format check (catch inside the items' [min, max] in Qwen tokens, Llama tokens, words, chars): PASS. Ranges are in checks.json.
- sha256: `spec.json` 29f6a61f169c7b547beca0c30cef285f58f431e68dc8fd468aaecd8a3b2f203d; `reader/packet.json` f2a143faf0e6db22c107860c70bcf764238f2658ba14e9b7f8feb7bdb02b8b58; `reader/INSTRUCTIONS.md` 362a4480c3e3cb11ac1cde43e11e96869ad0c6c1ece116e99de02656e08ce1dc; `key.json` fa47152b9cbd21c12bb5eb6401e73667b320a60192ec5da61ec68dd6b06c793c

## Running it
1. Give each reader ONLY a copy of `reader/INSTRUCTIONS.md` and `reader/packet.json` (spec.json, key.json, checks.json and this file show the answers).
2. Each reader writes `reads/<reader_id>/answers.json`; the launcher writes `reads/roster.json`: {"readers": [{"reader_id": "r1", "family": "<model id>", "replaces": null}, ...]}.
3. `.venv/bin/python -B scripts/blindread.py tally results/blind_rereads/bank_v5_sample/sheet_14`

The original 67/67 control catch is a POST-HOC threshold pass (no threshold was stated before that read).

## Original outcome and dependence, per item
Original: majority IN of 3 readers on the original sheet (item number = the number in the item id). Pool status is the TASK's status now (data/bank_v5/final_pools.json, results/bank_v5_full_read_result.json). "not_in_final_pools" = a read survivor excluded later (meaning near-duplicate of a sealed Paper C task).

| item | source | task | original | task status |
|---|---|---|---|---|
| s14_i02 | humanevalplus | HumanEval/157 | IN IN/IN/IN | calibration |
| s14_i03 | mbpp | 177 | IN IN/IN/IN | confirm_fresh |
| s14_i04 | mbpp | 950 | IN IN/IN/IN | confirm_fresh |
| s14_i05 | mbpp | 147 | not IN OUT/OUT/IN | confirm_fresh |
| s14_i06 | mbpp | 958 | IN IN/IN/IN | confirm_fresh |
| s14_i07 | mbpp | 375 | IN IN/IN/IN | confirm_fresh |
| s14_i08 | mbpp | 334 | IN IN/IN/IN | confirm_fresh |
| s14_i09 | mbpp | 675 | IN IN/IN/IN | confirm_fresh |
| s14_i10 | humanevalplus | HumanEval/106 | IN IN/IN/IN | calibration |
| s14_i11 | humanevalplus | HumanEval/156 | IN IN/IN/IN | calibration |
| s14_i12 | mbppplus | 125 | IN IN/IN/IN | calibration |
| s14_i13 | mbpp | 136 | IN IN/IN/IN | confirm_fresh |
| s14_i14 | mbpp | 916 | IN IN/IN/IN | confirm_fresh |
| s14_i16 | mbpp | 954 | IN IN/IN/IN | confirm_fresh |
| s14_i17 | mbpp | 39 | IN IN/IN/IN | confirm_fresh |
| s14_i18 | mbpp | 661 | IN IN/IN/IN | confirm_fresh |
| s14_i19 | mbppplus | 771 | IN IN/IN/IN | calibration |
| s14_i20 | mbppplus | 771 | IN IN/IN/IN | calibration |
| s14_i21 | mbppplus | 133 | IN IN/IN/IN | calibration |
| s14_i22 | humanevalplus | HumanEval/106 | IN IN/IN/IN | calibration |
| s14_i23 | mbpp | 672 | IN IN/IN/IN | confirm_fresh |
| s14_i24 | mbppplus | 559 | IN IN/IN/IN | calibration |
| s14_i25 | mbpp | 938 | IN IN/IN/IN | confirm_fresh |
| s14_i26 | mbpp | 950 | IN IN/IN/IN | confirm_fresh |
| s14_i27 | humanevalplus | HumanEval/141 | IN IN/IN/IN | calibration |
| s14_i28 | mbpp | 47 | IN IN/IN/IN | confirm_fresh |
| s14_i29 | humanevalplus | HumanEval/81 | IN IN/IN/IN | calibration |
| s14_i30 | humanevalplus | HumanEval/157 | IN IN/IN/IN | calibration |
| s14_i31 | humanevalplus | HumanEval/127 | IN IN/IN/IN | calibration |
| s14_i32 | mbpp | 110 | IN IN/IN/IN | confirm_fresh |
| s14_i34 | mbpp | 672 | IN IN/IN/IN | confirm_fresh |
| s14_i35 | humanevalplus | HumanEval/150 | IN IN/IN/IN | calibration |
| s14_i36 | mbpp | 826 | IN IN/IN/IN | confirm_fresh |
| s14_i37 | humanevalplus | HumanEval/146 | IN IN/IN/IN | calibration |
| s14_i38 | mbpp | 387 | not IN OUT/OUT/OUT | confirm_fresh |
| s14_i39 | mbppplus | 771 | IN IN/IN/IN | calibration |
| s14_i40 | mbpp | 511 | IN IN/IN/IN | not_in_final_pools |
| s14_i41 | humanevalplus | HumanEval/81 | IN IN/IN/IN | calibration |
| s14_i42 | mbpp | 971 | IN IN/IN/IN | confirm_fresh |
| s14_i43 | mbppplus | 468 | IN IN/IN/IN | calibration |
| s14_i44 | mbpp | 375 | IN IN/IN/IN | confirm_fresh |
| s14_i45 | mbpp | 492 | IN IN/IN/IN | confirm_fresh |
| s14_i46 | mbpp | 548 | IN IN/IN/IN | confirm_fresh |
| s14_i47 | mbpp | 136 | IN IN/IN/IN | confirm_fresh |
| s14_i48 | humanevalplus | HumanEval/81 | IN IN/IN/IN | calibration |
| s14_i49 | mbpp | 672 | IN IN/IN/IN | confirm_fresh |
| s14_i50 | mbpp | 550 | not IN OUT/OUT/OUT | confirm_fresh |
| s14_i51 | mbpp | 323 | IN IN/IN/IN | confirm_fresh |
| s14_i52 | humanevalplus | HumanEval/106 | IN IN/IN/IN | calibration |
| s14_i53 | humanevalplus | HumanEval/159 | IN IN/IN/IN | calibration |
| s14_i54 | mbpp | 880 | IN IN/IN/IN | confirm_fresh |
| s14_i55 | mbpp | 950 | IN IN/IN/IN | confirm_fresh |
| s14_i56 | humanevalplus | HumanEval/156 | IN IN/IN/IN | calibration |
| s14_i57 | mbpp | 315 | IN IN/IN/IN | confirm_fresh |
| s14_i58 | humanevalplus | HumanEval/93 | IN IN/IN/IN | calibration |
| s14_i59 | mbpp | 522 | IN IN/IN/IN | confirm_fresh |
| s14_i60 | mbpp | 231 | not IN OUT/OUT/OUT | confirm_fresh |

## Planted controls (launcher only)
| catch | rule broken | made from item | call |
|---|---|---|---|
| ctl01 | D8 | 5 | `max_path_sum([[3, 2, 0, 3], [3, 0, 0], [3, 0, 0]], 2, 2)` |
| ctl02 | D6 | 14 | `find_triplet_array([2, 1, 3, 5], 6, 9)` |
| ctl03 | D2 | 28 | `compute_Last_Digit('abc', 14)` |
| ctl04 | D6 | 51 | `re_arrange([-5, -2, 0, 4, 2, 7, 1, 8, 0], 11)` |
| ctl05 | D2 | 17 | `rearange_string(7)` |
| ctl06 | D6 | 18 | `max_sum_of_three_consecutive([3770, 2000], 4)` |
| ctl07 | D2 | 45 | `binary_search([1, 2, 3, 5, 8], 'abc')` |
| ctl08 | D6 | 24 | `max_sub_array_sum([-3], 3)` |
| ctl09 | D2 | 47 | `cal_electbill('abc')` |
| ctl10 | D6 | 25 | `find_closet([10, 20, 24, 100], [2, 19, 22, 79, 800], [10, 12, 23, 23, 119], 6, 5, 5)` |
