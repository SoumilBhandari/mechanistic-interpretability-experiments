# Re-read: sample of the bank v5 full in-contract read

Status: packets built, NOT READ. No reader was launched. Not committed.

## Sheet choice and rule (fixed BEFORE any read; recorded 2026-12-23 13:42 EST)
Rule (deterministic): the 2 sheets of the 23 with the smallest sha256("reread-sheets-v1|sheet_NN"). That gives sheet_14 and sheet_20, so 2 sheets x 3 readers = 6 reader jobs (the advisor's ruling). No reader had been launched and no answers existed when this was recorded. An earlier build of this packet set had 6 sheets; the other 4 were removed unread.

## Original read
3 readers on 3 distinct models, bare IN / OUT / UNSURE, 67 planted controls, no threshold. **The original 67/67 is a POST-HOC threshold pass.** 1,281 real items, 6 tasks dropped.

## This re-read
- Each sheet directory is its own set: its own packet, key, validity (>= 8 of 10 controls answered OUT or UNSURE) and tally. Items are the sheet's real inputs, unchanged; the original controls are removed and 10 fresh ones planted.
- The original controls were located without the private key: a sheet item is a control iff its input breaks the D1-D9 domain predicate. Over all 23 sheets this gives exactly 1281 real and 67 control, matching the public manifest.
- Fresh controls use the original generator (bank_v5_full_read.control_input) and rules D2 / D6 / D8 / D3, least used first, one per task, never a (task, input) shown on any sheet, block length within the real items' range.
- This validates the procedure on a sample. It does not re-check the other 21 sheets.
- Task-level effect: an item that flips to not-IN does not by itself drop a task. A task drops only if no bug keeps a judged input with >= 2 IN, and the item-to-bug map is in the private key, so the tool reports item flips only.
- Weakness: the D2 controls (a string or int of the wrong type) are easy. With 8 of 10 needed and mostly 5 D2 + 5 D6, a valid reader must still catch at least 3 D6.

| set | items | catches | needed | items by task status | original not-IN | packet sha256 |
|---|---|---|---|---|---|---|
| sheet_14 | 57 | 10 | 8 | {'calibration': 23, 'confirm_fresh': 33, 'not_in_final_pools': 1} | 4 | f2a143faf0e6db22c107860c70bcf764238f2658ba14e9b7f8feb7bdb02b8b58 |
| sheet_20 | 57 | 10 | 8 | {'calibration': 22, 'confirm_fresh': 33, 'dropped_by_read': 2} | 3 | a149270933093460298941ee7e0256461cfb9e9a8dedf585f357c3c6a840201f |

## What live results depend on these items (per item: the task column in each sheet README)
- calibration (66 tasks, data/bank_v5/final_pools.json): the bank v5 rung calibration and its stability check (src/bank_v5_calib.py, src/bank_v5_stability.py). I saw no calibration output in results/ at build time.
- confirm_fresh (118 tasks): the CONFIRM pool of PREREG_B8_CONFIRM_QWEN.
- dropped_by_read: tasks the original read removed. A flip back to IN would put the drop in question.
- not_in_final_pools: read survivors excluded later (meaning near-duplicates of sealed Paper C tasks); nothing depends on them.
- The bank v5 yield dry run predates the read and does not depend on it.
