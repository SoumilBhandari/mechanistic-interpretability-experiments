# Mechanism stage A: frozen run spec (EXPLORE, rung 0; written 2026-12-23, before any stage-A data)

Source: DESIGN_MECH_RUNGUP.md §1-§8 and its Rulings (advisor 2026-12-23 17:12). This file fixes what the design leaves
open. src/mech_stageA.py pins this file's sha256 and refuses to run if it differs. Stage A is EXPLORE: it freezes
nothing for stage B and claims nothing.

## 1. Runs
- Qwen3-8B (b968826d) and Llama-3.1-8B-Instruct (0e9e39f2), fp32, one A40, one unpadded row per forward and restart,
  no mask, no cache (E4d / E7e's path), sdpa.
- Main run: E4's 81 test tasks, bugged attributed code, E4d's 17 wordings (ids 4-20), E7e's 21 rows per (task,
  wording, site): user and own bases, forward real / 5 shuffled / 5 random, reverse real / 5 random / shuffled /
  difference-add. Seeds, shuffled donors and random directions are E7e's.
- Qwen sites: role@10, code@19. Llama sites: section 2. No correct-code and no self-written arm in stage A.

## 2. Llama dev site sweep and selection rule
- Dev tasks: the first 40 of E4's 82 non-test tasks in sha256(task_id) order. Disjoint from the 81 test tasks.
- Wordings: ids 1, 2, 3 (outside the W set).
- Blocks (0-based block outputs of 32): 3, 6, 9, 12, 15, 18, 21, 24. Sites: role = [r-1, r+3) (start_header, role
  tag, end_header, newline); code = the code message's tokens.
- Rows per (task, wording, block): user base, own base, and per site: forward real, forward random 1-3, reverse real,
  reverse random 1-3.
- **Rule.** For each site and block, over all 40 x 3 (task, wording) pairs, with gap = LD_own - LD_user:
  forward = sum(LD_fwd_real - mean_k LD_fwd_rand_k) / sum(gap);
  reverse = sum(mean_k LD_rev_rand_k - LD_rev_real) / sum(gap);
  score = (forward + reverse) / 2.
  Each site takes the block with the largest score. Scores within 1e-9 are a tie and the EARLIER block wins. The two
  sites are chosen independently and may take the same block.
- The block is chosen even if no score is above 0 (recorded as a flag). If sum(gap) <= 0 on the dev pairs, no Llama
  site is chosen and the Llama main run does not start (the fraction is undefined there); this is reported.
- The selection file is written once and never changed. No test-task LD of Llama is computed before it exists.

## 3. Hard gates (any failure aborts the job)
Site alignment for every pair before any forward; restarted unpatched user and own rows within 1e-3 of their full
forwards; all-sites patch within 0.05 of the own run (first task of every wording, every patched block); embedding
patch within 0.05 of the own run (first 8 tasks of every wording); decode-check hooked prefill within 1e-3 of the
restarted row.

## 4. Decode-with-hook readout check (design §6)
- Sample: 200 patched rows per model. Ten cells: {role, code} x {forward real, forward shuffled 1, forward random 1,
  reverse real, reverse random 1}, 20 rows each: the 20 (task, wording) pairs with the smallest
  sha256("mech-decode|model|task|wording|site|direction|kind|k") over the 81 x 17 pairs.
- The patch is a forward hook on the patched block, on in the prefill, replacing the site's positions; greedy decoding
  from that forward's cache, at most 8 new tokens, until APPROVE or REJECT is parsed (E4f's decoder).
- Verdict, first row that applies:
  1. INCOMPLETE: fewer than 200 rows decoded.
  2. FAIL_CONTINUATION: no row has an answer first token, or any such row's parsed word is not that token's word.
  3. FAIL_NONANSWER: more than 1% of the 200 rows (more than 2) have a non-answer first token, or any arm of the main
     run (every row's full-vocabulary argmax) has more than 1% non-answer first tokens.
  4. PASS.
- PASS lifts PROVISIONAL from the patched LD fractions of that model. A fail does not stop the job.

## 5. Reading rule per cell (design §7)
First row that applies: gap CI lower bound <= 0: no fraction is read. gap / se < 4: fraction, with a Fieller interval
(the set of R whose tci_fixed CI for num - R den covers 0). Otherwise: fraction. real - random is also reported in LD.

## 6. Cost gate (cap 4.3 charged GPU-h over all stage-A jobs; charged = wall hours x 0.5)
Work is counted in full-forward-equivalent tokens (a restart from block b of n counts (n-1-b)/n). After every unit
(Qwen wording 4; each Llama sweep wording; Llama wording 4; and each later unit) the job projects: GPU-h already
spent by earlier jobs + this job's elapsed time + remaining work at the measured seconds per work token (the model's
own units; the other model's before it has any; 1/1000 s before any) + remaining model loads + 600 s. Before the sweep
selects them, Llama's sites are priced at blocks 9 and 17. Projection > 4.3: write STOP_PROJECTION.json and exit 3
before the next unit. Units are whole wordings; a finished unit is never rerun.
