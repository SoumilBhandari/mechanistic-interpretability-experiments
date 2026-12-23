# E7e feasibility (written 2026-12-23 11:31 EST; CPU, tokenizer only, no model run)

Source: `scripts/explore_e7e_specs.py --project`.

## Measured timings used
| job | runner seconds | path |
|---|---|---|
| explore_e7_patch_qwen (E7) | 6711.6 | 13-row batches |
| explore_e7b_qwen | 2414.0 | 13-row batches (0.04165 s per prompt token of a task-wording) |
| explore_e7c_qwen | 2198.2 | 13-row batches (0.03791 s per prompt token of a task-wording) |
| explore_e7d_qwen | 3277.8 | 13-row batches |
| explore_e4d_qwen | 5831.9 (in-job 5758.0) | batch 1, 16,524 forwards, 3,802,380 tokens |
| explore_e4d_llama | 4108.1 | batch 1 |

Batch-1 rate: 5758.0 / 3,802,380 = 1.5143 ms per token (0.3485 s per forward, E4d Qwen).

## Arithmetic (W = 17, 81 tasks)
- Restarted rows per (task, wording, block): user, own; forward real + 5 shuffled + 5 random; reverse real + 5 random; E7d's shuffled and difference-add = 21.
- A restart from block l is charged (35 − l)/36 of a full forward: block 10 = 25/36, block 19 = 16/36. NOT measured separately at batch 1.
- Full-forward equivalents per (task, wording): 2 + 21 × (25 + 16)/36 = 25.917.
- Prompt tokens over 81 tasks × 17 wordings: 318,004.
- Main loop: 25.917 × 318,004 × 1.5143 ms = 12,480 s (734 s per wording).
- One-off: embedding gate 3 × 31,276 tokens; all-sites gate 2 × (41/36) × the first task's tokens; donor pass 37,660 tokens; layout check 102,070 tokens; 60 s load. Together with the main loop: 12,909 s.
- **Projection: 12,909 s = 216 min (3.59 h).** At × 1.3 (restart overhead unmeasured): 16,782 s = 280 min. Both are under the 5 h cap. W = 12 would be 9,194 s.
- **W = 17** (all of E4d's ids 4–20).
- In-job guard 290 min with E7's predictive rule (safety 1.5 × the next wording): at × 1.3 the 17th wording still starts (about 16,900 s predicted end against 17,400 s).
- Cost of E7d's two reverse arms (beyond E7 and E7c's controls): 2 of 21 rows, about 17 min of the 216.

## CI of the ratio
Linearisation plus `scripts/tci_fixed.py` (details in `src/explore_e7e.py`). Simulation: `results/explore_e7e_ratio_ci_sim.txt` (T = 81, 20,000 sims per entry, components from the 3-wording E7 / E7c / E7d CSVs).

## Builder readings (ambiguities; literal or wider reading taken, for one ruling)
1. "E7b's and E7c's forward + reverse patches at role@10 and code@19": E7b ran no role@10 forward patch and no forward controls; the forward cells at these sites are E7's (E7b is E7's supplement). Forward = E7's real, shuffled and random conditions. Alternative: E7b's forward real only, which has no role@10 cell and no control.
2. "The SAME random and shuffled controls": E7c's reverse had random only. E7d's task-shuffled reverse (and its difference-add beside-arm) was added as reported-only. Alternative: omit (saves about 17 min).
3. Shuffled forward donors: E7's rule (donor differences from the run's first wording, id 4, reused for all wordings). The job records how far each task's own difference moves across wordings (meta.wording_identity_max_rel). Alternative: donor differences at the same wording.
4. Pre-stated reading: the paired real − random CI above 0 (E7 run note (1), E7c's Reading), not "fraction CI lower bound above the random CI upper bound".
5. "Calibrated CI for the ratio": linearisation, not the delta method on two separate tci means (the same first-order quantity, but separate se values would drop the num–den covariance) and not Fieller.
6. Claim-grade label: the pilot's wording variance comes from 3 wordings, so the label waits for the simulation on this run's own components (--own). At 16 × the pilot wording covariance coverage falls to 0.927.
7. "Layout check": E7's `layout_check` (recorded, not a gate) plus E7's site-alignment asserts (hard). E7b and E7c ran no `layout_check`.
8. Embedding gate: E7b / E7c's first 8 test tasks in sha order, now on all 17 wordings.
9. Run order is wording-major (E7 was task-major), so that a capped run keeps every task for N wordings.
10. No repeat-run noise floor inside the job; the reported agreement with E4d's CSV (same path, same prompts: token ids checked equal for 81 tasks × 17 wordings × user and own) stands in for it.
