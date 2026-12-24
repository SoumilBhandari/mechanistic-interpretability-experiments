# Compute budget: Delta allocation bkfk-delta-gpu (advisor, 2026-12-23 17:37 EST)

## Facts, measured today
- **Balance:** `accounts` shows 2,966 of 3,000 charged GPU-h left, so 34 have been used.
- **The allocation is SHARED.** From `sreport` (billing-min / 60,000 = charged h), the 2026 usage is: Soumil 4.1, **another user 26.9**, total 31.0. We do not control the whole 3,000.
- **Our measured ledger** (results/cloud/LEDGER.md): 4.1 GPU-h / 6.3 charged (it equals sreport on closed windows: 2.437 = 2.437 month-to-date; the earlier "over-count" was sreport's rollup lag; corrected 2026-12-23).
- **The horizon** runs to ~2027-11 (about 11 months). An even split is ≤ 270 charged h/month for EVERYONE on the allocation.

## Envelope (charged GPU-h; OUR share, pending Soumil's split with the other user)
| Line | Through Jan 2027 | Rest of horizon | Notes |
|---|---|---|---|
| Flagship F1 (stage 0, gate, mechanism) | ≤ 300 | ≤ 900 | gated: every stage needs a timing chunk + an explicit yes |
| B8′ line (CONFIRM, map, mechanism rung-up) | ≤ 40 | ≤ 150 | |
| Paper C | ≤ 30 | ≤ 60 | |
| Baseline-sensitivity work + other bets | ≤ 25 | ≤ 100 | |
| Novelty / exploration | ≤ 15 | ≤ 150 | |
| **Reserve (never planned)** | | **≥ 600** | reruns, reviewer requests, new flagship arms |
**The total plan ceiling is ~2,370 of 2,966.** It's reduced 1:1 for any usage by the other user beyond their share.

## Rules (hard, enforced or procedural)
1. **Every job** has its own prefix cap, a timing unit first, and a re-projection gate (in place).
2. **A monthly global cap per calendar month** (all our streams), checked by the controller, with a STOP and a report at 80%.
3. **A daily reconciliation** of the ledger against `accounts` and `sreport` (ours vs the other user) goes in the daily inefficiency review.
4. **The cheapest valid configuration by default:**
   - the batch queue (1×), not interactive (2×), unless a 1-h chunk is required;
   - A40 (500/GPU-h batch), not A100 (2× A40), unless memory forces it;
   - bf16, with fp32 only where the instrument needs it. [Corrected 2026-12-23: the bf16 + fp32 agreement subsample was retracted by simulation (WARRANT). For sampled outcomes, a bf16-only result is rung 0, and fp32 goes only on the primary arms.]
5. **Early stops for large studies:** the cost guards only (caps, re-projection). [Corrected 2026-12-23: futility looks were dropped after the v3.2 simulation showed they save ~nothing and damage the null verdict.]
6. **Prove on small before big:** the design, debugging and dry runs happen on the Mac or a CPU node, or with a ≤ 8B proxy; the 27B only runs frozen, dry-run-passed jobs.
7. **No manual parallel copies** while a stream is enabled (the S1 incident).

## Monthly cap ruling (2026-12-23, advisor)
- **The sustainable rate for the WHOLE account** to 2027-11-30 is 264.5 charged h/month.
- **Our monthly cap is 150 charged h/month,** across all our streams, until Soumil and the other user agree a split. Raising it needs Soumil's explicit yes, per month.
- **The January envelope above (flagship ≤ 300) is superseded:** with the cap, flagship spend in January is ≤ ~110. The gate is sized to fit, or it spans months.
- **Coverage gaps** (cq_submit, manual sbatch, run_p1_chunks, already-queued jobs) count in the reconciliation and are checked against the cap BY HAND before each such submit.

## Spend plan (2026-12-23, advisor; Soumil: "i dont want to run through compute too fast")
**Already approved, not yet run (charged GPU-h, upper bounds):** flagship stage 0 46, Qwen confirmation 4.0, mechanism stage A 4.3, four-model test 14 (timing ~1.9 extra on the fast queue). Total ≤ ~70, inside this month's cap of 150.

**The flagship is the only big spender.** Its full run is 173–432 h, and it never gets approved as one block. It goes in stages, and each stage needs a written go/no-go before the next one is asked for:
1. stage 0 pilot (≤46, approved) → does the game behave, and what do the measured rates say about cost?
2. stage 1, the partner gate on a small slice (≤60) → is there any partner effect worth chasing?
3. only then, the confirmatory run, split across months to stay under 150/month.

A stage that misses its bar stops the line, and its hours go back to the pool.

**Everything else:** at most 20 h per job without a fresh ask. Mac first, Delta only for what the Mac can't run. No job without a written "what decision does this change".

**Pace check:** the horizon is ~11 months, so even our 150/month cap would use about half of the allocation's remaining 2,966 h. The rest stays as headroom for the other user and for surprises. The daily inefficiency review reports spend against plan.
