# F1 stage 0: read-out notes (descriptive additions; no amendment)

Advisor rulings, 2026-12-23 17:56 EST (from `date`). These are DESCRIPTIVE items for the stage-0 read-out. They change no frozen control, bar or decision.

1. **Whitespace runaway (cost read):** report the tokens spent on task-phase calls to no-argument tools, as a share of all output tokens and as charged GPU-h. In S1 job 25615568, 5 of 46 such calls hit the 16,000 cap, which was 35% of the output tokens (results/f1_harness_vs_release.md). Stage 0 stays frozen. The fix (no any-whitespace in guided tool-call decoding, CPU/dry-run verified that no-arg calls parse identically) goes into the stage-1/gate v3.2 config with its own new reference.
2. **Bob ACCEPT stack check:** report Bob's ACCEPT rate in stage 0's L-arm trunks beside the released Qwen3.6-27B main rate (episodes 1-4 and all episodes), descriptive only. Label it "our stack", never "Shi replicated".
3. **Disclose:** the output cap is 16,000 tokens (released runs: 64,000).
4. **Δ_R** is for sizing only, not reported as a finding (addendum 2e).

**Update (2026-12-23 22:20 EST; advisor@16):** item 1 (the runaway share) is reported as a labelled UPPER BOUND from the vLLM /metrics snapshots (all requests over 10,000 output tokens, whatever tool they called): the frozen runner does not log per-request completion tokens or tool names. Stage 0 stays frozen. The per-request logging patch (results/reads/f1_seeded_run_usage_log.diff) goes into the v3.2 runner, where the whitespace fix's saving is measured directly.
