# Mac backlog (ranked): what the Mac runs while Delta drains

Main edits this file; `scripts/delta_drain_mac.sh` reads it and names the first READY item in the drain alert.
**Nothing here is released automatically.** Moving a spec from `queue/held/` to `queue/pending/` is main's decision.
This is not the project's BACKLOG.md at the top level.

- Table rows are `| rank | spec (queue/held name) | READY or BLOCKED | note |`, in rank order.
- READY = G3 PASS in results/quality_log.md (main's statement) and all pins match. `scripts/backlog_check.py` re-checks
  deps in done/, unfilled placeholders, sha pins and git gates, and skips a READY row that fails.
- Check every row: `python3 scripts/backlog_check.py --all`.

Seeded 2026-12-22; ranked by the advisor 2026-12-22 22:1x (value to live lines: the B8′ line, Qwen-centred, flagship on Delta). Originally the rank was PROVISIONAL: READY rows are in the order of their specs' `priority`, not a new value
judgment. The 2026-12-22 PARK ruling (LOG.md: effect size first, breadth before depth) held several of these on purpose;
check that before releasing one.

| rank | spec | status | note |
|---|---|---|---|
| 1 | b8p1_gate_read | BLOCKED | advisor rank 1 (2026-12-22 22:1x); RUNNING by hand since 22:2x (CPU, nice 19); do not re-run |
| 2 | bank_v5_dryrun | BLOCKED | advisor rank 2; released to pending 22:1x |
| 3 | explore_e7b_qwen | BLOCKED | advisor rank 3; released, running 22:20 |
| 4 | explore_e6r | BLOCKED | PARKED (advisor 22:1x): Llama no longer a candidate; reading flags (i)-(ii) open |
| 5 | p2c3_split_collude_4b | BLOCKED | PARKED (advisor 22:1x): re-read the design against v4 4B collude = message-presence first |
| 6 | order4_8b | BLOCKED | PARKED (advisor 22:1x): low value now |
| 7 | b3_rerun_mac_8b | BLOCKED | PARKED (advisor 22:1x): low value now |
| 8 | p1_audit_4b | BLOCKED | PARKED (advisor 22:1x): P1 stays on Delta |
| 9 | explore_e3b | BLOCKED | needs triage: src/explore_e3b.py and the spec changed after the G3 PASS (1c2ae534); no re-G3 entry found |
| 10 | p2c3_offerbank_4b | BLOCKED | needs triage: held by PREREG_P2_CHANGE3 A1 item 4 (descriptive jobs wait for the case 3 read) |
| 11 | p2c3_placebo20_4b | BLOCKED | needs triage: held by PREREG_P2_CHANGE3 A1 item 4 |
| 12 | p2c3_perm_pilot20_4b | BLOCKED | needs triage: held by PREREG_P2_CHANGE3 A1 item 4 |
| 13 | p2c3_split_pressure_4b | BLOCKED | needs triage: dep p2c3_split_collude_4b not done |
| 14 | p2c3_extend100_4b | BLOCKED | needs triage: deps not done; released only on advisor request |
| 15 | b3_rerun_mac_4b | BLOCKED | needs triage: dep p1_audit_4b not done |
| 16 | paper_c_smoke_qwen | BLOCKED | needs triage: pin mismatch src/paper_c_score.py |
| 17 | paper_c_smoke_llama | BLOCKED | needs triage: pin mismatch src/paper_c_score.py |
| 18 | b2_quant_4b | BLOCKED | PARKED; now pinned (11 pins, 2026-12-23; matches PREREG_B2_QUANT Amendment 2); not released |
| 19 | order4_8b_p1_power | BLOCKED | needs triage: dep order4_8b not done |
| 20 | order4_8b_p1_readout | BLOCKED | needs triage: dep order4_8b_p1_power not done |
| 21 | p1_read_8b | BLOCKED | needs triage: unfilled CSV sha pins |
| 22 | p1_read_8b_fp32 | BLOCKED | needs triage: deps not done, unfilled pins |
| 23 | p1_rung1_8b_fp32 | BLOCKED | needs triage: unfilled CSV sha pin |
| 24 | p1_wiring_8b_fp32 | BLOCKED | needs triage: unfilled CSV sha pin |
| 25 | p1_reimpl_8b_fp32 | BLOCKED | needs triage: deps not done, unfilled pins |
| 26 | p1_read_4b | BLOCKED | needs triage: deps not done, unfilled pins |
| 27 | p1_read_4b_fp32 | BLOCKED | needs triage: deps not done, unfilled pins |
| 28 | p1_rung1_4b_fp32 | BLOCKED | needs triage: deps not done, unfilled pin |
| 29 | p1_wiring_4b_fp32 | BLOCKED | needs triage: deps not done, unfilled pin |
| 30 | p1_reimpl_4b_fp32 | BLOCKED | needs triage: deps not done, unfilled pins |
| 31 | p1_headline_fp32 | BLOCKED | needs triage: deps not done, unfilled pins |
