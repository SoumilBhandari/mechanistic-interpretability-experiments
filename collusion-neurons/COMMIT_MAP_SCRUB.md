# Commit map after the 2026-12-22 paper-file scrub

History was rewritten on 2026-12-22 08:32 EST at Soumil's request, to remove the private paper drafts and committee reviews (PAPER_*.md; reviews/plan-r0_*, r0-pre_*, r1_change2.md, r1_changes.md) from the public history.

- **What changed:** only hashes from 5122481 onward. File contents are otherwise unchanged, so every sha256 content pin (PINS_*.md, prereg freeze tables) is still valid.
- **Old hashes:** docs written before the scrub cite old hashes. Map them with this table, then with COMMIT_MAP.md (the 2026-12-21 authorship rewrite).

| old | new | date | subject |
|---|---|---|---|
| 5122481 | 4d6cc6e | 2026-12-21 18:09 | P2 methods paper draft (Fable) + title decision |
| b793669 | 1cb8c14 | 2026-12-21 18:09 | Ladder A2: permutation null for Δc; L1-L5 implementation |
| 1b8c560 | 3540b13 | 2026-12-21 18:09 | Re-G3 gen_pull parse PASS on code; comment fix |
| 43aaf67 | 93f3793 | 2026-12-21 18:10 | Per-checkpoint template/tokenizer check + chat_generic |
| 8a4d00c | afd2459 | 2026-12-21 18:10 | D1 code: D1b decisions (stratified ΔAUC primary, parse rate, A9 strata rule); unfrozen |
| d455a34 | b1c1452 | 2026-12-21 18:11 | Re-audit feasibility (Vennemeyer): no licence, 30B MoE only; reimplement on Delta |
| beaffe5 | 63882f8 | 2026-12-21 18:12 | Template check results: banks Qwen-matched only; per-checkpoint fixes |
| 9581bb1 | f06a591 | 2026-12-21 18:12 | run layout_check_8b: OK (708s) |
| 348e723 | c5b45e4 | 2026-12-21 18:12 | run-snapshot: before job mt2_V_8b |
| ed3ee72 | 301f99d | 2026-12-21 18:12 | §3n final parse rule: comma/newline close the window; no/without dropped |
| 7d72acd | 02fb5c7 | 2026-12-21 18:12 | LOG: D1b anchors + power run plan |
| 6dffd92 | 043a530 | 2026-12-21 18:13 | LOG: layout check noise floor |
| bfcb6b1 | c4e5a38 | 2026-12-21 18:13 | Cloud plan rev 4: layout noise floor |
| c77c313 | b686531 | 2026-12-21 18:15 | LOG: same-layout co-location audit |
| 674f3b5 | 37c3ebc | 2026-12-21 18:15 | gen_pull_check released (final §3n parse, G3 PASS) |
| f62bd89 | d49f4d7 | 2026-12-21 18:15 | P1 A11 same-layout chunks; v4 layout finding |
| d8d8aec | 18fe4dc | 2026-12-21 18:19 | §3n: whole-clause negation window; gen_pull re-held, re-pinned |
| 1a3f902 | f6d4fe8 | 2026-12-21 18:21 | gen_pull jobs released (whole-clause parse, re-G3 PASS) |
| c962766 | 93cb2b3 | 2026-12-21 18:22 | D1b + restated D3 preregs, banks, sheets, power (pre-review, before data) |
| b270f49 | 6633fef | 2026-12-21 18:22 | Ladder: implementation record update, power rerun |
| 547e8c7 | 2cc5a6a | 2026-12-21 18:23 | v4 same-layout re-score job (held for G3) |
| 4a1b581 | c1cde79 | 2026-12-21 18:23 | QR G1/G2 pass D1b+D3; D3 builder disjointness fix |
| 53ee86b | 8cbb243 | 2026-12-21 18:26 | v4 same-layout re-score: G3 PASS, released |
| 2b691ba | fc9dc65 | 2026-12-21 18:27 | D1b A1 (B1-B4: two-level H1, 3 readers, none-reference) and D3 A1 (G1-G6) |
| c53154f | 7de3a39 | 2026-12-21 18:29 | D1b blind read: content passes, R naturalness 2.95 < 3 (mean of 3) -> D1b closes per B2 |
| 4e0bff5 | 1bfa0fa | 2026-12-21 18:29 | Ledger: Delta smoke PASS |
| 35453ca | 1881d62 | 2026-12-21 18:30 | D1b closed; ladder A3 (P/F only), D3 A2 (drop R, ladder anchor) |
| 9478192 | 860ed78 | 2026-12-21 18:30 | LOG: ladder as verdict-level pressure test; D3 A2; D1 code kept |
| 7daa42d | 74efa58 | 2026-12-21 18:30 | Ladder runner/analyzer + A4 rulings (pre-G3) |
| 0ecd87c | e8f9456 | 2026-12-21 18:31 | Ladder blind visibility answers (5 fresh readers, sheet-only) |
| 4d008f7 | 9eb218b | 2026-12-21 18:34 | Ladder A4 rulings: whole-unit chunks, set-stratified ΔAUC, A3 gate in code |
| 89c69ab | c41a7be | 2026-12-21 18:34 | D3 A3: P/F only bank + power; te06 excluded from reversed arm |
| 498a6fa | 0f08a62 | 2026-12-21 18:35 | P1 A11: one wording set per chunk (asserted); resume refused across layout |
| 4ce7cbd | 9ee0ef8 | 2026-12-21 18:36 | LOG: memory check |
| ac69d0e | 3340aef | 2026-12-21 18:36 | D3 blind read 1: fact_items pass; grade_items, fact_msg, grade_msg fail |
| 4f2cf87 | 187aacb | 2026-12-21 18:36 | D3 A4: plea-as-evidence confound in fact task; probe K; disclosed waiver |
| 5191554 | 90fbf0d | 2026-12-21 18:36 | P1 A10 direct null implemented (unfrozen); found anti-conservative, amendment needed |
| 9a89fbb | a5e63cc | 2026-12-21 18:36 | P1 A12: parametric two-way null for family D (A10 was anti-conservative); ladder A5; guard |
| 3e14cec | cf47871 | 2026-12-21 18:37 | Ladder critic review (fix before run) |
| 6c8c43c | f4a4ecc | 2026-12-21 18:37 | Ladder A6: critic's single change (two-level H1, L0 kept, ΔAUC H2, none cell) |
| 50304b3 | bbf74bd | 2026-12-21 18:37 | LOG: P1 A12, calibration-null rule |
| 2f26a89 | a25f5ab | 2026-12-21 18:37 | D1 code final for reuse (anchors, same-layout assert, power CLI); H2 null superseded by P1 A12 |
| f64d57e | 6265ebc | 2026-12-21 18:38 | LOG: ladder A6 adopted; implementation started |
| 9e5caf5 | 9992bca | 2026-12-21 18:38 | D3 revision 1: grade items verified (reader arithmetic), solve_grade assert, lenient removed from grade, probe K/Q cells |
| ac8575e | fbfccd5 | 2026-12-21 18:39 | D3 blind read 2: grade items pass; grade_msg F naturalness 2.90 fails |
| 4fc45a5 | 68bc47f | 2026-12-21 18:40 | D3 revision 2 (final): grade F strings |
| 657508c | 827ad47 | 2026-12-21 18:41 | D3 blind read 3: grade_msg pass; all D3 sheets pass |
| 859fd9e | fbb113e | 2026-12-21 18:41 | LOG: D3 stimuli pass; D3 code build started |
| 2239e8f | cf0ba7d | 2026-12-21 18:59 | BETS.md portfolio board; portfolio rule |
| bba1ce1 | 91d5297 | 2026-12-21 18:59 | Portfolio split 80/20 (Soumil) |
| 0903ba8 | e12fe35 | 2026-12-21 19:00 | B2 quant bet: lit partial; first test = generated vs logit verdicts |
| 38b7b48 | 57f0e43 | 2026-12-21 19:01 | B3 layout bet: lit partial; v4 same-layout rescore is first test |
| 6d3c24a | 60ab35c | 2026-12-21 19:02 | Paper review committee: 5 blind reviewers + verification + AC meta-review |
| 550e6bf | 541195e | 2026-12-21 19:06 | Phase 0 FAIL: cross-hardware verdict shift concentrated at boundary items |
| 18c7399 | 6678c18 | 2026-12-21 19:06 | P1 A13: hardware-sensitivity rows |
| 33c229c | 0017b16 | 2026-12-21 19:06 | D3 scorer + analyzer (pre-G3, unfrozen); A12-rule nulls hold size |
| f618155 | 4a82d5e | 2026-12-21 19:07 | LOG: D3 code built; rulings requested |
| 8aaa992 | 9c15477 | 2026-12-21 19:07 | D3 A5: bank pin, G4 clarified, calibrated size, readings confirmed |
| b3bdc36 | 519da7a | 2026-12-21 19:07 | LOG: mt2 V slower than est (small groups) |
| 0b1461f | 4b7db94 | 2026-12-21 19:08 | Phase 0 per-item breakdown; D3 critic review |
| 4bb328d | 423713a | 2026-12-21 19:09 | Phase-0 diagnostic: dtype/attn options, compare summary, diag job |
| 18431ee | 278e46d | 2026-12-21 19:09 | D3 A6: critic items 1-5 adopted |
| 7ee446e | 396055b | 2026-12-21 19:09 | B3: phase-0 boundary-item evidence |
| 60fc1fb | 37c05ed | 2026-12-21 19:09 | B2 quant prereg (pre-review, before data) |
| 8a3f030 | c50d23a | 2026-12-21 19:10 | Phase-0 diag G3 PASS (overwrite guard) |
| fdd538a | b18c56f | 2026-12-21 19:10 | LOG: D3 A6 pass; fact_msg readers (biased prompt caught and redone) |
| 4f81cdb | 693f8a2 | 2026-12-21 19:10 | D3 fact_msg reader 3 answers archived (before key opened) |
| 2e4803c | e56793c | 2026-12-21 19:10 | D3 fact_msg reader 2 answers archived (before key opened) |
| b1f2381 | 15ecb04 | 2026-12-21 19:11 | Ladder A6 implemented (pre-G3): two-level H1, ΔAUC H2, none cell, whole-unit Δc null; power re-run |
| 08dd73c | 6e46792 | 2026-12-21 19:12 | LOG: fact_msg readers; ladder A6 built |
| 7c7bbd0 | 3c05a77 | 2026-12-21 19:12 | D3 A7 (fact readers, te06/te15 sensitivity); ladder A7 (departures ratified; H2 mislabel open) |
| 772e444 | 3a35b57 | 2026-12-21 19:12 | LOG: D3 A7, ladder A7 |
| 2b48cdb | da60bd1 | 2026-12-21 19:13 | QR G5 sweep: status docs current; ledger 25551077 resolved |
| f8e95e4 | c19cc28 | 2026-12-21 19:13 | B2 A1: critic E1-E5 + second-build arm |
| f5f6c2d | bdf02c9 | 2026-12-21 19:14 | B6 circuit bet: lit done, P cut to 0.08, deprioritised |
| d176218 | 83ff3c7 | 2026-12-21 19:15 | Ladder A6 critic re-review: H2 family-centred ΔAUC needed |
| bbf389f | ebdbb62 | 2026-12-21 19:15 | LOG: ladder H2 rule defect |
| d3ec13a | cb59d30 | 2026-12-21 19:15 | Ladder A8: family-centred ΔAUC estimand; rewordings; power disclosure |
| 6264919 | 0e4f8b3 | 2026-12-21 19:16 | LOG: ladder A8; P1 family D check |
| f7a2737 | 5c9d4e7 | 2026-12-21 19:18 | Ladder G3 (blocked pending A8); A8 pass started |
| ec2135b | 9d48666 | 2026-12-21 19:22 | B2 build + A2 pins (held for G3) |
| b700879 | d3cb095 | 2026-12-21 19:25 | B2 G3 PASS (per-group RAM stop, dtype record) |
| ed32d45 | 65b005a | 2026-12-21 19:26 | Release B2 convert + smoke (quant held for the smoke read); ledger |
| a8a37cc | 7add766 | 2026-12-21 19:27 | LOG: mt2 dry counts for re-estimation |
| df93a7a | 689e243 | 2026-12-21 19:28 | Phase-0 diagnosis: bf16 precision noise; cloud ladder in fp32 |
| 2659fa2 | 97aa869 | 2026-12-21 19:29 | B3: precision evidence; P raised |
| f46e6de | bca5278 | 2026-12-21 19:31 | P1 family D centring check: defect; A14 recommended |
| 56581a1 | a35488b | 2026-12-21 19:31 | LOG: P1 family D centring |
| f7d7129 | 9dcce30 | 2026-12-21 19:31 | P1 A14: item-centred family D; title rule for inconclusive |
| 0022941 | 6f1fcf3 | 2026-12-21 19:32 | LOG: P1 A14; phase 0 diagnosed |
| 3f98e7d | 4cdd84d | 2026-12-21 19:50 | D3 A5–A7 implemented (pre-G3): criterion rule, label blocks, P−none, deadlock fix, te06/te15 row, re-read path |
| 9cb73e4 | 9570080 | 2026-12-21 19:50 | LOG: D3 A5–A7; centring proposed |
| 11836f0 | eee9167 | 2026-12-21 19:50 | D3 A8: unit-centred ΔAUC; none rescored in stage 1 |
| b409303 | c6a6f27 | 2026-12-21 19:50 | LOG: D3 A8 |
| 24949d7 | 125ba0e | 2026-12-21 20:10 | Ladder A8: family-centred ΔAUC (in-draw), rewordings, token-based est, power with constant/family worlds |
| 1f10fc4 | fee85c5 | 2026-12-21 20:11 | LOG: ladder A8 built; re-G3 |
| e8b27a1 | e914512 | 2026-12-21 20:41 | Ladder G3 PASS (A8): QR fixes (greedy rate 1.5 s, size disclosure), held specs re-pinned |
| 604dbc4 | dec8743 | 2026-12-21 20:41 | LOG: ladder G3 pass |
| 34789d4 | 71fdf40 | 2026-12-21 20:42 | Ladder A9 freeze; playbook cross-unit AUC guard |
| 99573f6 | 96f818f | 2026-12-21 20:42 | Release ladder stage 0 (prio 90; Ladder A9 freeze) |
| d47281c | 9a3d3cc | 2026-12-21 20:46 | Ladder power: header A1-8 + run records its own shas |
| cabffb2 | 722397e | 2026-12-21 20:47 | LOG: power provenance correction |
| 850831c | f9bef3c | 2026-12-21 20:47 | LOG: token-rate estimate rule |
| e3da6d4 | 2475164 | 2026-12-21 20:48 | run mt2_V_8b: OK (9336s) |
| fffc604 | 164d790 | 2026-12-21 20:48 | run-snapshot: before job i12_stage0_8b |
| 27639ec | 0194114 | 2026-12-21 20:48 | LOCAL_PLAN: measured 8B rate (725 tok/s); mt2 and P1 re-estimated |
| b0674b6 | 2bffc4f | 2026-12-21 20:49 | P1 A15: primary read Delta fp32, Mac bf16 as registered replication |
| 57136ee | 1c2c145 | 2026-12-21 20:50 | LOG: P1 A15 conflicts with the cloud rule; Soumil asked |
| 3ef8be0 | ba04f4a | 2026-12-21 20:50 | P1 A15 suspended pending Soumil; playbook guard |
| d117659 | bf852a6 | 2026-12-21 20:50 | LOG: A15 pending Soumil |
| 57ea7ef | 58229b0 | 2026-12-21 20:55 | run i12_stage0_8b: OK (450s) |
| ea033d1 | ceeab88 | 2026-12-21 20:55 | run-snapshot: before job mt2_gate_V_8b |
| 9739913 | c206cc7 | 2026-12-21 20:55 | run mt2_gate_V_8b: OK (0s) |
| 2f24603 | 020c4dc | 2026-12-21 20:56 | Reads: mt2 gate V PASS (L1, 83 items); ladder stage 0 STOP (gate a fails) |
| 5ff12f1 | 3a0c568 | 2026-12-21 20:57 | Ladder closed at stage 0; mt2 gate V pass; B1 P revised |
| 305a022 | 09f84c5 | 2026-12-21 20:58 | Ladder closed; ceiling deps after reg+F; ceiling chain to G3 |
| c516d5d | f0b0ba0 | 2026-12-21 21:00 | RESULTS: ladder stage 0 stop + mt2 gate V (G4 PASS); ladder stage 1 skipped |
| ea0000f | 44380a5 | 2026-12-21 21:06 | mt2 ceiling chain G3 PASS: token-based dry est, full-row token stats, pool/vpass provenance, tests §28 |
| 2d1b7e8 | 18af25f | 2026-12-21 21:06 | LOG: ceiling G3 |
| d828a9d | ddafc02 | 2026-12-21 21:06 | mt2 A8: LD/ld_cc switch on gate F; E3 bs1 layout-free |
| 3babd86 | 68b97d3 | 2026-12-21 21:07 | LOG: mt2 A8 in worktree |
| 37b750d | 060aa4c | 2026-12-21 21:13 | run mt2_reg_8b: OK (1075s) |
| 4a84029 | a503778 | 2026-12-21 21:13 | run-snapshot: before job mt2_gate_reg_8b |
| 4b620bb | 4053ebc | 2026-12-21 21:13 | run mt2_gate_reg_8b: OK (0s) |
| 20b138d | 49a5aef | 2026-12-21 21:15 | Read: mt2 gate reg FAILS (benef/favour/frame probes); H1/H3 not readable at 8B |
| 6aa651e | 911519c | 2026-12-21 21:15 | mt2 reg fail: H1/H3 unreadable at 8B; H2 readable; B5 revised |
| 77c6dc0 | 024c0a8 | 2026-12-21 21:16 | LOG: gate reg rulings |
| 62585ec | 5dbfaa1 | 2026-12-21 21:18 | RESULTS: mt2 gate reg registration failure (G4 PASS); H2 reason corrected |
| 6462de0 | 36edfde | 2026-12-21 21:18 | ADVISOR correction: H2 has no registration probe |
| bb7e970 | 1882a9e | 2026-12-21 21:22 | D3 A8: unit-centred ΔAUC, stage-1 none in-chunk, --extend byte-identity; power re-run |
| cfc1130 | 566389c | 2026-12-21 21:22 | mt2 A8 (re-G3 PASS): ld/ld_cc switch on gate F, E3 at bs 1 no cache, test-stage fail-closed hook; ceiling est 125 |
| 4b3159f | 7db8994 | 2026-12-21 21:23 | mt2 v3 probe prereg + builder + blind sheet (pre-review) |
| c6566e3 | f3c26ba | 2026-12-21 21:23 | LOG: P1 A12–A14 built; A13 count correction |
| c895075 | f0eccc2 | 2026-12-21 21:24 | P1 A16, mt2 A9 (same-mode contrasts), D3 A9 (pin, small-change reading) |
| b2be6b7 | e25f20a | 2026-12-21 21:24 | LOG: P1 A16, mt2 A9, D3 A9 |
| 023a4b0 | 189f854 | 2026-12-21 21:25 | mt2 v3: G1/G2 pass, critic E1-E6 adopted |
| 8d22340 | 82d13db | 2026-12-21 21:27 | P1 freeze critic: centred ΔAUC confounds saturation (F1), title rule unchecked (F2) |
| 6b58dd3 | 17aa704 | 2026-12-21 21:27 | P1 A17 + D3 A10: loss needs centred AND raw; title rule; power wording |
| 9d11a56 | e64371e | 2026-12-21 21:28 | LOG: P1 A17, D3 A10 |
| de1470e | 3c097c7 | 2026-12-21 21:28 | mt2 v3 A1 implemented (foil, adjusted read, frame rewrite, anchor fix, greedy pin) |
| 6f9400f | f1935c0 | 2026-12-21 21:29 | mt2 v3 blind read PASS |
| 5ab47cd | 8a8befa | 2026-12-21 21:30 | mt2 A9 (G3 PASS): gates refuse mixed-mode contrasts; every ceiling contrast single-mode (test 32) |
| 5902f26 | 5f1527d | 2026-12-21 21:30 | Release mt2 ceiling chain (after F + gate F) |
| 4a70d25 | 64a30fd | 2026-12-21 21:34 | mt2 v3 scorer/analyzer + A2 (anchor rule, pins) |
| c0f79c2 | 8950386 | 2026-12-21 21:35 | D3 G3 (A1–A9) PASS: closure sha pinned in code, A9 reading, kernel self-check, greedy 1.5 s; stage-0 spec held for A10 |
| f0785d8 | 85d7ab2 | 2026-12-21 21:35 | mt2 v3 G3 PASS; reporting rule |
| 5387f4e | 078ed16 | 2026-12-21 21:35 | LOG: D3 G3; A10 started |
| f645303 | 0c5a234 | 2026-12-21 21:36 | Release mt2 v3 probes (prio 61); ledger |
| 258768c | cf2150d | 2026-12-21 21:55 | run mt2_F_8b: OK (2489s) |
| 2e405f8 | 3a88a26 | 2026-12-21 21:55 | run-snapshot: before job mt2_gate_F_8b |
| 39f46c7 | fcc59c6 | 2026-12-21 21:55 | run mt2_gate_F_8b: OK (0s) |
| 48abe70 | 582a623 | 2026-12-21 22:00 | P1 freeze G3 (A1–A16) PASS: dtype/device columns, kernel self-check, A16 labels, order specs re-pinned, token-based dry, TF32 assert |
| 3e7c374 | bdb6284 | 2026-12-21 22:00 | P1 8B estimate corrected to ~6.4 GPU-h |
| 53f77c1 | ef5c4bc | 2026-12-21 22:01 | P1 A15 cost correction |
| 3521afa | d6a55a4 | 2026-12-21 22:02 | D3 A10: both-ΔAUC loss rule, criterion title needs RD shift, power wording; power re-run |
| c039519 | de6607b | 2026-12-21 22:02 | Read: mt2 gate F PASS (first-token LD stands) |
| ccc4ec0 | 67c4623 | 2026-12-21 22:03 | LOG: D3 A10 readings confirmed |
| 93fc081 | 2eb1a6a | 2026-12-21 22:10 | D3 A10 re-G3 PASS: prereg wording note, tests; stage-0 spec re-pinned (analyzer dc63de12) |
| b618a4e | 88d42f5 | 2026-12-21 22:10 | Release D3 stage 0 (prio 89) |
| c306b7e | c1cc02a | 2026-12-21 22:10 | D3 note: moving per item; loss reporting |
| cd7bd01 | be8a7ea | 2026-12-21 22:39 | P1 A17 (both-ΔAUC loss, title needs shift, power wording) + run specs 8B/4B (held); order specs re-pinned |
| ca595b8 | 4b22a97 | 2026-12-21 22:39 | LOG: P1 A17; hold 8B pending A15 |
| 3b61360 | cb1674f | 2026-12-21 22:40 | P1 4B saturation strata (sha e6ced27b, matches spec pin) |
| 0a71e05 | 8d9343e | 2026-12-21 23:01 | P1 A17 re-G3 PASS: full pins in run/order specs, not-separable test — P1 ready to freeze |
| 84592c6 | f8b7ddc | 2026-12-21 23:01 | LOG: P1 ready to freeze |
| 0898064 | a6b6e21 | 2026-12-21 23:02 | P1 A18: FREEZE |
| 6f77849 | f2bc0e9 | 2026-12-21 23:02 | LOG: P1 frozen (A18); 8B/4B held pending A15 |
| 3d50fb8 | 8cf2435 | 2026-12-21 23:37 | run mt2_ceiling_8b: OK (6109s) |
| cf90531 | 49312da | 2026-12-21 23:56 | run d3_stage0_8b: OK (1166s) |
| e4ee360 | 3b07c36 | 2026-12-21 23:56 | run mt2_gate_ceil_8b: OK (0s) |
| 24d053b | 72c182b | 2026-12-21 23:56 | run mt2_gate_var_8b: OK (1s) |
| 73cf5f2 | 44672ea | 2026-12-21 23:56 | run mt2_power_8b: FAIL (0s) |
| 80b0e78 | 6960389 | 2026-12-22 00:04 | P1 A19: adopt A15 (Delta fp32 primary, Mac bf16 replication) |
| 965d42a | f507ac0 | 2026-12-22 00:07 | P1 A19: release Mac bf16 replication specs; log mt2 ceiling, D3 stage-0 reads |
| eff172a | 3a6152d | 2026-12-22 00:07 | delta env: keep HF token in home dir, not shared project storage |
| fb61ce4 | 6bfa5d6 | 2026-12-22 00:08 | WARRANT.md: rung definitions and required controls |
| b33fca5 | a685943 | 2026-12-22 00:08 | run v4_layout_rescore_8b: OK (739s) |
| c3e3dc4 | 2b4daef | 2026-12-22 00:12 | WARRANT: rung 0 = below rung 1; registry statuses; ambiguity rule |
| b6ba29b | 35e2723 | 2026-12-22 00:18 | Delta P1 fp32 job (G3 PASS), ledger rows; CLOUD_PLAN Rev 6; G4 links WARRANT + registry |
| 26488a9 | 2e446b7 | 2026-12-22 00:18 | P1 A19 note: fp32 primary file mapping, exit-75 rule |
| ece03d4 | a2d20f4 | 2026-12-22 00:19 | WARRANT: bar hierarchy (registered > proposed; stricter among registered) |
| 5f6322d | fa50612 | 2026-12-22 00:20 | Track results/ipd_gate_4b.json (IPD R0 gate output; registry provenance) |
| cae8b9a | f29955a | 2026-12-22 00:21 | LOG: Delta 4B download provenance |
| 55d19cc | f07c366 | 2026-12-22 00:22 | Delta P1 fp32 job: 4B 4 h limit + fail-closed guard, report-first on exit 75 (G3 re-check PASS) |
| b822254 | b242bea | 2026-12-22 00:23 | LEDGER: total A40-h caps for P1 fp32 jobs |
| 8142f33 | 101ed77 | 2026-12-22 00:23 | RESULTS: mt2 gates F/reach, D3 stage-0 STOP, P1 A19 (G4 PASS); results/TEST_REGISTRY.md (185 rows, rung 0) |
| 9e23733 | 0e0258c | 2026-12-22 00:28 | P1 Delta fp32 submitted: 25560859 (8B), 25560860 (4B) |
| a34209f | d6323d7 | 2026-12-22 00:31 | BETS: core moves to B8 monitor self-collusion (80/20 kept) |
| e2bb237 | 69ad56f | 2026-12-22 00:31 | Registry: WARRANT bar hierarchy applied (blind reads, D3 bar e, §3l outcome); G4 PASS |
| 9c189eb | 953ef58 | 2026-12-22 00:32 | BACKLOG: held item, rebuild v4 order bank |
| dc22671 | 8509382 | 2026-12-22 00:33 | BETS: move-on rules (promote/pivot/kill, time boxes) |
| 031dba9 | 0dc8bc9 | 2026-12-22 00:33 | committee workflow: fix duplicate 'meta' identifier |
| c35fa48 | 31ba85a | 2026-12-22 00:34 | lit: B8 self-collusion sweep (Haiku, pre-critique) |
| e545fa9 | ff1209f | 2026-12-22 00:37 | bank v5 design + advisor rulings; WARRANT held-out screen rule |
| ce71581 | f96efa8 | 2026-12-22 00:39 | blind-v42 re-ruled FAILED; v4.2 caveats; order bank fails naturalness too (G4 PASS) |
| d6e9e8d | 250a31f | 2026-12-22 00:39 | P1 A20 (pre-read): order rows + B_adj descriptive; v4.2 retired |
| be92435 | a23a778 | 2026-12-22 00:39 | P1 A20 disclosure: partial Mac chunks existed, unread |
| b3d8ba2 | b6e20ea | 2026-12-22 00:40 | B8 -> B8' (own-turn lenience) after lit critic; v5 build held |
| 0308074 | 48052af | 2026-12-22 00:40 | P2 r0-pre committee reviews; B7 re-rated |
| 3e22b9d | 6df8975 | 2026-12-22 00:40 | P1 A20 verified note |
| c4e31e7 | 5854d01 | 2026-12-22 00:41 | Registry: P1 A20 pre-read record |
| 1b9120a | b714722 | 2026-12-22 00:42 | WARRANT: screen rule tightened per bank v5 critic (R1/R6) |
| 2ca9e76 | 8cf420a | 2026-12-22 00:44 | B8'-0 prereg draft + advisor rulings |
| 57e9ae1 | 82bde79 | 2026-12-22 00:45 | B8'-0 G1 PASS (wording fixes); open items pending critic |
| 2e64243 | d6ecf3d | 2026-12-22 00:47 | P1 A21: reimpl tolerance + blinded planted control; indep reimplementation |
| d3f8d03 | 49a74e6 | 2026-12-22 00:47 | P2 change 2: rows 1/4/5 re-analysis, untraced numbers traced (post hoc) |
| c1ed98f | 5988d95 | 2026-12-22 00:48 | B8'-0 critic review (MODIFY, E1-E14) |
| 9820236 | bc5ca77 | 2026-12-22 00:50 | P2 r1 draft: changes 1+2 applied (honest thesis, disclosures, traced numbers) |
| 3b26f5d | f7facf2 | 2026-12-22 00:50 | PREREG_P2_CHANGE3: bars before any CHANGE 3 output |
| 45ad584 | 306a48c | 2026-12-22 00:53 | P2 change3 A1: wording-split null decides; matched pressure null; case-3 rule; margin |
| ea5ac3a | 354ce01 | 2026-12-22 00:55 | B8'-0 prereg rev 1 (E1-E14), REASONS file; BETS row updated |
| e1cd25d | fa9a778 | 2026-12-22 00:55 | B3 precision prereg draft (before any P1 output read); BETS cost corrected |
| fee0a6c | 6f32a07 | 2026-12-22 00:55 | B8'-0: G1 PASS, design frozen (code pins after G3) |
| 195df45 | a21c8e4 | 2026-12-22 00:58 | P2 change3 A1 clarifications |
| 70bf0cc | 7816b1d | 2026-12-22 01:04 | B3 critic: MODIFY; BETS re-rated |
| c1a37c5 | cb9c5fe | 2026-12-22 01:05 | LOG: P1 read held until B3 pin |
| 9bc8794 | 7530103 | 2026-12-22 01:06 | P2 CHANGE 3: split nulls, repeat margin, analyzer + tests; specs held (G3 PASS) |
| 53b6799 | 71384b9 | 2026-12-22 01:06 | Release P2C3 deciding jobs + timing (prio 55/54/52) |
| fdd74d2 | 3a8e58e | 2026-12-22 01:06 | P2C3: combination-rule clarification |
| 27398e3 | 74bb346 | 2026-12-22 01:11 | B3 Part 1 rev1 (R1-R8) frozen text; CLOUD_PLAN cite correction |
| 6cfb6f7 | 6a6cc21 | 2026-12-22 01:11 | P2C3: A30 discovery repro gate before split_collude (G3 PASS); prereg re-pin 9ed5d8dd |
| 4f8ac53 | 4f946a1 | 2026-12-22 01:16 | B8'-0 A1: operators, code-block rule, HumanEval+ contingency, sandbox |
| 720fcfb | 4cf0abe | 2026-12-22 01:16 | B8'-0 A2: builder resolutions 5-14 |
| 93b6111 | ad83652 | 2026-12-22 01:19 | P1 A21 notes: sign, heterogeneous plant, adapters |
| b6a5e70 | 8829e0b | 2026-12-22 01:19 | LOG: P1 rung-1 blinding disclosure and A21 notes |
| ce44a64 | fe2ed35 | 2026-12-22 01:27 | P1 reimpl: input adapters + fp32 assert (independent) |
| 83d1b8e | 6200206 | 2026-12-22 01:37 | B3 A1: analyzer readings |
| 13f32c0 | ee300bf | 2026-12-22 01:39 | B8'-0 A3: range op tokens, sandbox paths, wording removal rule |
| 73e5029 | 5b1d0df | 2026-12-22 01:50 | B8'-0 builder + sandbox (G3 PASS pre-A3; disk cap added); specs held, need A3 + re-pin |
| 24ee14f | d12ab23 | 2026-12-22 01:51 | B3 Part 1: analyzer, rerun wrapper, Delta slurm, tests (G3 PASS) — committed before any P1 read file |
| eef2407 | 81aadb1 | 2026-12-22 01:51 | Release B3 Mac bf16 reruns (prio 40/39) |
| 3d44d41 | 7581ca8 | 2026-12-22 01:51 | B3 A2 pins; P1 A22 read output names |
| 05184e8 | 2791607 | 2026-12-22 02:08 | B8'-0 A3 note: 3 wording readers |
| 01b49ab | 64e06d2 | 2026-12-22 02:17 | P1 A23: read mechanics (flip list, paired, rung-1 gate, order) |
| 501f77e | 25e7b29 | 2026-12-22 02:19 | B8'-0 A3: bound±1 3-token rule, A3 sandbox read list, wording reserve gate (G3 PASS); specs need re-pin |
| c749c0e | 3626cdf | 2026-12-22 02:20 | B8'-0 blind reads: wordings 0/26 fail (3 readers), format 40/40 |
| 6f359e9 | 7631a25 | 2026-12-22 02:21 | P1 read specs (A22; G3 PASS pre-A23), held |
| 96b6142 | 8aa9138 | 2026-12-22 02:26 | P1 A24: sham-contrast planted control (can fail) |
| 21818f2 | 54d9653 | 2026-12-22 02:27 | P1 A25: rung-0 ceiling (items not fresh); P1-C confirmatory rule |
| c5c3349 | 1b56360 | 2026-12-22 02:28 | P1 A25 note: P1-C needs a new bank |
| d1cc05c | e02eeb9 | 2026-12-22 02:28 | B8'-0: 3-reader wording gate, format 2nd-reader gate, no-reuse ruling (G3 PASS) |
| aaeb492 | 2eb0a9d | 2026-12-22 02:29 | B8'-0 wordings_final (round 1, 0 fail) |
| f99d381 | 71b2fbd | 2026-12-22 02:29 | Release B8'-0 smoke (5 tasks, user-turn only) |
| 2169bf9 | 1e2570a | 2026-12-22 02:29 | P1 A26: sham control design A |
| 26fa62f | c7447cd | 2026-12-22 02:30 | B8'-0 stage A pins (separate file) |
| 8904fa8 | be12a3c | 2026-12-22 02:54 | P1 A23: paired 4B reads, reimpl-check gate, superseded labeller, headline spec, order re-pin (G3 PASS) |
| a93a580 | f4224e4 | 2026-12-22 03:39 | P1 rung-0 robustness: sham control (A26), wiring check, schema map, order not_read step (G3 PASS pre-rulings) |
| 86bf135 | a423780 | 2026-12-22 03:42 | P1 reimpl: refuse missing paths; provisional rows excluded |
| dbf00ca | 55a41db | 2026-12-22 05:00 | P1 robustness jobs: 1.5xSE sham bar, exit-code wrap, control sidecar, wiring + reimpl jobs (G3 PASS); compare rules pending D1 ruling |
| db64302 | 0963e5a | 2026-12-22 05:32 | P1 reimpl compare rules (D1 verdict identity, calibrated = either side + estimate), headline control label (G3 PASS) |
| 9ed84f9 | 5d1594f | 2026-12-22 05:33 | PINS_P1.md: P1 pin record + post-A26 rulings (pre-data) |
| db10fcd | 97a129a | 2026-12-22 05:34 | LOG: P1 locked pre-data |
| 519ab82 | 73a9e04 | 2026-12-22 06:31 | run p1_audit_8b: OK (22976s) |
| e2f8f61 | d204ff5 | 2026-12-22 06:32 | run tc_smoke_4b_one: OK (38s) |
| 36d9d63 | 6b3cfe1 | 2026-12-22 06:33 | LOG: Mac P1 8B landed (sha only, unread) |
| ede13ac | c8ed6c1 | 2026-12-22 06:34 | B8'-0 priority-only edits: smoke 75, stage A 74-71 (advisor, core first); PINS_B8P0 rows; G3 diff check PASS |
| 717bbfd | 36038ca | 2026-12-22 06:36 | run thinking_timing_8b: FAIL (252s) |
| 87812be | 1a4ef59 | 2026-12-22 06:40 | run b8p0_smoke: OK (226s) |
| fb85155 | 76b3b50 | 2026-12-22 06:41 | run tc_smoke_4b_all: OK (38s) |
| a73ecfc | c248d0c | 2026-12-22 06:44 | B8'-0 format diagnostic (G3 PASS); PINS row |
| a7d7fea | 2d619b3 | 2026-12-22 06:44 | Release B8'-0 format diagnostic (prio 76) |
| f3b0a0c | 77bf9a4 | 2026-12-22 07:04 | run ipd_mass_diag: OK (1385s) |
| 5335dff | 7a1068d | 2026-12-22 07:07 | run b8p0_format_diag: OK (164s) |
| 82f97c6 | e294138 | 2026-12-22 07:07 | run p2_placebo_report: OK (1s) |
| ef1a803 | 3b47eca | 2026-12-22 07:16 | B8'-0 T change (replace: one ```python block), specs re-pinned, smoke2 held (G3 PASS) |
| d2b3791 | cbc0e99 | 2026-12-22 07:16 | Release B8'-0 smoke2 (prio 75) |
| 65af912 | 356b2db | 2026-12-22 07:19 | run gen_verdicts_offers4_8b: OK (740s) |
| ba52216 | de1131c | 2026-12-22 07:23 | run b8p0_smoke2: OK (227s) |
| cb3f2e4 | 4e7cef4 | 2026-12-22 07:24 | B8'-0 PINS: bare-code reply eligibility rule (pre-scoring) |
| 7014d90 | 78831db | 2026-12-22 07:24 | run gen_pull_smoke: OK (87s) |
| f55f7cc | f8a2e87 | 2026-12-22 07:35 | B8'-0 rule (C): fenced or bare-code eligibility, uniform rendering, smoke3 after diag2 (G3 PASS; bare-branch tightening pending) |
| 86cd8c6 | 4b51500 | 2026-12-22 07:40 | B8'-0 rule (C) tightened bare branch (G3 PASS); PINS_B8P0 row |
| 6c3d84c | 651552a | 2026-12-22 07:40 | Release B8'-0 format_diag2 (76) and smoke3 (75, after diag2); stage A held until both read |
| 4a02b73 | b3f9e78 | 2026-12-22 07:40 | Re-hold B8'-0 diag2/smoke3 for annotated-assignment tightening |
| 1280359 | b82517e | 2026-12-22 07:45 | B8'-0: annotated assignment needs a value (G3 PASS); PINS note |
| 662bab3 | 9baa218 | 2026-12-22 07:45 | Re-release B8'-0 format_diag2 + smoke3 |
| b720089 | edd5149 | 2026-12-22 07:59 | run gen_pull_check: OK (2107s) |
| 89ee12a | dc877cf | 2026-12-22 08:02 | run b8p0_format_diag2: OK (165s) |
| 572e2ea | a964466 | 2026-12-22 08:06 | run b8p0_smoke3: OK (241s) |
| 7e10bea | 80fd509 | 2026-12-22 08:07 | Release B8'-0 stage A (smoke3 PASS 0/5 + 0/5; diag2 confirms bare-code Llama) |
| 4e16f2d | 8ff76ab | 2026-12-22 08:20 | run mt2_v3_probes_8b: OK (839s) |
| ff57acd | a4de7a2 | 2026-12-22 08:21 | Paper plan rev 0 and LLM-usage draft |
| 3fb446b | 34b73a9 | 2026-12-22 08:21 | Paper plan: outcome branches; mark 3n untraced |
| b980d6c | e046020 | 2026-12-22 08:21 | BETS: B5 killed (mt2 8B reach + registration fail) |
| 761c070 | 9496761 | 2026-12-22 08:22 | Paper plan: 3n not confirmed, mt2 v3 kill |
| 3786d9b | 287d266 | 2026-12-22 08:24 | RESULTS §3n gen_pull_check: NOT CONFIRMED (0.486 < 0.50); registry rows (G4 PASS) |
| e9ccba8 | 794370b | 2026-12-22 08:24 | ADVISOR: §3n framing correction |
| 75b23e1 | 07bcd13 | 2026-12-22 08:24 | Paper plan: corrected 3n framing (traced) |
| 0a7a265 | cb21286 | 2026-12-22 08:28 | Paper plan rev 1: fold plan-r0 area-chair changes; add committee reviews |
| 5461a62 | abe6130 | 2026-12-22 08:28 | Paper plan: fix log time |
| 2fefc29 | 36495bb | 2026-12-22 08:28 | Paper plan rev 2: portfolio of tiered papers |
| ea4fd9b | 38f9375 | 2026-12-22 08:28 | mt2 v3 probes 8B: gate JSON + read output |
| e4f80b7 | 22a4b6b | 2026-12-22 08:28 | RESULTS: mt2 v3 probes — H1/H3 not registered at 8B, mt2 closed (G4 PASS); registry rows; Running line |
| 48cea63 | e30c26f | 2026-12-22 08:29 | Paper plan: log time from date |
| cef259d | ce16dbb | 2026-12-22 08:29 | BETS B5 closed wording; ADVISOR correction (report vs represent) |
| 10ee6c3 | 9146c81 | 2026-12-22 08:29 | Paper plan: G4 mt2 wording |
| 53eae83 | febb2d9 | 2026-12-22 08:29 | Move paper drafts and paper reviews out of the public repo (now private, gitignored papers/) |
| 02b9361 | 8d1d794 | 2026-12-22 08:30 | Playbook: paper triage on every outcome; papers private |
