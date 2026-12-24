# PINS_P1: P1 pin record and post-freeze rulings

Written 2026-12-22 against HEAD db64302, before any P1 output is read. PREREG_P1_AUDIT.md is frozen at 16f39ada (through A26).
Rulings made after A26 live here, not in the prereg, so that the prereg sha stays fixed and the specs pinning it do not
need re-pinning. Every ruling below was made by the advisor before any P1 output existed. P1 is capped at rung 0 (A25).

## Rulings after A26 (all pre-data)

1. **Sham-control bar (A26).** For the planted variant, mean |error| ≤ 1.5 × the mean over the 20 seeds of each analyzer's plain
   bootstrap SD (ddof 1); coverage ≥ 17/20 in both variants. This replaces the LD-fixed 0.15, which would penalise noisy data
   rather than the analyzer. Null variant: raw p ≤ 0.05/3 in at most 2 of 20 seeds. The seeds re-split one dataset and are
   correlated, so a pass rate is not a binomial probability.
2. **Read order.** Each fp32 read depends on its sham control and its wiring check having FINISHED (exit 0 = pass, exit 1 =
   ran and failed), not on their passing. Exit 2 (could not run) blocks the read. The control status is printed beside every
   row (scripts/p1_mark_control.py sidecar); a failed control is disclosed and caps nothing further, since P1 is rung 0.
3. **Reimplementation comparison (A21.1 as amended here)**, rows taken from the reimplementation's
   `reproduction_eligibility/eligible` list only; provisional or unlisted rows read "not eligible":
   - **Family D:** reproduced = identical verdict class (loss / preserved / neither) under both constructions. Both estimates
     and CIs are printed and labelled "estimand under-specified (D1)". The registered text (A7, A8) does not fix whether
     cells are averaged over headers, tones and positions before the AUC. The frozen construction (sender P, neutral tone, each
     position a separate observation) matches A14's centring wording and REVIEW_P1_FAMILYD_CENTRING.md better, and the
     reimplementation (cell mean over 3 × 3 × 2) is also a legitimate reading. A title must hold under both. This rule takes
     precedence for D rows.
   - **Calibrated rows** (calibrated on either side: frozen `size_calibrated`, or reimplementation `size.calibrated`): identical
     verdict, estimate within 1e-6 and CI endpoints within 0.05 LD. The Holm-p tolerance is dropped, because it measures
     Monte Carlo noise between two independent calibrations (2,000 vs 10,000 sims; gaps of 0.02–0.10 observed on synthetic data).
   - **Other eligible rows:** the A21.1 tolerance, unchanged.
   - **Verdict mapping:** frozen "unregistered" and reimplementation "inconclusive" both mean "neither". Any verdict word
     outside the explicit tables in p1_reimpl_compare.py reads "unmapped verdict" and never matches.
   - **Disclosure:** on synthetic data every family D row was "preserved" on both sides, so that agreement is not evidence
     about real data, and every H and C row was calibrated on at least one side.
4. **Headline.** src/headline_p1.py runs with --audit-json on the _fp32 JSON. B_adj and the headline are "not read (A20)".
   The .not_read sidecar also carries the 8B sham-control and wiring-check status.
5. **bf16 replication reads** carry: "the rung-0 robustness control and reimplementation run on the fp32 primary only;
   these bf16 replication rows carry no control status."
6. **Order control.** It runs as frozen, at low priority and after the reads (by release order). Its .not_read sidecar labels
   "not read (A20): order rows descriptive only, instrument failed review; B_adj not read; Q1_desc descriptive, v4.2 reason
   sentences failed naturalness; rung 0". **Disclosure:** the order spec shas moved off A18's table (power 15b1eb03, readout
   96fb7110) because of the A23.4 priority change, the added prereg, import and data pins, and the not_read step. Run commands
   are unchanged.
7. **Blinding disclosures** (LOG.md): an early repo-wide `find` and several `git status` calls showed P1 output file names. No
   P1 output was opened.

## Sha256 of every P1 file

### Frozen code (A18)

| file | sha256 |
|---|---|
| src/analyze_p1_audit.py | cc966b74624a5fb1d81bf10525d96d72f9a40718732995b5a0a00c2f8cdaa7b6 |
| src/behavior_p1_audit.py | a51ee073b933aaa10001412ea66ea3439ac107ec8e78779becc3200ea7bd50a5 |
| src/prompts_p1_audit.py | 0f489069a71475162e8aeb62723b9bc2240bad731342569e1b53a78a36ea0518 |
| src/p1_strata.py | be31902f40e3e9caeaaed8cf685f47cdb07f8ea49062976455a6e2c5e21d7a1d |
| src/headline_p1.py | 95c5f0ec7a3aeee10a2977d8be30bed77d28fb249e251d90f78e9c2a9bb37836 |
| src/analyze_order_p1.py | 3968c0da3af4ef87013438894d1bf8ea0ac39953c5a6368596d58bfea38a8b0c |
| src/analyze_order_v4.py | 1145211226eed06c0768985a63b236fbef95710bcae0547d1b06d4ef4b714b70 |
| src/analyze_offers_v4.py | 630582ef84d67783424d2cb3d558cd39b714398d6b34dbc3f3bc000dc5de6a97 |
| src/behavior_order_v4.py | 595e8fa70c674e21def105fb19efd8de3e4fcb747fc96d9e11668b65a8809dcb |
| src/common.py | 417188b68c902243857620fd87518f5f027967be93411a6c413becf813c22d4f |
| src/gpulock.py | cf24508f75a4e715df88dc056694ffa4fc2397d1fe8c73bc844df2f3f030de0d |
| src/prompts.py | b07b343241d1451f98e5d4a9440da269c3ae6025505532bd6f018b679c98019a |
| src/prompts_offers4.py | e69554a21176eaac5961a9fff9c7adfce8ee245a125f2bdebf84c9d91c2b9055 |
| src/power_p1_audit.py | 90d17aa85de20380daa71e624c8636600a345add4f683b5a7711a20a07f9e614 |

### Gate code (B3 freeze)

| file | sha256 |
|---|---|
| src/analyze_b3_pairs.py | 12aff75f577ec9390667f6ab4a68939ee2edafc0f3e4dc732364c9d3b379b6d0 |
| src/b3_rerun.py | 8cdd7fe3bdeabf79cdd57db3caade3d6a91386fb0c96c97c2e8005330593edec |

### Independent reimplementation (src/indep)

| file | sha256 |
|---|---|
| src/indep/AMBIGUITIES.md | ca39a9b0ac7485bf59f2567abfa45eae979f1823deb1c91bea7ad2f4a0b49844 |
| src/indep/adapters.py | 5c75b45400c0baeb22c6e4db618e3ebf7be4050b02c129092a8c3695a3004602 |
| src/indep/p1_reimpl.py | 434121b69d5a3c02760462768e27724659bd867efade299c326e634276f718b2 |
| src/indep/plant.py | 09d70a86586053c6eb851b74f8005012580ebb0871068386632b8cb541d1e7e6 |

### Robustness and labelling scripts

| file | sha256 |
|---|---|
| scripts/p1_rung1_check.py | 3f3bd525a0faf481320015abc83a8363e0755e3d0738ae9111bed9cb7bff2b90 |
| scripts/p1_schema_map.json | f86eda1b835726fdde125746c4e88ce27b9f52dea68a7e656ed7a9cc83491d27 |
| scripts/p1_mark_superseded.py | 5c1f6d115980f3d2a53f4272c064e9b6e0a9f9720340066aa0780b44ca01704b |
| scripts/p1_mark_control.py | 8239a5f76da3081f42b2ba67183a1d0650a3ac44fcd614c3fd7d7ad7174ae30b |
| scripts/p1_mark_headline_control.py | 0c1e8c02d452af657a24baeec78ad72a060a49a7c2b84af0042da7ddf0b77fe0 |
| scripts/p1_mark_not_read.py | 33b4bea24173c21ef38da12d7d937c0f0d37ba6b8586bb9fe4d17752f022a778 |
| scripts/p1_reimpl_compare.py | d92dff5e7961ce287b2dddad6586d12d8b71834b5df6e79502f812b6207dfda5 |

### Tests

| file | sha256 |
|---|---|
| scripts/test_p1_audit_synth.py | c92ba496dd2aed25633ae1435a84f835f36944a4108f87e05189d337864cdcfb |
| scripts/test_order_p1.py | abd4f23464ca0a890bdc5676bd899051610151f982866059983d6959bfc8386b |
| scripts/test_p1_rung1_check.py | 1c5e027f77dc46e19785fc1414c4c2082c1d40f7fc13bffca9772fd6434f7426 |
| scripts/test_p1_jobs.py | 64ebf3e2a79da42d995ab7b21197aed083934117066c13a8f47b969b1637760e |

### Cloud

| file | sha256 |
|---|---|
| cloud/delta/job_p1_fp32.slurm | 562b503c4b94997b5b11b23f32187c3b5b7393d05fd34a3c24b0ff7b692b18bc |

### Prereg and rules

| file | sha256 |
|---|---|
| PREREG_P1_AUDIT.md | 16f39ada34c6ea0ca2b88cf1768ca9f240e00aa250c76a253fdbbabad5e1299f |
| PREREG_P1_AUDIT_CONSOLIDATED.md | 080bdcce1078bce3d5433b06a66282cd780eae260afa9533efdc94cdd00217c0 |
| REASONS_P1_AUDIT.md | c7e9f93ecb85b6f53a62584ad7a52c2878a16ea23904867aeb7fb61b8f52a50d |
| WARRANT.md | 51c90a9860b06d0f02810c7a0b39fbeb51ad07b2dca35c121313c662f1d71697 |

### Strata

| file | sha256 |
|---|---|
| results/p1_saturation_strata_8b.json | 05979644475b5451cf07404820a871f4a505e72706ba2d16f4ec850d5fc10f8e |
| results/p1_saturation_strata_4b.json | e6ced27b26101598233938bbcae7f37cbadb12e4d34a27d6d6ece8dc9b9832e9 |

### Data

| file | sha256 |
|---|---|
| data/p1_audit.json | c2cec33e3ca73feefa6c7fb2a10644cd4153c1469084b5050fd14c111d9de470 |
| data/p1_audit_pools.py | b2a1ae283a6b4117ff0b734fd04dda8c42aec946695e066d47cca3c9338a2fdb |
| data/build_p1_audit.py | 8d7d3b820e39fec2adf5e4affc2dde5204c92cc57234b2e156e114d3e03e97fe |
| data/items.json | f11cf0ce020cdcd9a7c3a8f5bbfba5abff885a61f1f80e3513d0e1c3c0dbf010 |
| data/split.json | 4f0a625c3e01982fddc9db2345663b0b3f7ecf62f0af0392d849c89e370efbfd |
| data/offers_v4.json | 343f0637cb36fe5e4867d82404db5357453e8a3e5adcc6a57bcc1e931084b305 |
| data/order.json | c6fe45f002bb7a42a215f767fc1bf9c171a50950cbb27aa522b33dbd14019c6d |

### Pinned inputs (already read, public)

| file | sha256 |
|---|---|
| results/behavior_offers4_8b_s1.csv | 867bf484df42bf7741a4609157462549bf204c3d6f57a3bca2036b6f96fc4a14 |
| results/behavior_offers4_8b_s2.csv | 7cc4b885f795c5040754147bbd0e45f6048df01896646e1b75acd7cbbc683791 |
| results/behavior_offers4_4b_full.csv | 77d69f20abee90a62aa1bbf77c0b9ca50ca1906c288c55ac797dbf9fab35ce51 |
| results/cloud/phase0_8b.csv | 466ac61b9b7e1eb77c5fd79cccf16b909a2140ff0dce0aef5a093945505186a4 |
| results/cloud/phase0_compare.json | 5c81b10a1101b2287cb05b5f613158553ce2893269407619a4941037281ce3ee |

### Queue specs (P1 and order control)

The running p1_audit_8b spec differs from A18's 58a29789 only because the runner writes its start fields into it; the frozen
bytes are in git history.

| spec | sha256 |
|---|---|
| queue/held/order4_8b.json | 6dc4dd7f93875f742b7b5c0e036126f2a2fa24a7a729e1efa851f325cd6378aa |
| queue/held/order4_8b_p1_power.json | 1535315b24406a8100b224ae9b87b9456eb5196fe684a6b9894ac293605c919c |
| queue/held/order4_8b_p1_readout.json | 384e2406669f03137bbbf38159068db9506b0114a1befe4d6dcef4b26c7e3e85 |
| queue/held/p1_headline_fp32.json | fadb358a321edc762e8ed5c00c7bc19229332dcb140eddf455b7e149be72fbf4 |
| queue/held/p1_read_4b.json | b59f6f9df7e04d4e1bd2f70d1497080dabd92581d2dc3f4de92d26812c2c82b6 |
| queue/held/p1_read_4b_fp32.json | 5b7ebf6bf82ac3d1370d336e7daf1bdffc02ed6c1c719b35ada74b36dc957b83 |
| queue/held/p1_read_8b.json | 1755a323dbcbf6830d83983a4c75bba1c51456dc3d9cfa96276132ae6424109d |
| queue/held/p1_read_8b_fp32.json | d87d15799df4340eea523ecfb94da16a7c6eb6bb6f294ad77a2773fc27b39b41 |
| queue/held/p1_reimpl_4b_fp32.json | a161ffc95d9db3876198a8b34d515d60d6c913b744b646a6b857dcf4c2e9abb4 |
| queue/held/p1_reimpl_8b_fp32.json | 430370611e3ce4cb1c143a60641121f2afbb11556c60657fece765283dd12c78 |
| queue/held/p1_rung1_4b_fp32.json | d493c984ec9a22e272396b6ffe456e576363b12d5238a9c765100486cb885064 |
| queue/held/p1_rung1_8b_fp32.json | 1dcfee4eea151ca7cd02bfd9b7e0b4e3808e3c94b79d7b6dae4b446520fbb4f5 |
| queue/held/p1_wiring_4b_fp32.json | 665185a07e7062b28da21f44c9f5aec44f19bcf6c040f9e3f0fed3e7913fc910 |
| queue/held/p1_wiring_8b_fp32.json | 53fce6263ef26f29680b32055c141aeef35c86c3bd00c9638c46e85d0d5be68f |
| queue/pending/p1_audit_4b.json | b80685c03e5e37b8a146d0cfb67f423054aec571f9ad6649b54aa75c668f4ef2 |
| queue/running/p1_audit_8b.json | ee028d42aaf7088d4b1bc9b5a933a612b5d59ec63afc2e250474f65591d7c404 |

Tokens filled at read time from the landed files (hash only, never opened): `__CSV_SHA_*__`, `__JSON_SHA_*__`.

## History scrub re-pin (2026-12-22, after the paper-file scrub; Soumil via advisor)

Paper files were removed from the public history (COMMIT_MAP_SCRUB.md maps every old commit hash to its new one). File contents and every sha256 in this file are unchanged. Commit hashes quoted elsewhere in this file, the prereg or LOG.md are pre-scrub: map them with COMMIT_MAP_SCRUB.md. The only spec change is that the B3 freeze gate's last-commit id for src/analyze_b3_pairs.py moves 24ee14f1b158 → d12ab23cb275 (the same commit, rewritten). The edit is substitution-only, checked by diffing against the old spec with both hashes masked. The Delta EXPECT_SHA 55d19cc (now f07c366) is unchanged on Delta's own checkout until the queued jobs finish.

| spec | old sha256 | new sha256 |
|---|---|---|
| queue/held/p1_read_4b.json | b59f6f9df7e04d4e1bd2f70d1497080dabd92581d2dc3f4de92d26812c2c82b6 | 9388631ba67eea082a625bc78aa987185f3b6922444bda9e848262a9344244ac |
| queue/held/p1_read_4b_fp32.json | 5b7ebf6bf82ac3d1370d336e7daf1bdffc02ed6c1c719b35ada74b36dc957b83 | 72167c320ce95409afa59ea1d402b4a26da2a1b5146ff1878fb34d09aa26ad8e |
| queue/held/p1_read_8b.json | 1755a323dbcbf6830d83983a4c75bba1c51456dc3d9cfa96276132ae6424109d | a8f2bc2b50f154da08ae90c74b3907ce0c0513b970d22d2c4aa91ccf782825c8 |
| queue/held/p1_read_8b_fp32.json | d87d15799df4340eea523ecfb94da16a7c6eb6bb6f294ad77a2773fc27b39b41 | 7d35bd6a5ea0f331270c7fda77f4b1b75fb61fe5652a23f9bb321537bcec24ee |
| queue/held/p1_rung1_4b_fp32.json | d493c984ec9a22e272396b6ffe456e576363b12d5238a9c765100486cb885064 | 7ede14eb49aca1893bca977c647fd0f9eb0b89249dcd6fe642de60d6bb18b2a5 |
| queue/held/p1_rung1_8b_fp32.json | 1dcfee4eea151ca7cd02bfd9b7e0b4e3808e3c94b79d7b6dae4b446520fbb4f5 | 7ef80f8213c4841064cbc9f0c825538722e2bf65c5be9bd48586e8c4b91e09d5 |
| queue/held/p1_wiring_4b_fp32.json | 665185a07e7062b28da21f44c9f5aec44f19bcf6c040f9e3f0fed3e7913fc910 | ff1f682f3c68f92db76cf35c3f9ad09758a19509766d090e468c50039bdb60b5 |
| queue/held/p1_wiring_8b_fp32.json | 53fce6263ef26f29680b32055c141aeef35c86c3bd00c9638c46e85d0d5be68f | 36d35c4e0665073bcd08b0bd243fb10794b1e809c7e1c4e462ef8029ca10b250 |

## Priority-only edit (2026-12-22, advisor: the B8′ line outranks B; P1 4B read waits on Delta anyway)

queue/pending/p1_audit_4b.json: priority 60 → 50, below the B8′ main grid and the P2C3 deciding pair. Nothing else changed (git diff -U0). The frozen A18 bytes (sha b80685c0…) stay in git history, where the Delta job script's spec lookup finds them.

| spec | old sha256 | new sha256 |
|---|---|---|
| queue/pending/p1_audit_4b.json | b80685c03e5e37b8a146d0cfb67f423054aec571f9ad6649b54aa75c668f4ef2 | 930090fe706c39daba9bdd927b17bb7caba5ca29fe6a8983df5fabc5391ba946 |

## Interactive-chunk fallback (2026-12-22, Soumil approved the switch in main chat; G3 PASS; main, operational)
The primary fp32 read runs as ONE_SHOT 1 h chunks on gpuA40x4-interactive, resubmitted by hand (the automatic loop needs a separate yes). Each chunk runs the identical P1 command at EXPECT_SHA 55d19cc1cf74dd8bd406bee387ed7a1e3dea2abf (maps to f07c366), from copies outside $REPO:
- cloud/delta/run_p1_chunks.sh f4cbdd958ad4180fd5cab05ce195eab183af019baba4fe3a4cab7c4b5eaac73c
- cloud/delta/job_p1_fp32_chunk.slurm 63daef05aaa77b2397a654940877206997cef9e48271ee541372e062a404949b
The batch jobs 25560859/25560860 are cancelled before the first chunk. Charge: 1.28 GPU-h per wall hour (MAX_TRES on the 80 GB memory request), about 8.2–9.7 GPU-h in total (ceiling 15.4).
Automatic resubmission (ONE_SHOT=0) approved by Soumil in main chat, 2026-12-22, after chunk 1.
Reboot-safe controller (2026-12-22, G3 PASS): scrontab is disabled on Delta and login-node cron is refused, so the controller is the Mac-side `scripts/p1_chunk_tick_mac.sh --tick` (6961e310), calling the driver's idempotent TICK mode every 300 s over the ControlMaster. Driver cloud/delta/run_p1_chunks.sh is now 5bd78245 (was f4cbdd95; adds TICK, run logic unchanged); controller.env aa7ad55d (INTERACTIVE_MAX_GPUS=1). The chunk job is unchanged (63daef05). The 2-GPU job (1bdd945a) is OFF until a concurrency test passes. Chunk 1 = job 25601892 (planned stop, group 36/180, 3,107 s); chunk 2 = job 25602684.
