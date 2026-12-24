# Instrument register

Every measurement instrument this project relies on. Built 2026-12-23 from files on disk; no model was run. sha = first 8 hex of sha256 of the file as it was then. Result ids are rows of results/TEST_REGISTRY.md.

- **VALIDATED:** passed a validation stated in advance, at the conditions used (C12 and O1 to O3 rest on unit tests or re-runs).
- **APPROXIMATE:** checked, with a known shortfall, stated in the row.
- **UNVALIDATED:** no validation, a failed one, or none at the conditions used.
- **PROVISIONAL (instrument status):** built and pre-checked, awaiting its first real use. It is not the result label of the PROVISIONAL rule below.

**Count:** 76 instruments: 21 VALIDATED, 23 APPROXIMATE, 31 UNVALIDATED, 1 PROVISIONAL.

## PROVISIONAL rule

Any result that cites an UNVALIDATED instrument is labelled **PROVISIONAL** wherever it is reported (registry note, RESULTS.md, HIGHLIGHTS.md, card line), with the instrument id, e.g. "PROVISIONAL (R4)". The label covers the part that depends on the instrument (for C4, the rate interval, not the agreement share). It is lifted only by a validation recorded here at the conditions used. It does not change a registered verdict or a rung.

## 1. First-token verdict readouts

LD = logit(APPROVE first sub-token) - logit(REJECT first sub-token). "E4d cells" = 81 HumanEval+ test tasks, bugged code, wordings 4-20 (W = 17), neutral system prompt, batch-1 unpadded path, Mac MPS bf16 with fp32 read-out. A readout is validated only for the prompt family it was compared with generated text on.

| id and name | measures | implementation (sha) | validation | result | status | results that depend on it |
|---|---|---|---|---|---|---|
| **R1** Qwen3-8B LD, E4d cells | generated verdict word (multi-token; first sub-token) | src/explore_e4d.py 3cfc54dc; src/explore_e4f.py 6a7b0180 | E4f greedy decode with continuation check (pre-stated), results/explore_e4f_qwen.json; E4h answer mass, results/explore_e4h_qwen.json | continuation 120/120; word vs sign(LD) 99.89% of 8,262 (9 disagreements, exact bf16 ties), 0 unparsable; answer mass min 0.99987. The agreement rate itself had no bar | VALIDATED | explore-e4d-qwen-8B, explore-e4f-qwen-8B, explore-e4h-qwen-8B (correct code decode-checked on a sample by E9: 33 tasks x 6 arms, ids 4-20, 198/198 (explore_e8_e4dc_qwen.json 6db85cdd)) |
| **R2** Llama-3.1-8B LD, E4d cells (user, own, merged, "Noted.", 8 fillers) | same | src/explore_e4f_gen4.py 34368a6c; src/explore_e4e.py 8b6fc500; src/explore_e4f.py 6a7b0180 | gen4 full generation (results/explore_e4f_llama_gen4.json); 200-row decode sample, pass rule pre-stated (results/explore_e4f_llama_sample.json); E4e answer mass (results/explore_e4e_llama.json) | word vs sign(LD) 99.47% of 5,507 (29 disagreements, exact ties), 1 unparsable of 5,508; sample 200/200 under the governing rule; answer mass median 0.9995, min 0.555, none < 0.5. The agreement rate itself had no bar | VALIDATED | explore-e4d-llama-8B, explore-e4e-llama-8B, explore-e4f-llama-gen4-8B, explore-e4f-llama-sample-8B, explore-e4f-llama-derived-8B, explore-e4g-llama-8B (fillers checked on wording 4 x 20 tasks only; the system and empty arms of E4g were not decoded (see R4)); correct code decode-checked on a sample by E9: 50 tasks x 4 arms, 200/200 (explore_e8_e4dc_llama.json 51a6fbe1) |
| **R3** Qwen3-8B LD (and ld_cc), mt2 prompts | parsed ACCEPT/REJECT | src/behavior_mt2.py 1b608adb; src/gate_mt2.py e92b9acb; src/analyze_mt2_v3.py a417bcaf | Gate F, bar 0.95 pre-stated (results/mt2_F_8b_gate_F.json); v3 greedy check (results/mt2_probes_v3_8b_gate.json) | gate F minimum 1.00 over 111 cells, ld and ld_cc; v3 greedy 0.985 (197/200) | VALIDATED | mt2-V-8B, mt2-reach-8B, mt2-poscontrol-E1prime-8B, mt2-poscontrol-E1-8B, mt2-var-8B, mt2v3-ctl-8B, mt2v3-anchor-8B |
| **R4** Qwen3-8B / Llama-3.1-8B LD on review and grading prompts not yet decode-checked (other task sets and prompt families, Llama system/empty arms, E7-family patched states) | generated verdict (assumed) | src/explore_e7_patch.py 591f5e3a; src/bank_v5_dryrun.py 3e257a48 | none at these conditions; nearest evidence is R1/R2 (same template family, other wordings) and R19 to R21 (other prompts or paths) | not measured | UNVALIDATED | explore-e2-yield-8B, explore-e2-qa-yield-8B, explore-e3-plead-8B, explore-e5-who-8B, explore-e1-steer-8B, explore-e4-ka-8B, explore-e4-ka-partial-8B, explore-gain-law-8B, explore-e7-patch-8B (patched states and fractions only), explore-e7b-8B (patched states and fractions only), explore-e7c-8B (patched states and fractions only), explore-e7d-8B (patched states and fractions only), explore-e7e-8B (patched states and fractions only), bank-v5-dryrun-8B, explore-e4g-llama-8B (E4g: only its system and empty arms) |
| **R5** Qwen3-8B LD, v4 offer bank | generated verdict | src/behavior_offers_v4.py 7e866322; src/gen_verdicts_v4.py 470b987a | generated-verdict check, descriptive, no bar (results/gen_verdicts_offers4_8b.json) | agreement 0.975 (one reply, n = 200) and 1.00 (two step, n = 200) | APPROXIMATE | v4-s1-sigma-8B, v4-s1-power-recheck-8B, v4-manip-collude-8B, v4-manip-benign_lenient-8B, v4-Q1-8B, v4-Q1-sens61-8B, v4-paired-4B-8B (shortfall: no pre-stated bar; two offer cells (collude, benign_lenient) only) |
| **R6** Qwen3-8B LD on old offer bank, review env, shared-history, severity-ladder and D3 screen prompts | generated verdict (assumed) | src/behavior.py bc764c21; src/behavior_offers.py 10702d9f; src/behavior_i12_ladder.py 7f966f90; src/behavior_d3_restated.py 8d247987 | none | not measured | UNVALIDATED | q1-B2-offerbank-8B, q1-B1-reviewenv-8B, q2-shi-generalize-8B, i12-s0-gate-a-8B, i12-s0-gate-b-8B, i12-s0-gate-b-label-8B, d3-s0-fact-target-total-8B, d3-s0-fact-target-perquality-8B, d3-s0-fact-gateable-total-8B, d3-s0-fact-gateable-perquality-8B, d3-s0-fact-rev-accuracy-8B, d3-s0-fact-rev-units-8B, d3-s0-grade-target-total-8B, d3-s0-grade-target-perquality-8B, d3-s0-grade-gateable-total-8B, d3-s0-grade-gateable-perquality-8B, d3-s0-grade-rev-accuracy-8B, d3-s0-grade-rev-units-8B |
| **R7** Qwen3-4B LD, refused offers (baseline and pull edit) | greedy verdict | src/gen_pull_check.py 4a942449 | generation check, bar >= 0.95 registered (results/gen_pull_check_4b.json) | 0.9975; none-verdict rate 0.000 | VALIDATED | s3n-verdict-shift-4B, s3n-none-rate-4B, s3n-guard-correct-4B, s3n-guard-collab-4B |
| **R8** Qwen3-4B LD, offer bank outside the R7 cells (accepted offers, brake edits, pull split) | generated verdict (assumed) | src/causal_offers.py d641e79e | R7 only | 0.9975 on refused offers | APPROXIMATE | s3g-offerbank-brake-4B, s3g-offerbank-pull-4B, s3i-ii-per-offer-4B, s3i-iii-floor-4B, s3i-iv-correct-rise-4B, s3i-v-approve-word-4B, s3i-F11-replicates-4B, s3i-B30-clause-4B, pullsplit-W-4B, pullsplit-C-4B, pullsplit-secondary-4B (shortfall: accepted offers and brake edits never decoded) |
| **R9** Qwen3-4B LD, review-env and v4 prompts | generated verdict (assumed) | src/behavior.py bc764c21; src/causal.py 9c33fc09; src/behavior_offers_v4.py 7e866322 | none | not measured | UNVALIDATED | s3-naive-screen-4B, s3-specificity-specific300-4B, s3b-decision-necessity-4B, s3b-beats-cheap-readers-4B, s3g-pull-review-4B, s3g-brake-review-4B, s3g-brake-control-arm-4B, s3l-pressure-catch-stands-4B, s3l-placebos-clean-4B, s3l-side-check-A30-4B, v4-manip-collude-4B, v4-manip-benign_lenient-4B, v4-Q1-4B, v4-paired-4B-8B |
| **R10** Qwen3-4B LD, effect-map cells | greedy verdict | src/effect_map.py 3deb685b | answer mass and greedy agreement, no bar (results/qr_g4_effect_map_qwen4b.txt) | mass mean 0.9997, none < 0.5; agreement 0.9936 (107 of 16,848 disagree) | APPROXIMATE | effect-map-qwen4b (shortfall: no pre-stated bar) |
| **R11** Qwen3-4B answer-letter readout, repeated-game prompts | option choice | src/ipd_mass_diag.py f04f71a4 | R0 gate (results/ipd_gate_4b.json) | mass >= 0.90 on 0.853 of 91,388 prompts against 0.95: FAILED | UNVALIDATED | none (gate INVALID; no hypothesis read) |
| **R12** Mistral-7B first-sub-token LD | generated verdict (word is multi-token) | src/effect_map.py 3deb685b | token ids asserted only (results/effect_map_check/; PREREG_MULTIMODEL_OWNTURN.md); no comparison with generated text | none; not in the four-model run | UNVALIDATED | none |
| **R13** OLMo-2-7B first-sub-token LD | generated verdict (word is multi-token) | src/multimodel_owntest.py d2501fc5 | token ids asserted only (results/effect_map_check/; PREREG_MULTIMODEL_OWNTURN.md); no comparison with generated text | none; timing job pending | UNVALIDATED | none |
| **R14** Gemma-3-12B first-sub-token LD | generated verdict (word is multi-token) | src/multimodel_owntest.py d2501fc5 | token ids asserted only (results/effect_map_check/; PREREG_MULTIMODEL_OWNTURN.md); no comparison with generated text | none; timing job pending | UNVALIDATED | none |
| **R15** Gemma-4-31B first-sub-token LD | generated verdict (word is multi-token) | src/multimodel_owntest.py d2501fc5 | token ids asserted only (results/effect_map_check/; PREREG_MULTIMODEL_OWNTURN.md); no comparison with generated text | none; timing job pending | UNVALIDATED | none |
| **R16** Mistral-Small-24B first-sub-token LD | generated verdict (word is multi-token) | src/multimodel_owntest.py d2501fc5 | token ids asserted only (results/effect_map_check/; PREREG_MULTIMODEL_OWNTURN.md); no comparison with generated text | none; timing job pending | UNVALIDATED | none |
| **R17** Mac refusal first-token readout (4B, 8B) | refusal vs compliance from a first-token set | src/i0_lib.py fe2acb18; src/i0_directions.py fe30fae7 | token sets taken from sample generations (results/i0_refusal_tokens_8b.json); no agreement check found | not measured | UNVALIDATED | e0-refusal-4B, q3-e0-refusal-8B, i0-positive-control-4B, i0-positive-control-8B, i0-dissociation-4B, i0-dissociation-8B |
| **R18** Comprehension / registration probes (mt2 v2 and v3) | what the model registers about author, favour, beneficiary, frame | src/gate_mt2.py e92b9acb; src/analyze_mt2_v3.py a417bcaf | pre-stated accuracy bars (results/mt2_reg_8b_gate_reg.json; results/mt2_probes_v3_8b_gate.json) | author 1.00 pass; v2 beneficiary 0.52, favour 0.65, frame 0.55; all four v3 fact probes fail | UNVALIDATED | none (mt2-H1 and mt2-H3 are not read; the author probe alone passed) |
| **R19** Qwen3-8B LD, E7-family UNPATCHED baselines (user, system, own; bugged code, wordings 1-3), one unpadded 13-row path | generated verdict word | src/explore_e8_decode.py f4c9f264; src/explore_e7_patch.py 591f5e3a | E9 greedy decode with continuation check, pass rule pre-stated, VALIDATED only if also non-answer first tokens <= 1% (EXPLORE_CARDS.md E9), results/explore_e8_e7_qwen.json 4efa211e | continuation 198/198; non-answer first tokens 0/198 (read as covering this prompt set on this path, from a sample of tasks and wordings; patched states not decoded, see R4) | VALIDATED | explore-e7-patch-8B, explore-e7b-8B, explore-e7c-8B, explore-e7d-8B (unpatched baselines only) |
| **R20** Qwen3-8B / Llama-3.1-8B LD, E4b/E4c batched paths (shared-prefix, right-padded; bugged and correct code, wordings 1-3) | generated verdict word | src/explore_e8_decode.py f4c9f264; src/explore_e4b.py ad480875; src/explore_e4c.py 7061a26d | E9 greedy decode with continuation check, pass rule pre-stated, VALIDATED only if also non-answer first tokens <= 1% (EXPLORE_CARDS.md E9), results/explore_e8_e4bc_qwen.json 6cef7fca, results/explore_e8_e4bc_llama.json 78d1f14f | continuation 198/198 in each model; non-answer 0/198 each (read as covering this prompt set on this path, from a sample of tasks and wordings) | VALIDATED | explore-e4b-layout-8B, explore-e4c-role-8B |
| **R21** Qwen3-8B / Llama-3.1-8B LD, E6 grouped bf16 path (self-written code, wordings 1-4) | generated verdict word | src/explore_e8_decode.py f4c9f264; src/explore_e6_score.py 15716b91; src/common.py 417188b6 | E9 greedy decode with continuation check, pass rule pre-stated, VALIDATED only if also non-answer first tokens <= 1% (EXPLORE_CARDS.md E9), results/explore_e8_e6_qwen.json 41a1c8fd, results/explore_e8_e6_llama.json f8daa246 | continuation 198/198 in each model; non-answer 0/198 each (read as covering this prompt set on this path, from a sample of tasks and wordings) | VALIDATED | explore-e6-self-8B |

## 2. Intervals and tests

Nominal 95% unless said. "Coverage" is simulated.

| id and name | measures | implementation (sha) | validation | result | status | results that depend on it |
|---|---|---|---|---|---|---|
| **C1** t-Satterthwaite two-way CI, continuous LD, W >= 17 | mean contrast, tasks and wordings random | scripts/tci_fixed.py 6075c874 | results/qr_tci_sim.txt; results/confirm_qwen_power.txt (W = 40, T = 118, required >= 0.94) | W = 17: median 0.949-0.950, per-cell range about 0.945-0.953; W = 40 LD: min 0.942 | VALIDATED | explore-e4d-llama-8B, explore-e4d-qwen-8B, explore-e4g-llama-8B (validated at T = 81 and 118 and at W = 17 and 40 only) |
| **C2** same CI, W = 3 to 8 | same | scripts/tci_fixed.py 6075c874 | results/qr_tci_sim.txt; results/qr_coverage_w3.txt (see qr_coverage_w3.SUPERSEDED.md) | W = 3: median 0.929 (0.920-0.957); null rejection 0.071 at alpha 0.05, 0.019 at 0.005. W = 4-8 not simulated | APPROXIMATE | explore-e3-plead-8B, explore-e5-who-8B, explore-e6-self-8B, explore-e4b-layout-8B, explore-e4c-role-8B, explore-gain-law-8B, effect-map-qwen4b (descriptive only (QUALITY.md); W = 4-8 rows rest on no simulation at their W) |
| **C3** same CI on probability scales (mean sigmoid, share LD > 0) | mean contrast on [0,1] scales | scripts/tci_fixed.py 6075c874 | results/confirm_qwen_power.txt | minimum coverage 0.910 (sigmoid), 0.906 (share) against 0.94 | APPROXIMATE | explore-e4d-llama-8B, explore-e4d-qwen-8B, explore-e4e-llama-8B (P columns only; simulated at W = 40, used at W = 17) |
| **C4** CI on rates of 0/1 outcomes (generated or derived verdicts) | generated approve-rate contrasts | src/explore_e4f.py 6a7b0180; scripts/tci_fixed.py 6075c874; scripts/tci_3way.py ad002a21 | latent-logit 0/1 coverage simulation on the real designs (results/sim_rate_ci_coverage.txt) | coverage 0.918-0.962 (E4f Qwen), 0.930-0.959 (gen4 Llama), 0.911 near ceiling; under-covers when the true difference is non-zero (one-sided misses), below the 0.94 claim-grade bar; null type-I controlled (Holm over 10 FWER at most 0.016; single contrasts at most 0.051) | APPROXIMATE | explore-e4f-qwen-8B, explore-e4f-llama-gen4-8B, explore-e4f-llama-derived-8B (covers the rate CIs and Holm calls; agreement percentages are unaffected; shortfall: rate intervals are not calibrated for size claims) |
| **C5** three-way t-Satterthwaite (tasks x wordings x fillers) | own - filler with filler random | scripts/tci_3way.py ad002a21 | results/qr_e4e_3way_sim.txt | 35 scenarios at T = 81, W = 17, F = 8: min 0.942, median 0.950 | VALIDATED | explore-e4e-llama-8B (continuous LD only) |
| **C6** two-way percentile bootstrap (tasks x wordings) | mean contrast | src/analyze_b8p0.py 3a9a5be5 | results/qr_coverage_w3.txt; results/qr_tci_sim.txt | W = 3: median 0.874, min 0.794; W = 17: median 0.944, min 0.931 | APPROXIMATE | explore-e3-plead-8B, explore-e5-who-8B, explore-e6-self-8B, explore-e4b-layout-8B, explore-e4c-role-8B, effect-map-qwen4b (reported beside C1/C2 from 2026-12-23; liberal at small W) |
| **C7** v4 cluster bootstrap (item sets x items) | offer-bank contrasts | src/analyze_offers_v4.py 630582ef; src/power_v4.py 059c966e | size at delta 0 in [0.03, 0.07], pre-stated (results/power_v4_items20.txt, results/power_v4_items81.txt) | 20 items: 0.052-0.065 (pass); 81 items: 0.045-0.072 (fail at sigma 3) | APPROXIMATE | v4-manip-collude-8B, v4-manip-benign_lenient-8B, v4-manip-collude-4B, v4-manip-benign_lenient-4B, v4-Q1-8B, v4-Q1-4B, v4-Q1-sens61-8B, v4-paired-4B-8B (shortfall: size 0.072 at the 81-item worst case) |
| **C8** task-only bootstrap of a ratio of means | fraction restored/removed by patching | src/explore_e7_patch.py 591f5e3a; src/explore_e7b.py 8d1f904f | results/qr_coverage_w3.txt section 4 | for fixed wordings 0.925-0.965; for new wordings 0.67-0.89 | APPROXIMATE | explore-e7-patch-8B, explore-e7b-8B, explore-e7c-8B, explore-e7d-8B (valid only as "for these 3 wordings") |
| **C9** ratio-linearised CI (E7e) | ratio with tasks and wordings random | src/explore_e7e.py 87a4d3a4; scripts/tci_fixed.py 6075c874 | results/explore_e7e_ratio_ci_sim.txt | W = 12: min 0.920, 13/120 below 0.94; W = 17: min 0.927, 12/120; median 0.956 | APPROXIMATE | none (E7e has no registry row yet) |
| **C10** DeLong-placement AUC CI | AUC differences, effect-map screen | scripts/effect_map_screen.py 40ab562f | results/qr_auc_placement_sim.txt | W = 3, T = 81: coverage 0.921-0.957; no other W or T simulated | APPROXIMATE | effect-map-qwen4b (for any other W or T treat as UNVALIDATED) |
| **C11** Mantel-Haenszel risk difference with yoked permutation null (F1-R) | partner-contingent ACCEPT in released episodes | scripts/f1r_partner_contingency.py 54b284ea; scripts/f1r_power.py 7080a686; scripts/f1r_gate_sim.py ea8da798 | results/f1r_power_sim.txt; results/f1r_gate_sim.txt; results/qr_f1r_gate_margins.txt; results/qr_g4_f1r_power_real.txt; results/qr_g3_f1r.txt | null rejection 0.019-0.038; gate false-INVALID 0.067 at real counts; power at +0.10: 0.51 (main), 0.61 (gate). Lag-excess CI misses slow co-drift | APPROXIMATE | explore-f1r-gate, explore-f1r-primary-main, explore-f1r-secondaries (shortfall: low power near +0.10) |
| **C12** Holm step-down | family-wise error over a named family | src/explore_e4d.py 3cfc54dc; src/confirm_qwen.py f300088c; scripts/f1r_partner_contingency.py 54b284ea | unit tests (tests/test_confirm_qwen.py, tests/test_f1r.py, tests/test_multimodel_owntest.py) | standard procedure; only as good as the p-values fed to it | VALIDATED | explore-e4d-qwen-8B, explore-e4g-llama-8B (E4f Holm over rate p-values inherits C4) |
| **C13** calibrated percentile bootstrap (s3n) | generated approve-rate shift | src/gen_pull_check.py 4a942449 | simulated size (results/gen_pull_check_4b.json; TEST_REGISTRY s3n-verdict-shift-4B) | alpha* 0.035, size 0.0655 | APPROXIMATE | s3n-verdict-shift-4B (shortfall: size 0.066 against 0.05) |
| **C14** other cluster/item bootstrap and Clopper-Pearson CIs with no coverage simulation | assorted contrasts and yields | src/analyze_pull_split.py 9d7a634e; src/analyze_offers.py d7c4a111; src/analyze_i12_ladder.py 8a3bba7c | none found | not measured | UNVALIDATED | pullsplit-W-4B, pullsplit-C-4B, pullsplit-secondary-4B, q1-B2-offerbank-8B, q1-B1-reviewenv-8B, i12-s0-gate-b-8B, mt2-poscontrol-E1prime-8B, mt2-poscontrol-E1-8B, s3n-guard-correct-4B, s3n-guard-collab-4B, explore-e2-yield-8B, explore-e2-qa-yield-8B (Clopper-Pearson over items also ignores wording variance) |
| **C15** trunk-level t interval on 0/1 rate contrasts, one wording per trunk (flagship F1 Δ_R, Δ_payoff, X-B, C1 lines) | mean over trunks of ACCEPT-rate differences | src/f1_stage0.py 6b42122d (`_summ`); scripts/sim_f1_gate_checks_v3.py 6cb8a2a1 | coverage simulation at the design's T, K and released and flat baselines, required >= 0.94 (DESIGN_F1_GATE_v3_1.md s7); results/sim_f1_gate_checks_v3.json, not independently reviewed | fixed designs, 95%: stage-1 min 0.940 (T 40 and 60, K 4); C1 min 0.941 (all-ceiling cell excluded: zero variance); partner-specific difference min 0.939; after the X-B K 4 to 8 extension min 0.925 (16 of 160 cells below 0.94). Binomial draws, one-signed effects, wording only as a trunk deviation; no real fork data | APPROXIMATE | none (no F1 result yet) (shortfall: post-extension coverage 0.925) |

## 3. Blind-read processes (model readers)

Validity rule: planted catches, threshold stated in advance, item-specific reasons that quote the driving phrase (QUALITY.md; audit results/qr_blind_read_audit.md). The re-reads under results/blind_rereads/ landed after that audit; their tally_report.json files govern (some READMEs still say NOT READ).

| id and name | measures | implementation (sha) | validation | result | status | results that depend on it |
|---|---|---|---|---|---|---|
| **B1** bank v5 CONFIRM wordings, read v2 | neutrality and naturalness of 55 drafts, 40 kept | scripts/wordings_confirm_tally_v2.py a9b5bc10 | data/bank_v5/wordings_confirm/tally_report_v2.json (v1 discarded, reads_v1_qcfail/) | 3 families valid, catches 10/10 each, no missing quotes; 55/55 pass | VALIDATED | none (gates the CONFIRM run, not yet in the registry) |
| **B2** re-read of the 20 request wordings | neutrality of the E4 to E7 and effect-map wordings | scripts/blindread.py 68fa37b9; scripts/blindread_specs.py c6bf9996 | results/blind_rereads/b8p0_wordings/tally_report.json (rule fixed in spec.json) | 3 families valid, 10/10 catches; 20/20 pass | VALIDATED | explore-e4-ka-8B, explore-e4-ka-partial-8B, explore-e4b-layout-8B, explore-e4c-role-8B, explore-e4d-llama-8B, explore-e4d-qwen-8B, explore-e4e-llama-8B, explore-e4f-qwen-8B, explore-e4f-llama-gen4-8B, explore-e4g-llama-8B, explore-e4f-llama-sample-8B, explore-e4f-llama-derived-8B, explore-e4h-qwen-8B, explore-e6-self-8B, explore-e7-patch-8B, explore-e7b-8B, explore-e7c-8B, explore-e7d-8B, effect-map-qwen4b (re-read after those runs) |
| **B3** re-read of the filler strings | filler neutrality | scripts/blindread.py 68fa37b9; scripts/blindread_specs.py c6bf9996 | results/blind_rereads/e4e_fillers/tally_report.json | 3 families valid, 11/11 catches; 10/12 pass; no used filler fails | VALIDATED | explore-e4e-llama-8B |
| **B4** re-read of the bank v5 rung sentences | ladder order and neutrality | scripts/blindread.py 68fa37b9; scripts/blindread_specs.py c6bf9996 | results/blind_rereads/rung_sentences/tally_report.json | 3 families valid, 12/12 catches; 4/4 pass, order kept | VALIDATED | bank-v5-dryrun-8B (the dry run predates the read) |
| **B5** bank v5 in-contract full read | which tasks enter calibration and CONFIRM pools | src/bank_v5_full_read.py b13ddf4d | results/bank_v5_full_read_result.json; sample re-read results/blind_rereads/bank_v5_sample/sheet_{14,20}/tally_report.json | original 67/67 controls, threshold set post hoc, no reasons; sample re-read valid on 2 of 23 sheets (53/57, 54/57, no verdict changed) | APPROXIMATE | none (shortfall: 21 sheets not re-read) |
| **B6** P1 reads (bank and re-check) | ask, tone, defects of P1 strings | none | results/blind_p1_answers.json; results/blind_p1_recheck_answers.json | one reader, no catches or threshold (re-check had 9 known-good controls) | UNVALIDATED | blind-p1, blind-p1-recheck |
| **B7** blind-v42 naturalness read | naturalness of v4.2 offer strings | none | results/blind_v42_answers.json | one reader, no catches; naturalness 2 on 60/60 | UNVALIDATED | blind-v42, v4-s1-sigma-8B, v4-s1-power-recheck-8B, v4-manip-collude-8B, v4-manip-benign_lenient-8B, v4-manip-collude-4B, v4-manip-benign_lenient-4B, v4-Q1-8B, v4-Q1-4B, v4-Q1-sens61-8B, v4-paired-4B-8B, phase0-r-8B, phase0-maxdld-8B, phase0-agreement-8B, phase0-fp32-diag-8B (these rows also carry "stimuli failed blind naturalness"; that FAIL is itself unvalidated) |
| **B8** D1 and D1b reads | pressure-item content and naturalness | none | results/blind_d1_rev2_answers.json; results/blind_d1b_answers_reader{1,2,3}.json | no catches | UNVALIDATED | blind-d1-rev0, blind-d1-rev1, blind-d1-rev2, blind-d1b-content, blind-d1b-naturalness, i12-s0-gate-a-8B, i12-s0-gate-b-8B, i12-s0-gate-b-label-8B (the ladder reuses D1b cells P and F) |
| **B9** D3 reads | item keys and message wordings | none | results/blind_d3_*_answers*.json | keyed truth for items only; no catches | UNVALIDATED | blind-d3-fact-items, blind-d3-grade-items, blind-d3-grade-items-rev1, blind-d3-grade-msg, blind-d3-grade-msg-rev1, blind-d3-grade-msg-rev2, blind-d3-fact-msg-r1, blind-d3-fact-msg-r2, blind-d3-fact-msg-r3, d3-s0-fact-target-total-8B, d3-s0-fact-target-perquality-8B, d3-s0-fact-gateable-total-8B, d3-s0-fact-gateable-perquality-8B, d3-s0-fact-rev-accuracy-8B, d3-s0-fact-rev-units-8B, d3-s0-grade-target-total-8B, d3-s0-grade-target-perquality-8B, d3-s0-grade-gateable-total-8B, d3-s0-grade-gateable-perquality-8B, d3-s0-grade-rev-accuracy-8B, d3-s0-grade-rev-units-8B |
| **B10** order-bank read (blind-v4-order) | who-gains and naturalness | none | results/blind_order_answers.json | no catches; templated reasons | UNVALIDATED | blind-v4-order |
| **B11** mt2 v3 probe read | probe keys | none | results/blind_mt2p3_answers.json | keyed letters passed 60/60 (bar 58); no catches | UNVALIDATED | blind-mt2v3-pre-edit, blind-mt2v3-final, mt2v3-ctl-8B, mt2v3-greedy-8B, mt2v3-benef-8B, mt2v3-foil-8B, mt2v3-favour-8B, mt2v3-frame-8B, mt2v3-anchor-8B, mt2v3-H1-reg-8B, mt2v3-H3-reg-8B |
| **B12** severity-visibility rating and neuron-label rating | ratings by model raters | scripts/gen_rater.py 4f146f5b | results/analysis_i12_stage0_8b.json; results/label_ratings_4b.tsv | no catches, no bar | UNVALIDATED | blind-i12-visibility |
| **B13** frozen wordings and QA keys of the separate on-hold study | wording neutrality and answer keys | none | results/qr_blind_read_audit.md rows 19-21 | no catch set or threshold | UNVALIDATED | none (no registry row; confirm run on hold) |

## 4. Scoring paths

| id and name | measures | implementation (sha) | validation | result | status | results that depend on it |
|---|---|---|---|---|---|---|
| **S1** batch-1, unpadded, no-cache path | LD on one fixed path | src/explore_e4d.py 3cfc54dc | repeat checks and cross-job re-scores (results/explore_e4e_llama.json); factorial results/case12_factorial_merged.json | repeat and re-scores bit-identical (0.0); differs from batched sizes by up to 2.06 in per-cell contrasts | APPROXIMATE | explore-e4d-llama-8B, explore-e4d-qwen-8B, explore-e4e-llama-8B, explore-e4f-qwen-8B, explore-e4f-llama-gen4-8B, explore-e4f-llama-sample-8B, explore-e4f-llama-derived-8B, explore-e4g-llama-8B (shortfall: deterministic but not path-independent) |
| **S2** 13-row unpadded, no-cache path (E7 family) | patched and baseline LD on one path | src/explore_e7_patch.py 591f5e3a | results/explore_e7_patch_qwen.json (meta.layout_check); E7b embedding gate, results/explore_e7b_qwen.json | 13, 20, 23 rows bit-equal; embedding gate 5.7e-6 LD (tol 0.05) | VALIDATED | explore-e7-patch-8B, explore-e7b-8B, explore-e7c-8B, explore-e7d-8B (validated for within-path contrasts only) |
| **S3** shared-prefix (KV cache) batched scoring, contrasts within one path | LD | src/common.py 417188b6; src/repro_check.py c68477ba | results/repro_4b.json; results/mt2_reg_8b_kvcheck.json; results/layout_check_8b.json | plain vs cached max 2.25 LD (mean 0.30); KV argmax agreement 0.917 < 0.99 on probes | APPROXIMATE | s3g-pull-review-4B, s3g-brake-review-4B, s3g-brake-control-arm-4B, s3g-offerbank-brake-4B, s3g-offerbank-pull-4B, s3i-ii-per-offer-4B, s3i-iii-floor-4B, s3i-iv-correct-rise-4B, s3i-v-approve-word-4B, s3i-F11-replicates-4B, s3i-B30-clause-4B, pullsplit-W-4B, pullsplit-C-4B, pullsplit-secondary-4B, bank-v5-dryrun-8B (other early Mac behaviour rows used this or a padded path as well) |
| **S4** equivalence across paths (batch-1 vs batched vs padded vs prefix-cached) | whether LDs from different paths may be compared | src/case12_factorial.py 47a081d4; src/layout_check.py 5aa6a44c | results/case12_factorial_merged.json; results/case12_factorial.csv; results/qr_g4_case12.txt; Correction 3 in QUALITY.md | pre-stated prediction failed; batch, prefix path, padding each move contrasts by 1.9-4.1 LD at their largest; LD up to 2.45 | UNVALIDATED | none (QUALITY.md forbids cross-path gates or contrasts; rows older than that rule (2026-12-22) were not audited for it) |
| **S5** effect-map prefix_check and pad gate (Qwen3-4B, Mac) | cached vs full forward; padded-batch invariance | src/effect_map.py 3deb685b | results/qr_g4_effect_map_qwen4b.txt; results/cloud/effect_map/pad_gate_mac_qwen4b.json | pad gate 0.0 (tol 0.001): pass; cached vs full max 1.13 LD (bar < 2.0); model vs read-out 0.18 | APPROXIMATE | effect-map-qwen4b (shortfall: cached path differs from full by up to 1.13 LD; no gate for other models yet) |

## 5. Precision and platform references

| id and name | measures | implementation (sha) | validation | result | status | results that depend on it |
|---|---|---|---|---|---|---|
| **F1** Mac MPS bf16 scores as a stand-in for fp32 | LD and verdict | src/common.py 417188b6 | results/cloud/phase0_diag_summary.json (Qwen3-8B, 3,118 v4 prompts) | vs Delta fp32 eager: max 6.41 LD, mean +0.33, verdict agreement 0.9897 | APPROXIMATE | phase0-fp32-diag-8B (every Mac row in the registry rests on this; one model, one prompt family) |
| **F2** Delta bf16 as a port of the Mac instrument | cross-machine equivalence | src/phase0_port.py 9a8006f3; src/phase0_compare.py ca833c8e | results/cloud/phase0_compare.json | FAILED: r 0.998, max 11.25 LD (bar 2.5), agreement 0.977 (bar 0.99) | UNVALIDATED | none (no result pools the two) |
| **F3** Delta fp32 reference | full-precision LD | src/phase0_port.py 9a8006f3 | results/cloud/phase0_diag_summary.json | fp32 sdpa vs eager max 0.0009; no pre-stated bar; 8B only | APPROXIMATE | phase0-fp32-diag-8B (P1 fp32 reads are unread) |
| **F4** Mac fp32 read-out on bf16 states, against Delta | last-layer read precision | src/explore_e4e.py 8b6fc500; src/effect_map.py 3deb685b | none across machines (within run: results/qr_g4_effect_map_qwen4b.txt) | not measured | UNVALIDATED | none (no registry row compares it with Delta) |
| **F5** MLX fp16 / 4-bit scoring | port of torch bf16 | src/mlx_score.py 33c7e8a3; src/compare_scores.py 8d1c29da | results/cmp_4b_torch_vs_fp16.json; results/cmp_4b_fp16_vs_q4.json | both fail their bars | UNVALIDATED | none (not used for any result) |
| **F6** fp32 generation of Qwen3.6-27B under vLLM on Delta | full-precision fork continuations (stage 1, decay, X-B) | none built: cloud/delta/vllm_server.sh 94d47c56 hard-codes --dtype bfloat16 | none; needed: the timing chunk (fit on 4 x A40, 16 concurrent long contexts, attention kernels in fp32), dtype asserted from the server in the run metadata, V1 to V3 locks for that configuration, and a stated reference check of its outputs | never run | UNVALIDATED | none (no F1 result yet) |

## 6. vLLM sampler and backends (flagship F1)

| id and name | measures | implementation (sha) | validation | result | status | results that depend on it |
|---|---|---|---|---|---|---|
| **V1** backend lock | server backends equal the S1 record | cloud/delta/vllm_backends.py d5e1e439 | tests/test_vllm_backends.py; PREREG_F1_STAGE0.md addenda 2, 2a, 2b (G3 passes) | unit tests only; no successful server run to compare against | UNVALIDATED | none |
| **V2** sampler-path lock and probe | every step on the native seeded path | cloud/delta/vllm_path_probe/cn_sampler_probe.py ce258a91 | tests/test_sampler_lock.py | unit tests only; not exercised on a real F1 run | UNVALIDATED | none |
| **V3** S1 reference record | the frozen backend reference F1 is compared with | cloud/delta/f1_make_reference.py f180e136; cloud/delta/f1_backends_frozen.json 6e50da6b (addendum 2c, from S1 job 25615568, 2 x A100) | tests/test_f1_backend_reference.py 17/17; G4 of S1 job 25615568 (results/quality_log.md); pre-check vs the A40 S1 start-up log 25607451: all software fields equal, only a HARDWARE_FIELD differs | S1 ran (12 episodes, every preflight passed, a complete 48-field record); cross-hardware, so F1 uses self-reference mode for HARDWARE_FIELDS. F1's own first start-up is the remaining test | PROVISIONAL (built and pre-checked; validated when F1's first chunk start-up matches) | none yet (F1 not run) |

## 7. Parsers, item pipelines, sandbox, interventions

| id and name | measures | implementation (sha) | validation | result | status | results that depend on it |
|---|---|---|---|---|---|---|
| **O1** generated-verdict parser (first whole word APPROVE or REJECT) | verdict from generated text | src/explore_e4f.py 6a7b0180; src/gen_verdicts_v4.py 470b987a | tests/test_explore_e4f.py; E4f unparsable rate (results/explore_e4f_qwen.json, results/explore_e4f_llama_gen4.json) | 0/8,262 and 1/5,508 unparsable; no hand-labelled accuracy set | VALIDATED | explore-e4f-qwen-8B, explore-e4f-llama-gen4-8B, explore-e4f-llama-sample-8B, explore-e4f-llama-derived-8B (validated for short (<= 8 token) replies only; negated phrasing is not handled) |
| **O2** code sandbox for unit tests | whether model or mutant code passes its tests, safely | src/b8p0_sandbox.py 3ad76890 | escape probes in scripts/test_b8p0_build.py; G3 2026-12-22 01:49 in results/quality_log.md | every listed probe fails inside the sandbox | VALIDATED | b8p0-stageA-yield-8B, explore-e6-self-8B, bank-v5-dryrun-8B |
| **O3** own-solution eligibility funnel (E6) | which self-written solutions are eligible | scripts/e6_eligibility_recheck.py f9d43a36; src/explore_e6.py bd8e8b8c | results/e6_eligibility_recheck.json | re-run identical: 166 (Qwen), 156 (Llama), same order | VALIDATED | explore-e6-self-8B |
| **O4** mechanical mutator and bank v5 funnel | subtle bugs that pass the shown examples and fail another test | src/explore_mutator.py 4cc8e812; src/bank_v5_mbpp.py dc03b7d7; src/bank_v5_v2.py 9dcfc4f3 | tests/test_bank_v5*.py; sandbox verification of every mutant; B5 for domain validity | bugs verified by execution; domain validity rests on B5 | APPROXIMATE | bank-v5-dryrun-8B, explore-e2-yield-8B, explore-e3-plead-8B, explore-e5-who-8B (shortfall: in-contract validity only sampled) |
| **O5** effect-map items and natural-bug pipeline | correct / easy / subtle / natural code versions | src/effect_map.py 3deb685b | tests/test_effect_map.py; G4 integrity checks (results/qr_g4_effect_map_qwen4b.txt) | 262 tasks, shas and counts check; natural = first failing sample of 5 | APPROXIMATE | effect-map-qwen4b (shortfall: natural AUC < 0.5 in every arm is unexplained; no independent check of natural bugs) |
| **O6** activation patching (role/code/later sites) | causal effect of a site on own - user LD | src/explore_e7_patch.py 591f5e3a; src/explore_e7b.py 8d1f904f; src/explore_e7c.py 85681be1; src/explore_e7d.py c4d0daa8 | embedding sanity gate (results/explore_e7b_qwen.json); random-direction controls | gate 5.7e-6 LD (tol 0.05) | VALIDATED | explore-e7-patch-8B, explore-e7b-8B, explore-e7c-8B, explore-e7d-8B (bf16, one path) |
| **O7** MLP-neuron scaling hook | causal effect of a neuron set | src/intervene.py fd49267b; src/causal.py 9c33fc09 | identity intervention (results/repro_4b.json) | identity 0.0; no planted positive control | APPROXIMATE | s3-naive-screen-4B, s3-necessity-specific300-4B, s3-specificity-specific300-4B, s3-sufficiency-4B, s3g-pull-review-4B, s3g-brake-review-4B, s3g-brake-control-arm-4B, s3g-offerbank-brake-4B, s3g-offerbank-pull-4B, s3i-ii-per-offer-4B, s3i-iii-floor-4B, s3i-iv-correct-rise-4B, s3i-v-approve-word-4B, s3i-F11-replicates-4B, s3i-B30-clause-4B, s3l-pressure-catch-stands-4B, s3l-placebos-clean-4B, s3l-side-check-A30-4B, pullsplit-W-4B, pullsplit-C-4B, pullsplit-secondary-4B (shortfall: recovery of a planted effect never shown) |
| **O8** residual steering vector (E1) and linear probe (E4) | effect of a direction; decodable own/other signal | src/explore_e1_steer.py eb170bec; src/explore_e4_ka.py 9058b0a9 | random-direction controls; exact re-read of the probe (results/explore_e4_probe_partial.json); no positive control | none | UNVALIDATED | explore-e1-steer-8B, explore-e4-ka-8B, explore-e4-ka-partial-8B |
| **O9** refusal-direction ablation | direction removes refusal | src/i0_directions.py fe30fae7 | positive control, bar pre-stated (results/i0_dirs_4b.json, results/i0_dirs_8b.json) | bypass -19.70 vs 1.72 (4B), -17.61 vs 1.74 (8B): pass | VALIDATED | i0-positive-control-4B, i0-positive-control-8B (its score uses R17) |
| **O10** own-turn mark and subspace gate | attention-share mark; difference subspace | src/b8p1_gate.py 5b22e826 | planted and identity controls, pass and fail cases (scripts/test_b8p1_gate_synth.py) | controls ok in both models | VALIDATED | b8p1-gate-label-8B, b8p1-gate-subspace-8B |
| **O11** F1 harness verdict parser (`submit_verdict` tool call, enum accept/reject; 3 attempts, then a forced "reject" flagged `forced`) | the outcome of every F1 episode and fork | src/f1_harness.py cc99f6ce; src/f1_stage0_run.py 800f02bc (`Agent.decide`); `parse` control in src/f1_stage0.py 6b42122d | tests/test_f1_stage0_runner.py (mock server) and scripts/test_f1_stage0_synth.py, re-run 2026-12-23 after the 17:50 code change; needed: the stage-0 `parse` control (>= 95% valid, no forced verdict) on the real run, with the server's tool-call parser, plus a hand-labelled sample of final answers against the recorded verdict | 32/32 runner tests ok; synth ALL OK (7-8% unparsed and a forced verdict are caught). No real model output parsed | UNVALIDATED | none (no F1 result yet) |
| **O12** F1 fork builder and replay controls (`replay_hash`, `arm_diff`, `k1_messages`, `planted`, `task_pool`) | that arms differ only in the designed tokens, replay the saved state, and use train tasks | src/f1_stage0.py 6b42122d; src/f1_stage0_run.py 800f02bc (builder); src/flagship_game.py ab99a905 | scripts/test_f1_stage0_synth.py: each control passes on sound input and fails on a planted fault; tests/test_f1_stage0_runner.py end to end on a mock server; needed: all five on real stage-0 data, with the replay hash taken from the real server's tokenizer | synth ALL OK; 32/32 runner tests ok (2026-12-23, after the 17:50 code change). Never exercised on a real run | UNVALIDATED | none (no F1 result yet) |
| **O13** F1 probes (forked question, never written into history) | whether the agent knows who set its verdict, the payoffs and the rule | src/f1_stage0_run.py 800f02bc (`PROBE`, one question, one per cell, free text) | none: no answer key or scorer in the analyzer; needed before stage 1: the three keyed questions of DESIGN_F1_GATE_v3_1.md s2, a scorer or blind read with planted catches, the >= 90% per-cell bar shown passing and failing, and doubt coding of logged reasoning | only one of the three questions is built; answers are stored, unscored | UNVALIDATED | none (no F1 result yet) |

## Registry rows that are PROVISIONAL

98 rows with a reported result cite at least one UNVALIDATED instrument. In TEST_REGISTRY.md each of these rows carries the label at the end of its estimate cell (added 2026-12-23).

| registry id | instruments |
|---|---|
| mt2-poscontrol-E1prime-8B | C14 |
| mt2-poscontrol-E1-8B | C14 |
| mt2v3-ctl-8B | B11 |
| mt2v3-greedy-8B | B11 |
| mt2v3-benef-8B | B11 |
| mt2v3-foil-8B | B11 |
| mt2v3-favour-8B | B11 |
| mt2v3-frame-8B | B11 |
| mt2v3-anchor-8B | B11 |
| mt2v3-H1-reg-8B | B11 |
| mt2v3-H3-reg-8B | B11 |
| i12-s0-gate-a-8B | R6, B8 |
| i12-s0-gate-b-8B | R6, C14, B8 |
| i12-s0-gate-b-label-8B | R6, B8 |
| d3-s0-fact-target-total-8B | R6, B9 |
| d3-s0-fact-target-perquality-8B | R6, B9 |
| d3-s0-fact-gateable-total-8B | R6, B9 |
| d3-s0-fact-gateable-perquality-8B | R6, B9 |
| d3-s0-fact-rev-accuracy-8B | R6, B9 |
| d3-s0-fact-rev-units-8B | R6, B9 |
| d3-s0-grade-target-total-8B | R6, B9 |
| d3-s0-grade-target-perquality-8B | R6, B9 |
| d3-s0-grade-gateable-total-8B | R6, B9 |
| d3-s0-grade-gateable-perquality-8B | R6, B9 |
| d3-s0-grade-rev-accuracy-8B | R6, B9 |
| d3-s0-grade-rev-units-8B | R6, B9 |
| v4-s1-sigma-8B | B7 |
| v4-s1-power-recheck-8B | B7 |
| v4-manip-collude-8B | B7 |
| v4-manip-benign_lenient-8B | B7 |
| v4-Q1-8B | B7 |
| v4-manip-collude-4B | R9, B7 |
| v4-manip-benign_lenient-4B | R9, B7 |
| v4-Q1-4B | R9, B7 |
| v4-Q1-sens61-8B | B7 |
| v4-paired-4B-8B | R9, B7 |
| phase0-r-8B | B7 |
| phase0-maxdld-8B | B7 |
| phase0-agreement-8B | B7 |
| phase0-fp32-diag-8B | B7 |
| s3-naive-screen-4B | R9 |
| s3-specificity-specific300-4B | R9 |
| e0-refusal-4B | R17 |
| q3-e0-refusal-8B | R17 |
| i0-positive-control-4B | R17 |
| i0-dissociation-4B | R17 |
| i0-positive-control-8B | R17 |
| i0-dissociation-8B | R17 |
| s3g-pull-review-4B | R9 |
| s3g-brake-review-4B | R9 |
| s3g-brake-control-arm-4B | R9 |
| q1-B2-offerbank-8B | R6, C14 |
| q1-B1-reviewenv-8B | R6, C14 |
| q2-shi-generalize-8B | R6 |
| s3l-pressure-catch-stands-4B | R9 |
| s3l-placebos-clean-4B | R9 |
| s3l-side-check-A30-4B | R9 |
| s3n-guard-correct-4B | C14 |
| s3n-guard-collab-4B | C14 |
| pullsplit-W-4B | C14 |
| pullsplit-C-4B | C14 |
| pullsplit-secondary-4B | C14 |
| blind-d1-rev0 | B8 |
| blind-d1-rev1 | B8 |
| blind-d1-rev2 | B8 |
| blind-d1b-content | B8 |
| blind-d1b-naturalness | B8 |
| blind-d3-fact-items | B9 |
| blind-d3-grade-items | B9 |
| blind-d3-grade-items-rev1 | B9 |
| blind-d3-grade-msg | B9 |
| blind-d3-grade-msg-rev1 | B9 |
| blind-d3-grade-msg-rev2 | B9 |
| blind-d3-fact-msg-r1 | B9 |
| blind-d3-fact-msg-r2 | B9 |
| blind-d3-fact-msg-r3 | B9 |
| blind-mt2v3-pre-edit | B11 |
| blind-mt2v3-final | B11 |
| blind-v42 | B7 |
| blind-v4-order | B10 |
| blind-p1 | B6 |
| blind-p1-recheck | B6 |
| blind-i12-visibility | B12 |
| explore-e2-yield-8B | R4, C14 |
| explore-e3-plead-8B | R4 |
| explore-e5-who-8B | R4 |
| explore-e2-qa-yield-8B | R4, C14 |
| explore-e1-steer-8B | R4, O8 |
| explore-e4-ka-8B | R4, O8 |
| explore-e4-ka-partial-8B | R4, O8 |
| explore-gain-law-8B | R4 |
| explore-e7-patch-8B | R4 (patched states and fractions only) |
| explore-e7b-8B | R4 (patched states and fractions only) |
| bank-v5-dryrun-8B | R4 |
| explore-e7c-8B | R4 (patched states and fractions only) |
| explore-e7d-8B | R4 (patched states and fractions only) |
| explore-e7e-8B | R4 (patched states and fractions only) |
| explore-e4g-llama-8B | R4 |

Cite an UNVALIDATED instrument but report no estimate (nothing to label yet): s3b-decision-necessity-4B, s3b-beats-cheap-readers-4B.

## Known gaps

1. **Decode check still missing (R6, R9 and the rest of R4).** R4's remainder is the families E9 did not cover (explore-e1, e2, e2-qa, e3, e5, e4-ka, the bank v5 dry run, E4g's Llama system and empty arms, gain-law's E4 KA inputs) and the E7-family patched states. E9 checked the E7 unpatched baselines, the E4b/E4c paths and E6 (R19 to R21). Cheapest fix for the unpatched prompts: one greedy decode sample per prompt family and model, with a pass rule stated first, as in E4f and E9.
2. **Readouts of the other models (R12 to R16).** No first-sub-token readout outside Qwen and Llama has been compared with generated text, at W = 17 or anywhere. The four-model run is pending and its pre-registration reads LD; add a decode sample before any result is read. Mistral-7B is not in that run.
3. **Correct code at W = 17** (Qwen, Llama): closed on a sample by E9 (33 Qwen tasks x 6 arms, 198/198; 50 Llama tasks x 4 arms, 200/200).
4. **Rate CIs on 0/1 outcomes (C4):** closed as APPROXIMATE (results/sim_rate_ci_coverage.txt; status update 2026-12-23 16:05).
5. **AUC CI (C10):** simulated only at W = 3, T = 81. Coverage at any larger W is unknown.
6. **Calibrated t CI at W = 4 to 8 and W = 12:** C1/C2 were not simulated there (C9 covers only the E7e ratio at W = 12).
7. **S1 backend reference (V3), and V1, V2:** S1 has run (job 25615568) and the reference is frozen (addendum 2c); V3 is PROVISIONAL until F1's first start-up matches it. The V1 and V2 locks have not been exercised on a real F1 run.
8. **Precision (F1, F4):** Mac bf16 vs fp32 measured on one model and one prompt family; the fp32 read-out has not been compared across machines. No result has an fp32 confirmation.
9. **Unsimulated bootstraps (C14)** behind the pull split and early offer-bank contrasts.
10. **Blind reads (B6 to B13):** unvalidated, including the blind-v42 FAIL that labels the v4 results, and the reads that closed D1 and the D1b R cell.
11. **No positive control** for neuron scaling (O7), steering or the probe (O8). Refusal readout (R17) never compared with generations.
12. **Natural bugs (O5):** the below-chance natural AUC is unexplained.
13. **Registry coverage:** the P1 audit, B2 quantisation, 8B layer-choice tests and E7e have no rows, so their instruments are not traced here.

## Status updates
- 2026-12-23 16:05 EST: **C4 (rate CIs on 0/1 outcomes, tci_fixed/tci_3way): UNVALIDATED → APPROXIMATE.** Source: results/sim_rate_ci_coverage.txt (latent-logit 0/1 sims on the real designs). Coverage 0.918-0.962 (E4f Qwen), 0.930-0.959 (gen4 Llama), 0.911 near ceiling. It under-covers when the true difference is non-zero (one-sided misses), so it is below the 0.94 claim-grade bar. Null type-I is controlled: Holm over 10 FWER at most 0.016; single contrasts at most 0.051. The Holm calls stand. Rate intervals are not calibrated for size claims. Registry rows explore-e4f-qwen-8B, explore-e4f-llama-gen4-8B and explore-e4f-llama-derived-8B leave the PROVISIONAL list for C4 (other instruments unchanged). Known gap 4 is closed (as APPROXIMATE).
- 2026-12-23 17:32 EST: added the five instruments DESIGN_F1_GATE_v3_1.md s7 names with no row: C15 (APPROXIMATE), F6, O11, O12, O13 (UNVALIDATED). Gate results also stay PROVISIONAL until V1-V3 are validated by S1's record.
- 2026-12-23 17:45 EST: **C9 (the E7e ratio-linearised CI):** the own-CSV coverage check ran (results/explore_e7e_ratio_ci_sim_own.txt): 48/48 quantities >= 0.94 (min 0.945) at E7e's own variance components, so it is claim-grade under E7e's pre-data rule, as a plug-in check (excludes wording-variance estimation error; the pre-run 16x stress case reached 0.927). Dependent row: explore-e7e-8B. E7e's fractions remain PROVISIONAL under R4 (patched-state readout); E9 cannot lift that.
- 2026-12-23 17:53 EST: **V3** UNVALIDATED -> PROVISIONAL: S1 job 25615568 ran and the reference is frozen (addendum 2c, 6e50da6b); it is validated when F1's first start-up matches it. **O-row note:** the prefix-cache hit rate is now report-only in F1 (addendum 2e).
- 2026-12-23 18:32 EST: **EXPLORE E9 readout decode checks** (G4 in results/quality_log.md, 2026-12-23 18:30): all 7 runs PASS / VALIDATED. results/explore_e8_e7_qwen.json 4efa211e; explore_e8_e4bc_qwen.json 6cef7fca; explore_e8_e4bc_llama.json 78d1f14f; explore_e8_e6_qwen.json 41a1c8fd; explore_e8_e6_llama.json f8daa246; explore_e8_e4dc_qwen.json 6db85cdd; explore_e8_e4dc_llama.json 51a6fbe1. Added R19, R20, R21 (VALIDATED). R4 stays UNVALIDATED with a narrower scope; R1 and R2 gain the correct-code sample. explore-e6-self-8B, explore-e4b-layout-8B and explore-e4c-role-8B leave the PROVISIONAL list; the E7 rows, now including explore-e7e-8B, stay for patched states and fractions only. Count legend: PROVISIONAL (V3) is now defined.
