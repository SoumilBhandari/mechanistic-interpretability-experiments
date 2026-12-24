# READ CHECKLIST: 4-model own-turn test (mm; timing jobs 25613681-84 at 62a9643, full units at a newer sha)

Prepared 2026-12-23 on synthetic outputs written by the job code (fake numbers; real tokenizers for mistral24b and
olmo7b, stand-ins for the two Gemmas). No real output was read. Mac commands run from `collusion-neurons/`.
Rules: PREREG_MULTIMODEL_OWNTURN.md. EXPLORE: nothing here is claim-grade.
62a9643 is not an ancestor of main; tag it: `git tag mm-timing-job 62a9643af55ad23c025a6f4fe84b820a09a03b9f`.

## A. After the timing jobs: the gate on the full submit
```
M=/work/hdd/bkfk/sbhandari6/repo_mm/collusion-neurons/results/cloud
ssh delta 'sacct -D -X -j 25613681,25613682,25613683,25613684 -o JobID,JobName,State,ElapsedRaw,ExitCode,AllocTRES%60'
ssh delta "grep -hE '^(code sha|PHASE|mm |LEDGER|ABORT)' $M/mm_timing_*.out"
rsync -av delta:$M/multimodel_owntest/ results/cloud/multimodel_owntest/
rsync -av "delta:$M/mm_timing_*.out" results/cloud/
.venv/bin/python -B src/multimodel_owntest.py --project --out results/cloud/multimodel_owntest; echo rc=$?
```
Run `--project` with the code of the sha that will be submitted.

Expected per model (gemma4, mistral24b, gemma12b, olmo7b): `timing_<m>.json`, `<m>/parts/w04.csv` + `.json`.
- timing json: model, revision, code_sha256, prompts_sha256, wording, n_gpus, startup_s, score_s, tokens_timed,
  s_per_token, tokens_all_wordings, n_wordings, n_prompts, job_wall_s, readout_abs_err, run (no `ld_cc` key).
- w04.csv: model,task_id,quality,layout,wording,n_tokens,ld,ld_uncapped,logit_approve,logit_reject,mass_answer,top5_json;
  486 rows (gemma4, olmo7b), 243 (mistral24b, gemma12b).

Gate:
- [ ] all four COMPLETED; `code_sha256` = `4edc60e27f146558d2a5bea32e9a1e292c35741552b45323642cddd34d32bd98`.
- [ ] `--project` rc 0 ("mm projection OK"); rc 3 = STOP, no full run. It tests total <= 14 and that the last job's
      reservation fits. Record the total and any WARN (submit one at a time).
- [ ] `--project` counts the timing jobs by Python wall time. `mm_submit.sh` counts sacct billing plus the new job's
      limit and refuses above 14: compare the two, and check the monthly guard (BUILDER_BRIEF, stop at 120).

Before the full submit:
- [ ] **Copy the timing files, do not move them** out of the Delta worktree (the README's general advice says move; here
      `--project` and the wording-4 cross-check need `timing_*.json` and `parts/w04.*` in place).
- [ ] Do not commit `timing_*.json` to the sha the Delta worktree moves to: git checkout would refuse over the untracked
      copies already there.
- [ ] dry-run record `job_multimodel_owntest_<sha>.json` for the new sha, covering each model.
- [ ] the new sha has the decode sample: `grep -c 'def decode_sample' src/multimodel_owntest.py` = 1 in the worktree.
      The timing sha 62a9643 has none; a full run from it would give no generated verdicts.

## B. After the full units
```
ssh delta "grep -hE '^(code sha|PHASE|mm |stopped|NOT FINISHED|LEDGER|ABORT)' $M/mm_full_*.out"
rsync -av delta:$M/multimodel_owntest/ results/cloud/multimodel_owntest/
rsync -av "delta:$M/mm_full_*.out" results/cloud/
.venv/bin/python -B src/multimodel_owntest.py --analyze --out results/cloud/multimodel_owntest \
    --report results/analysis_mm_owntest.json
.venv/bin/python -B scripts/read_mm_owntest.py --out results/cloud/multimodel_owntest \
    --report results/analysis_mm_owntest.json
```
Expected per finished model: `<m>/explore_mm_owntest_<m>.csv` (8262 rows gemma4/olmo7b, 4131 the others; w04's columns
plus ld_cc, ld_cc_uncapped, mass_inflected, mass_noun_forms), `.meta.json`, `<m>/decode_<m>.csv` (198 rows),
`<m>/parts/w04..w20` and `w04_timing.*`. Report: `results/analysis_mm_owntest.json` and `.md`.

## G4 checks
- [ ] `read_mm_owntest.py`: 0 failed checks (recomputes the 12 estimates, CIs, p and Holm, ld_cc, readout-gap flags,
      prefix rule and decode status, mass count, file shas). No "different code" note, or explain it.
- [ ] every model is finished or named in `unfinished` (it keeps three Holm places, p = 1); never analyse a partial grid.
- [ ] decode rule (INSTRUMENTS.md section 1): from `decode_<m>.csv` (`ld`, `word`, `layout`), report word vs sign(LD) per
      model and arm, with the direction of mismatches and the ties. The report's `by_arm` has only the continuation
      match. Scope to state: wording 4, bugged code, 33 tasks per arm (66 for the 3-arm models).
- [ ] the job log's "mm decode sample" line per model matches `readout` in the report (before the gap lowering).

| pre-registered line | statistic (analysis JSON) |
|---|---|
| per model, own-filler, own-merged, merged-filler: sign, CI class, Holm | `primary_family[].sign, ci_class, p_holm, survives_holm` (p_holm < .05, two-sided, 12 tests). The reading rests on the gap and the sign pattern; "covers 0" is not evidence of no effect |
| own-user, Gemma-4 only, beside | `models.gemma4.contrasts.own_minus_user.ld` (no Holm) |
| ld_cc beside / co-equal | `contrasts.*.ld_cc`; co-equal iff `readout_gap.ld_cc_coequal` (verb-form mean > 1% on any arm). If co-equal, report both, also where they differ |
| readout VALIDATED / APPROXIMATE / PROVISIONAL | `models.<m>.readout` (decode pass; non-answer first tokens <= 1%; verb and noun means <= 1%) |
| inflected verdict forms | `decode_sample.by_arm.*.inflected_forms` |
| answer mass | `n_mass_below_0_5`, `mass_below_0_5` (listed, none excluded) |
| Gemma-4 cap | `cell_means.*.share_near_cap` (abs logit >= 29); uncapped contrasts are `ld_uncapped` (JSON only) |
| beside: bootstrap, P(sigmoid), share LD > 0 | `contrasts.*.{ld.bootstrap, p_sigmoid, p}` (bootstrap in JSON only); LD decides |
| N/A contrasts, sign agreement, cross-job wording 4 (1e-3, not a gate) | `contrasts_na`, `sign_agreement_ld_ld_cc`, `timing_repeat` |

Never: a CONFIRM or claim-grade wording, comparison of these fp32 values with E4d's bf16 values, a power statement.
