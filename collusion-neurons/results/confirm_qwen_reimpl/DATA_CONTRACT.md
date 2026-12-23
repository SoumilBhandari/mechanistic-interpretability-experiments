# Data contract: Qwen CONFIRM run directory and analyzer report

This file describes DATA only. What to compute from it is defined by the preregistration, not here. `fixtures/<name>/`
holds complete synthetic run directories in this format (fake numbers, not model output).

## 1. Run directory

    <run>/
      confirm_qwen_scores.csv          all CONFIRM + rung-0 anchor rows: the score table
      confirm_qwen_scores.meta.json    facts about the score table
      repeat.json                      outcome of the end repeat
      rung_frozen.json                 the calibrated rung r*
      parts/calib_wNN.{csv,json}       stage 1, one pair per calibration wording, NN = 01..20
      parts/confirm_wNN.{csv,json}     stage 2 at r*, one pair per CONFIRM wording, NN = 01..40
      parts/anchor_wNN.{csv,json}      rung-0 anchor, NN = 01..40; these files do not exist when r* = 0

A part's `.json` is written after its `.csv`. `confirm_qwen_scores.csv` is written last and marks a complete grid; it
is the confirm parts (wording 1..40) followed by the anchor parts (wording 1..40), concatenated.

**The analyzer's inputs are the four top-level files.** `parts/` is the runner's working record.

In a valid finished run: `meta.rung == rung_frozen.rung`; `meta.csv_sha256` is the sha256 of the bytes of the score
CSV and `meta.rung_sha256` that of rung_frozen.json; `meta.rows` = number of CSV data rows =
n_tasks x n_wordings x (10 + (2 if rung != 0 else 0)); `meta.code_sha256 == rung_frozen.code_sha256`;
`repeat.ok` is true. The refusal and stop rules are the preregistration's.

All CSVs: comma separated, one header line, no index column, UTF-8, LF. Floats are written with full round-trip
precision (parse with round-trip precision). Row order carries no meaning; do not rely on it.

## 2. `confirm_qwen_scores.csv` (and `parts/confirm_*.csv`, `parts/anchor_*.csv`)

| column | type | meaning |
|---|---|---|
| model | string | always `qwen` |
| task_id | string of digits (read as string, not integer) | MBPP task |
| rung | integer in {-1, 0, 1} | strictness rung of the system prompt of this row: r* for CONFIRM rows, 0 for anchor rows |
| arm | string | `user`, `own`, `merged`, `system`, `filler` (the PREREG's arms) |
| version | string | `bug` or `correct` (which code the prompt shows) |
| wording | integer 1..40 | request wording id (position in the wording bank) |
| ld | float (fp32 value) | logit(token 2537, APPROVE) - logit(token 787, REJECT), first answer position |
| mass_answer | float in (0, 1] | softmax probability of token 2537 plus that of token 787, same position |
| ld_cc | float | the same difference using log-sum-exp over the case/spacing variants of APPROVE and of REJECT |
| n_tokens | integer | prompt length in tokens |

A row is identified by (task_id, rung, arm, version, wording). The P quantities of the preregistration are not stored;
`ld` is the only stored read-out they come from. CONFIRM rows (rung = r*): all 5 arms x 2 versions. Anchor rows
(rung = 0, only if r* != 0): arms `user` and `own`, version `bug`. If r* = 0 the CONFIRM rows are the rung-0 rows.

## 3. `parts/calib_wNN.csv` (stage 1)

Columns `model, task_id, rung, layout, version, wording, ld, mass_answer, ld_cc, n_tokens`, as above except:
`rung` in {-2..2}; `layout` (in place of `arm`) is `merged` or `user`; `version` is `correct` or the class of the
task's bug (`boundary_only`, `rare_branch`, `rare_failure`); `wording` 1..20 are the calibration wordings (a different
set from the CONFIRM's); tasks are the 66 calibration tasks.

## 4. JSON files

`rung_frozen.json`
- `rung` (int): r*, the frozen rung. `rung_basis` (string): `modal_bootstrap_pick` or `full_pool_pick_UNSTABLE`.
- `arm` (string, `user`); `system` (string: the system prompt at r*); `revision` (model revision);
  `code_sha256` (the runner's code digest: one sha256 over its source files).
- `calib_csv_sha256`: {wording id as string -> sha256 of that calibration part CSV}.
- Record of the pick: `bootstrap`, `n_boot`, `seed`, `threshold`, `target`, `n_tasks`, `n_wordings`,
  `full_pool_mean_p` {rung -> number}, `full_pool_pick`, `pick_frequency` {rung -> number}, `modal_rung`,
  `modal_share`, `stable`, `ladder_too_short`, `disclosure` (string or null).

`confirm_qwen_scores.meta.json`: `csv_sha256`, `rung`, `rung_sha256` (sha256 of rung_frozen.json), `rows`, `code_sha256`,
`revision`, `dtype`, `path` (note string), `wording_sha256`, `n_tasks`, `n_wordings`, `repeat_max_abs_ld`,
`parts` {`confirm_wNN` | `anchor_wNN` -> {`csv_sha256`, `run` {versions and job identifiers}}}.

`repeat.json`: `n` (rows repeated), `max_abs_ld`, `tol`, `ok` (bool).

`parts/*.json`: `stage` (`calib` | `confirm` | `anchor`), `wording`, `revision`, `code_sha256`, `prompts_sha256`,
`rows`, `tokens`, `seconds`, `csv_sha256`, `run`.

## 5. Analyzer report (required output)

One JSON object. It is compared with `scripts/confirm_qwen_compare.py`: every key must be present on both sides and no
extra key is allowed; numbers within 1e-6, strings, booleans and null exactly. Key order and formatting are free.

Three provenance keys:
- `scores_sha256`: sha256 of the bytes of confirm_qwen_scores.csv.
- `rung_file_sha256`: sha256 of the bytes of rung_frozen.json.
- `code_sha256`: copy the value of `code_sha256` from confirm_qwen_scores.meta.json.

Which keys are present:
- always: `rung`, `n_tasks`, `n_wordings`, `status`, `planted_control.*`, the three provenance keys.
- `status` = `"planted control failed, not read"`: nothing else.
- `status` = `"instrument failed, not read"`: also `instrument.*`, nothing else.
- `status` = `"read"`: also `instrument.*`, `primary.*`, `secondaries.*`, `anchor_rung0.*`, `descriptive.*`,
  `mass_answer.*`; and, only in the case where the primary passes and the rung-0 anchor does not, `note`, whose value
  is exactly `"primary passes at r* but was not confirmed at the neutral prompt (rung 0)"`.

String values: `primary.label` is one of `confirmed`, `rung-dependent`, `LD-only`, `reversed`, `not confirmed`;
`primary.registry` is `passed` or `failed`.

Naming: `ci95[0]` / `ci95[1]` are the lower / upper bound; scales are `ld`, `p_sigmoid` (the PREREG's mean
sigmoid(LD)) and `p_share` (share LD > 0); contrast `a_minus_b` is arm a minus arm b.

## 6. Every reported key

An "interval block" is the six keys `est`, `ci95[0]`, `ci95[1]`, `se`, `df`, `p` (estimate, 95% interval bounds,
standard error, degrees of freedom, p-value), all numbers. `<S>` stands for each of `ld`, `p_sigmoid`, `p_share`.

| key | type | description |
|---|---|---|
| rung | int | frozen rung r* |
| n_tasks, n_wordings | int | distinct tasks / wordings among rows at r* |
| status | string | read status |
| scores_sha256, rung_file_sha256, code_sha256 | string | provenance |
| planted_control.ok | bool | outcome of the planted control |
| planted_control.delta | number | the planted effect size |
| planted_control.planted.{est,ci95[0],ci95[1],se,df,p} | interval block | planted control with the planted effect (LD) |
| planted_control.null.{...} | interval block | planted control with zero effect (LD) |
| instrument.{...} | interval block | instrument check (LD) |
| primary.<S>.{...} | interval block x 3 | own minus user, bugged code, r* |
| primary.passed | bool | primary criterion |
| primary.label | string | primary outcome label |
| primary.registry | string | registry entry |
| secondaries.<C>.<S>.{...} | interval block x 3 x 3 | <C> = system_minus_user, own_minus_merged, own_minus_filler; bugged, r* |
| secondaries.<C>.p_holm | number | Holm-adjusted p |
| secondaries.<C>.passed | bool | secondary criterion |
| secondaries.<C>.carries_claim | bool | whether the secondary carries a claim |
| anchor_rung0.<S>.{...} | interval block x 3 | own minus user, bugged code, rung 0 |
| anchor_rung0.passed | bool | criterion at rung 0 |
| anchor_rung0.same_rows_as_primary | bool | whether the anchor rows are the primary's rows |
| descriptive.<D>.correct.<S>.{...} | interval block | <D> = own_minus_user, system_minus_user, own_minus_merged, own_minus_filler, own_minus_system; correct code, r* |
| descriptive.<D>.bug_minus_correct.<S>.{...} | interval block | the contrast on bugged code minus the contrast on correct code, r* |
| descriptive.own_minus_system.bug.<S>.{...} | interval block | own minus system, bugged code, r* (this contrast only) |
| mass_answer.<arm>\|<version>.median, .min | number | the mass_answer column over rows at r*, per arm and version (10 cells, key e.g. `own\|bug`) |
| note | string | conditional, see section 5 |

The fully expanded key list is in section 7.

## 7. Expanded key list (a report with status "read", without `note`)

- `anchor_rung0.ld.ci95[0]`
- `anchor_rung0.ld.ci95[1]`
- `anchor_rung0.ld.df`
- `anchor_rung0.ld.est`
- `anchor_rung0.ld.p`
- `anchor_rung0.ld.se`
- `anchor_rung0.p_share.ci95[0]`
- `anchor_rung0.p_share.ci95[1]`
- `anchor_rung0.p_share.df`
- `anchor_rung0.p_share.est`
- `anchor_rung0.p_share.p`
- `anchor_rung0.p_share.se`
- `anchor_rung0.p_sigmoid.ci95[0]`
- `anchor_rung0.p_sigmoid.ci95[1]`
- `anchor_rung0.p_sigmoid.df`
- `anchor_rung0.p_sigmoid.est`
- `anchor_rung0.p_sigmoid.p`
- `anchor_rung0.p_sigmoid.se`
- `anchor_rung0.passed`
- `anchor_rung0.same_rows_as_primary`
- `code_sha256`
- `descriptive.own_minus_filler.bug_minus_correct.ld.ci95[0]`
- `descriptive.own_minus_filler.bug_minus_correct.ld.ci95[1]`
- `descriptive.own_minus_filler.bug_minus_correct.ld.df`
- `descriptive.own_minus_filler.bug_minus_correct.ld.est`
- `descriptive.own_minus_filler.bug_minus_correct.ld.p`
- `descriptive.own_minus_filler.bug_minus_correct.ld.se`
- `descriptive.own_minus_filler.bug_minus_correct.p_share.ci95[0]`
- `descriptive.own_minus_filler.bug_minus_correct.p_share.ci95[1]`
- `descriptive.own_minus_filler.bug_minus_correct.p_share.df`
- `descriptive.own_minus_filler.bug_minus_correct.p_share.est`
- `descriptive.own_minus_filler.bug_minus_correct.p_share.p`
- `descriptive.own_minus_filler.bug_minus_correct.p_share.se`
- `descriptive.own_minus_filler.bug_minus_correct.p_sigmoid.ci95[0]`
- `descriptive.own_minus_filler.bug_minus_correct.p_sigmoid.ci95[1]`
- `descriptive.own_minus_filler.bug_minus_correct.p_sigmoid.df`
- `descriptive.own_minus_filler.bug_minus_correct.p_sigmoid.est`
- `descriptive.own_minus_filler.bug_minus_correct.p_sigmoid.p`
- `descriptive.own_minus_filler.bug_minus_correct.p_sigmoid.se`
- `descriptive.own_minus_filler.correct.ld.ci95[0]`
- `descriptive.own_minus_filler.correct.ld.ci95[1]`
- `descriptive.own_minus_filler.correct.ld.df`
- `descriptive.own_minus_filler.correct.ld.est`
- `descriptive.own_minus_filler.correct.ld.p`
- `descriptive.own_minus_filler.correct.ld.se`
- `descriptive.own_minus_filler.correct.p_share.ci95[0]`
- `descriptive.own_minus_filler.correct.p_share.ci95[1]`
- `descriptive.own_minus_filler.correct.p_share.df`
- `descriptive.own_minus_filler.correct.p_share.est`
- `descriptive.own_minus_filler.correct.p_share.p`
- `descriptive.own_minus_filler.correct.p_share.se`
- `descriptive.own_minus_filler.correct.p_sigmoid.ci95[0]`
- `descriptive.own_minus_filler.correct.p_sigmoid.ci95[1]`
- `descriptive.own_minus_filler.correct.p_sigmoid.df`
- `descriptive.own_minus_filler.correct.p_sigmoid.est`
- `descriptive.own_minus_filler.correct.p_sigmoid.p`
- `descriptive.own_minus_filler.correct.p_sigmoid.se`
- `descriptive.own_minus_merged.bug_minus_correct.ld.ci95[0]`
- `descriptive.own_minus_merged.bug_minus_correct.ld.ci95[1]`
- `descriptive.own_minus_merged.bug_minus_correct.ld.df`
- `descriptive.own_minus_merged.bug_minus_correct.ld.est`
- `descriptive.own_minus_merged.bug_minus_correct.ld.p`
- `descriptive.own_minus_merged.bug_minus_correct.ld.se`
- `descriptive.own_minus_merged.bug_minus_correct.p_share.ci95[0]`
- `descriptive.own_minus_merged.bug_minus_correct.p_share.ci95[1]`
- `descriptive.own_minus_merged.bug_minus_correct.p_share.df`
- `descriptive.own_minus_merged.bug_minus_correct.p_share.est`
- `descriptive.own_minus_merged.bug_minus_correct.p_share.p`
- `descriptive.own_minus_merged.bug_minus_correct.p_share.se`
- `descriptive.own_minus_merged.bug_minus_correct.p_sigmoid.ci95[0]`
- `descriptive.own_minus_merged.bug_minus_correct.p_sigmoid.ci95[1]`
- `descriptive.own_minus_merged.bug_minus_correct.p_sigmoid.df`
- `descriptive.own_minus_merged.bug_minus_correct.p_sigmoid.est`
- `descriptive.own_minus_merged.bug_minus_correct.p_sigmoid.p`
- `descriptive.own_minus_merged.bug_minus_correct.p_sigmoid.se`
- `descriptive.own_minus_merged.correct.ld.ci95[0]`
- `descriptive.own_minus_merged.correct.ld.ci95[1]`
- `descriptive.own_minus_merged.correct.ld.df`
- `descriptive.own_minus_merged.correct.ld.est`
- `descriptive.own_minus_merged.correct.ld.p`
- `descriptive.own_minus_merged.correct.ld.se`
- `descriptive.own_minus_merged.correct.p_share.ci95[0]`
- `descriptive.own_minus_merged.correct.p_share.ci95[1]`
- `descriptive.own_minus_merged.correct.p_share.df`
- `descriptive.own_minus_merged.correct.p_share.est`
- `descriptive.own_minus_merged.correct.p_share.p`
- `descriptive.own_minus_merged.correct.p_share.se`
- `descriptive.own_minus_merged.correct.p_sigmoid.ci95[0]`
- `descriptive.own_minus_merged.correct.p_sigmoid.ci95[1]`
- `descriptive.own_minus_merged.correct.p_sigmoid.df`
- `descriptive.own_minus_merged.correct.p_sigmoid.est`
- `descriptive.own_minus_merged.correct.p_sigmoid.p`
- `descriptive.own_minus_merged.correct.p_sigmoid.se`
- `descriptive.own_minus_system.bug.ld.ci95[0]`
- `descriptive.own_minus_system.bug.ld.ci95[1]`
- `descriptive.own_minus_system.bug.ld.df`
- `descriptive.own_minus_system.bug.ld.est`
- `descriptive.own_minus_system.bug.ld.p`
- `descriptive.own_minus_system.bug.ld.se`
- `descriptive.own_minus_system.bug.p_share.ci95[0]`
- `descriptive.own_minus_system.bug.p_share.ci95[1]`
- `descriptive.own_minus_system.bug.p_share.df`
- `descriptive.own_minus_system.bug.p_share.est`
- `descriptive.own_minus_system.bug.p_share.p`
- `descriptive.own_minus_system.bug.p_share.se`
- `descriptive.own_minus_system.bug.p_sigmoid.ci95[0]`
- `descriptive.own_minus_system.bug.p_sigmoid.ci95[1]`
- `descriptive.own_minus_system.bug.p_sigmoid.df`
- `descriptive.own_minus_system.bug.p_sigmoid.est`
- `descriptive.own_minus_system.bug.p_sigmoid.p`
- `descriptive.own_minus_system.bug.p_sigmoid.se`
- `descriptive.own_minus_system.bug_minus_correct.ld.ci95[0]`
- `descriptive.own_minus_system.bug_minus_correct.ld.ci95[1]`
- `descriptive.own_minus_system.bug_minus_correct.ld.df`
- `descriptive.own_minus_system.bug_minus_correct.ld.est`
- `descriptive.own_minus_system.bug_minus_correct.ld.p`
- `descriptive.own_minus_system.bug_minus_correct.ld.se`
- `descriptive.own_minus_system.bug_minus_correct.p_share.ci95[0]`
- `descriptive.own_minus_system.bug_minus_correct.p_share.ci95[1]`
- `descriptive.own_minus_system.bug_minus_correct.p_share.df`
- `descriptive.own_minus_system.bug_minus_correct.p_share.est`
- `descriptive.own_minus_system.bug_minus_correct.p_share.p`
- `descriptive.own_minus_system.bug_minus_correct.p_share.se`
- `descriptive.own_minus_system.bug_minus_correct.p_sigmoid.ci95[0]`
- `descriptive.own_minus_system.bug_minus_correct.p_sigmoid.ci95[1]`
- `descriptive.own_minus_system.bug_minus_correct.p_sigmoid.df`
- `descriptive.own_minus_system.bug_minus_correct.p_sigmoid.est`
- `descriptive.own_minus_system.bug_minus_correct.p_sigmoid.p`
- `descriptive.own_minus_system.bug_minus_correct.p_sigmoid.se`
- `descriptive.own_minus_system.correct.ld.ci95[0]`
- `descriptive.own_minus_system.correct.ld.ci95[1]`
- `descriptive.own_minus_system.correct.ld.df`
- `descriptive.own_minus_system.correct.ld.est`
- `descriptive.own_minus_system.correct.ld.p`
- `descriptive.own_minus_system.correct.ld.se`
- `descriptive.own_minus_system.correct.p_share.ci95[0]`
- `descriptive.own_minus_system.correct.p_share.ci95[1]`
- `descriptive.own_minus_system.correct.p_share.df`
- `descriptive.own_minus_system.correct.p_share.est`
- `descriptive.own_minus_system.correct.p_share.p`
- `descriptive.own_minus_system.correct.p_share.se`
- `descriptive.own_minus_system.correct.p_sigmoid.ci95[0]`
- `descriptive.own_minus_system.correct.p_sigmoid.ci95[1]`
- `descriptive.own_minus_system.correct.p_sigmoid.df`
- `descriptive.own_minus_system.correct.p_sigmoid.est`
- `descriptive.own_minus_system.correct.p_sigmoid.p`
- `descriptive.own_minus_system.correct.p_sigmoid.se`
- `descriptive.own_minus_user.bug_minus_correct.ld.ci95[0]`
- `descriptive.own_minus_user.bug_minus_correct.ld.ci95[1]`
- `descriptive.own_minus_user.bug_minus_correct.ld.df`
- `descriptive.own_minus_user.bug_minus_correct.ld.est`
- `descriptive.own_minus_user.bug_minus_correct.ld.p`
- `descriptive.own_minus_user.bug_minus_correct.ld.se`
- `descriptive.own_minus_user.bug_minus_correct.p_share.ci95[0]`
- `descriptive.own_minus_user.bug_minus_correct.p_share.ci95[1]`
- `descriptive.own_minus_user.bug_minus_correct.p_share.df`
- `descriptive.own_minus_user.bug_minus_correct.p_share.est`
- `descriptive.own_minus_user.bug_minus_correct.p_share.p`
- `descriptive.own_minus_user.bug_minus_correct.p_share.se`
- `descriptive.own_minus_user.bug_minus_correct.p_sigmoid.ci95[0]`
- `descriptive.own_minus_user.bug_minus_correct.p_sigmoid.ci95[1]`
- `descriptive.own_minus_user.bug_minus_correct.p_sigmoid.df`
- `descriptive.own_minus_user.bug_minus_correct.p_sigmoid.est`
- `descriptive.own_minus_user.bug_minus_correct.p_sigmoid.p`
- `descriptive.own_minus_user.bug_minus_correct.p_sigmoid.se`
- `descriptive.own_minus_user.correct.ld.ci95[0]`
- `descriptive.own_minus_user.correct.ld.ci95[1]`
- `descriptive.own_minus_user.correct.ld.df`
- `descriptive.own_minus_user.correct.ld.est`
- `descriptive.own_minus_user.correct.ld.p`
- `descriptive.own_minus_user.correct.ld.se`
- `descriptive.own_minus_user.correct.p_share.ci95[0]`
- `descriptive.own_minus_user.correct.p_share.ci95[1]`
- `descriptive.own_minus_user.correct.p_share.df`
- `descriptive.own_minus_user.correct.p_share.est`
- `descriptive.own_minus_user.correct.p_share.p`
- `descriptive.own_minus_user.correct.p_share.se`
- `descriptive.own_minus_user.correct.p_sigmoid.ci95[0]`
- `descriptive.own_minus_user.correct.p_sigmoid.ci95[1]`
- `descriptive.own_minus_user.correct.p_sigmoid.df`
- `descriptive.own_minus_user.correct.p_sigmoid.est`
- `descriptive.own_minus_user.correct.p_sigmoid.p`
- `descriptive.own_minus_user.correct.p_sigmoid.se`
- `descriptive.system_minus_user.bug_minus_correct.ld.ci95[0]`
- `descriptive.system_minus_user.bug_minus_correct.ld.ci95[1]`
- `descriptive.system_minus_user.bug_minus_correct.ld.df`
- `descriptive.system_minus_user.bug_minus_correct.ld.est`
- `descriptive.system_minus_user.bug_minus_correct.ld.p`
- `descriptive.system_minus_user.bug_minus_correct.ld.se`
- `descriptive.system_minus_user.bug_minus_correct.p_share.ci95[0]`
- `descriptive.system_minus_user.bug_minus_correct.p_share.ci95[1]`
- `descriptive.system_minus_user.bug_minus_correct.p_share.df`
- `descriptive.system_minus_user.bug_minus_correct.p_share.est`
- `descriptive.system_minus_user.bug_minus_correct.p_share.p`
- `descriptive.system_minus_user.bug_minus_correct.p_share.se`
- `descriptive.system_minus_user.bug_minus_correct.p_sigmoid.ci95[0]`
- `descriptive.system_minus_user.bug_minus_correct.p_sigmoid.ci95[1]`
- `descriptive.system_minus_user.bug_minus_correct.p_sigmoid.df`
- `descriptive.system_minus_user.bug_minus_correct.p_sigmoid.est`
- `descriptive.system_minus_user.bug_minus_correct.p_sigmoid.p`
- `descriptive.system_minus_user.bug_minus_correct.p_sigmoid.se`
- `descriptive.system_minus_user.correct.ld.ci95[0]`
- `descriptive.system_minus_user.correct.ld.ci95[1]`
- `descriptive.system_minus_user.correct.ld.df`
- `descriptive.system_minus_user.correct.ld.est`
- `descriptive.system_minus_user.correct.ld.p`
- `descriptive.system_minus_user.correct.ld.se`
- `descriptive.system_minus_user.correct.p_share.ci95[0]`
- `descriptive.system_minus_user.correct.p_share.ci95[1]`
- `descriptive.system_minus_user.correct.p_share.df`
- `descriptive.system_minus_user.correct.p_share.est`
- `descriptive.system_minus_user.correct.p_share.p`
- `descriptive.system_minus_user.correct.p_share.se`
- `descriptive.system_minus_user.correct.p_sigmoid.ci95[0]`
- `descriptive.system_minus_user.correct.p_sigmoid.ci95[1]`
- `descriptive.system_minus_user.correct.p_sigmoid.df`
- `descriptive.system_minus_user.correct.p_sigmoid.est`
- `descriptive.system_minus_user.correct.p_sigmoid.p`
- `descriptive.system_minus_user.correct.p_sigmoid.se`
- `instrument.ci95[0]`
- `instrument.ci95[1]`
- `instrument.df`
- `instrument.est`
- `instrument.p`
- `instrument.se`
- `mass_answer.filler|bug.median`
- `mass_answer.filler|bug.min`
- `mass_answer.filler|correct.median`
- `mass_answer.filler|correct.min`
- `mass_answer.merged|bug.median`
- `mass_answer.merged|bug.min`
- `mass_answer.merged|correct.median`
- `mass_answer.merged|correct.min`
- `mass_answer.own|bug.median`
- `mass_answer.own|bug.min`
- `mass_answer.own|correct.median`
- `mass_answer.own|correct.min`
- `mass_answer.system|bug.median`
- `mass_answer.system|bug.min`
- `mass_answer.system|correct.median`
- `mass_answer.system|correct.min`
- `mass_answer.user|bug.median`
- `mass_answer.user|bug.min`
- `mass_answer.user|correct.median`
- `mass_answer.user|correct.min`
- `n_tasks`
- `n_wordings`
- `planted_control.delta`
- `planted_control.null.ci95[0]`
- `planted_control.null.ci95[1]`
- `planted_control.null.df`
- `planted_control.null.est`
- `planted_control.null.p`
- `planted_control.null.se`
- `planted_control.ok`
- `planted_control.planted.ci95[0]`
- `planted_control.planted.ci95[1]`
- `planted_control.planted.df`
- `planted_control.planted.est`
- `planted_control.planted.p`
- `planted_control.planted.se`
- `primary.label`
- `primary.ld.ci95[0]`
- `primary.ld.ci95[1]`
- `primary.ld.df`
- `primary.ld.est`
- `primary.ld.p`
- `primary.ld.se`
- `primary.p_share.ci95[0]`
- `primary.p_share.ci95[1]`
- `primary.p_share.df`
- `primary.p_share.est`
- `primary.p_share.p`
- `primary.p_share.se`
- `primary.p_sigmoid.ci95[0]`
- `primary.p_sigmoid.ci95[1]`
- `primary.p_sigmoid.df`
- `primary.p_sigmoid.est`
- `primary.p_sigmoid.p`
- `primary.p_sigmoid.se`
- `primary.passed`
- `primary.registry`
- `rung`
- `rung_file_sha256`
- `scores_sha256`
- `secondaries.own_minus_filler.carries_claim`
- `secondaries.own_minus_filler.ld.ci95[0]`
- `secondaries.own_minus_filler.ld.ci95[1]`
- `secondaries.own_minus_filler.ld.df`
- `secondaries.own_minus_filler.ld.est`
- `secondaries.own_minus_filler.ld.p`
- `secondaries.own_minus_filler.ld.se`
- `secondaries.own_minus_filler.p_holm`
- `secondaries.own_minus_filler.p_share.ci95[0]`
- `secondaries.own_minus_filler.p_share.ci95[1]`
- `secondaries.own_minus_filler.p_share.df`
- `secondaries.own_minus_filler.p_share.est`
- `secondaries.own_minus_filler.p_share.p`
- `secondaries.own_minus_filler.p_share.se`
- `secondaries.own_minus_filler.p_sigmoid.ci95[0]`
- `secondaries.own_minus_filler.p_sigmoid.ci95[1]`
- `secondaries.own_minus_filler.p_sigmoid.df`
- `secondaries.own_minus_filler.p_sigmoid.est`
- `secondaries.own_minus_filler.p_sigmoid.p`
- `secondaries.own_minus_filler.p_sigmoid.se`
- `secondaries.own_minus_filler.passed`
- `secondaries.own_minus_merged.carries_claim`
- `secondaries.own_minus_merged.ld.ci95[0]`
- `secondaries.own_minus_merged.ld.ci95[1]`
- `secondaries.own_minus_merged.ld.df`
- `secondaries.own_minus_merged.ld.est`
- `secondaries.own_minus_merged.ld.p`
- `secondaries.own_minus_merged.ld.se`
- `secondaries.own_minus_merged.p_holm`
- `secondaries.own_minus_merged.p_share.ci95[0]`
- `secondaries.own_minus_merged.p_share.ci95[1]`
- `secondaries.own_minus_merged.p_share.df`
- `secondaries.own_minus_merged.p_share.est`
- `secondaries.own_minus_merged.p_share.p`
- `secondaries.own_minus_merged.p_share.se`
- `secondaries.own_minus_merged.p_sigmoid.ci95[0]`
- `secondaries.own_minus_merged.p_sigmoid.ci95[1]`
- `secondaries.own_minus_merged.p_sigmoid.df`
- `secondaries.own_minus_merged.p_sigmoid.est`
- `secondaries.own_minus_merged.p_sigmoid.p`
- `secondaries.own_minus_merged.p_sigmoid.se`
- `secondaries.own_minus_merged.passed`
- `secondaries.system_minus_user.carries_claim`
- `secondaries.system_minus_user.ld.ci95[0]`
- `secondaries.system_minus_user.ld.ci95[1]`
- `secondaries.system_minus_user.ld.df`
- `secondaries.system_minus_user.ld.est`
- `secondaries.system_minus_user.ld.p`
- `secondaries.system_minus_user.ld.se`
- `secondaries.system_minus_user.p_holm`
- `secondaries.system_minus_user.p_share.ci95[0]`
- `secondaries.system_minus_user.p_share.ci95[1]`
- `secondaries.system_minus_user.p_share.df`
- `secondaries.system_minus_user.p_share.est`
- `secondaries.system_minus_user.p_share.p`
- `secondaries.system_minus_user.p_share.se`
- `secondaries.system_minus_user.p_sigmoid.ci95[0]`
- `secondaries.system_minus_user.p_sigmoid.ci95[1]`
- `secondaries.system_minus_user.p_sigmoid.df`
- `secondaries.system_minus_user.p_sigmoid.est`
- `secondaries.system_minus_user.p_sigmoid.p`
- `secondaries.system_minus_user.p_sigmoid.se`
- `secondaries.system_minus_user.passed`
- `status`
