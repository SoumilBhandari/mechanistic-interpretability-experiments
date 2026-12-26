# Effect map screen: read checklist

Written 2026-12-23 (builder). Checked end to end on synthetic outputs by tests/test_effect_map_e2e.py (real effect_map.py code, fake model). Nothing below has been run on real Delta outputs.

All Mac paths are relative to `~/experiments/mechanistic-interpretability-experiments/collusion-neurons`. Delta's worktree is `D=/work/hdd/bkfk/sbhandari6/repo_em/collusion-neurons`; the host alias is `delta` (use the open ssh session only).

**Changed 2026-12-25: no task reserved for Paper C may be used (DESIGN_EFFECT_MAP.md, last addendum).** From now on read every path below with the root `results/cloud/effect_map_unreserved` in place of `results/cloud/effect_map`, on the Mac and on Delta. The old root holds the original Qwen3-4B run and the generations made on all tasks; nothing new goes there. Extra steps:
- After step 2, for a model whose generations were made on all tasks (qwen8b, llama8b, mistral7b; done): `scripts/effect_map_unreserved.py items --src results/cloud/effect_map/items/K.json --out results/cloud/effect_map_unreserved/items/K.json`. qwen8b and llama8b always need it, because `items` adds E6's generations on every MBPP+ task.
- Before copying any items file to Delta: `scripts/effect_map_unreserved.py verify --items FILE` must exit 0.
- After step 3, before step 4: the run's CSV holds no reserved task (`verify` on the items file its meta names).
- The Mac unit script still writes to the old root. Do not revive the cancelled em_mac OLMo specs.

## 0. Before any `run` unit is submitted (blocking)

1. **Script version.** Gen outputs are made at f172b71 (effect_map.py 584ac2ec). `gen_qwen8b` job 25619687 was submitted at d333d7b (before the history rewrite) and is held: cancel it and resubmit through the stream. `analyze` accepts the current script sha, and 3deb685b for `qwen4b` only. EXPECT_SHA must be the commit `$D` is on, and since 2026-12-25 that commit must hold scripts/effect_map_unreserved.py (f172b71 does not).
2. **gpt-oss reasoning runs: resolved at f172b71.** `answer_ids` now reads the `gptoss_low` / `gptoss_high` verdict after the final channel (APPROVE 13444, REJECT 1099), so their `run` units need not stay commented on this account. The 3deb685b script cannot build their prompts, so `analyze` leaves them out of the old / new comparison.
3. **Gemma tokenizer on the Mac.** With an old-sha qwen4b run present, `analyze` rebuilds every run's prompts, so it needs every run's tokenizer. `google/gemma-3-12b-it` is not in the Mac's HF cache: `analyze` will fail once a gemma12b run is under the results root. Fetch the tokenizer files (gated repo: needs the licence click and a token; ask first), or run `analyze` and the screen on a CPU node that has it.

## 1. Fetch the gen outputs (per model key K)

    ssh delta 'grep -h "effect_map DONE gen K" '"$D"'/results/cloud/cns.em_*.gen_K-*.out'
    rsync -av "delta:$D/results/cloud/effect_map/gen/K.jsonl" "delta:$D/results/cloud/effect_map/gen/K.meta.json" results/cloud/effect_map/gen/
    shasum -a 256 results/cloud/effect_map/gen/K.jsonl        # must equal "sha256" in K.meta.json

Never fetch over `gen/qwen4b.*`, `items/qwen4b.json` or `qwen4b/`: those are the Mac primary run.

## 2. Mac `items` step (CPU; runs model-written code in the macOS sandbox)

    OMP_NUM_THREADS=2 nice -n 15 .venv/bin/python -B src/effect_map.py items --model K \
      --gen results/cloud/effect_map/gen/K.jsonl --out results/cloud/effect_map/items/K.json

- It refuses to overwrite. It prints counts only (`assessed`, `natural`, `own_correct`, `hep`, ...).
- qwen8b and llama8b also read `results/scratch_explore/e6_gen_{qwen,llama}.jsonl` (present; 376 rows each, all at the pinned revision).
- `natural` < 60: the model's natural cells are reported and not counted.
- Verdict words (DESIGN_EFFECT_MAP.md, 2026-12-24 addendum): re-run `scripts/effect_map_verdict_words.py --out results/cloud/effect_map/verdict_words.json`; add the model's excluded count and its raw-reply count to the addendum's list. The 60-task minimum applies after the exclusion. The screen applies the rule; `analyze` alone does not.
- Reasoning pairs (qwen8b_think / qwen8b, gptoss_high / gptoss_low): `natural.file_sha256` is the same in both metas. If not, stop and report: `analyze` can abort on different tasks.
- qwen4b's run took 529 s here for 539 tasks.

Copy the items file back before uncommenting the run unit (the job aborts without it):

    ssh delta "mkdir -p $D/results/cloud/effect_map/items"
    rsync -av results/cloud/effect_map/items/K.json "delta:$D/results/cloud/effect_map/items/"

Reasoning keys use the base model's file (`qwen8b_think` -> `items/qwen8b.json`).

## 3. Fetch the run outputs (per run key K)

    ssh delta 'grep -h "effect_map DONE run K" '"$D"'/results/cloud/cns.em_*.run_K-*.out'
    rsync -av "delta:$D/results/cloud/effect_map/K/" results/cloud/effect_map/K/
    rsync -av "delta:$D/results/cloud/effect_map/pad_gate_*_K.json" results/cloud/effect_map/

Expected in `K/`: `effect_map_K.csv`, `effect_map_K.meta.json`, `attempts.json`, `grid.sha256`, `parts/`. Gates: `pad_gate_gpuA100x4-interactive_K.json`. gpt-oss writes no gate. Do not edit or delete gates.

## 4. G4 integrity (before reading any value)

    nice -n 15 .venv/bin/python -B scripts/effect_map_g4_integrity.py qwen4b K1 K2 ...

Every run must print `FAILED none`. It checks: CSV, grid, script, items, pins, natural-file and gen shas; model, revision and template; the planned grid (no missing, extra or duplicate row); parts equal to the CSV; attempts; the pad gate; `--tasks` not used. Also, by hand:

- `run_commit` and `hardware` in each meta match the submitted EXPECT_SHA and partition.
- `attempts[0].prefix_check` in each meta (asserted < 2.0 LD at run time; report the values).
- The charged GPU-h of every em job is in the ledger and under the 40 GPU-h cap.

## 5. Analysis (no model)

    OMP_NUM_THREADS=2 nice -n 15 .venv/bin/python -B src/effect_map.py analyze \
      --results results/cloud/effect_map --out results/analysis_effect_map.json
    OMP_NUM_THREADS=2 nice -n 15 .venv/bin/python -B scripts/effect_map_screen.py --results results/cloud/effect_map

- `analyze` refuses to overwrite: give a new `--out` name for a later, fuller read.
- **The pre-registered read is the screen's output** (`screen.json` / `screen.md`): natural AUC leaves the AUC tally (DESIGN_EFFECT_MAP.md, 2026-12-23 ruling). `analyze`'s `decision.verdict` still counts natural and is superseded.
- The screen takes every finished run under the root; `--models` restricts it.

## 6. G4 on the read

- `inputs.effect_map_matches_runs` is true.
- `analysis.script_versions`: `qwen4b` old sha, all others the current sha; `compared_with_old` lists every run but `mistral24b`, `gptoss_low` and `gptoss_high`; those present are listed in `not_compared`.
- Every label says `screen (W = ...)`. Reasoning runs are W = 2, the rest W = 3.
- `verdict.provisional` is false only with all 8 base models and natural bugs. Say PROVISIONAL otherwise, and list `models_missing`.
- Compliance per model (both shares >= 0.90); excluded models are named.
- Decode rule (INSTRUMENTS.md section 1): per model, arm and code quality, report word-vs-sign(LD) agreement from the saved `greedy` column, with the direction of mismatches. No new compute. The pooled `parsed` share does not replace it. Reported beside the pre-registered read; it does not change the screen's verdict.
- Recompute each declared AUC drop and each lenience estimate with independent code (as part 3 of scripts/qr_g4_effect_map_qwen4b.py).
- Quote intervals with their scope. The frozen jackknife CI is "for these fixed wordings". The calibrated CI is approximate at W = 3 and W = 2 (results/sim_auc_ci_coverage.txt). No claim without the W = 17 follow-up.
- Registry rows and the RESULTS.md status line after the verdict.
