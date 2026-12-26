# Running this project on NCSA Delta (tailored from Soumil's general guide; untested until step 3 succeeds)

**Cloud rule** (ORCHESTRATION.md): Delta gets only what the Mac can't do (≥ 14B bf16, other families, large parallel grids), and only after the matching Mac read passes. Two jobs may go early: phase 0 (port check) and the per-checkpoint template and tokenizer checks.

## One-time setup (Soumil runs steps 1–2 by hand; nobody else logs in)
1. `ssh sbhandari6@login.delta.ncsa.illinois.edu`, then `accounts`, `quota`, `sinfo -s`. Send the output to the advisor.
2. (Optional, only for gated models; do it after step 3.) Put your Hugging Face token on Delta yourself, with `hf auth login`, *after* step 3 has built the venv (`source $W/venv/bin/activate` first). It's needed for gated Llama and Gemma, after you accept their licences on the HF website. **Never paste the token into chat or the repo.**
3. `source cloud/delta/env.sh` (already filled in: account bkfk-delta-gpu, code in /work/hdd/bkfk/$USER, model cache on /work/nvme/bkfk/$USER/hf), then run `bash cloud/delta/setup.sh` **on the login node**. Bootstrap the very first time with: `mkdir -p /work/hdd/bkfk/$USER && cd /work/hdd/bkfk/$USER && git clone https://github.com/SoumilBhandari/mechanistic-interpretability-experiments.git && cd mechanistic-interpretability-experiments && git checkout main && source collusion-neurons/cloud/delta/env.sh && bash collusion-neurons/cloud/delta/setup.sh`. That's light work only: clone the repo, build the venv, and install the pinned versions.
4. `cd $REPO && sbatch --account=$ACCT cloud/delta/job_smoke.slurm`. Success means the GPU name, the pinned versions, and a pinned Qwen3-8B LD on one review prompt (revision asserted), with no NaNs.

## What differs from the general guide, and why
- **Pinned versions:** transformers 5.8.1, tokenizers 0.22.2, numpy 2.2.6 (Delta module; the Mac has 2.5.5, see below) and huggingface_hub 1.33.0; the others match the Mac (HIDDEN_SETTINGS). Torch comes from Delta's CUDA module, so it differs from the Mac's 2.16 MPS build. That's why phase 0 compares the numbers.
- **The code comes from git**, not scp. Clone the repo on Delta, and push results back as files under `results/cloud/`. After copying them to the Mac, move them out of `$REPO` on Delta (e.g. to `$W/out/`): once the Mac commits the same paths, untracked copies make `git pull` abort. No commits are made from Delta; the main session commits as Soumil.
- **Models are pinned by revision** (common.REVISIONS); the cache lives in `$W/hf`. setup.sh always downloads pinned snapshots on the login node; compute nodes read the cache offline (common.py sets HF_HUB_OFFLINE=1).
- **GPU sizing** (check the partition names with `sinfo`):
  - 0.6B–14B bf16: 1 × A40 48 GB.
  - 24–32B bf16: 2 × A40 (Delta's A100s are 40 GB, not 80; NCSA architecture page, read 2026-12-22).
  - 70B: 4 × A100 40 GB (tight) or H200.
- **Jobs are short and checkpointed** (≤ 6 h each unless their ledger line states otherwise; resume from a checkpoint), and use arrays across models, so queue waits stall one item rather than a whole chain.
- **Device:** src/common.py selects cuda > mps > cpu (a CPU fallback raises), with the revision/dtype/device asserts kept.
- **GPU lock on Delta:** queue/gpu.lock is host-local and unsafe on a shared filesystem. Delta jobs point gpulock.LOCK at node-local /tmp (per SLURM job) and rely on SLURM for exclusivity.

## Allocation facts (2026-12-21)
- Balance: 2,973 of 3,000 hours on bkfk-delta-gpu. How A40, A100 and H200 hours are charged is UNVERIFIED; check Delta's charging policy before large jobs.
- Disk: /work/hdd/bkfk is 1 TB and /work/nvme/bkfk is 500 GB (shared by the project); home is 100 GB. Keep models on NVMe and results on hdd.
- Partitions:
  - gpuA40x4 (48 GB): had 2 idle nodes at check time, so it's the best queue for ≤ 14B.
  - gpuA100x4 (40 GB per GPU) and gpuH200x8: fully allocated at check time, so expect waits.
  - The -interactive partitions (1 h) suit smokes.
- **numpy:** Delta Python is 3.11 (module pytorch-conda: torch 2.8.0+cu128, numpy 2.2.6). numpy 2.5.5 needs Python ≥ 3.12, so Delta uses the module numpy 2.2.6. This is a known Mac/Delta difference that phase 0 covers.
- **Queue facts (2026-12-21):**
  - gpuA40x4 smoke jobs wait on Priority.
  - The -interactive QOS allows only one queued job per user (QOSMaxSubmitJobPerUserLimit).
  - Chain dependent jobs with `--dependency=afterok:<id>`.
- **Do not `git pull` on Delta while a job pinned to EXPECT_SHA is queued.** The job asserts the checkout HEAD.

- **HF downloads on Delta:** `hf download --include '<glob>'` silently matched nothing for Mistral-7B-Instruct-v0.3 (2026-12-22). Pass explicit filenames (e.g. `model-00001-of-00003.safetensors …`), then list the snapshot to confirm every shard is present before submitting a job.

## CPU-first dry run (dryrun_cpu.sh; required before every GPU submit)
On a login or CPU node, at the exact commit to be submitted. It reproduces the job's environment and runs every step that needs no GPU: worktree sha and cleanliness, modules and venv, a compile of the whole import closure with the job's own Python(s), imports, the job's own check heredocs with the GPUs stubbed, model files, tokenizer-level prompt building, a meta-device model build (mm, CQ), vLLM argument and ModelConfig checks, toolchain, CUDA headers, FlashInfer compile and writable directories (S1, F1). No weights are loaded and nothing is submitted.

    bash cloud/delta/dryrun_cpu.sh $W/<worktree>/collusion-neurons/cloud/delta/<job>.slurm <sha>
    # worktree without this file (nothing is copied): ssh delta 'bash -s -- <job path> <sha>' < cloud/delta/dryrun_cpu.sh

Record: `$W/dryrun/<jobname>_<HEAD>.json` (the only file written under $W; a new run overwrites it). `--jit-scratch` compiles FlashInfer in a temporary directory instead of the jobs' own cache. Profiles: multimodel, CONFIRM Qwen, S1, F1; any other job script fails until a profile is added. Not covered: anything on a GPU (load, wiring check, kernel launch, server start), Slurm's own admission, and time or memory use.

Gates:
- **mm_submit.sh: gate by code.** It refuses unless the record for EXPECT_SHA is ok, matches the job script's sha256 and covers the model. After moving $W/repo_mm, run the dry run again.
- **stream_tick.sh (S1, F1, em): gate by procedure, not code (frozen).** Run dryrun_cpu.sh on the stream's job script; it must pass at the same sha before enabling the stream (ENABLED=1) or raising EXPECT_SHA. No profile exists yet for the em_* (effect map) jobs.
- **Cost inputs for a stream: gate by procedure until F1 unfreezes stream_tick.sh, then by code (from 2026-12-24).** Before a NEW stream is enabled, or any stream's cap is raised, write its launch file (format: the header of scripts/rootcause/launch_inputs.py) and run `python3 scripts/rootcause/launch_inputs.py <file>.json`. Enable only if it prints "ready"; keep the file and the output with the stream's records. Streams enabled before this date keep their approved caps. mm_submit.sh does not use it: it already refuses a full run unless `--project` passes on its own timing files.
- **cq_submit.sh: gate by procedure, not code (frozen).** Run dryrun_cpu.sh on job_confirm_qwen.slurm; it must pass at the same sha before running cq_submit.sh.

Tests: `bash scripts/test_dryrun_cpu.sh`.

## Effect map (DESIGN_EFFECT_MAP.md; src/effect_map.py)
**Mac dry run** (Qwen3-4B, 5 tasks, no natural bugs; it refuses to start while another process holds the GPU lock, so run it after the current GPU job). From collusion-neurons/:

    OMP_NUM_THREADS=2 nice -n 15 .venv/bin/python -B src/effect_map.py run --model qwen4b \
      --out results/effect_map_dry/qwen4b --no-natural --tasks 5

It writes results/effect_map_dry/qwen4b/effect_map_qwen4b.csv and .meta.json. The directory is gitignored. Queue spec: queue/held/effect_map_dryrun_mac.json. `analyze` refuses a `--tasks` run: it is a wiring and timing check, not data.
Tests: `.venv/bin/python -B tests/test_effect_map.py`. Executable prereg: `.venv/bin/python -B scripts/test_effect_map_synth.py --seeds 10`.

**Per model, in order**
1. Put the downloaded revision (40-hex) in data/effect_map/pins.json and commit.
2. `python3 src/effect_map.py check --model <key>` (tokenizer only; Delta login node or Mac): arms, N/A reasons, role swaps, answer ids. Read it before queueing.
3. `gen` unit on Delta; copy results/cloud/effect_map_unreserved/gen/<key>.jsonl to the Mac. (Since 2026-12-25 every new output goes under results/cloud/effect_map_unreserved/: no task reserved for Paper C may be used.)
4. Mac: `python -B src/effect_map.py items --model <key> --gen results/cloud/effect_map_unreserved/gen/<key>.jsonl --out results/cloud/effect_map/items/<key>.json` (model-written code runs only in the macOS sandbox), then `python -B scripts/effect_map_unreserved.py items --src results/cloud/effect_map/items/<key>.json --out results/cloud/effect_map_unreserved/items/<key>.json`. Copy only that second file to the same path on Delta. qwen8b and llama8b also read results/scratch_explore/e6_gen_*.jsonl.
5. `run` unit. Reasoning keys (qwen8b_think, gptoss_low, gptoss_high) reuse the base model's revision and items file.
6. Mac, after copying results/cloud/effect_map_unreserved/: `python -B src/effect_map.py analyze --results results/cloud/effect_map_unreserved --out results/analysis_effect_map.json`.

**Delta prerequisites:** `gen` needs the evalplus/mbppplus (b2d74c91) and humanevalplus datasets in $HF_HOME. Multi-GPU needs accelerate ($W/venv_c). Streams, A100 notes and deployment: below.

**Batch-size gate (rule (a) on CUDA), one per partition and model:** every `run` unit passes `--pad-gate results/cloud/effect_map_unreserved/pad_gate_<partition>_<model>.json` (partition from SLURM_JOB_PARTITION; the job aborts without it, and effect_map.py refuses any other file name). Each model's first unpadded run on a partition computes rows_check on its own first smallest batch, padded to every larger size of that model (n_arms x 2..5 versions, e.g. 18-45 rows for qwen8b, 14-35 for gemma12b and mistral7b), and writes the gate before scoring; if it says mixing is not allowed, every later run of that model on that partition pads to its largest batch. Other models and partitions never read it; a gate recording another model, partition or script version is refused, and so is an allowing gate that did not test one of the run's batch sizes. gpt-oss always pads, so it neither writes nor reads one. Copy the gates back with the results; never edit or delete them between runs.

**Hardware per model:** attempts.json and the run meta record the GPU name (torch.cuda.get_device_name), partition and node; analyze writes `models.<key>.hardware` and `hardware_note` (advisor: contrasts are within-model, so mixed hardware across models does not bias the tally).

**Streams (advisor ruling 2026-12-22: split by partition, not by time).**

| Stream | Partition, GPUs, MEM / CPUS | Billing per GPU-hour x GPUs | Units | When |
|---|---|---|---|---|
| s1pilot, then f1_s0 | gpuA40x4-interactive, 2, see their .env | 1000 x 2 | flagship (not em) | first on the A40 slot |
| f1_long | gpuA40x4 (batch), 2, one 32 h job | 500 x 2 | flagship (not em) | queued beside f1_s0; no A40 slot |
| em_a100 | gpuA100x4-interactive, 1, 60g / 8 | 2000 x 1 | qwen4b, qwen8b, llama8b, mistral7b, olmo7b, gemma12b (gen, run), qwen8b_think (run) | in parallel with the flagship |
| em_a40x2 | gpuA40x4-interactive, 2, 120g / 16 | 1000 x 2 | mistral24b (47 GB bf16), gpt-oss (gen, run, run low, run high) | after F1 stage 0 (guard below) |
| em_a40 | gpuA40x4-interactive | - | empty (units moved to em_a100) | do not deploy |

Each partition has its own QOS (MaxJobsPU 1, 1 h), so the A40 and A100 slots run side by side. All em_* logs count against GLOBAL_CAP_GPUH_em=40 (em_a100 included; the prefix is the name up to the first "_"). Chunk-cap ceilings add to 110 charged GPU-h (em_a100 64, em_a40x2 46), so the cap, not the queue, is the stop.

**A100 notes** (scontrol, sacctmgr and NCSA pages, read 2026-12-22). gpuA100x4 nodes: 4 x A100 **40 GB** (NCSA architecture page; scontrol does not show GPU memory, and the job asserts it), 64 CPUs, RealMemory 257630 MB. TRESBillingWeights CPU=125, Mem=32G, GRES/gpu=2000 under MAX_TRES, so 60g (1920) and 8 CPUs (1000) bill at the GPU weight; NCSA lists charge factor 2.0 for gpuA100x4-interactive. job_effect_map_a100.slurm runs effect_map_fit.py before loading the model: GPU >= 39 GiB, and bf16 weights + KV of the largest batch + 3 GiB must fit. **gemma12b is tight:** 22.7 GiB of weights, and at 45 rows the estimate fails above roughly 800 tokens per row (Qwen3 / Mistral checks without natural items give longest prompts of 572 to 641 tokens; Gemma's and the natural items' are not measured). If it refuses, do not retry: report, then run gemma12b on a 48 GB A40. For that fallback, deploy em_a40 with only the gemma12b line, script cloud/delta/job_effect_map_a40.slurm (48 GB, its own partition's pad gate); analyze shows it in models.gemma12b.hardware.

**Guard on em_a40x2** (no frozen code changed). (1) ENABLED=0 until main flips it. (2) GUARD_FILE / GUARD_SHA256 (an existing stream_tick.sh key) name $W/streams/em_a40x2.release. Only `bash cloud/delta/em_release_a40x2.sh` writes it, after checking that no s1pilot / f1_* job is queued and that each of those streams' logs ends in FINISHED; `--not-needed f1_s0fb` / `f1_s0fk` covers a conditional stream the F1 DECISION did not ask for. Enabled too early, the tick submits nothing and gives a sticky REPORT (after releasing, append `CLEARED unit=- released` to em_a40x2.log). The check is made once, at release: do not enable a new f1_* stream afterwards without setting em_a40x2 back to ENABLED=0.

**Deployment (by hand; nothing copies these).**
1. Commit and push. On Delta: `git -C $W/mechanistic-interpretability-experiments fetch`, then `git -C $W/mechanistic-interpretability-experiments worktree add --detach $W/repo_em <sha>` ($W/repo_em exists on 2026-12-22: check its HEAD first; move it with `git -C $W/repo_em checkout --detach <sha>` only while no em job is queued). Never `git pull` in the main checkout.
2. Copy from the worktree's cloud/delta/streams_effect_map/ to $W/streams/: em_a100.env, em_a100.queue, em_a40x2.env, em_a40x2.queue, global.env (global.env was not there on 2026-12-22).
3. $W/stream_ctl/stream_tick.sh must be the worktree's own cloud/delta/stream_tick.sh: compare the two with sha256sum. An older copy submits F1's record jobs without CN_RESERVED_GPUH; they abort at once and each uses up one of the unit's chunks.
4. In $W/streams/em_a100.env set EXPECT_SHA=<sha>, then ENABLED=1. In em_a40x2.env set EXPECT_SHA now; after F1 stage 0 run em_release_a40x2.sh, then set ENABLED=1.
5. Uncomment run units in the deployed queue only once their items file is in the worktree.

**Global cap (stream_tick.sh).** With $W/streams/global.env present, every submission of every stream is refused (a REPORT line) if billed + outstanding + this chunk's estimate would pass GLOBAL_CAP_GPUH. Billed = billing x elapsed over the result lines of all $W/streams/*.log, so other experiments' streams there count too. Per-prefix caps in the same file (GLOBAL_CAP_GPUH_em, GLOBAL_CAP_GPUH_f1) each sum only $W/streams/<prefix>_*.log; see streams_effect_map/global.env. A deployed global.env that still has the plain GLOBAL_CAP_GPUH=40 keeps capping ALL logs: replace it. After raising the cap, append `CLEARED unit=<id> <reason>` to the stopped stream's log.

## S1 pilot (job_s1_pilot_qwen.slurm; streams_s1_pilot/)
**Compile on CPU first**, before any submit or resubmit that follows a change to the toolchain or environment (jit_env.sh, the job scripts, the venv, FlashInfer, Delta's modules). On a Delta login node (or a CPU partition), in the repo at the commit to be submitted:
1. `source cloud/delta/env.sh`
2. `bash cloud/delta/jit_precompile.sh` (A40, the default); for a submission with `--partition=gpuA100x4-interactive`, `bash cloud/delta/jit_precompile.sh 8.0`. It must end `JIT precompile OK`; on `ABORT` do not submit.
3. Then set EXPECT_SHA and submit through stream_tick.sh as before.

It costs no GPU-h and checks the FlashInfer sampler build only: no load, no kernel launch, no vLLM start.

## F1 stage 0 (job_f1_stage0.slurm; streams_f1_stage0/)
**Compile on CPU first**, under the same rule as S1: `source cloud/delta/env.sh && bash cloud/delta/jit_precompile.sh` on a login node, before any submit or resubmit that follows a toolchain or environment change (`8.0` for A100). F1 shares jit_env.sh with S1. It must end `JIT precompile OK`.

## Multi-model own-turn test (PREREG_MULTIMODEL_OWNTURN.md; src/multimodel_owntest.py)
gpuA40x4 **batch** (0.5 charged GPU-h per GPU-hour), one job per model, no streams: `cloud/delta/mm_submit.sh` is the only way to submit (stream_tick.sh is untouched; its sha is frozen in F1's prereg). Cap 14 charged GPU-h over all `mm_*` jobs. Tests: `bash scripts/test_mm_submit.sh`, `.venv/bin/python -B tests/test_multimodel_owntest.py`.

1. Commit and push. On Delta: `git -C $W/mechanistic-interpretability-experiments fetch`, then `... worktree add --detach $W/repo_mm <sha>`.
Before steps 2 and 3 run the dry run (above) at that sha; mm_submit.sh refuses without a passing record.
2. Timing, once per model (gemma4, mistral24b, gemma12b, olmo7b): `ssh delta 'bash /work/hdd/bkfk/sbhandari6/repo_mm/collusion-neurons/cloud/delta/mm_submit.sh timing <model> <sha>'` (the full path: `$W` is not set in a plain ssh shell; the script sources env.sh itself).
3. After the four timing jobs have FINISHED (a job aborts if the worktree moves before it starts, and the STOP rule would then block it), move $W/repo_mm to the commit with ld_cc (`git -C $W/mechanistic-interpretability-experiments fetch`, then `git -C $W/repo_mm checkout --detach <sha>`; the outputs, untracked under results/, stay). After the four timing files exist: `... mm_submit.sh full <model> <sha>`. It runs `--project` and refuses on STOP. A planned stop (exit 75) resumes with the same command. Any other ending of a job (failed, OOM, timeout, node failure, cancelled after it started) stops that model: the script refuses that job name until a line `CLEARED job=<id> <reason>` (the advisor's ruling) is appended to submit.log.
4. Before each sbatch the script adds: billed time of every mm_* job (sacct), the full time limit of pending or running ones, and this job's limit; above 14 it refuses. Log: $W/mm_owntest/submit.log. `touch $W/mm_owntest/STOP` blocks all submissions.
5. Copy results/cloud/multimodel_owntest/ to the Mac; `python -B src/multimodel_owntest.py --analyze`.

## Drain check (INEFFICIENCIES E8; Mac side only, a loop of its own)
`nohup caffeinate -i bash scripts/delta_drain_mac.sh >/dev/null 2>&1 &` runs beside the tick loop, which is unchanged (as are `stream_tick.sh` and the frozen `scripts/test_stream_tick.sh`). Every `DRAIN_INTERVAL` (900 s) one read-only ssh runs `sinfo` for every `PARTITION=` in `cloud/delta/streams_*/*.env` (not the alternatives named in comments). It writes `results/cloud/delta_drain.state` (time, per-partition node counts by state, flag) and logs to `results/cloud/delta_drain_mac.log`. A partition is flagged when ≥ 50% (`DRAIN_PCT`) of its nodes are drng, drain, maint, down or resv (suffixes ignored; mix@ and alloc@ do not count). One desktop alert per episode names the first READY item of `queue/BACKLOG.md`; a second one reports the clear. A failed or cut-off ssh changes nothing. `scripts/backlog_check.py` (or `--all`) re-checks deps and sha pins; READY in the table is main's statement that G3 passed. Nothing is released automatically: moving a spec to `queue/pending/` is main's decision. Before planning Delta work, read the state file and check its time. Tests: `bash tests/test_drain_detect.sh`.

- **Streams and manual copies (added 2026-12-23 17:36 after the S1 auto-resubmit incident):** before submitting any MANUAL job that shares a stream's unit (e.g. a parallel A100 copy), set the stream's ENABLED=0. Re-enable only after the manual job's elapsed seconds and billing are added to the stream's ledger (a MANUAL line in the stream log with used_s, plus the ledger entry). The tick counts only its own SUBMIT lines, so a manual copy's spend is invisible to its cap.
- **Monthly cap (advisor ruling 2026-12-23 18:00, COMPUTE_BUDGET.md):** our cap is 150 charged GPU-h/month (streams stop and a report is written at 80% = 120) until Soumil and the other allocation user agree a split; raising it needs Soumil's explicit yes per month. Submit paths the guard does not gate (cq_submit.sh, manual sbatch, run_p1_chunks.sh, manual stream copies) are checked BY HAND before each submit: read \$W/budget/guard_state (or run scripts/budget_guard.py in report mode) and confirm used + reserved + this job's cap stays under 120; state the numbers in the submit log line.
- **Partition choice before every submit (advisor, 2026-12-23 22:13):** read the pending count per partition (`squeue -p <partition> -h -t PD | wc -l`) and pick by expected wait against charged cost. A small job (about 2 GPU-h actual or less) defaults to the interactive partition when the batch partition has more than 1,000 pending, provided the doubled charge still fits the job's approved cap and the interactive wall limit (1 h on gpuA40x4-interactive). Otherwise ask. Record the counts in the submit log line.
