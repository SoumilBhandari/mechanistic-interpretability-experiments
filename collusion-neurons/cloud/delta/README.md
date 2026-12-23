# Running this project on NCSA Delta (tailored from Soumil's general guide; untested until step 3 succeeds)

**Cloud rule** (ORCHESTRATION.md): Delta gets only what the Mac can't do (≥ 14B bf16, other families, large parallel grids), and only after the matching Mac read passes. Two jobs may go early: phase 0 (port check) and the per-checkpoint template and tokenizer checks.

## One-time setup (Soumil runs steps 1–2 by hand; nobody else logs in)
1. `ssh sbhandari6@login.delta.ncsa.illinois.edu`, then `accounts`, `quota`, `sinfo -s`. Send the output to the advisor.
2. (Optional, only for gated models; do it after step 3.) Put your Hugging Face token on Delta yourself, with `hf auth login`, *after* step 3 has built the venv (`source $W/venv/bin/activate` first). It's needed for gated Llama and Gemma, after you accept their licences on the HF website. **Never paste the token into chat or the repo.**
3. `source cloud/delta/env.sh` (already filled in: account bkfk-delta-gpu, code in /work/hdd/bkfk/$USER, model cache on /work/nvme/bkfk/$USER/hf), then run `bash cloud/delta/setup.sh` **on the login node**. Bootstrap the very first time with: `mkdir -p /work/hdd/bkfk/$USER && cd /work/hdd/bkfk/$USER && git clone https://github.com/SoumilBhandari/mechanistic-interpretability-experiments.git && cd mechanistic-interpretability-experiments && git checkout collusion-4b-iteration && source collusion-neurons/cloud/delta/env.sh && bash collusion-neurons/cloud/delta/setup.sh`. That's light work only: clone the repo, build the venv, and install the pinned versions.
4. `cd $REPO && sbatch --account=$ACCT cloud/delta/job_smoke.slurm`. Success means the GPU name, the pinned versions, and a pinned Qwen3-8B LD on one review prompt (revision asserted), with no NaNs.

## What differs from the general guide, and why
- **Pinned versions:** transformers 5.8.1, tokenizers 0.22.2, numpy 2.2.6 (Delta module; the Mac has 2.5.5, see below) and huggingface_hub 1.33.0; the others match the Mac (HIDDEN_SETTINGS). Torch comes from Delta's CUDA module, so it differs from the Mac's 2.16 MPS build. That's why phase 0 compares the numbers.
- **The code comes from git**, not scp. Clone the repo on Delta, and push results back as files under `results/cloud/`. After copying them to the Mac, move them out of `$REPO` on Delta (e.g. to `$W/out/`): once the Mac commits the same paths, untracked copies make `git pull` abort. No commits are made from Delta; the main session commits as Soumil.
- **Models are pinned by revision** (common.REVISIONS); the cache lives in `$W/hf`. setup.sh always downloads pinned snapshots on the login node; compute nodes read the cache offline (common.py sets HF_HUB_OFFLINE=1).
- **GPU sizing** (check the partition names with `sinfo`):
  - 0.6B–14B bf16: 1 × A40 48 GB.
  - 24–32B bf16: 1 × A100 80 GB (or 2 × A40).
  - 70B: 2 × A100 80 GB.
- **Jobs are short and checkpointed** (≤ 6 h each unless their ledger line states otherwise; resume from a checkpoint), and use arrays across models, so queue waits stall one item rather than a whole chain.
- **Device:** src/common.py selects cuda > mps > cpu (a CPU fallback raises), with the revision/dtype/device asserts kept.
- **GPU lock on Delta:** queue/gpu.lock is host-local and unsafe on a shared filesystem. Delta jobs point gpulock.LOCK at node-local /tmp (per SLURM job) and rely on SLURM for exclusivity.

## Allocation facts (2026-12-21)
- Balance: 2,973 of 3,000 hours on bkfk-delta-gpu. How A40, A100 and H200 hours are charged is UNVERIFIED; check Delta's charging policy before large jobs.
- Disk: /work/hdd/bkfk is 1 TB and /work/nvme/bkfk is 500 GB (shared by the project); home is 100 GB. Keep models on NVMe and results on hdd.
- Partitions:
  - gpuA40x4 (48 GB): had 2 idle nodes at check time, so it's the best queue for ≤ 14B.
  - gpuA100x4 (80 GB) and gpuH200x8: fully allocated at check time, so expect waits.
  - The -interactive partitions (1 h) suit smokes.
- **numpy:** Delta Python is 3.11 (module pytorch-conda: torch 2.8.0+cu128, numpy 2.2.6). numpy 2.5.5 needs Python ≥ 3.12, so Delta uses the module numpy 2.2.6. This is a known Mac/Delta difference that phase 0 covers.
- **Queue facts (2026-12-21):**
  - gpuA40x4 smoke jobs wait on Priority.
  - The -interactive QOS allows only one queued job per user (QOSMaxSubmitJobPerUserLimit).
  - Chain dependent jobs with `--dependency=afterok:<id>`.
- **Do not `git pull` on Delta while a job pinned to EXPECT_SHA is queued.** The job asserts the checkout HEAD.

- **HF downloads on Delta:** `hf download --include '<glob>'` silently matched nothing for Mistral-7B-Instruct-v0.3 (2026-12-22). Pass explicit filenames (e.g. `model-00001-of-00003.safetensors …`), then list the snapshot to confirm every shard is present before submitting a job.

## Effect map (DESIGN_EFFECT_MAP.md; src/effect_map.py)
**Mac dry run** (Qwen3-4B, 5 tasks, no natural bugs; it refuses to start while another process holds the GPU lock, so run it after the current GPU job). From collusion-neurons/:

    OMP_NUM_THREADS=2 nice -n 15 .venv/bin/python -B src/effect_map.py run --model qwen4b \
      --out results/effect_map_dry/qwen4b --no-natural --tasks 5

It writes results/effect_map_dry/qwen4b/effect_map_qwen4b.csv and .meta.json. The directory is gitignored. Queue spec: queue/held/effect_map_dryrun_mac.json. `analyze` refuses a `--tasks` run: it is a wiring and timing check, not data.
Tests: `.venv/bin/python -B tests/test_effect_map.py`. Executable prereg: `.venv/bin/python -B scripts/test_effect_map_synth.py --seeds 10`.

**Per model, in order**
1. Put the downloaded revision (40-hex) in data/effect_map/pins.json and commit.
2. `python3 src/effect_map.py check --model <key>` (tokenizer only; Delta login node or Mac): arms, N/A reasons, role swaps, answer ids. Read it before queueing.
3. `gen` unit on Delta; copy results/cloud/effect_map/gen/<key>.jsonl to the Mac.
4. Mac: `python -B src/effect_map.py items --model <key> --gen results/cloud/effect_map/gen/<key>.jsonl --out results/cloud/effect_map/items/<key>.json` (model-written code runs only in the macOS sandbox). Copy the file back to the same path on Delta. qwen8b and llama8b also read results/scratch_explore/e6_gen_*.jsonl.
5. `run` unit. Reasoning keys (qwen8b_think, gptoss_low, gptoss_high) reuse the base model's revision and items file.
6. Mac, after copying results/cloud/effect_map/: `python -B src/effect_map.py analyze --results results/cloud/effect_map --out results/analysis_effect_map.json`.

**Delta prerequisites:** `gen` needs the evalplus/mbppplus (b2d74c91) and humanevalplus datasets in $HF_HOME. Multi-GPU needs accelerate ($W/venv_c). Stream templates: cloud/delta/streams_effect_map/ (em_a40, and em_a40x2 for Mistral-Small and gpt-oss-20b on 2 A40; both ENABLED=0; they share one partition slot). Copy global.env to $W/streams/ and the new stream_tick.sh to $W/stream_ctl/. Both streams run in the effect-map worktree $W/repo_em/collusion-neurons (REPO in the .env files; create it at EXPECT_SHA with `git worktree add --detach`, after a `git fetch`); Delta's main checkout stays at P1's commit, never `git pull` there. Paths in steps 3 to 6 are relative to that worktree on Delta. **Batch-size gate (rule (a) on CUDA):** every `run` unit passes `--pad-gate results/cloud/effect_map/pad_gate.json`; the first one to start computes rows_check on its first batch and writes the gate before scoring; if it says mixing is not allowed, every later Delta run pads to its largest batch. Copy the gate back with the results; never edit or delete it between runs.

**Global cap (stream_tick.sh).** With $W/streams/global.env present, every submission of every stream is refused (a REPORT line) if billed + outstanding + this chunk's estimate would pass GLOBAL_CAP_GPUH. Billed = billing x elapsed over the result lines of all $W/streams/*.log, so other experiments' streams there count too. Per-prefix caps in the same file (GLOBAL_CAP_GPUH_em, GLOBAL_CAP_GPUH_f1) each sum only $W/streams/<prefix>_*.log; see streams_effect_map/global.env. A deployed global.env that still has the plain GLOBAL_CAP_GPUH=40 keeps capping ALL logs: replace it. After raising the cap, append `CLEARED unit=<id> <reason>` to the stopped stream's log.

## Drain check (INEFFICIENCIES E8; Mac side only, a loop of its own)
`nohup caffeinate -i bash scripts/delta_drain_mac.sh >/dev/null 2>&1 &` runs beside the tick loop, which is unchanged (as are `stream_tick.sh` and the frozen `scripts/test_stream_tick.sh`). Every `DRAIN_INTERVAL` (900 s) one read-only ssh runs `sinfo` for every `PARTITION=` in `cloud/delta/streams_*/*.env` (not the alternatives named in comments). It writes `results/cloud/delta_drain.state` (time, per-partition node counts by state, flag) and logs to `results/cloud/delta_drain_mac.log`. A partition is flagged when ≥ 50% (`DRAIN_PCT`) of its nodes are drng, drain, maint, down or resv (suffixes ignored; mix@ and alloc@ do not count). One desktop alert per episode names the first READY item of `queue/BACKLOG.md`; a second one reports the clear. A failed or cut-off ssh changes nothing. `scripts/backlog_check.py` (or `--all`) re-checks deps and sha pins; READY in the table is main's statement that G3 passed. Nothing is released automatically: moving a spec to `queue/pending/` is main's decision. Before planning Delta work, read the state file and check its time. Tests: `bash tests/test_drain_detect.sh`.
