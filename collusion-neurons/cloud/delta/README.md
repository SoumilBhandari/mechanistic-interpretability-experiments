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
