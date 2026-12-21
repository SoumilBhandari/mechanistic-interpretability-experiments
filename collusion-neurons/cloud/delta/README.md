# Running this project on NCSA Delta (tailored from Soumil's general guide; untested until step 3 succeeds)

**Cloud rule** (ORCHESTRATION.md): Delta gets only what the Mac can't do (≥ 14B bf16, other families, large parallel grids), and only after the matching Mac read passes. Two jobs may go early: phase 0 (port check) and the per-checkpoint template and tokenizer checks.

## One-time setup (Soumil runs steps 1–2 by hand; nobody else logs in)
1. `ssh sbhandari6@login.delta.ncsa.illinois.edu`, then `accounts`, `quota`, `sinfo -s`. Send the output to the advisor.
2. Put your Hugging Face token on Delta yourself, with `huggingface-cli login` inside the venv. It's needed for gated Llama and Gemma, after you accept their licences on the HF website. **Never paste the token into chat or the repo.**
3. Edit and source `cloud/delta/env.sh` (ACCT and the /work path come from step 1), then run `bash cloud/delta/setup.sh` **on the login node**. That's light work only: clone the repo, build the venv, and install the pinned versions.
4. `sbatch --account=$ACCT cloud/delta/job_smoke.slurm`. Success means the GPU name, the pinned versions, and a Qwen3-0.6B LD on one v4 prompt, with no NaNs.

## What differs from the general guide, and why
- **Pinned versions:** transformers 5.8.1, tokenizers 0.22.2 and numpy 2.5.5, matching the Mac (HIDDEN_SETTINGS). Torch comes from Delta's CUDA module, so it differs from the Mac's 2.16 MPS build. That's why phase 0 compares the numbers.
- **The code comes from git**, not scp. Clone the repo on Delta, and push results back as files under `results/cloud/`. No commits are made from Delta; the main session commits as Soumil.
- **Models are pinned by revision** (common.REVISIONS); the cache lives in `$W/hf`. Download on the login node (`huggingface-cli download <id> --revision <sha>`) only if compute nodes have no internet; check with step 4.
- **GPU sizing** (check the partition names with `sinfo`):
  - 0.6B–14B bf16: 1 × A40 48 GB.
  - 24–32B bf16: 1 × A100 80 GB (or 2 × A40).
  - 70B: 2 × A100 80 GB.
- **Jobs are short and checkpointed** (≤ 4 h each, resume from per-group .npy), and use arrays across models, so queue waits stall one item rather than a whole chain.
- **Code change needed before any real job:** src/common.py is MPS-only (DEV = mps, and a CPU fallback raises). It must select `cuda` when available, keep the dtype and revision asserts, and record the device in the manifest. Then G3.
