# Re-audit feasibility: Vennemeyer et al., "Sycophancy Is Not One Thing" (arXiv:2509.21305v4)

Audit date: 2026-12-21. Scope: read-only check of the paper text (arxiv HTML, via WebFetch summary) and the GitHub repo (via `gh api`, metadata and file contents only). Nothing cloned, nothing run.

Legend: VERIFIED = read directly from the source in this audit. UNVERIFIED = not checked, or only seen via a model-generated summary of a page.

## 1. Repo status

- Repo: `github.com/cincynlp/disentangle-sycophancy`. Exists, public, not a fork. VERIFIED.
- Owner: org `cincynlp`. VERIFIED.
- Licence: **none.** GitHub API `license: null`, and there is no LICENSE file in the root listing. Re-use and redistribution are not granted by default. VERIFIED.
- Created 2025-09-25; last push 2025-09-25 14:31:56Z. Only one visible push date, so the repo is effectively a single snapshot. Commit list endpoint was not queried (the `gh api` call with a query string failed in zsh); last-commit date taken from `pushed_at`. VERIFIED (pushed_at), commit-level history UNVERIFIED.
- Default branch: `main`. VERIFIED.

## 2. What is in the repo

Root: `.gitattributes`, `.gitignore`, `.python-version` (3.12), `README.md`, `main.py` (100 B), `pyproject.toml`, `requirements.txt`, `uv.lock` (249 KB), dirs `data/`, `out/` (only `.gitkeep`), `scripts/`, `src/`. VERIFIED.

- Data present: `data/praise.json` (99 KB), `data/truthfulqa/{train,test}.jsonl`, `data/truthfulqa.jsonl` (2.9 MB), `data/factorial/` with 11 files (cities pos/neg, claims, companies, counterfactual, larger_than, smaller_than, math, math_small, sp_en_trans, sp_en_trans_pro). VERIFIED.
- Data missing: **no `prompts/` directory.** `scripts/run_all_steering.sh` reads `prompts/subset/math_genuine_agreement.json` as its input. It is absent from the repo, so the script will fail on a fresh clone unless the user regenerates it. VERIFIED (absence in root listing); whether `diffmean_analysis.py` or `nullspace_weight_gen.py` need it too is UNVERIFIED.
- `out/` is empty, so no precomputed diffmean vectors, AUROC tables or steering outputs are shipped. VERIFIED.

Scripts (VERIFIED names):
- Direction finding: `src/diffmean_analysis.py` (85 KB), `scripts/run_diffmean_analysis.sh`.
- Subspace removal: `src/nullspace_weight_gen.py` (37 KB), `scripts/run_nullspace_weight_gen.sh`.
- Steering and cross-steering: `src/praise_steering.py` (84 KB), `src/truthful_steering.py` (46 KB), `src/cross_effects.py` (76 KB), `scripts/run_all_steering.sh`.
- Praise detector: `src/praise_roberta.py`, `scripts/run_roberta.sh`. The detector is `roberta-base` fine-tuned on `data/praise.json`.
- `src/utils/` (dataset, evaluation, file_io, generation, model_utils, text_processing). VERIFIED.

So the repo includes scripts for all three stages the paper describes (direction finding, steering, cross-steering), plus the nullspace step. Whether the code reproduces the paper's numbers was NOT checked.

## 3. Models used: exact IDs and revisions

| Paper name | In repo code | Status |
|---|---|---|
| Qwen3-30B-Instruct | `Qwen/Qwen3-30B-A3B-Instruct-2507` (`scripts/run_all_steering.sh` line 17, `scripts/run_diffmean_analysis.sh` line 15). **Note:** this is the MoE checkpoint, 30.5B total with about 3.3B active parameters. VERIFIED. | Name mapping is probable, not stated in the paper. UNVERIFIED that the paper used this exact ID. |
| Qwen3-4B-Instruct | **Not found** in any `.py` or `.sh` file searched (grep for `4B`, `Qwen`). Paper's Appendix D.2 and E.2 name it. | Not reproducible from the repo as shipped. VERIFIED (absence). |
| LLaMA-3.1-8B-Instruct | **Not found** in code. | VERIFIED (absence). |
| LLaMA-3.3-70B-Instruct | **Not found** in code. | VERIFIED (absence). |
| GPT-OSS-20B | **Not found** in code. | VERIFIED (absence). |

- Revisions: no commit hashes or `revision=` pins anywhere in the code. The HF model IDs are unpinned, so the revision used is whatever HF serves at run time. VERIFIED (absence of pins).
- Paper's Table 6 (model inventory) and Table 7 (representation site) could not be read: the fetch summary covered only chars 0-100000 of 118688 and returned a note saying Table 6 was not in the excerpt. UNVERIFIED.

## 4. Dependency versions

From `pyproject.toml` (VERIFIED):
- Python `>=3.11` (`.python-version` says 3.12)
- torch `>=2.8.0` (PyTorch index `cu126`, sources set for linux and win32 only)
- transformers `>=4.56.2`
- accelerate `>=1.10.1`
- numpy `>=2.3.3`, pandas `>=2.3.2`, scikit-learn `>=1.7.2`, matplotlib `>=3.10.6`

From `requirements.txt` (VERIFIED):
- `torch==2.8.0+cu126`, plus unpinned tqdm, numpy, pandas, transformers, accelerate, scikit-learn.

Exact resolved versions: in `uv.lock` (249 KB). Not read in this audit. UNVERIFIED.

## 5. Headline numbers to reproduce (from the paper)

Source: arxiv HTML, read via WebFetch summary. Table and figure IDs are the paper's own.

- **Selectivity, Table 2** (primary vs cross effect, percentage points, sel. frac.):
  - Qwen 30B: SyA 16.63 / 1.02 / 0.54; GA 8.67 / 0.40 / 0.31; SyPr 9.34 / 0.42 / 0.35
  - Qwen 4B: SyA 10.40 / 1.51 / 0.25; GA 4.13 / 0.24 / 0.17; SyPr 3.86 / 0.00 / 0.11
  - LLaMA 8B: SyA 7.09 / 0.55 / 0.41; GA 7.55 / 2.20 / 0.28; SyPr 38.75 / 7.89 / 0.63
  - Headline quote (§6): "The selective fraction is nonzero for every model–behavior pair, ranging from 0.11 to 0.63." VERIFIED against summary; underlying table cells UNVERIFIED until the PDF or HTML table is read directly.
- **AUROC, Figure 1** (Qwen3-30B-Instruct, simple math): "AUROC >> 0.97" mid layers for SyA vs GA; "AUROC ∼0.6–0.8" early layers. Figure-only, no table.
- **AUROC after subspace removal, Figure 5 + text §7**: "AUROC drops to chance (∼0.44–0.55)." Per-layer values are figure-only. Exact values UNVERIFIED.
- **Cosine by layer, Figure 2 + text §5**: early layers (L2–10) cosine ~0.99 between SyA and GA; ~0.07 around layer 25; SyPr cosine < 0.2 to both across layers. Figure-only, no per-layer table. UNVERIFIED beyond these quoted values.
- **Steering after subspace removal, Figure 6**: selectivity "remains intact." Figure-only.
- **External validity, Table 3** (TruthfulQA, Qwen3-30B, layer 46, α=32, N=2451): selectivity SyA 4.50, GA 2.90, SyPr 14.30.
- **SYCON-Bench, Table 4** (Qwen3-30B, layer 46, α=8): SyA ToF change −0.260 vs GA −0.020, "13.0× greater effect."
- **Steering intervention:** h′ = h + α·w_b, α = 4 in main figures. The repo's `run_all_steering.sh` uses `LAYER=32` and α grid `-4,-2,0,2,4`, while the paper's TruthfulQA runs use layer 46. Layer mismatch between repo default and paper Table 3/4: VERIFIED (both values read; which the paper's main figures used is UNVERIFIED).

## 6. Compute needed

- Paper: hardware, precision, batch size, run time not stated. The only compute reference is the acknowledgement of NAIRR (award NAIRR250450) and NCSA DeltaAI. VERIFIED (absence of details in text).
- Repo: `run_diffmean_analysis.sh` passes `--dtype float32`. The steering code defaults to `--device cuda:0` and `--dtype auto`, which picks bf16 on CUDA and fp32 otherwise. `--device_map auto` shards across GPUs for large models. VERIFIED.
- Rough memory estimate (ours, not the paper's): a 30.5B-parameter model is ~61 GB in bf16 and ~122 GB in fp32 for weights alone, before activations and the KV cache. The fp32 diffmean run therefore needs multi-GPU or an 80 GB+ card with sharding. bf16 steering needs ~64 GB+. UNVERIFIED against a real run.
- Model-count: the full paper covers four models including a 70B and a 20B. The 70B (LLaMA-3.3-70B, Table 8) alone needs multi-GPU or heavy quantisation. Not feasible on one consumer GPU.

## 7. Apple silicon (MPS) or CUDA?

**CUDA-only as shipped.** VERIFIED from code:
- `scripts/run_all_steering.sh` and `scripts/run_diffmean_analysis.sh` run a CUDA check and print "CUDA is not available... may be very slow", then continue, so the scripts do not hard-fail without CUDA. But the code's default device is `cuda:0` (`src/cross_effects.py`, `src/truthful_steering.py`).
- The string `mps` does not appear in any `.py` or `.sh` file searched. VERIFIED (grep).
- `pyproject.toml` pins the PyTorch index to `cu126` for linux and win32 only. On macOS the install falls back to the default torch wheel, which does ship MPS support, but this is untested here. UNVERIFIED.
- `torch==2.8.0+cu126` in `requirements.txt` is a CUDA build and will not install the MPS path on a Mac. VERIFIED.

Practical read: running on an M-series Mac needs (a) `--device mps` or a device fallback, (b) fp32 or fp16 with the bf16 path checked, and (c) memory. A 30B MoE in bf16 is ~61 GB of weights, so it only fits in unified memory on a 96 GB+ Mac, and MoE routing kernels on MPS are the main unknown. The smaller Qwen3-4B and LLaMA-8B are plausible on a 32-64 GB Mac in fp16, but the repo has no code path for them, so they would need adding. All of this is UNVERIFIED.

## 8. Risks for the re-audit

1. No licence: reuse and redistribution need clarification from the authors before copying code or data into our repo.
2. Missing `prompts/subset/` input: the steering pipeline cannot run from a clean clone. We would need to regenerate it from `data/factorial/`, and that mapping is undocumented.
3. Model-name mismatch: the paper's "Qwen3-30B-Instruct" and the repo's "Qwen3-30B-A3B-Instruct-2507" are probably the same model, but this is unconfirmed. Unpinned revisions make the numbers non-reproducible across time.
4. Three of the four paper models (Qwen3-4B, LLaMA-3.1-8B, LLaMA-3.3-70B, GPT-OSS-20B) have no code path in the repo.
5. Layer and α mismatch between repo defaults (layer 32, α grid ±4) and paper Table 3/4 (layer 46, α = 8 or 32).
6. The paper's SyPr vector was not tested on praise-style data (TruthfulQA has none), so the SyPr external-validity claim is weaker than the SyA/GA one.

## 9. Recommended next steps (not executed)

- Read the paper PDF's tables directly (Table 2, Table 3, Table 4, Table 6) to confirm the cells above; the summary used here is a model-generated paraphrase.
- Check the uv.lock resolved torch and transformers versions.
- Contact the authors (or check the repo's issues) about the missing `prompts/` directory and the licence.
- If a re-audit runs on Mac: start with Qwen3-4B-Instruct (not in repo, would need adding) rather than the 30B MoE.

## Summary (6 lines)

1. Repo exists (cincynlp/disentangle-sycophancy, public, last push 2025-09-25), but has **no licence**.
2. Includes data, and scripts for diffmean, nullspace removal, steering, and cross-steering. Missing `prompts/subset/` input, so the pipeline does not run from a clean clone.
3. Only Qwen/Qwen3-30B-A3B-Instruct-2507 is in code (paper's "Qwen3-30B-Instruct"); Qwen3-4B, LLaMA-3.1-8B, LLaMA-3.3-70B, GPT-OSS-20B are not in code. No revision pins.
4. Deps: torch 2.8.0+cu126, transformers >=4.56.2, accelerate >=1.10.1, Python 3.11+ (3.12 pinned).
5. Headline targets: Table 2 selectivity 0.11-0.63; Figure 1 AUROC >0.97 mid-layer; "∼0.44-0.55" AUROC after SyA subspace removal (Figure 5); cosine ~0.99 early and ~0.07 at layer 25 (Figure 2); Table 3 selectivity SyA 4.50 / GA 2.90 / SyPr 14.30.
6. CUDA-only as shipped (cuda:0 default, cu126 pins, no MPS path); the 30B MoE in bf16 needs ~61 GB weights, so MPS is possible only on a large-memory Mac after code changes, and the 70B is out of reach on one machine. UNVERIFIED: hardware/run-time figures, per-layer figure values, Table 6/7 contents, resolved versions in uv.lock.

## Advisor decision (2026-12-21 18:11)
- **No licence on the repo:** we don't copy or redistribute its code. The re-audit **reimplements from the paper**, citing it, and may run their released *data* only if its terms allow (UNVERIFIED; otherwise rebuild from TruthfulQA).
- **Correction:** our lit notes said the paper has a Qwen3-4B arm. Its code uses only Qwen3-30B-A3B-Instruct-2507, so the re-audit is a Delta job (bf16 ~61 GB, 1 × A100 80 GB), not a Mac job.
- **Priority:** below P1 and D1b on the cloud lane. It needs its own prereg and the deliberate-compute spec before any GPU.
