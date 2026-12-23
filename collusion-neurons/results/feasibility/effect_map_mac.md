# Effect map non-anchor units on the Mac (MPS bf16): feasibility

No model or GPU process was launched, nothing was downloaded, nothing was committed.
HEAD 00ba7a0722b0430582bee2d8b11a3a140bc71361. Last commit touching src/effect_map.py: e1a2126c. File sha256
3deb685b9ec1409a0dcfa67bad3ae49078739bf65891ab47b6c7523385fa4dfa (matches the frozen 3deb685b). src/data/cloud clean.

## Verdict
No change to effect_map.py is needed, so the power study stays bound and no re-G3 is triggered by code.
- Qwen3-4B: can run now.
- OLMo-2-7B: needs a 13.59 GiB download; memory is tight on its longest batches.
- Gemma-3-12B: blocked (GATED, no HF token file on the Mac, not even the tokenizer is cached); memory tight. Keep on Delta.

## 1. Disk
/System/Volumes/Data (home and HF cache are the same volume): 460 GiB, 329 used, 94 free. ~/.cache/huggingface: 55 GB.
Both downloads (36.3 GiB) would leave about 58 GiB.

## 2. Weights and memory
Sizes from HfApi.model_info(files_metadata=True) at the pinned revisions.
| model | cached | safetensors | gated | params |
|---|---|---|---|---|
| Qwen3-4B @1cfa9a72 | yes | 7.49 GiB (3 files) | no | 4,022,468,096 |
| OLMo-2-1124-7B-Instruct @470b1fba | config + tokenizer only | 13.59 GiB (14,597,276,128 B, 3 files) | no | 7,298,617,344 |
| gemma-3-12b-it @96b6f1ec | nothing (no models-- directory) | 22.70 GiB (24,374,793,024 B, 5 files) | YES (manual) | 12,187,325,040 |

Gemma is gated: main must ask the user before any gated download (licence acceptance + token).
How results/effect_map_check/gemma12b.json was produced without a local tokenizer is UNVERIFIED.

Mac: M4 Max, 36 GiB. torch.mps.recommended_max_memory() = 30.15 GB = 28.08 GiB (recorded in src/case12_factorial.py:89,
not re-queried today).
Batch shapes: run = up to n_arms x 5 rows (45; Gemma 7 arms: 35); the prefix check pads to that size at the start of every
attempt. The greedy 8-token generate holds a full KV for every row. gen = 5 rows.
| model | longest prompt (check json) | weights + KV(max rows) | + about 2 GiB overhead | fits 28.08 GiB? |
|---|---|---|---|---|
| Qwen3-4B | 585 | 7.49 + 3.66 (45 x 593) = 11.15 | 13.14 measured (dry run peak_mem_gb) | yes |
| OLMo-2-7B | 641 | 13.59 + 14.26 (45 x 649) = 27.85 | about 30 | NO on the worst-case batch; about 25.5 for a 45 x ~450 batch |
| Gemma-3-12B | 625 | 22.70 + about 3.4 (35 x 633) = about 26.1 | about 28 | at the limit; TIGHT |
KV formula = cloud/delta/effect_map_fit.py kv_bytes. Gemma KV uses config values from memory (48 layers, 4 KV heads,
head_dim 256, sliding window 512): UNVERIFIED. The 2 GiB overhead is inferred from the one Qwen measurement.
effect_map_fit.py's own 3 GiB headroom gives OLMo 30.85 and Gemma about 29.1.
OLMo has no GQA (32 KV heads), hence the large KV. MPS by default allows allocation above the recommended maximum, so the
likely failure is swapping or a stall (as on 2026-12-20), not a clean OOM. 27-row batches without natural items do not
help: the prefix check still pads to 45.

## 3. Time
Rates: 8B batch-1 path 673 tok/s (E4d Llama, 2,721,444 tok / 4044 s, rechecked against the log).
Qwen3-4B effect-map path: 297 prompts in 104.3 s; effective about 1,100-1,450 tok/s (includes wiring checks; the dry run
used an OLDER script sha, f2efeb90..., not 3deb685b). OLMo scaled: 600-750. Gemma: 360-450 (parameter scaling; UNVERIFIED).
Tokens without natural items (tokenizer count, scoring + greedy prefill): Qwen3-4B 2,360,037 (306 batches, 6,210 rows);
OLMo 2,623,113 (306, 6,210). Gemma 4,830 rows, about 2.5M (proxy from Qwen lengths, no prefix cache; UNVERIFIED).
Natural-task count is unknown until gen + items run. Assumed 60-250 (central about 166, the Qwen 8B E6 MBPP+ count),
each new task adding up to 2 versions. Central totals: Qwen 5.8M, OLMo 6.4M, Gemma 6.1M.
gen = 539 tasks x 5 samples, max 256 new tokens, sampled at T 0.7. Batched-5 decode rate on the Mac is UNMEASURED:
3-6 s per task at 7-8B assumed.

| model | gen h | run h | total h (central; range) |
|---|---|---|---|
| Qwen3-4B | 0.4 (0.3-0.6) | 1.3 (0.7-1.9) | 1.7; 1.0-2.5 |
| OLMo-2-7B | 0.7 (0.5-1.2) | 2.7 (1.5-3.8) | 3.4; 2.0-5.0 |
| Gemma-3-12B | 1.0 (0.7-1.5) | 4.2 (2.3-6.2) | 5.2; 3.0-7.7 |
Sum 10.3 h (6-15); Qwen + OLMo only 5.1 h (3.0-7.5). Excludes `items` (CPU, sandbox; 0.3-1 h per model, UNVERIFIED),
model loads, and swapping. All figures are estimates, not measurements.
DESIGN_EFFECT_MAP.md:9 says EXPLORE cards are capped at 2 h on the Mac: moving these units needs a ruling.

## 4. Code and config changes
effect_map.py changes REQUIRED: none. Its sha stays 3deb685b.
| item | where | status |
|---|---|---|
| device selection | effect_map.py:722-724, 743 | picks MPS; CPU fallback refused. No change |
| partition / gate name | :186-195, :812-814 | export PARTITION=mac; --pad-gate .../pad_gate_mac_<model>.json. No change |
| hardware record | :760 (SLURM_JOB_PARTITION only), :763-764 (CUDA only) | partition and gpu record None; device=mps, host recorded. Either set SLURM_JOB_PARTITION=mac (also satisfies :188; job_id at :725/:762 stays unset) or disclose. No sha change |
| fit check | cloud/delta/effect_map_fit.py:main (torch.cuda.get_device_properties) | CUDA only, not called by effect_map.py. Optional Mac guard in the runner spec or a new helper; no sha change |
| bf16 on MPS | :733, :751 | exercised for Qwen3-4B only (older sha). OLMo / Gemma on MPS untested; guarded by the prefix_check assert (:693) |
| CUDA-only flags | :729-731 | guarded by `if cuda`. device_map only if more than 1 GPU (:739). No change |
| peak memory | :697-704 | MPS = current driver allocation, not a true peak |
| env | :721 | PYTORCH_ENABLE_MPS_FALLBACK must be unset |
| versions | :720 | transformers 5.8.1 OK. Local torch 2.16.0, numpy 2.5.5 (Delta: 2.8.0+cu128, 2.2.6): disclose |
| gen seeding | :977 | torch.manual_seed per task seeds MPS. LOG.md:1068 records MPS sampling deterministic (324/324, B8'-1; a different script) |
| time limit | --max-minutes | omit on the Mac: scripts/runner.py would mark exit 75 as failed |

Sampling note: MPS and CUDA RNG streams differ, so natural bugs differ from what Delta would draw. That is fine as the
single first run per model, but keep each model's gen -> items -> run on one machine. parts_<model>/head.json does not
record the device (:966-974), so resuming from Delta-made parts would mix silently. Start from an empty directory.
Also needed outside the script:
- Comment the moved gen_/run_ units out of the live $W/streams/em_a100.queue to avoid double runs (repo copy of
  em_a100.env is ENABLED=0; live Delta state UNVERIFIED).
- Keep all runs under one results root for `analyze` (same script sha and pad_to_max are enforced, :1678-1688).
- results/cloud/effect_map/gen/ and */parts/ are git-ignored; items, CSVs and gate files are not.

### Runner spec (queue/held/<id>.json, then pending/)
Three jobs per model: gen (gpu true) -> items (gpu false) -> run (gpu true), chained by deps. Pin every src/data file
with `shasum -a 256 -c` as in queue/done/effect_map_dryrun_mac.json, using CURRENT shas. Commands (M = model key):
  gen:   OMP_NUM_THREADS=2 nice -n 15 .venv/bin/python -B src/effect_map.py gen --model M --out results/cloud/effect_map/gen
  items: nice -n 15 .venv/bin/python -B src/effect_map.py items --model M --gen results/cloud/effect_map/gen/M.jsonl --out results/cloud/effect_map/items/M.json
  run:   PARTITION=mac SLURM_JOB_PARTITION=mac OMP_NUM_THREADS=2 nice -n 15 .venv/bin/python -B src/effect_map.py run --model M --out results/cloud/effect_map/M --natural results/cloud/effect_map/items/M.json --pad-gate results/cloud/effect_map/pad_gate_mac_M.json
The gate runs rows_check per model before scoring. If it disallows mixing, every batch pads to the largest (more time and
memory). expect: the .jsonl; the items json; the csv + meta.json.

## 5. Recommendation
1. Qwen3-4B now: no download, about 1.7 h (1.0-2.5). Blocks: held/pins spec, ruling on the 2 h Mac cap, Delta de-dup.
2. OLMo-2-7B next: about 3.4 h (2.0-5.0). Blocks: 13.59 GiB download (main to get/record approval; why it helps: a non-anchor
   7B family for the lenience row); memory risk on long 45-row batches. Run it with the Mac otherwise idle and watch swap;
   gen (about 15 GiB) is safe.
3. Gemma-3-12B: leave on Delta (A100 fit check, A40 fallback). Mac blocks: gated licence + token, 22.70 GiB download,
   about 28 of 28.08 GiB, MPS untested, about 5.2 h.
Queue was empty in pending/ and running/ at time of check.
