# Multi-model own-turn test (E4d style): cost projection

Written 2026-12-23. Cost only: nothing was built, run on a model, submitted, committed or written on Delta. Delta was read
over ssh; a tokenizer-only Python process ran on the login node (-B, no files written). papers/ not opened.

Design costed: W = 17 (E4d wording ids 4-20), 81 HumanEval+ test tasks, bugged code only, batch 1, unpadded, first-token LD.
6 arms = 8,262 prompts per model; only the arms each template can render are costed.

## Recommendation
- **Models (4):** Gemma-4-31B-it (842da379), OLMo-2-7B (470b1fba), Mistral-Small-24B (8f4e4ef3), Gemma-3-12B (96b6f1ec).
  All four are already on Delta. Three new developer families (Google, AI2, Mistral); the two Gemmas count as one.
- **Precision and queue:** fp32 on A40, gpuA40x4 batch queue.
- **Total: about 6.8 charged GPU-h (5.8-9.5).** Suggested cap 14 (2x, covers one failed or repeated run).
  Same set in bf16: 1.35 (1.1-1.7). Interactive queue: double either figure.
- **3-model cut:** drop Gemma-3-12B (saves 0.5 fp32; the other three are three families).

## Read before preregistering
1. **own - user, half of E4d's reading, exists only on Gemma-4-31B** among the four. own - filler exists on all four, so it
   should be the preregistered cross-model contrast, with own - merged beside it.
2. **fp32 does not by itself give rung 1.** WARRANT.md rung 1 needs prereg + freeze, *fresh held-out items*, fp32, an
   independent reimplementation and a planted control. The 81 tasks were already used in E4b-E4d, so on these items the
   result stays below rung 1, and rung 2 (rung 1 plus 2 other families) is not reached either. A rung-1 claim needs new
   items (not costed; GPU cost would scale with token count). Qwen3-8B / Llama-3.1-8B bf16 E4d runs are also not fp32.
3. New code is needed: explore_e4d.py supports only llama / qwen (pins, renders, head, single GPU, no resume).

## Cost table
Charged = wall h x GPUs x rate. Rates (scontrol TRESBillingWeights): A40 batch 0.5, A40 interactive 1.0, A100x4 batch 1.0,
A100x4 interactive 2.0 (with --mem <= 60G and <= 8 CPUs per GPU). Hours include model load (5-10 min). Ranges are
fast-slow. Charged column = batch queue.

| Model | dtype | GPU x n | prompts | tokens | est. tok/s | hours | charged GPU-h | interactive |
|---|---|---|---|---|---|---|---|---|
| Gemma-3-12B | bf16 | A40 x1 | 4,131 | 1,004,412 | 2,354 | 0.22 (0.18-0.27) | 0.11 (0.09-0.13) | 0.22 |
| Gemma-3-12B | bf16 | A100 x1 | 4,131 | 1,004,412 | 4,002 | 0.17 (0.14-0.23) | 0.17 (0.14-0.23) | 0.34 |
| Gemma-3-12B | fp32 | A40 x2 | 4,131 | 1,004,412 | 673 | 0.51 (0.45-0.69) | 0.51 (0.45-0.69) | 1.03 |
| Gemma-3-12B | fp32 | A100 x2 | 4,131 | 1,004,412 | 370 | 0.85 (0.68-1.29) | 1.71 (1.35-2.57) | 3.42 |
| OLMo-2-7B | bf16 | A40 x1 | 8,262 | 2,138,799 | 3,932 | 0.23 (0.19-0.29) | 0.12 (0.09-0.15) | 0.23 |
| OLMo-2-7B | bf16 | A100 x1 | 8,262 | 2,138,799 | 6,684 | 0.17 (0.13-0.24) | 0.17 (0.13-0.24) | 0.34 |
| OLMo-2-7B | fp32 | A40 x1 | 8,262 | 2,138,799 | 1,123 | 0.61 (0.52-0.84) | 0.30 (0.26-0.42) | 0.61 |
| OLMo-2-7B | fp32 | A100 x1 | 8,262 | 2,138,799 | 618 | 1.04 (0.81-1.59) | 1.04 (0.81-1.59) | 2.08 |
| Mistral-Small-24B | bf16 | A40 x2 | 4,131 | 899,469 | 1,218 | 0.33 (0.26-0.41) | 0.33 (0.26-0.41) | 0.65 |
| Mistral-Small-24B | bf16 | A100 x2 | 4,131 | 899,469 | 2,070 | 0.24 (0.19-0.34) | 0.48 (0.38-0.68) | 0.96 |
| Mistral-Small-24B | fp32 | A40 x3 | 4,131 | 899,469 | 348 | 0.84 (0.72-1.15) | 1.26 (1.08-1.72) | 2.51 |
| Mistral-Small-24B | fp32 | A100 x3 | 4,131 | 899,469 | 191 | 1.43 (1.12-2.17) | 4.28 (3.35-6.52) | 8.55 |
| Gemma-4-31B | bf16 | A40 x2 | 8,262 | 2,081,805 | 918 | 0.80 (0.61-1.05) | 0.80 (0.61-1.05) | 1.60 |
| Gemma-4-31B | bf16 | A100 x2 | 8,262 | 2,081,805 | 1,560 | 0.54 (0.39-0.85) | 1.08 (0.78-1.70) | 2.16 |
| Gemma-4-31B | fp32 | A40 x4 | 8,262 | 2,081,805 | 262 | 2.38 (2.01-3.32) | 4.75 (4.02-6.64) | 9.50 |
| Gemma-4-31B | fp32 | A100 x4 | 8,262 | 2,081,805 | 144 | 4.18 (3.23-6.47) | 16.72 (12.93-25.88) | 33.44 |
| alt: Qwen3-32B | bf16 | A40 x2 | 8,262 | 1,903,893 | 876 | 0.77 (0.59-1.02) | 0.77 (0.59-1.02) | 1.55 |
| alt: Qwen3-32B | bf16 | A100 x2 | 8,262 | 1,903,893 | 1,489 | 0.53 (0.38-0.82) | 1.05 (0.76-1.64) | 2.10 |
| alt: Qwen3-32B | fp32 | A40 x4 | 8,262 | 1,903,893 | 250 | 2.28 (1.93-3.19) | 4.57 (3.86-6.38) | 9.13 |
| alt: Qwen3-32B | fp32 | A100 x4 | 8,262 | 1,903,893 | 138 | 4.01 (3.10-6.21) | 16.05 (12.42-24.83) | 32.09 |
| alt: Gemma-3-27B | bf16 | A40 x2 | 4,131 | 1,004,412 | 1,046 | 0.42 (0.34-0.52) | 0.42 (0.34-0.52) | 0.83 |
| alt: Gemma-3-27B | bf16 | A100 x2 | 4,131 | 1,004,412 | 1,779 | 0.31 (0.24-0.44) | 0.61 (0.49-0.87) | 1.23 |
| alt: Gemma-3-27B | fp32 | A40 x3 | 4,131 | 1,004,412 | 299 | 1.08 (0.93-1.48) | 1.62 (1.39-2.22) | 3.25 |
| alt: Gemma-3-27B | fp32 | A100 x3 | 4,131 | 1,004,412 | 164 | 1.85 (1.45-2.82) | 5.54 (4.34-8.45) | 11.08 |

| Recommended 4, total | A40 charged (batch) | A100 charged (batch) |
|---|---|---|
| fp32 | 6.83 (5.8-9.5) | 23.8 (18-37) |
| bf16 | 1.35 (1.1-1.7) | 1.9 (1.4-2.9) |

## Availability, licence, arms
| Model | on Delta | gated / licence (HF API, no token) | weights (safetensors) | arms run | N/A |
|---|---|---|---|---|---|
| Gemma-3-12B-it | yes, 5/5 shards | manual gate; Gemma terms (access evidently granted: files are there) | 24.4 GB | own, merged, filler | user, empty (template enforces alternation); system (no system turn). Contrasts: own-filler, own-merged |
| OLMo-2-1124-7B-Instruct | yes, 3/3 (also cached on the Mac) | open; Apache-2.0 | 14.6 GB | all 6 | own-user and own-system (own turn carries an extra EOS: two-token difference); merged-user too under the effect-map rule. user-system is one token. own-filler, own-merged, own-empty stay |
| Mistral-Small-24B-2501 | yes, 10/10 (plus a duplicate 47 GB consolidated file) | open; Apache-2.0 | 47.1 GB | own, merged, filler | user and empty (consecutive user turns merge; token totals identical to merged); system renders but differs by [SYSTEM_PROMPT] delimiters and </s>, so own-system is N/A. own-user N/A |
| Gemma-4-31B-it | yes, 2/2 (58 GiB; 31.27B params, BF16) | **not gated; Apache-2.0** | 62.5 GB | all 6 | none. user/own/system are one-token role swaps (checked on one cell) |
| alt: Qwen3-32B | **tokenizer only** (download needed; NVMe 128 GB free) | open; Apache-2.0 | 65.5 GB | all 6 | none (one-token swaps). Same family as E4d's Qwen |
| alt: Gemma-3-27B-it | yes, 12/12 | manual gate; Gemma terms | 54.9 GB | own, merged, filler | as Gemma-3-12B |

- "Gemma-4-31B" exists under the exact HF id google/gemma-4-31B-it (sha 842da379, equal to the Delta snapshot).
- Recommended set needs **no download**.
- The one-token swap for Mistral-Small and OLMo: not OK for own vs user (nor own vs system). Do not edit the template to force it.

## Tokens (exact, not scaled by ratio)
Prompts were built with E4d / E4c's message functions and tokenized with each model's own tokenizer from the Delta cache.
Check: Qwen3-8B 6 arms = 1,903,893 tokens, against half of E4d's 3,802,380 (correct + bug). Mean per prompt: Gemma-3 about
243, OLMo about 259, Mistral-Small about 218, Gemma-4 about 252, Qwen about 230; longest 633.

## Throughput assumptions (the weak part)
- **Measured:** Mac MPS bf16 batch 1: E4d Qwen 5,758 s for 3,802,380 tokens (1.514 ms/token). Delta A40 8B **batched**:
  fp32 sdpa about 1,190 tok/s (phase-0 diagnostic rate, 300,462 tokens / 252 s); P1 fp32 chunk 25601892 about the same
  (about 35.6 of 180 groups in about 2,950 s, group tokens averaged); bf16 / fp32 time ratio 58 s vs 252-257 s = 4.3x.
- **Not measured:** any batch-1 rate on Delta, any A100 rate, any model other than 8B.
- **Assumed batch-1 A40 8B-equivalent:** fp32 1,000 tok/s (700-1,200); bf16 3,500 (2,500-5,000; below the batched 5,100
  because a small batch-1 forward is latency-bound).
- **Scaling:** time per token proportional to parameter count. Multi-GPU is a layer split, so no speed-up: n GPUs cost n times.
- **A100-40 relative to A40:** fp32 0.55x (lower FP32 peak, no TF32 by default), bf16 1.7x. From spec sheets recalled from
  memory, UNVERIFIED. On this basis A40 is cheaper in every cell, and much cheaper in fp32.
- **GPU counts** (weights at 2 or 4 bytes/param, A40 about 45 GiB usable, A100 about 39 GiB): fp32 Gemma-3-12B 45 GiB needs 2;
  Mistral 88 GiB needs 3; Gemma-4 117 GiB needs 4. Multi-GPU needs accelerate (venv_c; transformers there has gemma4).
- Before the full run, time one wording per model and rescale.

## bf16 or fp32
fp32. WARRANT requires it for rung 1, the premium is about 5.5 charged GPU-h against a balance of 2,970, and bf16 LD on
this project moves with batch shape and flips boundary verdicts (phase-0 diagnostic). bf16 is only worth it for an
exploratory screen. fp32 caveat: LDs are not numerically comparable with E4d's bf16 Mac runs; compare contrasts.

## Budget and caps
- Delta balance bkfk-delta-gpu: 2,970 of 3,000 h (`accounts`, 2026-12-23).
- **No $W/streams/global.env is deployed** (checked), so no cumulative cap is enforced on Delta now. Repo templates say
  GLOBAL_CAP_GPUH_em=40 and _f1=46. A new stream needs its own prefix cap line (e.g. GLOBAL_CAP_GPUH_own=14).

## Earliest start
- Drain state (10:53 CST / 11:53 EST): gpuA40x4 52-53 of 100 nodes draining ("Reboot ASAP", set 2026-12-22 about 13:20),
  flagged; gpuA100x4 30-31 of 100, not flagged.
- Probe: s1pilot job 25611886 (A40 interactive), submitted 09:07 CST, still PENDING (Priority) at 10:59, no start estimate.
- A40 batch: 5,571 jobs pending; of those with an estimate the median is 2026-12-24 about 11:30 CST. A100 batch: 26,061
  pending. A40 interactive: 57 pending, first estimates for other users 11:05-13:40 today.
- **Judgement (guess):** batch A40 jobs submitted today would start in about 1-2 days. The reboot drain should be over by
  about 12-24 afternoon (batch wall limit is 48 h). Interactive could start the same day but costs 2x, has a 1 h limit
  (Gemma-4 fp32 needs about 2.4 h, so it needs per-wording resume) and shares a one-job-per-user slot with the flagship.
- The queue is probably not the first gate: code, tests, prereg and G3 do not exist yet.

## Unverified
- Gemma-4 verdict first-token ids under its no-think prompt (other three are in results/effect_map_check/).
- Gemma-4 and Gemma-3 multimodal classes need their own final-norm / head path (explore_e4d uses model.model).
- GPU-memory fit is arithmetic, not a load test. Gemma-3-12B fp32 on a single A40 might fit as text-only (about 44 GiB); not assumed.
- Free option outside Delta: OLMo-2-7B bf16 batch 1 on the Mac (about 50 min at the E4d rate); not fp32-comparable.
