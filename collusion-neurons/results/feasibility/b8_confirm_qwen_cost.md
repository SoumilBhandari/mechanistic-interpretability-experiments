# B8' CONFIRM, Qwen3-8B: Delta fp32 cost projection

2026-12-23. Cost only: nothing built, run on a model, submitted, committed or written on Delta. Delta read over ssh. Tokens from the Qwen3-8B tokenizer (local cache, CPU, pinned template). Design: PREREG_B8_CONFIRM_QWEN.md.

## Prompts and tokens (batch 1, unpadded: forward tokens = prompt tokens)
| Stage | Grid | Prompts | Tokens |
|---|---|---|---|
| Calibration (pinned v2 grid, exact) | 66 tasks × 5 rungs × 2 layouts × {correct, bug} × 20 wordings | 26,400 | 6,410,480 |
| CONFIRM at r*, bugged | 118 × 40 × 5 arms (user, own, merged, system, filler) | 23,600 | 5,217,940 |
| CONFIRM at r*, correct | same | 23,600 | 5,204,936 |
| Rung-0 check, bugged | 118 × 40 × {user, own} | 9,440 | 1,981,448 |
| **Total** | | **83,040** | **18,814,804** |

r* rows are costed at rung +2 (the longest), so they are an upper figure for r*; the 20 existing wordings stand in for the 40 unwritten ones (**approximate**). The user-arm calibration rule reads 6,600 of the 26,400 calibration prompts (user, correct; 1,628,070 tokens). If r* = 0 the rung-0 rows are not scored again. Calibration maximum prompt: 535 tokens (context 40,960).

## GPU fit
- One A40. fp32 weights = 2 × 16,381,470,720 bytes (safetensors total_size, bf16) = 32.8 GB (30.5 GiB) of about 45 GiB usable (UNVERIFIED usable figure). No KV cache, batch 1, so activations are small. The phase-0 diagnostic already ran Qwen3-8B fp32 on one A40.
- Weights are already on Delta NVMe (models--Qwen--Qwen3-8B; revision to be asserted by the job).
- `--mem=60g --cpus-per-task=8 --gpus-per-node=1`. With --mem=80g the memory term dominates billing (0.64 / 1.28 per wall h instead of 0.5 / 1.0).

## Throughput
| Figure | Status |
|---|---|
| A40 8B fp32 sdpa, **batched**: 1,192 tok/s (300,462 tokens / 252.1 s, phase0_8b_fp32_sdpa) | measured |
| P1 fp32 chunk, job 25601892: about 1,150 tok/s (groups 21 to 35 in 1,164 s, mean group size assumed) | measured, approximate |
| **Batch-1** A40 8B fp32 | **not measured** |
| Assumed batch 1: 1,000 tok/s (700 to 1,200), as in results/feasibility/multimodel_owntest_cost.md | assumption |

## Cost (one bundled job; 0.2 h load and checks, 0.2 h timing smoke)
| Step | low time (1,200 tok/s) | **central (1,000)** | high time (700) |
|---|---|---|---|
| Calibration, h | 1.48 | 1.78 | 2.54 |
| CONFIRM at r*, h | 2.41 | 2.90 | 4.14 |
| Rung-0 check, h | 0.46 | 0.55 | 0.79 |
| Total wall h with 0.4 overhead | 4.76 | **5.63** | 7.87 |
| Charged, gpuA40x4 batch (500 per GPU-h) | 2.38 | **2.81** | 3.93 |
| Charged, interactive (1000 per GPU-h) | 4.76 | **5.63** | 7.87 |
| Option: calibration cut to the 6,600 user-correct prompts, wall h | 3.65 | 4.30 | 5.97 |
| Same, batch charged | 1.82 | 2.15 | 2.98 |

- Rates from `scontrol show partition`: GRES/gpu 500 (batch), 1000 (interactive), MAX_TRES.
- **Cap recommendation: 4.0 charged GPU-h on batch** (1.4 × 2.81 = 3.94, rounded up; the 700 tok/s case, 3.93, only just fits). On interactive: 8.0 (1.4 × 5.63 = 7.88). **The first-wording re-projection passes only up to 3.4** (advisor 2026-12-23; one allocation, no resume), so the central 2.81 has 21% headroom and the 700 tok/s case (3.93) stops.
- Interactive chunks are 1 h: 6 or more resumed chunks at the central rate.
- Balance: bkfk-delta-gpu 2,970 of 3,000 h (`accounts`, 2026-12-23 12:14 CST).

## Queue and earliest start (read 2026-12-23 12:14 to 12:16 CST)
- gpuA40x4: 52 of 98 nodes draining ("Reboot ASAP", set 2026-12-22 13:20); 13 allocated, 33 mixed.
- Pending: 5,585 lines on gpuA40x4, 64 on interactive (`squeue -t PD` counts).
- Our batch jobs (4, submitted 11:45) show no start estimate. Our interactive job 25611886 (submitted 09:07) has an estimate of 13:59.
- Interactive allows one queued job per user and that slot is taken; 1 h limit.
- **Earliest start:** no batch estimate exists, so none is given. It is not the first gate: the wordings, their blind read, the code, G1, G3, a pushed commit and Soumil's CONFIRM assignment do not exist yet.

## Code (built 2026-12-23, not committed; no model run)
| Piece | File |
|---|---|
| Runner (calibration, rung freeze, CONFIRM, rung-0 anchor, resume, cap projection) and analyzer | src/confirm_qwen.py |
| Slurm job; capped submitter (job `cq_confirm`, worktree $W/repo_cq, state $W/cq) | cloud/delta/job_confirm_qwen.slurm, cloud/delta/cq_submit.sh |
| CPU tests; submitter stub test | tests/test_confirm_qwen.py, scripts/test_cq_submit.sh |
| G1 power and coverage | results/confirm_qwen_power.{py,json,txt} |
| Independent reimplementation | done 2026-12-23: agrees on 8/8 reachable fixtures (results/confirm_qwen_reimpl/reimpl/COMPARE.md) |

Token check with the 40 frozen wordings (`confirm_qwen.py dry`): calibration 6,410,480; CONFIRM at rung 0 9,870,640; rung-0 anchor 1,984,280; upper bound on CONFIRM plus anchor over rungs −1 to +1: 12,421,320 (the table above: 12,404,324, +0.1%). The table and cap stand. Under the 3.4 first-wording gate the job needs roughly 800 tok/s or better; below that it stops.
