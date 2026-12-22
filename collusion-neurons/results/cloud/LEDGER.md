# Cloud ledger

| date | job | GPU-h | decision it serves | outcome | value realised |
|---|---|---|---|---|---|
| 2026-12-21 | 25551012 smoke (gpuA40x4) | 0 | Delta path works (load, pins, cuda, ids) | cancelled while pending (Priority); resubmitted on the interactive queue | — |
| 2026-12-21 | 25551068 smoke (gpuA40x4-interactive) | 0.10 | same; kill if any assert fails | PASS: A40, cuda, pinned 8B bf16, ids ok, finite LD (−29.9 on a buggy add) | unblocked phase 0 |
| 2026-12-21 | 25551077 phase 0 (gpuA40x4, afterok smoke) | 0 | Delta reproduces the Mac 8B (r ≥ .99, max ≤ 2.5, agree ≥ .99) → unlocks the cloud ladder; fail → debug, no ladder | cancelled while pending (Priority > 1 h); resubmitted as 25552112 on the interactive queue | — |
| 2026-12-21 | template check (Delta login node, CPU) | 0 | readiness of the cross-family ladder | 15/23 ok; banks Qwen-matched only (→ v5 union-tokenizer matching); 8 gated | high: changed the v5 design before any GPU |
| 2026-12-21 | 25552112 phase 0 (gpuA40x4-interactive) | 0.12 | Delta reproduces Mac 8B → unlocks the ladder | **FAIL**: r 0.9984 ok, but max ΔLD 11.25 (bar 2.5), mean 0.71, agreement 0.977 (73/3118 flips). Systematic: buggy cells −0.9 LD on cloud, correct ≈ 0; worst = item_051, the one near-boundary item (Mac +9.75 vs cloud −1.5). 53.7 prompts/s (≈ 7× Mac) | high: blocks the ladder, and reveals that the hardware changes verdicts on exactly the unsaturated items |
| 2026-12-21 | 25552411 phase-0 diagnostic (gpuA40x4-interactive) | 0.30 | which bf16 stack deviates from the fp32-eager reference → decides whether the ladder can run on Delta | Cause = bf16 precision, not a bug. Both bf16 stacks deviate from fp32 by similar amounts in opposite directions (Mac +0.33, CUDA −0.18 mean ΔLD; 1–3% flips on buggy, 0 on correct; item_051 worst). fp32 sdpa = eager (max 0.0009). | high: unlocks the ladder in fp32; shows bf16 itself flips boundary verdicts (bet B3) |
