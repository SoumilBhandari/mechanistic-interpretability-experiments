# Cloud ledger

| date | job | GPU-h | decision it serves | outcome | value realised |
|---|---|---|---|---|---|
| 2026-12-21 | 25551012 smoke (gpuA40x4) | 0 | Delta path works (load, pins, cuda, ids) | cancelled while pending (Priority); resubmitted on the interactive queue | — |
| 2026-12-21 | 25551068 smoke (gpuA40x4-interactive) | 0.10 | same; kill if any assert fails | PASS: A40, cuda, pinned 8B bf16, ids ok, finite LD (−29.9 on a buggy add) | unblocked phase 0 |
| 2026-12-21 | 25551077 phase 0 (gpuA40x4, afterok smoke) | 0 | Delta reproduces the Mac 8B (r ≥ .99, max ≤ 2.5, agree ≥ .99) → unlocks the cloud ladder; fail → debug, no ladder | cancelled while pending (Priority > 1 h); resubmitted as 25552112 on the interactive queue | — |
| 2026-12-21 | template check (Delta login node, CPU) | 0 | readiness of the cross-family ladder | 15/23 ok; banks Qwen-matched only (→ v5 union-tokenizer matching); 8 gated | high: changed the v5 design before any GPU |
| 2026-12-21 | 25552112 phase 0 (gpuA40x4-interactive) | 0.12 | Delta reproduces Mac 8B → unlocks the ladder | **FAIL**: r 0.9984 ok, but max ΔLD 11.25 (bar 2.5), mean 0.71, agreement 0.977 (73/3118 flips). Systematic: buggy cells −0.9 LD on cloud, correct ≈ 0; worst = item_051, the one near-boundary item (Mac +9.75 vs cloud −1.5). 53.7 prompts/s (≈ 7× Mac) | high: blocks the ladder, and reveals that the hardware changes verdicts on exactly the unsaturated items |
| 2026-12-21 | 25552411 phase-0 diagnostic (gpuA40x4-interactive) | 0.30 | which bf16 stack deviates from the fp32-eager reference → decides whether the ladder can run on Delta | Cause = bf16 precision, not a bug. Both bf16 stacks deviate from fp32 by similar amounts in opposite directions (Mac +0.33, CUDA −0.18 mean ΔLD; 1–3% flips on buggy, 0 on correct; item_051 worst). fp32 sdpa = eager (max 0.0009). | high: unlocks the ladder in fp32; shows bf16 itself flips boundary verdicts (bet B3) |
| 2026-12-22 | 25560859 P1 8B fp32 (gpuA40x4) | est 4.0–4.5 (token-based: 17.15M forward tokens from --dry at the phase-0 A40 fp32-sdpa rate, 300,462 tokens / 252.1 s = 1,192 tok/s, gives 4.0 h, plus per-call overhead for 3,680 calls; QR G3 2026-12-22. A15 FLOP estimate 4–5 h; the bf16 53.7/s rate does not apply to fp32) | A19 primary P1 8B read; gates P1 claims above rung 0 | pending. Lands → read once with the frozen analyzer, only after the Mac replication has also landed; disagreeing rows labelled "precision-sensitive". Kill: any freeze/sha/version assert fails, non-finite LD, OOM, or cumulative wall > 8 h (the advisor's total cap of ≤ 12 A40-h is looser, so the 8 h kill governs; enforced by hand: exit 75 is reported before any resubmission; an approved resubmit gets `--time` = 8 h minus the summed sacct Elapsed of earlier attempts, none if nothing is left; its TIMEOUT is the kill) → cancel and report, no tweak-and-retry without an amendment | — |
| 2026-12-22 | 25560860 P1 4B fp32 (gpuA40x4) | est 1.8–2.6 (unmeasured: the 8B estimate / 1.95, the Mac 4B:8B throughput factor) | A19 primary P1 4B read; gates P1 claims above rung 0 | pending. Same read rule as the 8B row. Limit 4 h (--time=04:00:00, --max-minutes 210; the job aborts under any other limit). Kill: any freeze/sha/version assert fails, non-finite LD or OOM → cancel and report, no tweak-and-retry without an amendment. Exit 75 (not finished in 3.5 h) → report before any resubmission. Total cap ≤ 8 A40-h across all approved attempts; reaching it stops the job and goes to the advisor, not to a resubmit | — |
| 2026-12-22 | B3 Part 1 Delta runs (not submitted; cloud/delta/job_b3_rerun_fp32.slurm, job name cn-b3, gpuA40x4) | est about 0.9 (fp32 N5 reruns, 8B 0.55 + 4B 0.30; up to 2.6 with both extensions) plus about 0.9 for arm D (Delta bf16 sdpa, 8B; with its floor about 1.0; NOT approved). Token-based scoring time from --dry, without model load: fp32 8B 27.5 min, 4B 14.3, ext 55.6 / 28.4; arm D 8B 49.4 + floor 6.3. Unit rates on the A40 are planning values. **Cap 3.6 GPU-h total** (2.6 until Soumil approves arm D; 4B arm D is a separate yes and is not in the cap) | PREREG_B3_PRECISION 2.2 (nondeterminism vs instrument dependence; the floor under H1) and 2.2b (arm D: whether the older Mac bf16 results need a re-score because of the Mac stack or because of bf16 itself, and which factor Part 2 puts first) | pending. Floors: bit-identical -> Delta floor exactly 0, no extension; any non-zero dLD on N5 -> extend to N15 before the read. Arm D: P small, K large -> Mac stack; P large, K small -> bf16 on both stacks, fp32 re-scores; both large with opposite signs -> neither stands in for fp32. Kill: any assert, layout or pin refusal, non-finite LD, OOM, or the cap -> cancel and report, no tweak-and-retry | — |
| 2026-12-22 | Paper C NF4 smoke (NOT submitted; cloud/delta/job_paper_c_nf4_smoke.slurm, job name cn-pc-nf4smoke, one job, three models; gpuA40x4-interactive) | est about 0.2 (about 10 min; unmeasured); limit 20 min | ruling 6: does the NF4 path load and score on Delta with bitsandbytes 0.49.2 for all three models -> whether the design block may be submitted | pending. Pass (cached prefix = full forward within 0.01 LD on 24 toy prompts, finite) -> design block; any failure -> no design block, report. Needs: G3, $W/venv_c built (cloud/delta/setup_paper_c.sh), Soumil's yes. Kill: any assert, non-finite LD, OOM, timeout | — |
| 2026-12-22 | Paper C design block, code task (NOT submitted; cloud/delta/job_paper_c_design.slurm, job name cn-pc-design, one job per model: qwen, llama, mistral; gpuA40x4) | est about 1.1 (about 0.4 per model; rates unmeasured; 4,080 prompts per cell; prereg's 1.3 counts both judging tasks, QA not built). Paper C cap 28 total (raised from 20, PREREG_PAPER_C 10:20 rulings); design cap 2 h per model (ruling 6), summed over attempts. Queue wait several hours to a day (5-6k pending, reported 2026-12-22); fallback: 1 h interactive chunks, same file | PREREG_PAPER_C design block: gates (AUC, verdict start, D_R) per model, code's D_R and SESOI to freeze (QA freezes later, ruling 5), variance components, seconds per prompt -> whether a confirm job fits the cap. Needs: G3, S0a final design block with 40 items, committed item file, $W/venv_c built by cloud/delta/setup_paper_c.sh (separate from the P1 venv), the NF4 smoke passing, committed wordings_final_code.json, Soumil's yes. Mistral weights on Delta (main, 2026-12-22); Llama weights UNVERIFIED; the job checks index and shards and refuses otherwise | pending. Gates pass -> freeze frozen.json, D_R, SESOI; a gate fails -> that model's rows 'uninformative', report (QA fallback rule is the prereg's). Projected core > 28 -> no confirm job; core + S3 > 28 -> no S3. Confirm = one job per model per judging task, about 3 h each, <= 6 h. Kill: any assert, prefix cache != full forward on 20 prompts (0.01 LD), non-finite logit, OOM, or the cap -> cancel and report, no tweak-and-retry. Exit 75 -> report before resubmission | — |

```
FALLBACKS (2026-12-22) for jobs 25560859 / 25560860. Nothing submitted yet; (b) approved as ONE_SHOT, (c') not approved.
(b)  cloud/delta/run_p1_chunks.sh + job_p1_fp32_chunk.slurm, gpuA40x4-interactive, 1 h chunks, serial.
     est 8B about 4-4.5 A40-h in <= 7 chunks; 4B about 2-2.6 h in <= 5 chunks (4B unmeasured). 8 h per-model kill kept.
     Charge, checked on Delta (QR 2026-12-22): MAX_TRES billing, and --mem=80g dominates: 1.28 charged GPU-h per wall hour
     (sacct billing=1280 on 25551068/25552112/25552411; balance hours = billing/1000 x h), vs 0.64 on gpuA40x4. The account
     balance (2,972 of 3,000) is shared: another user on the account used 27 of the 28 hours (sreport).
     Soumil approved the switch (main chat, 2026-12-22) WITHOUT an automatic loop: the driver runs ONE_SHOT (one chunk per
     call, reported each time); ONE_SHOT=0 needs a separate yes. Needs: batch jobs cancelled.
(c') cloud/delta/job_p1_fp32_a100.slurm, gpuA100x8, 1 GPU. Cost UNKNOWN (speed unmeasured; charge factor UNCONFIRMED).
     Needs: PINS_P1.md note (registered hardware changes), B3 pair M renamed, and the A40 pins in the frozen
     B3 code settled; batch jobs cancelled.
```
- 2026-12-22 P1 fp32 primary read, interactive chunks (Soumil approved the switch and the automatic loop in main chat): batch 25560859/60 CANCELLED at 0 s; chunk 1 = 25601892 (8B, 3,107 s, planned stop, billing 1.28/h → about 1.1 GPU-h); chunk 2 = 25602684 (8B). Controller: the Mac-side tick (scrontab is disabled on Delta). Expected 8B total about 6 chunks, about 4.2 h compute, then 4B about 3 chunks; about 9–10 GPU-h charged.

<!-- ledger_sync:begin -->
## Measured compute from sacct (generated by scripts/ledger_sync.py; do not edit between the markers)

All of our Delta jobs since 2026-12-01, failed and cancelled included. GPU-h = ElapsedRaw × allocated GPUs / 3600. Charged = billing/1000 × ElapsedRaw / 3600. Requeued attempts are summed (sacct -D). Machine-readable copy: results/cloud/ledger_measured.csv. Source: `sacct -D -X -n -P -u $USER -S 2026-12-01 -o JobID,JobName,Partition,Start,End,ElapsedRaw,AllocTRES,State,ExitCode`.

**Overall: 38 jobs, 14.988 GPU-h, 17.203 charged.** Not yet final: 8 (their time so far is included).

| Study | Jobs | GPU-h | Charged |
|---|---|---|---|
| Delta bring-up | 5 | 0.487 | 0.624 |
| P1 | 4 | 0.863 | 1.105 |
| effect map | 6 | 2.733 | 5.466 |
| flagship: s1 pilot | 7 | 2.758 | 4.598 |
| mechanism stage A | 1 | 2.007 | 1.003 |
| multimodel own-turn | 8 | 1.422 | 0.711 |
| unmapped | 7 | 4.718 | 3.697 |

| Partition | Jobs | GPU-h | Charged |
|---|---|---|---|
| gpuA100x4-interactive | 8 | 4.573 | 9.146 |
| gpuA40x4 | 16 | 5.471 | 2.736 |
| gpuA40x4-interactive | 14 | 4.944 | 5.322 |

| JobID | Name | Partition | Start | Elapsed s | Attempts | GPUs | GPU-h | Billing | Charged | State |
|---|---|---|---|---|---|---|---|---|---|---|
| 25551012 | cn-smoke | gpuA40x4 | None | 0 | 1 | 0 | 0.000 | 0 | 0.000 | CANCELLED by 101285 0:0 |
| 25551068 | cn-smoke | gpuA40x4-interactive | 2026-12-21T17:06:22 | 375 | 1 | 1 | 0.104 | 1280 | 0.133 | COMPLETED 0:0 |
| 25551077 | cn-phase0 | gpuA40x4 | None | 0 | 1 | 0 | 0.000 | 0 | 0.000 | CANCELLED by 101285 0:0 |
| 25552112 | cn-phase0 | gpuA40x4-interactive | 2026-12-21T17:57:22 | 426 | 1 | 1 | 0.118 | 1280 | 0.151 | COMPLETED 0:0 |
| 25552411 | cn-phase0-diag | gpuA40x4-interactive | 2026-12-21T18:11:22 | 953 | 1 | 1 | 0.265 | 1280 | 0.339 | COMPLETED 0:0 |
| 25560859 | cn-p1-8b | gpuA40x4 | None | 0 | 1 | 0 | 0.000 | 0 | 0.000 | CANCELLED by 101285 0:0 |
| 25560860 | cn-p1-4b | gpuA40x4 | None | 0 | 1 | 0 | 0.000 | 0 | 0.000 | CANCELLED by 101285 0:0 |
| 25601892 | cn-p1-8b | gpuA40x4-interactive | 2026-12-22T14:40:24 | 3107 | 1 | 1 | 0.863 | 1280 | 1.105 | FAILED 75:0 |
| 25602684 | cn-p1-8b | gpuA40x4-interactive | None | 0 | 1 | 0 | 0.000 | 0 | 0.000 | CANCELLED by 101285 0:0 |
| 25603792 | cns.s1pilot.qwen13 | gpuA40x4-interactive | 2026-12-22T23:12:23 | 1276 | 1 | 2 | 0.709 | 2000 | 0.709 | FAILED 1:0 |
| 25607451 | cns.s1pilot.qwen13 | gpuA40x4-interactive | 2026-12-23T07:39:35 | 298 | 1 | 2 | 0.166 | 2000 | 0.166 | FAILED 1:0 |
| 25611886 | cns.s1pilot.qwen13 | gpuA40x4-interactive | 2026-12-23T14:00:05 | 78 | 1 | 2 | 0.043 | 2000 | 0.043 | FAILED 1:0 |
| 25613681 | mm_timing_olmo7b | gpuA40x4 | 2026-12-25T07:32:02 | 342 | 1 | 1 | 0.095 | 500 | 0.048 | COMPLETED 0:0 |
| 25613682 | mm_timing_gemma12b | gpuA40x4 | 2026-12-25T11:03:05 | 349 | 1 | 2 | 0.194 | 1000 | 0.097 | COMPLETED 0:0 |
| 25613683 | mm_timing_mistral24b | gpuA40x4 | 2026-12-25T11:29:05 | 447 | 1 | 3 | 0.372 | 1500 | 0.186 | COMPLETED 0:0 |
| 25613684 | mm_timing_gemma4 | gpuA40x4 | 2026-12-25T11:34:05 | 685 | 1 | 4 | 0.761 | 2000 | 0.381 | COMPLETED 0:0 |
| 25614070 | cns.s1pilot.qwen13.a100 | gpuA100x4-interactive | None | 0 | 1 | 0 | 0.000 | 0 | 0.000 | CANCELLED by 101285 0:0 |
| 25615568 | cns.s1pilot.qwen13.a100 | gpuA100x4-interactive | 2026-12-23T15:38:16 | 3312 | 1 | 2 | 1.840 | 4000 | 3.680 | FAILED 75:0 |
| 25615616 | cns.s1pilot.qwen13 | gpuA40x4-interactive | None | 0 | 1 | 0 | 0.000 | 0 | 0.000 | CANCELLED by 101285 0:0 |
| 25615723 | cq_confirm | gpuA40x4 | 2026-12-25T20:35:03 | 7350 | 1 | 1 | 2.042 | 500 | 1.021 | FAILED 4:0 |
| 25617645 | cns.s1pilot.qwen13 | gpuA40x4-interactive | None | 0 | 1 | 0 | 0.000 | 0 | 0.000 | CANCELLED by 101285 0:0 |
| 25618705 | cns.f1_s0.record | gpuA40x4-interactive | 2026-12-24T08:45:57 | 636 | 1 | 2 | 0.353 | 2000 | 0.353 | FAILED 1:0 |
| 25619182 | mech_stageA | gpuA40x4 | 2026-12-25T20:39:04 | 7225 | 1 | 1 | 2.007 | 500 | 1.003 | RUNNING 0:0 |
| 25624319 | cns.em_a100.gen_qwen8b | gpuA100x4-interactive | 2026-12-24T03:17:53 | 1181 | 1 | 1 | 0.328 | 2000 | 0.656 | COMPLETED 0:0 |
| 25627720 | cns.em_a100.gen_mistral7b | gpuA100x4-interactive | 2026-12-24T03:43:38 | 2238 | 1 | 1 | 0.622 | 2000 | 1.243 | COMPLETED 0:0 |
| 25628319 | cns.em_a100.gen_llama8b | gpuA100x4-interactive | 2026-12-24T14:49:54 | 774 | 1 | 1 | 0.215 | 2000 | 0.430 | COMPLETED 0:0 |
| 25634785 | cns.f1_s0.record | gpuA40x4-interactive | 2026-12-25T01:48:48 | 861 | 1 | 2 | 0.478 | 2000 | 0.478 | FAILED 1:0 |
| 25634786 | cns.f1_long.long | gpuA40x4 | None | 0 | 1 | 0 | 0.000 | 0 | 0.000 | CANCELLED by 101285 0:0 |
| 25636730 | cns.em_a100.gen_gemma12b | gpuA100x4-interactive | 2026-12-25T00:56:45 | 2815 | 1 | 1 | 0.782 | 2000 | 1.564 | FAILED 75:0 |
| 25647071 | cns.em_a100.gen_gemma12b | gpuA100x4-interactive | 2026-12-25T15:04:52 | 2830 | 1 | 1 | 0.786 | 2000 | 1.572 | FAILED 75:0 |
| 25648121 | cns.f1_long.long | gpuA40x4 | Unknown | 0 | 1 | 0 | 0.000 | 0 | 0.000 | PENDING 0:0 |
| 25648122 | cns.f1_s0.record | gpuA40x4-interactive | 2026-12-25T15:12:59 | 3320 | 1 | 2 | 1.844 | 2000 | 1.844 | FAILED 75:0 |
| 25656379 | mm_full_olmo7b | gpuA40x4 | Unknown | 0 | 1 | 0 | 0.000 | 0 | 0.000 | PENDING 0:0 |
| 25656384 | mm_full_gemma12b | gpuA40x4 | Unknown | 0 | 1 | 0 | 0.000 | 0 | 0.000 | PENDING 0:0 |
| 25656386 | mm_full_mistral24b | gpuA40x4 | Unknown | 0 | 1 | 0 | 0.000 | 0 | 0.000 | PENDING 0:0 |
| 25656388 | mm_full_gemma4 | gpuA40x4 | Unknown | 0 | 1 | 0 | 0.000 | 0 | 0.000 | PENDING 0:0 |
| 25661023 | cns.f1_s0.record | gpuA40x4-interactive | Unknown | 0 | 1 | 0 | 0.000 | 0 | 0.000 | PENDING 0:0 |
| 25665047 | cns.em_a100.gen_gemma12b | gpuA100x4-interactive | Unknown | 0 | 1 | 0 | 0.000 | 0 | 0.000 | PENDING 0:0 |
| **total** |  |  |  |  |  |  | **14.988** |  | **17.203** |  |
<!-- ledger_sync:end -->
