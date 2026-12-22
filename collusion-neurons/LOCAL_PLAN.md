# Local plan: what the Mac does, as the complement to CLOUD_PLAN.md + Revision 1 (Mon Dec 21 17:29:23 EST 2026, Fable; no models run)

**Status (QR 2026-12-21 19:12):** §2 rows 0–1 are done: the MLX chain read closed 4-bit as a behaviour instrument (v4 A10; the 32B MLX jobs are skipped, 32B moves to Delta bf16), and layout_check_8b ran (noise floor mean 0.38, max 1.75). The "32B 4-bit" RAM and cache lines below are historical.

Mac: 36 GB RAM, 14 cores, 141 GB free, one serial GPU runner, torch MPS bf16 (8B ≈ 0.13 s/prompt). Nothing here is approved to run; every job still needs its prereg, G1 and G3. GPU-h are prompts × 0.13 s at 8B (half at 4B) unless a spec gives est_min.

## 1. What only, or best, runs here
- **The registered first reads at 4B and 8B** (P1, D1, order control, mt2 pilots). The cloud treats these as discovery models and its reruns as port checks, so the Mac read is the only look. The cloud step-1 gate ("8B shows a verdict-level effect in P1 or D1") makes **P1 8B and D1 8B the critical path for all cloud spend after phase 0**.
- **Fast iteration:** pilots, gates, smokes, timing; anything under ~2 h where the cycle time matters more than scale.
- **The cloud phase-0 reference:** already-read v4 prompts + Mac scores, with sha256, revisions (4B 1cfa9a72, 8B b968826d), tokenizer ids and library versions. No new GPU time.
- **The layout check** (HIDDEN decision 2): it sets the noise floor that the port check and every cross-layout comparison must sit inside.
- **Per-checkpoint template checks:** on CPU for all 23 cloud models (§3); on GPU only for models that fit (≤ 8B bf16).
- **Not local:** 14B and up in bf16 (≈ 28 GB > the 70% RAM line), ladders, full nulls, mechanism grids.

**Measured rate (2026-12-21 20:50; replaces "prompts × 0.13 s" for long prompts).** mt2 V scored 11,520 prompts (mean 583 tokens, 960 groups of ~12) in 9,269 s = 0.805 s/prompt ≈ 725 prompt tok/s, matching the QR calibration of 757 padded tok/s on offers4 s1 (1.10M padded tokens in 1,462 s). At 8B MPS bf16 the prefix cache saves only the shared prefix, so **cost ≈ padded tokens / ~740 per s**. Re-estimates: mt2 reg 1,320 × 653 tok ≈ 20 min (was 3.4); ceiling 8,280 × 622 tok ≈ 2.0 h (was 0.3); F (generation, 2,664 × 728 tok prefill at bs 1 plus decode) ≈ 1.5 h (was 1.3); remaining pilots ≈ 3.8 GPU-h. The mt2 test-stage grid scales the same way, ≈ 6× the 0.13-s rule for prompts of this length. P1 8B: ≈ 6.4 GPU-h (17.15M forward tokens: shared prefix once per block + padded suffixes; QR recount = --dry). The earlier "≈ 12 h" counted the cached prefix once per row (32.9M) and was wrong.

## 2. GPU queue, next 48 h (in order; ≈ 20 GPU-h, ≈ 31 with the conditional last row)
| # | Job (state now) | GPU-h | Unblocks / condition |
|---|---|---|---|
| 0 | mlx4b fp16 (running) → q4 → compare; mlx32b_s0_smoke; mlx32b_v4_timing (pending) | 0.6 | Quantisation gate (HIDDEN decision 3); the 32B go/no-go |
| 1 | layout_check_8b (held) | 0.2 | Noise floor for phase 0, MLX and batch bars (§4) |
| 2 | mt2 pilots: V (done 20:48, 2.6 h) → reg, F, ceiling (gates and power on CPU) | 2.6 done + ≈ 3.8 left | mt2 power gate; cloud phase 4 runs "from phase 0" |
| 3 | order4_8b (held; power then readout on CPU) | 0.75 | P1's B_adj |
| 4 | **P1 audit 8B** (no spec yet; 142,960 prompts; overnight, checkpoint per item) | ≈ 6.4 (17.15M forward tokens; 4B ≈ 3.3) | First read; cloud step 1 |
| 5 | **D1 8B**, only if rev 2 passes G1 and G3 | 1.7 | First read; v5 power (σ̂); the title row |
| 6 | Smokes: I3-2 thinking timing (0.07), tc_smoke_4b one + all (0.17), I1-2 ladder pilot (0.035, once items exist), ipd_mass_diag (0.2) | 0.5 | Replace the cloud plan's guessed speeds |
| 7 | gen_verdicts_offers4_8b (0.6), gen_pull smoke + check (1.05) | 1.65 | P1 reason coding; RESULTS §3n |
| 8 | P1 4B (2.6), then D1 4B (0.9; exploratory, no bars) | 3.5 | Scale contrast at both discovery sizes |
| 9 | mlx32b_v4_s1, only if timing ≤ 1.2 s/prompt and swap does not grow (Amendment 8) | ≤ 3.8 | The 20-item look |
| 10 | mlx32b_v4_s2, only on CONTINUE | ≤ 11.7 | The 81-item 4-bit read; second night |

Rows 4 and 10 are the overnight jobs. Rows 6–7 are fillers: they slot in whenever a gate is being read. If D1 rev 2 is not ready, row 8's P1 4B moves up.
**Flags:** P1 and D1 have no queue specs. `mlx32b_v4_s1` has `est_min: null`. `layer_choice_8b` is still in held/ although PREREG_8B_LAYERS is void (propose removal). HIDDEN decisions 4 and 6 (revision pins; CPU fallback raises) should be in code before row 4, as a G3 item.

## 3. CPU work alongside the GPU (≤ 8 workers with 8B resident; ≤ 4 workers and < 4 GB during 32B)
- **Analyses and gates:** every `gpu: false` spec (mt2 gates, order power/readout, 32B sigma/power/look), P1 and D1 analyzers on synthetic data, the phase-0 reference pack.
- **Power sims:** D1 H2/G power (E4), mt2 power, v5 sizing from the D1 σ̂ after its read, the ladder's joint bootstrap on simulated cohorts.
- **Builders:** bank v5 (severity ladder, humanevalpack items, 60 + 60 wording sets from two writers, all asserts, blind sheets); restated D3 stimuli; `analyze_ladder.py` with planted-effect and null tests; template-generic `common.chat` (Revision 1).
- **Tokenizer/template checks, all 23 checkpoints → frozen `models.yaml`:** template renders, system role (Gemma folds it), thinking tail, answer ids and variants for ld_cc, token-span asserts on the bank under each tokenizer. Tokenizer-only downloads: about 5–40 MB each, **≈ 0.5 GB in total (estimate; confirm from the HF file listing before fetching)**. Llama and Gemma need Soumil's licence click even for the tokenizer.

## 4. Throughput upgrades (each adopted only between experiments, never inside one)
- **MLX fp16 as the 4B/8B scoring default**, if on ≥ 200 already-read prompts per model: r ≥ 0.99, max |ΔLD| ≤ the layout-check maximum (and ≤ 2.5), verdict agreement ≥ 0.99, and ≥ 1.3× faster. The backend then becomes a scope-block setting. 4-bit is never the default for a registered read.
- **Batch and chunk tuning** (chunk 48 → 64/96; pad multiple): the same three bars against the current layout on the layout-check prompts, plus peak RAM < 70% and flat swap.
- **Queue ≥ 6 h:** the sum of est_min over unblocked pending jobs stays ≥ 360; every spec carries est_min; jobs over 1 h checkpoint per item; rows 6–7 are the standing filler.

## 5. Memory and disk
- **RAM:** one model resident (8B ≈ 16 GB, 4B ≈ 8 GB, 32B 4-bit ≈ 19 GB). Swap is read before and after each job; it stands at 1.0 of 2.0 GB used now, so "does not grow" is the rule, not "zero".
- **Cached now (≈ 62 GB):** Qwen3-8B 15, Qwen3-4B 7.5, `hub/blobs` 17 (presumably the 32B 4-bit weights; verify), MLX 4B fp16 7.5 + q4 2.1, 4B transcoders 11 (7 layers), results 1. All stay for the 48 h.
- **Cleanup, proposals only:** MLX 4B fp16 (7.5 GB) after mlx4b_compare is read, unless MLX becomes the default; transcoder layers (11 GB) if tc_smoke fails or mechanism moves wholly to the cloud; 32B 4-bit (17 GB) once the cloud bf16 32B read exists.
- **Downloads to ask Soumil for:** tokenizers ≈ 0.5 GB; Qwen3-0.6B + 1.7B ≈ 5 GB (local task-gate pilots for the ladder's small end); Qwen3-8B-Base ≈ 16 GB (I2-1 pilot); 8B MLX fp16 conversion ≈ 15 GB if §4 passes. Total ≈ 37 GB; free disk stays above 100 GB.

## 6. Hand-off between lanes
1. **Mac pass before any cloud spend.** Each cloud experiment first clears, on the Mac at 4B or 8B: builder asserts, G3 synthetic tests, a ≤ 200-prompt smoke with timing, and, for anything confirmatory, the registered Mac read. Each cloud model first has its `models.yaml` row.
2. **Phase 0 compares against the Mac reference pack** at the plan's bars; the layout-check JSON travels with it.
3. **One frozen analyzer, same sha in both lanes.** Cloud runners write raw CSVs and manifest records and print no cell means. Analysis runs once, on the Mac CPU.
4. **Cloud results come back through G4:** the advisor reads the primary file, applies the registered rule, then RESULTS.md and its header are updated.
5. **Cloud reruns of 4B and 8B are port checks, never second looks;** a Mac kill of both P1 and D1 stops the ladder pending Soumil's decision (Revision 1).
