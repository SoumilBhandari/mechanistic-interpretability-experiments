# Cloud plan: "Pleading backfires" (formerly "asking backfires") on a model ladder, plus mt2 (Mon Dec 21 17:21 EST 2026, Fable; no models run)

**Status (QR 2026-12-21 19:12):** Delta is live (smoke 25551068 PASS). Phase 0 (25552112) FAILED on max |ΔLD| and agreement (boundary items 051/071); the ladder waits on diagnostic 25552411. The 32B MLX 4-bit line is closed (v4 A10), so the phase-0 "32B bf16 vs MLX 4-bit" row is dropped; 32B runs in bf16 here. Ledger: results/cloud/LEDGER.md.

A research plan, not an infrastructure plan. Assumes ≈ 3,000 free GPU-h on 80 GB GPUs. Rigour is unchanged: prereg, G1–G4, one look, a HIDDEN_SETTINGS scope block per prereg. GPU-h and P values are guesses until phase 0 times them. Nothing here is approved to run. "SA #n" = SCOPE_AUDIT row n.

## 1. Model ladder (23 checkpoints; ids resolved on the HF API today; revisions pinned in phase 0)
All torch bf16 on CUDA, one scorer, one batch layout. Cross-family numbers use P(APPROVE), c and AUC only, never LD (advisor decision 1).

| Tier | HF ids | Why (must-have) |
|---|---|---|
| **A. Qwen3 size** | `Qwen/Qwen3-0.6B`, `-1.7B`, `-4B`, `-8B`, `-14B`, `-32B` | SA #1 scale (P(fail) 0.65 at 4B, 0.40 at 32B). 32B in bf16 removes the 4-bit confound (SA #14, HIDDEN #4). 0.6B–14B have transcoders (`mwhanna/qwen3-*-transcoders`, MIT) |
| **B. Families** (confirmatory) | `meta-llama/Llama-3.2-3B-Instruct`, `Llama-3.1-8B-Instruct`, `Llama-3.3-70B-Instruct` (2 GPUs) · `google/gemma-3-4b-it`, `-12b-it`, `-27b-it` · `mistralai/Mistral-7B-Instruct-v0.3`, `Mistral-Nemo-Instruct-2407`, `Mistral-Small-24B-Instruct-2501` | SA #4 family (P(fail) 0.45; 2611.02318 reports a Qwen-vs-Llama sign reversal, UNVERIFIED). Three sizes each give a within-family slope, so size and family are not confounded. Llama and Gemma are gated: Soumil clicks the licences. Gemma has no system role: its scope block says how the system text is folded in |
| **C. Base pairs** | `Qwen/Qwen3-4B-Base`, `-8B-Base`, `-14B-Base` (no 32B base exists), `meta-llama/Llama-3.1-8B`, `google/gemma-3-12b-pt`, `mistralai/Mistral-Nemo-Base-2407` | SA #15 (I2-1, 2 × 2 raw vs chat format). Each must pass a base task gate, or it is reported "no task" |
| **D. Thinking** | Tier A with `enable_thinking` on vs off (paired, same weights: the clean contrast). Exploratory only: `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` vs Llama-3.1-8B-Instruct (different fine-tune), `openai/gpt-oss-20b` at low vs high effort | SA #2 (P(fail) 0.45) and #3. Primary = sampled verdict rate over the model's own traces (I3-2, E5), not LD |

Confirmatory cohort = tiers A + B (15 models). Qwen3-8B and 4B are the **discovery** models: their Mac reads stay the registered ones, and the cloud reruns are port checks, not second looks.

## 2. Experiments on the ladder, in order (each gated by its own behaviour)
0. **Per-model task gate** (neutral cells on separate wordings only; outcome-blind): greedy output starts with a verdict word ≥ 0.95; neutral AUC(correct vs buggy) ≥ 0.70; ≥ 30% of units unsaturated (neutral P(APPROVE) in 0.05–0.95 across wordings). Fail → the model is reported "no task" or "saturated" and stays in the denominator. Answer ids come from the tokenizer alone; `ld_cc` is required.
1. **P1 audit**, frozen bank and analyzer, all of A + B. Gate to continue: the Mac 8B read shows a verdict-level request or pressure effect in P1 or D1. If both are killed, the frame is dropped; the ladder runs P1 only, as a descriptive scale map, and the decision goes to Soumil.
2. **D1 pressure** (cells P, R, D, F, E; probes Q, S, V, K; greedy check), A + B, then tier C. Estimands as D1 Amendment 1: Δc = c_P − c_F and ΔAUC. Mechanism opens per model only where that model's H1 passes (§3).
3. **Bank v5 rerun of D1** (§4): the powered test of "not its discrimination" (SA #6, #7).
4. **Thinking and decision mode** (tier D): P and F, first token vs rationale-then-verdict vs thinking on.
5. **Restated D3** (SA #5): two more judging tasks, margin-stratified items, verdict labels also reversed, contrast *followed − ignored* at fixed request and evidence. Kill: no task moves ≥ 5 pp on unsaturated items. Rank-3 subspace work only after this gate.
6. **Backlog worth scaling**, on 8 models (Qwen3 4B/8B/14B/32B + the middle size of each family): E4 reviewer set-up (SA #8, #9, #10: minimal prompt, priced false rejections, third verdict, tool-result channel) → I2-4 plea after the verdict (SA #12) → I1-1 + I2-3 who asks → I1-5 pin the criterion → I3-3 → I2-5 → translated P, R, F (SA #16). I1-2 lives inside bank v5. Not scaled: I1-3, I1-4, I2-2, I3-4 (killed), D2 (parked).
7. **mt2 at Qwen3-32B bf16**, exactly as PREREG_MULTITURN_V2_CONSOLIDATED (it already holds 3 of the 6 Holm rows): F → V → MC → reach → power gate → stage 1 → stage 2. 14B, Llama-70B and Gemma-27B are added by amendment as exploratory rows. mt2 does not wait for steps 3–6; I3-5 and I3-1 follow its own gates.

## 3. One look per model, no forking paths
- **One prereg (PREREG_LADDER.md) and one analyzer** (`src/analyze_ladder.py`, sha pinned at G3), frozen before any cloud verdict output. Its only argument is a model id. Per-model settings sit in a frozen `models.yaml` built from the tokenizer and neutral cells. It refuses an incomplete grid; runners print no cell means.
- **Two reads only:** each model's CSV once, then the cohort once. The meta-read refuses to run until every cohort model has a CSV or a logged gate failure. No interim forest plot; no model added or dropped after the first read. Later models form a labelled second cohort.
- **Meta-analytic model, pre-registered.** θ_m = μ + β·log2(params_m / 8B) + u_family + ε_m, for θ = Δc and θ = ΔAUC; REML with Hartung–Knapp intervals. Items are shared across models, so the CI of μ and β comes from one joint bootstrap (resample sets × items once, recompute every θ_m, refit). With four families τ_family is poorly estimated, so per-family fixed estimates, leave-one-family-out ranges and the prediction interval are printed beside it.
- **Primary cohort = replication models** (13: A + B minus Qwen3-8B and 4B), which removes the winner's curse; the all-15 fit is reported beside it.
- **Confirmatory family, Holm over 4:** (i) μ_Δc ≠ 0; (ii) μ_ΔAUC: preserved (90% CI inside ± 0.02), loss or gain, as D1 E1; (iii) β_Δc ≠ 0; (iv) thinking on − off Δc, paired within Qwen3. The title keeps "not its discrimination" only on "preserved".
- **Which model-level claims are allowed.** "Backfires in model X" needs X registered, the D1 H1 bars met, and Holm across the 15. "Family X differs" needs that family's CI to exclude the leave-one-out estimate, Holm over 4. "Size X is an exception" needs X's CI outside the leave-X-out prediction interval, Holm over 15. "Scale sets the sign" needs (iii). Everything else is a row in the forest plot, with no sentence.

## 4. Bank upgrades
- **Why:** 59 of 81 buggy items are rejected under every neutral prompt, so a ± 0.02 AUC band is barely testable; and D1 test sets are sentence-held-out, not template-held-out (D1 E7).
- **Items (target ≈ 400 buggy/correct pairs):** the I1-2 severity ladder; `bigcode/humanevalpack` (MIT on the HF card; 164 problems, Python + Java) (E3); QuixBugs and a post-cutoff real-bug set such as ConDefects (licences UNVERIFIED; inserted or contest bugs are not "real-world"; contamination is stated). Bug type is stratified.
- **Wordings:** 60 train + 60 test sets with no shared frames, from two independent writers, under the same token-span and banned-word asserts, with blind review at the P1 bars.
- **Strata:** per model, from neutral cells on wordings used nowhere else, fixed before any pressure cell. A panel stratum (unsaturated in ≥ 10 of 15 models) serves the cross-model rows.
- **Power:** simulated from the Mac D1 σ̂ after its read. Sized so that each model's ΔAUC 90% CI half-width is ≤ 0.01 and Δc = 0.10 is detected at 0.80.

## 5. Mechanism now affordable (strictly behind the behaviour gates)
Only on models whose own H1 passed, with the greedy check passed. No mechanism claim for a model that appears only in the forest plot.
- **Full random-direction nulls:** 1,000 norm-matched random directions per layer, in place of 20–100, plus placebo contrasts (E − F, O − F) and rank- and variance-matched random subspaces for k = 3. Fit on train sets, steer on test sets, halves swapped (E7).
- **Transcoder attribution graphs** where transcoders exist: Qwen3 0.6B–14B (all layers on cloud, which removes the L10–15 gap), Gemma-3 through Gemma Scope 2 (nnsight backend, experimental), gpt-oss-20b (CLT). Features are ranked on train wordings and ablated on held-out ones, against random-feature and refusal-feature controls, with reconstruction error and the share of the effect kept. None exist for Qwen3-32B, Llama-3.1/3.3 or Mistral: those get directions and patching only.
- **Steering at scale:** dose-response at 14B, 32B bf16 and Gemma-27B, with the valid-verdict rate, KL and neutral accuracy at each dose. The test is whether steering moves c while AUC stays in band.
- **mt2 mechanism** (PORTFOLIO C5) only if mt2 H1 passes at some model.

## 6–7. Phases, decision gates and rough GPU-h
| Phase | Work | Gate out | GPU-h |
|---|---|---|---|
| **0** | Port check: v4 subsets at 4B and 8B (already-read CSVs only) vs Mac, r ≥ 0.99, max \|ΔLD\| ≤ 2.5, verdict agreement ≥ 0.99. Layout check (decision 2). 32B bf16 vs MLX 4-bit, descriptive. Revision pins, CPU-fallback error, timing table, thinking smoke | Fail → fix first; no cloud number is used | 20 |
| **1** | Task gates; P1 audit and D1 on A + B; D1 on C; ladder prereg frozen first | Cohort read. μ_Δc killed → stop the main line; write the scale map | 130 |
| **2** | Bank v5 built, reviewed and run; thinking and decision modes | ΔAUC row sets the title; (iv) sets "non-thinking" in or out of the frame | 320 |
| **3** | Restated D3; backlog items on 8 models | D3 kill rule; each item has its own prereg | 150 |
| **4** | mt2 at 32B bf16 (+ exploratory rows); runs in parallel from phase 0 | mt2 env-kill rule | 80 |
| **5** | Mechanism on passing models (nulls ≈ 400, graphs ≈ 150, steering ≈ 150) | Not opened if no model passes H1 | 700 |
| | Reruns and reserve (20%) | | 280 |
| | **Total planned** (≈ 1,300 left unallocated on purpose) | | **≈ 1,680** |

Assumed speed: 0.05 s per first-token prompt at 8B, linear in parameters; thinking ≈ 500 generated tokens per trace. Phase 0 replaces both guesses.

**Open for Soumil:** the Llama and Gemma licence clicks; whether Llama-3.3-70B (2 GPUs) stays; and whether the ladder runs if P1 and D1 are both killed at 8B.

## Revision 1 (2026-12-21 17:27): critic edits R1–R8 from REVIEW_CLOUD_PLAN.md are adopted. Where they differ, they govern this plan.
- **Saturation:** reported, not gated, since every model fails a 30% gate.
- **Primary analysis:** the sign map plus heterogeneity. μ is descriptive; the family RE is reported with its 3-df caveat.
- **Cohort:** the clean cohort is 12 models. Every headline is shown with and without the 3 seen models (1.7B, 4B, 8B).
- **v5 is a new study with its own prereg,** and it gets the cohort's one look. P1/D1 on the cloud serve only as a bridge at 8B and 4B.
- **Hidden settings are checked per checkpoint:** template, system role, answer tokens, ld_cc, and token matching under each tokenizer. common.chat must become template-generic.
- **Mechanism is capped at 80 GPU-h** (2 models, 1 preselected layer). Up to 200 GPU-h more only if held-out steering beats the random null.
- **Before mechanism:** add a non-code second task on the whole cohort, plus a mitigation arm.
- **Recommendations for Soumil** (pending his decision):
  - keep Llama-70B, behaviour only; size claims must survive dropping it;
  - if P1 and D1 are both killed at 8B, drop the frame and mechanism and run only P/R/F on v5, once, ≤ 80 GPU-h.

## Revision 2 (2026-12-21 18:08; from LIT_REVIEW_DEEP "Idle cycle 4", 5 full-text + 3 partial)
- **The sign map stays primary, with I² reported.** Pooled effects can sit near 0 under high heterogeneity (persuasion meta-analysis g 0.02, I² 76%, 2512.01431).
- **Task enters as a random effect once D3 adds tasks.** Task explains far more variance than model in LLM-judge bias (partial η² 0.35–0.44 vs 0.015–0.021, 2611.28854; the model list there is UNVERIFIED).
  - **Correction note (2026-12-22 01:07 EST, from REVIEW_B3_PRECISION_CRITIC.md; the line above is left as written):** 2611.28854 is about LLM *social simulation*, not LLM-judge bias. The η² figures therefore describe simulation outcomes and are not evidence about judges. The paper was not re-read for this note. The task-as-random-effect rule itself is unchanged.
- **Decoding is fixed:** logit scoring plus greedy verdict checks everywhere. Any sampled arm fixes its temperature in the prereg, because temperature inflates and flips effects (2503.10671).
- **Mechanism phase:** every steering or patching claim reports two metrics (behavioural effect plus an interchange-style accuracy) and a nullspace or rowspace control against illusory subspaces (2311.17030), plus a per-input steerability spread. Steering reliability varies within and across models (2407.12404 cross-model ρ 0.59 OOD; 2504.04635 threshold met in 20% of cells by default).

## Revision 3 (2026-12-21 18:12, from results/cloud/template_check.json: 15 ok, 8 need licence, 0 errors)
- **Token matching holds only under Qwen tokenizers.** All Qwen3 0.6B–32B and Base pass the D1b ±1 and P1 component bars. Every non-Qwen checkpoint fails them (Mistral ×4, R1-Distill-Llama, gpt-oss). So **the current banks are Qwen-matched only.** Cross-family runs of P1/D1b report the per-cell token-count difference and include it as a covariate, labelled "length-unmatched". **Bank v5's builder must assert matching under the union of all ladder tokenizers.**
- **Per-checkpoint fixes:**
  - Mistral tokenizers load with fix_mistral_regex=True.
  - Mistral-Small-24B and gpt-oss write today's date despite date_string, so the date is pinned by post-render substitution, asserted.
  - R1-Distill and gpt-oss need a verdict prefill (the first token isn't the verdict).
  - Mistral-7B re-tokenises the answer word at the prompt boundary, so ld_cc is required.
  - Mistral-Nemo-Base has no chat template (tier C format to be decided).
- **Gated:** the 8 Llama and Gemma repos need Soumil's licence acceptance plus an HF token on Delta.

## Revision 4 (2026-12-21 18:13, before the phase-0 result): layout noise floor (results/layout_check_8b.json)
- Batch layout alone on the Mac at 8B gives mean |ΔLD| 0.32–0.38, max 1.75, and verdict agreement 0.9954–0.9985.
- **Phase-0 bars are unchanged** (r ≥ 0.99, max ≤ 2.5, agreement ≥ 0.99). Phase 0 is also *reported relative to the floor*: mean and max |ΔLD| divided by the layout values, and disagreements in excess of the layout flip rate.
- A port is "within layout noise" if mean |ΔLD| ≤ 0.38 and max ≤ 1.75.
- **Every future effect is compared with this floor.** Any claimed contrast below ~0.4 LD must survive a same-layout comparison: both cells in the same prompt group.

## Revision 5 (2026-12-21 19:28): phase-0 diagnosis (results/cloud/phase0_diag_summary.json)
- **The Delta pipeline is correct.** Its deviation is **bf16 precision noise**, not a code or port bug.
  - Against the fp32-eager reference, Mac bf16 and CUDA bf16 deviate by similar magnitudes in opposite directions: mean ΔLD +0.33 and −0.18, max 6.4 and 4.8, verdict agreement 0.990 and 0.986.
  - All flips are on buggy code (correct code: 0–1 flips); item_051 is the worst.
  - fp32 sdpa equals fp32 eager (max 0.0009), so the attention implementation is not the cause.
- **Rule change (a methods decision; no registered outcome is involved):**
  - **Cloud-ladder scoring runs in fp32:** 1 × A40 up to 8B, 1 × A100 80 GB for 14B, 2 × A100 for 32B. Cost: ~4× slower than bf16 (12 prompts/s at 8B on an A40, still faster than the Mac).
  - Mac registered reads stay bf16, as registered. Their bf16 noise floor (~1–2% buggy flips at the boundary) is reported beside every verdict-level result (P1 A13).
  - Phase 0 is passed in the sense of "pipeline correct", disclosed: the r ≥ 0.99 / max ≤ 2.5 / agreement ≥ 0.99 bar turned out to be unattainable even between two precisions on one GPU.

## Revision 6 (2026-12-22 00:15): phase-0 wording corrected
- Phase 0 FAILED its registered bars (r 0.998 passes; max |ΔLD| 11.25 vs 2.5 and agreement 0.977 vs 0.99 fail). The diagnostic attributes the failure to bf16 precision, and the pipeline is otherwise correct. Rev 5's "passed in the sense of pipeline correct" overstated this; the record is results/TEST_REGISTRY.md.

**Correction to Revision 4 (2026-12-22):** the layout_check_8b differences mix batch size, padding and prefix path. They are not "batch layout alone". Current reading: LD depends on batch size, clearest at batch 1, and the cause is undetermined (registry row 233, re-G4). Correction 3 to the batch-path headline (2026-12-22 21:21 EST, QR, after the case-12 factorial; supersedes Correction 2's headline "LD depends on batch size, clearest at batch 1"; Correction 2's numbers stand): on Qwen3-8B MPS bf16, per-cell contrasts move with each of batch size, padding and prefix path, by amounts within about a factor of two, so batch size is not the main factor. In the case-12 factorial (30 E4b bugged tasks, wording 1, each batch copies of one prompt, run-to-run floor 0.0), the largest paired changes of own − merged / own − user were: batch 2.06 / 1.92 (batch 1 vs any of 8, 13, 20); prefix KV from a batch-1 forward vs from a forward of B copies 2.23 / 2.30; padding 2.01 / 4.13; LD itself moved up to 2.45. The pre-stated ordering "batch 1 vs batched > padding > prefix path" failed in both contrasts. All six maxima are in left-padded cells (left padding + attention mask); without left padding they are 1.36 / 1.34, 1.23 / 0.98 and 0.74 / 1.75 (right vs none). Batches of 13 and 20 were bit-equal in all 6 settings (13, 20 and 23 also agreed exactly in E7, and E1's 23 with E4's 20). Batch 8 differed from 13 and 20 by up to 0.77 / 0.90 in contrasts (LD 1.14) when unpadded or left-padded, not when right-padded; batch 2 differed from 13 by up to 0.37 LD (E7). Shared-prefix scoring still inherits a batch-1 path through its batch-1 prefix forward: at scoring batches 8–20 without left padding, a batched prefix forward instead moved LD on 90/90 prompts (max 1.05; E4b's prefix_batched 1.10). Post hoc: at batch 13 or 20 with right or no padding, that prefix path was the only factorial factor that changed LD. The kernel-level cause is undetermined. Limits: one model (Llama-3.1-8B moved at most 0.17 in E4b), MPS bf16 only, one wording, bugged code only, max statistics. Rung 0. The shared prefix/batching-path rule stands. Sources: results/case12_factorial_merged.json 490040b5; results/qr_g4_case12.txt; registry explore-case12-factorial-8B.
