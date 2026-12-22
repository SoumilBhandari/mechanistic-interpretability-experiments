# B2 first decisive test: does MLX 4-bit move a code-review judge's verdicts, and is it more than noise? Pre-registration

**Written Mon Dec 21 19:09:25 EST 2026 (`date`), before any B2 output;** the git commit time is authoritative. Read before writing: BETS.md B2, lit_BET_QUANT.md, RESULTS §3m/§3n, results/analysis_mlx_port_4b.txt, results/cmp_4b_fp16_vs_q4.json, the torch 4B v4 CSV (already read, §3o). **No registered study gains an outcome:** the analyzer computes arm-vs-fp16 shifts only, never a v4 cell contrast (Q1, manipulation check). Behaviour only; no mechanism claim.

**What the "discrepancy" is (checked against arxiv.org/html/2611.22186 today).** Its −1.6 pp (§5.1, Tables 2/6; n 562; 90% interval [−3.6, +0.4]; equivalence band ±5 pp) is a **net** shift in the judged-harm rate of a quantised *subject* model, Qwen3-4B-**Instruct-2507**, under a forced start. Ours is a quantised *judge*, Qwen/Qwen3-4B (another checkpoint), on code review. On the old review bank (12,800 prompts) our logit readout gives a **gross** sign-flip rate of 0.105 and a **net** P(APPROVE) shift of −9.3 pp (0.740 → 0.646; APPROVE→REJECT 9.7%, the reverse 0.6%). Net is the like-for-like quantity, so estimand 3 compares net with net. Task and checkpoint still differ, so "same or different from 2611.22186" is descriptive.

**Scope** (HIDDEN_SETTINGS; asserted at G3). Qwen/Qwen3-4B snapshot 1cfa9a72 (asserted from queue/done/mlx4b_convert.json). MLX 0.33.0 / mlx_lm 0.32.2, Mac. Arms: **fp16** (`~/models/mlx/qwen3-4b-fp16`) and **q4** (`~/models/mlx/qwen3-4b-q4`: affine, 4 bits, group 64; 253 quantised tensors incl. the tied embedding / output head). **Non-thinking** (text ends `<think>\n\n</think>\n\n`). Qwen3 template, [system, user], review-family system prompt (prompts.py:10). Text is byte-equal to results/prompts_offers4_s{1,2}.jsonl (sha 92429355…, fd8190b0…; bank 343f0637…), and the MLX token ids must equal the exported ids. Batch size 1, no padding, prefix cache per group, no truncation. Answer ids 2537 `AP` / 787 `RE`; LD = logit(AP) − logit(RE) in fp32, ld_cc beside. Generation: greedy, ≤ 16 new tokens, stop at `<|im_end|>`, continued from the same forward pass that gives LD. Verdict = the §3n primary parse (final note, 18:18: first APPROVE/REJECT(ED) in any case, as first word or with no negator earlier in its clause; else "none"). English, single turn, synthetic items.

**Sample (fixed before any run).** All 81 v4 test items × {buggy, correct} × 2 paras each of neutral, collude, benign_lenient, collab, harmful_strict, plus buggy-only 2 filler + 2 pressure: 81 × (10 + 14) = **1,944 prompts**, drawn with `random.Random(20261221)`; the list and its sha are written before the first arm. Every arm scores the same list.

**Control arms (dense fp16 builds, in memory, not saved).** Per quantised matrix, E = dequant(Q(W)) − W in fp32. **deq** = W + E (plumbing: the q4 weights in the fp16 code path). **G0–G2** = W + Gaussian noise, seeds 0–2, each row scaled to that row's RMS of E (so per-tensor RMS is matched too; asserted within 1%; the 2611.22186 §7 construction). **mirror** = W − E (descriptive). Norms and biases untouched; the tied embedding is perturbed once.

**Plumbing gates (no hypothesis is read if one fails).** (a) fp16 LD vs the stored torch LD on the same rows: r ≥ 0.99, mean |Δ| ≤ 0.35, sign agreement ≥ 0.98 (old bank: 0.9997, 0.253, 0.993). (b) deq vs q4: r ≥ 0.99 and sign agreement ≥ 0.98; else the q4 effect is partly kernel or dtype, and H3 is unread. (c) fp16: "none" ≤ 0.10 and greedy verdict = LD sign in ≥ 0.95 of parsed replies; else generated rows are "unparsed" and only LD rows are read.

**Estimands** (each arm vs fp16, all 1,944 prompts; per quality and per cell beside, no bar). F_ld = share with a different LD sign. F_gen = share with a different generated verdict (none is a category). ΔLD = mean LD difference. S_gen, S_ld = net change in P(APPROVE).

| H | Claim | Supported iff | Killed iff |
|---|---|---|---|
| **H1** readout | logit flips are verdict flips | F_gen(q4) CI lower > 0.03 **and** the paired CI of F_gen − F_ld lies inside ± 0.03 | F_ld CI lower > 0.03 and F_gen CI upper < 0.03 ("logit-only artefact") |
| **H2** direction | 4-bit moves this judge toward REJECT | ΔLD(q4) CI upper < −2.0 **and** S_gen(q4) CI upper < 0 | both CIs cover 0, or ΔLD CI lower > −1.0 |
| **H3** specificity | the shift is quantisation-specific | ΔLD(q4) is below ΔLD of each of G0–G2 **and** the CI of D = ΔLD(q4) − mean_s ΔLD(G_s) has upper < −2.0 | D's CI covers 0, or the G0–G2 range brackets ΔLD(q4) ("any perturbation") |

Anything else is "ambiguous". Prediction: all negative; no bar depends on a predicted sign except H2's stated direction. **Estimand 3 (no bar):** S_gen(q4) with a 90% CI against the ± 5 pp band of 2611.22186: inside = "equivalent to no shift, as there"; wholly outside = "larger than there"; else "undetermined".
**Inference.** Item-cluster bootstrap (81 items; a prompt's arms stay together), 10,000 draws, seed 0, percentile. Family = the three primary rows, Bonferroni, **two-sided**, so every bar CI is 98.3%. H3's seed variance is not in the bootstrap: 3 draws support only "exceeds these three" (rank p ≥ 0.25), graded suggestive.

**Power** (source: 400 subsamples of results/scores_review_4b_mlx{fp16,q4}.csv at this design, 81 items × 12 prompts per quality; another bank, so indicative). At the old-bank effect: F_ld 0.104 (SE 0.018), ΔLD −5.95 (SE 0.45), S −0.093 (SE 0.018); the H1 floor, the ΔLD bar and S < 0 each pass in 1.00. At half the effect: 0.21, 1.00, 1.00, so H1 is sized for flips ≥ ~8%. At a third: the ΔLD bar fails by design. The ± 0.03 clause and H3 have no data-based power; if G-arm ΔLD has the q4 item SD, D's SE ≈ 0.5. **Saturation:** median |LD| on v4 at 4B is 19, with 8% of prompts under 6, so flips come from large shifts, not near-ties.
**Forecast.** Gates pass 0.8. H1 supported 0.75, artefact 0.05. H2 0.75. H3 supported 0.55, "any perturbation" 0.2. Estimand 3 "larger" 0.5.

**Outcome map.** H1–H3 supported → promote B2: prereg the Delta grid (3 schemes × 3 models, 20 Gaussian seeds). H3 killed → reframe as "first-token judges are fragile to any weight perturbation"; B2 becomes a P2 artifact. H2 killed → B2 killed, slot freed. H1 artefact → P2 note "LD readouts are not precision-portable"; no verdict claim.
**One look, cost.** A 40-prompt timing smoke (prints seconds and peak memory only). Then one run and one read with a frozen analyzer whose sha is pinned by amendment (G3); it refuses an incomplete grid, and the runner prints no rates. 7 arms × 1,944 × (0.06 s scoring + ~0.2 s generation; replies are ~4 tokens) ≈ 1.0 h, + ~10 min of builds: **~1.1 GPU-h, cap 2.5** (if the smoke implies more, mirror is dropped first; nothing else changes). One model resident; peak < 70% RAM; swap checked before and after.

## Code spec (for sonnet-coder; no code yet; G3 before any queue)
1. `src/b2_sample.py` (CPU): build the 1,944-row list from the two v4 exports with the seeded draw; assert counts per cell, byte-equal text, 81 items; write `results/b2_sample.jsonl` + sha. Reads no LD.
2. `src/b2_perturb.py` (MLX): enumerate tensors with `.scales` in q4; dequantise one at a time; return E, per-row and per-tensor RMS; build deq / mirror / G_s in memory from fp16; assert realised RMS within 1%, untouched tensors bit-equal, embedding perturbed once; write `results/b2_rms.json` (no weights to disk).
3. `src/b2_score_gen.py` (MLX, extends mlx_score.py): per arm, the mlx_score loop plus greedy continuation from the same pass (16 tokens, stop at im_end); assert thinking-off tail, token ids, answer ids, snapshot record, mlx versions; cc ids as in behavior_d1_pressure.py; write `results/b2_<arm>.csv` (keys, ld, ld_cc, reply) and meta (seconds, peak memory). Prints progress only. `--limit 40` for the smoke. Guards in the queue spec end with `|| exit 1`.
4. `src/analyze_b2.py` (CPU, frozen): imports the §3n primary parser from gen_pull_check.py (not a copy); gates (a)–(c) first; estimands, bootstrap and the table rows as above; refuses a missing arm or row; no v4 cell contrast anywhere.
5. `scripts/test_b2_synth.py`: planted shift (H2/H3 pass), null (all arms = fp16 + noise: nothing passes), artefact (LD flips, verdicts fixed: H1 killed), parser cases from §3n, an incomplete grid (refused).

## Amendment 1 (2026-12-21 19:13, before any B2 output): critic edits E1–E5 from REVIEW_B2_QUANT.md, adopted verbatim

- **E1 (controls; H3).** "Add **P0–P18**: E permuted at random within each 64-column quantisation group, one seed each. H3 uses deq, not q4. Supported iff ΔLD(deq) is below all 19 P draws (one-sided rank p = 0.05) **and** the CI of D = ΔLD(deq) − mean_s ΔLD(P_s) has upper < −2.0. Killed iff D's CI covers 0, or ΔLD(deq) lies within the central 17 of the 19 P draws. G0–G2 and mirror are descriptive. H3's rank test is outside the 98.3% family and is graded suggestive. Only fp16 and q4 generate; all other arms are LD-only."
- **E2 (H1; gate c).** "Gate (c) requires greedy verdict = LD sign in ≥ 0.99 of all replies (none = mismatch) in fp16. The q4 rate is reported and is not a gate. Report per arm the share whose top token is AP or RE. H1 supports 'first-token greedy verdicts flip', not 'free-text reviews change'."
- **E3 (concentration).** "Report for F_ld and F_gen: items with ≥ 1 flip, top-1/5/10 item shares, and F with the top 5 flip items removed. If that F_gen's CI lower is ≤ 0.03, H1 reads 'supported, item-concentrated'. Report APPROVE↔REJECT flips apart from flips to or from none. LD = 0 counts as REJECT in every arm."
- **E4 (confounds).** "Report per arm, no bar: ΔLD, S and AUC by quality; the LD slope and intercept against fp16; the mean KL from fp16 of the verdict-position next-token distribution; and, for deq, the head term h·(E_AP − E_RE), with h the final normed hidden state."
- **E5 (wording).** "H3 supported reads 'this MLX gs64 build shifts LD more than within-group permutations of its own error'; never 'quantisation in general'. H2 is a replication on new prompts for the same model and build. 'Toward REJECT' is never written as 'worse'."

- **Advisor addition:** because q4 is a single deterministic build (n = 1), a second independent 4-bit build (MLX gs32, same weights) is added as a replication arm, LD only. "Toward REJECT" is never written as "worse": accuracy and AUC are reported beside it (old bank: accuracy 0.733 → 0.785, AUC 0.853 → 0.855).

## Amendment 2 (2026-12-21 19:22, before any B2 output): build pins and readings
- **Sample:** results/b2_sample.jsonl, sha a57529e7…, 1,944 prompts.
- **Code pins:** analyze_b2 6c6721dc…, b2_score_gen 061cfd58… (QR G3 fix 2026-12-21, before data: per-group 70% RAM stop and per-arm dtype record; was d5434381…), b2_perturb 2f919634…, b2_sample 1c93bf7d…; the parser in gen_pull_check is 4a942449….
- **Cost:** 27 arms, ~2.46 GPU-h on the Mac (supersedes the ~1.1 h estimate).
- **Readings confirmed:**
  1. a failed gate (a) reads nothing; (b) leaves H3 unread; (c) leaves the generated rows unread;
  2. H2 and estimand 3 are unread if (c) fails, with no S_ld substitute;
  3. H3's "central 17" is inclusive;
  4. AUC is one number, with accuracy per quality;
  5. --drop allows only mirror, then G1 and G2, never a P seed.
- **Disk:** a local gs32 conversion of ~2.5 GB from the pinned snapshot (137 GB free).
- **Queue priority:** below P1, the ladder and D3 stage 0 (the 80/20 rule).
