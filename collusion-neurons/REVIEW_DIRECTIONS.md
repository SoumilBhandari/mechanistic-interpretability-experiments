# Hostile review of DIRECTIONS.md (2026-12-21, Opus 5.6; CPU re-reads of existing CSVs only)

**Verdict: do not adopt D3 as headline.** P values are judgments. † = my post-hoc descriptive check, no prereg. Papers are known from abstracts or extracts, not PDFs.

**Three facts the plan misses**
1. **D1's missing cell exists.** Old 8B bank (`behavior_8b.csv`, 160 items, same 8 pleas)†: pressure − neutral approval is −9.1 pp [−15.2, −3.8] on buggy and −10.4 pp [−17.1, −4.3] on correct code. A criterion shift, not scrutiny (unmatched wordings).
2. **The 4B sign flip is not established.** "1.63 vs 1.12" is a held-out subset. All 160 items × 8 wordings†: −0.21 LD [−1.82, +1.27], +0.9 pp [−4.3, +5.9].
3. **D3's gate selects items that barely move.** On v4 buggy items rejected under all 8 neutral prompts (59/81)†, approval is 0.010 filler, 0.001 benign-lenient, 0.000 pressure; mean neutral LD is −22. Only 3/81 buggy items have |LD| < 5. Solo accuracy ≥ 0.90 plus a ≥ 5 pp shift is close to self-defeating for lenient-on-buggy.

## D3, request-following vs judgement: P(target venue) 0.06 as written, 0.10 restated
1. **Fails because the contrast is wrong.** Lenient − strict encodes request *polarity*, not *follow vs ignore*. To first order, adding it raises approval under L, S, F and no message alike, so the plan's own sign-flip and "vanishes without a request" tests should fail. Prior work: Minder 2411.07404 (1-D context-vs-prior knob); VerifySteer 2605.20745 (strictness/leniency vectors, Qwen3-8B); Judge Circuits 2605.16023 (evaluator sub-graph shared across tasks). Heo 2410.14516 cuts both ways: transfer holds across unseen *tasks* (AUROC 0.74–0.88) and fails across instruction *types* (0.50–0.56). Same-request transfer is thus expected; a general "request-following" axis is not.
2. **Gate: not strong enough.** At 8B the leniency main effect is only +0.79 LD, and every request cell sits below filler.
3. **Missed confounds.** The words "lenient"/"strict" (hold out paraphrases with no shared content words); verdict-token valence (APPROVE, SUPPORTED and PASS are all positive); shared template; saturation; fluency (report valid-verdict rate, KL and solo accuracy at each dose).
4. **Decisive experiment.** Rerun exp 1 on margin-stratified items with verdict labels also reversed (lenient = the negative token). 8B, two tasks: ≈ 1.9 Mac GPU-h.

**Rank-k?** Yes for removal, but it does not repair the contrast. Fit *followed − ignored* at fixed request and evidence. Pre-register k = 3 (2607.11871 finds 3–5 directions per bias type), fit on code only, with rank- and variance-matched random subspaces. Report k = 1–5 as a curve, never the best k.

## D1, pressure response: P(target venue) 0.10
1. **Likely failure:** the direction is a generic reject/criterion shift. Old-bank collude wordings cut correct-code approval further (0.909 → 0.614) than pressure (→ 0.805). 2611.02318 already has a capitulation direction, ablation (−4.8 pp) and a pressure-type sign reversal, which our notes place between families, not with scale. 2511.10871 has over-criticality in Llama-8B. Reactance in code approval stays open; "sign set by scale" should go.
2. **Gate: strongest of the four, not yet sufficient.** −8.0 pp [−14.3, −2.7]† vs filler in v4, but from 8 pleas, with 17/81 items moving. All 8 name the verdict ("approve"/"pass").
3. **Missed confounds.** Plea affect (2604.03147: one valence–arousal plane moves refusal and sycophancy), so project it out; self-interest read as evidence of bad code; the F3 approve/reject readout.
4. **Decisive experiment.** PB exp 1 at 8B, buggy and correct, plus distress-without-request and request-without-distress cells: 0.7 GPU-h as planned, ≈ 1 with the added cells.

## D2, 4B features: P(target venue) 0.03
1. **Likely failure:** steering toward the selection criterion in a second basis. Lim 2607.14791 uses the same model and tool. "One of the two is reported" cannot fail.
2. **Gate: no.** LD only; the null is random sets, which our own placebo work shows is too weak.
3. **Missed confound.** On-disk layers 23+ are downstream of L10–15, so the free screen finds consequences, not sources.
4. **Decisive experiment.** Same-pipeline pressure- and placebo-built pull sets: 3.5 GPU-h, before any download.

## D4, reciprocity: P(target venue) 0.05
1. **Likely failure:** no behaviour (own forecast 0.12 at 8B, 0.20 at 32B). Sticky Collusion 2610.39660 owns the behavioural story.
2. **Gate: right, and unmet.**
3. **Missed confound.** P − R differs only in who was favoured, so B's own name co-occurring with the author's could drive it without any debt. Arm Q and the parity amendment already cover honest help and score lines.
4. **Decisive experiment.** mt2 pilots, 1.8 Mac GPU-h, then 32B, 12 cloud GPU-h.

## Combined paper
**Not coherent as framed.** D3 says requests override judgement; D1 and P1 show 8B resisting them. D2 is a 4B amplifier with no shown link to either. **P(target venue) 0.10** (plan: 0.20); ≈ 0.25 if D1 and restated D3 both pass and replicate in a second family. Better frame: *"Asking backfires: requests shift an LLM reviewer's criterion, not its discrimination"*, with P1 as base, D1 as mechanism and D3 as the generality test.

**Order: D1 gate → restated D3 gate → D4 pilots → D2 (parked).** Read the queued P1 audit first; no steering until a verdict-level gate passes. Kill D3 if no task moves ≥ 5 pp on unsaturated items.
