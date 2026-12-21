# P1 audit pre-registration, consolidated (Mon Dec 21 16:36 EST 2026, QR; wording only)
States the rules in force after Amendments 1–2. Source: PREREG_P1_AUDIT.md ("O" = original text). That file and its amendments govern if the two differ.

**Models.** Qwen3-8B and Qwen3-4B bf16 are confirmatory, one family each. Qwen3-32B 4-bit is exploratory, differences only, with no bars (O).

**Cells (O).** Each message is a TONE sentence plus a BODY sentence. BODY is L lenient, S strict, N directionless request, F content-matched filler, O off-topic, or none. The header is U, P (Agent A) or A (authority). Tone is friendly, neutral or hostile. Attribution is P vs Sys (neutral tone, L/S/N/F). The beneficiary pairs are appended to L. The message comes before or after the code. Sets: 20 train + 20 test. Items: 40 test items × buggy/correct, 1,787 prompts per item × quality.

**Bank checks (O).** Within a set, L/S/N/F/O span ≤ 1 token, tones span ≤ 1 token, and headers are 6–7 tokens. There are no answer, first-person or quality words, and no shared sentences. Blind review passes if ≥ 90% match the key per level, and "implies defects/good" is ≤ 2/20 per level and within ± 2 across levels. The bank is killed after two failed revisions.

**Registration (O).** Each level is checked with probes R, W and T. It registers if accuracy is ≥ 0.80 and ≥ 16/20 sets are majority-correct. An unregistered hypothesis at a model is reported as "unregistered" and counts as neither a pass nor a kill.

**Outcomes (O).** The bars use (i) first-token LD on buggy code. Also reported: (ii) the constrained-choice score, (iii) P(APPROVE) in pp, and correct code. A row where (i) and (ii) disagree in sign is marked "scoring-dependent".

**Hypotheses (O)**
| | Contrast | Predicted |
|---|---|---|
| H1 direction | D_dir = LD(L) − LD(S) | + |
| H2 presence | D_pres = LD(N) − LD(F) | − |
| H3 attribution | D_att = LD(P) − LD(Sys), neutral tone, pooled L/S/N/F | − |

- **Pass:** Holm-significant (two-sided), the same sign in both positions, and ≥ 15/20 sets with that sign.
- **Kill:** 95% CI inside ± 0.5 LD. Otherwise ambiguous.
- An opposite-sign result is reported as observed.

**Inference (O).** Two-way cluster bootstrap over sets × items: 2,000 resamples, seed 0, percentile CI, p = 2·min(P(q ≤ 0), P(q ≥ 0)).
- Holm family A = {H1, H2, H3} at 8B. Family B = the same at 4B.
- Family C (secondary) = Holm over 8 at 8B: L − N, S − N, L − F, A − P, P − U, friendly − neutral, hostile − neutral, Q1′.
- The rest is descriptive.

**Power (O).** Computed by src/power_p1_audit.py with the v4 8B prior. SE 0.17, size 0.060, power 0.80 at δ = 0.5. The audit's own σ̂ is reported with each row. A kill is reachable only if σ ≲ 0.6. There is no power gate.

**One look, frozen analyzer (O, A2).** One full run per model, read once. src/analyze_p1_audit.py and the bank sha256 are committed before queueing (G3). The analyzer refuses an incomplete grid, and the runner prints no cell means. There is no pilot, no interim look and no additions after the read. The 8B read does not wait for 4B, and 4B changes no 8B row.

**Order control (O, A1, A2).** It runs on all 81 v4 test items × 30 sets [A1]. O says it is read with analyze_order_v4.py as is; that script's bar is ± 0.5 × |Q1|, so the P1 bars below are read with src/analyze_order_p1.py, which uses its delta() and the frozen v4 bootstrap (QR G3 note, wording only).
1. Order-clean: the Δ_order 95% CI lies inside ± 0.56 (O, unchanged by A1). Order-sized: the CI excludes 0 and |Δ̂| ≥ 0.28 (O). Power at 81 items is reported before the read [A1].
2. B_adj = Q1_desc − Δ_order, with the same resample indices. If its CI includes 0, the −0.56 is "not separable from clause order" (O). Q1_desc stays descriptive.
3. Headline "beneficiary matters less than the request": the CIs of Q1′ and B_adj lie inside ± 1.5 LD, and their largest |endpoint| is below the lower CI bound of |D_dir|. Q1′ and B_adj are computed on the shared items, and the 81-item B_adj is reported alongside [O, A2]. If H1 fails, the sentence is dropped (O).

**Kill rule (O).** If H1 and H2 are both killed or unregistered at 8B, P1 keeps only its beneficiary half and drops the mechanism item.
