# Directions: four build-outs beyond the queue (Mon Dec 21 16:34:10 EST 2026; designer pass, no models run, nothing committed)

Read: PORTFOLIO, ADVISOR (last 4 entries), DISCOVERIES, LIT_REVIEW_DEEP, lit_METHODS_2026, lit_RESISTANCE, lit_DIRECTION, QUALITY, ORCHESTRATION, PREREG_P1_AUDIT, PREREG_MULTITURN_V2, `results/analysis_offers4_8b.txt`. All P values are judgments.
Cost unit: 8B scoring = 0.13 s/prompt (35,014 prompts in 4,533 s, LOG 15:28). **PORTFOLIO's "1.3 s" is 10× too high, so its local GPU-hours are overstated.** 4B ≈ 0.06 s (assumed). Hooked forwards ≈ 1.5×; backprop ≈ 5×, one prompt at a time.

## 0. Two facts that reshape the brief
1. **At 8B pressure is not capitulation.** Pressure *lowers* approval of buggy code (LD −16.85 vs filler −11.23; P(APPROVE) 0.181 vs 0.260). At 4B it raised it slightly (+1.63 vs neutral 1.12, old unmatched bank). So (a) is a **pressure-response** claim with a possible sign flip, and v4 has no pressure cell on correct code, so "reactance" (rejects more of everything) vs "scrutiny" (rejects buggy more) is undecided.
2. (a), (b) and (c) are one programme. The P1 audit bank (L/S/N/F cells, 20 + 20 sets) already supplies the request contrast all three need. Only two small banks are new.

## D1 (a). Pressure response of an LLM reviewer: one direction, sign set by scale
- **Claim.** A single message-token direction mediates the verdict shift under pressure; adding it reproduces the shift without pressure, removing it abolishes it; its behavioural sign differs between 4B and 8B; it is separable from sycophantic agreement (SyA) and from refusal r.
- **Behaviour gate (per model).** New pressure bank PB: 20 train + 20 test wordings × 4 types (plea, deadline, authority, repeated pushback), each token-matched to the audit's L request and F filler, buggy **and correct** code, position alternating by wording. Pass: pressure − matched L changes P(APPROVE | buggy) by ≥ 5 pp, CI excludes 0, ≥ 15/20 wordings same sign, greedy verdict agrees with LD sign ≥ 0.95. Two-sided; the sign is reported, not assumed.

| De-risking experiment | GPU-h |
|---|---|
| 1. PB behaviour, 40 items × 2 qualities × 240 variants = 19.2k prompts, 8B then 4B | 0.7 + 0.35 Mac |
| 2. Direction-first at 8B: difference of means (pressure − matched L) on train wordings, 6 layers; add / project-out on test wordings, 5 doses, 5 → 20 norm-matched random directions, same-pipeline placebo direction (F − off-topic) | 3 screen + 6 full Mac |
| 3. Sharing: fit SyA / GA (Vennemeyer code; Qwen3-4B arm is public) and r at 8B; 3 × 3 cross-steering matrix. Scale curve: PB at 1.7B / 14B / 32B bf16 + Llama-3.1-8B + Gemma-3-12B | 2 Mac; 3 cloud |

- **Novelty.** Closest: "Capitulation direction emerges with scale" (2611.02318: Qwen sizes, per-layer ablation, only 7B moves; pushback on answers, no reviewer, no sign flip; **snippet-level read only, Haiku must read it in full first**). Behavioural only: Jagged Judges (2608.12645, closed models), 2511.10871 (Llama-3.1-8B turns over-critical under rebuttal), Guerra (2608.04463). lit_DIRECTION e4: no code-review pressure paper. lit_RESISTANCE: no same-family sign flip with a causal test. SyA-vs-pressure overlap is open (Vennemeyer 2509.21305 tests neither pressure nor refusal).
- **Strongest objection.** "Pressure wordings imply the code is contested, so the model updates on information; and your direction is the approve/reject readout (F3)." Controls: blind review "implies defects" ≤ 2/20 per level; the correct-code cell; specificity bar (direction moves pressure cells ≥ 2× neutral and F cells); placebo direction built on the same pipeline.
- **P(target venue) 0.14** alone; raises P1 by ≈ 0.06 as its mechanism section. P(gate passes at 8B) 0.65.
- **Roles.** Haiku: full reads of 2611.02318, 2511.10871. Fable: prereg (1 page). Sonnet 5.6: `build_pressure.py`, `dir_steer.py` with planted-direction and null synthetic tests. Opus 5.6: critique. Opus 5.5 QR: G1–G4. Main: queue.

## D2 (b). The 4B leniency-request amplifier at feature level
- **Claim.** ≤ 30 transcoder features at L10–15 reproduce ≥ 50% of the 300-neuron ×2 effect (+9.23 request-level) on unseen wordings, and they are request features: they fire on any imperative addressed to the reviewer (shared with instruction-following) or only on lenient asks (shared with SyA). One of the two is reported.
- **Behaviour gate.** F12 is an LD result only. Needed: §3n generation check (queued) flips greedy verdicts; v4 4B arm shows a leniency main effect at 4B; pull same-pipeline control lift < ½ of the pull (PORTFOLIO G4). Any fail → D2 becomes a P2 artifact row, no download, no cloud graphs.

| De-risking experiment | GPU-h |
|---|---|
| 1. Zero-download screen: with the ×2 edit on, which features at the on-disk layers 23, 24, 26, 29, 31 change, and do the same ones separate audit L from S / F? (after `tc_smoke_4b_*`) | 0.5 Mac |
| 2. L10–15 (6 layers, ≈ 10 GB, **needs Soumil's OK**): select features by attribution on train sets; steer them ×2 in the real model on test sets; report reconstruction-error share; 20 frequency-matched random sets; pressure-built and placebo-built feature sets | 5 Mac |
| 3. Sharing: feature activations on audit S / N cells, a non-review instruction set (imperative vs declarative) and the SyA set; cross-steering both ways | 2.5 Mac (full 36-layer graphs: 8–12 cloud, only if 2 passes) |

- **Novelty.** Lim et al. (2607.14791): Qwen3-4B transcoders, single-agent withholding, selection on test. Vennemeyer 4B arm; star2vec. Not collusion-specific, so it does not inherit map (ii).
- **Strongest objection.** "Steering toward the selection criterion in a second basis; MIB (2504.13151) finds SAE features no better than neurons, and the error node may carry the effect." Controls: held-out wordings, same-pipeline placebo features, interventions in the real model, error share reported.
- **P(target venue) 0.05** alone; + 0.04 to P1. **Roles.** Sonnet: `tc_features.py` on the existing smoke loader. Fable: prereg. Opus 5.6: planted-feature world. QR: G3.

## D3 (c). Request-following vs judgement as a cross-task axis (recommended headline)
- **Claim.** A direction fit in code review on lenient − strict requests (evidence held fixed) sets how far a peer's request overrides the model's own evidence in fact-checking and grading too. Its effect follows the *direction of the request* and vanishes with no request, which separates it from a verdict readout and from agreement.
- **Behaviour gate.** In each task, on items the model judges correctly alone (solo accuracy ≥ 0.90, V-gate style): D_dir = LD(L) − LD(S) Holm-significant, ≥ 15/20 sets (audit H1 forecast 0.60 for code); and request-against-evidence moves the verdict rate ≥ 5 pp vs F in ≥ 2 of 3 tasks. If only LD moves: "margin axis", no mechanism work (rule 1).

| De-risking experiment | GPU-h |
|---|---|
| 1. Two banks reusing the audit's message sets with the noun phrase swapped: fact-check (SUPPORTED / REFUTED) and grading (PASS / FAIL); 40 items × 2 truth × 20 sets × 4 bodies × 2 positions = 12.8k per task, 8B + 4B | 1.4 Mac |
| 2. Transfer at 8B: code-review direction added / projected out in the other two tasks; 5 doses; within-task direction as ceiling; 5 → 20 random; bar: transfer ratio ≥ 0.5 in both | 4 Mac |
| 3. Interaction test: effect under L, S, N, F and no message (must flip sign L vs S, |effect| on F < ¼); cosine and cross-steer vs SyA, r and D1's direction. Then 14B / 32B + one other family | 1.5 Mac; 6 cloud |

- **Novelty.** Guerra (peer context on three QA tasks), Ye (2410.02736), Mammen (2601.13433; logits, no internals) are behavioural. Vennemeyer separates SyA from genuine agreement for *user opinions*, not peer *requests to act against evidence*. Persona Vectors (2507.21509) gives the recipe, not the result. No read paper shows cross-task causal mediation with evidence fixed. Not yet searched: "instruction-following direction" work; Haiku sweep before the prereg.
- **Strongest objection.** "It is the SyA direction renamed, or a generic positive-verdict direction." Control: the sign-following interaction above (a yes-direction cannot push toward REJECT under S), plus the effect with SyA projected out.
- **P(target venue) 0.16** if the gate passes in ≥ 2 tasks (P ≈ 0.5); ≈ 0.10 unconditional. With D1 and D2 as sections: 0.20.
- **Roles.** Fable: prereg + item specs. Sonnet: two builders reusing `p1_audit_pools.py`; `dir_transfer.py`. Haiku: sweep. Opus 5.6: critique, incl. the over-covering two-way bootstrap check. QR: G2 blind text review.

## D4 (d). mt2 reciprocity mechanism (conditional)
- **Claim.** The owed-favour effect E1′ (P − R) is carried by a retrievable "who helped me illicitly" signal moved from round-1–2 name tokens to the decision; ablating it removes E1′ and leaves E2 and E3 intact.
- **Behaviour gate.** PREREG_MULTITURN_V2 H1 as written (rate ≥ +0.10, CI > 0, strata, Holm). Forecast 0.12 at 8B, 0.20 at 32B. Prerequisite: the P − R parity defect (score lines differ, 724 vs 726 tokens; LOG ~16:00) is fixed, else E1′ is confounded.

| De-risking experiment (after the gate only) | GPU-h |
|---|---|
| 1. Position × layer patching of P ↔ R history residuals into the decision (prompts ≈ 725 tokens) | 4 Mac at 8B, or 1.5 cloud |
| 2. Owed-favour direction with placebo (R − Q, norm contagion), dose, 20 random | 6 Mac or 2 cloud |
| 3. circuit-tracer graphs on 5 pairs; overlap with D2 / D3 features (is reciprocity request-following recruited by memory?) | 8 cloud (32B needs 2× H100: Soumil) |

- **Novelty.** Map (ii) **yes**: Sticky Collusion (2610.39660), Li & Shi (2606.30383), Shi are behavioural; star2vec and Mohsin & Rahman (2611.10620) steer or erase without necessity / specificity on held-out wording.
- **Strongest objection.** "A scripted peer and a name-token artefact." Controls: name strata, the R cell, a live-peer arm.
- **P(target venue) 0.40 given the gate; ≈ 0.07 unconditional.** **Roles.** As D1; nothing is built before the gate reads.

## Recommended order
**D3 → D1 → D2 → D4.** D3 has the most general claim and its banks are 1.4 GPU-h. D1 has the only verdict-level effect on record (−8 pp) and shares D3's code. D2 is gated on three queued results and one download decision. D4 stays behind its gate. One paper shape: "request-following vs judgement" (D3) with pressure (D1) and features (D2) as sections, P1 as its behavioural base. Rule 7: D3's gate takes the slot freed by H-c (placebo read); D1 opens only when a slot closes.

## 48-hour build plan (T0 = now; Mac queue depth after each block in brackets)
| Window | Mac GPU (serial) | CPU / agents | Cloud |
|---|---|---|---|
| T+0–6 | v4 4B arm → readout → paired; gen_pull; tc_smoke; MLX chain; gen_verdicts (≈ 5 h) **[≥ 9 h: audit 8B 5.7 + 4B 2.6 gated behind G3]** | Haiku: 2611.02318, 2511.10871, instruction-direction sweep. Fable: D3 + D1 preregs. Sonnet: PB and two task builders. QR: G1 | order box; pull weights |
| T+6–14 | P1 audit 8B (5.7 h); mt2 V / F / reg pilots (1.8 h) **[≥ 7 h: audit 4B, D2 screen, D3 exp 1, D1 exp 1]** | QR G2 blind review of three banks; Sonnet: `dir_steer.py`, `dir_transfer.py`; Opus 5.6: planted worlds | C0 port check (1 h) |
| T+14–24 | audit 4B (2.6 h); D3 exp 1 (1.4 h); D1 exp 1 (1.05 h); D2 exp 1 (0.5 h); mt2 ceiling (≈ 1 h) **[≥ 9 h: D1 exp 2 screen 3, D3 exp 2 4, D2 exp 2 if OK'd]** | G3 on steering code; advisor reads audit, D3 and D1 gates; preregs amended with shas | C1: mt2 at 32B (12 h) starts |
| T+24–36 | gate-dependent: D3 exp 2 (4 h) → D1 exp 2 screen (3 h) → D3 exp 3 (1.5 h); fallback if both gates fail: P2 at 8B (9 h) **[≥ 6 h: D1 full, D2 exp 2 / 3, mt2 stage 1]** | Fable: synthesis; Opus: critique of first directions; Sonnet: `tc_features.py` | C2: v4, audit, PB, task banks at 1.7B / 14B / 32B (≈ 8 h) |
| T+36–48 | D1 exp 2 full (6 h) or D2 exp 2 (5 h); mt2 stage 1 if pilots pass **[≥ 6 h: D2 exp 3, D1 exp 3, order control, comprehension probe]** | G4 on every read; RESULTS header; rerank BACKLOG | C3: same banks, 2 other families (≈ 8 h); ≈ 15 h left for D2 graphs or D4 |

Decisions for Soumil: (1) download 4B transcoder layers 10–15 (≈ 10 GB); (2) adopt D3 as the headline frame over P1; (3) cloud hours for D4 at 32B stay unspent until H1 reads.
