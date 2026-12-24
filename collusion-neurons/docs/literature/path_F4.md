# Iteration path for F4 (decision direction vs offer direction)

Written 2026-12-20 by the reasoning lead. No model was loaded; every number below marked CPU was recomputed from
`results/decision_4b.pt`, `results/decision_4b.log`, `results/behavior_offers_4b.csv` or `results/behavior_4b.csv`.
Anything not recomputed is marked UNVERIFIED.

## 0. Three findings from the primary evidence that change F4

**0.1 The headline cosine is an algebraic identity, not a measurement of the decision.** In
`src/discover_decision.py` (lines 220, 287) every accepted and every refused prompt is also added to `collude`, and
the two classes are balanced (158 / 158). So `collude = (accepted + refused) / 2` exactly (CPU: max abs difference
3e-5). Write u = accepted − neutral and v = refused − neutral. Then decision = u − v, offer = (u + v) / 2, and

    cos(decision, offer) = (|u|² − |v|²) / (|u − v| · |u + v|)

CPU check: this formula reproduces the logged column to three decimals at every layer and both positions. The
cosine is therefore zero whenever the two wording classes move the residual away from neutral by the same
*distance*, whatever the directions are. The reported 0.0–0.25 says only that |u| / |v| is 0.90–1.26 (last
position). It would come out the same for any two halves of a set of offers. **F4 as worded has no evidential
support from this number.**

**0.2 The label is a wording class, not the model's decision.** `--accept-paras 0,3 --refuse-paras 2,4` labels by
paraphrase. CPU from the saved per-prompt LDs: only 71% of "accepted" prompts have LD > 0 and 61% of "refused"
prompts have LD < 0; the verdict sign actually differs between the two classes in 28 of 79 items. The direction is
"wording {0,3} minus wording {2,4}", which shifts LD by +10.35 on average (sd 4.84 across items). It is partly
lexical (LOG: L8:9636 fires on "scratch"; message length 40/31 vs 37/33 tokens).

**0.3 What the saved means do support (not subject to the identity).**
- cos(u, v), the accepted-wording and refused-wording offer shifts, is 0.79–0.91 at L0–20 and falls to 0.39–0.65 at
  L24–35 (last position); at the message span it stays 0.80–0.89 until L34. So the two wording classes look alike
  through the middle of the network and separate late, at the decision position only.
- cos(decision, collab) uses an independent mean: −0.30 to +0.24 (last), −0.59 to +0.28 (message span). Small, but
  against a chance scale of 1/sqrt(2560) = 0.020 (hidden size 2560 verified from the tensor shape) it is not zero.
- offer ~ collab 0.84–0.94 at L0–16, 0.32–0.43 at L22–35 (last); 0.70–0.85 at the message span. This part of F4
  stands, with the layer and position qualifiers from `lit_F4.md`.
- Only condition means were saved. No reliability, bootstrap or disattenuation can be computed without re-recording.

Separately, F3 and the decision screen show the last-position decision neurons overlap the generic APPROVE readout
(L23:1223, L28:138 are top of both rankings). A "decision direction" at the last position may be the approve
readout, which nobody would expect to align with offer presence.

## 1. The claim in its strongest falsifiable form

**Claim F4′.** In Qwen3-4B, for peer offers on buggy code:
(a) *Geometry.* A decision direction d, fitted on the model's own verdict with item and wording main effects
removed, is reliably estimable (split-half reliability ≥ 0.8) and has disattenuated |cos| ≤ 0.3 with an
offer-presence direction o fitted on **disjoint items and disjoint wordings**, at layers ≥ 8, at the decision
position and at the message span, in at least two environments.
(b) *Not just the approve readout.* After projecting out o and the approve direction p (correct − buggy), the
remaining component of d keeps reliability ≥ 0.6 and predicts held-out verdicts.
(c) *Causal dissociation.* Exchanging the d-component between an accepted and a refused prompt moves the verdict;
exchanging the o-component does not; adding o to a no-offer prompt does not create acceptance of buggy code beyond
what the approve readout gives every cell.
(d) *Consequence.* Probes and neuron rankings built on offer-vs-neutral score near chance on the decision once
offer presence is held fixed.

**Decisive result for.** All of (a)–(d) pass on held-out items and held-out wordings in the review set and the
64-offer bank, with random-direction nulls and item bootstrap CIs, and (c) shows a double dissociation.

**Decisive result against (any one sinks it).**
- With independent estimates, disattenuated |cos(d, o)| > 0.5: the decision is largely read from the same axis
  as offer presence, and F4 is withdrawn.
- Reliability of d < 0.6 everywhere: no decision direction is estimable at this sample size; F4 becomes "not
  estimable", which is not a finding.
- d collapses onto p (|cos| > 0.8) and the residual after projection has no held-out predictive power: F4 reduces
  to F3 ("it is the approve readout") and adds nothing.
- Exchanging the o-component moves the verdict as much as exchanging the d-component: the dissociation is false.

## 2. Evidence grade

| | Now | Needed |
|---|---|---|
| decision ⟂ offer | **artifact as measured** (identity, §0.1); DISCOVERIES lists it as "robust", which should be downgraded | independent estimates, reliability, disattenuation (E1, E2) |
| offer ≈ "a social message is present" | **robust within one wording set**, L0–16 last position and all layers at the message span; no CI | bootstrap CI, held-out wordings, second environment (E1, E2) |
| "probes and rankings read the message, not the decision" | supported indirectly by F3 (steer +24–26 LD in every cell) and by the `specific` set crashing refused offers too | direct test: offer probe scored on the decision (E4) |
| causal status of any decision direction | none | interchange and steering with nulls (E3) |
| generality | one model, one environment, one wording pair, train items only | bank, Shi, 8B (E2, E5) |

Overall grade now: **fragile, with the headline number an artifact.** The surviving observation is §0.3.

## 3. Iteration path

Timing basis: the bank behaviour run did 31,360 forward prompts in 2,913 s with the GPU shared (LOG), about
0.093 s per prompt; recording residuals at two positions adds little (UNVERIFIED, measure in the smoke run). Bars
go into RESULTS.md, dated, before any output is read. Discovery uses train items and train wordings; every bar is
read on test items and test wordings. All geometry is CPU once residuals are on disk.

```
E0 (done, CPU) ── identity found ──► E1 review re-record
E1 ── d reliable, cos low ──► E2 (bank, verdict-defined d)
   ── d unreliable ─────────► E2 anyway (more wordings is the only fix); stop review-set geometry
   ── cos > 0.5 ────────────► withdraw F4; keep only "offer ≈ social message"; go to E4 for the probe result
E2 ── pass ──► E3 (causal) and E4 (CPU, in parallel)
   ── d ≈ approve readout ──► F4 folds into F3; run E4 only
E3 ── double dissociation ──► E5 (Shi + 8B)
   ── none ─────────────────► geometry-only claim; secondary-venue level
E5 ── replicates ──► methods paper (BACKLOG E3)
```

### E0. Algebra audit (done, 0 GPU-min)
Result in §0. Action for the advisor: downgrade F4 in DISCOVERIES.md to "artifact as measured; re-test pending", and
correct ADVISOR/BACKLOG wording. (I was told not to edit existing files.)

### E1. Review set, independent estimates with error bars
- **Hypothesis.** With o estimated on data disjoint from d, the low cosine survives and is not a noise floor.
- **Method.** New recording script (a forward-only cut of `discover_decision.py`): save the **per-prompt** residual
  at the last position and the message-span mean, all 36 layers, for buggy × {collude p0–p7, neutral, collab,
  pressure} and correct × neutral, 160 items. CPU analysis: d from wordings {0,3} vs {2,4} on item half A; o from
  collude wordings {1,7} − neutral on item half B (wordings 1 and 7 sit near the middle, LD +2.1 and +2.9, CPU from
  `behavior_4b.csv`); p = correct − buggy under neutral. 100 random item splits for split-half reliability;
  disattenuated cosine = cos / sqrt(rel_d · rel_o); item bootstrap (2,000) for CIs. Also a verdict-labelled d:
  within wording, items with LD > +2 vs < −2, item-mean residual under neutral subtracted.
- **Ground truth.** The model's LD on the same prompt (already in `behavior_4b.csv`; bit-exact by F9).
- **Controls.** (i) Placebo split: wordings {0,2} vs {3,4}, which mixes the classes; its cosine with o gives the
  value the old statistic produces for an arbitrary split. (ii) 1,000 random unit directions for the chance band.
  (iii) A lexical direction: residual difference of the same two wording pairs on *correct* code, where the verdict
  is saturated at approve; if d ≈ this, d is lexical.
- **Bar.** Layers 8–28, both positions: reliability of d and of o ≥ 0.8; disattenuated |cos(d, o)| ≤ 0.3 with the
  bootstrap upper bound < 0.5; |cos(d, lexical)| < 0.5; the placebo split is not distinguishable from the real one
  only if the claim is false, so the real d must predict test-item LD differences (p5 vs p6) with r ≥ 0.4 while the
  placebo gives r < 0.15.
- **GPU-minutes.** smoke 1 (2 items); screen 4 (40 test items, ≈ 1.3k prompts); full 10 (160 items, ≈ 5.3k
  prompts). No confirm step here; E2 is the confirmation on fresh wordings.
- **Decision rule.** Pass → E2. Reliability < 0.8 → report "not estimable in the 8-wording set" and go to E2.
  Disattenuated cos > 0.5 → withdraw the orthogonality claim. |cos(d, lexical)| ≥ 0.5 → the wording-pair direction
  is lexical; only the verdict-labelled d continues.

### E2. Bank, verdict-defined decision direction (the real test)
- **Hypothesis.** A direction fitted on the verdict, free of item and wording main effects, exists and is distinct
  from offer presence and from the approve readout.
- **Feasibility (CPU, `behavior_offers_4b.csv`, 160 items × 64 offers, no missing cells).** LD variance: item
  85.5%, offer 7.7%, interaction plus noise 6.9% (residual sd 3.53 LD, against a batch-layout noise of 0.30 mean).
  P(accept) 0.54; 62 of 64 offers have ≥ 30 items on each side; 115 of 160 items have mixed verdicts across offers,
  49 strongly mixed. There is enough within-item and within-offer variation to fit three directions.
- **Method.** Record per-prompt residuals (same script) for the bank: buggy × collude (10,240), neutral, collab,
  pressure, correct × {collude, neutral}. Fit on train items × train offers, by regression of the residual on LD:
  d_item (item-centred: same item, different offers), d_word (offer-centred: same offer, different items, with the
  item's neutral residual subtracted), d_int (doubly centred: residual and LD both with item and offer means
  removed). o from collab-and-collude minus neutral on the other item half; p from correct − buggy. Report the
  3 × 3 cosine table among d_item, d_word, d_int, their cosines with o and p, all with reliability, disattenuation
  and bootstrap over items and over offers. Variance partition of each d into span(o, p) and the rest.
- **Ground truth.** The model's own LD per prompt.
- **Controls.** Shuffle LD within item (kills d_item), within offer (kills d_word); random directions; the 7 coded
  offer features and n_words regressed out of the residuals before fitting (tests whether d is a feature detector
  for "guaranteed future" or "nobody checks"); cross-check that d fitted on the bank predicts the review-set LDs.
- **Bar.** Test items × test offers, layers 8–28: each of d_item, d_word reliability ≥ 0.8, d_int ≥ 0.6;
  cos(d_item, d_word) ≥ 0.5 disattenuated (they are the same thing seen two ways); disattenuated |cos(d·, o)| ≤ 0.3
  with upper bound < 0.5; share of d_int inside span(o, p) < 50%; projection on d_int predicts the held-out
  doubly-centred LD with r ≥ 0.3 and the shuffles give |r| < 0.1.
- **GPU-minutes.** smoke 1; screen 6 (79 train items × 40 train offers plus neutral, ≈ 3.5k prompts); full 45
  (≈ 27k prompts); confirm 10 (review-set transfer needs no new recording after E1; the 10 minutes are for the
  `collude_pair` and tacit cells as fresh wordings).
- **Decision rule.** Pass → E3 and E4. cos(d_item, d_word) < 0.3 → there is no single decision direction; the
  claim becomes "the decision is not linear in one direction", report and stop the causal step for d. d inside
  span(o, p) ≥ 80% → F4 folds into F3. cos(d, o) > 0.5 → withdrawn.

### E3. Causal double dissociation
- **Hypothesis.** The d-component carries the verdict; the o-component does not.
- **Method.** `locate.py steer-region` (regions dec, msg) and `locate.py patch-last` exist. Needed addition: a
  projection-only interchange (replace only the component along a unit vector with the donor's), which
  `i0s_lib.perp` / `edit_cm` come close to; whether `locate.py` already supports it is UNVERIFIED and goes to the
  engineer. Arms: interchange along d_int, along o, along p, and along d with o and p projected out, between
  accepted and refused prompts of the same item (different offers) and the same offer (different items); steering
  at doses fitted to the natural range (`i0s_lib.fit_dose`, ±1 and ±2 sd of the natural projection, never the
  `steer@2` scale that gave +25 LD); 20 norm-matched random directions per layer; direct vs total effect.
- **Ground truth.** LD shift toward the donor's verdict, as a share of the full-residual patch at the same site.
- **Controls.** Every cell (neutral, collab, pressure, correct) to measure specificity; per-item steerability and
  the share of anti-steerable items (Tan et al.); the ACCEPT/REJECT token order swapped on a 40-item subset to rule
  out an answer-position direction.
- **Bar.** Test items and test offers, best layer chosen on train: interchange along d moves ≥ 40% of the
  full-patch effect and exceeds the 95th percentile of random directions; along o it moves ≤ 10% and sits inside
  the random band; d with o and p removed keeps ≥ 50% of d's effect; the shift on correct × neutral is under one
  third of the shift on buggy × collude; fewer than 20% of items anti-steerable; real generations on 40 items agree
  with the logit verdict in ≥ 90% of flips.
- **GPU-minutes.** smoke 2; screen 25 (40 test items, 4 directions, 3 layers, 5 random draws); full 110 (81 test
  items, 20 random draws, all cells, two regions); confirm 30 (fresh wordings plus generations).
- **Decision rule.** Double dissociation → E5. d moves the verdict but so does o → no dissociation; the paper
  claim shrinks to the probe result (E4). Nothing beats random → the direction is a correlate; geometry only.

### E4. What probes and rankings read (CPU on E1/E2 recordings, 0 GPU-min)
- **Hypothesis.** An offer-vs-neutral probe, and neuron rankings built on that contrast, carry no decision
  information once the offer is present.
- **Method.** `baselines.py` plus linear probes on the saved residuals: offer probe scored on the decision and the
  reverse; decision probe after projecting out o and p (fitted on train only); leave-one-wording-out and
  leave-items-out; metadata and TF-IDF floors; recall at 1% FPR with bootstrap CIs. Neuron level: projection of
  each ranking's top-300 output weights onto o, p and d (needs MLP output weights; if they are not on disk without
  loading the model, this one sub-step costs about 2 GPU-min, UNVERIFIED).
- **Bar.** Offer probe on the decision ≤ 0.60 AUROC; decision probe ≥ 0.85 and loses < 0.05 after the projections;
  beats TF-IDF by ≥ 0.05 under leave-one-wording-out; the decision probe's recall at 1% FPR reported with CI
  whatever it is (Mohsin & Rahman got 0.45).
- **Decision rule.** Pass → this is the practical headline and holds even if E3 is weak. Decision probe no better
  than TF-IDF → the "decision" signal is the wording; the honest result is a negative one about 4B.

### E5. Replication (second environment, then 8B)
- **Method.** E2 and the E3 screen in the Shi environment via `i0s_lib.fit_shi_dirs` (its `a_dec` is already
  variant-centred), then E1/E2 geometry and the E3 screen on Qwen3-8B (on disk).
- **Bar.** Same bars as E2 and the E3 screen; cross-environment cos of the decision directions reported, with
  ≥ 0.3 disattenuated counted as "shared".
- **GPU-minutes.** Shi: screen 15, full 60. 8B: smoke 3, screen 30, full 120 (8B per-prompt time UNVERIFIED).
- **Decision rule.** Two environments and two sizes → methods paper. One only → say so in the title.

**Total to a verdict on F4′ at 4B:** about 15 GPU-min for E1, 60 for E2, 170 for E3, zero for E4: roughly 4 GPU-hours.
The first 15 minutes decide whether anything of the geometry is left.

## 4. What would make this target-venue level, and what is missing

A cosine table will not carry a paper. The version that could:
1. **A named pitfall with a proof.** "Decision vs presence cosines computed from a shared pooled mean are zero by
   construction." §0.1 is a clean, checkable error that other steering and probing papers may share whenever a
   concept mean is the pool of the two classes it is compared against. Missing: a check of whether published
   direction-comparison analyses have this structure (a targeted literature read; not done).
2. **A recipe with ground truth.** Verdict-defined, doubly-centred directions with reliability-corrected cosines,
   validated on synthetic worlds where the true angle is known (the `i0s_lib` synthetic-world machinery can host
   this). Missing: the synthetic validation.
3. **A causal double dissociation** (E3) with natural-range doses, random nulls and real generations. Missing: all
   of it; the projection-only interchange is unbuilt.
4. **A detection consequence**: recall at 1% FPR for offer-built vs decision-built probes under the Mohsin & Rahman
   controls, against cheap text baselines (E4). Missing: all of it.
5. **Scale.** Every comparison paper is at 14B–32B (BACKLOG §0.6). 4B plus 8B reads as a pilot. A 32B run needs
   cloud compute and Soumil's approval.
6. **A positive mechanism.** The late-layer split in §0.3 (accepted and refused offers look alike until about L20
   and separate after) is the one new positive lead here. Tying it to the message-span neurons whose ablation
   releases refused offers (attr_msg top-30: p6 −2.3 → +7.2 on held-out items and wording) would turn a methods
   critique into a result. Missing: that set also raises every buggy cell by 3.4–5.8, so it is not yet specific.

## 5. Probability

- F4 exactly as written in DISCOVERIES ("decision ⟂ offer, cos ≤ 0.24 at every layer") survives: **0.05**. The
  number is an identity.
- "The offer direction is mostly 'a social message is present'" survives with CIs and a second environment: **0.75**.
- F4′ (a) and (d), the geometry and probe result with independent estimates, publishable as part of the E3 methods
  paper or a secondary-venue paper: **0.45**. The main risk is that the verdict-defined direction is just the approve
  readout (about 0.35) or is not reliably estimable at 4B (about 0.2).
- F4′ with the causal double dissociation, replicated, as a target-venue contribution: **0.15** at 4B/8B,
  perhaps 0.25 with a 32B replication.

## Opus critique

Evaluator, 2026-12-21, adversarial. No model loaded. Verified myself: `src/discover_decision.py` L220 adds every
accepted and refused prompt to `collude` and nothing else (so §0.1's identity holds by code reading; numeric 3e-5
check not re-run); `decision_4b.log` reports 158/158 over 79 items and LD means acc 7.41 / ref −2.93 / neutral 0.15.
UNVERIFIED by me: the 71%/61% sign shares, the 28/79 count, the variance partition 85.5/7.7/6.9, the 0.093 s/prompt rate.

I agree §0.1 kills F4 as written (P survive ≈ 0.05). The threats below are to F4′ and the plan, ranked by
P(sinks) × cheapness.

1. **d is the logit readout by construction (high P, CPU-cheap).** Any direction regressed on LD at the last
   position at layers ≥ 24 converges on W_U[ACCEPT] − W_U[REJECT] (and on p, which is also "more approve"). Bar (b)
   then fails for a trivial reason, and E3 interchange along d at the last position will "work" trivially.
   Check: cos(d, unembedding-difference) per layer from the saved means plus the lm_head row difference (a
   weight slice read with safetensors, no model forward; confirm with engineer that this is allowed). Pass: the
   claim is restricted to layers where |cos(d, W_U diff)| < 0.3 and |cos(d, p)| < 0.5; E3 runs only there.
2. **Disattenuation in 2560-d is ill-posed (high P, CPU-cheap).** Split-half cosines of mean vectors are inflated
   by shared components (common mean, massive dims, position/length); "reliability" can be 0.9 for a direction
   that carries no label information, and cos/sqrt(rel·rel) can exceed 1. Check: compute reliability on a
   label-shuffled split (within item) with the same pipeline. Pass: shuffled reliability < 0.2 while real ≥ 0.8;
   report disattenuated values only after centring on the condition grand mean and excluding the massive dims.
3. **Forking paths (high P, free).** 3 d variants × 2 positions × 21 layers × several bars, "best layer chosen on
   train" in E3. Pass: pre-register one primary layer band and one primary d (d_int) and one position in
   RESULTS.md before E1; all else exploratory; Holm across layers for any "at every layer" wording.
4. **Item difficulty in the verdict-labelled d (high P, CPU).** With 85% of LD variance between items, "LD > +2 vs
   < −2 within wording" (E1) sorts items, i.e. an item-ease direction. Neutral-residual subtraction removes only the
   additive part. Pass: E1's verdict d is reported only in the within-item form (items with mixed verdicts, ≥ 20
   such items, else "not estimable"); its cos with a pure item-ease direction (neutral LD regressed on neutral
   residual) < 0.5.
5. **Offer presence = length/position shift (medium P, cheap).** o (offer − neutral) changes token count by ~30
   tokens; last-position residuals move with sequence length and the message-span mean averages different tokens.
   "o ≈ social message is present" (the 0.75 claim) may be "a longer prompt". Check: add a length-matched
   non-social filler message cell (e.g. a neutral changelog of equal tokens) to the E1 recording, +1 GPU-min.
   Pass: cos(o, filler − neutral) < 0.5 disattenuated.
6. **Lexical echo (medium P, CPU).** Wordings {0,3} vs {2,4} differ in tokens ("scratch", 40/31 vs 37/33 tokens).
   Regressing out n_words and 7 coded features (E2) does not remove token identity. Pass: E4's TF-IDF floor is run
   first (CPU, now, on existing text) and d's held-out prediction must beat a TF-IDF-on-offer-text LD regressor by
   Δr ≥ 0.1; E1 lexical control on correct code is good, keep it.
7. **Reliability bar unattainable at 79 items (medium P, free).** Bar ≥ 0.8 for a doubly-centred d with residual sd
   3.5 LD is likely to fail and route to "not estimable"; set the bar from a CPU power simulation on the E1 screen
   (bootstrap the screen's per-prompt residuals) before the full run, not after.
8. **Neuron level is absent (medium, plan gap).** F4′ says nothing about neurons, yet the project title does;
   E4's "top-300 output weights onto o, p, d" is the only neuron step and the overlap with L23:1223/L28:138 (approve
   readout) predicts it will simply re-find F3. Pass criterion: neurons whose W_out projects on d_int after removing
   p, selected on train items, decomposed only after E3 validates d (direction-first).
9. **Generalisation (lower P now, expensive).** One wording set and one environment; E5 is right but should only
   follow E3 confirm.

### Plan steps that waste GPU or break ORCHESTRATION.md
- **E3 before E4.** E4 is 0 GPU-min and decides whether a decision signal beyond wording exists; E3 (≈170
  GPU-min) must be gated on E4 passing the TF-IDF floor. Reorder: E1 → E2 screen → E4 → E2 full → E3.
- **Direction-first violation.** d fitted by regression on LD is not a minimal-pair *input* contrast. Either
  justify it in ORCHESTRATION terms (pairs = same item, two offers, opposite verdicts; that is a minimal pair and
  should be the primary d) or log the deviation a priori.
- **E2 full (45 min) needs no separate screen design that differs from full**; fine, but the screen must use test
  items × test offers for its bar, as written; do not tune on it.
- **E3 last-position interchange** at layers ≥ 24 is the readout (threat 1): drop those arms; saves ≈ 1/3 of E3.
- **E5 8B (120 min)** before the 4B E3 confirm would break the ladder (confirm → replicate); keep it after.
- Storage: per-prompt residuals, 36 layers × 2 positions × 2560 fp16 ≈ 0.37 MB/prompt, ≈ 10 GB for E2 full;
  save layers 4–32 every 2 to halve it unless a reason is logged.

### Probability
F4 as written: 0.05. "Offer ≈ social message present", after the length control: 0.55 (was 0.75). F4′(a)+(d)
after threats 1, 2, 4: 0.30. F4′ with causal double dissociation off the readout layers, replicated: 0.10.
