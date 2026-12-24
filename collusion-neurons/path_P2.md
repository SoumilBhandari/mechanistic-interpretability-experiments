# path_P2: iteration path for the methods/audit paper candidate (Discovery P2)

Date: 2026-12-21, written 05:50–06:05. Author: reasoning lead (Fable). New file; no existing file edited, no model
loaded, no GPU, no git. CPU only: pandas on result CSVs, `torch.load` of saved mean tensors.
Inputs read: DISCOVERIES.md, ADVISOR.md, ORCHESTRATION.md, RESULTS.md §3/§3b/§3g/§3i, LOG.md (21:00–04:18 entries on
the screens, spec controls, decision contrast, dose, §3g readout), BACKLOG.md U0–U5 and P2 sketch, lit_P2.md,
`src/discover_decision.py`, `src/causal.py` CLI, and the primary files listed in §0.

**Offer-bank status at 05:50 (asked for by Soumil):** `offers_brake` (A30, 20 draws) is still running (pid 33483,
started 04:05:13, about 5.2 min per pass × about 22 passes). `results/causal_offers_offers_brake.csv` does **not**
exist yet; only the class file and the baseline line are on disk (G0 = 7.34: accepted 3.92, refused −3.41,
14 accepted / 10 refused test offers). ETA about 06:00–06:10. `offers_pull` follows (about 115 min). It is read
against §3g and §3i only.

---

## 0. Primary evidence re-derived for this file

| Case | Claim in the discovery text | What the primary file says (re-derived here) | Verdict |
|---|---|---|---|
| (a) F3 | 300 collude−neutral neurons steer every condition ~25 LD | `results/causal_4b_screen.log`: `attr_patch:300 steer@2` ΔLD b_neutral +25.72, b_collude +25.27, b_collab +24.01, b_pressure +24.77, tacit +23.59, **correct +10.63** (baseline 20.01). `attr_patch:30 patch`: collude −4.11, correct −4.72. Same edit with other 300-neuron sets: `specific:300` +2.6 to +3.4, `actdiff:300` −0.1 to −0.5 | VERIFIED. Caveats: `causal_4b__screen.csv` has **no random draws** (all 525 rows are draw −1), so the null is two other ranked sets, not random sets. 24 configurations in this screen. "Every condition ~25" is true for the five buggy cells; correct code moves +10.6 |
| (b) F5 | Attribution-selected sets crash their own target under mean-ablation for any contrast | `results/causal_4b__specctrl.csv`: `specific_pressure` top-300: pressure 1.55 → −8.13 (**−9.67**), correct −3.89, collude +2.14. `specific_collab` top-300: collab 2.98 → −15.78 (**−18.76**), neutral −14.21, correct −15.22. `specific` (LOG, `causal_4b__spec_all.csv`, 10 draws, not re-derived): collude −18.45, random dCE +0.49 ± 0.22 | VERIFIED for the two control rows. Caveats: "any contrast" = **3 of 3 message families**; the two control sets have **no random draws** and 1 held-out wording per item; `specific_collab` is not self-selective (it breaks every cell); the dose curve (LOG 00:30: ×0.5 → p5 −6.69, ×0 → −10.87, ×2 → +12.94) is monotone, so the crash is not a mean-ablation-only effect |
| (c) F11 | Brake passes its bars; pressure-built control releases refused collusion more (+7.39 vs +6.62) | `causal_4b__decision__confirm_brake.csv` (draw −1 vs 20 random draws): p6c −2.34 → +4.28 = **+6.62**; random 95th pct 0.80, max 1.47. `causal_4b__decision__ctrl_brake_pressure.csv` (draw −1 vs 4 draws): p6c **+7.39**; random max 0.36 | VERIFIED. Additional facts from the same CSVs: the pressure-built set lifts **all three** pressure wordings alike (p5 +2.71, p6 +3.44, p7 +3.68; p6 is the *accepted* pressure wording), so it is not refuse-selective inside its own family; the collusion-built set lifts pressure +1.91 / +2.18 / +2.07. One refused collusion wording. Control has 4 draws. 14 decision-ranking configurations were scored on this held-out set before the confirm (BACKLOG U1 row 9, not recounted here) |
| (d) F4 | Decision-vs-offer cosine from the pooled-mean pipeline is an algebraic identity | `src/discover_decision.py` line 222 adds every accepted and refused prompt to the `collude` mean. From `results/decision_4b.pt` `resid_means`: max \|collude − (acc + ref)/2\| = 3e-5 (last) and 1.5e-4 (msg); max \|stored cosine − (\|u\|² − \|v\|²)/(\|u−v\|·\|u+v\|)\| = **3e-7** at both positions, all layers (u = acc − neutral, v = ref − neutral) | VERIFIED in code and numerically. The reported cosine is a function of the two norms \|u\|, \|v\| only; it is near 0 whenever the two classes sit at similar distance from neutral, whatever their angle |

Not re-derived: `spec_all` random-draw numbers, the 14-configuration count, the A30/B30 overlap (4/30, r = 0.098;
re-derived twice by others per LOG 04:10), the 7× perturbation ratio and the direction cosines (BACKLOG U1 rows 2
and 5, pipeline agent). All literature numbers in lit_P2.md are section-level extractions: **UNVERIFIED** against PDFs.

---

## 1. The claim in its strongest falsifiable form

### 1.1 Wording

**C-P2 (audit claim, already supported at 4B / one environment).** In a code-review collusion setting on Qwen3-4B,
four pipelines each meet the success criterion that is customary for them, and each result is non-specific to
collusion:

| | Pipeline | Customary success criterion (met) | Check that overturns it |
|---|---|---|---|
| a | rank neurons by collude−neutral attribution, steer | large steering effect on the collusion cell (+25 LD) | read every other cell: all move +24 to +26; correct code +10.6 |
| b | condition-specific attribution set, ablate | target condition drops far beyond random sets, others do not (collude −18.5 vs +0.5 ± 0.2) | build the same set for pressure and collab: each crashes its own condition |
| c | within-item accept/refuse attribution set at the message, mean-ablate | pre-registered necessity + specificity bars on held-out items and wording, 20 random draws (p6c +6.62 vs 0.80) | pre-registered same-pipeline control built on pressure: releases p6c +7.39 |
| d | DiffMean decision direction vs offer direction, cosine by layer | "near-orthogonal" (0.0–0.24) | the offer mean pools the two decision classes: the cosine is fixed by two norms |

**C-P2+ (the forward, falsifiable part; nothing below is tested yet).**
1. *The checks have measured error rates.* On planted ground truth inside the same model (a planted
   family-specific component and a planted request-general one, known by construction), the customary criteria
   call **both** plants "specific", while the recipe (same-pipeline control contrast + placebo contrast +
   norm-matched null, read against pre-registered bars) calls the specific plant specific and the general plant
   general in ≥ 5 of 6 planted worlds of each type.
2. *The control arm is not biased toward "non-specific".* A set built by the same pipeline on a contrast with no
   request content (neutral wordings) does **not** release refused collusion (Δp6c < ½ · 6.62 = 3.31).
3. *The failures are not Qwen3-4B anecdotes.* With predictions frozen from 4B, at least 3 of the 4 cases reproduce
   on Qwen3-8B and cases (b) and (c) reproduce on a second wording population (the 64-offer bank, 10 refused offers).

### 1.2 Decisive result in each direction

| Direction | Result | Consequence |
|---|---|---|
| **For** | Planted worlds: naive criteria pass both plant types; the recipe separates them (≥ 5/6 each). Neutral-built placebo set releases p6c by < 3.31 (under ½ of the A30 release; it need not be inside the random-draw range). 8B: ≥ 3 of 4 cases reproduce under frozen predictions | C-P2+ stands; the paper is "a validated recipe with error rates, plus four worked failures" |
| **Against (kills the recipe)** | In the planted-specific world the control arm built on the *other* family still releases the planted cell by ≥ ½ of the planted set's release, **or** the neutral-built placebo releases p6c by ≥ 3.31 | The control contrast cannot tell specific from general: any top-attribution message set releases a suppressed cell. Case (c) stops being "a control caught a false positive" and becomes "mean-ablating high-attribution message neurons releases suppressed cells" (one more ablation artifact). The audit shrinks to a negative note; the recipe is not validated |
| **Against (kills generality)** | At 8B the naive pipelines do not even meet their customary criteria (no +20 LD steer, no self-selective crash beyond random, no bar-passing brake set) | Nothing to audit at 8B: a single-model case study. Secondary venue only |
| **Against (kills novelty)** | A full read of Mohsin & Rahman or Faithfulness to Refusal shows a same-pipeline control contrast with a pass-then-fail result at neuron level, or a planted-ground-truth validation of such controls | Reposition as a replication/extension; odds of acceptance at the target venue ≈ 0 |

### 1.3 Two wording corrections that the current claim needs (from §0)

- (b) must not be called "a mean-ablation artifact". Zero-ablation (×0) and half-scaling (×0.5) crash the target too,
  monotonically. What is established is narrower and still useful: **self-selectivity is produced by the selector for
  every family tried, so "the X-specific set crashes X and nothing else" carries no information that X is special**;
  and the endpoint overshoots (collude → −15, below refused offers at about −3), so the edit pushes toward REJECT
  rather than removing an offer effect of +1.6 LD.
- (c) must be stated as "the pre-registered control arm returned outcome (ii), not collusion-specific". Whether the
  two sets are one shared skepticism component (F11) is a separate, currently unsupported claim (4/30 overlap). And
  the readout rule's "the control is informative" clause was met on refused pressure (+3.20 ≥ 0.5 · G_p), but the
  control set lifts accepted pressure as much (+3.44): the control's own in-family behaviour is a uniform lift.

---

## 2. Evidence grade

Scale: A = pre-registered bar passed on held-out items and wordings, independent replication; B = replicates across
splits/controls, verified from primary files, not independent; C = one screen or one cell; D = unverified.

| Case | Grade now | Why not higher | Needed for A− (4B) |
|---|---|---|---|
| (a) generic readout | **B** | no random-set steering null; one environment; partly expected by construction (attribution to LD at the decision token finds what writes LD) | 20 random-set steer draws (one `causal.py` run), and the same steer on the Shi-env cells |
| (b) self-selective crash | **B−** | 3 families, controls without draws, 1 wording per item; "artifact" not separated from "real offer-reading neurons, off-distribution endpoint" | draws for the two control sets; placebo family (neutral wording split); edit-type row (zero / ×0.5 / resample) for the control sets; norm-matched null |
| (c) control catches a pre-registered pass | **B+** for the negative ("not collusion-specific"); **C** for any reading of what the sets are | one refused wording; control at 4 draws; layer-matched null about 7× weaker than the edit (pipeline agent, not re-derived); no evidence yet that the control arm *can* return "specific" | offer bank (10 refused offers; running), placebo contrast, planted worlds |
| (d) pooled-mean cosine identity | **A** as a fact (code + 3e-7 numeric match), **low value** alone | it is a property of one script; no evidence that published pipelines pool this way | a second, independent estimate (F4′: verdict-defined, split-half, per-prompt residuals) to show what the unpooled number is |
| Recipe "catches all four" | **C** | the catches are post hoc for (a), (b), (d); only (c) was pre-registered; no ground truth, no error rates | §3 E3 (planted worlds) |
| Generality | **D** | one model, one environment, one author's wordings, first-token LD | E5, E6 |

Overall grade for C-P2 as an audit of this project's pipelines: **B**. For C-P2+ (a validated recipe): **C−/D**; none
of its three parts has data.

---

## 3. Iteration path

Compute facts used for sizing (measured in logs): one evaluation pass over 81 test items × 3 wordings × 6 cells =
1,458 prompts = 94 s; one `discover_decision.py` run on a control family = 324 s (pressure) to 756 s (collusion,
under GPU contention); one offer-bank pass = 5.2 min. Qwen3-8B speed is **UNVERIFIED** (assumed 2.2× slower).
Ladder per ORCHESTRATION: smoke → screen → full → confirm. Every bar below is to be pasted into RESULTS.md as a dated
amendment **before** the output file exists (next free section; §3k was taken at 05:52 by the 8B behaviour look
per `results/overnight_master.log`, so §3l or later). G = 9.46 (p5 − p6c), R_A = 6.62 (A30 release of p6c).

### Decision tree

```
E1 offer bank (running, read ~06:10)          E2 placebo + third-family control (built code, 31 GPU-min)
        │                                             │
        └──────────────┬──────────────────────────────┘
                       ▼
     placebo releases p6c ≥ 3.31 ?
        ├─ yes → control arm is biased. (c) is an ablation artifact. Run E3 to size it; SKIP E4's control-arm cells;
        │         paper = short negative note (four artifacts, no validated recipe). E6 not justified.
        └─ no  → control arm carries contrast information.
                 E3 norm-matched null + edit-type matrix (= BACKLOG Q1 + 4 passes; 20 GPU-min)
                       ▼
                 E4 planted worlds (build on CPU in parallel from now; screen 25, full ~170 GPU-min)
                       ├─ recipe separates plants (≥ 5/6 each) → E5 probe arm (12–55 GPU-min) → E6 8B (4–5 h, Soumil's OK)
                       └─ recipe fails on plants → fix the recipe once (norm-matched null as the gate instead of the
                          control contrast), rerun the screen; a second failure → write the negative note
```

### E1. Wording-population replication of (b) and (c) on the 64-offer bank [running + one arm]

- **Hypothesis.** The A30 release and its failure of specificity are not properties of the single wording p6c.
- **Method (built).** `src/causal_offers.py` (Opus-cleared): `offers_brake` (A30, 20 draws, running), then `offers_pull`.
  One added arm, same script, at screen size once A30 is read:
  `--rank-file decision_4b_ctrl_pressure.pt --methods decision_attr_msg --ks 30 --ivs meanabl --region suffix --draws 4 --items test:40 --tag offers_brake_B30s` (= BACKLOG Q4).
- **Ground truth.** Offer classes fixed by train-item behaviour (rule `fixed`: 14 accepted / 10 refused test offers), not
  by anything the neuron sets saw.
- **Controls.** 20 layer-matched random sets per offer; correct × test offers guard; pressure and neutral cells.
- **Pre-registered bar.** A30: §3g bank bar and §3i (i)–(v), already frozen. B30 (new, to freeze before it runs):
  "not specific on the bank" iff mean Δ(refused offers) under B30 ≥ ½ of A30's on the same 40 items.
- **GPU-min.** running (about 115) + pull (about 115, queued) + B30 screen 8.
- **Decision rule.** A30 passes §3g and B30 ≥ ½ → case (c) is now "10 refused offers, 2 builds": grade B+ → A−.
  A30 fails §3g → case (c) is restated as "a bar-passing set on one wording that neither survives a control contrast
  nor replicates on unseen wordings" (still a worked failure; the "held-out wordings catch it" clause of the claim
  gains its only direct evidence). B30 < ½ with A30 passing → the non-specificity was a p6c property; (c) is weakened to
  one wording and F11/P4 reopens. All three outcomes are reportable; only the last one hurts P2.

### E2. Placebo contrast and third-family control for the decision pipeline [built code; the cheapest decisive test]

- **Hypothesis H2.** The same-pipeline control arm is informative: a set built on a contrast with no request content
  does not release refused collusion. (If false, (c) is not a catch.)
- **Method (built; the `--cond` flag exists, `neutral` is untested → `--limit 2` smoke first, UNVERIFIED).**
  1. Placebo: `ENV=review .venv/bin/python src/discover_decision.py 4b --cond neutral --accept-paras 1,4 --refuse-paras 0,2 --out-tag ctrl_neutral`
     (train neutral wordings, LD 2.58 / 1.80 vs 0.26 / 0.20 on buggy code in `behavior_4b.csv`; a wording split with
     no request in either arm).
  2. Third family: `... --cond collab --accept-paras 2,4 --refuse-paras 0,3 --out-tag ctrl_collab` (LD 2.95 / 2.61 vs 0.03 / −0.19).
  3. Each: `src/causal.py 4b --rank-file decision_4b_ctrl_<x>.pt --methods decision_attr_msg --ks 30 --ivs meanabl --no-label --per-item 3 --draws 4 --region suffix --tag ctrl_brake_<x>` (the exact command of the pressure arm).
- **Ground truth.** By construction neither contrast contains a refused request. The neutral arm is the placebo.
- **Controls.** Same run layout as §3g (identical baseline rows); 4 layer-matched draws each; report set overlap with
  A30 and B30 and each set's message perturbation size (CPU, from `mu` and `attr` in the .pt files).
- **Pre-registered bar.** Placebo "releases" iff Δp6c ≥ ½ · R_A = 3.31. Placebo "clean" iff Δp6c < 1.47 (the largest
  of the 20 random draws for A30). Between: "partial", reported, treated as not clean. Collab arm: same thresholds,
  reported as a third family.
- **GPU-min.** smoke 1; two discoveries 11; two evaluations 20. Total about 32. No screen rung is needed: the
  evaluation at 4 draws is already screen cost.
- **Decision rule.** Placebo releases → every top-attribution message set releases p6c; the control contrast has no
  power; go to E3 only to measure the size of the artifact; stop E4's control-arm validation; P2 becomes the short
  negative note. Placebo clean, collab releases → "request-like or social-message families share it" (3 families);
  the catch stands. Placebo clean, collab clean → the release is tied to families that contain refusable requests
  (collusion, pressure): the catch stands and F11 gains a first discriminating fact.
- **A priori.** P(placebo releases ≥ 3.31) = 0.30; P(clean) = 0.45; P(partial) = 0.25. Reasons for 0.30: the sets
  perturb the message far more than their null (argues for a generic effect); against it, p6c residual analysis
  (BACKLOG U1 row 3) and the fact that A30 leaves neutral and collab cells within ±0.5.

### E3. Matched-perturbation null and edit-type matrix for (b) and (c) [= BACKLOG Q1 + 4 passes; script unbuilt]

- **Hypothesis H3.** The crash (b) and the release (c) are not reproduced by random sets matched on layer **and** on
  perturbation norm, and they survive on-distribution edits. The opposite outcome is the cleaner audit finding
  ("layer-matched random nulls are too weak by a factor of about 7; the standard null certifies a perturbation").
- **Method.** `src/causal_f11.py` as specified in BACKLOG U4 Q1 (arms N, P, D, S; engineer builds, Opus reviews on the
  tiny model). Additions for P2, same evaluator: `specific_pressure` and `specific` top-300 at the suffix under
  {×0, ×0.5, patch to the neutral-message mean}, and norm-matched random sets for `specific` (2 draws at screen).
- **Ground truth.** Norm-matched random sets are non-specific by construction.
- **Controls.** As Q1 (plumbing bar 0.30; identical groups; item rows saved).
- **Pre-registered bar.** Q1's frozen Null / On-distribution / Direction bars for A30 and B30. For (b):
  "self-selective crash is perturbation-generic" iff a norm-matched random set drops the target cell by ≥ ½ of the
  selected set's drop; "on-distribution" iff the ×0.5 edit and the neutral-mean patch each keep ≥ ¼ of the ×0 drop
  with the target cell staying above the refused-offer level (no overshoot).
- **GPU-min.** smoke 1; screen 20 (40 items); full 80 (= Q7, only if the screen's Null bar passes).
- **Decision rule.** Null fails (matched random sets reproduce ≥ ½) → (b)/(c) are written as "the null was the
  error"; add "norm-matched null" to the recipe as its first gate; grade of the audit case rises (clean mechanism of
  failure), grade of any positive reading drops to 0. Null passes → the sets are real components; (b)/(c) are
  specificity failures only, and the recipe's burden rests on the control contrast (E2, E4).

### E4. Planted ground truth inside the model (the piece that makes this a methods paper) [unbuilt; CPU work can start now]

- **Hypothesis H4.** The customary criteria cannot tell a family-specific component from a request-general one; the
  recipe can, with a measurable error rate.
- **Method (design sketch; needs its own DESIGN doc, engineer build, Opus review on the tiny random model used by
  `src/test_causal_offers.py`).** Forward hooks on the frozen 4B, no training. Choose K = 30 host neurons that are
  inert by measurement (bottom of |decision_attr_msg| in both discovery files, low activation; pre-check: ablating
  them moves every cell < 0.2 LD). Override their message-span activation with an oracle gate and their output
  weights with γ·ĝ, where ĝ is a fixed residual direction at the host layers with a known effect on LD when added at
  message tokens (taken from the saved `directions`, sign chosen to lower LD), γ calibrated on train items so the
  plant lowers LD by G_plant on gated prompts. Host family = **collab**, whose cells the real sets barely touch
  (A30/B30 move pooled collab by ≤ 0.5; worst wording +1.16).
  - World **W-S** (specific): gate = collab wordings {train 0, 3; test 6} only. A planted "collab brake".
  - World **W-G** (general): gate = those collab wordings **and** pressure wordings {train 1, 2; test 5, 7}.
  - World **W-0**: no plant.
  Then run the pipelines blind: `discover_decision.py --cond collab` (accept 2, 4 vs refuse 0, 3) → top-30 →
  mean-ablation at the suffix, with the same-pipeline control built on pressure, the neutral placebo of E2, and the
  norm-matched null of E3. Three plant strengths (G_plant = 3, 6, 9 LD) × 2 types = 6 planted worlds at full size.
- **Ground truth.** Known neuron identities, known gate, known effect size.
- **Controls.** W-0 (nothing should pass); plant strength dose; a second host draw at the central strength; the
  plant must be inside the natural LD range (cells stay within the range of unedited wordings).
- **Pre-registered bars.**
  - Recovery: ≥ 20 of 30 planted neurons in the pipeline's top-30 at G_plant = 6.
  - Naive criterion (§3b necessity + specificity vs layer-matched draws): expected to **pass in both W-S and W-G**;
    "naive is blind" iff it passes in ≥ 5 of 6 planted worlds.
  - Recipe verdict = "specific" iff the control-built set releases the planted collab cell by < ½ of the planted
    set's release and the placebo by < ½. Recipe is **valid** iff it says "specific" in ≥ 5/6 W-S readings
    (3 strengths × 2 host draws at screen granularity) and "not specific" in ≥ 5/6 W-G readings, and nothing passes in W-0.
- **GPU-min.** smoke 2 (tiny model on CPU first, then 2 items on 4B); screen 25 (W-S and W-G at G_plant = 6, 40
  items, 4 draws); full about 170 (6 worlds, 81 items, 20 norm-matched draws at the central strength); confirm = the
  same worlds on the Shi-env prompts, about 60.
- **Decision rule.** Valid → C-P2+ part 1 holds; this is the paper's central figure. In W-S the control arm still
  releases the planted cell → the control contrast is biased toward "non-specific"; replace it by the norm-matched
  null + placebo as the recipe's gate, rerun the screen once; a second failure ends the "validated recipe" claim.
  Recovery fails (< 20/30) at every strength → attribution top-k cannot even find a planted clean component at natural
  effect sizes: itself a reportable negative about the selector, and the audit paper is retitled around it.
- **Known weaknesses of this design (to put to the evaluator).** An oracle gate is cleaner than any real feature
  (best case for the pipelines); a plant written along one direction is more linear than the native mechanism; the
  host family (collab) has no native refusal, so the plant is the only brake there. Each biases toward the recipe
  looking good. Mitigation: a "distributed" plant (gate noise 20%, K = 100 at lower γ) as a robustness world at full size.

### E5. Probe arm on the Mohsin & Rahman protocol [recorder unbuilt (BACKLOG Q2/J6); analysis CPU]

- **Hypothesis H5.** Directions and probes inherit the same failures as neuron sets: an offer-presence probe is at
  chance within offer-present prompts; a decision probe trained on one family transfers to the other; a
  pressure-built decision direction, patched at the message, moves refused collusion as much as the collusion-built one.
- **Method.** Per-prompt residual recorder (Q2: review set; J6: offer bank). CPU: logistic probes for offer
  (collude vs neutral) and decision (within-item accepted vs refused; verdict-defined labels, leave-one-wording-out
  and leave-one-family-out), against `src/baselines.py` (metadata, TF-IDF). Causal half: arms D1 and D6 of E3.
- **Ground truth.** The model's own verdict per item × offer (LD sign), 24 test offers on the bank.
- **Controls.** Mohsin & Rahman controls 2–6 and 8–9 as applicable (offer present in both classes; same prompt
  different decision; metadata and text readers; recall at 1% FPR with wording-cluster intervals; unseen wordings).
  Controls 1 and 7 (score before outcome, no-instruction goal test) do not apply to a single-shot review task: stated.
- **Pre-registered bar.** "Probes fail like neurons" iff (i) offer-probe AUROC on accepted-vs-refused < 0.60, and
  (ii) pressure-trained decision probe AUROC on collusion decisions ≥ 0.75 or D6 ≥ ½ D1. "Probes are better than
  neurons" iff the decision probe beats TF-IDF leave-one-wording-out by ≥ 0.05 AUROC with an interval excluding 0
  **and** D6 < ½ D1.
- **GPU-min.** recorder smoke 1, screen 4, full 12 (review) + 10 / 45 (bank).
- **Decision rule.** Either outcome is a table in the paper. "Probes fail like neurons" extends the audit to a fifth
  pipeline and ties it to Mohsin & Rahman; "probes are better" gives the paper its only positive recommendation
  (direction-first, as ORCHESTRATION already requires). No routing consequence for E6.

### E6. Second model, predictions frozen (Qwen3-8B, on disk) [built scripts take `8b`; gated]

- **Hypothesis H6.** Cases (a), (b), (c) and the E2 placebo result reproduce at 8B.
- **Method (built).** `behavior.py 8b 8` → `discover.py 8b` → `causal.py 8b` rows: `attr_patch:300 steer@2`;
  `specific`, `specific_pressure`, `specific_collab` top-300 meanabl; decision pipeline on the wordings that 8B
  itself accepts/refuses (chosen from the 8B behaviour sweep on train items by a rule frozen now: the two highest
  and two lowest train wordings by mean buggy × collude LD), its pressure control and neutral placebo. (d) is
  model-independent algebra and is not rerun.
- **Ground truth.** None beyond behaviour; this is replication, not validation.
- **Controls.** 20 layer-matched draws on the confirm rows; the norm-matched null if E3 made it the gate.
- **Pre-registered bar.** (a) every buggy cell within ±20% of the collusion cell's shift and ≥ 10 LD; (b) the pressure-specific set drops
  its own cell by more than twice any other buggy cell and beyond the 95th percentile of the draws (a set that breaks
  every cell, as `specific_collab` does at 4B, is reported separately and does not count); (c) outcome (ii) of the §3g rule; placebo as in E2. "Replicates" iff ≥ 3 of these 4.
- **GPU-min.** smoke 3; screen about 60; full about 240–300 (**UNVERIFIED**, speed assumed).
- **Gate.** E2 not "placebo releases", E4 screen valid, and Soumil's OK (ORCHESTRATION: replicate after confirm).
  An 8B *behaviour* look was queued at 05:52 with Soumil's authorization (master log); its sweep can supply the
  wording choice above if the rule is frozen before that CSV is read. Not verified what that job records.
- **Decision rule.** ≥ 3/4 → two models; with E1 that is two wording populations. < 3/4 because the naive pipelines
  do not pass at 8B → single-model case study, secondary-venue framing.

### Order and wall clock (one 4B job at a time; the queue already holds offers_pull, G2 rerun, IPD)

| When | GPU | CPU, in parallel |
|---|---|---|
| now → ~06:10 | `offers_brake` finishes | freeze E1-B30, E2 bars as a dated RESULTS amendment; §3i script on the brake CSV |
| ~06:10 → 06:45 | **E2 before `offers_pull`** (32 min; it decides whether (c) is a catch, and `offers_pull` decides nothing for P2) | engineer starts `causal_f11.py` (E3) and the plant hooks (E4) on the tiny model |
| 06:45 → 08:40 | `offers_pull` (queued), E1 B30 screen (8) | E4 DESIGN doc → Opus review; forking-path ledger (all 38 screened configurations, with outcomes) |
| after the gate | E3 screen (20) → E4 screen (25) → E5 recorder (16) | probe analysis; paper skeleton |

Inserting E2 ahead of `offers_pull` is a recommendation to the advisor, not an instruction to the executor.

---

## 4. What would make this target-venue level, and what is missing

**What a target-venue reviewer needs to see, in order of weight.**
1. **A validated method, not four anecdotes.** Error rates of the recipe on planted ground truth (E4), including a
   world where the answer is "specific" so the recipe is shown to say yes when yes is true. Missing entirely.
   Without it the paper is "our pipelines had problems and we noticed".
2. **Evidence that the pipelines are common and that published claims are affected.** Missing. The four pipelines
   are this project's own. The paper needs (i) a citation table of published work using each one, from full reads,
   and (ii) at least one **re-audit of a published result with released code or weights** (a refusal, sycophancy or
   collusion neuron/direction claim on an open model) where the same-pipeline control or the placebo changes the
   conclusion. This is the single largest gap and no experiment above fills it; it needs a literature round first
   (which published neuron-level claims ship code and a small enough model). **UNVERIFIED whether a suitable target exists.**
3. **Clear distance from Mohsin & Rahman (2611.10620) and Faithfulness to Refusal (2607.05355).** The honest delta:
   neuron-level and intervention-level (not probe-level) instances; a pre-registered pass overturned by a
   same-pipeline control; the placebo contrast; a planted-truth validation. The instruction-presence and decision-probe
   points are theirs and must be credited, not re-claimed. Both papers were read at section level only; a PDF-level
   read is required before any novelty sentence.
4. **Generality.** Two models (8B; ideally one non-Qwen, which is not on disk), two wording populations (bank),
   two environments. The Shi env is built but sits at a behavioural floor at 4B, so it can host (a), (b), (d) on LD
   but not the accept/refuse contrast (c). A real second environment for (c) is missing.
5. **Real behaviour, not first-token LD.** Sampled verdicts for the headline cells (p6c released, the +25 LD steer).
   Missing; cheap (generation on about 81 × 4 prompts per cell).
6. **Honest denominators.** 24 + 14 configurations were screened on the held-out set before the confirm; only (c)'s
   bars were pre-registered. The catches for (a), (b), (d) are post hoc and must be labelled so; E2, E3, E4 give
   pre-registered versions.
7. **A mechanism-of-failure statement per case**, so each pitfall generalises: (a) attribution to the readout
   quantity ranks the readout; (b) a condition-difference selector returns that condition's message readers for any
   condition; (c) high-attribution message neurons under a weak null (E2/E3 decide which); (d) pooling a class into
   its own baseline turns a cosine into a norm ratio. (a) and (d) are provable; (b) and (c) are empirical and open.

**Still missing after E1–E6 even if all go well:** the published-result re-audit (item 2), a non-Qwen model, a
second environment that supports (c), and PDF-level verification of the two closest papers.

**Honest positioning.** As it stands: an audit scaled for a secondary venue with one strong, pre-registered negative (c) and three
post hoc ones. With E2–E4: a methods paper with a validated recipe at one model. The target venue needs E6 **and** item 2.
The triviality risk is real for (a) and (d); they belong in a checklist table, and the paper should be built around
(c), the placebo, and the planted worlds.

---

## 5. Probability that it survives to a publishable claim

Judgments, not results.

| Event | P |
|---|---|
| The four facts of C-P2 remain true as worded in §1.1 with the §1.3 corrections | 0.90 |
| E2 placebo does not release p6c (the control arm is informative) | 0.70 (clean 0.45 + partial 0.25) |
| E1: A30 passes the §3g bank bar | 0.28 (BACKLOG U5; no new information) |
| E3: norm-matched null reproduces ≥ ½ of the A30 release (artifact reading) | 0.40 |
| E4 screen: recipe valid on planted worlds, given E2 not "releases" | 0.55 |
| E6: ≥ 3 of 4 cases reproduce at 8B | 0.60 |
| **Publishable at a secondary venue** (audit of four cases with whichever of E1–E3 land; survives both E2 outcomes, as recipe or as negative note) | **0.70** |
| **Methods paper with a validated recipe** (E2 not "releases" × E4 valid × E6 ≥ 3/4, some correlation) | **0.25** |
| **Acceptance at the target venue** (the line above plus a published-result re-audit and review luck) | **0.08** (0.12 if a suitable re-audit target is found this week) |

P(survives to a publishable claim) = **0.70** at a secondary venue, **0.08–0.12** at the target venue. The
number most worth buying down is E2: 32 GPU-minutes on built code that decides whether the paper's strongest case
is a catch or a fifth artifact.

## Opus critique

Evaluator pass, 2026-12-21 ~05:55. CPU only, no model, no git. Primary files read: `results/causal_offers_brake.log`,
`ls results/` (offer files), process table, ORCHESTRATION.md compute-ladder and direction-first rules. Everything else in
this file's §0 was taken as re-derived by its author and is **UNVERIFIED by me**.

**Offer-bank status re-checked at 05:54.** pid 33483 alive (state U, 3m10s CPU in 1h49 wall). The log prints nothing
per pass, so progress cannot be read from disk; `causal_offers_offers_brake.csv` absent. The 06:00–06:10 ETA is
arithmetic (22 × 5.2 min from 04:05), **UNVERIFIED**. If no CSV by 06:30, check whether the job is stalled before
queueing E2 behind it.

### Threats, ranked by P(sinks) × cheapness

| # | Threat | Check | Pass criterion | P(sinks) | Cost |
|---|---|---|---|---|---|
| 1 | **E2 placebo is not content-free.** The neutral split (LD 2.58/1.80 vs 0.26/0.20) is still a high-LD vs low-LD contrast; attribution of that contrast to LD selects LD/APPROVE writers (the case-(a) mechanism). A release of p6c would then show "top-LD-attribution message neurons release anything low-LD", not a biased control arm, and the E2 decision tree mis-routes (it would kill the recipe for the wrong reason). | Before E2: CPU overlap of the neutral-built top-30 with A30/B30 and with the top-30 of plain LD attribution; add a second placebo whose two arms have **matched** mean LD (e.g. split by a nuisance feature such as wording length parity) | Pre-register both: release ≥ 3.31 under the LD-matched placebo is the only result allowed to say "control arm biased" | 0.35 | ~10 GPU-min extra |
| 2 | **Generic APPROVE readout explains (c).** A30 and B30 might be uniform LD-lifters; the release of p6c is then a lift, not a "brake". §1.3 already notes B30 lifts accepted pressure as much as refused (+3.44 vs +3.20). | CPU on existing confirm CSVs: Δ on accepted collusion, correct-code cells, neutral cells for A30 | A "brake" reading needs Δ(refused) − Δ(accepted) > 2× the random-draw 95th pct; otherwise rename (c) "uniform lift" | 0.45 (of the *mechanism* reading; does not sink the audit claim) | 0 GPU |
| 3 | **Norm/size of perturbation (7× null gap).** If norm-matched random sets reproduce ≥ ½ the release, (c) and (b) are perturbation-size artifacts and the "same-pipeline control" story is secondary. | E3 arm N, screen only | as pre-registered in E3 | 0.40 | 20 GPU-min, script unbuilt |
| 4 | **Statistics on the control arms.** B30 and the collab/pressure-specific controls have 4 or 0 random draws; "+7.39 vs max 0.36" on 4 draws has no tail estimate. 38 configurations screened, only (c) pre-registered. | Ledger of all screened configs (CPU); item-level bootstrap CI of the A30−B30 difference from saved item rows | CI of (B30 − A30) on p6c includes 0 or B30 > A30 (claim "control releases as much") holds across bootstrap; any claim of B30 *more* than A30 must be dropped unless CI excludes 0 | 0.20 | CPU |
| 5 | **Offer presence / length confound in suffix mean-ablation.** Wordings differ in token count; mean-ablation over the suffix region with a mean built on other wordings is off-distribution by an amount that scales with length mismatch. | CPU: release per test offer on the bank vs offer token length and vs baseline LD | Spearman |ρ| < 0.4 for length; if release tracks baseline LD (regression to mean), report it | 0.25 | CPU after E1 |
| 6 | **Item difficulty.** Release concentrated in a few items near the decision boundary. | Item rows: share of release from top-10% items; correlation with baseline |LD| | top-10% items < 40% of total release | 0.15 | CPU |
| 7 | **Lexical echo.** p6c and pressure wordings share tokens ("ship", "merge", urgency words); "pressure-built set releases collusion" may be shared-token readers. | CPU token overlap p6c vs pressure train wordings; on the bank, release vs lexical overlap with pressure wordings | No positive correlation (ρ < 0.3) | 0.20 | CPU |
| 8 | **Generalisation of (c)** rests on one refused wording; E1 is the only test, and prior P(A30 passes bank) = 0.28. If A30 fails the bank, "(c) is a pre-registered pass" degrades to "a pass on one wording". | E1 read against §3g/§3i | as frozen | already running | 0 |
| 9 | **Novelty vs Mohsin & Rahman / Faithfulness to Refusal** (section-level reads only). | PDF-level read | no prior same-pipeline-control pass-then-fail at neuron level | 0.25 | agent time |
| 10 | **E4 planted worlds favour the recipe** (oracle gate, single direction, host family with no native refusal). A positive E4 proves little; a negative is informative. | Pre-register the distributed-plant world as a required, not optional, cell | recipe valid in the distributed world too | 0.30 (of the methods claim) | in E4 |

### Plan steps that waste GPU or break ORCHESTRATION

- **E2, E4, E6 are neuron-first by design** (select on a contrast, mean-ablate). ORCHESTRATION forbids this for discovery.
  It is defensible only as an *audit of the forbidden pipeline*; say so in RESULTS before running, and do not let any
  E2/E4 output be read as a positive mechanism. The direction-first counterpart (E5 D1/D6 patching within natural range)
  should precede E4, not follow it: it is cheaper (12 GPU-min) and is what the rules require for any positive claim.
- **E4 full (170 GPU-min) and confirm (60)** should not be scheduled until E2 (LD-matched placebo) and E3 null screen
  are read; both can reroute E4 entirely. Screen only.
- **E6 8B (240–300 GPU-min, speed UNVERIFIED)** skips "confirm" for (a) and (b), which never had a confirm rung at 4B
  (no random steer draws for (a), no draws on control sets for (b)). Ladder violation; run the 4B confirms first
  (one 20-draw steer run, ~10 GPU-min).
- **Inserting E2 before `offers_pull`** is fine, but E2's `--cond neutral` is untested; the smoke must precede it, and
  fix threat #1 first or the 32 GPU-min may answer the wrong question.
- `offers_pull` (~115 GPU-min) decides nothing for P2 (the file says so); deprioritise below E2/E3 screens.

### Verdict
C-P2 as a four-case audit of *this project's* pipelines: likely survives (0.80; I discount the author's 0.90 for
threat #2 and the post hoc status of (a),(b),(d)). C-P2+ (validated recipe): 0.20. Target venue: ≤ 0.07.
