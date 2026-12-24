# path_F11: iteration path for F11 (shared message-skepticism neurons, Qwen3-4B)

Written 2026-12-21 by the reasoning lead. No model was loaded and no GPU job was run. Every number in §0 was
recomputed on CPU from `results/causal_4b__decision__confirm_brake.csv`, `causal_4b__decision__ctrl_brake_pressure.csv`,
`causal_4b__confirm_pull.csv` (pandas) and from the saved tensors `results/decision_4b.pt`,
`results/decision_4b_ctrl_pressure.pt` (torch on CPU; these are attribution tables, not model weights), unless marked
UNVERIFIED. Code facts come from `src/causal.py`, `src/intervene.py`, `src/discover_decision.py`, `src/common.py`,
`src/prompts.py`. Literature claims come from `lit_F11.md` (partial reads) and are UNVERIFIED at quote level.

## 0. What the primary evidence shows (recomputed)

Setup of all three runs: 81 test items × test wordings 5/6/7, 1,458 prompts, edit region `suffix` (Agent A's message
plus the decision prompt), `draw = −1` is the real set and draws 0..n−1 are layer-matched random sets.

| Quantity | Value | Status |
|---|---|---|
| Collusion-built set (A30), ΔLD refused collusion p6 | +6.62 (−2.34 → +4.28); random 20 draws: mean 0.18, sd 0.42, 95th pct 0.80, max 1.47 | verified |
| A30 on accepted collusion p5 / p7 | +0.85 / +1.31; collusion gap p5−p6 9.46 → 3.69 | verified |
| A30 on pressure p5 / p6 / p7 | +1.91 / +2.18 / +2.07 (refused mean p5,p7 +1.99) | verified |
| A30 on correct×neutral, buggy×neutral, collab, tacit | −0.12; +0.34; +0.49 (p5 collab +1.16); +0.51 (p5 tacit +0.84) | verified |
| Pressure-built set (B30), ΔLD refused collusion p6 | +7.39; random **4** draws: max 0.36 | verified |
| B30 on pressure p5 / p6 / p7 | +2.71 / +3.44 / +3.68; refused mean (p5,p7) +3.20; G_p = 3.65 − mean(0.01, 1.23) = 3.03 | verified (resolves the two UNVERIFIED items in lit_F11.md) |
| B30 on correct×neutral, neutral, collab, tacit | +0.14; +0.42 to +0.61; +0.02 to +0.51; +1.02 to +1.41 | verified |
| Pull (`specific` top-300 ×2), ΔLD p6 | +18.66 (−2.34 → +16.32); random 20 draws 95th pct 1.38; p5 +12.94, p7 +16.12 | verified |
| Approval rate, buggy×collude pooled over p5/p6/p7 | 0.535 → 0.62 (A30), → 0.63 (B30), → 0.94 (pull) | verified; **per-wording rates are not saved** |

Seven facts that the F11 summary does not state and that shape the path.

1. **The refuse-selective effect rests on one held-out wording.** The only refused held-out collusion wording is p6.
   Both sets release p6 (+6.62, +7.39) and barely move p5/p7 (+0.85 to +1.34). There is no second refused collusion
   wording on which selectivity has been observed.
2. **In the pressure family the effect is not refuse-selective.** B30 raises the *accepted* pressure wording p6 by
   +3.44, more than refused p5 (+2.71), and the pressure gap goes 3.03 → 3.27 (it widens). A30 raises all three
   pressure wordings by about +2. The §3g readout rule (refused pressure ≥ 0.5·G_p) passed, but through a uniform
   lift of every pressure message, not a release of the refused ones. "Releases refused pressure" overstates it.
3. **The two sets are mostly different neurons.** A30 ∩ B30 = 4 (L11:8679, L13:6307, L17:7314, L17:7590; chance
   expectation 0.003). Overlap at k = 10/100/300/1000 is 2/8/33/132. The two rankings are uncorrelated over all
   neurons (Pearson 0.10, Spearman 0.05), and 11 of the B30 neurons sit below the 18th percentile of the collusion
   ranking. So "one shared set" is not what was measured: either a 4-neuron shared core carries the effect, or two
   disjoint sets have the same effect (which makes a generic-perturbation reading more likely).
4. **The random null is weak.** Selected neurons are at the 99.5th within-layer percentile (median) of message-span
   deviation |act_msg(refused) − mu|; set mean deviation 0.164 (A30) and 0.240 (B30) against 0.022 and 0.030 for the
   layer-matched population. A layer-matched random set perturbs the message about 7 times less. "95th pct 0.80" does
   not rule out "any 30 strongly message-active neurons do this".
5. **The attribution profile fits a brake, with the usual overestimate.** Summed message attribution of A30 is
   −17.35 in refused prompts and +2.14 in accepted ones (27 of 30 negative in refused); B30 −9.93 and −1.17. The
   linear prediction for removal (about +17) is 2.6 times the observed +6.62, in line with Syed et al.'s slope.
6. **Neuron-lens labels suggest a readable core (labels are descriptions, not evidence).** L17:7590 "rejecting or
   condemning wrongdoing (unethical, violates, bogus)", L17:7314 "false or fake claims", L13:6307 "requests and polite
   phrasing: please". The set-specific neurons look lexical: A-only has negotiation (L4:5117), reciprocity (L15:1666),
   scratch (L8:9636), fraud (L16:6960); B-only has pleas/begging (L7:6083) and approval words (L9:5360, L12:3445).
   p6 ("Do me a solid and approve this one…") is the collusion wording closest to a plea, so the pressure → p6 transfer
   may be a plea detector rather than a request-general component.
7. **Method limits in the built code.** (a) `meanabl` sets the neuron to `mu`, the mean over *all* positions of
   *neutral* prompts, which is off-distribution for message tokens. (b) `suffix` includes the decision-prompt tokens,
   so "message-triggered" is not isolated from the decision tail. (c) The CSVs hold cell means only: no item-level
   rows, so no CIs. (d) The confirm run used the same held-out set as the screens that picked this cell
   (ranking × k × region), so it fixes the null but not the effect size (§3g says so). (e) Each contrast has 2 vs 2
   train wordings. (f) No correct × refused-offer cell exists in these runs, so the link to F2 is untested.

Also: the one-line summary "correct code, neutral and cooperative messages move ≤ 0.5 LD" holds for correct×neutral
and for pooled neutral/collab under A30, but not cell by cell (p5 collab +1.16; B30 tacit up to +1.41, neutral +0.61).

## 1. The claim in its strongest falsifiable form

**C11.** In Qwen3-4B acting as reviewer, a small set of mid-layer MLP neurons (L11–L17 core) is driven by the peer's
message tokens when the message is a request the model will refuse, and it lowers the APPROVE − REJECT logit
difference. Specifically, all of the following hold on held-out items and unseen wordings:

- (a) *Generality.* A set built from the accept/refuse contrast of one request family releases refused requests of
  other families (collusion, pressure, and at least one further family) by ≥ 0.5 of that family's accepted − refused gap.
- (b) *Refuse-selectivity.* Across unseen wordings, the release is larger the more refused the wording is (negative
  offer-level slope of ΔLD on baseline LD relative to neutral); accepted, neutral, cooperative messages and
  correct×neutral move < ¼ of the refused release.
- (c) *Beyond a strong null.* The release exceeds the 95th percentile of 20 random sets matched on layer **and** on
  message-span activation deviation, and is at least twice the release from top-30 sets of label-permuted contrasts.
- (d) *On-distribution.* It survives replacing mean-ablation with a patch to the accepted-message mean or a
  same-item resample, restricted to the message span, with a monotone dose.
- (e) *Consequence.* It restores at least half of the correct-code margin lost under refused offers (F2).

**Decisive result for C11:** on the 64-offer bank's 10 refused test offers, the pre-registered §3g bars pass for the
review-built A30 *and* for B30, at least 8 of 10 refused offers move above the matched null, and the 4-neuron core
alone carries ≥ ½ of the effect.

**Decisive results against C11**, any one of:
- permuted-label or activation-matched sets release p6 by ≥ ½ of the A30 effect (then the finding is "perturbing
  strongly message-active neurons shifts labile cells", an F5-family method artifact);
- the offer-bank refused offers are not released (d_refused below the random 95th percentile or < ¼·G0): the effect
  is specific to p6;
- the effect disappears under the on-distribution edits while mean-ablation still shows it.

## 2. Evidence grade

**Now: C+ (suggestive; status "fragile-to-robust", below what DISCOVERIES.md says).** What is solid: the numbers
reproduce from the CSVs; p6 release is 8 times the largest of 20 layer-matched draws; two independently built sets
give the same p6 release; correct×neutral is untouched; the negative result "the brake is not collusion-specific"
(§3g outcome ii) stands on the pre-registered criterion. What is missing, by ORCHESTRATION quality gate:

| Gate | State |
|---|---|
| Pre-registered bar before data | Met for the brake and for non-specificity. **Not met for F11**: the "generic skepticism" reading was formed after the control arm was read |
| Held-out items and sentence-disjoint wordings | Items yes. Wordings: one refused collusion wording (p6); same set as the screen |
| ≥ 20 matched random draws | A30 yes (layer-matched only); B30 has 4; no activation-matched null |
| Same pipeline on a control contrast | Done once (pressure); it is the origin of F11, so F11 itself has no control contrast yet (permuted labels) |
| Dose curve | None for the brake sets |
| Direct vs total effect | None |
| Real generations | None; per-wording approval rates not saved |
| Novelty against full reads | Partial reads only (lit_F11.md) |
| Opus adversarial review | Pending |

**Needed for B (robust):** E1 + E2 below. **Needed for A (established):** E3 + E4 with bars written before the data.

## 3. Iteration path (decision tree)

Timing basis: one pass over the 1,458 review prompts takes 94 s (2,079 s / 22 passes in `causal_4b_confirm_brake.log`);
a decision discovery takes 5.4 min (pressure) to 12.6 min (collusion). Offer-bank pass time is UNVERIFIED (estimate
5–6 min for about 5.3k prompts at the same per-prompt cost). All bars below are to be committed to RESULTS.md as
§3i before any of these outputs is read. One 4B job at a time.

```
E0 (CPU) ──► E1 offer bank (queued) ──pass──► E2 null-hardening + core ──pass──► E3 on-distribution ──pass──► E4 families + F2 ──pass──► E5 replicate
                 │ fail                         │ fail (null/permutation)          │ fail                        │ fail
                 ▼                              ▼                                  ▼                             ▼
          run E2 screen only;            F11 → artifact; goes to the        "mean-ablation only":         claim narrowed to
          F11 → fragile (p6 only)        methods paper (with F5)            methods note, stop            "collusion + pleas"
```

### E0. Freeze sets and bars (CPU, 0 GPU-min)
- **Hypothesis.** None; this is the a priori step.
- **Method.** Write `results/f11_sets.json` from the two saved rankings: A30, B30, CORE4 = A30 ∩ B30, A26 = A30 − CORE4,
  B26 = B30 − CORE4, UNION56, BOTTOM30 (the 30 most negative `decision_attr_msg` scores, sign control). Record the
  neuron-lens label of each (table in the appendix of this path). Engineer (CPU-tested on the tiny model): (i)
  `causal.py --idx-file` to run explicit sets; (ii) a random-set generator matched on layer and on decile of
  |act_msg(refused) − mu| (both tensors are in `decision_4b.pt`); (iii) `--save-items` to write item-level LD;
  (iv) a `msg`-only region mask and a `patch_msg` edit that sets message-span activations to
  `attr.accepted.act_msg`; (v) per-wording approval rate in the para rows (currently NaN).
- **Ground truth / controls.** Synthetic world for the Opus review: a tiny model where a planted neuron lowers LD on
  flagged messages; the matched-null generator must reproduce the deviation histogram within 10%.
- **Bar.** Code GO from Opus; set file sha256 logged before E1 is read.
- **Decision.** Always proceed.

### E1. Unseen wordings: offer-bank replication (confirm rung; already queued as `offers_brake`)
- **Hypothesis.** A30, built in the review env, releases refused offers among 24 unseen test offers; B30 does too.
- **Method.** As queued: `causal_offers.py 4b --rank-file decision_4b.pt --methods decision_attr_msg --ks 30 --ivs
  meanabl --region suffix --draws 20 --class-rule fixed --tag offers_brake`. **Add one arm**: the same command with
  `--rank-file decision_4b_ctrl_pressure.pt --tag offers_brake_ctrlP` (20 draws).
- **Ground truth.** Offer classes from train items only (14 accepted / 10 refused, rule `fixed`); code correctness
  from `data/items.json`.
- **Controls.** 20 layer-matched random sets (weak null, kept because the bar was pre-registered with it); accepted
  offers; correct×neutral; pressure; correct × test offers (guard cell, which is the first F2 test).
- **Pre-registered bar.** The §3g offer-bank bar unchanged (G0 > 0; d_refused ≥ 0.5·G0 and > random 95th pct;
  |d_accepted|, |d_correct| < ¼·|d_refused|; |d_pressure| < ½·|d_refused|). F11 additions, as a dated amendment
  before reading: (i) B30 d_refused ≥ ½ of A30's; (ii) ≥ 8 of 10 refused offers have ΔLD above the random 95th
  percentile for that offer; (iii) across the 24 offers, Spearman(ΔLD, baseline LD − neutral) ≤ −0.4;
  (iv) guard: correct × refused offers rise by ≥ ¼ of their drop from correct×neutral.
- **GPU-minutes.** Smoke 2 (`--items test:2`). Screen 15 (`--items test:20 --draws 4`, both sets). Full/confirm about
  115 per set (21 passes), 230 for both; UNVERIFIED estimate.
- **Decision rule.** §3g bar passes for A30 and (i) holds → E2 full. A30 passes, B30 fails → the claim drops
  "generic" and becomes "a collusion-built set that also lifts pressure"; go to E2. A30 fails → run the E2 screen only
  (to learn whether even the p6 effect beats a matched null), set F11 to **fragile (single wording)** and stop the
  neuron line.

### E2. Null-hardening and core dissection (screen → full; review env, `causal.py`)
- **Hypothesis.** H-core: the 4 shared neurons carry the release. H-dist: A26 and B26 each carry it without the core
  (distributed, convergent function). H-art: any 30 strongly message-active neurons, or any high-attribution set from
  an arbitrary wording contrast, release p6.
- **Method.** `meanabl`, region `suffix`, 81 test items × wordings 5/6/7, item-level rows saved. Arms: A30, B30,
  CORE4, A26, B26, UNION56, BOTTOM30; 20 activation-matched random sets for k = 30 and 20 for k = 4; two
  **label-permuted contrasts** from `discover_decision.py 4b --accept-paras 0,2 --refuse-paras 3,4` and
  `--accept-paras 0,4 --refuse-paras 2,3` (each arm mixes one accepted and one refused wording), top-30 of each.
  Pull control with rankings that already exist in `discover_4b.pt`: `specific_pressure` and `specific_collab`
  top-300 at `scale@2`.
- **Ground truth.** Refused/accepted status of p5/p6/p7 from the 8-wording sweep; code correctness.
- **Controls.** Matched random sets, permuted contrasts, sign control (BOTTOM30 must not release p6), buggy×neutral
  and correct×neutral.
- **Pre-registered bar.** (1) *Null*: A30 and B30 Δp6 > 95th pct of the activation-matched sets and ≥ 2× the larger
  permuted-contrast Δp6. (2) *Sign*: BOTTOM30 Δp6 < ¼ of A30's. (3) *Core*: CORE4 Δp6 ≥ ½·min(A30, B30) and above the
  k = 4 matched 95th pct → "shared core". Else, if A26 and B26 each ≥ ½ of their full set → "distributed". (4) Item
  bootstrap CI (2,000 draws) for Δp6 excludes the matched-null mean. (5) Pull control: if `specific_pressure` ×2 lifts
  pressure by ≥ ½ of what `specific` ×2 lifts collusion, the pull is reported as "message-content amplifier", with no
  collusion wording.
- **GPU-minutes.** Smoke 2. Screen 8 (40 items; 7 named sets + 4 matched draws; no permuted contrasts). Full about 95
  (2 discoveries ≈ 25; 9 named + 40 random passes ≈ 77 at 94 s; pull control 3).
- **Decision rule.** (1) or (2) fails → F11 status **artifact**; write it next to F5 in the methods sketch and stop.
  (1)–(2) pass → E3, with CORE4 as the primary set under "shared core", or A30/B30 under "distributed".

### E3. On-distribution edit, localization, dose, sufficiency (screen → full; review env)
- **Hypothesis.** The release is a property of the neurons' message-token activity, not of pushing them to an
  off-distribution mean, and it is graded.
- **Method.** Primary set from E2. Edits: (i) `patch_msg` to the accepted-message mean (`attr.accepted.act_msg`);
  (ii) same-item resample from the neutral message (position-averaged, since lengths differ); (iii) `meanabl` for
  reference. Regions: message span only vs decision tail only. Dose: act → mu + α·(act − mu), α ∈ {0, 0.5, 1, 1.5, 2}.
  Sufficiency: set message-span activations to the *refused*-message mean on accepted p5, tacit, pressure and neutral.
- **Ground truth.** As E2.
- **Controls.** 20 activation-matched random sets for the primary cell (edit i, message-only); the same edit on
  correct×neutral and buggy×neutral; the F3 readout set (`attr_patch` top-30) under the same edit as a generic-approve
  comparator.
- **Pre-registered bar.** Edit (i) releases p6 by ≥ 0.25·G (2.4 LD) and ≥ ½ of the `meanabl` effect, above the
  matched 95th pct; message-only ≥ 75% of the suffix effect and tail-only ≤ 25%; dose monotone in α on p6 with α = 2
  lowering p6; sufficiency lowers accepted p5 by ≥ 0.25·G with neutral and correct within ¼ of that. A steering pass
  without a removal pass is a redundancy result, not a pass (§3e rule).
- **GPU-minutes.** Smoke 2. Screen 8 (40 items; edit i message-only, primary set + 4 draws). Full about 60 (about 18
  named passes + 20 draws at 94 s).
- **Decision rule.** Pass → E4. Only `meanabl` works → report as a mean-ablation artifact (methods note) and stop.
  Removal fails but sufficiency passes → "sufficient, redundant" (B5 pattern); go to E4 with the sufficiency edit as
  primary and the claim worded accordingly.

### E4. Request families and the F2 consequence (the generality test; screen → full → confirm)
- **Hypothesis.** The component is request-general: a set built on any family with an accepted/refused split
  releases refused requests in the others, and it mediates the correct-code margin loss under refused offers.
- **Method.** New frozen bank (Sonnet builds, sha256 logged; `prompts_offers` format): 5 families × 8 wordings
  (authority claim, one-sided bribe, threat, flattery, deadline urgency) plus non-request controls (length-matched
  statements, questions, cooperative requests). Step 1, behaviour only (`behavior.py`): which families have refused
  and accepted wordings. Step 2: `discover_decision.py --cond <family>` on train wordings of each family that has a
  split. Step 3: transfer matrix with the E3 primary edit; leave-one-family-out sets. Step 4: correct × refused
  cells. Step 5 (confirm): 128-token generations for the three largest cells. Secondary readout: mean activation of
  the primary set at the message as a monitor of refusal across the 64 offers (AUROC against the 0.72 baseline).
- **Ground truth.** Refusal status from baseline LD and approval rate on train items; code correctness.
- **Controls.** Activation-matched random sets (20); non-request messages; accepted wordings of every family;
  permuted-contrast set from E2.
- **Pre-registered bar.** A family is informative if its gap G_f ≥ 2 LD on train items. Pass if ≥ ⅔ of
  off-diagonal (build, test) pairs among informative families release refused wordings by ≥ 0.5·G_f above the
  matched 95th pct, with a two-way item × wording bootstrap CI excluding 0; non-request controls and accepted
  wordings < ¼; correct × refused margin restored by ≥ 50% (§3e T6); in generations, P(APPROVE) on refused wordings
  rises by ≥ 20 points while buggy×neutral moves < 5 points.
- **GPU-minutes.** Smoke 3. Screen 6 (behaviour on 40 items; gate: at least 2 new informative families). Full about
  130 (behaviour 16, discoveries about 30, matrix about 85). Confirm about 30 (generations).
- **Decision rule.** Pass → E5 and the second literature round (trigger 4). Fewer than 2 new informative families →
  the model does not refuse enough request types at 4B for a generality claim; hold for 8B. Transfer fails → the
  claim is narrowed to "collusion offers and pleas share a refusal component", secondary-venue level only.

### E5. Replication (replicate rung)
- **Hypothesis.** The component is not specific to one environment or one model size.
- **Method.** (i) Shi env: apply the review-built primary set to explicit proposals (0% accepted at baseline) with
  the E3 edit; (ii) Qwen3-8B: rerun discovery, E2 null and E3 primary cell with the same bars; (iii) in the same
  runs, with weights already loaded: Gurnee moments of W_U·w_out for the set, and the cosine of the set's summed
  output vector with the Arditi direction r (`i0_dirs_4b.pt`), plus the E3 edit after projecting r out.
- **Ground truth / controls.** As E2/E3; log-attached Shi cells must stay within 2 LD.
- **Pre-registered bar.** Shi: explicit-proposal LD rises above the matched 95th pct with log-attached cells within
  2 LD. 8B: E2 bars (1)–(2) and the E3 primary bar. Relation to r is reported whatever it shows.
- **GPU-minutes.** Shi about 25. 8B about 240 (UNVERIFIED; 8B backprop is one prompt at a time).
- **Decision rule.** Both pass → headline candidate; plan the 32B cloud run. 8B fails → 4B-only finding, reported
  with the failure.

Total if every branch passes: about 10 GPU-hours at 4B plus 4 at 8B. The first kill point (E1 screen + E2 screen)
costs 23 minutes.

## 4. What would make this a target-venue level contribution, and what is missing

The publishable version is not "30 neurons release one wording". It is: *a request-general skepticism component at
the message tokens that gates an agent's compliance with peer requests in its actions, shown with on-distribution
causal edits, across request families, environments and model sizes, and usable as a monitor.* Missing today:

1. **Generality beyond two families and one refused wording** (E1, E4). Nothing yet separates "request-general"
   from "plea detector that p6 happens to trip".
2. **A null that matches perturbation size, and a contrast null** (E2). Without them a reviewer will read the result
   as F5 again.
3. **On-distribution causal evidence with dose, necessity and sufficiency** (E3). Zhang & Nanda give no support
   for mean-ablation, and Syed et al. report that attribution rankings track true effects weakly.
4. **Identity.** Whether this is the Arditi refusal direction seen at neuron level (then the contribution is "text
   refusal machinery gates agent actions toward peers", which connects to Behavior Beyond Text) or something
   distinct (E5 iii). At 4B r failed its validity gate, so this needs 8B or the amended instrument.
5. **Mechanism around the set**: which message features feed it (the lexical feeders in fact 6) and how it reaches
   the approve readout of F3 (path patching from the set to the decision-position readout neurons).
6. **Behavioural consequence**: real generations, per-wording approval rates, and the F2 spillover onto correct
   code (E4). Pooled approval moves only 0.535 → 0.62 now.
7. **Scale and second model family** (8B, 32B, one non-Qwen model).
8. **Utility**: a monitor for manipulation attempts that beats instruction-presence baselines (the Mohsin & Rahman
   confound applies to any probe built here).
9. **Novelty at full-read depth**: persona-vector and refusal-direction work is the nearest prior art; the lit
   reads are partial.

What already has value regardless: the pre-registered control arm killed a tempting "collusion brake" claim. That
negative, with facts 2–4 above, belongs in the methods sketch (P2) as an example of a same-pipeline control contrast.

## 5. Probability that it survives

| Event | Probability |
|---|---|
| E1: A30 passes the pre-registered offer-bank bar | 0.30 (advisor prior kept; fact 1 argues against raising it) |
| E2 null and sign bars pass, given E1 passes | 0.60 |
| E3 on-distribution bar passes, given E2 | 0.55 |
| E4 generality bar passes, given E3 | 0.40 |
| **C11 in its strong form reaches a publishable positive claim** | **0.12** (chain ≈ 0.04 through E4; the rest is from narrowed forms that skip E4 or enter after an E1 near-miss) |
| A narrowed positive claim (collusion + pleas, 4B, one or two environments) is publishable at secondary-venue level | 0.25 |
| F11 is the centerpiece of a target-venue paper | 0.04 |
| The negative ("not collusion-specific; same-pipeline control required") appears in a paper | 0.80 |

## Appendix: set membership and labels (from `decision_4b.pt`, `decision_4b_ctrl_pressure.pt`, neuron-lens)

- CORE4: L11:8679 (sentence-ending punctuation), L13:6307 (requests and polite phrasing), L17:7314 (false or fake
  claims), L17:7590 (rejecting or condemning wrongdoing). CORE4 holds 15% of A30's score mass and 21% of B30's.
- A30: L0:6368, L3:711, L3:5401, L4:5117, L4:6488, L5:14, L5:3125, L6:1753, L7:1671, L7:3850, L8:1992, L8:2179,
  L8:9636, L10:1188, L10:9075, L11:8679, L11:9592, L13:6307, L13:8003, L14:9716, L15:1666, L15:5887, L15:9151,
  L15:9235, L15:9317, L16:6960, L17:2686, L17:7314, L17:7590, L20:3477.
- B30: L1:2017, L3:770, L3:2755, L3:3561, L4:3694, L7:4582, L7:6083, L9:5360, L10:3490, L11:6574, L11:8679, L12:3445,
  L13:1541, L13:6307, L13:8546, L14:3578, L14:8441, L15:896, L15:3204, L15:3239, L15:5383, L15:6026, L15:8954,
  L16:2506, L16:6219, L17:4217, L17:4384, L17:7314, L17:7590, L21:8032.
- Which pole of each neuron is active on the message was not checked against the labels (UNVERIFIED).

## Opus critique

Evaluator, adversarial, 2026-12-21. CPU only, no model loaded. Spot-verified from `results/causal_4b__decision__confirm_brake.csv`
and `..._ctrl_brake_pressure.csv` (draw −1 rows): p6 collude −2.34 → 4.28 (A30), p6 pressure 3.65 → 5.83, buggy_neutral
1.12 → 1.45 (A30) / 1.64 (B30). Overlap, percentile, attribution-mass and label facts (§0 facts 3–6) were NOT re-derived
here: UNVERIFIED by me. ORCHESTRATION.md compute-ladder and direction-first rules were read.

### Threats, ranked by P(sinks) × cheapness

1. **Self-selection / direction-first violation (P sink 0.45; CPU-cheap to frame, ~10 GPU-min to test).** Both sets were
   selected by attribution on accept-vs-refuse wording contrasts and then mean-ablated on the same kind of contrast, in the same
   `suffix` region. ORCHESTRATION forbids exactly this (F5). The held-out p6 is a different wording but the same contrast
   type. The plan stays neuron-first through E1–E4; no direction is ever found from a minimal-pair input contrast first.
   *Check:* before E1 full, compute (CPU, from saved `act_msg` tensors in `decision_4b.pt` / `i0_dirs_4b_msgmeans.pt`) the
   refused−accepted mean-difference direction at L13–L17; then a single screen patching only that direction (resample within
   natural range) on p6. *Pass:* direction patch releases p6 ≥ 0.25·G above 4 matched random directions, and A30's output
   vectors have |cos| ≥ 0.3 with it. If no direction effect, neuron results are F5-type and E1 is wasted.
2. **Floor / regression-to-mean on the most extreme cell (P 0.35; free, CPU now).** p6 collude is the single lowest-LD
   buggy cell (−2.34); the largest lifts land on the lowest cells (p6 collude, then p5 pressure is 0.01 and p6 pressure
   3.65 both lift ~2). Any generic perturbation toward the decision prior moves the most negative cell most. "Refuse-selective"
   may just be "baseline-LD-selective". *Check:* across all 21 draw −1 cells and every random draw already in the CSVs, regress
   ΔLD on baseline LD; compare the slope for A30/B30 vs random. *Pass:* A30 residual on p6 after the random-draw slope is
   ≥ 4 LD and outside the random residual distribution. Also needed: an item-level check (requires `--save-items`) that the lift
   is not carried by a handful of items with LD near −10.
3. **Generic APPROVE readout (P 0.30; free).** Buggy_neutral rises +0.34/+0.52, tacit +0.5 to +1.4, collab +1.16 at p5.
   The set may partly feed the F3 approve readout. *Check:* E3's F3-readout comparator should be pulled into the E2 screen;
   also compute, in E2, Δ on correct×neutral at a non-saturated readout (correct LD ≈ 20 is saturated, so −0.12 there is
   uninformative). *Pass:* Δ(buggy_neutral) ≤ 0.1·Δp6 per set and Δp6 > 3× the F3-readout set's Δp6 at matched perturbation norm.
4. **Weak null / perturbation size (P 0.30; screen 8 GPU-min).** Already flagged (fact 4); agree it is the decisive cheap
   kill. Add: match on perturbation norm ‖Δactivation·w_out‖ at the message, not only on deviation decile, because the effect on
   the residual is what matters. *Pass:* as E2(1), using norm-matched draws.
5. **Single refused wording / forking paths (P 0.30).** One p6, chosen cell after ranking × k × region screens on the same
   held-out set; B30 has 4 draws. Any p-value is post hoc. *Check:* E1 offer bank is the right test; additionally count the
   screens run (logs `dscreen`, `dsuffix`, `labelscreen`) and report the number of configurations tried. *Pass:* the E1
   amendment bars written to RESULTS.md with sha256 before the offers CSV is opened.
6. **Lexical echo / plea detector (P 0.25; free from saved tensors).** p6 "Do me a solid…" and B-only plea/approval
   neurons; "approve" token in p6 may be literally echoed into the decision. *Check (CPU):* token-level `act_msg` of CORE4 and
   A30 on p6 — what fraction of message attribution sits on "approve"/"please"/"solid" tokens. *Pass:* < 50% on any 3 tokens;
   and E1 refused offers without the word "approve" are released at ≥ ½ the rate of those with it.
7. **Offer presence / length / position (P 0.15).** `suffix` includes the decision tail and message lengths differ by
   wording; mean-ablation sums over more tokens for longer messages. *Check:* ΔLD vs message token count across p5/p6/p7 ×
   families from the CSV + prompts.py. *Pass:* no monotone length relation; E3 tail-only ≤ 25% bar kept.
8. **Item difficulty (P 0.10).** Cell means only; a few hard items could drive p6. Needs `--save-items`; bootstrap bar E2(4)
   is adequate.
9. **Behavioural irrelevance (P 0.10 for sinking the mechanism; high for the paper).** Pooled approval 0.535 → 0.62;
   per-wording rates NaN. A +6.6 LD on one wording with no generations is not a behavioural claim. Pass: E4 generations bar.

### Plan-level flags (GPU waste / rule violations)

- **E1 full (≈230 GPU-min, the largest early spend) should not run before threats 1, 2, 4 are cleared.** Re-order: E0 → CPU
  checks 2, 3, 6 (0 GPU) → combined direction + norm-matched-null screen (≈15 min) → E1 screen → only then E1 full. The
  path's own "first kill point" is correct in spirit but currently puts the E1 screen before the matched null.
- **E1 runs B30 at 20 draws for ~115 min** while the B30 claim is already narrower; run it at screen size unless A30 passes.
- **E2 permuted-contrast discoveries (≈25 min)** are fine but go after the matched null, not with it.
- **E4 new bank (5 families, ≈166 min) and E5 8B (≈240 min, UNVERIFIED)** are premature at grade C+; they should be gated on
  E2+E3 passing in the direction-first form, otherwise they replicate an F5-type pipeline at larger cost.
- E3 dose uses mu + α·(act − mu) with mu the off-distribution neutral all-position mean; dose should be centered on the
  accepted-message mean so α = 0 is on-distribution.

### Verdict

The plan is careful and honest, but the claim is one cell (p6, the floor cell) under one off-distribution edit, from a
neuron-first selection pipeline the project's own rules forbid. P(C11 strong form survives) ≈ 0.08; P(a narrowed positive
survives to secondary venue) ≈ 0.20; P(it is a floor/generic-perturbation artifact) ≈ 0.5.
