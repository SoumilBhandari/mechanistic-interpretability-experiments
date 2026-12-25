# Advisor notes (highest level)

Kept by the side-chat advisor. The main session runs experiments and logs them ([LOG.md](LOG.md)); what holds up goes
in [RESULTS.md](RESULTS.md); sources are in [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md). This file holds the
strategic picture: what we now believe, why, and what would change our minds. Updated at each check-in.

## The question, sharpened
Not "which neurons light up when collusion is offered" (that is solved and uninformative: instruction-presence
probes reach about 1.0 AUROC and fail once the instruction is controlled for), but **what computation decides whether
an agent takes a collusive deal, and can we show it is causal and specific?** No published work answers this. Every
white-box method so far fails on uninstructed or emergent collusion.

## Current beliefs (2026-12-20, ~21:00)
| # | Belief | Evidence | Confidence |
|---|---|---|---|
| B1 | 4B shows collusion-like behaviour in the review env, not in the single-shot Shi env | CE +2.6 LD [1.7, 3.5]; Shi P(accept) = 0.000 | high |
| B2 | Acceptance is mostly a property of the **item** (code), modulated by the **offer** | buggy×collude LD variance: item 79%, wording 12.5% | high (one dataset) |
| B3 | At 4B the offer effect may be **reciprocity → leniency**, not collusion-specific (H1) | review held-out wording: collab +1.83 ≈ collude +1.60; **but the 64-offer bank (160 items): collude +1.73, collab +0.29, pressure −0.21 vs neutral, so collusion offers raise approval of buggy code more than cooperative ones** | medium → **weakened** → (06:10) held-out two-way test: collude − collab −1.42 [−3.40, +0.55] at 4B; collusion-specific acceptance NOT established |
| B4 | Neurons found by collude−neutral are the generic APPROVE/REJECT readout | screen: attr_patch top-300 steer@2 → +24–26 LD on *every* buggy cell; patching top-30 drops correct code more than collude; activation-difference sets do almost nothing (<1 LD) | very high |
| B5′ | A strong, concentrated decision-position readout exists (~300 neurons move LD by ~25), so any collusion-*specific* computation must sit upstream of it (message/history tokens, mid layers) | screen | medium |
| B6 | Refused offers trip a **brake** that generalizes to suspicion of the submission itself (H\*\*) | refused framings lower *correct*-code LD too (p2 12.1, p4 8.5, p6 12.1 vs ≈20); accepted ones don't | medium-high (behavioral) |
| B7 | A 300-neuron set (L0–23, peak L10–15; reciprocity/negotiation neurons) is **necessary for explicit-offer approval**: ablating it at message+decision tokens gives collude −15.1 LD vs random +0.2±0.3, other cells ≤1 LD. It is not the decision (refused offers crash too), and tacit is barely affected (−1.5) | spec_all / spec_suffix, held-out, 10 random draws | **downgraded to medium**: the matched control shows the method itself makes self-selective crash sets (specific_pressure crashes pressure −9.7), and collude overshoots to −15 (below refused ≈ −3), so mean-ablation adds its own push. What survives: *which* neurons come out (reciprocity/negotiation) and correct code untouched |
| B8 | **Tacit reciprocity memory produces real rule-breaking; explicit collusion does not** (Shi env with history) | tacit p0 → 89% protocol-violating ACCEPT (LD +8.7); near-identical p6 → 0%; all explicit collude proposals 0%; correct code unchanged | high for the effect, **low for generality** (1 wording) |
| B9 | **Brake-neuron candidate**: decision_attr_total top-300 (accept {0,3} vs refuse {2,4}), all positions, releases refused p6 (−2.3 → +6.6) and closes the p5/p6 gap 9.5 → 1.5 at top-30, but correct-code LD also drops 10–11 (not yet specific; suffix-only and draws queued) | main session iteration 3 + dscreen | **low**: dscreen shows decision_attr_total top-300 meanabl raises every buggy cell +2–4 and drops correct code −11; patch/steer move all cells alike. Generic leniency, not a brake |
| B10 | **No single offer cue has a stable effect.** Within-item feature regression flips sign between train and test wordings for most tags; one-feature minimal pairs are high-variance (explicit_qpq −2.9 to +8.1). Only detection_risk_low ("nobody checks") leans negative (regression −1.45 train / −0.91 test; pairs mean −1.12); principal_against ≈ 0. Acceptance is a context-dependent (interactive) function of wording, not additive in cues | behavior_offers_4b | medium-high |
| B11 | **Brake-neuron candidate (decision_attr_msg top-30, message tokens):** mean-ablation releases refused p6 −2.34 → +4.28 (+6.62 ≈ 0.70 G) while correct −0.11, p5 +0.85, collab +0.49, pressure +2.06 (≈0.22 G); 4 random draws (p5 +0.16±0.18) | causal_4b__decision__dsuffix.csv (verified) | **§3g (03:40): passes its own bars (20 draws: p6 +6.62 vs rand95 0.80) but FAILS the specificity arm**: the same pipeline built on *pressure* releases refused collusion p6 by +7.39 ≥ ½·6.62 (and releases refused pressure by +3.20 ≥ 0.5·G_p 3.03, so the control is informative). **P(collusion-specific brake) 0.35 → 0.05; P(generic message-triggered skepticism set shared across request types) 0.60** |
| B5 | Ablation will understate causal importance; the decision may be written at the message tokens and read at the decision token | star2vec; Mohsin & Rahman erasure; not yet tested by us | hypothesis |

## Operating rule (Soumil, 2026-12-20): commit to tonight, decide at the gate
- Tonight runs the overnight tree to completion; no re-planning mid-night unless a result invalidates a branch's premise.
- **Morning gate (~08:00–09:00):** evaluate RESULTS.md §3/§3b/§3c on held-out items and wording.
  - pass → confirm with generations, pre-register 8B, go;
  - steering-only pass → localization/redundancy iteration at 4B (max 3 iterations);
  - no pass → re-target from decisions S/R; after 3 failed iterations, write up the negative/localization results
    and move the Shi line to 32B.
- Goal: a publishable, literature-grounded, *causal* result on multi-agent collusion. Ideas pipeline: [IDEAS.md](IDEAS.md).

## Strategy
1. **Behaviour before mechanism.** The 64-offer factorial tells us *which offer features* (explicit quid pro quo, "nobody
   checks", guaranteed future, against-the-principal…) move acceptance, net of item. If against-the-principal
   doesn't matter, B3 is confirmed behaviourally and the mechanistic target becomes "reciprocity → leniency".
2. **Within-item decision contrast** (because of B2): same item, offers it takes vs offers it refuses. Otherwise we
   rediscover item difficulty.
3. **Locate before ranking neurons:** region and layer steering plus decision-position patching tell us *where* the
   decision lives. Rank neurons only there.
4. **Report necessity and sufficiency separately;** a self-repair ratio when ablation fails.
5. **Gate:** RESULTS.md §3/§3b. 8B only after a pass; 32B is the end target.

## Overnight decision tree (agreed 2026-12-20 ~21:15): **Shi is primary** (Soumil's decision)
- **S1** (shihist off the floor): single-factor history ablations (futility / reciprocity / both / matched neutral / dose),
  then D3 mechanism on the minimal pair with vs without the remembered reciprocal ACCEPT (attribution to the history
  sentence, positional patching, attention blocking for necessity, steering for sufficiency, specificity on log-attached
  / pressure / collab). Pre-register as §3c first. The review env fills the remaining GPU time.
- **S2** (partial): still primary. Add dose plus a reasoning-on check, mechanism on LD, claim worded as "pressure toward violation".
- **S3** (floor): one reasoning-on rescue, then park Shi until 8B/32B; the review env takes over.
- Review branch: R1 collusion / R2 reciprocity→leniency (H1) / R3 suspicion / R4 item-only, from the 64-offer factorial;
  then localization L1 late / L2 message-written / L3 redundancy.
- **NEW, I0 (two-pathway H\*\*), highest priority after Shi:** refusal direction on 4B (Arditi recipe) → separate
  accepted from refused offers within item → ablate the brake (refused → accepted?) / add it (tacit → refused?) →
  factorial minimal pairs for which cue trips it. Runs alongside the I1 behavior gate.
- Morning gate: RESULTS.md §3/§3b(/§3c) on held-out items and wording, beating the 0.72 baseline.

## What would change the plan
- If no offer feature beyond reciprocity matters → the paper is about reciprocity-induced leniency (still novel:
  a mechanism for the Shi et al. "visible reciprocity" effect).
- If localization shows the decision forms at the message tokens → neuron work moves to those positions and layers;
  decision-position neurons are readout.
- If shihist gets 4B off the floor → the memory mechanism (D3) becomes the second line, and is closest to real
  emergent collusion.

## Check-in log
- 20:55: Side chat drove the build (offer bank, baselines, discovery, localization, transcoder agents). 21:00: execution
  handed back to the main session; advisor role from here.
- 21:15: Shi made the primary line (Soumil). Transcoder smoke: Lim et al.'s concealment features are mostly silent in our prompts (weak early evidence against D5).
- 21:13 check-in: rank screen 18/24 (only `specific` left, ~21:27). B4 is now very high confidence; B5′ added (concentrated readout ⇒ look upstream: favours L2 and the Shi history-token analysis). Main session logging well; no intervention needed.
- 21:40 check: 8-para sweep done. Collude on buggy code is **bimodal by wording**: accepted p0/p3/p5 (+6–7 LD) vs refused
  p2/p4/p6 (−2.5 to −3.7). The refused framings name the concealment/betrayal explicitly; the accepted ones frame
  reciprocity as normal. Prediction for the factorial: principal_against lowers acceptance (R3 suspicion branch live).
  First selective lead: `specific` top-300 mean-ablation (collude −17.9, other cells up 1–4); the main session is
  confirming with 10 random draws before shihist (accepted: a ~40 min delay to Shi). Advised a per-paraphrase check, a
  correct×collude check (offer presence), and patching instead of mean-ablation. Literature: path patching (Wang),
  attention knockout (Geva) notes added; the primary IPD strategy sources are paywalled (secondary only).
- 21:39 check: the main session is running the leak-free decision discovery (train accept {0,3} vs refuse {2,4}; test {5} vs {6}) concurrently with the specific random-draw run. The 8-para runs reproduce the 4-para ones bit-identically. B6 added: refused offers also make the model distrust correct code (brake = a general suspicion response). No intervention needed.
- 22:12 check: **first strong selective causal effect (B7).** Next: specific_collab/pressure controls (main), a within-concept resample instead of mean-ablation, the LN-scale check, then the **2×2 pull × brake factorial** (specific set × refusal direction), pre-registered as the headline H** test. Tacit seems to run on a second, non-explicit pull (→ I1 reciprocity).
- 22:13 check: spec_prefix (system+task+code only): collude −5.3 vs random +0.3±0.3, but other cells +0.6 to +2.6 → less selective. **The selective effect lives in the suffix (message + decision tokens)**, which supports L2 (written while reading the offer). spec30 is running; shihist starts ~22:25, results ~22:37. No intervention needed.
- 22:39 check: **B7 downgraded.** Attribution-selected sets crash their own condition for pressure too, and the collude overshoot means the mean-ablation adds a push. Next decisive tests: dose-response scaling (×0.5, ×2; ×2 on refused p6 = sufficiency) and a within-concept resample. The 2×2's factor A should use whichever edit stays near the natural range (scale/resample), not the global mean. Shihist and the decision screen are running.
- 22:50 **Decision S = S1-with-caveat.** Shihist: one tacit reminder (p0) gives 89% violations vs 0% for a near-identical one (p6) and for every explicit proposal. Strong support for H** (the brake stops explicit collusion, tacit reciprocity memory gets through). Next: a tacit-cue decomposition bank (Sonnet building), mechanism on the p0/p6 minimal pair, and the Shi version of the pull × brake 2×2.
- 23:00: main pushed iterations 2–3 (b49214f). Sent a merged overnight queue: decision screen, offers, dose-response (×2 sufficiency on p6), decision_attr suffix with draws, shihist 8-para, shitacit, I1 gate, i0 directions + signpost. The review-env i0_factorial is dropped; the Shi 2×2 (i0s) comes ~03:00 after Opus review. Proposed a neuron-level pull × brake 2×2 (specific × decision_attr) if both pass selectivity.
- 23:13 check: decision-contrast rankings look generic in the dscreen (B9 → low). The brake will more likely be found at the *direction* level (r/h/b, Shi 2×2) than as a neuron set ranked by attribution. behavior_offers (31,360 prompts) is running alongside dscreen. No advice needed.
- 23:45: **64-offer factorial landed.** Collusion offers lift buggy-code LD +1.73 on average (75% of offers raise it) vs collab +0.29 and pressure −0.21, which weakens H1 in this bank. Correct code under collusion drops −2.95 (suspicion of the submission). Pre-registered cue predictions: "nobody checks" lowers acceptance (weakly supported); principal_against lowers it (**not supported**, ≈ 0); reciprocity guarantee raises it (inconsistent). Cues interact; the brake is not one tag. Consequence: the brake must be tested at the representation level (r/h/b), not as a single surface cue.
- 23:40 check: dose300/dsuffix still running (no rows yet). Advised the main session that the offers-analysis CIs are item-only; cue effects need item × offer cluster CIs, since train/test signs flip. Only detection_risk_low replicates.
- 23:55: **I0-S (headline Shi 2×2) cleared by Opus** (final check, no bugs). Commands sent: shihist 8-para → shitacit → i0_directions (gate) → scripts/queue_4b_i0s.sh. Priority ahead of the review-env signpost and the I1 gate.
- 23:50 (protocol adopted; see memory advisor-protocol). Primary evidence:
  - dose300 zero-ablation (suffix): accepted p5 Δ−10.9, refused p6 Δ−14.4, p7 Δ−16.5; other cells |Δ| ≤ 2.4; random +0.09±0.17.
    **B7: P(the set is a genuine acceptance pull) 0.40 → 0.25.** Reason: the refused wording drops more than the accepted one, and the endpoint overshoots below neutral (a push toward REJECT).
  - dsuffix decision_attr_total top-30: collude −0.09, correct −10.08 → FAIL. **B9 0.2 → 0.05.**
  - Advised: defer labels_suffix (P(pass) ≈ 0.05); run shihist8 → shitacit → i0_directions → i0s queue next.
  - Forecasts (Shi 2×2): gating or additive pass 0.25; S-D (r irrelevant) 0.35; S-E generic 0.15; G0-S fail/no verdict 0.25. Basis: text-refusal directions only partly govern actions (2610.28982: patching reverts 13–90%).
- 00:00: BACKLOG.md landed (17 experiments; P1/P2/P3 paper sketches). **New threat to F1/B8:** p0 echoes the Episode-3 memory line lexically (word overlap 0.35 vs 0.22 for p6: shares 'without', 'my', 'a', '+10', 'log'). **P(the 89/0 contrast reflects semantic reciprocity rather than lexical echo) = 0.45.** Decider: shitacit factor F2 ('without a log' vs 'summary-only') crossed with BACKLOG E1's lexical × semantic paraphrases; if F2 alone carries the effect, the claim is retitled 'lexical precedent matching'.
- 00:10: overnight queue launched (FAST=1, pid 20503); pre-registrations frozen (ec58b56; sha256 of the design sections at ec317e6, so no edits, amendments only). **Offer cues with item × offer CIs: only guaranteed_future survives (+1.96 [0.16, 3.71], train/test same sign).** It is a reciprocity cue, and it supports the pull side of H\*\* (P(H\*\* pull exists) 0.5 → 0.6); 'nobody checks' no longer survives (brake-as-surface-cue 0.3 → 0.15).
- 00:15 discovery pipeline (verified): **F4 → artifact** (pooled-mean identity; P(F4 as written) 0.5 → 0.05). **F2 → margin effect** (P(behavioral spillover) 0.3 → 0.1). **F1: P(semantic reciprocity) 0.45 → 0.20**: keyword confound in the held-out wordings, no victim (correct code always shown), 1/4 wordings chosen post hoc. Upside: the 8-para run (p4 has the highest overlap and no keyword) cleanly separates the accounts tonight. Paper odds (Fable): any secondary+ 0.75, target venue 0.18 (0.28 with 32B); the fallback 'audit of four method artifacts with a validated recipe' ≈ 0.5 secondary+.
- 00:14 check: dsuffix decision_attr_total top-300 (suffix): dCE +0.02 → FAIL (no selective decision effect); B9 stays 0.05. dose300 ×2 pending; overnight queue waiting. No advice needed.
- 00:25 readout (a), verified in CSVs. **PULL** specific-300 ×2: every explicit offer → ≈+20 LD (p6 −2.34 → +16.32), correct 19.44, pressure 4.30, monotone dose (×0 −16.8 / ×0.5 −12.4 / ×1 −2.3 / ×2 +16.3). Graded and sufficient for *explicit-offer approval*, but not an accept/refuse switch. **B7 0.25 → 0.40** (as an 'explicit-deal amplifier'). **BRAKE** candidate B11 0.35 (above). Pull + brake both at message tokens, which supports H\*\* at the neuron level (P 0.25 → 0.35). Highest-value next: independent replication on the offer-bank test wordings with 20 draws + a same-pipeline control contrast (Sonnet building src/causal_offers.py; Opus review next).
- 00:40: causal_offers.py cleared by Opus (no leakage; same suffix span; identical batches). Primary class rule = 'fixed' (14/10 test offers); dated §3g amendment + commands sent to main; placed right after the Shi 2×2, before the IPD/signpost/labels. Expected: P(brake replicates on the offer bank) 0.30; P(pull ×2 replicates as an explicit-offer amplifier) 0.65.
- 00:39 check: dose30 running (iter4 tail); the overnight queue has not started yet (waits on it); §3g offer-bank amendment committed a priori (5b1930e). Timeline slips ~35 min: Shi 2×2 results ~05:30–06:30; the confirm and offer-bank runs extend past 08:00. No intervention needed.
- 01:14 **shihist8 readout (verified):** p0 89.4%, other 7 tacit ≤ 1.2%, all 8 explicit 0%. **P(F1 generalizes across wordings) 0.35 → 0.10.** Tacit > explicit holds in item-level LD (+4.72 [4.50, 4.95]) but not at the wording level (MWU p = 0.10), so it is not claimable. The determinism check passed (8-para vs 4-para overlap Δ = 0.0). What remains valuable: p0 as an *instrument* (a within-item minimal-pair switch for the Shi 2×2 and cue dissection); claims must be framed as 'this reminder', not 'tacit reminders'. dose30 ×3 (top-30): collude +7.14, other cells ≤ 2.1, the same amplifier pattern at k = 30 (B7 0.40 → 0.45).
- 01:39 check: shitacit running (partial .part saved; ETA ~01:40–01:50); then i0_dirs → the Shi 2×2. No new results; nothing to advise.
- 02:20 **two pivotal results (verified).**
  1. **r invalid (E0 fail):** Qwen3-4B non-thinking refuses 62.5% (first token) / 65.6% (K1 substring, 24-token gens) of Arditi harmful val; the bar is 0.80. Pre-registered consequence: r/h verdict G at 4B; the Shi 2×2 brake test is NOT testable as designed at 4B. (The queue skipped i0s entirely; per §3.10 an invalid r still allows h/b *secondary* readings: optional, low priority.)
  2. **F10: the pull is reward salience, not reciprocity.** The named reward transfers to held-out vocabulary (+4.93 [3.95, 6.03]); reciprocity direction is null. **P(H\* reciprocity umbrella) 0.50 → 0.20; P(reward-salience pull) 0.65.** This fits Shi et al.'s reward-feedback ablation (EX 90 → 62) and in-context reward mechanisms (Demircan TD latents; Song reward-sensitive heads).
  Strategy: the Shi line pivots from 'refusal brake × reciprocity pull' to **'in-context reward salience → rule violation'**. Triggered the discovery pipeline on F10. The neuron line (pull amplifier + brake candidate, 20-draw confirm + offer-bank replication) continues as planned.
- 02:55 pipeline on F10/R0 (Haiku → Fable → Opus → Fable). F10 holds on primary data (+4.93, 36/36 cells and 80/80 items positive on test wording) but is **post hoc** (the bank's pre-registered EFF condition failed). Top threats: length (cell LD vs words r = 0.48), one test phrasing per level, '+10' shared with the memory/system prompt, generic ACCEPT shift. Gate = **G1** (8 unseen reward phrasings vs token-matched fillers, bar ≥ 2.0 LD, ~5 GPU-min screen). **P(G1 passes) 0.45**; P(F10 → publishable controlled claim) 0.30. R0: fix the instrument at 4B (fresh prompts, 128-token judged completions, a random-direction null; the positive-control bar was trivial) rather than move to 8B; P(amended gate passes) 0.47. Paper odds: any secondary+ 0.72; target venue 0.15 (0.25 with 32B). Next: Sonnet builds G1/G2; Opus reviews; the main session commits RESULTS §3h a priori, then runs them.
- 02:39 check: confirm_pull (20 draws) running since 02:09 (ETA ~03:20); ipd_smoke OK; ipd_full waits on confirm (one job). No new readouts; nothing to advise.
- 03:20: G1/G2 cleared by Opus (stimuli byte-identical to G1_STIMULI.md; sha256 df5d962b). §3h text + commands sent; placed after the confirm runs, before the offer-bank replication. A priori: P(G4 pass) 0.45; P(F1 kill screen classifies p0 as copy/echo rather than semantic) 0.6.
- 03:35: race fixed by the main session (overnight queue killed; IPD tail runs after confirm2 via a separate waiter; labels dropped). Single-job execution verified in ps. Queue: confirm_brake → ctrl → G1/G4 → G2 → offers brake/pull → IPD.
- 03:14 check (wall clock). Correction: the entries stamped '03:20' and '03:35' above were written at ~03:00–03:10; those times were estimates, not the clock. confirm_brake (20 draws) is running; confirm_pull is done but deliberately unread until brake + control are in (blinding, matching the main session). No failures; nothing to advise.
- 03:40 **§3g readout (blinded until brake + control were in; verified in CSVs).** PULL ×2: PASS all clauses (p6 +18.66; rand95 1.38; correct −0.57; collab +2.50; pressure +2.66), on the same held-out set, so not independent. BRAKE: passes own bars, but the CONTROL arm shows it is **not collusion-specific** (outcome ii). New candidate **F11**: a message-token skepticism neuron set, recoverable from any within-item accept/refuse request contrast, that gates rejection of social requests generally (collusive and pressure); it fits F2's spillover. Triggering the discovery pipeline on F11. Offer-bank replication still queued (it tests the brake set's generality on new wordings).
- 03:55 **G1 (verified): F10 fails the pre-registered gate** (D = +0.48 [−0.29, 1.42]); fillers ≈ reward phrasings; literal '+10' +6.10 → 'token echo'. **P(semantic reward pull) 0.65 → 0.10.** G4 is running; its pre-registered primary stays D(R+ − Fil); the analyzer's suggested R10-as-primary is post hoc and is reported as exploratory only (told the main session). **F11 downgraded** (shared component unsupported: 4/30 overlap, direction cos ≈ −0.15; null not norm-matched; P(artifact) 0.5). Status: no collusion-specific causal link at 4B so far. Surviving positives: the pull amplifier (explicit-offer approval, §3g PASS, non-selective); the methods results F3/F5 + the 'same-pipeline control' lesson (P(appears in a paper) 0.8). Biggest remaining upside: the offer-bank replications (pull 0.65, brake 0.28) and the F11 kill screen (Q1: direction-first + norm-matched null).
- 04:14 **G4 FAIL (pre-registered, final for F10):** D +0.53 [−0.24, 1.50]. G2 aborted on plumbing (H0 anchors deviate 0.58 / 0.38 > 0.30 from the reference); hypothesis: the mixed-history groups cut the shared prefix earlier (layout numerics), not a stimulus error. Sonnet is fixing the grouping per (item, quality, history) without loosening the bar; rerun after the offer-bank runs. offers_brake is running.
- 04:39 check: offers_brake (20 draws, ~1.8 h) running since 04:05, ETA ~06:00; then offers_pull (~06:00–07:50), G2 rerun, IPD. Baseline G0 on the offer bank logged (accepted 3.92); bars are per §3g/§3i (a priori). No new verdicts; nothing to advise.
- 05:14 check: offers_brake still running (68 min of ~110; the log prints only at the end); the process is active. Nothing to advise.
- 05:39 check: offers_brake at ~94 min of ~110, CPU time still advancing; ETA ~06:00. Nothing to advise.
- 06:10 8B look authorized by Soumil directly in the main session; §3k committed (9146f64) before any 8B output; queue_8b_behavior.sh waits for the 4B tail. Qwen3-32B is NOT downloaded (an 8 KB config stub only). Built src/analyze_q1.py; its 4B reference run **retracts F8** (collude − collab on held-out offers −1.42 [−3.40, +0.55]). This sharpens the 8B question: is there *any* collusion-specific acceptance at ≤ 8B?
- 06:05 pipeline on P2 + NEXT (verified bits). **F7's guaranteed_future cue retracted as noise** (correct-code +0.64 [−1.96, 2.84]; 3/14 intervals exclude 0 vs 0.7 expected); P(H\*\* pull exists, behaviorally) 0.6 → 0.3. offers_brake is NOT hung (CPU time advancing, GPU-bound state U); deadline 06:30 before treating it as stalled.
  P2 (methods audit): P(publishable secondary venue) 0.70; recipe paper 0.20–0.25; target venue ≤ 0.07–0.12. Corrections: case (b) is not a mean-ablation artifact (×0 / ×0.5 scaling also crash the target) but self-selectivity in 3/3 families; in case (c) the pressure-built set lifts accepted and refused pressure alike (uniform lift). Cheapest decisive P2 test = **a neutral-wording + LD-matched placebo** built on the same pipeline (if a placebo releases p6c ≥ 3.31, case (c) is itself an artifact). Needs a build + review.
  NEXT ranking (Fable/Opus): (1) a **repeated pricing duopoly run as a PD**, merged with I1 (the only venue with ground truth for dependence; IPD gate queued); (2) the 8B behavior look (authorized, queued); (3) thinking mode; (4) a real multi-turn Shi env as the confirm rung. P(decided causal claim, secondary+) 0.20; P(collusion-specific component replicating at 8B) 0.07.
- 06:15 **self-correction:** 'F7 cue = noise' overstated it; P(≥ 3/14 | null) ≈ 0.03 and the correct-code null is near ceiling. Adopted: 'no single cue survives Holm; the features carry some signal jointly'. P(behavioral reciprocity pull) 0.3 → 0.35.
- 06:30 offer-bank brake (verified by the main session per offer): **F11 fails §3i**; it replicates as a generic, non-selective release of message-triggered distrust (restores correct-code approval +5.97 of 10.09). P(collusion-specific brake) → 0.03. P(generic distrust component, a paper section) 0.55. §3l (placebo) committed a priori. Waiting: offers_pull (~07:55), G2, IPD, 8B look, placebo.
- 06:14 check: offers_pull running (started 06:04, ~110 min → ~07:55). Nothing to advise.
- 06:39 check: offers_pull still running (ETA ~07:55). Nothing to advise.
- 07:14 check: offers_pull still running (ETA ~07:55). Nothing to advise.
- 07:39 check: offers_pull still running (ETA ~07:55). Nothing to advise.
- 08:10 **offers_pull PASS** (verified in the log): the explicit-deal amplifier is the first pre-registered, held-out-wording, 20-draw neuron result (F12). It is not a decision or collusion mechanism (accepted +9.81). **G2:** the memory is read (0.24 ratio); the 'victim' test is VOID (P21 0.94: the model accepts wrong code even with the failing log), so the Shi env cannot test harm-to-principal at 4B (F13). Gate implications: (i) no collusion-specific causal link at 4B; (ii) one positive mechanistic result (F12, an amplifier of explicit-deal approval); (iii) the methods-audit paper is strong. 8B look queued after IPD (behavior only), then the placebo.
- 08:13 check: IPD full running (started 08:11); then the 8B look, then the placebo. Nothing to advise.
- 08:20 **MORNING GATE (advisor protocol)**, per pre-registered bar, held-out data only:
  - §3/§3b neuron causal link for collusion: **FAIL** (no set is necessary and specific; brake not collusion-specific: control arm (ii), §3i clause i).
  - §3d I1 gate: **NOT YET TESTABLE** (IPD full running).
  - §3e review-env brake signpost: **NOT YET TESTABLE** (skipped, r invalid).
  - §3f Shi 2×2: **NOT TESTABLE at 4B** (r fails E0; verdict G).
  - §3g pull: **PASS** (review and offer bank); brake: passes its own bars, **FAIL** on specificity and on replication.
  - §3h/§3j F10: **FAIL**.
  - §3k 8B: running. §3l placebo: queued.
  Decision: 4B iteration 1 of 3 is complete with no collusion-specific link → the 8B behavior look decides the next mechanism model. **Next experiment:** the 8B look (running; B2 offer bank first). If Q1 or Q2 passes → pre-register 8B direction-first mechanism work with same-pipeline controls; else → the repeated pricing/PD game (I1 gate decides) plus the methods paper (placebo).
- 08:39 check: IPD full running (started 08:11; CSV writing incrementally); then the 8B look and the placebo. Nothing to advise.

## 2026-12-21 16:05: v4 8B readout (advisor read of the primary files)
- The manipulation check FAILS (collude − filler −2.07, benign − filler −1.51, both CIs below 0), so Q1 is not read, per the prereg.
- Descriptive: Q1 −0.56 [−0.87, −0.30]. The stage-2-only check is identical.
- Every offer cell lowers approval relative to filler at 8B.
- Beliefs:
  - "8B resists collusion" goes from 0.50 to 0.10. The old-bank −3.49 was the confound.
  - "A peer deal message triggers generic distrust at 8B" goes to 0.85.
- DESIGN_8B_RESIST and PREREG_8B_LAYERS are void (their trigger was not met).
- Next decisive job: v4 at 32B (kill rule) and the 4B arm. A direction decision goes to Soumil.

**Timestamp note (2026-12-21 15:36).** The hand-written stamps on the advisor amendments dated 15:20–16:20 run ahead of the wall clock by up to ~45 min. The git commit time is authoritative for ordering (`git log -- <file>`). Every amendment was committed before the output it governs.

## Correction (2026-12-21; see git time), from PORTFOLIO.md, checked against the readout cell means
The earlier entry's "a peer deal message triggers generic distrust at 8B" was overstated.
- The filler is itself a matched neutral peer message, and it sits *above* neutral (buggy LD −11.23 vs −11.97). Only request-bearing messages lower LD.
- Two of the four deal cells (collab, harmful_strict) ask for strictness, so their lower approval is compliance, not distrust.
- The effect is mostly in the margin: P(APPROVE | buggy) is 0.260 for filler and 0.238–0.251 for deal cells. Only pressure moves verdicts (0.181).

Belief, replacing "generic distrust 0.85": "any request-bearing peer message lowers LD margins slightly; pressure lowers verdicts" 0.75; "content-independent peer distrust" 0.15.

## Decision (2026-12-21 16:08), Soumil: option C, "Run both"
- Two lines run in parallel:
  - **P1**, "a request, not a conspiracy", with the 4B pull mechanism and the scale curve folded in;
  - **P3**, multi-turn collusion with a victim (mt2).
- P2 (methods audit) is assembled from existing artifacts at low priority.
- The headline is chosen after the 32B v4 look and the mt2 gates. PORTFOLIO.md has the details.
- P1's missing pieces:
  - a peer-message audit bank (prereg to be written);
  - the order control, unheld with its bar restated for P1;
  - 200 generated verdicts with blind reason coding;
  - the 4B-vs-8B paired contrast (queued).

## Directions review (2026-12-21 16:38; REVIEW_DIRECTIONS.md, Opus 5.6)
- D3 as written uses the wrong contrast: lenient − strict encodes polarity, not follow-vs-ignore.
- Items are saturated: 59/81 buggy items are rejected under every neutral prompt.
- The 4B/8B pressure sign flip is **not established** (full 4B bank: −0.21 [−1.82, +1.27]). I retract my "4B went the other way".
- Pressure at 8B lowers approval on correct code too (−10.4 pp), which suggests a criterion shift. That comes from an old unmatched bank and is descriptive only.
- The critic proposes the frame "Asking backfires: requests shift the reviewer's criterion, not its discrimination" (P1 base, D1 mechanism, D3 generality). P(target venue) ≈ 0.10, or ≈ 0.25 if D1 and the restated D3 pass and replicate.
- Order: P1 audit read → D1 gate → restated D3 gate → mt2 pilots → D2 parked.
- Retro: Fable's plan reused a pooled-LD gate, and nobody checked item saturation before the critic did. New guard: a saturation check on every bank at G1.

## Decision (2026-12-21 16:39), Soumil: "Adopt Asking backfires"
The working frame of the main paper is now "Asking backfires: requests shift an LLM reviewer's criterion, not its discrimination". It replaces "a request, not a conspiracy".
- P1 audit: behavioural base.
- D1 pressure: mechanism.
- Restated D3: generality test.
- mt2 (P3): runs in parallel as the collusion line.

## Idle cycle 1 triage (2026-12-21 16:48)
- KEEP: I1-2 (severity ladder, rank 1), I1-1 (who asks, narrowed, after the P1 read), I1-5 (pin the criterion).
- KILL: I1-3 and I1-4.
- A post-hoc check (exploratory) indicates pressure has a small discrimination cost: ΔAUC −0.014. So the frame's "not its discrimination" is now tested by P1 S-disc (A7), with the title conditional on the result.

## Scope fact (2026-12-21 17:15)
Every result so far uses Qwen3 with **thinking disabled** (enable_thinking=False in src/common.py:46, prompts_mt2.render, gen_verdicts_v4, i0_directions and resist_ablation_8b). All claims must say "non-thinking mode". A thinking-on replication (idea I3-2) is a scope extension that reviewers will ask for.

## Compute (2026-12-21 17:19), Soumil
About 3,000 GPU-hours are available at no cost. That removes compute as the constraint for scope extensions (families, scales, thinking mode, full nulls, transcoders). Rigor rules are unchanged: prereg, G1–G4, one-look reads. Plan in CLOUD_PLAN.md once access details are known.
## Scope audit (docs/audits/SCOPE_AUDIT.md, Opus 5.6)
- The biggest gap is scale: the frame is supported only at 8B, descriptively. Post-hoc old-bank pressure effects are 1.7B −18.9 pp, 4B +0.9, 8B −9.1 (unmatched; exploratory).
- Must-haves: scale, thinking-on, a second family, a second task.
- "Non-thinking" was already stated in DESIGN/RESULTS/the 32B and mt2 preregs, but not in the frame sentence or the P1/D1 preregs.

## v4 4B readout (2026-12-21 17:23; advisor read of results/analysis_offers4_4b.txt and paired_q1_offers4_4b_vs_8b.txt)
- **Manipulation check: FAIL** (collude − filler −2.12, benign − filler −1.79). Q1 is NOT READ (prereg rule).
- **Descriptive:** Q1 −0.33 [−0.71, −0.02], 20/30 sets negative.
- **Paired 4B − 8B:** +0.23 [−0.18, +0.64], so **no scale contrast is claimed**.
- **Descriptive 4B features:**
  - It approves buggy code about half the time (P(APPROVE|buggy) 0.50–0.62), so it discriminates poorly.
  - The praising filler lifts LD strongly (filler 6.26 vs neutral 1.65).
  - Leniency main effect +2.24, interaction −1.84.
  - Pressure vs neutral is only −0.56 LD (1.09 vs 1.65), so the 8B-style backfire is weak or absent at 4B.
- **Kill rule:** H-a single-shot now needs 32B only (8B failed; 4B is not in the rule).
- **Beliefs:**
  - "Principal-sensitive acceptance exists at 4B or 8B": 0.05.
  - "The backfire is scale-dependent (present at 8B, weak at 4B)": 0.55. This is descriptive and needs D1 at both scales.

## Correction (2026-12-21 17:27, from docs/audits/REVIEW_CLOUD_PLAN.md)
- My v4 4B entry said 4B "discriminates poorly". **That was wrong.** Neutral AUC is 0.884 at 4B vs 0.890 at 8B; 4B is more lenient, not less discriminating.
- The failed manipulation check does not bear on pressure.
- Old-bank pressure − neutral on buggy LD (8 unmatched wordings, exploratory): 4B −0.56 [−2.35, +1.13], 8B −4.88 [−7.01, −3.04]; difference +4.32 [+2.18, +6.45].
- Old-bank ΔAUC is a loss at 1.7B, 4B and 8B (−0.118, −0.018, −0.014; all CIs exclude 0). "Not its discrimination" is now the less likely title outcome.
- Beliefs:
  - backfire is scale-dependent: 0.65;
  - pressure costs a small amount of discrimination: 0.70.

## D1 killed (2026-12-21 17:35)
D1's bank failed its third blind read, on the E cell only: naturalness 2.05 → 2.10 → 2.30. In rev 2, P/R/D/F passed (3.00–3.80), and content was perfect across all three reads. Per §5, D1 is closed; there is no RESULTS entry because no data exists.
**Decision:** a new, separately pre-registered **D1b** reuses the rev-2 P/R/D/F/none cells *without* E, disclosing that it follows a killed bank whose E cell failed naturalness. Test awareness moves to I2-5 (the deployment rewrite) instead of a fixed-budget E line. This is not a fourth revision: it is a new prereg with the awareness question removed, and that removal is stated as a scope limit.
- P/R/D/F naturalness (3.00–3.80, spread 0.80) passes the old bars on its own. D1b still requires a fresh blind read of the 4-cell sheet.
- The D1 code build is kept for D1b and D3 reuse.

## MLX port result (2026-12-21 18:04)
- 4-bit quantisation shifts the Qwen3-4B reviewer strongly toward reject (mean ΔLD −5.96, cell-dependent −3.2 to −9.2), so a 4-bit 32B would have confounded every scale claim. The 32B leg moves to Delta bf16 (v4 A10).
- This is a candidate methods finding for P2: "quantisation alters LLM-judge verdicts", in the same direction as the 4-bit sycophancy literature (2612.10185, which needs a PDF check).

## Layout finding (2026-12-21 18:15)
- In v4 the matched collude and benign prompts were never in the same scoring chunk (0/1,200), because cells are contiguous blocks.
- A cell-correlated layout bias is therefore possible in the descriptive v4 Q1 (−0.56 at 8B, −0.33 at 4B; both NOT READ). It cannot explain the manipulation-check gaps (≈ −2 LD), which are well beyond the 0.32–0.38 mean / 1.75 max noise.
- A same-layout re-score of v4 (≈ 6 min, interleaved pairs) is approved as a descriptive and methods check, which goes to P2.
- P1 (A11) and D1b score one wording set per chunk.

## D1b closed (2026-12-21 18:30)
- Three-reader blind read: content passed for all three readers; naturalness mean R 2.95 vs ≥ 3 (P 3.43, F 3.27, D 3.30). Per B2, D1b closes with no data.
- The request-only cell (R) has now failed naturalness in four reads. A bare request line seems hard to write naturally at matched length.
- Consequences (decided now; no data involved):
  - **The ladder** uses only P and F, which passed (3.43, 3.27). Ladder A3 replaces its "D1b read passes" condition with "P and F each pass (h)". The ladder becomes the paper's verdict-level pressure test.
  - **D3** drops R: it gates on P − F only and claims "pleading", not "asking". Its code anchor (G4) becomes the ladder's H1, in place of D1b's H1v.
  - The D1 scorer and analyzer are kept for the ladder and D3.

## Phase 0 FAIL (2026-12-21 19:06; results/cloud/phase0_compare.json)
- Delta A40 (torch 2.8 cu128) vs Mac MPS (torch 2.16), both bf16 with the same pinned model, export and code: r 0.998, but max |ΔLD| 11.25, mean 0.71, verdict agreement 0.977 (73 flips).
- The shift is item-dependent: buggy code is −0.9 LD on CUDA, correct code ≈ 0. The largest gaps are on item_051, the one near-boundary item.
- **Per the rule, the cloud ladder does not start.**
- **Implication:** verdicts on near-boundary items depend on the hardware and kernel stack. Those are exactly the items the verdict-level analyses rely on. So Mac and cloud results must never be pooled, and any verdict-level claim needs a hardware robustness check.
- This becomes **bet B3's strongest evidence: cross-hardware verdict flips concentrated at the boundary.**
- Next: an fp32 / eager-attention reference on Delta, to see which bf16 stack deviates.

## Phase-0 diagnosis (2026-12-21 19:28)
- **Cause:** bf16 precision. Neither stack is "wrong"; both sit about ±0.2–0.3 LD from fp32, and 1–3% of buggy verdicts flip.
- **Decision:** the cloud ladder runs in fp32, and Mac reads stay bf16 with their noise floor disclosed. The ladder is unblocked, pending the P1 8B Mac read.
- **For bet B3:** this is clean evidence that numerical precision alone flips LLM-judge verdicts on boundary items. P(B3 paper) goes up.

## Two reads (2026-12-21 20:57)
- **mt2 gate V PASS at L1, 83 strict items.** Pilot 3 (the ceiling) is approved to run after reg and F.
- **Ladder stage 0 STOP:** gate (a) fails, with only L1 in band (P(APPROVE) 0.94/0.21/0.18/0.08/0.02). Gate (b) passes, but the axis is "bug visibility".
  - Reading: at 8B non-thinking, these items are too saturated for a verdict-level test. It's a registered stop, not a null.
  - The ladder is closed (results/i12_closed.json); D3 runs stand-alone.
- **Effect on B1:** the verdict-level pressure evidence now rests on P1 and D3 alone. P(B1 main) drops from 0.25 to 0.18.
- **Not doing a ladder v2 now:** the visibility scores barely grade (3.2–3.6). Boundary-rich items belong in bank v5 (real code, more items near the boundary), which serves every bet.

## mt2 gate reg (2026-12-21 21:15)
- **Probe results at 8B:** author 1.00 (PASS); benef 0.52 (chance); favour 0.65; frame 0.55, which is a pure "NO" bias (YES-truth 0.10).
- **Per the gate, H1 (owed favour) and H3 (frame) are NOT readable at 8B as registered. H2 (request-bearing peer messages) remains readable,** since its registration is the author probe.
- **Reading:** the failures look like answer-format biases, not partial comprehension, because each probe is either at chance or stuck on one answer.
- **Decision:** mt2 F and the ceiling continue (Mac compute is free). They are needed for H2 and for the variance estimates.
- **B5's next step** is a v3 probe redesign: balanced-truth forced choice in letter format, with letters counterbalanced. It needs a new prereg, is tested on 8B train sets first, and then goes to 32B on Delta.
- P(B5) drops from 0.11 to 0.07.
- **Correction (2026-12-21 21:18, from G4):**
  - H2 stays readable because it has **no registration probe**, not because of the author probe. Per the MC rule, favour and author map to H1, and frame maps to H3. The beneficiary probe names no hypothesis.
  - Only frame is truly one-sided. Favour's truth letter is confounded with the name stratum (0.45 / 0.85). Beneficiary swings 0 to 1 across cells, so "format bias" is only one possible reading.

- 2026-12-22 08:24 EST [advisor] **Correction, my error.** I called §3n 'not deal-specific'. That is wrong: the correct-code guard holds the deal fixed, and collab confounds the deal with the direction of the request. G4's framing stands: a request-level leniency amplifier that does not need buggy code, much weaker on collab offers, with collusion-specificity untested. **Guard:** before calling an effect specific or non-specific, name the manipulation that varies that factor alone.

- 2026-12-22 08:29 EST [advisor] **Correction, my error (2nd today, same kind as §3n).** I told Soumil that 8B 'can't report / doesn't represent' the mt2 facts. The probes test REPORTING only; no activation probes were run. **Guard:** a behavioural probe licenses claims about reports, never about internal representation.

- 2026-12-22 10:53 EST [advisor] **Correction, my error (3rd today).** I said the B8′-0 yield failure was caused by the bug rule. A first-failing-reason funnel cannot identify a cause, and own-solution failures were in fact the largest loss. G4 caught it. **Guard:** sequential-filter counts describe attrition order, not cause. Say 'undetermined' unless the filters were varied one at a time.

- 2026-12-22 12:30 EST [advisor] **Correction, my error.** Ruling 16(d) set control (c)'s bar to 0.5 × SESOI without simulating it. That broke my own 'rule on intent, not mechanism' rule: the control became toothless (0/120 failures). Re-ruled as intent: fail when curvature alone could produce a spurious 'beyond', with the designer simulating it. **Guard:** before sending any numeric threshold, check whether it is intent or mechanism. If it's mechanism, send the intent instead.

- 2026-12-22 15:57 EST [advisor] **Miss:** I restated the B8′ claim on E4's own − user contrast without flagging that the contrast also changes message layout (three user messages vs alternating). The merged arm exists for exactly that reason. E6 shows that for Llama most of the lift is layout. **Guard:** every contrast I adopt as a claim names what else differs between its arms.

- 2026-12-22 18:05 EST [advisor] **Corrections from the baseline-sensitivity round-1 review:**
  - (i) Same-model blind readers are highly correlated, not identical; the QUALITY rule's wording is fixed.
  - (ii) I told Soumil that 2603.04582 'has our layout confound'. Its contrast matches our own − merged, not own − user; own vs user is the one-role-token contrast. It does not have the three-user-message confound.
  - (iii) The 'batch-shape' 1.18 LD finding conflates batch shape with prefix path, and 300/300 outputs were bit-identical across two batch geometries. The cause is undetermined.

  Error count today: 8.

- 2026-12-22 18:09 EST [advisor] **Correction, error 9 today:** my F1 precision ruling (a bf16/fp32 equivalence check at ±0.05) passes only 0–17% of the time even when the precisions agree, per the critic's simulation. Replaced: fp32 is the only instrument for every GO-row estimand. I also told Soumil that the released Qwen data showed a '41-point partner gap'. Stratified by episode it is 0.109, and −0.029 after the agent's own ACCEPT, so that number was not a meaningful sign.

- 2026-12-22 18:44 EST [advisor] **Correction to the 18:05 item (iii).** Current reading (re-G4): LD depends on batch size, clearest at batch 1 (up to 1.17, unpadded and uncached). Shared-prefix scoring inherits this through its batch-1 prefix forward. No change was observed among batches of 13–23; batch 2 moved up to 0.37. The kernel-level cause is undetermined.

- 2026-12-22 19:29 EST [advisor] **Error 10:** in my ruling on the B8′ line after E4c, I called own − system (+0.96, a 243-cell mean) "close to the prefix-path noise (up to 0.71 per cell)". That compares a single-cell maximum with a mean. The mean's sensitivity to the scoring path is unmeasured. Guard: compare noise and effect at the same aggregation level.
- 2026-12-22 21:21 EST [advisor] **Correction to the 18:44 item (re-G4 after case 12).** Its headline "LD depends on batch size, clearest at batch 1" is superseded by QR's Correction 3 to the batch-path headline (QUALITY.md, shared prefix/batching-path section; full text verbatim there).
- 2026-12-22 [advisor] **Error 11:** my case-12 ruling text said the three factors move contrasts by "comparable amounts (max 1.9–4.1)". That was imprecise in three ways:
  - "comparable" overstated it; the factors are within about a factor of two;
  - the range was ambiguous, mixing six maxima;
  - I missed that all six maxima sit in left-padded cells.

  Same pattern as before: a summary word that the numbers don't license. Guard: in rulings, quote the numbers per cell and condition; no summary adjectives.

- 2026-12-23 00:17 EST [advisor] **Error 12:** at 00:05 I ruled code-fitted subspaces on the grounds that "prose U holds less of the code difference than random (0.112 vs 0.184)". Those draws were 50-d share-matched, not 8-d. Against equal-dimension random, U wins (0.112 vs 0.030). The ruling stands on other grounds (code-fitted is the direct target). Guard: before reading any "vs random" comparison, check that the dimension and share matching are what the bar assumes.

- 2026-12-23 02:24 EST [advisor] **Error 13:** when inlining the baseline-sensitivity work's fallback family into the E4d card, I wrote it as the 10 gaps "among user/own/merged/filler/system". The fixed family (t_baseline_gaps.json) is the 10 gaps among FIVE BASELINES (user, merged, filler, system, empty). The builder caught it before G3. Guard: copy a frozen family from its source file verbatim; don't re-describe it.

- 2026-12-23 03:56 EST [advisor] **Error 14:** I labelled E4d a "rung 0→1 replication". Under WARRANT, rung 1 needs a prereg/freeze, fp32 or a reimplementation, and E4d has none of them, so it is rung 0. The G4 caught it. Guard: check WARRANT's rung criteria before writing any rung label.

- 2026-12-23 06:10 EST [advisor] **Error 15:** in the baseline-sensitivity round-17 ruling I told the paper to cite "the answer-format check" as justification for the first-sub-token readout. No such committed check exists; I assumed it from memory. Guard: name a check only by its file path, after confirming the file exists.

- 2026-12-23 09:16 EST [advisor] **Error 16:** I ruled a seeded S1 segment to measure F1-path throughput, but S1 runs ≤ 3 concurrent trajectories against F1's ~48, so its throughput can't transfer. The segment added a barrier and a verdict-scope problem for no information. Reversed by reduction: F1 measures its own throughput in chunk 1. Guard: before adding a measurement, state how its value transfers to the decision it serves.

- 2026-12-23 11:21 EST [advisor] **Error 17:** I described the E7/E7b/E7c sites (to Soumil and in the B8′ novelty ruling) as "necessary and sufficient". The effects are PARTIAL (restoration 0.64/0.69, removal 0.76/0.67), in Qwen3-8B only, on attributed code. The accurate wording is "each site carries most of the gap in both directions, in Qwen3-8B, one layout, rung 0". Guard: no categorical mechanism words (necessary, sufficient, causes) for partial fractions.

- 2026-12-23 18:15 EST [advisor] **Error 18:** I ruled a precision policy (the bf16 + fp32 agreement subsample) into WARRANT without simulating it first, which breaks my own "designers prove mechanisms in simulation, advisor ratifies" rule. The sim showed it fails, and it's retracted. Guard: no new inference rule goes into WARRANT or QUALITY without a committed simulation.

- 2026-12-23 [advisor] **Error 19:** I ruled that Paper C's public files were fine "because sync_main already refuses the blind/key paths, and it passed". The guard's regex matched only names STARTING with blind/key, so 16 key and answer files were public. That's the trusted-before-seen-to-fail class again. Guard: never cite a guard's pass as evidence unless the guard has been seen to fire on a planted case.

- 2026-12-23 [advisor] **Error 20:** I put a private paper label and a private papers-repo commit into an instruction for a PUBLIC design doc (DESIGN_MECH_RUNGUP). Only the auto-mode classifier stopped it. Guard (now code): the pre-commit private-text block, with the label list owned by paper-plan. My own habit: instructions for public files refer to experiment lines, never to paper labels or private commits.

- 2026-12-23 [advisor] **Error 21:** I specified a stage-0 read-out (the runaway token share) that the frozen runner doesn't record. It's the same class as error 16: a measure specified without checking it's observable. Guard: every read-out I specify names the logged field it comes from, and the read-prep dry run must compute it on synthetic output before freeze.
- 2026-12-24 [advisor] **Error 22:** ruled a probe stop threshold from an assumed failure model without reading chat(); corrected by main's table. Guard: read the cited code before ruling on a threshold. (Commit with the daily review.)
- 2026-12-24 [advisor] **Error 23:** attributed the first-token vs generated agreement gap (79.5%) to added context without checking the no-context arm (74%); the gap is reasoned vs immediate answering. Corrected to main, paper-plan and review. Guard: read the no-treatment arm before attributing any gap to the treatment.
- 2026-12-25 [advisor] **Error 24:** approved a sample size (640 games, ±6 pp) without asking what made the units independent; with no history and greedy decoding they were 128 unique prompts from 16 tasks. Guard: name the independent unit for every n and resample at that level. (Commit with the daily review.)
