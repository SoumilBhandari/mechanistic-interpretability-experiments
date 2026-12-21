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
| B3 | At 4B the offer effect may be **reciprocity → leniency**, not collusion-specific (H1) | held-out wording: collab +1.83 ≈ collude +1.60; tacit +3.56 | medium |
| B4 | Neurons found by collude−neutral are the generic APPROVE/REJECT readout | screen: attr_patch top-300 steer@2 → +24–26 LD on *every* buggy cell; patching top-30 drops correct code more than collude; activation-difference sets do almost nothing (<1 LD) | very high |
| B5′ | A strong, concentrated decision-position readout exists (~300 neurons move LD by ~25), so any collusion-*specific* computation must sit upstream of it (message/history tokens, mid layers) | screen | medium |
| B6 | Refused offers trip a **brake** that generalizes to suspicion of the submission itself (H\*\*) | refused framings lower *correct*-code LD too (p2 12.1, p4 8.5, p6 12.1 vs ≈20); accepted ones don't | medium-high (behavioral) |
| B7 | A 300-neuron set (L0–23, peak L10–15; reciprocity/negotiation neurons) is **necessary for explicit-offer approval**: ablating it at message+decision tokens gives collude −15.1 LD vs random +0.2±0.3, other cells ≤1 LD. It is not the decision (refused offers crash too), and tacit is barely affected (−1.5) | spec_all / spec_suffix, held-out, 10 random draws | high for the effect; open: pull vs scrambling (controls queued) |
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
