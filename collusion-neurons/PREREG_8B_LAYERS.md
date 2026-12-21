# 8B transcoder layer choice (pre-registered 2026-12-21 14:40, before the v4 8B readout and before any train-split 8B activations)

**When.** Only if the v4 8B readout lands on "alignment-sensitive refusal" or on H-a (PREREG_OFFERS_V4 bars). Otherwise void, and nothing is downloaded.

**Data.** v4 **train** split only: 30 train permutation pairs × 20 train items × the buggy and correct strata. Collude and benign-lenient cells only. Test wordings are never used here.

**Activations.** Qwen/Qwen3-8B, bf16, the scoring prompt as in behavior_offers_v4.py. Take the MLP input (`mlp.hook_in`, matching the transcoder hook) at the decision position, for all 36 layers. One GPU job; store float16.

**Score per layer L.** Grouped 5-fold cross-validation by pair (whole pairs held out):
- fit d_L as the mean difference collude − benign-lenient on the training folds;
- project the held-out fold onto d_L;
- score = AUROC (collude vs benign) on the held-out projections, averaged over folds.

Seed 0; folds are fixed by sorted pair id.

**Choice.**
- Take the 3 layers with the highest score, excluding layers 0–3 (embedding-adjacent). Ties go to the deeper layer.
- Add up to 2 more only if their score is within 0.02 of the 3rd and RAM allows; at most 3 are resident at once.
- *Floor:* if the best score is < 0.70, no layer carries a usable collude-vs-benign signal. Nothing is downloaded, and the transcoder line closes at 8B.

**Recorded before download.** The 36 scores, the chosen layers, the file list and its sha256s are written to results/ and committed.

**Not decided here.** The feature-ranking and ablation test (top-k features, controls and bars) needs its own pre-registration, written after the layers are chosen and before any feature is ablated. It follows DESIGN_8B_RESIST.md.

**Amendment 1 (2026-12-21 15:00, before any 8B train activations).**
- (a) The train items are the first 20 of a random.Random(0) shuffle of the 79 train ids.
- (b) Folds: sets sorted by set_id, fold = rank % 5 (6 sets per fold). Both strata of a set are held out together.
- (c) The 0.70 floor applies to the best eligible layer (4–35).
- (d) *Per-layer minimum:* a layer is chosen only if its own score is ≥ 0.65. If fewer than 3 layers clear it, take only those that do (1 or 2 layers is allowed).
- The ≤ 3-resident limit applies at feature time, not at download.

**Amendment 2 (2026-12-21 15:20, before any 8B train activations; replaces the AUROC score).** The premortem's objection: the cells differ in text, so decodability is near-certain and picks wording layers, not layers the model uses. The score changes as follows.
- *Score per layer L:* the causal patching effect on train items, buggy stratum only. Patch the benign-lenient MLP input at L, at the decision position, into the collude run, and record ΔLD (and the reverse). The score is the mean of |ΔLD| over 5 train items × 30 pairs. Patching sweeps all 36 layers.
- *Choice:* the top 3 layers by score (skip 0–3, ties go deeper). A layer is eligible only if its score is ≥ 25% of the total collude − benign gap on those items. If no layer reaches that, nothing is downloaded.
- The AUROC is still computed, but it is reported descriptively only. Amendment 1's (a) and (b) stand; (c) and (d) are replaced by the 25% rule.

**Amendment 3 (2026-12-21 15:45, before any 8B train activations).**
- "30 pairs" means 30 sets, with both verb strata averaged per (item, set).
- The reverse patch is descriptive only.
- The extras rule is gone: top 3 eligible layers only.
- *Gap guard:* if |gap| < 1.5 LD on these train pairs, nothing is downloaded (DESIGN_8B_RESIST pre-mortem).

**Timestamp note (2026-12-21 15:36).** The hand-written stamps on the advisor amendments dated 15:20–16:20 run ahead of the wall clock by up to ~45 min. The git commit time is authoritative for ordering (`git log -- <file>`). Every amendment was committed before the output it governs.
