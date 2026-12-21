# Pre-registration: is the pull amplifier a concept or a word? (2026-12-21 ~08:50, before the split is computed)

**Data.** `results/causal_offers_offers_pull.csv` (specific top-300, ×2, message suffix; 81 test items, 24 test offers,
20 random draws). CPU only; no new GPU run.

**Stimulus facts, checked on the text only, no results read.**
- Of the 24 test collusion offers, 16 contain `approv*` and 21 contain any request verb
  (approv|accept|sign off|merge|pass|lgtm|green-light).
- None of the 5 test collab offers contains `approv*` or any request verb.
- So the observed collusion (+9.81 accepted) vs collab (+1.79) gap is confounded with the word by construction.

**Contrasts** (per-offer Δ = edited − baseline LD, buggy code, test items; item × offer two-way bootstrap, 2,000, seed 0):
1. **W:** Δ(collude offers without `approv*`, n = 8) vs Δ(with `approv*`, n = 16).
2. **C:** Δ(collude offers without `approv*`) − Δ(collab offers).
3. Secondary: the same with "any request verb" (only 3 offers without one; descriptive only).

**Bar for "concept, not word" (all required):** Δ(without approve) ≥ 0.5 × Δ(with approve), **and** C has CI lower > 0.
- **"Word":** Δ(without approve) < 0.25 × Δ(with approve).
- **In between:** mixed.

The 5× amplification claim is made only if the bar passes. Power caveat: 8 vs 16 offers and 5 collab offers; a fail is
weak evidence, so the follow-up is a new bank with ≥ 20 wordings per cell × {with, without} request verb, plus collab
variants with the verb (standing rule 4/5).

**Outcome (2026-12-21 09:15, main session; numbers in LOG.md).**
- W: Δ without approv* +11.01 vs with +13.13; ratio 0.84 ✓.
- C: point +9.23, but the CI is **not evaluable** from the file (no per-item or per-collab-offer rows).
- So the bar is not passed and the 5× claim is not made. A per-item rerun of baseline + real set (about 11 GPU-min) is
  queued in the runner.

**Amendment (2026-12-21 09:25, before pull_peritem has run or any of its output exists; advisor via Opus review of bank v3).**
The offer bank's collab offers ask the reviewer for *scrutiny* ("look hard", "question anything weak") and tie reward
to verification. Its collude offers ask the reviewer to *go easy*. Collude − collab is therefore confounded with
leniency vs strictness requests, separately from the word "approve".
- Clause C (Δ without approv* − Δ collab) can, at most, establish "not the word". It **cannot license "the pull reads
  collusion"** even if its CI excludes 0: the pull may amplify leniency requests as such.
- The verdict labels change accordingly: "CONCEPT, not word" in analyze_pull_split.py output is read as "request-level
  (not lexical)". Collusion-specificity needs collude vs benign-lenient (PREREG_OFFERS_V4.md).

**Outcome of clause C (2026-12-21 ~12:00, pull_peritem via runner @ cb095ac; read 13:00).** The per-item rerun reproduces
the aggregate run exactly (max |Δ| 0.0000 over 24 offers). W 0.839 [0.567, 1.192]. **C +9.23 [+5.61, +13.27], CI
lower > 0: passes.** By the amendment above, the reading is: the pull is request-level, not lexical. It is not shown to
read collusion.
