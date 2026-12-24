# Novelty audit: Paper C (does the numerical stack change a judge's prompt effect beyond margins?)

Researcher, 2026-12-23. No model was run.
- **Sources, public only:** PREREG_PAPER_C.md, DESIGN_PAPER_C_T2.md and REVIEW_PAPER_C_T2_CRITIC.md. papers/ and data/paper_c/ were not opened.
- **Method:**
  - Step 0: a grep of our notes.
  - A Haiku sweep of 15 queries in the quantisation, nondeterminism and judge-reliability vocabularies.
  - A Sonnet full-text read of 8 papers.
  - An opus-critic pass that ran 6 searches.
- **Coverage:** "OPEN" means not found in this audit.

## Verdict: NARROWED (worth running)

**Surviving claim:**
> On identical buggy-code items, we test whether NF4 or a bf16 production stack changes a leniency instruction's effect on a judge's verdict log-odds, beyond a within-item margin law fitted against fp32, relative to a token-matched filler.

## Components
| Component | Status | Decisive citation |
|---|---|---|
| Linear margin law m′ = c·m + b | TAKEN | 2608.06564 Eq. 2 (per condition and decision kind); 2611.27155 (slope/intercept, reward models and 3 judges) |
| Quantisation flips judge verdicts | TAKEN | 2611.27155 (judge flips 6.4/8.0/37.6%); a NeurIPS 2026 workshop paper on 8/4-bit judges, neurips.cc/virtual/2026/160519 (abstract only: NF4 flips 23.8–31.3%) |
| Quantisation changes a prompt-pressure effect | TAKEN on multiple choice | 2612.10185 SCALE (same three models; no margin control, no judge) |
| Same, when the model judges work | PARTLY | "Compressed and Compliant?" (NeurIPS 2026 WiML; abstract only, UNVERIFIED) |
| Baseline margin separated from the prompt-induced shift | TAKEN across models | 2606.06306 Eq. 4 |
| Measurement × quantisation frame | TAKEN | 2611.32848 (Δmeas = Δtrue + Δinst) |
| γ: a prompt × stack term left after a within-item margin law | OPEN | none found |
| Plea on a code judge × precision; filler placebo for that interaction; fp32 reference | OPEN | none found |

## Most dangerous paper
**2608.06564.** The reviewer line we expect: "This is Wu's offset with prompt condition as the decision kind, applied to SCALE's finding." Algebraically, γ = b_L − b_N under a shared slope. Our defence is the test, not the estimator: an experimental instruction varied on a fixed item, against a placebo, with an fp32 reference.

## Changes (need an advisor ruling; the prereg is a draft for freeze)
1. Cite 2606.06306 and 2611.32848.
2. State γ = b_L − b_N openly.
3. Add a refit with condition-specific slopes, with γ read at a stated common LD. b_i is fitted on wording variation and then bridges the N→L jump.
4. Report γ_L − γ_F. The current veto tests γ_F alone.
5. Report the raw amplification, its margin-explained part and γ side by side. This answers SCALE directly.
6. Say up front that an ambiguous NF4 row leaves the SCALE question open (NF4 detects only about 0.5–1.0 LD).
7. Title the paper "code review" unless QA runs, and say "bf16 production stack", because layout is bundled with it.

## Other papers read (no threat to the cell)
2609.07901, 2602.06181, 2608.21019, 2611.22186.
