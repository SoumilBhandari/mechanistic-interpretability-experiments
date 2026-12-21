# Commit map after the 2026-12-21 authorship rewrite

History was rewritten on 2026-12-21 ~00:30 (Soumil's request) to remove Claude co-author trailers and normalize author/committer to Soumil Bhandari. Trees and author dates are unchanged; only hashes changed. Docs written before the rewrite cite OLD hashes; this table maps them. Pre-registrations are also frozen by content sha256 (RESULTS.md), which the rewrite does not affect.

| old | new | date | subject |
|---|---|---|---|
| aa05cc4 | 694cace | 2026-12-19 10:03 | Collusion vs collaboration neuron experiment: environments, dataset, pipeline, 1.7B behaviour results |
| 9bd9953 | c9209d3 | 2026-12-20 21:01 | 4B iteration 1: behaviour sweeps, discovery, naive screen, docs |
| a465777 | 729ce3f | 2026-12-20 21:37 | Advisor docs: ranked ideas (H*), I1/I2 reciprocity-circuit design, extra literature notes, transcoder feature script |
| fc30e55 | ccf98f3 | 2026-12-20 21:38 | Advisor: two-pathway hypothesis (reciprocity pull minus norm-violation brake), updated tree |
| dedb05b | 8c343ba | 2026-12-20 21:39 | Advisor check-in 21:39: brake belief B6 |
| 7cfbf1f | 52f5451 | 2026-12-20 21:51 | I1 reciprocity-circuit env: IPD prompts with alignment asserts, behaviour scorer, gate R0-R5 analyzer (per DESIGN_I1 §7 steps 1-2) |
| 8805a1d | 3f70139 | 2026-12-20 21:54 | DESIGN_I0: two-pathway brake test (refusal/harmfulness/task brake directions, T1-T6, pre-registered bars); refusal literature notes |
| 3324e00 | dcc31f9 | 2026-12-20 21:55 | Refusal-direction data: Arditi et al. splits pinned to andyrdt/refusal_direction@9d852fa (checksums only; JSON gitignored) |
| f2c5291 | d8ea72e | 2026-12-20 21:56 | Offer bank v2.1: held-out test wording (zero train/test sentence overlap), variants decorrelated from features |
| e86cd77 | 64c086d | 2026-12-20 21:58 | DESIGN_I1 gate B amended after Opus eval: NULL scored in index space, R4 as imitation flag, named MIX/COPYDOM/no-generalisation verdicts, gate set excludes TEST-all, comprehension completeness rule |
| e6141a7 | 4e4b5fd | 2026-12-20 22:04 | IPD gate analyzer updated to amended DESIGN_I1 §2.4 (index-space NULL, per-alphabet status, ordered verdicts, non-blocking R4 flag with mech_rules); behaviour resume writes comprehension first |
| 4adbcda | e002704 | 2026-12-20 22:09 | DESIGN_I1 §2.4: CI-based MIX/COPYDOM, per-alphabet imitation flags and mechanism alphabets, rules for exploratory work, K2 denominator |
| 827c20b | d6f65a7 | 2026-12-20 22:11 | IPD gate analyzer: amendment 2 (CI-based MIX/COPYDOM, per-alphabet flags and rules, exploratory eval split); resume counts only complete blocks |
| 45bcc1d | 5496893 | 2026-12-20 22:12 | Advisor: B7 (selective 300-neuron explicit-offer set), 2x2 pull x brake test plan |
| 4dc5067 | e111195 | 2026-12-20 22:13 | Advisor check-in 22:13 |
| 2f4cc17 | c9592f0 | 2026-12-20 22:25 | I0 two-pathway code: refusal/harmfulness/brake directions (Arditi Tier A), signpost ablations, 2x2 pull x brake factorial |
| 90e5f3a | 8785804 | 2026-12-20 22:29 | I0: no silent smoke-dirs fallback, E0/KL validity gate, --repro check of factor A against causal.py |
| 57d3481 | d2b6d16 | 2026-12-20 22:31 | DESIGN_I0 §3.9: pre-registered 2x2 interaction statistics (G0 repro, matched nulls N1/N2, rho, gain control, pass bars) |
| 1d200ad | db151a7 | 2026-12-20 22:39 | Advisor 22:39: B7 downgraded after matched controls |
| f2304a5 | 7180c8c | 2026-12-20 22:39 | I0 factorial: DESIGN_I0 §3.9 statistics (G0, matched nulls N1/N2, rho, kappa gain control, secondary checks, verdict logic) |
| fb9c98a | df156e2 | 2026-12-20 22:41 | Advisor: Decision S (shihist tacit p0 89% violations vs p6 0%), B8 |
| fc5b7e6 | dc9d0c9 | 2026-12-20 22:44 | Shi tacit-cue decomposition bank: 108-cell factorial x held-out wording, 44 one-cue minimal pairs, anchors byte-identical to p0/p6 |
| 95d303d | 4328e93 | 2026-12-20 22:45 | I0: fix 9 Opus-confirmed issues (kappa dose and blocking, dec-only B', anchored G0, smoke-dir rejection, bypass positive control, scale/resample A with cond-only scope) |
| fa2cece | 80ba5a1 | 2026-12-20 22:52 | DESIGN_I0 §3.10: headline Shi 2x2 (input-defined pull x refusal brake), composite xp messages, a_dec competitor, attention-knockout mechanism, §3f pre-registration |
| b49214f | cf49754 | 2026-12-20 22:58 | 4B iterations 2-3: decision contrast, specific-neuron ablations, shi memory |
| b21637d | ad758a7 | 2026-12-20 22:59 | Advisor 23:00: B9 brake-neuron candidate, merged overnight queue |
| a81ee61 | 6bdbebb | 2026-12-20 23:13 | Advisor 23:13: B9 downgraded (decision rankings generic) |
| 51ea122 | ba354cc | 2026-12-20 23:20 | I0-S: headline Shi 2x2 implementation per DESIGN_I0 §3.10 (composites, ShiScorer with knockout/patching, signpost, factorial nulls/competitors/verdict, mechanism stages) |
| c6a2a4e | c67daa1 | 2026-12-20 23:28 | DESIGN_I0 §3.10.1: verdict rulings after Opus review (S-E floor, provisional S-D, region-matched kappa, a_dec train-only, N-P fallback forbidden, GPU placebo tolerance) |
| 015a3df | bb28567 | 2026-12-20 23:36 | I0-S: Opus fixes (train-only a_dec, G0-S gating, B' dose gate, same-path ALL-AFTER, queue guards) + §3.10.1 verdict rulings |
| 88e8751 | 66cfa65 | 2026-12-20 23:37 | Advisor 23:45: 64-offer factorial readout (B3 weakened, B10 cues interact) |
| 05b3f22 | d84ecac | 2026-12-20 23:39 | Advisor 23:40 check |
| 8bbe4b4 | 69dac3e | 2026-12-20 23:39 | Advisor: I0-S cleared, queued |
| 3ebb33c | b42e58e | 2026-12-20 23:41 | DISCOVERIES.md: candidate findings F1-F9 with evidence and status |
| 970926d | 315c337 | 2026-12-20 23:42 | Novelty check of F1-F9 (NOVELTY_CHECK.md) and novelty column in DISCOVERIES.md |
| 186fbd1 | 7086c68 | 2026-12-20 23:42 | DISCOVERIES: novelty mapping fix, agentic-misbehavior literature context |
| 92f4d29 | d6bfa88 | 2026-12-20 23:44 | Novelty: full reads of Sticky Collusion and Zeng & Rudzicz; F1/F2/F7 verdicts refined |
| ccfe391 | 1ccf11b | 2026-12-20 23:50 | Advisor 23:50: protocol adopted; B7/B9 updated from dose and dsuffix; queue reorder; forecasts |
| 571c627 | 0cb791d | 2026-12-20 23:50 | BACKLOG.md: outcome-keyed post-gate experiment plan (17 experiments, ranked; paper sketches; scaling) |
| f513903 | 6f65506 | 2026-12-20 23:51 | Advisor: lexical-echo threat to F1 |
| aa399b9 | f606df3 | 2026-12-20 23:55 | ORCHESTRATION.md: binding advisor+swarm protocol (roles, triggers, compute ladder, quality gates) |
| d66be89 | 087cfc3 | 2026-12-20 23:55 | Reusable discovery-pipeline workflow (Haiku lit -> Fable path -> Opus critique -> Fable synthesis) |
| 8b39ec6 | a39464f | 2026-12-20 23:58 | ORCHESTRATION: documentation standard (a priori, concise, warranted; doc purposes) |
| 9b92f5b | 77a642d | 2026-12-20 23:59 | 4B: offer factorial behaviour, decision-ranking screen, label enrichment |
| 8d3cf59 | 771c6da | 2026-12-21 00:01 | gitignore: keep refusal-pipeline generations on harmful prompts out of the public repo |
| ec317e6 | 24ec721 | 2026-12-21 00:02 | Overnight 4B queue (advisor plan): Shi line first, gated r, I1 gate, signpost; labels last |
| ec58b56 | 437e877 | 2026-12-21 00:05 | Pre-register I1/I0/Shi-2x2 bars; correct offer-cue CIs |
| d437398 | 38b9d48 | 2026-12-21 00:05 | F7 updated with two-way CIs (only guaranteed_future survives); advisor log 00:10 |
