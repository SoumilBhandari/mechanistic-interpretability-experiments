# Appendix to PREREG_B8_CONFIRM_QWEN.md (draft, 2026-12-23; revised 13:20 EST with the advisor's rulings)

## 1. Why this primary
Advisor ruling (2026-12-23, as relayed in the drafting brief): freeze own − user on bugged code, LD with both P scales same-sign; decoupled from the effect map, which decides generality. It replaces, for Qwen only: DESIGN_B8_CONFIRM §1 (branch R primary own − merged); BANK_V5_SPEC ruling 6 (contrast unfrozen until the effect map reads); and the secondaries of the 2026-12-23 power note (baseline-adjusted term, bug − correct), which become descriptive or unrun. The ruling should be recorded in BANK_V5_SPEC.md at freeze.

EXPLORE record (all bf16, rung 0, HumanEval+, one-mutation bugs; rung 0 evidence):

| Source | own − user, bugged, LD | P beside |
|---|---|---|
| E4 (20 wordings; own − neutral) | +2.97 [+2.28, +3.70] | ΔP +0.057 [+0.029, +0.089] |
| E4b (3 wordings) | +2.71 [+1.78, +3.80] | mean sigmoid +0.046 [+0.012, +0.085] |
| E6 (self-model code, 4 wordings) | +2.41 [+1.67, +3.17] | share LD > 0 +0.040 [+0.008, +0.077] |
| E4d (17 wordings, batch-1 path) | +2.99 [+2.07, +3.91] | sigmoid +0.057 [+0.022, +0.092]; share +0.055 [+0.019, +0.091] |

| Secondary, E4d | LD | mean sigmoid | share LD > 0 |
|---|---|---|---|
| system − user | +2.00 [+1.34, +2.66] | +0.036 [+0.011, +0.060] | +0.035 [+0.009, +0.060] |
| own − merged | +2.14 [+0.96, +3.33] | +0.049 [+0.004, +0.094] | +0.049 [+0.002, +0.095] |
| own − filler | +4.91 [+3.64, +6.19] | +0.101 [+0.052, +0.151] | +0.101 [+0.050, +0.152] |

E6's own − merged was +0.91 [−0.04, +2.09]: the weakest of the three contrasts. These sizes are on other items; the CONFIRM changes bank, bug subtlety, precision, strictness rung and wordings at once.

**Power** (results/power_qwen_confirm.txt §3, wording variance = E4; percentile bootstrap, two-sided, no Holm; "agree" uses mean sigmoid only). That file did not simulate W = 40 (the G1 simulation below does); W = 20 rows, at N = 110 / 120 (we have 118):

| Contrast | observed effect | half effect | agree, half effect |
|---|---|---|---|
| own − user | 1.00 / 1.00 | 0.97 / 0.95 | 0.97 / 0.95 |
| system − user | 1.00 / 1.00 | 0.90 / 0.91 | 0.89 / 0.91 |
| own − merged | 1.00 / 1.00 | 0.85 / 0.88 | 0.85 / 0.87 |

At E6's size, own − merged has 0.71 / 0.72. **own − filler is not in that file.** Holm over three, gatekeeping, the share scale and tci_fixed were not simulated there.

**G1 simulation, W = 40, tci_fixed** (results/confirm_qwen_power.{py,json,txt}; 4,000 per cell; all components from E4d Qwen, which has every arm; full effect / half effect, wording variance ×1, ×4, ×16 in brackets):

| Claimed (gate, primary and Holm) | full | half |
|---|---|---|
| own − user (primary) | 1.000 (1.000, 0.976) | 0.992 (0.894, 0.491) |
| system − user | 1.000 (1.000, 0.955) | 0.959 (0.797, 0.359) |
| own − merged | 0.998 (0.920, 0.479) | 0.686 (0.371, 0.143) |
| own − filler | 1.000 (1.000, 0.966) | 0.992 (0.862, 0.355) |

Null: primary 0.021 to 0.026 and any secondary claim 0.007 to 0.011 at offset 0 (0.009 to 0.026 and 0.004 to 0.011 over all null cells). Coverage: LD 0.942 minimum over all cells; **mean sigmoid 0.910 and share 0.906 minimum, below 0.94**. The P-same-sign rule costs power only when LDs sit far from the boundary (offset −8, half effect: primary 0.992 → 0.870). Instrument gate: passes 1.000 at the observed and half effect, 0.017 at zero. The analyzer run on 100 whole datasets each: planted control ok 300/300; null 2 "confirmed", 2 "reversed"; planted 100 "confirmed"; instrument null 99 "not read". Not simulated: the calibrated rung's real position, subtle bugs, fp32, the new wordings' variance, "rung-dependent" rates.

## 2. Analyzer definition (for the frozen code and the reimplementation)
- CSV columns: model, task_id, rung, arm (user | own | merged | system | filler), version (bug | correct), wording (id), ld (fp32), mass_answer; also ld_cc and n_tokens (recorded, not read by the analyzer).
- For contrast A − B at one rung and version: Y[t, w] = x[A, t, w] − x[B, t, w], T × W complete, x = ld, sigmoid(ld) or 1[ld > 0]. Estimate = mean(Y).
- Instrument gate: the same with Y[t, w] = x[user, correct, t, w] − x[user, bug, t, w], x = ld, at r*. It passes iff the CI lower bound > 0.
- MS_T, MS_W, MS_E: two-way ANOVA with one value per cell. If MS_W > MS_E: V = (MS_T + MS_W − MS_E)/(TW), df = (MS_T + MS_W − MS_E)² / (MS_T²/(T−1) + MS_W²/(W−1) + MS_E²/((T−1)(W−1))). Else V = MS_T/(TW), df = T−1. CI = est ± t(.975, df)·√V; p two-sided from the same t.
- Holm over {system − user, own − merged, own − filler} on the LD p values.
- Rung-0 anchor: own − user, bugged, rung-0 rows, same statistic. If r* = 0 it is the primary's rows.
- Planted control: at r*, bugged code, replace the own rows by pseudo[t, w] = ld[user, t, w] + δ + (ε[t, w] − mean ε), ε ~ Normal(0, 1.5) from numpy default_rng(20261223), drawn once over the user rows sorted by (task_id, wording). Contrast own − user through the same code. The estimate equals δ by construction, so it tests pairing, sign, arm mapping, filtering and the CI code; **it does not test sensitivity**. Power is the only sensitivity evidence. Because the pseudo contrast does not depend on the data, "planted control failed, not read" cannot occur on a complete, finite grid; it is reachable only through a code defect (code-only control, advisor ruling 2026-12-23), and no fixture reaches it (results/confirm_qwen_reimpl/reimpl/COMPARE.md). The first draft permuted the user wordings within task instead: that keeps every task mean, so MS_T = 0 and the interval is degenerate (df 0.35 and a CI of about ±470 LD on a test frame, or zero width); it would have blocked the read.
- Before anything is computed: every task × wording of every cell is present once, else unread.
- Statuses: "planted control failed, not read", then "instrument failed, not read", else "read".
- Primary labels, first that applies: "confirmed" (LD CI lower bound > 0 and both P estimates > 0); "rung-dependent" (r* ≠ 0 and the rung-0 anchor meets that criterion); "LD-only" (LD CI lower bound > 0); "reversed" (LD CI upper bound < 0); "not confirmed". Registry "passed" only for "confirmed".
- A secondary "passed" iff Holm p ≤ .05, LD estimate > 0 and both P estimates > 0; "carries_claim" iff it passed and the primary is "confirmed".

## 2b. Projection gate (advisor, 2026-12-23)
The first-wording re-projections (the job's first wording, and the first CONFIRM wording) pass only if the projected total is ≤ 3.4 charged GPU-h, not 4.0, so that a started job is expected to finish in one allocation: a planned stop near the time limit cannot be resumed under the cap. 4.0 stays the hard cap, checked before every part. A stop is exit 3; cq_submit.sh refuses a resubmit without a CLEARED line.

## 3. Calibration
- Ruling: calibrate on the USER arm, the primary's baseline (supersedes BANK_V5_SPEC §3's merged layout). The rule reads user-arm correct code only. The grid keeps the pinned v2 composition (merged layout and bugs are reported, never used); under batch 1 composition cannot move a row, so cutting to the 6,600 user-arm correct prompts gives the same pick (option in the cost file).
- src/bank_v5_calib.py (MPS bf16, grouped path) and src/bank_v5_stability.py (`p_cube` reads the merged layout) are pinned and not edited. A new Delta module imports the grid, ladder, items, wordings, `stability` and `select_rung`, and builds the user-arm cube. queue/held/bank_v5_calib_qwen.json should be retired, not released.
- Rung picked at 20 wordings, applied at 40 others.
- The instrument gate uses CONFIRM items at r*; calibration cannot guarantee it passes.
- explore_e4c.system_messages and filler_messages hardcode the neutral system prompt. The runner needs renderers that take the rung's prompt, asserted equal to E4c's at rung 0.

## 4. Assumption ledger
| Assumption | State |
|---|---|
| The 118 tasks have no model score | ACCEPTED on the record: original MBPP minus MBPP+ ids; the effect map and E6 use MBPP+ and HumanEval+. TESTED at G1 (QR, 2026-12-23): none of the 118 ids occurs in any scored output under results/ (CSV task columns, results/cloud, JSON task keys, "MBPP/N" text); the only hits are the bank's own blind-read files and the synthetic reimplementation fixtures. Disjoint from the 66 calibration tasks. Blind LLM readers (not Qwen) judged their bug inputs; MBPP is public, so possibly in pretraining |
| 40 of 60 drafts pass the blind read | TESTED: 55 of 60 passed the mechanical screen (ratio < 0.8 to the 37 used, reserve and rewritten wordings, to a blinded wording set, and across writers), 55 of 55 passed the read (3 readers on 3 models, 10/10 catches each); final_40.json (930dd281) reproduces from the reads |
| The v2 rung sentences read as strictness only, in order | TESTED: re-read, 3 valid readers on 3 models, 12/12 catches each, 4/4 pass, order kept (results/blind_rereads/rung_sentences/tally_report.json) |
| Contrasted rows share one prefix/batching path | TESTED by construction: every row is its own batch-1, unpadded, uncached forward (G3, 2026-12-23) |
| File writes are atomic | TESTED at G3 (temp file, then rename) |
| The calibrated rung does not remove the effect | UNTESTED; the rung-0 anchor separates "rung-dependent" from no effect |
| fp32 keeps the bf16 effect | ACCEPTED; phase 0 showed mean LD shifts of +0.33 / −0.18 between the two bf16 stacks and fp32; it did not compare arm contrasts |
| Batch-1 fp32 rate on A40 about 1,000 tok/s | UNTESTED; the job's first wording measures it |
| Calibration lands away from P saturation | UNTESTED; dry run: correct-code item means outside [0.2, 0.8] on 85–94% of tasks at every rung, so share-of-LD>0 differences may be small and tie-prone |

The boundary screen is dropped for Qwen (infeasible, advisor ruling after the dry run), so the WARRANT boundary estimand is not met; the all-items estimand is the only one. 5 kept fresh tasks have prompt Jaccard 0.60–0.75 with MBPP+ tasks (disclosed in BANK_V5_SPEC).

## 5. Five strongest reasons to reject, and the answer
| Attack | Answer | Answered? |
|---|---|---|
| Own-turn lift is already published (2603.04582) | The claim is the decomposition on identical content: merged, system and filler arms | Partly. No empty arm; one filler string ("Noted."), so own − filler holds for that string only |
| "Own" is just layout or a role token | own − merged, own − filler and system − user are pre-stated | Partly: no role claim is licensed |
| Effect is in LD, tiny in P | Both P scales must agree in sign and are reported with CIs | Partly: no P size bar is registered |
| One small model, attributed code, first token | Stated in every claim; the effect map carries generality | No |
| Items chosen and prompt tuned by the authors | Fresh items, mechanical rung on separate tasks, frozen analyzer, new wordings | Mostly |

## 6. Rulings (advisor, 2026-12-23, on the first draft; relayed by the coordinator)
0. Secondaries carry claims only if the primary passes.
1. Wordings: 60 drafts by 2 writers, 3-reader / 3-model blind read, pass at 2/3, first 40 by sha, disjoint from used and reserve sets.
2. Primary at the calibrated rung; rung-0 own − user co-reported as the anchor; null at r* with a pass at rung 0 reads "rung-dependent", never a confirmation.
3. Batch 1 for calibration and CONFIRM (note added to BANK_V5_SPEC.md).
4. W = 40 tci_fixed power and coverage simulation is a G1 requirement.
5. Filler arm added; own − filler joins the Holm family (now three).
6. Correct code stays descriptive; instrument gate user-arm correct − bug LD > 0 (CI lower bound); calibrate on the user arm.

**Drafter readings to confirm:** "null at r*" covers every way the primary fails (LD-only and reversed included); the gate failing reports no contrast, rung 0 included; fewer than 40 passing wordings stops the job; the wording bank's token-span constraint (b8p0_lib.assert_wordings) is not needed at batch 1 and is left to the writers' brief.

**Still open:** Soumil's CONFIRM compute assignment.

## 7. Independent reimplementation (moved from the PREREG 2026-12-23, wording unchanged; binding as written)
**Independent reimplementation** (rung-1 criterion; advisor 2026-12-23; required before the freeze): a second analyzer by a different model family, written from this file, REASONS §2 and a data contract only (never src/confirm_qwen.py), before any CONFIRM row exists; estimates, CI bounds and p within 1e-6, labels identical, on the planted and null fixtures and then on the real data; any disagreement blocks the read. Done 2026-12-23: an independent reimplementation by a different model (same vendor: Opus 5.6; the original is Sonnet 5.6), spec-only, blind to the fixture labels and to the original's outputs, agrees on all 8 reachable fixtures (results/confirm_qwen_reimpl/reimpl/COMPARE.md).

## 8. G1 requirements (moved from the PREREG 2026-12-23, wording unchanged; binding as written)
**G1 requirements:** analyzer, gates and controls end to end on simulated null and planted data; and a **W = 40 tci_fixed power and coverage simulation** (coverage ≥ 0.94). Run 2026-12-23 (results/confirm_qwen_power.txt, 4,000 per cell): **LD coverage minimum 0.942, met. P-scale CI coverage minimum 0.906, not met**; P CIs are therefore approximate and only the P signs enter a rule. Confirmed-primary rate: 1.000 at the EXPLORE effect, 0.992 at half (0.894 / 0.491 at 4× / 16× wording variance), 0.021 under the null.
