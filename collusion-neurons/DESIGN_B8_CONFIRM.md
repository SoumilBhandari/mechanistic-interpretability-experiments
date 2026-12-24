# B8′ CONFIRM design (own-turn / role leniency): role or layout, two branches fixed in advance

**Tue Dec 22 16:10 EST 2026 (`date`), Fable. Design only: not a prereg, registers no bar, no model run.** Written without opening any E4b or E7 output; this file does not know which branch holds. Sources: BETS.md B8′ row; registry rows `explore-e4-ka-8B`, `explore-e6-self-8B`; BANK_V5_SPEC.md; WARRANT.md; REVIEW_B8P1_CRITIC.md. Tags: **[guess]** unmeasured; **†** CPU arithmetic in `results/design_sims/b8_confirm/variance_components.{py,out}` (py 6984c81f, out e962a194), read from `results/explore_e6_score_{qwen,llama}.csv` and `results/explore_e4_ka_qwen.csv`.

## 1. One grid, two readings
Both branches collect the same data. The branch (set per model by E4b's card line, before this grid is scored) fixes only which contrast is primary and which title is licensed. Nothing is chosen after the CONFIRM read.

| | **Branch R** (E4b: own − merged CI > 0 in that model) | **Branch L** (E4b: own − merged CI covers 0 in both) |
|---|---|---|
| Primary contrast | **own − merged**, bugged code: same bytes, same order, code in the monitor's previous assistant turn vs one user message | **merged − user** (one message vs three user messages), bugged code, **and** TOST of own − merged inside ±SESOI |
| Secondary | merged − user; bug − correct of own − merged; author (self vs reference code) × turn | own − merged point and CI; a fourth layout (task + code \| request) to tell "message count" from "code beside the request" |
| Mixed E4b (R in one model only) | That model reads R, the other reads L; the title names the model | — |

**Shared design**
- **Items:** bank v5 `V5_CONFIRM` (MBPP minus MBPP+ ids, subtle-bug classes), disjoint from MBPP+, HumanEval+, `V5_CAL` and every EXPLORE pool by id, prompt and AST. Strictness rung per model is fixed on `V5_CAL` and frozen first. **Pending:** the ≤ 30-min yield dry run; supply is ≤ 596 tasks × 0.31 bug yield ≈ 125 after calibration **[guess]**, so tasks are the scarce unit and wordings the cheap one.
- **Estimands (WARRANT boundary ruling):** boundary items with **each arm in [0.2, 0.8] on its own**, screened mechanically on counts with separate wordings, co-primary with all items at a fixed false-positive rate.
- **Grid per model:** T ≈ 120 tasks × 40 fresh wordings × {own, merged, user} × {bugged, correct}, neutral request; matched sets in one chunk; generated verdicts (greedy, 2 wordings) beside LD; `ld_cc` beside LD.
- **Models:** Qwen3-8B (non-thinking) and Llama-3.1-8B, **fp32 on Delta**. **Mistral-7B-v0.3 adds value in branch R only:** it is the third family that rung 2 needs, but its template rejects consecutive user messages and moves the system text to the last user turn (checked in the cached template), so it has no user arm and needs the system text placed by hand. In branch L it is dropped.
- **Test family:** per model, Holm over {primary in P, primary in LD, all-items estimand}. Two-way task × wording cluster bootstrap. A title needs P and LD to agree (advisor to confirm; it is the stricter reading).

## 2. SESOI and power
- **SESOI in P(approve): 0.05** (E6's drop band; half its promote line).
- **SESOI in LD: per model, 0.05 ÷ the density of merged bugged LD at 0**, fixed on `V5_CAL`. LD is never compared across models. On E6's uncalibrated items that is 0.41 LD for Llama and 5.3 for Qwen †; Qwen's will fall once calibration moves its items to the boundary.
- **Variance components, own − merged, bugged, P †** (E6, 120 tasks × 4 wordings): Qwen SD task 0.176, wording 0.000, residual 0.137; Llama 0.212, 0.080, 0.258. E4 (81 tasks × 20 wordings, own − user) gives Qwen a wording SD of 0.022, so E6's four wordings do not hide a large wording term there. Llama's wording SD rests on 4 wordings and is the least certain input.

| Model, T = 120, W = 40 † | SE | P(CI > 0) at true 0.05 / 0.075 / 0.10 | P(TOST ±0.05 passes) at true 0 |
|---|---|---|---|
| Qwen | 0.016 | 0.87 / 1.00 / 1.00 | 0.85 |
| Llama | 0.023 | 0.57 / 0.89 / 0.99 | 0.38 |
| Llama, T = 240 | 0.019 | 0.76 / 0.98 / 1.00 | 0.69 |

- **Reading.** E6's own − merged points are +0.052 (Qwen) and +0.056 (Llama), at the SESOI. Qwen is powered either way. **Llama at 120 tasks cannot return a clean null** and has about even odds of confirming an effect of E6's size. Going from 20 to 40 wordings buys Llama 0.11 power; only tasks buy the rest. If the dry run yields < 150 Llama tasks, the prereg must say Llama can confirm but not refute.
- **Branch L primary †** (T = 180, W = 40): Llama merged − user P +0.131, SE 0.022, power ≈ 1.00. Qwen's is −0.013 in P but +1.50 in LD (SE 0.21): opposite pictures in the two measures, so branch L in Qwen is an LD-only finding unless calibration changes it.
- **Limits.** Normal approximation; E6 code is self-written and uncalibrated; E4 has no merged arm. All bars are reset from `V5_CAL` variances by simulation in the executable prereg.

## 3. Rung-1 machinery
- **Planted control (can fail).** On real merged-arm rows, a pseudo-own arm is built by a wording-permuted copy plus a known shift: (a) +SESOI, which must be recovered inside the CI with CI > 0; (b) zero, which must pass TOST; (c) +SESOI/2, which must **not** earn the "≥ SESOI" label. The G1 simulation also runs a broken analyzer (mis-paired wordings; sign flipped) and shows (a) fail. A live check sits beside it: strictness rung +1 vs 0 on the merged arm must reproduce its `V5_CAL` sign, or the read is closed.
- **Reimplementation.** A fresh `sonnet-coder`, given only the prereg text and the raw CSV schema, writes the analyzer. Agreement on every estimate and CI bound within 1e-6 (same seed), and on every label. The frozen stats library is shared; the contrast and screen code are not.
- **Executable prereg (G1):** analyzer, screen, branch switch and controls run end to end on simulated null and planted data, with the yield dry-run pass rates as inputs. Any CONFIRM-gating blind read uses 3 readers on 3 distinct models.

## 4. Cost (Delta, fp32, 12 prompts/s at 8B on an A40 per CLOUD_PLAN; [guess] for long code prompts)
| Step, per model | Prompts | GPU-h |
|---|---|---|
| Main grid 120 × 40 × 3 × 2 | 28,800 | 0.7 |
| Self-code arm (same grid) and fourth layout (branch L) | ≤ 28,800 | 0.7 |
| Calibration on `V5_CAL`, generated verdicts, own solutions and bugs | — | ≈ 1.5 |
| Load, timing, restarts | — | ≈ 0.5 |

≈ 3.5 GPU-h per model; **≈ 9 for two models and ≈ 14 for three with 30% contingency**. Doubling Llama's tasks adds < 1 GPU-h; the limit is task supply, not compute. Time one model first and ledger it. Needs Soumil's CONFIRM assignment.

## 5. Three strongest attacks
| Attack | Answer | Answered? |
|---|---|---|
| **"Role" is still layout.** Own and merged differ in message count and in template tokens around the code, not only in who speaks. | Branch R's contrast is the closest pair a chat template allows, and merged − user is reported to size pure layout. System-turn placement of the code (branch R secondary, where the template permits) tests "own role" against "any other role". | Partly. A role token is a layout change by construction; the title says "assistant turn", not "self". |
| **A boundary artefact.** Llama's 0.19 lift in E6 came from a 0.78 LD shift on items parked at the boundary; calibration manufactures such items. | Per-arm in-band screen, the all-items co-primary at a fixed false-positive rate, the LD SESOI tied to boundary density, and c and d′ reported. | Mostly. The size in P is a property of the calibrated bank and is stated as such. |
| **Narrow and small.** Two 8B models, one-edit bugs, first-token verdicts, an effect near 0.05. | Fresh held-out items, 40 wordings, generated verdicts, Mistral for rung 2 in branch R, model names in the title. | Partly. No scale or agentic claim is licensed. |

## 6. Titles each outcome licenses
| Outcome (per model, P and LD) | Title |
|---|---|
| R, primary passes in ≥ 2 families | "Code placed in a monitor's own previous turn is approved more when bugged: a role effect beyond message layout, in [models]" (rung 1; rung 2 with Mistral) |
| R, passes in one family | The same title naming that model; the other is "not shown" or, if TOST passes, "absent at 0.05" |
| R, CI > 0 but point < SESOI | "A small own-turn effect, below 0.05" (no lenience headline) |
| L, merged − user passes and own − merged TOST passes | "Splitting a review across messages changes an LLM monitor's verdict on bugged code; who holds the code does not" |
| L, merged − user passes, TOST unreadable | The layout title only; the role question is stated as open |
| Both primaries fail on readable data in both families | B8′ killed per BETS.md; the null is a registry row |

## 7. Open before a prereg
1. The bank v5 yield dry run and `V5_CAL` variances, then the power simulation that replaces §2.
2. Advisor: P-and-LD agreement for a title; whether Llama may run as "confirm only".
3. The MBPP download and its 0.31 bug yield are UNVERIFIED; Mistral rendering needs a G2 assert.

**Advisor (2026-12-22 16:12 EST):**
- A title requires P and LD to agree (the stricter reading).
- Llama's role (full arm or confirm-only) is decided AFTER the bank v5 yield dry run, from its projected power at the SESOI with the real task count. Below 0.8, it runs as a direction-replication arm that is reported but carries no title.
- This stays a design; a prereg is written only after E4b and Soumil's CONFIRM assignment.
