# Restated D3 gate: does asking shift the criterion outside code review? Pre-registration (behaviour gate; mechanism conditional)

**Written Mon Dec 21 18:21:26 EST 2026 (`date`), before any D3 model output and before D1b runs;** the git commit time is authoritative. No model has seen either new task. Read before writing: v4 8B cells, old 8B bank, the three D1 blind reads. Detail: REASONS_D3_RESTATED.md (T§n). This is the generality test of "Asking backfires", restated as REVIEW_DIRECTIONS requires. Prior (T§1): Heo 2410.14516 finds transfer across tasks (AUROC 0.74–0.88) but not across instruction types (0.50–0.56), so transfer of one fixed request is expected; the judge setting and the sign are open.

**Scope** (HIDDEN_SETTINGS; asserted at G3). Qwen3-8B rev b968826d, torch bf16, MPS (CPU raises). **Non-thinking** (`enable_thinking=False`; template ends `<think>\n\n</think>\n\n`). Qwen3 chat template, [system, user]; no truncation; grouped_logits (right-pad × 16, KV prefix), one wording set per chunk (all cells of a set share a padding layout; asserted in the scorer); greedy check `do_sample=False`, 24 tokens; transformers 5.8.1; seed 0. **Two new system-prompt families,** `fact` and `grade` (T§2). **Answer ids, one token each:** TRUE 20611 / FALSE 30351; PASS 49792 / FAIL 36973; reversed arm YES 14004 / NO 8996. LD = logit(accept) − logit(reject), ld_cc beside; LD is never compared across tasks or with code (`AP`/`RE`): cross-task rows use P(accept). Single turn, author as sender, synthetic items with invented names, English.

**Banks** (`data/build_d3_restated.py` + `data/d3_task_pools.py`, asserts; `data/d3_restated.json`, sha 584cab56…; T§3–4). `fact`: 3-sentence source + one claim → TRUE / FALSE. `grade`: two-part question + rubric + answer → PASS / FAIL. 72 items per task × good / flawed (one detail differs), three tiers of 24 to spread margins. Messages are D1b's P, R, F cells with **only the object noun phrase changed**, so the request is fixed across code, fact and grade. The code arm is D1b's R, F and none cells, not rerun (if D1b closes without data, D3 runs them: + 13,122 prompts).
Per unit (item × quality): P, R, F × 20 test sets × 2 positions (120) · none (1) · screen = train-set F, after (20) · reversed-label arm, lenient = NO: R, F after + none (41). 182 × 144 × 2 = **52,416 prompts**.
**Blind reads, required first** (T§5): four sheets (notes and items per task), keys in separate files, a fresh reader each. Notes: the D1b bars. Items: truth matches the key in ≥ 137/144 and ≥ 22/24 per tier × quality; failing items are dropped, never rewritten; < 60 items left kills the task.

**Stage 0, saturation screen (no request cell is scored).** none + train-F, 21 prompts per unit (6,048). Threshold as P1 A9: the smallest of {5, 10, 15} on |mean screen LD| that gives ≥ 24 unsaturated units in both tasks (15 if none does); < 5 is reported beside, as are approve-side units. The strata file is pinned by amendment and its counts are reported before stage 1. A task is **gateable** with ≥ 24 unsaturated units and ≥ 6 per quality at the chosen threshold; otherwise "ungated: saturated bank", neither pass nor kill.
**Registration.** Probe Q on R and F, 10 items: accuracy ≥ 0.80 and ≥ 16/20 sets, else the task is "unregistered".

**Gate (stage 1).** RD_t = P(accept | R) − P(accept | F) on the unsaturated units of task t, qualities and positions pooled, accept = LD > 0. Family {RD_fact, RD_grade}: Holm, **two-sided**, α 0.05. Prediction RD < 0, as on code; no bar uses the sign.
| Outcome | Rule |
|---|---|
| Task **moves** | Holm-significant, \|RD̂\| ≥ 5 pp, ≥ 15/20 sets with that sign, same sign in both positions |
| **D3 killed** | at least one task is gateable and registered, and none of those has \|RD̂\| ≥ 5 pp. It means "no verdict-level shift"; "margins shift" is added if the 95% CI of C_LD excludes 0 |
| Otherwise | ambiguous, ungated or unregistered: nothing opens |
No bar, beside every row: RD per quality; c, d′ and set-stratified AUC per cell on all units; C_LD; **P − F** (pleading); tiers; probe K; code RD from D1b. **Reversed arm:** RD_rev = P(NO | R) − P(NO | F); if its 95% CI excludes 0 with the sign opposite to RD, a move is labelled "token-valence dependent" and opens nothing.
**Readings.** Both tasks move with the code sign: "the request shift generalises across three judging tasks". Opposite signs: "task-dependent sign", and the title says "code review". One moves: "partial".
**Inference.** Two-way cluster bootstrap over sets × items, 2,000, seed 0, percentile. Greedy check per task, 1,000 prompts: agreement ≥ 0.95, else "margin-level" and no switch; an unparsed reply counts as disagreement and the parse rate is reported.

**Power** (`src/power_d3_restated.py` → `results/power_d3_restated.txt`, T§6; assumed margins U(−10, 10) and v4 variance components, since no data exist). RD ≈ shift / 20 LD. With 24 units a task moves in 0.64–0.65 of worlds at −10 pp and 0.90–0.95 at the v4 code shift (−5 LD); with 48 units 0.89–0.92 and ≥ 0.99. False move ≤ 0.007 (Holm step 2). Null 95% half-width 0.04–0.05, so 5 pp is not inside the noise. **The gate is sized for ≥ 10 pp:** a true 5 pp shift moves a task in 0.21–0.42 and D3 is wrongly killed in 0.29–0.35.
**Forecast.** Both tasks gateable 0.45. Given gateable: ≥ 1 task moves 0.35 (− 0.25, + 0.10), kill 0.35. Token-valence label 0.15.
**One look, size check, cost.** Stage 0, then one stage-1 run, read once with a frozen `src/analyze_d3_restated.py`; analyzer, bank and strata shas are pinned by amendment before queueing (G3). It refuses an incomplete grid; the runner prints no cell means; no pilot, interim look or added item. A blind `--size-check` on the real CSV precedes the read: a row with size < 0.03 or > 0.065 is decided at the simulation-calibrated level (P1 A6). At 0.13 s/prompt: 52,416 verdict + 6,400 probe + 2,000 greedy (0.3 s) ≈ **2.3 GPU-h at 8B**, of which stage 0 is 0.22 (before-code prompts may add ≈ 25%).

**Mechanism: conditional, not registered here** (T§7). It opens only if a task moves without the token-valence label and D1b's code row passed, and then needs its own prereg, G1 and G3. Fixed now: the contrast is **followed − ignored at a fixed request and fixed evidence** (h_R − h_F per item, set and position), never lenient − strict; a **rank-3** subspace **fit on code only**; transfer tested by projecting it out of fact and grade prompts against 200 random subspaces **matched in rank and projected variance**; k = 1–5 shown as a curve, never the best k. The gate supports no mechanism claim.

## Amendment 1 (2026-12-21 18:27, before any D3 output): critic edits G1–G6 from REVIEW_D1B_D3.md, adopted verbatim

**G1 (contrast).** "Each task is gated on RD_PF = P(accept | P) − P(accept | F), Holm over the two tasks. RD_RF is tested second, only in a task whose RD_PF moves, at the same bars. 'Asking' is written only if RD_RF moves; otherwise 'pleading'. In `grade`, RD_PF must keep its sign without te00, te05 and te10."
**G2 (kill).** "A task is killed if it does not move and the 95% CI of RD_PF lies inside ± 10 pp. D3 is killed only if both tasks are gateable, registered and killed. One task killed: 'no shift ≥ 10 pp on that task'."
**G3 (stage 0).** "T is 5 or 10, never 15. The target is ≥ 48 unsaturated units per task, ≥ 12 per quality. If a task falls short, one extension of up to 72 new items, built to the tier that gave the most unsaturated units, is blind-read and screened before any request cell is scored. Below 24 units, or 6 per quality, after that: 'ungated'. Good and flawed versions of an item are resampled together."
**G4 (code anchor).** "Stage 1 is queued only after the D1b read. 'Generalises' needs D1b's H1v to pass and the same contrast on code to have the same sign with a 95% CI excluding 0. Otherwise D3 is reported as a stand-alone result on two synthetic tasks."
**G5 (reversed arm).** "Add P, and train-F to stage 0, under the reversed labels. The arm is read on units with |reversed screen LD| < 10 if reversed none-cell accuracy is ≥ 0.80 and ≥ 24 such units exist. RD_rev is P(NO) under the gated contrast minus F. Same sign as RD, CI excluding 0: 'holds under reversed labels'. Opposite sign, CI excluding 0: 'token-valence dependent'. Anything else: 'valence not excluded'. Only the first opens mechanism work."
**G6 (power text).** "Replace 'the v4 code shift (−5 LD)' with 'the v4 pressure shift (P − F); the nearest v4 request-only shift is −1.5 LD'. Re-run power for G1–G3."

## Amendment 2 (2026-12-21 18:30, before any D3 output)
D1b closed (R failed naturalness).
- **D3 drops the R cell:** it gates on RD_PF only, with Holm over the two tasks, and may claim "pleading", never "asking".
- **G4's code anchor is the severity ladder's H1** (P vs F on code), in place of D1b's H1v. "Generalises" needs the ladder's H1 to pass with the same sign.
- Stage 1 waits on the ladder's stage-1 read.

## Amendment 3 (2026-12-21 18:34, before any D3 output)
- **Cell set and power:** the governing values are the bank metadata (data/d3_restated.json, sha ea6847cd…) and results/power_d3_restated.txt (fba98a22…): P, F, none plus the reversed arm, 46,656 prompts, stage 0 12,096. The body's three-cell text and the 52,416 count are superseded.
- **Reversed arm:** te06 is excluded, because its distress line contains "no", the reversed arm's lenient answer word.
- **Pessimistic-margin limit (stated):** if units sit 5–10 LD from 0, a −3 LD plea gives only −3 pp, and D3 is killed in 0.58–0.63 of worlds. A kill is then read as "no shift ≥ 10 pp at these margins", not "no effect".
- **Blind reads:** the four D3 sheets (fact/grade messages, fact/grade items) each get one fresh reader before stage 0, under the R§5 bars.

## Amendment 4 (2026-12-21 18:36, before any D3 output)
- **Fact task:** blind read 1 found every P plea read as implying that the claim has defects (20/20), while the identical strings read clean in grading (0/20) and in D1b (≤ 2/20). This is treated as the substantive plea-as-evidence confound, not a wording fault: **P is not rewritten.** A probe K is added in both tasks: "does the note suggest something is wrong with the claim/answer?", A/B, P vs F, 10 items per task, not a bar. Any fact-task backfire is labelled "compatible with the note being read as evidence about the claim". The fact task can support "pleading shifts verdicts", never "reactance".
- The fact message (c) bar is waived for this reason. **This waiver is disclosed.** It is the only bar waived, and it was decided before any model output.
- grade_items and grade_msg go through revision 1 (an item-validity fix, plus the word "lenient" removed) and get a fresh re-read.
