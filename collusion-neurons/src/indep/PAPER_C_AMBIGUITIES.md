# Paper C reimplementation: readings of ambiguous points

Source: PREREG_PAPER_C.md (sha256 8d0f5806..., includes rulings 7-9, added 09:42 while this was being written;
the first draft was built on 77d783af...) and data/paper_c/README.md (8c511f0f...) only.
Tags match `[A<n>]` in paper_c_reimpl.py (untagged items are listed here too).
"Matters" marks readings most likely to change a number or label at G3.

| id | point | reading taken | alternative | matters |
|---|---|---|---|---|
| A1 | Item vs "task" | README `item` = the jackknife "task"; one delete-one unit per item | several items per source task, clustered | if ids repeat tasks |
| A2 | "monotone piecewise-linear law, knots at the item's quartiles" | LD_arm = f(LD_R) + gamma*1[L], f continuous, slopes >= 0 in 4 segments, end segments extended linearly, knots at the 25/50/75% points (numpy linear quantile) over the item's N+L rows, recomputed in each delete-one refit | monotonicity on the difference; knots fixed from the full data; other quantile rule; isotonic steps | yes (monotone gamma) |
| A3 | Two-way jackknife | V = V_items + V_wordings, each (n-1)/n * sum of squared deviations from the leave-one-out mean; no subtraction of an interaction term | Cameron-Gelbach-Miller V_I + V_W - V_cell | yes (CI, p) |
| A4 | Pooled variance and df | var = (V_code + V_qa)/4; df = min over tasks of (min(items, wordings) - 1) | Welch-Satterthwaite; total items | small |
| A5 | "Holm p < 0.05 and abs(gamma) >= SESOI under both fits; same sign" | Holm (m = 2 arms) computed separately for each fit and required in both; the sign of the pooled gamma must be equal across fits and in every task under both fits. Reported p and p_holm are the linear fit's | p from the linear fit only | yes (borderline) |
| A6 | Pooled SESOI after per-domain freeze | max(0.10, 0.10*abs(0.5 D_R,code + 0.5 D_R,qa)); per-task conditions use each task's own SESOI | mean of the two SESOIs; one SESOI for tasks too | when D_R differ and exceed 1 |
| A7 | Which data the label gates use | the confirm block (R cells, confirm meta). Design-block gates are stored and printed, and drive only the QA drop | design gates also make the label "uninformative" | yes if they disagree |
| A8 | Neutral AUC and D_R bound | AUC of good over bad on item means under N, on wordings 1-6 for both qualities in design and 1-48 in confirm; "95% lower bound" = lower end of the two-sided 95% two-way jackknife t interval of D_R | all bad wordings; one-sided bound | near 0.70 / 0.5 |
| A9 | "QA failing on the design block in two models" | any design gate of qa false in >= 2 models of frozen.json. QA is then excluded from confirm, pooled = code, scope "code review" | gates decided outside the analyzer | if it happens |
| A10 | Placebo gamma_F | same estimand on the N and F rows, R vs arm, confirm items; linear fit only | both fits; F in R only | yes (veto) |
| A11 | "rerun pair's gamma" | two vetoes: the same N/L estimand between R and R_rerun, and between arm and arm_rerun, on the rerun bad items; linear fit only; either fires the veto for that arm. Veto threshold at pooled level uses pooled SESOI | R_rerun vs arm_rerun; arm pair only; both fits | yes (veto) |
| A12 | Mechanical copy (b) | a_i, c_i by OLS of LD_arm on LD_R over the N rows, no noise added; planted value max(0.30, 3*SESOI of the scope) on L rows; "beyond" judged on the size, sign and p conditions with p doubled (worst Holm), without vetoes or gates | fit on N+L; copy with residual noise | small |
| A13 | Control (d) (size) | simulation-only; not computed by the analyzer (the test file checks the linear-fit size once) | n/a | no |
| A14 | "a failure withdraws beyond margins for the model" | within a scope (pooled, code or qa), a failure in either arm withdraws "beyond" for both arms. A QA control failure does not change code's labels (keeps the per-domain freeze); it can withdraw pooled only if the pooled or QA-arm controls fail in the pooled scope's own computation (pooled injection, copy, kink) | any failure anywhere withdraws all scopes | if a control fails |
| A15 | Controls (a), (c) thresholds | (a) checked under both fits, both delta; (c) smaller abs(gamma) of the two fits <= 0.05, on the item-mean (50/50) gamma of the kink arm | per item | small |
| A16 | S3 "only if bf16 reads beyond margins" after ruling 7 | a model is flagged if any label of record (code or qa) for bf16 is "beyond margins" | pooled label; code only | no label effect |
| A17 | "margins suffice" in each task | abs(gamma_task) < SESOI_task under both fits; CI strictly inside (-SESOI, SESOI); controls not required | primary fit only for task gammas | borderline |
| A24 | Ruling 7: what "descriptive" means in the output | the pooled row is still computed with the same label rule, carries status "descriptive"; sentence scope is taken from code/qa labels only and never says "judge" unqualified; `replicated` is still listed for pooled but is descriptive | drop the pooled label entirely | layout only |
| A18 | "Replicated" | all three models present with the same decisive label, per scope and arm; signs not required to agree | pooled only; same sign | no |
| A19 | "Outcome table" | the prereg has no table of that name (only simulated label rates); the output is one row per model x arm x scope, plus replicated and sentence scope | another layout | layout only |
| A20 | ld_cc | read and ignored: no registered estimand uses it | report as sensitivity | no |
| A21 | Per-task labels | Holm over the 2 arms within the task; task vetoes, gates, controls and SESOI | Holm over all tasks | borderline |
| A22 | Pooled label when QA not yet frozen or absent | no pooled entry (code-only gives only `code`) | pooled = code | layout only |
| A23 | Grid and ids | design uses R/bf16/nf4 only; confirm requires all six cells, full 288 rows per item; a rerun subset other than 40 or confirm ids overlapping design ids is a warning, not an error. Bad and good items may share ids | hard error | no label effect |

Not in the analyzer (outside its inputs): cost caps, literature gate, the 0.02 LD / 0.002 reimplementation
agreement check, design-block id selection, prompt and model hashes (only `manifest_ok`).
