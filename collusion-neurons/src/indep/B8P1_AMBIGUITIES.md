# B8'-1 reimplementation: readings chosen where the prereg is silent

Source: PREREG_B8P1_GATE.md and DESIGN_B8P1_MECHANISM.md section 2 only.
"Can flip" = a different reading could change a label.

| # | Point | Reading implemented | Alternative | Can flip |
|---|---|---|---|---|
| A1 | D_XY | Euclidean norm between the message-token MEAN states of the two roles | Mean of per-token distances (design section 1 wording "averaged over message tokens" allows it; needs per-token states, so another input format); cosine distance | Yes |
| A2 | "Smallest of the three" | Strictly smallest; a tie counts for no role | Ties count (<=) | Only on exact ties |
| A3 | Zero denominators | NaN or inf, never smallest | Raise | No in practice |
| A4 | "Beyond ceil(L/3)" | 1-based block number > ceil(L/3): blocks 13..36 and 12..32. Array index 0 = after block 1; no embedding state | ">=" (includes block ceil(L/3)); hidden_states indexing with embedding | Yes |
| A5 | Repeat-render control | Per block: max over texts of the gap <= 0.001 x median over texts of D_AU at that block; on held-out prose and code; a missing repeat array fails | One global median D_AU; mean or median gap | Yes (NOT_COMPUTED) |
| A6 | "3 x the median distance" | Per block: 3 x median over texts and over all three pairs (AU, AS, US); one random unit direction per block (seed 0), shared by all texts; applied to prose and code; must give MARK | Median D_AU only; global median; another direction or seed | Yes (NOT_COMPUTED) |
| A7 | "Shuffled within each text" | One random permutation of the three roles per text, the same at all blocks (seed 0, prose then code); "not MARK" accepts MARK_PROSE_ONLY | Fresh permutation per block; also reject prose-only | Unlikely |
| A8 | Closest-pair form | Applied to all three roles (rule and asymmetry); the three-way labels must be identical | Assistant only | No |
| A9 | P("you") | Renormalised over the option letters given; rate = mean probability over texts | Raw vocabulary probability; share of texts whose top option is "you" | Yes (+REPORT) |
| A10 | Texts for +REPORT | Held-out prose and code pooled (45 + 55, so code weighs more); per-set margins also output | Prose only; both sets separately; all 90 prose | Yes (+REPORT) |
| A11 | Label strings | "MARK+REPORT" only when the states label is MARK; "report" is a separate boolean otherwise; NOT_COMPUTED replaces any label, raw_label keeps it | Suffix +REPORT on other labels | Format only |
| A12 | Bootstrap CI (no bar) | Percentile CI; resample families; statistic = mean over texts of the per-text mean late-block R_A; each set separately | Basic or BCa; median | No |
| A13 | One-token-swap assert | Input boolean; absent counts as failed | Assume passed | Yes (NOT_COMPUTED) |
| A14 | "Assistant asymmetry" | Strictly larger late-block share than user and than system, separately on prose and on code | Pooled over sets; ">=" | Yes |
| A15 | Code texts | All code families count as held out (n = 55, rule needs 44); prose held out n = 45, needs 36 | A held-out half of code | Yes |
| A16 | Prose fit | Accepted and reported; never enters the label or a control | Controls also run on fit | Unlikely |
| A17 | "Code only passes" | NO_MARK | Separate label (the prereg names none) | No |

Also note: the prereg says "fresh-coder reimplementation at G3: identical labels" is one of the controls. That comparison is done by main; this module cannot evaluate it.
