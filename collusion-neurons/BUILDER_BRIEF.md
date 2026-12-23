# Builder brief template (main → builder agent)

Created 2026-12-22 from INEFFICIENCIES.md E1. F1 took 4 ruling batches in one day. Copy the blocks below into every builder brief and fill them in. QUALITY.md (G1, "Ambiguity sweep" and "Estimand-match check") is the rule; this file is the checklist that carries it out.

## 1. Fixed rules (paste verbatim)
- CPU at nice 15. Launch no model, server or GPU process: main runs every model job through scripts/runner.py from a HELD spec you write.
- No commits. Never touch papers/, and never open papers/ledger_test.
- Atomic writes (temp file, then rename). Never read and write a file in the same expression.
- Never print LD from real-model outputs. Never execute model output except through an existing sandboxed path.
- Frozen files (preregs' freeze sections) are never edited. If a change is unavoidable, stop and report.
- Never write papers/ paths (drafts, reviews, scripts, derived files, keys) or paper titles into PUBLIC files (results/, docs, logs, registry). Refer to them as "a private review file", "a private paper draft", etc. (advisor 2026-12-23).

## 2. Spec
- The prereg or card, with every ruling batch to date (file + section names).
- **Estimand match:** name the statistic of the motivating result (e.g. paired own − merged LD lenience), and confirm the decision table reads that same statistic, not a neighbouring one (e.g. AUC discrimination). If they differ, stop and report before building.

## 3. Ambiguity sweep (required BEFORE G3; one pass)
- Before or while building, list EVERY open reading of the prereg in ONE numbered list: each place where the text allows more than one implementation, with the literal reading and the alternative(s), and what each would change.
- Main forwards the whole list to the advisor once, and the advisor rules once.
- After that ruling, any further ambiguity takes the LITERAL reading, is logged in results/quality_log.md as "builder reading", and needs no new ruling round.
- Typical sources: pool sizes vs replacement rules, retry budgets, which failures count as format vs content, stop and cap precedence, label wording, what "unused"/"same split"/"exhausted" mean, how multi-level factors enter a verdict, null outcomes.

## 4. Feasibility (when the job costs compute)
- Project tokens and wall time from measured repo rates (results/ledger_mac.csv, LOG.md, ledger_measured.csv). Mark guesses UNVERIFIED.
- Check context limits and memory against the model config before building.
- If the job won't fit its cap, report the smallest variant that answers the question, with its projection.

## 5. Deliver
- Code + tests (tiny model or mock, never the real model); the held spec with pins, est_min and outputs; a sim that recovers planted effects and a null.
- The final sha256 of every pinned file; open items; an entry in results/quality_log.md.

- **Blinded paths (added 2026-12-23 after a near-miss):** never run a recursive grep or glob from the project root without `--exclude-dir=papers --exclude-dir=paper_c` (and `-not -path '*/papers/*' -not -path '*/data/paper_c/*'` for find). papers/ is private, and data/paper_c/ holds blind keys. Search named directories instead.

- **Mutation check (standard, added 2026-12-23 after the Qwen CONFIRM G3 found the tests caught only 11 of 14 deliberate one-line breaks):** before handing code to G3, break each decision-relevant line once (a threshold, a sign, an arm mapping, a gate, a correction, a stop condition), run the tests, and confirm each break is caught. Report the caught/total count. Any uncaught break gets a test.
- **Scratch folders must be unique per agent** (e.g. scratchpad/<task>_<agent-or-pid>/). Never `rm -rf` a shared scratch name. Two agents collided on scratchpad/mut/ on 2026-12-23.
