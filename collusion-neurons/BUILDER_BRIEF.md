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
- **CPU-first dry run (added 2026-12-23):** every Delta job script gets a CPU-first dry run (cloud/delta/dryrun_cpu.sh) that must pass at the submitted sha. A new job script needs a profile there (an unknown job FAILS); it must run everything the job does before a GPU is needed, including compiling the import closure with the job's own interpreter(s) (Delta runs Python 3.11, the Mac 3.12+).
- **Scratch folders must be unique per agent** (e.g. scratchpad/<task>_<agent-or-pid>/). Never `rm -rf` a shared scratch name. Two agents collided on scratchpad/mut/ on 2026-12-23.
- **Decision tables (added 2026-12-23):** every decision table ships with an exhaustive completeness test (exactly one row fires for every combination of component outcomes). Example: tests/test_f1_gate_table.py.

- **Streams and manual copies (added 2026-12-23 17:36 after the S1 auto-resubmit incident):** before submitting any MANUAL job that shares a stream's unit (e.g. a parallel A100 copy), set the stream's ENABLED=0. Re-enable only after the manual job's elapsed seconds and billing are added to the stream's ledger (a MANUAL line in the stream log with used_s, plus the ledger entry). The tick counts only its own SUBMIT lines, so a manual copy's spend is invisible to its cap.
- **Monthly cap (advisor ruling 2026-12-23 18:00, COMPUTE_BUDGET.md):** our cap is 150 charged GPU-h/month (streams stop and a report is written at 80% = 120) until Soumil and the other allocation user agree a split; raising it needs Soumil's explicit yes per month. Submit paths the guard does not gate (cq_submit.sh, manual sbatch, run_p1_chunks.sh, manual stream copies) are checked BY HAND before each submit: read \$W/budget/guard_state (or run scripts/budget_guard.py in report mode) and confirm used + reserved + this job's cap stays under 120; state the numbers in the submit log line.
- **Freeze order (standard, advisor ruling 2026-12-23 18:53):** (1) commit the code-complete state S; (2) dry-run S (cloud/delta/dryrun_cpu.sh) to a PASS record `<job>_<S>.json`, and if it fails, fix and commit S' (nothing is frozen yet, so no amendment); (3) freeze in a child commit F that touches ONLY the prereg's freeze record, pinning S's shas and naming the dry-run record (check: `git diff --name-only S F` lists only the prereg); (4) submit at S or F.
- **Pre-commit hook (installed 2026-12-23 18:53):** .git/hooks/pre-commit runs scripts/rootcause/precommit.sh on the STAGED files: shell scripts with a pipe that can hide a failure and Python that does not compile on 3.11 BLOCK; claim lint on claim files is warn-only for the first week (recount false alarms after it); runner-style commits (results/queue/data/logs only) pass untouched.
- **Mutation check:** use `scripts/rootcause/mutate.py <file> --lines <a-b> --auto-tests --py <python>` in a detached scratch worktree (never in the shared checkout). --auto-tests runs every test that imports the file, directly or through another test module; a single named test file overstates survivors. Hand the reviewer the SURVIVOR list.
- **Strict fakes (advisor ruling 2026-12-23 19:01; root-cause item 35):** a test fake of an external tool (sacct, squeue, scontrol, nvidia-smi, vllm, huggingface_hub, ssh) accepts ONLY the arguments the real tool takes for the call being modelled, FAILS (non-zero, loud) on any argument or mode it does not model, and at least one test replays a recorded REAL output of that tool (saved under tests/fixtures/, captured read-only). Apply it to an existing fake when its file is next touched (frozen files excepted). Cause: the budget guard's sacct fake ignored its arguments, so the -S/-E window semantics that dropped held jobs were never tested.
- **Commit cadence (Soumil, 2026-12-23 19:13):** a commit is ONE meaningful, reviewable unit: a finished result with its G4, a frozen design or prereg, a fix together with its test, or a ruling batch. Builders and QR agents work uncommitted and commit (or hand to main) ONCE at the end of a task, after it passes. The Mac runner makes no per-job commits (pins go in the job record; results are committed when the job's G4 lands, one commit per job). No commits for log/ledger syncs (they go into the next real commit), status-line touch-ups or single typo fixes (fold them into the next real commit). Fix-ups amend your own unpushed commit.
- **Commit messages (Soumil):** read like a normal developer's: a short imperative subject (60 characters or fewer, e.g. "Add 4-model timing results"), then optionally 1-3 plain-English lines. No G3/G4/QR codes, sha lists, rung labels or amendment numbers in the message; keep those in the docs.
- **Burned catch items (2026-12-23 19:30, advisor ruling):** every catch item and key in the Paper C wording blind reads and the QA key check was public on GitHub, so treat them as BURNED. Any future gating read regenerates fresh catches. Those key/answer files are no longer tracked. When Paper C stage 0 is next scheduled, its dry-run profile's identity check for them changes from "identical to HEAD" to "matches a pinned sha256" (approved amendment; freeze it in the standard order).
- **Result numbers (added 2026-12-23, advisor ruling):** every NEW number in HIGHLIGHTS.md, RESULTS.md or EXPERIMENTS.md carries `[row: <registry id>]` (old prose stays until it is next edited). A new highlight starts from `python3 scripts/rootcause/facts.py render --ids <id>`.
- **Kill-first gate (advisor, 2026-12-23 20:43):** no new build (card, prereg or job) starts until (a) the Researcher session has given a full-text novelty verdict on it; (b) its instruments are VALIDATED at its conditions, or validating them is step 1; and (c) its feasibility comes from measured rates plus a CPU dry run.
- **Escalation (advisor, 2026-12-23 20:43):** decide by the written defaults (the literal reading, the stricter side, the existing caps, the freeze order). Escalate ONLY claim wording or rung, scope or priority, compute beyond an approval, novelty threats, or conflicting rules. Everything else is a one-line FYI after the fact.
- **Partition choice before every submit (advisor, 2026-12-23 22:13):** read the pending count per partition (`squeue -p <partition> -h -t PD | wc -l`) and pick by expected wait against charged cost. A small job (about 2 GPU-h actual or less) defaults to the interactive partition when the batch partition has more than 1,000 pending, provided the doubled charge still fits the job's approved cap and the interactive wall limit (1 h on gpuA40x4-interactive). Otherwise ask. Record the counts in the submit log line.
