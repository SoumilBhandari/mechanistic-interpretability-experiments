# Root-cause engineering (started 2026-12-23)

Kept by the root-cause session. For every error or defect it asks why it happened, keeps asking until the answer is a
process or design decision (not a person), and proposes ONE structural fix per class. A fix removes the class; it is
not a new checklist item. The tools are in `scripts/rootcause/` and every one has a test that plants a fault and
shows the tool catching it (`uv run --no-project --with pytest python -m pytest -q scripts/rootcause/tests`).

**Sources:** ADVISOR.md errors 1–18; INEFFICIENCIES.md (R1–R5, P1–P2, 12-22 items); docs/audits/ADVISOR_CLAIM_AUDIT_2026-12-23.md
(38 claims); results/quality_log.md (239 reviews → **336 defects**, extracted by four readers into
`scripts/rootcause/defects_quality_log.jsonl`); today's six live incidents. papers/ and data/paper_c/ were not read.
**Recount:** `python3 scripts/rootcause/recount.py` (class × day; "late" = found after data was run or after a freeze/READY).

## 1. What the counts say

| Class | 12-21 | 12-22 | 12-23 | Total | Late | Advisor errors |
|---|---|---|---|---|---|---|
| C4 duplicated truth goes stale | 15 | 24 | 24 | 63 | **48** | 13, 15 |
| C5 prose and code describe the same rule separately | 21 | 23 | 18 | 62 | 24 | — |
| C1 a check trusted before it was seen to fail | 15 | 23 | 23 | 61 | 21 | 4, 9, 18 |
| C3 claim words exceed the test | 9 | 36 | 10 | 55 | **47** | 1–3, 5–8, 10–12, 14, 17 |
| C7 other code bugs | 5 | 28 | 15 | 48 | 12 | — |
| C2 verified in a different environment than it runs in | 4 | 14 | 6 | 24 | 7 | — |
| C6 spend accounted on a path a manual action can bypass | 1 | 6 | 1 | 8 | 2 | — |
| C11 blinding/privacy leak by search scope | 2 | 1 | 1 | 4 | 1 | — |
| C10 yield/format assumed, not measured | 2 | 1 | 1 | 4 | 1 | — |
| C9 frozen artifact edited by necessity | 0 | 0 | 1 (+F1 amendments 2, 2a, 2b, 2c) | 1 | 1 | — |
| C8 component whose value doesn't transfer / ruling churn | (INEFFICIENCIES E1, E2, E4, P2) | | | — | — | 16 |

Readings:
- **Late defects are the expensive ones:** 166 of 336. C3 and C4 are 95 of them. Those classes are caught by a *reader*
  after the text is in use. They are not caught where the text is written.
- **Every guard written as an intention has recurred.** "Quote G4 / no summary adjectives" (12-22) was followed by errors 12, 14
  and 17. "Reference only by path+sha" (R3, 12-23) was followed by C4 still at 24/day. "Simulate before ruling" (12-22) was followed by error 18.
  The audit found the same thing. A rule that relies on remembering it does not hold under load.
- **Guards that are code have held, as far as we can tell:** the executable prereg, `budget_guard.py` (it reads sacct) and the decision-table
  completeness test. None of the defects can be traced to a failure of these.
- The counts are per review line, extracted by four LLM readers with judgement calls (classes, "late"). Treat them as
  rough sizes. Shares between days are not rates, because the volume of reviews differed by day.

## 2. Catalogue: root cause by class

Each class gives the symptom → proximate cause → root (why × n) → existing fix → whether it recurred after that fix.

### C1: A check is trusted before anyone has seen it fail
- **Cases:** control (c) at 0.5×SESOI was toothless (0/120 failures; advisor 16(d)); the error-18 WARRANT precision
  rule; the F1-R validity gate (false INVALID 0.18, planted 0.2 caught 0.59); the W=3 bootstrap under-covered (median 0.895); the `tci`
  df formula omitted MS_E (4/10 Holm survivors were really 1/10); the effect-map AUC table could not see a planted +1.5 LD
  criterion shift; a failing input-sha check fell through `;` and 32B scoring ran anyway; tests that caught only 11 of 14 mutations; today's
  `cmd | tail` in `bash -c` without pipefail; blind reads without catch items.
- **Proximate:** the check's pass was read as evidence. Nothing showed that it *could* fail.
- **Why ×3:** a pass and a vacuous pass look the same, so no one asks. The project's validation habit points at
  *results* (G4) rather than at *instruments, rules and tests*, which are treated as infrastructure. Making a check fail costs
  effort at the moment of building, and its benefit arrives later and to someone else.
- **Root:** **no step in the process requires a planted fault for a new check.** Every other kind of evidence needs a control. Checks don't.
- **Existing fixes:** INSTRUMENTS.md register (12-23 15:52), executable prereg (12-22), the manual mutation check (12-23), the
  CPU dry run. **Recurred:** error 18 at 18:15, after the register existed; the pipefail bug passed inside the dry-run tool itself.
  The fixes are lists, and a list doesn't run its items.

### C2: Verified in a different environment than it runs in
- **Cases:** Mac tests passed code that is a SyntaxError on Delta's Python 3.11; MPS vs CUDA bf16 verdict flips (phase 0); offline mode forced
  with no snapshot downloaded (the smoke would always fail); the batch-1 vs batched prefix path; the vLLM/ninja/curand/cache failures inside Delta queue slots (R5).
- **Root:** **the environment is not a pinned input of a test.** The tests run "wherever I am", and the target environment is
  checked only when the job itself runs there, inside a scarce queue slot.
- **Existing fix:** the CPU-first dry run (12-23), which already compiles the import closure under the job's interpreter. **Still exposed:**
  it runs on Delta, after a commit and a manual ssh, so a 3.12-only line is found hours later and costs a round trip and a re-pin.

- **Sub-class added 12-23 (feed 35): the fake is the different environment.** The budget guard's test used a fake `sacct` that ignored
  its arguments, so the `-S/-E` window semantics were never exercised, and HELD jobs outside the window failed the guard closed for about 25 min live.
  **Fix (X2, extended):** a fake must be *strict*. It parses the arguments the real tool takes and fails on any it doesn't model, and one recorded
  real output per fake is replayed in a test. A fake that accepts anything is a check that cannot fail (C1).

### C3: Claim words exceed the test
- **Cases:** 12 advisor errors; 14+6 audit claims; 32 in quality_log, 29 of them late; the the baseline-sensitivity work verify rounds (8 errors after 4 passes);
  about 25 revisions with claim drift on each rewrite.
- **Root:** **a claim is free prose, and its licence is checked by a different reader, later.** Each rewrite of the prose re-opens
  every claim, because the claim has no identity apart from its sentence. So claims drift on rewrites, and a rewrite has to be verified again
  in full.
- **Existing fixes:** quoting G4, the banned-word list, claim entailment, the 5 audit rules. **Recurred:** errors 12, 14 and 17 after
  12-22, and G4 text itself contained "necessary/sufficient".

### C4: Duplicated truth goes stale
- **Cases:** corrections that stay in ADVISOR.md while BETS/NOVELTY_BETS keep the old text (audit claims 8, 10, 14, 20, 22); error 13
  (a frozen family re-described); error 15 (a check that doesn't exist); stale shas and pins (11); the batch-shape headline in 5 public places.
- **Root:** **the same fact is typed into N hand-maintained files.** A correction is O(N) and the writer doesn't know N.
- **Existing fix:** R3 "path + sha, verified at writing time" (12-23). **Recurred:** 24 C4 defects on 12-23 (flat).

### C5: Prose and code describe the same rule separately
- **Cases:** P1 Amendment 3 implemented nowhere before a 5.7-h run; analyzer vs prereg mismatches (36); missing registry rows; a
  runner that rewrites the spec it later looks up by sha.
- **Root:** **two authoritative copies of one rule**, where the prose is registered and the code is built afterwards. This is the 12-22 root-cause pass,
  which produced the executable prereg.
- **Existing fix:** executable prereg (12-22). **Recurrence:** 23 → 18/day. Partly working, because older preregs predate it.

### C6: Spend accounted on a path a manual action can bypass
- **Case (today):** a stream auto-resubmitted because a manual parallel A100 copy did not appear in the stream's own SUBMIT lines.
- **Root:** **the per-stream cap is computed from the stream's self-reported log, not from the ground truth.** The monthly guard
  already uses sacct, and it was not bypassed. The class appears exactly where self-reporting remains.
- **Existing fix:** BUILDER_BRIEF "set ENABLED=0 by hand before a manual copy". That is a memory rule, and the class will recur.

### C7: Other code bugs (48)
- **Root:** the tests are written to the code, not to the decision. There is no measure of whether a test can detect a wrong decision line. This is C1 applied
  to tests, and it is fixed by the same mechanism (X1, mutation).

### C8: Components whose value doesn't transfer, and ruling churn
- **Cases:** error 16 (the seeded S1 segment); the F1-proxy; F1's 4 ruling batches; case-12's 5 amendments; the baseline-sensitivity work at about 25 revisions.
- **Root:** **decisions are negotiated in serial message rounds over prose.** Each round surfaces one ambiguity, because nothing
  enumerates the ambiguities mechanically.
- **Existing fixes:** the ambiguity sweep, "one revision per evidence batch", the 3-line transfer check. These are too new to measure.

### C9: A frozen artifact is edited by necessity
- **Cases:** F1 amendments 2, 2a, 2b and 2c, and the 3.11 SyntaxError fix.
- **Root:** **the freeze happens before the target-environment dry run,** so the freeze locks in untested facts about the environment.

### C11 grew on 12-23 (feed 40): 16 blind key/answer files tracked on the PUBLIC branches
- **Proximate:** sync_main.sh's guard matched data/paper_c/ basenames *starting* with blind|key; `wording_blind_key_*` and `*_answers_*` passed.
- **Root:** **privacy enforced by a deny-list of names**, when the property is set by *location*. A deny-list fails open on every name
  nobody thought of, and it was never run against the real `git ls-files`. Main's widened regex is still a deny-list.
- **Final (12-23, advisor: privacy by path):** the 16 files now live in gitignored `data/paper_c/private/` (main); the rest of data/paper_c/ is public.
  `scripts/rootcause/private_paths.py` refuses any path under `papers/` or `data/paper_c/private/`, whatever the names (modes `--staged`, `--tracked`,
  `--tree REV`). precommit.sh calls it (untracking is allowed); main's sync_main.sh does its own path check (a4f494b). Tests: planted papers/x and
  data/paper_c/private/innocent_name.json are refused; data/paper_c/pool.json passes. A short-lived allow-list variant was built and then dropped when the advisor ruled.
- **The sync guard itself failed open (feed 41):** `git ls-tree | grep -q` under `set -o pipefail` returns 141 on a match (SIGPIPE), and `if`
  reads 141 as "no match", so once the listing outgrew the pipe buffer the guard could never refuse. This is the mirror image of C1's
  missing-pipefail bug: pipefail plus an early-exit reader in a condition. **shell_lint F4** now flags it (regression test on the old guard;
  the premise is tested on 300k lines). Repo today: 0 F4.
- *First proposal, kept for the record:* a path rule over all of data/paper_c. `git ls-files -- data/paper_c papers` must be **empty** on any public branch:
  the whole directory is private, whatever the names. Enforce this in three places: sync_main.sh, the pre-commit hook (refuse to stage any path under them) and `.gitignore`.
  Test: plant `data/paper_c/x.json` in a temp repo and assert that the guard refuses it. Moving the 16 files and any history purge is the advisor's and Soumil's call.

### C11, third channel (feed 42): private references arriving through relayed text
- **Case:** main drafted a public design note that relayed the advisor's wording, including a private paper label and a commit of the private
  papers repo. Only the auto-mode classifier stopped the write.
- **Root:** the path guard covers private *files*, but not private *references* written into public files, and relaying text copies them verbatim.
- **Fix (built, blocking in the hook):** `scripts/rootcause/private_text.py` scans only lines *added* to staged public files, so legacy rule text
  doesn't block. It blocks private-repo commit refs, specific private file paths, and any term from a **private** label list that is read
  locally and never tracked. A label hit is reported by number and never echoed, so the hook's own output can't leak it. It warns on bare private directory names.
  Tests: tests/test_private_text.py. Whether bare "Paper X" labels count as private is **the advisor's ruling** ("Paper C" is also a public
  experiment-line name); the list file encodes the answer.

### C10, C11 (small)
- C10 yield/format: the existing assumption ledger and yield dry run cover it; no new fix.
- C11 search scope: recursive searches from the root reach papers/ and data/paper_c/. **Root:** the exclusion is a flag each
  searcher has to remember. → X7.

## 3. Structural fixes, one per class

| Fix | Class | Change (reduction) | Cost | Removes | Recurrence metric |
|---|---|---|---|---|---|
| **X1 Planted-fault rule** | C1, C7 | A check (test, gate, control, instrument, inference rule) counts only once it has been **seen to fail** on a planted fault. For code: `scripts/rootcause/mutate.py` runs in G3 automatically and prints the survivors, which replaces the hand-run mutation check. For rules and controls: the sim must include the planted case where the rule must fire. WARRANT/QUALITY accept a rule only with that sim's path. | about 1 h to wire into G3; minutes per review | vacuous passes, toothless controls, fail-open pipes | C1+C7 defects/day (now 38 on 12-23); G3 survivor count per review → 0 |
| **X2 Target interpreter on the Mac** | C2, C9 | `scripts/rootcause/target_compile.sh` (uv Python 3.11) runs in the Mac pre-commit and before any freeze. **Freeze only after the CPU dry run passes at the freeze sha** (reorder, at no cost). | 10 min | 3.11 syntax at Delta time; frozen-then-amended jobs | C2/day; amendments per frozen study caused by environment facts → 0 |
| **X3 Claims as rows, linted at write time** | C3, C8 (paper drift) | A claim sentence carries `[row: <registry id>]`; `claim_lint.py --added` runs on every commit to advisor/public md files, and as a PreToolUse hook on outgoing messages. Paper revisions diff the **claim set** (row ids), not prose, so a rewrite that changes no row needs no re-verify of claims. | about 1 h hook + convention | categorical words without a licence, unpaired comparisons, rewrite drift | C3 late defects/day; advisor errors of C3 type/week; paper re-verify rounds per revision |
| **X4 One source, generated views** | C4, C5 | A fact has one home (registry row, frozen file). Other files **reference** it (id or path@sha); `supersede.py` must exit 0 before a correction is closed; a ref checker verifies that every `path@sha` and `file:line` in a commit exists. | about 2 h (ref checker) | stale copies, citing from memory, wrong pins | C4/day (24 → target ≤ 5); live hits at correction close → 0 |
| **X5 Spend from ground truth** | C6 | The stream cap counts **sacct jobs by name/comment for our user**, not its own SUBMIT lines (as budget_guard already does), so a manual copy with the same `--job-name` is counted automatically. The manual ENABLED=0 rule is then deleted. | about 1 h main | the resubmit-after-manual-copy class | C6/day → 0; stream spend vs sacct gap |
| X6 Enumerated ambiguities | C8 | The builder's ambiguity sweep is generated from the executable prereg (every parameter without a default, every branch without a test), not from reading the prose. | medium | serial ruling rounds | ruling rounds per study (log in INEFFICIENCIES, P2) |
| X7 Search scope in config | C11 | Add `papers/` and `data/paper_c/` to a repo-root `.ignore` (ripgrep and the Grep tool honour it), so the safe search is the default. | 2 min | blinding near-misses | C11 → 0 |

## 4. Ranking: (errors prevented × cost saved) / effort

| Rank | Fix | Defects in class (2.3 d) | Late share | Effort | Score basis |
|---|---|---|---|---|---|
| 1 | **X2** target interpreter + freeze order | 24 (+F1 amendments) | GPU-queue cost per hit (hours) | 10 min | tiny effort, each hit saves a queue slot and a re-pin |
| 2 | **X3** claim rows + write-time lint | 55 + 12 advisor | 85% late (the most expensive) | about 1 h | biggest late class; also cuts paper re-verify rounds |
| 3 | **X1** planted-fault / auto-mutation | 61 + 48 | 30% late | about 1 h | biggest class by count |
| 4 | **X4** one source + supersede/ref check | 63 + 62 | 76% late (C4) | about 2 h | flat since its intention-rule |
| 5 | **X5** stream spend from sacct | 8 | low count, but each costs GPU-h against a 150 h/month cap | about 1 h | budget risk, and it removes a manual rule |

X7 is 2 minutes, so do it regardless.

## 5. Concrete changes proposed (who does them)

Tools built here (tested, `scripts/rootcause/`):
- `shell_lint.py`: fail-open pipes (no pipefail; `bash -c` pipes without their own pipefail). On the repo today: 10 findings,
  all F1 in test/helper scripts and sourced env files, plus `scripts/test_dryrun_cpu.sh:176` F2. **Correction (same day):** I first wrote
  "dryrun_cpu.sh is clean", but that was main's *uncommitted* fix in the working tree. On the committed file (HEAD) the lint flags 4 F2 lines
  (the mm --check, CQ confirm_qwen dry, nvcc and agent-CLI profiles). That is exactly main's defect 16, so the lint would have caught it before
  the jobs were held. Lesson for this file: lint the sha that runs (`git show <sha>:path`), not the working tree. This is C2 again.
- `target_compile.sh`: every tracked .py under Python 3.11. Today: **all compile**.
- `claim_lint.py`: run it with `--added REV` (new lines only); a whole-file run is noisy (127 hits on ADVISOR.md) and is not the intended use.
- `supersede.py`: lists live copies of retired text. `"38/326"` today: 1 live hit, PREREG_P1_AUDIT.md:172, which is a correct use (BETS.md is already fixed).
- `mutate.py`: automated mutation check; the test shows a one-point threshold test leaves `0.5 → 0.75` alive.
- `recount.py`: the metric.

To **main** (not mine to change):
1. A Mac pre-commit hook (`.git/hooks/pre-commit`, since the repo has none) that runs `shell_lint.py` and `target_compile.sh` on staged files and
   `claim_lint.py --added HEAD` on staged *.md outside results/. Freeze order: the dry-run record at the freeze sha before the PREREG freeze line.
2. G3 runs `mutate.py <decision file> -- <its tests>`, and the reviewer gets the survivor list (this replaces BUILDER_BRIEF's manual mutation item).
3. stream_tick.sh: the per-stream spend comes from `sacct --name=<stream job name> -u $USER`, not from `n_subs`; delete the manual ENABLED=0 rule.
4. `.ignore` at the repo root: `papers/` and `data/paper_c/`.
To the **advisor:** adopt X1 for rules (no WARRANT/QUALITY rule without a sim that includes the planted case where it must fire) and X3's
`[row: id]` convention, and add a PreToolUse hook on SendMessage that runs claim_lint (Soumil's config, his yes).

## 5b. Round 2 with main (2026-12-23 evening)

**Recurrence logged under C1, sub-class "inherited-shell-option assumption":** dryrun_cpu.sh sets pipefail in `main()`, and
its `chk` runs `bash -c '... | tail'`. A child `bash -c` does not inherit pipefail, because SHELLOPTS is not exported. Only `( )` subshells inherit it
(tested: `tests::test_child_bash_does_not_inherit_pipefail`). The dry-run tool is itself a guard, and it had the very failure it guards against.
Regression tests now pin the committed lines 355 and 379. The lint flags both on HEAD; on the working tree they were already fixed by main.

**Hook replay** (`precommit.sh --commit <sha>` over the last 30 commits, lints the committed blob):
- 12 runner-style commits (results/queue/data only) were skipped untouched.
- Python 3.11 compile: 0 failures. Shell: 0 F2/F3. 4 F1 warnings, all in test scripts (`test_mech_submit.sh`, `test_mm_submit.sh`,
  `test_stream_tick.sh`, `hook_sendmessage.sh`). All are true but low-value, so F1 warns and F2/F3 block.
- Claim lint v1 gave 154 W hits in 15 commits, almost all quantifiers (each/all/only) in specs and rules, so nearly all were false positives. v2: quantifiers are flagged
  only on a line that has a result number, and only the claim files are linted (ADVISOR, BETS, NOVELTY_BETS, RESULTS, HIGHLIGHTS, PORTFOLIO,
  IDEAS, DISCOVERIES, LOG, PREDICTIONS). v2 replay: 0 warnings. **Known miss:** audit claim 17, "Adding ANY extra message raises…",
  has no number, so v2 would not flag it. The lint stays warn-only for the first week, and I'll measure recall then against the next audit.

**Freeze sequence (replaces "dry run before the freeze line"):**
1. Code-complete commit **S**: code, specs and tests. The job script is final.
2. CPU dry run at **S** → `$W/dryrun/<job>_<S>.json` PASS. If it fails, fix it, commit S′ and repeat. Nothing is frozen yet, so no amendment is needed.
3. Freeze commit **F** = child of S. It touches **only** the prereg's freeze record, which pins S's file shas and names the dry-run record.
   Mechanical check: `git diff --name-only S F` lists only the prereg, and the record's sha field equals S.
4. Submit at S or F; the pinned files are identical in both.

**X5 revised (main's point):** a manual copy often uses a different `--job-name`, so name-matching alone misses it. Every submit path
tags `--comment=stream:<name>`. The cap counts `sacct --format=Comment` for our user, and a job with no tag counts against the **monthly** guard
(it already does). This is deferred to F1 v3.2: stream_tick.sh is frozen (15d07901 in PREREG_F1_STAGE0). Until then the ENABLED=0 rule stays.
**X7 done** by main (72d528d).

**Secondary metric for C2 (from today):** the share of environment defects caught *before* a GPU slot. That share is the cost that matters
(each in-slot hit costs a queue wait); the raw count does not. Day 1 of the dry run: 7 of 9 were caught before a GPU slot.

**mutate.py, first real case** (src/f1_stage0_run.py lines 1084–1106, tests/test_f1_cache_report_only.py, in a detached
worktree): v1 gave 3/13 killed, but 6 of the survivors were noise (mutations inside f-strings, comments and `flush=`). v2 skips strings, comments and flag kwargs:
**3/8 killed; 5 real survivors** on decision lines 1093 (record STOP check), 1096 (`over and left`), 1101 (the cache-note gate) and 1104
(the DONE condition, 2 mutants), **against that one test file only**. Main notes that tests/test_f1_stage0_runner.py (32 tests) may
kill them, and a reviewer is re-running mutate.py against the full runner test set. **Resolved (main, 72d528d):** against the full pinned set,
3 were killed by the end-to-end test and **2 were genuine** (1101, the log-only NOTE; 1104, the DONE/record-summary condition, crash window only).
The new tests/test_f1_runner_decisions.py kills 8/8, and was disclosed tests-only. The frozen code is unchanged, and the running code does not act wrongly.
**Tool change:** `mutate.py --auto-tests` runs every test that imports the target, *transitively* (the two runner test files reach it
only via `import test_f1_stage0_runner`). On f1_stage0_run.py it finds 5 files. One named test file overstated the gap 5 vs 2.

**Hook live:** main reports the pre-commit hook's first real warning (F1, warn-only) on 72d528d.

**History rewrite (12-23, Soumil's yes; public repo is now `main` only).** Commit ids in this file were remapped with
`scripts/rootcause/remap_shas.py docs/COMMIT_MAP_2026-12-23.tsv` (squashed: several old ids map to one new commit). Ids cited in my earlier
messages and in the "Sources" narrative predate the rewrite. **Repo-wide:** 627 stale commit tokens in 264 tracked files (results/quality_log.md 201,
TEST_REGISTRY 79, LOG 31, PREREG_F1_STAGE0 12, ...). Do **not** bulk-rewrite them: frozen preregs are sha256-pinned, and editing them breaks their
freeze records. The reduction: leave history-citing text as written and **resolve** old ids through the map (old → new). New writing cites
the new ids.

## 5c. X4 built: facts by generation (advisor, 12-23)

**Design.** The registry (results/TEST_REGISTRY.md) and INSTRUMENTS.md are the only homes of a result's facts: rung, status,
estimate, primary file + sha, and PROVISIONAL dependence. Every other copy is either **generated** from them or **checked** against them.
- `scripts/rootcause/registry.py` parses both. Cells are split on unescaped pipes. It handles 239 rows and 76 instruments, with counts equal to
  INSTRUMENTS.md's own count line (21/23/31/1), and 98 PROVISIONAL rows, equal to main's sweep.
- `scripts/rootcause/facts.py`:
  - `render`: the generated fact line per row.
  - `sync FILE [--write]`: *generates* each HIGHLIGHTS bullet's header (`[rung N]` and missing `PROVISIONAL (<inst>)`) from the sources.
    It never removes prose, it is idempotent, and its exit code is 1 when a change is due.
  - `check`: the divergence and stale-fact detector:
    - K1: an unknown row id (braces/globs such as `i12-H{1,2}-8B` and `explore-f1r-*` are expanded);
    - K2: a rung above the registry rung;
    - K3: a missing or stale PROVISIONAL label, on lines that *report* the row (they quote a decimal from its estimate);
      INSTRUMENTS.md's "report no estimate" sentence is honoured;
    - K4: a `path sha8` pin matching no committed version of the file;
    - K5: `<number> [row: id]` must occur in that row's estimate (this is the stale-fact detector);
    - K6: INSTRUMENTS.md's two copies of row → UNVALIDATED instrument must agree.
- **Hook:** `precommit.sh` runs `check` on the staged blobs whenever a fact file is staged. It is warn-only (`ROOTCAUSE_FACTS_BLOCK=1` blocks).
- **Proven to fail (X1):** each of K1–K6 and `sync` has a test that plants the fault in a copy of the real files. 32/32 tests pass.

**On the real files today:** 0 FAIL over 54 lines citing 82 of 239 rows (HIGHLIGHTS, RESULTS, INSTRUMENTS, BETS,
NOVELTY_BETS, PORTFOLIO). Main's PROVISIONAL sweep had just landed. Building it surfaced four checker bugs, each caught by a planted test
or a false positive, and each fixed:
- lowercase-only "registry" matching skipped every "Registry …" bullet;
- nested parentheses inside labels;
- brace shorthand ids;
- the digits of model names read as numbers.
`--info` lists 32 lines whose decimals have no home in the cited rows' estimates, for example E7d's shuffled control "+0.2 [−2.7, +2.7]". These
are facts that live only in prose. Under the `[row: id]` convention each must move into its row, or be marked as derived.

**Proposed switch-over (main owns the files; nothing has been changed in them):**
1. HIGHLIGHTS: a bullet = generated header (`facts.py sync --write`) + hand prose. A new highlight starts from `facts.py render --ids <id>`.
2. RESULTS status lines: same `check`. The hook's facts check becomes blocking once 1 lands.
3. New result numbers in HIGHLIGHTS/RESULTS carry `[row: id]` (K5-checked). The 32 INFO lines convert as they are next edited.
4. Retire INSTRUMENTS.md's hand-kept row table: K6 shows it is a pure duplicate of the dependents column, so `render` could generate it.
**Recurrence metric:** C4 defects/day (28 on 12-23) and K-check FAILs at the hook.

## 5d. C12: cross-session coordination failures (scope extended by the advisor, 12-23; docs/SWARM.md)

**Cases (8 logged on 12-23, all late):**
- crossed messages: main's pipefail correction and mine; ruling rounds crossing;
- stale relayed state: "tell me when final" after the commit; the review session believing a verify was pending;
- decisions not propagated: the allow-list built after the path ruling; main unaware of a ruling; the rewrite
  invalidating ids in 264 files;
- state assumed: the hook running a never-committed script.
- While writing this section, it happened again: I held a K7/K8 "handover" that main had already committed (a428fe7).

**Root:** **each session's picture of the others is the sum of unversioned messages it happened to receive.** A message is a delta;
the receiver applies it to whatever base it last saw. Nothing says which base the sender assumed, and nothing tells a session when
its base moves. The one coordination step that worked today was a **file + hook** (PUSH_PAUSED), which is read and not relayed.

**Fix X8: a shared status board, read, not relayed** (`scripts/rootcause/swarm.py`, tests in tests/test_swarm.py, which replay
the cases above):
- One JSON per session in the shared notes folder (`swarm/<session>.json`, outside the repo, so it never needs a commit). Each is
  **written only by its owner** (no write conflicts) and has a version that bumps on every write.
- Items have stable ids and a kind (open / waiting / blocked / offer / decision / done / superseded), and may carry `waits_on`,
  `supersedes` and `ref`.
- **Messages carry pointers, not state:** "see advisor@31 privacy-v2". The receiver runs `swarm.py stale advisor@31`. A message built on
  an older version is detectably stale. This removes the crossing class: the board is current, whatever order messages arrive in.
- `swarm.py check` flags:
  - S1: waiting on something already done or superseded (my allow-list; main's "tell me when final");
  - S2: waiting on something nobody recorded (a lost message; the "verify pending" case);
  - S3: a live item another session's decision superseded (a ruling not propagated);
  - S4: an open or waiting item untouched for more than 12 h;
  - S5: the same item open in two sessions (duplicated work).
- **Adoption (advisor's call):**
  1. Every session writes its live items to its own file at the end of each turn.
  2. The advisor's rulings are items (kind decision, `supersedes` the item they replace).
  3. A message names `session@version item`.
  4. The advisor's daily status = `swarm.py show` + `check`.
  Cost: one command per turn per session; it replaces most status relays.
- **Seeded:** `rootcause.json` holds my live items. Its first `check` flagged S2 on my K7 handover, correctly, because main has no board
  yet. Recording main's commit then cleared it.
- **Recurrence metric:** C12 defects per day, logged as coordination (8 on 12-23), plus `check` faults per day once boards exist.

## 5e. C13: literature misses (Researcher's lit_MISSES.md)
recount.py reads lit_MISSES.md when it exists, from table rows `| date | paper | found at | should have been caught at | search that would have found it |`,
and counts them by the stage at which each should have been caught (idea / design / build / write-up). The SWARM recall metric
(share caught at idea) comes from the same rows. **Not yet present**; the format above is proposed to the Researcher.

## 6. Measurement log

| Date | C1 | C2 | C3 | C4 | C5 | C6 | C7 | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-12-21 | 15 | 4 | 9 | 15 | 21 | 1 | 5 | baseline |
| 2026-12-22 | 23 | 14 | 36 | 24 | 23 | 6 | 28 | |
| 2026-12-23 | 30 | 13 | 10 | 29 | 20 | 2 | 18 | baseline ends; +28 items from main's feed. **C2 where caught:** 2 inside GPU slots (S1 chunks 2, 3: ninja, curand) vs 7 by the CPU dry run before any GPU spend (3.11 SyntaxError, HF snapshots, items 23-27). The code guard is shifting C2 out of the queue. |

Next recount: 2026-12-26. Append the new quality_log defects to the jsonl, run recount.py, and state for each fix whether its class fell.
