# Repo cleanup plan (for Soumil's approval; nothing has been changed yet)

Branch: `repo-cleanup`, in its own worktree (`../mie-cleanup`), cut from `a15c769`. History on `collusion-4b-iteration` and `main` stays untouched.

## 1. What the audit found

- **Too many top-level docs.** `collusion-neurons/` has 144 `*.md` files at top level, by type:
  - 23 PREREG, 20 DESIGN, 27 REVIEW, 8 REASONS and 2 PINS;
  - 18 `lit_*` and 8 `path_*`;
  - 4 NOVELTY and tournament cycles;
  - about 30 process docs (QUALITY, WARRANT, BETS, INEFFICIENCIES, ROOTCAUSE, ORCHESTRATION, OPERATING_MODEL, …).
- **Most top-level docs are pinned.** 105 of the 144 are named by a prereg, freeze, pins or design record, a queue spec, or code. Scripts open some of them by path, for example:
  - `EXPLORE_CARDS.md` (15 code refs);
  - `PREREG_B8P0_OWNTURN.md`, `PREREG_B8_CONFIRM_QWEN.md`, `PREREG_MULTITURN_V2.md`;
  - `BACKLOG.md`, `IDEAS.md`, `DESIGN_F1_GATE.md`.

  Moving pinned docs now would break running jobs or leave a stub at every old path, which removes no clutter.
- **Commit history.** 1,191 commits in 4 days, peaking at 467 on 12-21. Known noise:
  - 44 `run-snapshot: before job …` commits;
  - 108 `run <job>: OK/FAIL` commits;
  - about 18 ledger syncs, 16 "Advisor check-in" commits and 18 queue commits.

  Commit `a15c769` already stopped runner commits. The history stays as it is (frozen SHAs depend on it).
- **Committed logs.** `results/` holds 124 tracked `.log`/`.out` files. Docs or the registry cite 112 of them; 12 are cited nowhere. Eleven untracked runtime files are lying around (`*_mac.log`, `delta_drain.state`, `.budget_daily.stamp`, `*.csv.part`).
- **The READMEs are weak.**
  - The repo-root README is 5 lines.
  - `collusion-neurons/README.md` shows a status from 12-21, two days old.
  - There is no map of the docs, so an outside reader can't tell a prereg from a review from a working note.

## 2. The pinned set (excluded from every move)

I built it by grepping every PREREG/PINS/REASONS/DESIGN/SPEC doc, `results/TEST_REGISTRY.md`, and all of `queue/ cloud/ scripts/ src/ tests/` for repo paths and `*.md` names. The full list is in `pinned_raw.txt` (1,596 entries), which I will commit as `docs/PINNED_SET.txt`. It covers:

- every PREREG_*, DESIGN_*, REASONS_*, REVIEW_* and PINS_* file named in a freeze section;
- the process docs that code reads;
- all of `cloud/`, `scripts/`, `src/`, `queue/` and `tests/`;
- all of `results/` and `data/`;
- `papers/` and `data/paper_c/`, which I will not open.

Rule: **when in doubt, leave the file in place and list it.**

## 3. Target layout

```
collusion-neurons/
  README.md            rewritten: question, headline results, how to read the repo, how to reproduce
  DOCS.md              NEW: one-page map of every doc, grouped (prereg / design / review / process / literature)
  RESULTS.md  LOG.md  DISCOVERIES.md  EXPERIMENTS.md   (stay: core reader docs, pinned)
  PREREG_* DESIGN_* REVIEW_* REASONS_* PINS_*          (stay until jobs finish: phase B)
  docs/
    literature/        lit_*.md, path_*.md, LITERATURE*.md, LIT_REVIEW_DEEP.md   (unpinned ones only, now)
    cycles/            NOVELTY_CYCLE_*, TOURNAMENT_*, *_screen.md
    audits/            SCOPE_AUDIT, ADVISOR_CLAIM_AUDIT_*, REVIEW_COMMITTEE/TOURNAMENT_NOVELTY/BANK_V5/CLOUD_PLAN (unpinned)
    PINNED_SET.txt
  cloud/ data/ queue/ results/ scripts/ src/ tests/    unchanged
```

## 4. Phase A: do now, after your OK (affects no pinned file)

1. **Move 39 unpinned top-level docs** into `docs/literature`, `docs/cycles` and `docs/audits`. Every one is named in at most 5 other files. I will rewrite those links. A file that only an unpinned doc references gets no stub. One that a pinned doc references gets a 1-line stub at the old path, because the pinned doc can't be edited. I expect very few stubs.
2. **Write the new READMEs.**
   - Root `README.md`: a 15–20 line landing page, linking to `collusion-neurons/`.
   - `collusion-neurons/README.md`:
     - the question;
     - 4–6 headline results with status labels from RESULTS.md, unchanged;
     - "How to read this repo" (prereg → run → registry → results);
     - how to reproduce;
     - a pointer to `DOCS.md`.

   The README is pinned only by name, not by content, so I will check that no freeze hash covers it before editing it.
3. **`DOCS.md`**: a grouped index of all 144 docs, one line each. Outsiders can find things without anything moving.
4. **`.gitignore`**: add `results/**/*_mac.log`, `results/cloud/*.state`, `results/cloud/.budget_daily.stamp`, `results/**/*.part` and `results/*.log` for new logs. Tracked files stay tracked.
5. **Uncited logs.** I will not delete the 12 uncited tracked logs; I will only list them in DOCS.md. Deleting committed evidence is a separate call for you.

Commits: 4, one per area:
- "Move literature and audit notes into docs/";
- "Rewrite READMEs and add a docs map";
- "Ignore runtime state files and new logs";
- "Add commit guidelines and pinned file list".

The author is Soumil only, with no trailers.

## 5. Phase B: after F1 stage 0, Qwen CONFIRM, the 4-model test and mech stage A finish (needs a separate ruling)

- Move PREREG/REASONS/PINS to `prereg/`, DESIGN to `docs/designs/`, REVIEW to `docs/reviews/`, and process docs to `docs/process/`.
- Change the code that opens docs by path, in one commit, with tests.
- Leave stubs at the old paths for the cited docs.

Freeze records stay valid, because they pin commit SHAs and the old paths still exist at those commits. But each move is a code change and needs a G3 check.

## 6. Commit-hygiene rules going forward (to go in BUILDER_BRIEF / QUALITY)

1. Make one commit per meaningful, reviewable unit: a finished result, a freeze, a fix with its test, or a doc revision.
2. Make no per-step, per-job, snapshot, check-in or ledger-sync commits. Runners record pins in job records. Ledgers ride the daily main sync.
3. **Commits look normal** (Soumil: "i want my commits to look normal please"). Every session follows this:
   - The subject is a short imperative sentence of at most 60 characters, such as "Add Qwen confirmation analysis" or "Fix dry-run pipefail handling".
   - An optional body of 1–3 lines in plain English says why.
   - Leave out internal jargon: gate codes (G3, G4, QR), SHA lists, rung labels, "addendum 2c".
   - Write nothing in all caps and no long chains of clauses joined by semicolons.
4. Put no new top-level `*.md` in `collusion-neurons/`. New notes go under `docs/<kind>/`, and new preregs follow the phase-B layout once it lands. One exception: a doc that code needs at the top level, declared in DOCS.md.
5. Never commit logs, `.part`, state or stamp files unless the registry cites them.
6. Combine fix-ups with the commit they fix before pushing (local only, never after the push), and never rewrite pushed history.
7. Merge to `collusion-4b-iteration` only when the main session confirms that no runner is mid-write. `sync_main.sh` carries the merge to `main`.

## 7. Risks

- **A doc missed by the scan.** A doc might be read through a path the grep missed, for example one built at runtime. Before each commit I run `pytest tests/`, then grep the whole tree for each moved name.
- **Merging while jobs are queued.** Cluster worktrees pin SHAs (`EXPECT_SHA`), so new commits on the branch don't affect queued jobs.
