# Commit guidelines

The bar: **every pushed commit is one change a reader would understand on its own.** Someone reading `git log`
with no other context should see what changed and, where it isn't obvious, why.

## What one commit is
- A feature or tool, with its tests.
- A result, with the check that licenses it.
- A fix, with the test that would have caught it.
- A doc written or revised as a whole.

Not commits on their own: a typo or wording tweak, a follow-up to something committed an hour ago, a ledger or log
sync, a rename that finishes an earlier change, a test added after its code. **Amend or squash these into the
commit they belong to before pushing.**

**How many:** 20 to 30 commits a day across all sessions is healthy, as long as each is a real change. Don't
force unrelated work together just to cut the count; squash only true follow-ups.

## Messages
- Subject: a short imperative sentence, at most 60 characters, in plain English. "Add Qwen confirmation analysis",
  "Block private references in public files".
- No prefixes (`rootcause:`, `fix:`), internal codes (gate, review or amendment IDs), SHAs, file lists, or
  semicolon chains in the subject.
- Body: 1–3 lines saying why, whenever the subject doesn't make that obvious. Plain English, no jargon.

## How it works day to day
- **Small work:** commit locally on `main` in the shared checkout (never switch branches there).
- **Larger work** (a new tool, analysis or study across several files): one PR, in its own worktree.
  `scripts/rootcause/pr.sh start <topic>` makes `../wt/<topic>` off `origin/main`; commit there freely;
  `pr.sh open "<title>"` checks the title, pushes and opens the PR; merge with squash (the only option), so the
  PR lands as one commit; then `pr.sh done <topic>`. Runner, queue, ledger, Delta and pinned files stay
  main-direct: `open` refuses a PR that touches them.
- Before pushing, squash true follow-ups into their parent: `git reset --soft <first>^ && git commit`.
- Ledgers and logs (`results/**/LEDGER*`, `ledger_*.csv`, `BUDGET_DAILY.md`) never get a commit of their own. They
  ride in the commit for the work that spent the compute, or in the daily review commit. ADVISOR.md error-log lines
  ride in the daily review commit too.
- Enforced by code: the commit-msg hook (`scripts/rootcause/commit_msg.py`) blocks long, prefixed, coded, dated,
  counted and bookkeeping subjects. The pre-push hook runs `scripts/rootcause/commit_review.py --range`, which warns
  about follow-up clusters (commits sharing a file within 90 minutes) and prints the squash command.
- Daily: `commit_review.py --since 1.day` lists pushed commits below the bar, with the session that made each.
- Once on `main`, history is never rewritten: frozen preregistrations and cluster jobs pin commit SHAs.

## Files
- No new top-level `*.md` in `collusion-neurons/`; working notes go under `docs/<kind>/`. Docs that code reads at
  the top level are the exception and are listed in [../DOCS.md](../DOCS.md).
- Don't commit logs, `.part`, state or stamp files unless the test registry cites them.
- Don't move or edit files in [PINNED_SET.txt](PINNED_SET.txt) while a job or frozen record depends on them.
- Nothing under `papers/` or `data/paper_c/private/` is ever tracked.

## Daily review
The repo owner reviews each day's pushed commits and reports those below the bar, with the session that made them,
to the advisor.
