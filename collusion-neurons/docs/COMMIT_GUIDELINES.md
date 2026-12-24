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
commit they belong to before pushing.** If three commits touch the same tool on the same day, they are probably one.

## Messages
- Subject: a short imperative sentence, at most 60 characters, in plain English. "Add Qwen confirmation analysis",
  "Block private references in public files".
- No prefixes (`rootcause:`, `fix:`), internal codes (gate, review or amendment IDs), SHAs, file lists, or
  semicolon chains in the subject.
- Body: 1–3 lines saying why, whenever the subject doesn't make that obvious. Plain English, no jargon.

## How it works day to day
- Sessions **commit locally and do not push.** Commit as often as you like while working.
- Before the daily push, each session tidies its own unpushed commits (`git rebase -i` is unavailable to agents, so
  use `git reset --soft <base>` plus a fresh commit, or `git commit --fixup` then `git rebase --autosquash`) so each
  one meets the bar above.
- The **daily push** (`mainsync` in `scripts/stream_tick_mac.sh`) is the only push. *(Proposed, not yet built:)* it
  runs a `commit_review.py` check first, which lists unpushed commits that look like follow-ups (same files
  as an earlier unpushed commit, small diff, no body) or break the message rules. The push waits until the list is
  clean or someone groups the commits.
- Once pushed, history is never rewritten: frozen preregistrations and cluster jobs pin commit SHAs.

## Files
- No new top-level `*.md` in `collusion-neurons/`; working notes go under `docs/<kind>/`. Docs that code reads at
  the top level are the exception and are listed in [../DOCS.md](../DOCS.md).
- Don't commit logs, `.part`, state or stamp files unless the test registry cites them.
- Don't move or edit files in [PINNED_SET.txt](PINNED_SET.txt) while a job or frozen record depends on them.
- Nothing under `papers/` or `data/paper_c/private/` is ever tracked.

## Daily review
The repo owner reviews each day's pushed commits and reports those below the bar, with the session that made them,
to the advisor.
