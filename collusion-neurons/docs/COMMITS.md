# Commit guidelines

Commits should read like a normal developer's history.

**Messages**
- Subject: a short imperative sentence, at most 60 characters. "Add Qwen confirmation analysis", "Fix dry-run
  pipefail handling".
- Body (optional): 1–3 lines of plain English saying why.
- No internal codes (gate or review IDs, rung labels, amendment numbers), no SHA lists, no all-caps, no long
  semicolon chains. Those belong in the docs, not the log.

**Granularity**
- One commit per meaningful, reviewable unit: a finished result, a freeze, a fix with its test, a doc revision.
- No per-step, per-job, snapshot, check-in or ledger-sync commits. Runners record pins in job records; ledgers
  ride the daily main sync.
- Squash fix-ups locally before pushing. Never rewrite pushed history: frozen preregistrations and cluster jobs
  pin commit SHAs.

**Files**
- No new top-level `*.md` in `collusion-neurons/`; working notes go under `docs/<kind>/`. A doc that code reads at
  the top level is the exception, and is listed in [../DOCS.md](../DOCS.md).
- Don't commit logs, `.part`, state or stamp files unless the test registry cites them.
- Don't move or edit files in [PINNED_SET.txt](PINNED_SET.txt) while a job or frozen record depends on them.

**Merging**
- Merge into `collusion-4b-iteration` only when no runner job is mid-write; `scripts/sync_main.sh` carries it to
  `main`.
