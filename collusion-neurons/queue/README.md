# Job queue (one runner, one GPU job at a time)

`scripts/runner.py` is the only thing that starts model runs. Launch it once, in the background, from collusion-neurons/:

    .venv/bin/python scripts/runner.py --owner main > queue/runner.out 2>&1

Status: `.venv/bin/python scripts/runner.py --status`. Every event is in `queue/events.jsonl`.

## A job = one file `queue/pending/<id>.json`

| key | meaning |
|---|---|
| `id` | unique name, equal to the file name |
| `priority` | higher runs first (ties: `added`, then id) |
| `deps` | ids that must be in `done/` first; a failed or skipped dep moves this job to `skipped/` |
| `cmd` | bash command, run from collusion-neurons/; stdout + stderr go to `log` (default `results/<id>.log`) |
| `est_min` | estimate in minutes |
| `gpu` | default true: waits until no foreign `src/*.py` or legacy `scripts/queue_*.sh` is alive |
| `expect` | globs that must exist afterwards, or the job counts as failed (catches "ran but wrote nothing") |
| `outputs` | extra globs to hash into the metrics (commit them with the results; git ignore rules apply) |
| `metrics_file` | optional JSON the job writes; copied into `done/<id>.metrics.json` |
| `decision_rule` | where its bar is pre-registered (RESULTS § / prereg file), and what each outcome triggers |
| `added`, `added_by` | ISO time and who queued it (Soumil, advisor, main) |

## Instructions
- Add, delete or edit a file in `pending/`, or create `PAUSE` / `STOP`. The runner reads these only at a job boundary
  and logs each change as a `queue_change` event, so a reorder takes effect when the current job ends.
- The runner commits and pushes nothing (commit rule 2026-12-23); `--push` is accepted and ignored. Before each job it
  checks the files the job pins (the paths in its `shasum -c` lines). Every job must have at least one pin: a `cmd` with
  zero pins (paths outside collusion-neurons/ do not count) is refused ("no pins"). A pinned file with uncommitted changes
  that do not match its pin (any size), or deleted, is refused ("pin mismatch"). A refusal is event `refused` (text in
  `error`); the job stays pending and PAUSE is written. The job record gets `commit` (HEAD), `tree_dirty_pins` and
  `pinned_uncommitted` (path, sha256, bytes of each pinned file that differs from HEAD and matches its pin; also an event
  of that name). Untracked pinned files over 20 MB are also logged as `snapshot_uncommitted`. Unpinned edits are not
  recorded, so a job must pin every file it needs recorded. The job id and commit go to `results/manifest.jsonl` (start
  and end records). Every `common.manifest` record made inside the job also carries `job_id` and `run_commit`.
- After each job: `done/` or `failed/` gets the spec and `<id>.metrics.json` (exit code, seconds, sha256 of outputs).
  Main commits the results when the job's G4 lands, one commit per job, after checking that each `pinned_uncommitted`
  file still has its recorded sha256.
- cancelled/: specs withdrawn by a ruling (the runner never reads this folder). 2026-12-22: the B8′-0 main grid, scoring and analysis (stage A stopped on yield; advisor ruling).
