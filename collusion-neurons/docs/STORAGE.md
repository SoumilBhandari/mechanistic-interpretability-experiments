# Storage plan

Two tiers. The Mac's internal SSD (~460 GB, keep ≥ 40 GB free) is for anything a running job reads. The external "Research Archive" drive (320 GB, USB, slower) is for everything else. Every move is logged in `docs/DISK_LOG.md` and checked by hash.

## Layout of /Volumes/Research Archive
| Folder | What | Budget | Owner |
|---|---|---|---|
| `models/` | Scout-only models (small Qwens, Mistral-7B, new families). Active models stay on the SSD. | 80 GB | Finding Machine asks, repo cleaner places |
| `activations/` | Cached residual-stream activations for the bank tasks, computed once and reused by probes, patching and mechanism work | 80 GB | Main |
| `delta-mirror/` | Nightly copy of finished Delta results and logs, so Delta isn't our only copy | 40 GB | Main |
| `transcripts/` | Released and our own game transcripts, for transcript reading | 20 GB | Finding Machine |
| `archive/<YYYY-MM>/` | Finished scratch and outputs moved off the SSD, with their manifest | 60 GB | Repo cleaner |
| free | Headroom | ~20 GB | |

## Rules
- Nothing a queued or frozen job reads lives only on the drive. If the drive is unplugged, jobs still run.
- Each folder has a manifest (path, sha256, size, date, reason). The weekly hygiene run checks budgets and reports any folder over its budget.
- Retention: `archive/` items older than 6 months whose results are in a paper or the registry may be deleted, with a log line. Caches (`activations/`) are regenerable and can be dropped at any time.
- Private data (papers, sealed items) never goes on the drive unless it is encrypted.
