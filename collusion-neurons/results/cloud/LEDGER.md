# Cloud ledger

| date | job | GPU-h | decision it serves | outcome | value realised |
|---|---|---|---|---|---|
| 2026-12-21 | 25551012 smoke (gpuA40x4) | 0 | Delta path works (load, pins, cuda, ids) | cancelled while pending (Priority); resubmitted on the interactive queue | — |
| 2026-12-21 | 25551068 smoke (gpuA40x4-interactive, ≤20 min) | ≤0.33 | same; kill if any assert fails | pending | — |
| 2026-12-21 | 25551077 phase 0 (gpuA40x4, ≤50 min, afterok smoke) | ≤0.83 | Delta reproduces the Mac 8B (r ≥ .99, max ≤ 2.5, agree ≥ .99) → unlocks the cloud ladder; fail → debug, no ladder | pending | — |
