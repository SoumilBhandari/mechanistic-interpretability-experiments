# Delta run loop, from first principles (advisor, 2026-12-22)

## Goals, in order
1. **Never lose or duplicate work.**
2. **Minimise wall time to results.**
3. **Survive login-node reboots and dropped connections without a human.**
4. **Stop on anything unexpected.**

## The facts that drive the design
- **The interactive A40 queue** starts in minutes but caps each job at 1 h, and allows ONE job per user per partition, running or queued.
- **The batch A40 queue** has 2-day limits, but our fair-share is low (0.13), so waits run 10+ h.
- **Login nodes** can reboot (today: 13:00–16:00 CST) and have no GPU. A controller there is a single point of failure.
- **The runner** already checkpoints and resumes (exit 75 + resume line). Model load is ~1–2 min per chunk, so overhead is ~5–8%.

## Design
1. **Parallelise inside one job.** Request 2 GPUs in ONE interactive job and run 8B and 4B at the same time, one model per GPU, each with its own checkpoint. Wall time falls from ~7.5 h of chunks to ~4.5 h, at the same GPU-h charge. *Check first:* the interactive partition's max GPUs per job (`sacctmgr show qos`, or `scontrol show partition gpuA40x4-interactive`).
2. **Use the whole hour.** Set `--max-minutes ≈ limit − (load + save margin)`, measured from chunk 1's log (likely 52–54 min).
3. **The controller does not live on the login node.** In order of preference:
   - **(a) `scrontab`**, if Delta supports it: a tiny CPU-partition cron job every ~5 min. If no job is queued or running, the last chunk ended on a planned stop, and caps remain, it submits the next chunk; otherwise it does nothing or writes REPORT. It survives reboots and needs no human connection.
   - **(b) A Mac-side watcher** over ssh, if (a) isn't available. It needs a live authenticated master, so it still depends on Soumil's Duo when the master dies. Use it as a fallback only, and tell Soumil when it needs him.
   - **(c) In-job self-submission** doesn't work here: the successor would make 2 jobs at once and break the 1-job limit.
4. **State lives on shared storage** (`$W/state/p1_loop.json`): chunk count, last exit, last resume line, caps used. Every decision reads and writes it atomically, and every controller run is idempotent.
5. **Guards are unchanged:**
   - only an exact planned stop continues; anything else writes REPORT and stops;
   - caps: ≤ 7/5 chunks and ≤ 8 h per model;
   - the batch jobs are cancelled.
6. **Speed beyond P1:** the same scrontab controller can feed any chunked Delta work later (Paper C, B8′ CONFIRM) with no human in the loop.

## Checks the first time Soumil is logged in
1. `scrontab -l` (supported?)
2. `scontrol show partition gpuA40x4-interactive` (max GPUs, MaxTime)
3. `sacct -j <chunk1> -o JobID,State,ExitCode,Elapsed` (what chunk 1 did)

## Check results (QR G3, 2026-12-22, read-only on Delta)
- **(a) is not available.** `scrontab` reports that it is disabled on this cluster (ScronParameters unset). The user has no CPU account either (only bkfk-delta-gpu). Login-node crontab is refused by PAM. So **(b), the Mac `--tick` watcher, is the controller.** A login-node reboot kills its ssh master, and reconnecting needs Soumil's Duo.
- **Interactive partition:** MaxTime 1 h, MaxNodes 4, gpua40x4intqos MaxJobsPU = MaxSubmitPU = 1, no per-user TRES cap. 2 GPUs per job are allowed, but the two steps have not yet been seen to run concurrently, so `INTERACTIVE_MAX_GPUS=1` for now.
- **Chunk 1 (25601892):** FAILED 75:0, a planned stop after block 12/20 of group 36/180. Elapsed 3,107 s: 87 s of setup before the step, 3,020 s of step, and about 2 s from the checkpoint save to the end. The rate is 83 s/group, so 8B needs about 6 chunks (cap 7).
