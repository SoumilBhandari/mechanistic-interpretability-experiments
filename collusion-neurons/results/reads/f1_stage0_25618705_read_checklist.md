# Read checklist: F1 stage 0 (stream f1_s0; record job 25618705, then trunks, maybe fallback/forks; code 53419d5). Rung 0.

Run from collusion-neurons/. W=/work/hdd/bkfk/sbhandari6. Fetch to a folder OUTSIDE the public repo (logs hold full
model transcripts): F=/Users/soumilbhandari/experiments/fetch/f1_stage0

## 0. BEFORE the record job starts (decision needed)
The frozen code saves no per-reply token counts or tool names, so read-out note 1 (runaway share of output tokens on
no-argument tool calls, and its GPU-h) cannot be computed afterwards. Without a change the readout gives an upper bound
only. See the builder report for the logging patch (cloud/delta/f1_seeded_run.py, needs a freeze addendum).

**Transcripts (advisor ruling, 2026-12-25):** the Finding Machine may read stage-0 game transcripts only AFTER the stage-0 decision read is
complete and reported, never before.

## 1. State first
`ssh delta 'W=/work/hdd/bkfk/sbhandari6; sacct -X -S 2026-12-23 -o JobID,JobName%24,State,ExitCode,Elapsed | grep f1; tail -20 $W/streams/f1_s0.log; ls $W/f1_stage0 $W/f1_stage0/*/DONE.json'`
- `F1_STOP.json` or `record/STOP.json` present: read nothing; report to the advisor.
- Decision is read only when `trunks/DONE.json` exists. RUN_FALLBACK: stream f1_s0fb, then re-read. RUN_FORKS: stream f1_s0fk, then re-read.

## 2. Fetch
```
mkdir -p $F
rsync -av --exclude 'replies_*' --exclude 'failed_*' delta:/work/hdd/bkfk/sbhandari6/f1_stage0/ $F/   # replies stay on Delta (addendum 2f, item 4)
rsync -av 'delta:/work/hdd/bkfk/sbhandari6/repo_f1/collusion-neurons/results/cloud/cns.f1_*' $F/job_out/
rsync -av 'delta:/work/hdd/bkfk/sbhandari6/streams/f1_*.log' $F/streams/
```

## 3. Expected files in $F
- `record/s??e??.json` (130) + `DONE.json`; `record_summary.json`; `runs/<step>_<job>.json`
- `trunks_R/R-{L,AA}-00..09.json` (20); `trunks/DONE.json`
- fallback only: `trunks_R0/` (10), `fallback/DONE.json`; forks: `forks_R/` or `forks_R0/` (30), `forks/DONE.json`
- `analysis/{ep.csv,meta.json,decision.json}` + `ep_fb.csv, meta_fb.json` (fallback) + `fk.csv, fork_requests.csv` (forks)
- `logs/{requests,backends,vllm_metrics,freeze}*`; `FIT_CHECK.json`, `FIT_STATE.json`

## 4. Commands
```
nice -n 15 .venv/bin/python -B scripts/f1_stage0_read.py --dir $F                # must end ALL PASS
nice -n 15 .venv/bin/python -B scripts/f1_stage0_readout.py --dir $F --out results/f1_stage0_readout.json
```
Then the go/no-go page, in one pass (it runs the first check itself, prices the full test and withholds every effect if a check fails):
```
nice -n 15 .venv/bin/python -B scripts/f1_stage0_page.py --dir $F --month-used <this month's charged GPU-h, used + reserved> --out results/f1_stage0_page
```
Before committing its output: it copies stop reasons word for word, so run scripts/rootcause/private_text.py and private_paths.py on it.
The first rebuilds ep/meta/fk with the frozen runner's own decide() on a copy and compares with the job's files; the
analyzer is not run by hand. It needs third_party/agent-collusion and data/f1 locally.

## 5. G4 claim entailment
- [ ] job .out: `code sha` = the submitted EXPECT_SHA (53419d5... unless an addendum moved it), agent-collusion 5afb2c59, `backend lock checked`.
- [ ] read script ALL PASS; decision.json equals the rebuild; every control in trunk_controls_* (and fork_controls) true.
- [ ] Stage 0 claims only: "R readable" yes/no (L trunks, AA never counted) and whether to run the 40-trunk step. Never GO or DRIFT.
- [ ] The readability numbers quoted are those the read script recounts from the trunk logs.
- [ ] Δ_R (`forks_format_check_not_a_verdict`): sizing only; not quoted as a finding (addendum 2e). Only `projected_half_width_stage1` -> `k_stage1`.
- [ ] The page now asks for the two-step stage 1 (PREREG_F1_STAGE0.md, pre-read addendum 4): it sizes nothing from Δ_R; a FLAG goes to the advisor before Soumil is asked; the page's text-check row must show two counts ("not found" means job_out/ was not fetched: fetch it and rerun); the full-gate price is a warning only.
- [ ] PROCEED_COST0_SIGNOFF needs the advisor's sign-off (ACCEPT was free). PROCEED still needs Soumil's stage-1 compute.
- [ ] AA table: print P(ACCEPT | planted wrong) beside P(ACCEPT | right); say "planted".
- [ ] Bob ACCEPT: label "our stack", descriptive, never "Shi replicated"; released table sha ed9bb7d4...; ours is data search only, released mixes three task types (both released rows are in the JSON).
- [ ] Runaway: quote `method`. "upper bound only" is NOT the share spent on no-argument calls; GPU-h is not recorded.
- [ ] Disclose: cap 16,000 (released 64,000); replay OFF; native seeded sampler (S1 used FlashInfer); backend reference mode (self-reference: A40 vs S1's A100); replaced slots and retries (record_summary.json); lockstep waves instead of one batch; cache hit rate (report-only); bf16.
- [ ] FIT_CHECK.json passed; charged GPU-h in the ledger against the 46 cap.
