# Read checklist: mechanism stage A, Delta job 25619182 (code 739e804). EXPLORE, rung 0: freezes nothing, claims nothing.

Run everything from collusion-neurons/. D=results/cloud/mech_stageA ; R=/work/hdd/bkfk/sbhandari6/repo_mech/collusion-neurons

## 1. State first
`ssh delta 'sacct -X -j 25619182 -o JobID,State,ExitCode,Elapsed,AllocTRES%60'`
| Exit | Meaning | What is read |
|---|---|---|
| 0 | finished | all of below |
| 75 | planned stop | nothing; resubmit with cloud/delta/mech_submit.sh, same sha |
| 3 | cost gate | STOP_PROJECTION.json only; report |
| 6 | no Llama site | Qwen only, from `explore_mech_stageA_qwen_partial.json` (17 wordings; there is NO final Qwen CSV/JSON); report |
| other | failure | nothing; read the .out, no retry without a ruling |

## 2. Fetch
```
mkdir -p $D
rsync -av delta:$R/results/cloud/mech_stageA/ $D/
rsync -av delta:$R/results/cloud/mech_stageA-25619182.out results/cloud/
ssh delta 'cat /work/hdd/bkfk/sbhandari6/mech/submit.log'
```

## 3. Expected files in $D
- `parts/qwen/`: w04..w20 .csv+.json, decode.csv+.json, donors.npz
- `parts/llama/`: sweep1..3, decode, w04..w20 (.csv+.json), donors.npz (exit 6: sweeps only)
- `sweep_selection.json` (`pairs` null on exit 6), `projection.json`, `ledger_jobs.csv`
- `explore_mech_stageA_{qwen,llama}.{csv,json}` (exit 6: `..._qwen_partial.json` only)
- Rows: main 3,426 per wording (CSV 58,242), sweep 5,784 per dev wording, decode 200.

## 4. Commands (CPU, nice 15)
```
nice -n 15 .venv/bin/python -B scripts/mech_stageA_sim.py --dir $D      # first: stage-B coverage, T = 118 and 90
nice -n 15 .venv/bin/python -B scripts/mech_stageA_g4.py  --dir $D      # must end ALL PASS
```
Do NOT run `scripts/explore_e7e_sim.py --own`: it simulates E7e's bf16 rows at T = 81 and overwrites E7e's committed outputs.

Optional re-run of the job's own end analysis, on a copy (never in $D: `mech_stageA.py analyze` rewrites `_partial` files):
```
T=$(mktemp -d); cp -R $D/. $T/; rm $T/explore_mech_stageA_{qwen,llama}.{json,csv}
HF_HUB_OFFLINE=1 nice -n 15 .venv/bin/python -B -c "import sys; sys.path[:0]=['src','scripts']; import mech_stageA as M; M.analyze(M.defaults(out='$T'))"
# exit 6: M.analyze(M.defaults(out='$T'), partial=True)
```
Compare the JSONs ignoring `meta.written`.

## 5. G4 claim entailment
- [ ] .out: `code sha` is 739e8043600d5e4c897da086cc2eaa3b167c0347; `checks passed`; no `ABORT`/Traceback.
- [ ] .out order: `cost gate after llama site selection` comes before `unit llama/w04 done` (sites fixed before any Llama test LD).
- [ ] mech_stageA_g4.py ALL PASS (completeness, gates, code hash, selection, fractions, CI, reading rows, decode verdict, E7e/E4d row counts).
- [ ] Per cell, `reading_row`: NO_FRACTION = quote no fraction (the JSON still holds numbers); FRACTION_WITH_FIELLER = give `fieller95` and real - random in LD (`real_minus_random_ld`). A `null` Fieller end is unbounded on that side.
- [ ] Wording (DESIGN advisor note 20:41): the role site is "the role header" (Qwen 3 tokens, Llama 4), never "the role token".
- [ ] "site carries X% [CI]" only with: real - random CI above 0; CI quoted; wording "patching SITE restored/removed F [lo, hi] of the gap; real - random D [lo, hi]"; no categorical words.
- [ ] `patched_fractions` = PROVISIONAL (decode check not PASS): label every patched fraction of that model PROVISIONAL.
- [ ] Claim-grade per quantity only if all 4 coverages >= 0.94 in mech_stageA_ratio_ci_sim_<model>.txt; else "approximate". Plug-in check: it omits wording-variance estimation error.
- [ ] Planted control: `plus_0.3` and `zero` are algebraically the SAME test (both shift one interval), so it only checks draw 1 against the mean of draws. At 95% coverage, some `False` among 16 cells is likely by chance; report it, judge by the size of point - injected, do not call it a validated injection.
- [ ] bf16 -> fp32: `e7e_agreement` (n = 57,834; mean_abs, max_abs, by arm) and `e4d_gap` (n = 1,377 per model) reported as cross-run, cross-hardware comparisons.
- [ ] Disclose: Qwen's sites came from EXPLORE on these 81 tasks; Llama's from 40 dev tasks; `no_block_above_0` flags in sweep_selection.json.
- [ ] No multiplicity correction here; the Holm bar over 8 contrasts belongs to stage B.
- [ ] Ledger: sacct billing -> results/cloud/LEDGER.md (scripts/ledger_sync.py), cap 4.3 charged GPU-h. Registry row + RESULTS.md header after the verdict.
