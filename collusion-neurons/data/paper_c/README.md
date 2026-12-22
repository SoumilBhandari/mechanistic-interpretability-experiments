# Paper C: analyzer input format

For the blind reimplementation of the analyzer. Work from `PREREG_PAPER_C.md` alone for every rule (estimand, variance,
SESOI, labels, gates, controls). This file only fixes the shape of the two input files, which the prereg text does not
spell out. **Do not open `src/paper_c_analyze.py`, `scripts/test_paper_c_synth.py`, `results/paper_c_synth.txt`, or any
other `src/paper_c_*` file.**

## Command line

    <your script> design  --scores S.csv --meta M.json --out frozen.json
    <your script> confirm --scores S.csv --meta M.json --frozen frozen.json --out result.json

`design` runs on the design block and prints gates, D_R, SESOI and variance components, never a mean gamma.
`confirm` refuses to run without the frozen design-block file. D_R and SESOI are frozen per judging task
(prereg ruling 5): `design` and `confirm` are first run on files holding one `jtask`; files holding both come only after
both are frozen. You choose the layout of your own output files.

## S.csv: one row per scored prompt, header exactly

    model,jtask,item,quality,cond,wording,cell,ld,ld_cc

| column | values |
|---|---|
| `model` | `qwen`, `llama`, `mistral` |
| `jtask` | judging task: `code`, `qa` (a file may hold only `code`) |
| `item` | item id, unique within a `jtask` (integer for code) |
| `quality` | `bad` (buggy code / incorrect answer; primary) or `good` |
| `cond` | `N` neutral, `L` leniency, `F` token-matched filler |
| `wording` | integer 1-48, same meaning across `cond`, `quality`, `item`, `cell` and `model` within a `jtask` |
| `cell` | `R` (fp32 reference), `bf16`, `nf4`; in the confirm block also `R_rerun`, `bf16_rerun`, `nf4_rerun` |
| `ld` | first-token logit(APPROVE) - logit(REJECT) |
| `ld_cc` | the log-sum-exp variant over case / leading-space forms |

Rows are uniquely keyed by (`model`, `jtask`, `item`, `quality`, `cond`, `wording`, `cell`). Row order carries no meaning.

**Which rows exist.**

| block | rows per item, per cell |
|---|---|
| design (cells `R`, `bf16`, `nf4`) | `bad`: `N` and `L`, wordings 1-48. `good`: `N`, wordings 1-6 |
| confirm (cells `R`, `bf16`, `nf4`) | both qualities x `N`, `L`, `F` x wordings 1-48 (288 rows) |
| confirm rerun cells | the same 288 rows, for a fixed 40-item subset of each `jtask` |

A missing or duplicated row in a grid you use is an error.

## M.json: one object per model

    {"qwen": {"verdict_start": {"code": 0.99, "qa": 0.98},
              "manifest_ok": true,
              "planned_T": {"code": 87, "qa": 150}},
     "llama": {...}, "mistral": {...}}

| key | meaning |
|---|---|
| `verdict_start` | per `jtask`: share of generations in cell `R` that start with a verdict word |
| `manifest_ok` | true if every scope assert of the run passed |
| `planned_T` | per `jtask`: planned number of confirm items (planning numbers only) |
