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

## QA item files (`items_qa_design.json`, `items_qa_confirm.json`)

**Licence: CC BY-NC 3.0.** The questions and answers come from SciQ (`allenai/sciq`, revision
`2c94ad3e1aafab77146f384e23536f97a4849815`). The item files and key-check sheets hold that text, so any release of them,
or of items derived from them, is **non-commercial (NC)** and must attribute SciQ. JSON has no comments: the licence is
the `source` key at the top of each item file.

Built by `src/paper_c_qa.py build` (deterministic, no model). Design = 40 questions from `train`; confirm = 232 (code's
confirm N before the AST drop, while the projected core cost fits the 28 GPU-h cap; else 150) from `validation` + `test`,
none of whose questions occurs in `train`. Each item has `item` (string id, `sciq-` + 16 hex of
sha256 of the question), `good` (keyed answer) and `bad` (one shipped distractor picked by sha), both as
`Question: ...` / `Proposed answer: ...`. All text has whitespace runs collapsed and invisible format characters
(SciQ's U+200B) removed; Answer text (not the question) is normalised the same way in good and bad, design and confirm (ruling 15(b)): every word
is lower-cased unless it has two or more upper-case letters (acronyms, kept exactly), and `' s` / `’ s` becomes `'s`.
Words with one capital are lowered too, so `pH` ships as `ph`. Questions with either answer's words in them are dropped.
No support text.

**Disclosed, not altered:**
- Answers ending in -s (confirm, 232 each): good 73, bad 60. This is natural language (ruling 15(b)).
- 11 of 232 confirm questions are close paraphrases of a SciQ train question (word overlap >= 0.7); none is close to
  the 40 design items. Ruling 15(c) gives a maximum of 0.23 against design; its overlap definition is not recorded, and
  plain Jaccard on normalised words gives 11 (matching) and a maximum of 0.43 against design.

`qa_surface_baseline.json` (descriptive): a character-n-gram logistic classifier of good vs bad from the answer text
alone, trained on design, AUC on confirm; flagged if above 0.75. `difficulty` (design only) is null until there are
design-block scores. Filter counts: `qa_filter_log.json`.

The committed key-check sheets and answers were read on the first design set (commit bb87dc8). One item was later dropped
by the answer-in-question filter; its replacement (sciq-3dde2babefced00b) was read by 2 fresh readers on one-item
sheets, both versions agreeing with the key (`qa_key_check_answers_c.json`; totals good 1/31 disagree, bad 0/31).
`build` never overwrites the sheets.

Key check: give `qa_key_check_sheet.json` (40 entries) and `qa_key_check_sheet_b.json` (20 entries) each to a reader
that has not seen the other sheet, the item files or `qa_key_check_key.json`; then
`src/paper_c_qa.py keycheck ANSWERS.json ...`. Disagreement on good items estimates the key error rate (it also
includes the reader's own errors).
