# Independent analyzer for B8' CONFIRM (Qwen3-8B)

Written only from the three files in `in/spec/`. No project code was read or imported.

    python -I reimpl_analyzer.py RUN_DIR OUT_JSON     # exit 0: report written; exit 2: run refused, no report
    python -I selftest.py                             # checks; needs ../in and reports/

Needs numpy, pandas and scipy.

| Fixture | r* | Status | Primary label | Registry | Rung-0 anchor passes | Secondaries passed (all carry a claim) |
|---|---|---|---|---|---|---|
| fx_A | 0 | read | not confirmed | failed | no (same rows as primary) | none |
| fx_B | 1 | read | rung-dependent | failed | yes | none |
| fx_C | 1 | read | confirmed | passed | yes | system - user, own - merged, own - filler |
| fx_D | 1 | instrument failed, not read | none | none | not reported | not reported |
| fx_E | -1 | read | confirmed | passed | yes | own - filler |

The planted control is ok in all five. No report has a `note`.

`selftest.py` checks the interval against a separate elementary calculation, Holm on one worked case, each report's key set against contract section 7, invariance to row order, seven refusal cases, and the label branches that no fixture reaches (reversed, LD-only, `note`).

Choices made where the spec was open are in `AMBIGUITIES.md`.
