# Advisor playbook (living; updated after every verdict)

The advisor's job is to maximise true, publishable discoveries per GPU-hour by keeping main's queue full of the right jobs and free of errors.

## Before sending main any job
1. Its prereg or amendment is committed, and the git time precedes the job.
2. It passed G3 (QUALITY.md).
3. It has a decision rule saying what each outcome switches on or off.
4. It is the highest-value job available: compare P(changes the plan) × value ÷ GPU-hours against the queue.

## Before telling Soumil a result
1. Read the primary file myself, never a summary.
2. Apply the pre-registered rule word for word.
3. Check the claim against every cell (the "filler above neutral" lesson).
4. State the evidence grade and what would overturn it.

## Recurring errors (append when one recurs; each gets a guard)

| Error | Guard |
|---|---|
| Timestamps typed by hand ran ahead of the clock | Stamp from `date` only. |
| Claim overstated beyond the cells ("generic peer distrust") | Rule 3 above. |
| Manipulation check assumed a direction (v4) | Every check must be direction-agnostic. |
| Outcome printed before the read (s1 log breach) | G3 blinding check. |
| Citation misread (2611.39412 scale order; Shi 94% vs 66%) | Numbers are verified against the paper text before use. |
| Bar narrower than the control's own CI (order control) | G1 checks that every bar is achievable at the planned n. |

## Improvement loop
- After each verdict, add a 3-line retro to ADVISOR.md: what we predicted, what happened, what to change.
- Weekly, score the forecasts (Brier) and the defects caught per gate in results/quality_log.md. Where most defects originate, add a check upstream.
- Keep the queue at least 6 GPU-hours deep with gated jobs, so the GPU never idles waiting for thinking.

### Retro: QR sweep 1 (2026-12-21)
- **Predicted:** a few stale-doc defects. **Found:** 4 major prereg defects that I had written or approved.
  - H3's rate bar caps power at ~0.5. This is the same defect Amendment 2 fixed for H1; I didn't propagate the fix.
  - H1's kill row was still on E1 after the primary moved to E1′.
  - Holm sidedness undefined.
  - Both preregs over one page.
- **Change (new guards):** when an amendment changes a primary or a bar, grep every H row for the same pattern and propagate the change in the same amendment. Every Holm family states its sidedness.
| Gate on items saturated at floor/ceiling (D3, v4) | G1: report neutral-margin saturation per bank before any gate is set |

## Idle-time pipeline (Soumil, 2026-12-21): GPU time is never thinking-idle
A new cycle starts whenever a GPU job starts or lands and no cycle is running. Each cycle:
1. **Read (Haiku):** a full-text sweep of one topic from the rotation below. Findings are appended to LIT_REVIEW_DEEP.md with verified numbers.
2. **Generate (Fable):** 3–5 new experiment ideas from the sweep and our data, each with its claim, behaviour gate, cheapest test, GPU-hours and novelty. Appended to IDEAS.md.
3. **Triage (opus-critic):** kill or rank each idea (P(main) × 1/cost). Survivors enter the BACKLOG.md queue.
4. **QR:** a G5 check on what the cycle wrote.

**Topic rotation** (add a topic when a cycle surfaces one):
- signal-detection / criterion shifts in LLM judges;
- reactance in LLMs;
- base vs instruct model diffing for social behaviour;
- multi-agent reciprocity;
- evaluation-awareness confounds;
- cross-family replication methods;
- steering-reliability critiques.

**Rule:** a cycle never queues GPU work directly. Ideas reach the GPU only through prereg → G1 → G3.
| Spec chains `check; run`, so a failed guard falls through (32B shasum) | G3: every guard in a spec ends with `|| exit 1`; grep the queue for bare `;` after checks |
