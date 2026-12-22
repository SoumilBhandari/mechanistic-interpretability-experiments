# Quality review (adopted 2026-12-21, Soumil)

The quality reviewer (QR) is Opus 5.5 (`quality-reviewer`), with `quality-reviewer-56` as fallback. It audits the *craft* of the work; the critic (Opus 5.6, `opus-critic`) attacks the *science*. QR covers everything produced: the advisor's, the main session's and every agent's.

## Roles

| Role | Agent |
|---|---|
| Literature search and reading | Haiku |
| Design and reasoning | Fable |
| Code | `sonnet-coder` (5.6), fallback `sonnet-coder-55` |
| Scientific critique | `opus-critic` (5.6), fallback `opus-critic-55` |
| Quality review and fixes | `quality-reviewer` (5.5), fallback `quality-reviewer-56` |
| Orchestration | advisor |
| GPU queue and commits | main |

## Gates

| Gate | When | Blocks? | Checks |
|---|---|---|---|
| G1 design | before a prereg or design is committed | no (fix or flag) | A scope block states every setting in HIDDEN_SETTINGS.md (thinking mode, template, system prompt, dtype, answer ids, decoding, model revision). Every bar is computable and has a defined direction. Families and multiplicity are stated. Power has a source. Nothing contradicts an earlier amendment. Under one page. |
| G2 stimuli | before blind review | no | The builder's asserts cover every designed difference. No answer words or banned words. Train and test are disjoint. Sheet and key are separate. |
| **G3 code** | **before any GPU queue** | **yes** | Code matches the prereg line by line. Scope settings are asserted in code and match HIDDEN_SETTINGS.md. The synthetic tests run and pass, including a planted effect and a null. Blinding: no outcome prints before the read. Shas are pinned. A size check has been run on the bank. |
| **G4 result** | **before RESULTS.md** | **yes** | Every number traces to a file and line. The verdict follows the pre-registered rule, without rewording. Caveats are stated. No claim exceeds the data. Every claim has a matching row in results/TEST_REGISTRY.md, and its rung tag meets [WARRANT.md](WARRANT.md). |
| G5 daily sweep | once a day | no | Docs are current and concise. The README is short. Commits are authored by Soumil only. No stale status. Timestamps come from `date`. |

## Fix authority

- **Before data exists,** QR fixes directly: code, stimuli, docs, prereg *wording*. Every code fix is then re-checked by the test suite. A fix that touches science is re-checked by `opus-critic`.
- **After data exists,** QR never edits a prereg or results text. It writes a dated amendment or correction note instead.
- **Never:** launch models or GPU jobs, commit, or change a bar, hypothesis or goal. Those are flagged to the advisor, and goal changes go to Soumil.

## Log (results/quality_log.md, one entry per review)

`date · gate · artifact (path@sha) · reviewer model · checked · defects (severity: blocker/major/minor) · fixed by QR / flagged · re-check result`

## G1: simulate before you register (2026-12-22, replaces the four separate additions)
A design reaches G1 only as an **executable prereg**: the analyzer, its decision rules and every control, run end to end on simulated data under the null AND under the planted alternative, including a run where each control is shown to FAIL. The prose prereg states only the rationale and points to the frozen code.
- **One artefact, not two.** The code is the registered rule, and the prose cannot drift from it. That removes the prose/code ambiguity (e.g. D1), infeasible controls (P1 A21–A26) and re-pin loops.
- **Freshness, stimulus-format and YIELD checks** are inputs to the simulation: a registry scan, plus a yield dry run of each generator and filter chain on ~20 real samples per model, reporting the pass rate per filter. They are not separate checklist items.
- **Cost:** about one coder pass earlier. Saving: most amendment rounds.

## Blind-read independence (2026-12-22)
- **CONFIRM-gating blind reads** use 3 readers on 3 DISTINCT models (e.g. Opus 5.6, Opus 5.5, Sonnet 5.6; Haiku or Fable as alternates). One model is deterministic on the same sheet, so two readers on one model are one reading.
- **Rung-0 or EXPLORE reads** may use fewer, disclosed as "k readers, m distinct models".
- **Every read logs** the reader model ids.
