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

## G1 additions (2026-12-22, from INEFFICIENCIES.md)
- **Control feasibility:** every registered control has been run on synthetic data, shown it can FAIL, and accepted by the analyzer's input shape.
- **Freshness:** a registry scan shows whether any item or wording was used before. The rung ceiling is stated at G1, not discovered later.
- **Generation-based stimuli:** 5 raw generations per model are sampled before the eligibility rules are written.
- **Lit-driven bet changes:** an Opus full-text verify pass is done first.
