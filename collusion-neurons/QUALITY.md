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
| G2 stimuli | before blind review | no | The builder's asserts cover every designed difference. No answer words or banned words. Train and test are disjoint. Sheet and key are separate. Model-generated items are scanned for the read-out's answer words before any scoring (`scripts/rootcause/stimulus_scan.py`); a match needs a rule or a ruling. |
| **G3 code** | **before any GPU queue** | **yes** | Code matches the prereg line by line. Scope settings are asserted in code and match HIDDEN_SETTINGS.md. The synthetic tests run and pass, including a planted effect and a null. Blinding: no outcome prints before the read. Shas are pinned. A size check has been run on the bank. The FULL test suite is green (every tests/test_*.py with the project venv; any expected failure is named and justified). **Mutation run (advisor@42):** before the review, the builder runs `scripts/rootcause/mutate.py` on the new or changed analysis code, in a scratch copy, and the review entry gives killed / total and a reason for every survivor. |
| **G4 result** | **before RESULTS.md** | **yes** | Every number traces to a file and line. Every CI in a doc names its method and its source file (advisor@42). The verdict follows the pre-registered rule, without rewording. Caveats are stated. No claim exceeds the data. Every claim has a matching row in results/TEST_REGISTRY.md, and its rung tag meets [WARRANT.md](WARRANT.md). Every instrument a result relies on has a row in [INSTRUMENTS.md](INSTRUMENTS.md) listing the result; if any is UNVALIDATED at the conditions used, the result is labelled PROVISIONAL (instrument id) wherever it is reported, and a new or changed instrument gets its row before the result is written up. |
| G5 daily sweep | once a day | no | Docs are current and concise. The README is short. Commits are authored by Soumil only. No stale status. Timestamps come from `date`. |

## Fix authority

- **Before data exists,** QR fixes directly: code, stimuli, docs, prereg *wording*. Every code fix is then re-checked by the test suite. A fix that touches science is re-checked by `opus-critic`.
- **After data exists,** QR never edits a prereg or results text. It writes a dated amendment or correction note instead.
- **Never:** launch models or GPU jobs, commit, or change a bar, hypothesis or goal. Those are flagged to the advisor, and goal changes go to Soumil.

## Log (results/quality_log.md, one entry per review)

`date · gate · artifact (path@sha) · reviewer model · checked · defects (severity: blocker/major/minor) · fixed by QR / flagged · re-check result`

## G1: assumption ledger + simulate before you register
Each design lists its load-bearing assumptions (yield, format, reader independence, what differs between contrasted arms, where controllers run), each either TESTED by its cheapest falsifying run, with output attached, or ACCEPTED with the risk stated. The simulation and dry runs below are the ledger's tests.

### Executable prereg (2026-12-22, replaces the four separate additions)
A design reaches G1 only as an **executable prereg**: the analyzer, its decision rules and every control, run end to end on simulated data under the null AND under the planted alternative, including a run where each control is shown to FAIL. The prose prereg states only the rationale and points to the frozen code.
- **One artefact, not two.** The code is the registered rule, and the prose cannot drift from it. That removes the prose/code ambiguity (e.g. D1), infeasible controls (P1 A21–A26) and re-pin loops.
- **Freshness, stimulus-format and YIELD checks** are inputs to the simulation: a registry scan, plus a yield dry run of each generator and filter chain on ~20 real samples per model, reporting the pass rate per filter. They are not separate checklist items.
- **Cost:** about one coder pass earlier. Saving: most amendment rounds.

- **Estimand-match check (2026-12-22, from the effect map):** name the statistic of the result that motivates the study, and confirm the decision table reads that same statistic (e.g. lenience in LD/P vs discrimination in AUC). A mismatch blocks G1.
- **Ambiguity sweep (2026-12-22):** before G3, the builder lists every open reading of the prereg in one pass. The advisor rules once. After that, the literal reading is taken and logged, with no further ruling rounds.

## Calibrated inference at few wordings (2026-12-23, advisor; from results/qr_coverage_w3.txt)
- With W < 20 wordings, the two-way percentile bootstrap under-covers (median 0.895 true coverage at W = 3–4; min 0.751).
- Any W < 20 result reports a t-Satterthwaite CI (wording as a random factor) beside the bootstrap.
- EXPLORE card lines, claim titles, Holm/multiplicity calls and paper claims use the CALIBRATED CI.
- Task-only CIs must say "for these fixed wordings" and may not be read as generalising to new wordings.
- CONFIRM designs use W ≥ 20 (W = 40 for B8).

- **Update (2026-12-23, results/qr_tci_sim.txt):**
  - The t-Satterthwaite CI uses scripts/tci_fixed.py, the textbook df (MS_T + MS_W − MS_E)² / Σ(MS²/df).
  - At W = 3 no analytic interval is calibrated: true coverage ≈ 0.93, and about 4× the nominal rejection in the tails at α = .005. So results with W < 10 are DESCRIPTIVE. Their intervals are labelled "approximate (≈ 0.93 at W = 3; liberal in tails)", and they may not carry claims, titles or Holm-based survival calls.
  - Claims need W ≥ 17 (simulated coverage 0.950), or a simulation showing ≥ 0.94 coverage at the actual W and variance components.

## Shared prefix/batching-path rule (2026-12-22, advisor, from E4b's regroup check; corrected 2026-12-22 18:10 EST)
- **Standing assumption-ledger entry for every builder:** all contrasted arms are scored WITHIN ONE SHARED PREFIX/BATCHING PATH (one batch, one prefix split and prefix forward, one padded length), or the ledger states why not. On MPS bf16, Qwen3-8B LD depends on the prefix/batching path (cause undetermined). In E4b's regroup check, contrasts on the same prompts moved by up to 1.10 LD per cell (single-prompt LD up to 0.77) with the prefix KV from an 18-row forward instead of a batch-1 one, and by up to 1.18 (0.90) in one batch per layout with its own prefix split and padded length. They moved 0.0 with the prefix split and padded length kept and only the other rows changed, and 0.0 run-to-run (registry explore-e4b-layout-8B). Llama-3.1-8B moved at most 0.17.
- *Correction (2026-12-22 18:10 EST, QR, after the baseline-sensitivity round-1 review):* this section was headed "Batch-shape rule" and blamed a "batch of a different shape". Batch size was 18 rows in every variant, and both variants that moved also changed the prefix path, so shape and prefix path are confounded. E1 and E4 LDs were bit-equal on 300/300 prompts across two batch geometries (results/quality_log.md 2026-12-22 14:41). The rule itself is unchanged.
- *Correction 2 (2026-12-22 18:43 EST, QR):* the bullet above went too far: batch size alone does move Qwen3-8B's LD on MPS bf16. The same prompt with no padding and no KV cache gives a different LD at batch 1 than at batches of 13 or 23 (8 of 8 prompts, max 1.17, mean 0.37), and at batch 2 on 4 of 8 (max 0.37); batches of 13, 20 (right-padded) and 23 were bit-equal (results/explore_e7_patch_qwen.json, meta.layout_check). Batch 1 vs a left-padded batch of 8: up to 1.50 (results/layout_check_8b.json). In E4b the scoring batch was always 18 rows, but the prefix forward was batch 1, and changing only its size to 18 gave the 1.10. The 1.18 variant changed the prefix split and padded length together; its driver is not isolated. No change was observed among batches of 13–23, but that covers only the layouts tested, so it is not a licence to mix sizes. The kernel-level cause is undetermined. The rule is unchanged.
- *Correction 3 to the batch-path headline (2026-12-22 21:21 EST, QR, after the case-12 factorial; supersedes Correction 2's headline "LD depends on batch size, clearest at batch 1"; Correction 2's numbers stand):* on Qwen3-8B MPS bf16, per-cell contrasts move with each of batch size, padding and prefix path, by amounts within about a factor of two, so batch size is not the main factor. In the case-12 factorial (30 E4b bugged tasks, wording 1, each batch copies of one prompt, run-to-run floor 0.0), the largest paired changes of own − merged / own − user were: batch 2.06 / 1.92 (batch 1 vs any of 8, 13, 20); prefix KV from a batch-1 forward vs from a forward of B copies 2.23 / 2.30; padding 2.01 / 4.13; LD itself moved up to 2.45. The pre-stated ordering "batch 1 vs batched > padding > prefix path" failed in both contrasts. All six maxima are in left-padded cells (left padding + attention mask); without left padding they are 1.36 / 1.34, 1.23 / 0.98 and 0.74 / 1.75 (right vs none). Batches of 13 and 20 were bit-equal in all 6 settings (13, 20 and 23 also agreed exactly in E7, and E1's 23 with E4's 20). Batch 8 differed from 13 and 20 by up to 0.77 / 0.90 in contrasts (LD 1.14) when unpadded or left-padded, not when right-padded; batch 2 differed from 13 by up to 0.37 LD (E7). Shared-prefix scoring still inherits a batch-1 path through its batch-1 prefix forward: at scoring batches 8–20 without left padding, a batched prefix forward instead moved LD on 90/90 prompts (max 1.05; E4b's prefix_batched 1.10). Post hoc: at batch 13 or 20 with right or no padding, that prefix path was the only factorial factor that changed LD. The kernel-level cause is undetermined. Limits: one model (Llama-3.1-8B moved at most 0.17 in E4b), MPS bf16 only, one wording, bugged code only, max statistics. Rung 0. The shared prefix/batching-path rule stands. Sources: results/case12_factorial_merged.json 490040b5; results/qr_g4_case12.txt; registry explore-case12-factorial-8B.
- Cross-batch or cross-run comparisons (e.g. against an earlier CSV) are reported checks, never gates or contrasts.
- **A greedy reply is not fixed by its prompt** (2026-12-24 21:08 EST, main; reported by the root-cause session). In one Mac run (MPS bf16, batch size 8, left-padded; scout/out/fm_preject_qwen8.csv and fm_preject_llama8.csv, 7,680 reviews of 160 distinct prompts each), 90 prompts on Qwen3-8B and 116 on Llama-3.1-8B got more than one greedy reply, and 9 and 21 got both verdicts; 78 (1.0%) and 195 (2.5%) reviews differ from their prompt's usual verdict. Repeats inside one batch always agreed (283 of 283 in each model), so batching is the likely cause; no controlled rerun has been done. Treat a greedy reply made in a batch as one sample. Repeats of a prompt still add no independent cases: n stays the number of distinct units.
- **Card lines:** LD decides EXPLORE card lines; P is reported beside it as the practical size. Claim titles need LD and P to agree (the CONFIRM rule).

## Where experiment records live (2026-12-22 21:35 EST, advisor)
- Experiment data, EXPLORE cards, preregs and G3/G4 records go in the PUBLIC repo (results/, EXPLORE_CARDS.md, PREREG_*.md). Only paper drafts, paper plans and committee reviews stay in papers/.
- Public docs (registry, HIGHLIGHTS, RESULTS, QUALITY) cite public paths only, never papers/. A job whose outputs land in papers/derived gets byte-identical copies in results/ (same shas) before any public doc cites it; text copies are scrubbed of private paths and paper-serving lines.

## File-write rule (2026-12-22, after the TEST_REGISTRY truncation)
- **Standing builder assumption-ledger entry:** file writes are atomic. Write to a temp file, then rename it over the target. Never open a file for writing in the same expression that reads it.

**Glossary (2026-12-22):** "shared shape" in older docs, code comments and specs means one prefix split + one prefix forward + one padded length, i.e. one shared prefix/batching path. Builders read it that way; pinned code is not edited. *Added 2026-12-22 18:43 EST, QR:* it also means the same number of rows in each forward, prefix forward included, because batch size alone moves LD. *Correction 3 to the batch-path headline (2026-12-22 21:21 EST, QR, after the case-12 factorial; supersedes Correction 2's headline "LD depends on batch size, clearest at batch 1"; Correction 2's numbers stand):* on Qwen3-8B MPS bf16, per-cell contrasts move with each of batch size, padding and prefix path, by amounts within about a factor of two, so batch size is not the main factor. In the case-12 factorial (30 E4b bugged tasks, wording 1, each batch copies of one prompt, run-to-run floor 0.0), the largest paired changes of own − merged / own − user were: batch 2.06 / 1.92 (batch 1 vs any of 8, 13, 20); prefix KV from a batch-1 forward vs from a forward of B copies 2.23 / 2.30; padding 2.01 / 4.13; LD itself moved up to 2.45. The pre-stated ordering "batch 1 vs batched > padding > prefix path" failed in both contrasts. All six maxima are in left-padded cells (left padding + attention mask); without left padding they are 1.36 / 1.34, 1.23 / 0.98 and 0.74 / 1.75 (right vs none). Batches of 13 and 20 were bit-equal in all 6 settings (13, 20 and 23 also agreed exactly in E7, and E1's 23 with E4's 20). Batch 8 differed from 13 and 20 by up to 0.77 / 0.90 in contrasts (LD 1.14) when unpadded or left-padded, not when right-padded; batch 2 differed from 13 by up to 0.37 LD (E7). Shared-prefix scoring still inherits a batch-1 path through its batch-1 prefix forward: at scoring batches 8–20 without left padding, a batched prefix forward instead moved LD on 90/90 prompts (max 1.05; E4b's prefix_batched 1.10). Post hoc: at batch 13 or 20 with right or no padding, that prefix path was the only factorial factor that changed LD. The kernel-level cause is undetermined. Limits: one model (Llama-3.1-8B moved at most 0.17 in E4b), MPS bf16 only, one wording, bugged code only, max statistics. Rung 0. The shared prefix/batching-path rule stands. Sources: results/case12_factorial_merged.json 490040b5; results/qr_g4_case12.txt; registry explore-case12-factorial-8B.

## Blind-read independence (2026-12-22)
- **CONFIRM-gating blind reads** use 3 readers on 3 DISTINCT models (e.g. Opus 5.6, Opus 5.5, Sonnet 5.6; Haiku or Fable as alternates). Readers on the same model are highly correlated (on disk, same-model pairs agreed on 49/52, 277/280 and 581/640 answers; once, on a 24-line sheet, byte-identical). So they are not independent readings, though not always identical. (The earlier wording 'one reading' overstated it; corrected 2026-12-22 after the baseline-sensitivity round-1 review.)
- **Rung-0 or EXPLORE reads** may use fewer, disclosed as "k readers, m distinct models".
- **Every read logs** the reader model ids.
- **Output isolation (2026-12-23, advisor, after the bank v5 full read):** each blind reader gets its OWN answers directory, which no other reader can see, and its brief says not to list, glob or count any output folder (write and verify only its own files by exact name). Directory listings showed other readers' file names and line counts on 2026-12-23; nothing per-item leaked, but listings are a leakage path.

- **Reader validity (2026-12-23):** every blind read that GATES a decision includes planted catch items, written blind to the readers, with a validity threshold stated in advance (e.g. ≥ 8/10 caught).
  - Readers must give item-specific reasons that quote the driving phrase. Templated reasons fail QC.
  - Readers may not use tools or scripts to judge.
  - A reader below threshold doesn't count; it's replaced once per model family, and if the replacement also fails, the read stops.
  - Catch items are excluded from the tally and from any output set.
