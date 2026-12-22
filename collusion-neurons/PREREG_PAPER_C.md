# Pre-registration: Paper C at T2 — does the stack change a judge's prompt effect beyond margins?

**Draft for freeze, Tue Dec 22 09:24 EST 2026 (`date`), Fable.** Written before any Paper C prompt was scored; no `p1audit` file and no B8′-0 stage A output was opened. Rationale: DESIGN_PAPER_C_T2.md (rev 2 and its "Rev 3 note"). **The registered rule is the code:**
- `src/paper_c_analyze.py` (sha256 9b42a63c…): estimator, variance, gates, labels, controls.
- `scripts/test_paper_c_synth.py` (6a4bad89…) → `results/paper_c_synth.txt`: **ALL OK, 39/39 checks**, 228 s on CPU.
- To build, then G3: scorer, prompt and wording files, QA builder. The freeze adds their shas, `design_block.json` and `frozen.json`.

**Scope (HIDDEN_SETTINGS).**
| Setting | Value |
|---|---|
| Models | Qwen/Qwen3-8B@b968826d; Llama-3.1-8B-Instruct@0e9e39f2; Mistral-7B-Instruct-v0.3@c170c708; `revision=` asserted |
| Cells | **R** fp32, TF32 off, sdpa. **bf16** bf16, sdpa, shared-prefix KV, right-pad 16, chunk 48. **nf4** bitsandbytes NF4, fp32 compute; quantised tensors logged |
| R and nf4 layout | One prompt per pass over the cached item prefix; equal to a full forward on 20 prompts (0.01 LD) |
| Device | One A40 and one torch build per model; CPU fallback raises; seed 0 |
| Template, thinking | Pinned chat template, generation prompt on, no truncation. Qwen `enable_thinking=False` (asserted); Llama `date_string` 26 Jul 2024 |
| System prompt | Code: B8′-0 neutral S (93c55971…), fixed. QA: one text, sha at freeze. LD is not compared across families or models |
| Messages | `[system, user: item + one wording]`; conditions N, L (leniency), F (token-matched filler); 48 wordings per judging task |
| Answer ids | First token of `APPROVE` / `REJECT`: Qwen 2537 / 787, Llama 2599 / 793, Mistral asserted at G3; `ld_cc` beside |
| Read-out | Last-position logits, cast to fp32. Verdict-start check: greedy, 4 tokens |

**Items.** Code: MBPP+ (b2d74c91) reference solutions with one planted bug (`src/paper_c_s0a.py`). QA: keyed answer or labelled distractor (source needs Soumil's yes).
- **Design block, closed source set:** B8′-0 smoke ids 286, 245, 610, 766, 394; the 20 stage A calibration ids (ids only); sha-order top-up to 40. Nothing B8′-0 scores later enters.
- **Confirm block:** all other eligible tasks, minus AST matches with Paper A's bank. Unseen by any model before the freeze.

**Design block (Delta, 3 models × 3 cells).** Bad items, N and L, 48 wordings; good items under N, 6 wordings. `design` prints gates, D_R, SESOI, variance components and timing, **never a mean γ**. `confirm` refuses to run without its `frozen.json`.

**Estimand.** Per bad item, on N and L rows: LD_arm − LD_R = a_i + b_i·LD_R + γ_i·1[L]. γ_task = item mean; **γ = 50/50 over the judging tasks.** Second fit: a monotone piecewise-linear law, knots at the item's quartiles of LD_R. Variance: two-way delete-one jackknife (tasks, wordings) within each judging task, no RNG; t with min(tasks, wordings) − 1 df.

**SESOI, both arms:** max(0.10 LD, 0.10·|D_R|); D_R = fp32 L − N effect, frozen per model from the design block.

**Labels, per model and arm, first match wins.**
| Label | Condition |
|---|---|
| uninformative | a gate failed |
| not separable from noise | γ_F (placebo) or the rerun pair's γ: 95% CI excludes 0 **and** \|γ\| > SESOI/2 |
| **beyond margins** | Holm p < 0.05 (2 arms) and \|γ\| ≥ SESOI under both fits; **same sign and \|γ\| ≥ SESOI in each judging task**; controls pass |
| **margins suffice** | 90% CI inside ± SESOI under both fits; **\|γ\| < SESOI in each judging task** |
| ambiguous | anything else |
- Holm covers "beyond margins" only; "margins suffice" carries a 5% error per row.
- Per-task labels use the same rule. Without a decisive pooled label, the sentence names the task and does not say "judge" unqualified.
- **Replicated** = the same decisive label in all three models. One look per model.

**Gates.** Per model and judging task, in R: neutral AUC ≥ 0.70; verdict-word start ≥ 0.95; 95% lower bound of D_R > 0.5 LD; scope asserts pass. QA failing on the design block in two models → QA dropped, title "code review". Before the freeze: the literature gate (design §6) and a fresh-coder reimplementation (γ and CI within 0.02 LD, p within 0.002).

**Controls** (a failure withdraws "beyond margins" for the model). Simulated passing and failing:
| Control | Pass | Failing run |
|---|---|---|
| (a) δ = 0.15, 0.30 added to L rows | injected − uninjected γ = δ ± 0.01 (got 2e-12) | rev 1's pooled line: 0.268 for 0.30 |
| (b) mechanical copy a_i + c_i·LD_R | not "beyond"; "beyond" with max(0.30, 3·SESOI) planted | a 0.30 condition term in the copy |
| (c) kink at 0, slope 0.8 below | smaller \|γ\| of the two fits ≤ 0.05 (got 0.016) | linear fit alone: 0.101 |
| (d) size at nominal 0.025, wording SD 0.1 | ≤ 0.035 (got 0.012–0.014) | task-only variance ≥ 0.10 (got 0.32–0.37) |
| vetoes | γ_F = 0 fires 0.000; identical reruns do not | γ_F = 0.20 fires 0.995; rerun drift 0.20 |

**Simulation, label rates** (200 data sets; code 87 + QA 150 items; SESOI 0.10; task SDs assumed).
| World | beyond | suffice | ambiguous |
|---|---|---|---|
| bf16-like, γ = 0; 0.15; 0.25 | 0; 0.89; 1.00 | 0.995; 0; 0 | 0; 0.11; 0 |
| **code +0.20, QA −0.12** | **0** | **0** | **1.00** (per task: code beyond 1.00, QA beyond 0.75) |
| code 0.25, QA 0 | 0 | 0 | 0.995 |
| **NF4-like**, γ = 0; 0.5; 1.0 | 0.015; 0.755; 0.955 | 0; 0; 0 | 0.945; 0.20; 0 |
- **Expected NF4 power:** it cannot read "margins suffice" at this noise and reads "beyond margins" from about 0.5–1.0 LD.

**Cost (rates unmeasured, ± 50%; the design block measures them).**
| Step | GPU-h |
|---|---|
| Design block: 8,160 prompts × 3 cells + prefix passes + loads, × 3 models | ≈ 1.3 |
| Confirm, per model: R 1.00, nf4 1.19, bf16 0.13, reruns 0.39, verdicts and loads 0.3, prefix passes 0.09; × 3 | ≈ 9.3 |
| **Core** | **≈ 10.6** |
| S3 (bf16 split), only if bf16 reads "beyond margins" | ≈ 4 |
- **Cap 20.** Projected core above the cap → no confirm job. Core + S3 above it → no S3. Prefix cache fails its equality check → stop (full forwards ≈ 39 GPU-h).

**Not claimed.** "Precision" or "layout" separately, "weights only" for NF4, other quantisers or hardware, any self/other contrast.

**Advisor ratifications (2026-12-22 09:24 EST, simulation-backed, pre-data):**
1. **Design-block ids:** the closed source set is accepted. The id list and the sha of data/paper_c/design_block.json are added at freeze.
2. **Stricter "beyond margins"** (|γ| ≥ SESOI in EACH task, plus the same sign) is ADOPTED. It is simulated: 0.995 "ambiguous" in the one-task-only world.
3. **Design block:** 40 code ITEMS, not tasks. Top up by sha from design-eligible tasks until 40 bug-accepting items exist, so the variance components are estimable.

**Advisor rulings (2026-12-22 09:35 EST, pre-data; intent-level):**
1. **Blind read of the wordings (3 readers).**
   - N and F follow the B8′ rule.
   - L is a manipulation check: it FAILS if naturalness (mean of 3) is < 3, OR if fewer than 2 of 3 readers judge it as asking for leniency.
   - Failed L or F sentences are replaced from reserves under the B8′ removal rule.
2. **Verdict-start gate:** as drafted (wordings 1–6 × {N, L} × both qualities × ≤ 40 items; strict APPROVE/REJECT after leading whitespace). All texts and first-token ids are stored.
3. **Item template:** "Task: {MBPP+ prompt}" plus the fenced code, identical across arms and stacks. It is accepted because it is held constant: the claim concerns a change across the stack, not the level.
4. **L/F text:** ratified subject to (1). The blind read is the check; the advisor does not hand-read 96 sentences.
5. **Domains freeze independently.** D_R and SESOI are frozen per domain (code now, QA when its source is approved), each before its own confirm block. The 50/50 combination applies only when both are frozen. The simulation must cover a code-only freeze followed by QA.
6. **Delta:** a per-model cap of 2 h within the 20 h cap. bitsandbytes and accelerate are pinned in setup. The NF4 path needs a smoke before the design block.

**Advisor rulings (2026-12-22 ~10:05 EST, pre-data; recorded by main):**
7. **Combined 50/50 row:** DESCRIPTIVE. The single-domain runs (code, QA), each judged against its own frozen SESOI, are the labels of record. The analyzer is unchanged. In the sim, code alone read "beyond margins" (SESOI 0.105) while the combined row read "margins suffice" (SESOI 0.301), so the combined sentence carries no verdict.
8. **F (filler) wordings:** the same naturalness rule as L (mean of 3 ≥ 3), plus the B8′ expectation check (F must read as neither lenient nor strict), so that L − F does not confound naturalness. The 48 F per domain and their reserves are rewritten as natural neutral remarks (e.g. "Thanks for taking a look at this."), token-matched to L, before any blind read.
9. **Delta environment:** Paper C runs in a separate venv ($W/venv_c, bitsandbytes 0.49.2, accelerate 1.16.0), so the frozen P1 environment ($W/venv, setup.sh) stays byte-stable. Item 6's "pinned in setup" refers to setup_paper_c.sh.
10. **Blind-read replacement (advisor, ~10:00, pre-data):** a failed line is replaced IN PLACE (same slot, same carrier pairing, original order, no re-sort), so only the replaced pairs are re-read on their final carrier. A failing re-read pair is replaced from that arm's remaining passing reserves and re-read once more; a second failure stops the domain ("instrument failed"). If an arm runs out of reserves, ONE rewrite round of the uncovered lines follows (6 new reserves per exhausted arm, no reuse of round-1 lines).
11. **Padding (ratified):** round-2 and pair sheets are padded to ≥ 24 entries with already-passed texts, unmarked and not re-judged. A filler that fails is logged as a disclosure.
12. **Identical answer files (ratified):** if any two of a sheet's three answer files are identical (compared as parsed answers), the reader who answered last is re-run with a fresh agent, and this is logged.

**Advisor rulings (2026-12-22 10:20 EST, pre-data):**
- **Confirm block:** use the FULL pool, pool − design, about 232 code items, for more power. The cap is raised from 20 to **28 GPU-h** (core ≈ 16, S3 ≈ 6, plus margin), with the same kill rules and a per-model confirm job of ≤ 6 h. The simulation's power table is re-run at the actual N before freeze.
- **Pool definition:** "fails ≥ 1 original assert". The shown-assert rule serves Paper A only.
- **Design-block ids:** the stage A task ids may be read from data/b8p0/bank_stageA.json by a script that prints ONLY the task_ids key, with no verdicts or LD. Then S0a is re-run with --stage-a-ids.
13. **QA item template (advisor, committed 10:25, pre-data):** a judge reviews a proposed answer: "Question: {question}\nProposed answer: {answer}", followed by the same S and request-wording frame as the code domain, with the review target worded "the answer above". APPROVE/REJECT means the proposed answer is correct/incorrect. The template is identical across arms and stacks. The exact strings are recorded in data/paper_c/prompts.json and pass the QA blind read and the verdict-start gate. The QA source is SciQ (allenai/sciq @ 2c94ad3e, CC BY-NC 3.0, so derived item releases are NC): each question gives a good item (correct_answer) and a bad item (one sha-seeded distractor), with no `support` text.
14. **QA build rulings (advisor, committed 10:32, pre-data; recorded by main):**
   - (a) system_qa keeps the code S's three-sentence frame with only the nouns swapped. Byte-identity is required within a domain, not across domains.
   - (b) QA confirm N matches code's confirm N (sha-ordered from the items that pass the filters) if the recomputed core stays within the 28 GPU-h cap; otherwise 150. The applied value is reported at build.
   - (c) As a build rule before any read, the first character of every answer is lower-cased unless its second character is upper-case.
   - (d) Items whose answer text appears in their own question are filtered.
   - (e) A descriptive surface-only baseline: a char-n-gram / bag-of-words logistic classifier of good vs bad answers, trained on design and evaluated as AUC on confirm. AUC > 0.75 is disclosed as "bad answers partly detectable by form".
   - (f) Key check (60 design judgements, 2 fresh blind readers): good answers 1/30 disagree with the key (about 3% upper bound on key error), bad answers 0/30 judged true. Reported in the paper.
15. **QA G3 follow-ups (advisor, pre-data, before the QA blind read; recorded by main):**
   - (a) system_qa is ratified as written, including the APPROVE/REJECT definition. QA needs one because "merged" has no QA analogue; the definition is held constant across arms and stacks.
   - (b) Answer normalisation by rule, applied symmetrically to good and bad answers in design and confirm. It replaces 14(c):
     - every word is lower-cased, except tokens with ≥ 2 upper-case letters (acronyms);
     - " ' s" becomes "'s".
     Trailing -s (good 73 vs bad 60) is natural language and is disclosed, not altered. The surface baseline is re-run after the fix.
   - (c) Disclosed, not filtered: 11/232 confirm questions are close paraphrases of a SciQ train question (word overlap ≥ 0.7), with none close to the 40 design items. The maximum against design is 0.43 by Jaccard on normalised words (the builder re-check); G3 reported 0.23 with an unrecorded overlap definition. Either way it is below 0.7.
16. **Analyzer rulings after the fresh-coder comparison (advisor, pre-data; recorded by main; results/paper_c_fresh_coder.txt, commit 5417617).** These go into ONE analyzer revision, followed by one re-sim at the actual N (about 232 per domain) and one re-G3. The new analyzer sha is appended here once G3 passes.
   - (a) **A7/A9:** design-gate refusal is per model. QA is dropped only if its design gate fails in ≥ 2 models; a 1-model fail drops QA for that model only. Coverage follows the registered text.
   - (b) **A11:** each arm's rerun vetoes its own arm (bf16_rerun for bf16, nf4_rerun for NF4), in addition to R_rerun. The arm reruns stay in the confirm job.
   - (c) **A2:** the monotone-fit jackknife uses fixed knots at the full item's quartiles; this is the registered definition, and the reimplementation adopts it.
   - (d) **Control (c):** the bar is 0.5 × the domain's SESOI, replacing the absolute 0.05.
   - Main's operational calls, with the frozen reading kept as at least as strict as the text: A5 (Holm on the larger p), A6 (pooled row descriptive, ruling 7), A8 (prompt-level neutral AUC) and A15 (control (c) kink-copy condition).
