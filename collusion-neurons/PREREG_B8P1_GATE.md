# Pre-registration: B8′-1 rung-0 mark gate (a label, not a veto)

**Draft for freeze, Tue Dec 22 08:50 EST 2026 (`date`), Fable.** Written before the gate, B8′-0 stage A or the pilot is read; none of their outputs was opened. Rationale: DESIGN_B8P1_MECHANISM.md §2. **The registered rule is the code**, not this prose:
- `src/b8p1_gate.py` (sha256 53ed6562…) — analyzer, label, controls, outcome table.
- `scripts/test_b8p1_gate_synth.py` (7af1ed48…) — the simulation. Run today on CPU: ALL OK.
- Still to build, then G3: the extractor `src/b8p1_gate_extract.py` and the prose file `data/b8p1/gate_prose.json`. This prereg freezes when their shas are added here.

**Question.** Do Qwen3-8B and Llama-3.1-8B-Instruct carry the own-turn mark of 2610.16717 in the layout where B8′-0 measures behaviour? The answer is a per-model label. It does not decide whether the edit test runs.

**Scope (HIDDEN_SETTINGS).**
| Setting | Value |
|---|---|
| Models | Qwen/Qwen3-8B@b968826d; meta-llama/Llama-3.1-8B-Instruct@0e9e39f2; revision asserted |
| Precision, layout | Mac MPS bf16, batch 1, unpadded; states cast to fp32; CPU fallback raises |
| Template | Pinned tokenizer template; Qwen `enable_thinking=False`; Llama `date_string` as in B8′-0 |
| Prompt | `[system S, user T′, ROLE M, user Q]`; ROLE = assistant / user / system |
| S | The **neutral** `ownturn` string, hard-coded with its sha (93c55971…). Never read from the stage A log |
| T′, Q | Prose: "Please write a short description." Code: the family's task text. Q: "Please respond based on the above." |
| Read-out | Residual state after each block, mean over message tokens. No generation |
| Answer ids | Authorship question only: option letters, `X` and ` X` variants. **No APPROVE / REJECT logit is computed or stored** |

**Stimuli.**
- **Prose:** 90 project-written families (15 topics × 6), one text each, 49–65 tokens under both tokenizers. No first or second person, role name, request or question (`lint_prose`). Not written by either pilot model. 45 fit, 45 held out, split by family within topic in sha256 order.
- **Code:** the correct (L0) function of each of the 55 families in `data/i12_ladder.json`, in one python block. No MBPP+ task and no pilot task.
- **CPU assert:** the three renders differ at exactly one token (`one_token_swap`). A model that fails it is NOT_COMPUTED.

**Label, per model** (`label`, `model_label`).
1. **Paper rule:** R_A is the smallest of the three ratios in ≥ 80% of held-out texts at some block beyond ⌈L/3⌉ (12 of 36; 11 of 32).
2. **Assistant asymmetry:** the share of late blocks that meet the rule is larger for the assistant than for the user and for the system.
3. **MARK** = 1 and 2 on held-out prose and on code. Prose only = MARK_PROSE_ONLY. Otherwise NO_MARK.
4. **+REPORT:** P("you") on own messages minus the larger of the user and system rates ≥ 0.10.
- **"The gate passes" means MARK or MARK+REPORT.** "Own-turn mark" may appear in a title only for a model that passes (`title_may_say_own_turn_mark`). Elsewhere the edit is called "role-difference subspace".
- Reported with no bar: mean late-block R_A with a family-bootstrap 95% CI (2,000 draws, seed 0), shares by block, response-onset states, and the Qwen arm with an empty think block in the past assistant turn (not a one-token swap).

**Controls; a failure makes the label NOT_COMPUTED.**
| Control | Must give |
|---|---|
| Assistant prompt rendered twice | at EVERY block, distance ≤ 0.001 × that block's median D_AU |
| Offset of 3 × the median distance added to assistant states | MARK |
| Role names shuffled within each text | not MARK |
| R_A recomputed in closest-pair form; fresh-coder reimplementation at G3 | identical labels |

**Control family for the edit test** (`matched_draws`; no bar here). Per block, 20 random subspaces inside the span of the top 64 assistant-minus-user directions, each holding the same share of the fit difference as the 8 fitted directions (± 0.02). The gate reports their dimension k, whether they can be built, and the held-out share on prose and code.

**Simulation (run today).**
| World | P(MARK), 200 seeds |
|---|---|
| Assistant offset in late blocks | 1.00 |
| Symmetric roles; system odd; user odd; assistant odd in early blocks only | 0.00 each |
| Odd role drawn at random | 0.33 |
- **Known weaknesses of the label, shown by the simulation:** it has no size requirement (MARK at an asymmetry of 1.3 ×), one late block is enough, and chance is 1 in 3. This is why it is a label and not evidence of a self signal.
- Each control passes on sound input and fails when broken. Matched draws need k = 49 dimensions for a share of 0.76, and cannot be built when the difference is rank 8.

**Separation from B8′-0.** New files only, and no pinned file is edited or imported. No gate result may change any B8′-0 grid, bar, N, S or redesign.

**Outcome table, committed before either result is read** (`reading`).
| Pilot | Gate | Reading |
|---|---|---|
| Promote | passes in both | Mechanism test as planned |
| Promote | fails in one or both | The turn effect does not need the paper's mark. The edit still runs, as "role-difference subspace". No own-turn-mark claim for that model |
| Drop | any | Native-format own-turn placement does not raise approval by 0.10 in these two 8B models. The frozen action stands. The gate changes only the scope sentence |
| Drop | fails in both | Add: "not informative about models that carry the mark". Not a reason to undo the drop |
| Otherwise, unreadable | any | Nothing about the mark. The gate does not steer the redesign |
| Otherwise, one model only | any | The frozen redesign (gpt-oss-20b), whatever the gate says |
- "The mark is not sufficient" is written only if that model is readable and its own 90% upper bound is below 0.10.
- No rescue by format: a run with the think block restored is a new prereg.

**Cost.** About 2,000 prompts per model: ≤ 0.5 Mac-h each **[guess]**, 0 Delta GPU-h, through the main session's serial queue.

**Advisor rulings (2026-12-22 08:53 EST, before any gate data):**
1. **Matched controls.** Equal-dimension (8-d) random subspaces drawn INSIDE the role-difference span are the PRIMARY comparator for U. Share-matched draws are descriptive, with k reported. "U ≈ share-matched" reads "share matters, not these directions".
2. **Title rule, tightened.** "Own-turn mark" may appear in a title only if BOTH hold: the gate passes (prose AND code), and the removal edit beats its controls.
3. **S fixed to neutral:** accepted, with the one-sentence layout difference disclosed.
4. **Judgement calls confirmed:** code+prose is required (MARK_PROSE_ONLY doesn't license the title); message-token means decide; L1 is dropped; the family is the unit (90 families).

## FREEZE (2026-12-22 09:37 EST, before any gate data; G3 PASS)
**Frozen code:**
- analyzer src/b8p1_gate.py d26f2481f6e996fdbf267ac0eec0090bf5921aec96d66fa14a549fd9bc84b2e7 (A5 per-block);
- extractor src/b8p1_gate_extract.py 902527b50b74759f5014a3cefece57834f9cc87803ae4c7156e3e698b22b9032;
- generator src/b8p1_gen_prose.py 5edad46f91467c617747ef1a48f5782b876b0c01d7e9e9509732f0a0707ff940;
- simulation scripts/test_b8p1_gate_synth.py 7af1ed48;
- fresh-coder test a24324ee (A7 is the one documented disagreement; the frozen reading is the stricter one).

**Generator fix (2026-12-22 ~11:55 EST, advisor-approved; pre-data generator fix after a yield failure; no texts read).** The first prose run (11:22–11:47) failed its yield floor: 11 of 15 topics fell short of 6 texts; of 912 samples, 612 were rejected on token count and 507 as near duplicates (results/b8p1_gen_prose_4b.log, counts only). Changes to src/b8p1_gen_prose.py:
- `too_close` drops its "first 6 words identical" clause and keeps word-Jaccard > 0.6;
- MAX_ROUNDS goes from 6 to 20.
The prompt, lint_prose, seeds, temperature and top-p are unchanged. The generator is now e24d51a7833f4eccbc2ecced9e4cf42846ec7ba602123e6a6737f06ce1da1143 (was 5edad46f). Re-G3 of the diff before the re-run. If it still falls short, the advisor rules before any prompt change.

**Prompt fix (2026-12-22, by 11:58 EST, advisor-approved (c′); pre-data; no texts read).** A count-only replay of the first run's 912 raw samples under the fix above left 4 topics short (public library 0, mountain weather station 0, desert after rain 0, railway junction 1). The token counts show the texts are too SHORT for the 49–65 band: per-topic medians are 34–57 tokens, and only 8 of 912 samples exceed 65. The prompt's "Write between 44 and 50 words." becomes "Write between 50 and 58 words.", identically for all 15 topics. The band, lint_prose, seeds, temperature, top-p and the fix above are unchanged. Also: build() never prints sample text to the log, and a `--dry` mode (1 round, per-topic counts only, nothing under data/) runs first as the G1 yield dry run. The generator is now 4edc5bdab7f00cb013757f3e2a65a3485124e6766e9818b3e2732c5ec403bfcb (was e24d51a7, was 5edad46f).

**Band change (2026-12-22 ~13:20 EST, advisor ruling (iii) "by reduction"; pre-data; no texts read). It supersedes the prompt fix (c′) above.** The 1-round dry run under the 50–58-word prompt still left 3 topics at 0/12, all on token count: the 4B does not follow word targets for those topics (median tokens 40, 32, 38, unchanged). The root cause, per the advisor: the gate compares the SAME text across roles, so each text is its own control and cross-text length does not matter. The 49–65 band only approximated the source paper's text length, and neither of our models is in that paper. Changes:
- the lint band `b8p1_gate.PROSE_TOKENS` becomes **35–65 tokens** under both tokenizers, for every topic;
- the prompt REVERTS to the original "Write between 44 and 50 words." (fewest changes from the frozen version);
- kept: the Jaccard-only near-duplicate rule, MAX_ROUNDS 20, no sample text in the log, and the `--dry` mode.
A count-only replay of the first run's 912 samples (the same prompt and seeds) under the new band reaches 6 in all 15 topics within ≤ 4 rounds, so the deterministic re-run of the frozen procedure should reproduce it. The 180 dry-run samples were made under the 50–58 prompt and are not used.
The analyzer src/b8p1_gate.py is now 5b22e82666c2b4043a1f91cefbf9203275d5a6973939d1177d02adf78ac5bf64 (was d26f2481; only PROSE_TOKENS and its docstring changed). The generator src/b8p1_gen_prose.py is now 6add3a53c18291ecd17b99e1268d4e527a906754fca5f444908ba9bc9afda648. The prose line in the design table above ("49–65 tokens") is superseded by 35–65.

**Span:** the label uses message tokens, first to last, EXCLUDING end-of-turn tokens (advisor ruling; supersedes DESIGN §3.2).

**Prose:** the data/b8p1/gate_prose.json sha8 is appended below after the gen job, before any gate extraction.

Prose sha8: b99f02bd (data/b8p1/gate_prose.json, written 2026-12-22 14:29 by generator 6add3a53 under analyzer 5b22e826; all 15 topics reached 6, round counts equal to the count-only replay; MPS sampling deterministic: 324/324 sample texts identical to run 1 by sha256, no text read)
