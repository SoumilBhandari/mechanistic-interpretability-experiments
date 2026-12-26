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
3. **Triage (opus-critic):** kill or rank each idea (P(target venue) × 1/cost). Survivors enter the BACKLOG.md queue.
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
| Haiku sweeps returned abstract-level only (cycles 2–3) | Read prompts must require fetching arxiv.org/html/<id> (or curl the HTML to scratch and grep); an abstract-only entry counts as UNVERIFIED and is re-read before any prereg cites it |
| Unstated scope setting (all results non-thinking; nobody said so) | G1 needs a scope block and G3 asserts it; HIDDEN_SETTINGS.md is the single source |

## Mac compute lane (36 GB RAM, 14 cores, ~142 GB free disk, one serial GPU queue)
- **Role:** the fast-iteration lane, where cycle time matters more than scale. It runs pilots, gates, smoke tests, timing, the layout and port checks, every 4B/8B first read, and anything under ~2 h. The cloud takes ladders, full nulls, 32B bf16 and mechanism grids.
- **Throughput rules:**
  - One model resident at a time. Peak RAM stays under 70%, with swap checked before and after each job (the swap-stall lesson).
  - Prefix caching and grouped scoring are the default (0.13 s/prompt at 8B).
  - CPU-only jobs (analysis, power sims, builders, blind checks) run *alongside* the GPU job, since they don't contend for the GPU.
  - If the mlx4b comparison shows MLX matches torch and is faster, MLX becomes the default for 4B/8B scoring. That needs a G3 equivalence bar first.
  - The queue is kept ≥ 6 h deep with gated jobs, and long jobs checkpoint.
- **Disk budget (142 GB free):** models plus transcoder layers compete for space. Every download needs Soumil's OK and a stated size, and cache cleanup is proposed, never done unasked.

## Deliberate compute (Soumil, 2026-12-21): abundance is not a reason
Before any cloud job, the advisor writes five lines into its spec:
1. **Decision:** which belief or plan it changes, and P(it changes).
2. **Outcome map:** what each result switches on or off, fixed before submission.
3. **Cheaper route:** why the Mac, an existing CSV, or a smaller n can't answer it.
4. **Cost:** GPU-h and queue class, plus a kill criterion (stop early if X).
5. **Ledger line:** an entry in results/cloud/LEDGER.md with job id, GPU-h, decision, outcome and value realised.

Weekly, the advisor scores realised value per GPU-h from the ledger, and cuts the job classes that changed nothing.

## Model use at the highest level
- **Two keys on anything that becomes binding** (prereg, freeze, RESULTS): opus-critic (5.6, science) plus quality-reviewer (5.5, craft). Different models, different blind spots.
- **High-stakes designs** (a headline-deciding prereg, the cloud ladder) get two independent critics, compared blind; disagreements go to the advisor.
- **Haiku reads; numbers are verified at G1** by full-text grep before any prereg cites them.
- **Fable designs; it never self-reviews.** Sonnet codes; it never self-gates.
- **The critic's post-hoc checks are exploratory and labelled (†).** Its scripts move to src/posthoc/ before any number is cited.
| Null that permutes below the bootstrap cluster level (P1 A10, my error) → anti-conservative calibration | G1/G3: every calibration null preserves all variance components the CI resamples; size is checked under non-zero wording SD |

## Portfolio rule (Soumil, 2026-12-21: no tunnel vision)
- BETS.md keeps at least 5 live bets with independent failure modes, split 80% core bet (the paper) and 20% other bets.
- Every check-in reviews the board.
- Each day, one idle-pipeline idea gets a de-risk test.
- Bets are promoted or killed only on their pre-stated criteria.
- Side findings (quantisation, layout, plea-as-evidence) are bets in their own right, not footnotes.
- **Paper review panel:** docs/audits/REVIEW_COMMITTEE.md and scripts/workflows/paper-review-committee.js run before any draft leaves. A draft needs a senior-reviewer overall score of at least 6/10 (marginal pass) and 0 untraced numbers.
| Cross-unit AUC: ΔAUC across different items or families reads a varying criterion shift as "loss" (found 3× independently: ladder A8, P1 A14, D3 A8) | G1: any ΔAUC is unit-centred inside each bootstrap draw; power includes varying-shift worlds |
| Amending a prereg in a way that overrides a rule Soumil set (P1 A15 vs the cloud rule) | Before any amendment, check ORCHESTRATION and CLOUD_PLAN for Soumil-owned rules; anything that changes one goes to Soumil first |
| Centring alone turns scale compression (saturated LD) into a false "loss" (P1 freeze critic F1, real v4 data) | Every centred ΔAUC "loss" also needs the raw ΔAUC CI < 0 |

## Paper triage (Soumil, 2026-12-22)
1. **Triage at every outcome.** When an experiment ends, is killed or is degraded, triage it at once: which portfolio paper (A–E), which tier (T1–T5, or appendix, or post), and what the next tier needs. Send that to the paper-plan session, which updates its private plan.
2. **Papers stay private.** Paper drafts, plans and committee reviews live ONLY in `collusion-neurons/papers/`: gitignored, with its own private repo. Never put them in the public repo.

## Daily inefficiency review (Soumil, 2026-12-22)
Every day, write a dated entry in INEFFICIENCIES.md: each inefficiency with its cost, root cause, systematic fix and owner. Apply the fixes to QUALITY.md, the playbook or the templates the same day. Quote G4 wording when summarising results; never paraphrase a result into a stronger claim.

## Rule on intent, not mechanism (2026-12-22)
State the goal and the constraints of a control or a claim. The designer chooses the mechanism and proves it in simulation; I then ratify or reject it. I write no untested mechanism into a prereg.

## Ledger use (after the baseline-sensitivity blind test, 2026-12-22)
The ledger's value is in EXECUTING each assumption's cheapest falsifying test: dry runs, simulations, format and yield samples. Model reviewers reading the ledger as a checklist did not find failures better, and became more lenient (0.31 vs 0.51 flag rate). Long, prereg-heavy designs on untested questions are a red flag: 14 of 15 failed. Explore cheaply first.

## Paper presentation and submission (Soumil, 2026-12-22)
- **Presentation gate (every paper, before "ready"):**
  - hand-built venue LaTeX, not a converter dump, with BibTeX, booktabs tables and no internal tags in the body;
  - every page rendered and inspected;
  - an independent reviewer passes it against strong venue papers.
- **Narrative:**
  - a one-sentence thesis, then an outline approved by Soumil before prose;
  - sections grouped by lesson, not by chronology;
  - each section says why it matters and what it showed.
- **Figures:**
  - 3–5 figures that carry the argument, with a Fig. 1 that tells the story;
  - vector, consistent style, CIs shown, self-contained captions;
  - inspected at print size.
- **Submission:**
  - once all gates pass, start prep immediately: venue and deadline (from a private calendar), the anonymised template, the checklist, the supplement, the package;
  - Soumil does the final submit.

## Proposing jobs and writing rulings (2026-12-22 review)
- **Every proposed job starts with a 3-line feasibility check:** context length, memory, and wall time from MEASURED rates. Propose only after that.
- **Rulings quote numbers per condition and aggregation level.** No summary adjectives ("comparable", "small", "close to noise") unless a test licenses them.

## First-principles rules (2026-12-23 synthesis; see INEFFICIENCIES R1–R5, P1–P2)
1. **Instrument before result:** no result rests on an instrument that hasn't been validated (INSTRUMENTS.md). If it does, it's labelled PROVISIONAL.
2. **Claim = quote:** use the G4 sentence verbatim, or a statistic with its scale, CI, scope and rung. The banned words need a named licensing test.
3. **Path + sha or it doesn't exist:** verify before citing, and copy frozen definitions verbatim.
4. **Three lines before any proposal:** the decision served, how the number transfers, measured feasibility.
5. **CPU-first:** nothing goes to a GPU queue that could have failed on CPU.
6. **Attention follows allocation:** flagship > A > C > D. Paper sessions report in batches.
7. **One ruling round per study per day.** A second round is logged with its cause.

## Claim rules from the 2026-12-23 claim audit (docs/audits/ADVISOR_CLAIM_AUDIT_2026-12-23.md: 13/27 accurate, 7 overstated, 4 wrong, 3 stale)
1. **Every result number** carries its registry row id, scale, CI, W, rung, and a PROVISIONAL flag if one applies (or "UNREGISTERED").
2. **Write each effect as "a − b".** Numbers compared in one sentence share arms, pool, aggregation level and null dimension.
3. **Word lint before sending:** necessary, sufficient, causes, clean, any, only, is-layout, robust, confirms, generalises. Each hit names its licensing test or gets deleted, even when a G4 used the word.
4. **Cause, role or specificity claims state what Varies and what Also differs, on which scales (LD, P, generated).** An empty "Varies" means untested.
5. **A correction closes only** when a search for the old number or phrase finds no live copy. List each file:line fixed.

## Guards must be code, not intentions (2026-12-23, ROOTCAUSE.md 11cadef)
- **The evidence:** every guard written as an intention recurred: quote-G4 (errors 12, 14, 17), path+sha (C4 flat at 24/day), simulate-first (error 18). Guards that are code (the executable prereg, budget_guard, the completeness test) have no traced failures.
- **X1, adopted:** no rule enters WARRANT or QUALITY without a committed simulation that includes the planted case where the rule must FIRE (and does).
- **X3, adopted:** every result claim in an advisor message or doc carries `[row: <registry id>]`. scripts/rootcause/claim_lint.py runs at commit. A message hook needs Soumil's config OK.
- **Intention-only guards are now treated as provisional** until they're converted to code.

## Operating at the highest level (2026-12-23 retrospective)
The biggest cost of two days was **rework from late discovery**:
- novelty found after a build (the B8′ line narrowed 4 times);
- instruments validated after results (103 PROVISIONAL rows);
- claims checked after a draft (25 revisions of the baseline-sensitivity work);
- environment faults found inside GPU slots.

Each was cheap to find early and expensive to find late. So:

1. **Kill-first gate before ANY build.** A new experiment or paper section starts only after three cheap tests have tried to kill it:
   - **(a)** a Researcher full-text novelty verdict (our own lit notes first);
   - **(b)** the instruments it needs are VALIDATED at its conditions, or validating them is step 1;
   - **(c)** feasibility from MEASURED rates, plus a CPU dry run.

   Building first and discovering later is the failure mode.
2. **Decisions go to the right level.** Sessions decide by written defaults: the literal reading, the stricter side, the existing caps, the freeze order. They escalate to me ONLY for:
   - claim wording or rung;
   - scope or priority changes;
   - compute beyond an approval;
   - novelty threats;
   - conflicting rules.

   Everything else I hear about as a one-line FYI, not a ruling request.
3. **Value of information per GPU-hour and per hour of attention** picks the next job. The flagship has the most open question (least crowded, biggest prior uncertainty), so it gets attention first. Lines whose novelty keeps narrowing get scope-capped, not more compute.
4. **Calibrate.** Before each result, a probability goes in PREDICTIONS.md. After it, the score. A weekly Brier score per domain tells me where my judgement can be trusted and where to defer to a check.
5. **A weekly retrospective** (with root cause and Researcher): what we stopped doing, which loop failed to shrink its error class, the recall trend, prediction calibration. One page, with decisions, not a narrative.

6. **Pre-submission audit.** Nothing is marked ready to submit until a full-text novelty audit dated after the last content change says its contribution survives.
7. **Before ruling on any number:** open the code line it comes from, read the no-treatment arm, and name the independent unit behind its n. (Errors 21–24.)
8. **Read the raw behaviour first.** Before designing an estimand on a setting, read ≥ 20 raw transcripts of it (kill-first step d).
9. **Before removing data, ask how the removed set differs from what's left. Before assigning work, check the board for an existing item.**
