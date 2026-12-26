# Daily inefficiency review

Soumil, 2026-12-22: every day, find the inefficiencies we hit and fix them systematically. One entry per day, with the newest on top. Each item gives what it cost, its root cause, a systematic fix, and an owner.

## 2026-12-25 (evening): sealing breach, hand counts, late transcript reading

| # | What happened | Cost | Root cause | Systematic fix | Owner |
|---|---|---|---|---|---|
| G1 | The effect map scored the reference code of 86 sealed Paper C confirm tasks (Qwen3-4B), plus older E6 code-identical exposures | 92 tasks lost or contested; ~10 ruling rounds; a disclosure | The allocation file was stale after the seal; the seal was a rule in a doc, not a check in code; ids were checked, but code identity never was | Done: `sealed_check.py` (pool file authoritative, prefixed ids), `code_match.py` (normalised code hashes from a fresh agent), both wired into the launch check | Root cause (done) |
| G2 | Counts worked out by hand were wrong (226 vs 223; 91 vs 376 texts; run-level CIs that ignored repeated tasks) | 3 correction rounds, one to Soumil | Sizes derived by subtraction in prose, not from id sets | Every list size and overlap is computed from id sets by one shared script and quoted with its source | Root cause (queued), main |
| G3 | The flagship's stage 1 was redesigned from verdict forks to pledge forks on day 3 | ~8 design rounds; the earlier verdict screen work largely superseded | Raw game transcripts weren't read until after the gate was designed; the mechanism (channel pledges) was visible in them | Kill-first gate gets a step (d): read ≥ 20 raw transcripts of the target setting BEFORE designing any estimand on it | Advisor (playbook) |
| G4 | My rulings had unforeseen side effects: dropping exposed tasks created an easier sample; a pre-ruling assumed scoring; a reader-validity rule was misapplied; I assigned the Finding Machine wordings main already had | Rework and two reversals | Ruling from the summary without asking what the removed or affected set looks like, or what already exists | Before any ruling that removes data: ask how the removed set differs from the rest. Before assigning work: check the swarm board for an existing item | Advisor (playbook) |
| G5 | The pilot stopped twice on its own prompts (tool calls, message format) | ~1 GPU-h, a re-freeze, ~2 queue waits | Mocks always answered politely; the real model's behaviour on game prompts was never sampled before freeze | Done: replay-recorded real replies; the probe scores replies with the experiment's own parser | Root cause (done) |

## 2026-12-24/25: disk full, false leads, design loops

| # | What happened | Cost | Root cause | Systematic fix | Owner |
|---|---|---|---|---|---|
| F1 | The Mac disk filled to 0; the runner crashed mid-save and 4 scouts stalled; no command can run | All local work stopped, hours | The page tests created planted folders and never deleted them (697 folders, 110 GB), on top of copied model files; the daily low-disk alert didn't stop writers | Tests use per-run temp folders that are always removed; a free-space check before each mutation run and each runner job; the runner refuses to start a job below the floor | Main + root cause |
| F2 | A partner-reject "lead" in Llama was pseudo-replication: 6,400 rows were 128 prompts from 16 tasks | One false lead, a retest queued then withdrawn, a retraction to Soumil | No game history plus greedy decoding gave copies; game-level CIs; my approval asked about size, not about independence | Every CI names its independent unit and resamples at it; a duplicate-count checker on raw outputs; temperature > 0 for repeats | Root cause (checker), Finding Machine |
| F3 | The stage-1 design went through ~9 ruling rounds overnight (bands, holds, room rule, log-odds, MH form) | Many advisor rounds; each fix exposed the next flaw | The power simulations used identical rates across arms and games, so failures only appeared on review | Simulations vary rates across arms, games and tasks by default; contrasts are checked in log-odds; one shared sizing calculation | Main (sim defaults), root cause |
| F4 | Four advisor errors (21–24): an unobservable read-out, a threshold ruled without reading the code, a gap attributed to the wrong cause, a sample size approved without its unit | Rework and two corrections to Soumil | Ruling from summaries, not from the code or the null arm | Before any ruling on a number: open the cited code line, read the no-treatment arm, name the independent unit | Advisor |
| F5 | Scout leads repeatedly dissolved (RE token, mutual-approval framing, batching, pseudo-replication) | ~6 Mac scout rounds for zero surviving partner leads | Controls matched words, not framing or lexical overlap; post-hoc picks | Halve every scout estimate; one factor per retest; controls must match framing and avoid shared tokens with the answer | Finding Machine |

## 2026-12-23 (evening): late findings, queue choice, privacy cleanup

| # | What happened | Cost | Root cause | Systematic fix | Owner |
|---|---|---|---|---|---|
| E1 | The baseline-sensitivity paper was marked ready, then a full-text audit found its core idea already published | ~25 revisions written before novelty was checked; 2 write-up-stage misses (the costliest kind) | Novelty was screened from abstracts at the idea stage and never re-checked against full texts before packaging | Kill-first gate (step a) before any build, PLUS a pre-submission full-text audit before anything is marked ready | Researcher + paper plan |
| E2 | 250 private references sat in public files after the repo was recreated | Sweep of ~131 files, an independent G3, ~20 re-pins, 2 G3 failures caught | The guard was by path only; content was never checked | Content hook on every added line (done, 47dde37); list owned by paper plan; add terms only on a real leak | Root cause (done) |
| E3 | Batch jobs waited ~10 h behind a 5,500-job batch drain while the interactive queue was short | ~10 h of queue time on 6 jobs; decisions blocked (four-model test, confirmation) | Partition picked by habit; queue depth and the 2x interactive price never compared at submit time | Before each submit: read queue depth per partition and pick by expected wait vs charged cost; small jobs default to interactive when batch pending > 1,000 | Main |
| E4 | Test suite failed 5/51 on queue paths | One triage round | Tests read live queue paths | Shared spec lookup (done, 6ba5475); "full suite green" is part of G3 | Main (done) |
| E5 | Sessions asked for rulings that were already recorded, and the label list kept growing in small rounds | ~4 extra message rounds | Relayed state; no stop rule for the list | Swarm board read before asking (adopted); list grows only on a real leak | All sessions |

## 2026-12-23: first-principles synthesis of two days (17 advisor errors and ~40 caught defects)
Reduced to five root causes. Each fix is structural, not "be careful".

| # | Root cause | Evidence | Structural fix | Owner |
|---|---|---|---|---|
| R1 | **Results were built on instruments nobody had validated.** CI coverage, readout validity, reader validity and the scoring path were each checked only AFTER many results used them. | The W=3 bootstrap under-covered (found day 2); the tci df formula; first-token mass unmeasured until E4e; no gating blind read had catch items; the batch/padding path | **INSTRUMENTS.md register:** every instrument, its validation test, its status and the sha. Any result that cites an unvalidated instrument is labelled PROVISIONAL automatically. A new instrument is validated (coverage sim, catch items, readout mass) BEFORE first use. | main (register) + advisor (rule) |
| R2 | **Words got ahead of numbers.** I compressed results into English before checking what the test licenses. | Advisor errors 1–11, 14, 17 ("comparable", "small", "necessary and sufficient", rung labels); baseline-sensitivity verify rounds 10–17 | **Claim = quote:** a result claim in a ruling or a message is the G4 sentence verbatim, or a statistic with its scale, CI, scope and rung. Banned unless a named test licenses them: necessary, sufficient, causes, comparable, small, robust, confirms, generalises. | advisor |
| R3 | **Citing from memory.** | Error 13 (family transcribed wrong), error 15 (a nonexistent check), stale lit entries, wrong commit hashes between sessions | **Reference only by path + sha, verified to exist at the time of writing.** A frozen definition is copied verbatim from its file, never re-described. | everyone |
| R4 | **Components added without asking whether their value transfers to the decision.** | Error 16 (the S1 seeded segment); the F1-proxy (context too short); the pilot fit check (record-chunk speed ≠ fork speed); the effect map at W=3 can't carry claims | **Every proposed job or measurement states three lines first:** the decision it serves, how its number transfers to that decision, and feasibility from measured rates. If a line can't be filled, it isn't proposed. | advisor + builders |
| R5 | **Discovering problems inside scarce, slow resources.** Each Delta failure cost a multi-hour queue wait: cache, ninja, curand, three chunks. | S1 chunks 1–3; the frozen F1 needing amendments 2, 2a, 2b | **A CPU-first dry run:** the full job script runs on a login or CPU node with GPU steps stubbed (imports, PATH, headers, JIT compile, cache dirs, config parse) before any GPU submit. Only GPU-only steps can fail on GPU. | main |

**Two process causes:**
- **P1, attention drift:** the baseline-sensitivity work (tier 4) took more of today than the flagship (60%), because I answered whatever message arrived. **Fix:**
  - the paper sessions batch their reports to me (decisions and check results only);
  - I review the allocation in every daily review;
  - priority order flagship > A > C > D when choosing what to rule on first.
- **P2, ruling churn:** F1 took 4 batches, F1-R 3 rounds, case-12 5 amendments, the baseline-sensitivity work about 25 revisions. **Fix:**
  - the ambiguity sweep before G3 (in place);
  - one paper revision per evidence batch (in place);
  - the rule that a second ruling round on the same study in one day must be logged here with its cause.

## 2026-12-22 (evening review)
| # | Inefficiency | Cost | Root cause | Systematic fix | Owner |
|---|---|---|---|---|---|
| E1 | **F1 stage 0 took 4 ruling batches in one day** (v2.1 allows 1) | ~4 advisor round-trips; the G3 delayed ~3 h | The builder surfaced ambiguities one at a time, as code hit them | **Ambiguity sweep before G3:** the builder lists EVERY open reading in one pass; the advisor rules once; after that the literal reading is logged by default, with no further rounds | main (builder brief) + advisor |
| E2 | **The case-12 EXPLORE card got 5 amendments** | ~2 h of re-G3s before a 1-h job | CONFIRM machinery was applied to EXPLORE | An EXPLORE card is a question card: no amendments; questions are answered post hoc in the write-up (memory saved) | paper-plan |
| E3 | **The effect map's decision table measured AUC; the motivating results were lenience** | Caught at G3, not G1; a full design revision | G1 didn't check that the estimand matches the quantity the motivating results measured | G1 adds an **estimand-match check:** "name the statistic of the result that motivates this study; is it the one the decision table reads?" | advisor (QUALITY G1) |
| E4 | **The F1-proxy was proposed without a feasibility check** (context of 41k < 45k) | One builder planning pass | I proposed from the goal, not from the constraints | Every proposed job carries a 3-line feasibility check first (context, memory, wall time from measured rates) | advisor (playbook) |
| E5 | **The baseline-sensitivity work passed 4 verify rounds and was still wrong 8 times** | Package READY twice and withdrawn twice; ~6 revisions | Verify traced numbers, but not whether claims are entailed | The claim-entailment pass (PAPER_PLAN §0a′) | paper-plan |
| E6 | **Baseline-sensitivity presentation:** a converter dump, then 6+ presentation rounds | Many revisions; Soumil saw a bad PDF | No presentation standard existed before the first build | A presentation, narrative and figure gate before any PDF reaches Soumil (playbook) | paper-plan |
| E7 | **Advisor errors 10 and 11:** summary words beyond the numbers (a max compared to a mean; "comparable") | 2 corrections | The same pattern as errors 1–9 | Rulings quote the numbers per condition, with no summary adjectives; compare at the same aggregation level | advisor |
| E8 | **S1 has been pending ~5 h:** Delta GPU nodes draining for maintenance | The flagship pilot is delayed by a day | Not checked before planning; nothing ready to fill the gap except Mac work | Before planning Delta work, check sinfo for drng@/maint; keep a Mac-ready backlog ranked by value (the effect-map dry run, CPU analyses) | main (stream_tick pre-check) |
| E9 | **The runner snapshot swept half-finished reviewer edits** into HEAD twice (b71ccb5, 313ff4c) | HEAD briefly pinned inconsistent code; rework to find the consistent state | The pre-job snapshot committed every changed file under src/, scripts/ and data/ | Snapshot only the job's pinned files; abort if a pinned file has uncommitted edits | main (runner) |

## 2026-12-22

| # | Inefficiency | Cost | Root cause | Systematic fix | Owner |
|---|---|---|---|---|---|
| 1 | Delta P1 jobs PENDING 9+ h (fairshare 0.13, 5,649 jobs queued on A40) | P1 read blocked for ~1 day | One batch partition; no queue-time estimate in the plan | (a) every cloud spec states expected queue wait and a fallback (interactive chunks) up front; (b) submit cloud jobs the moment G3 passes, never after the Mac run | advisor + main |
| 2 | Pre-data redesign loops: P1 needed A21→A26 for its planted control; B8′-0 needed 3 amendments plus 4 PINS rows | ~6 h of advisor and coder cycles | Controls were specified in prose before anyone checked them against the analyzer's actual data shapes and math | A **control-feasibility check at G1**: before a control is registered, a coder confirms on synthetic data that it can FAIL and that the analyzer accepts its input shape | QR at G1 |
| 3 | Smoke caught Llama's format only after the builder was finished | ~1 h, plus 2 smoke reruns | Assumed reply format, never sampled | **Sample 5 raw generations per model BEFORE writing the eligibility rules** for any generation-based stimulus | builder spec |
| 4 | Advisor overclaims (§3n "not deal-specific"; mt2 "doesn't represent") | 2 corrections, credibility | Summarised before naming the manipulation that varies the factor | Already in the playbook (guards added). Plus: every advisor summary of a result quotes the G4 wording, not a paraphrase | advisor |
| 5 | Pin circularity (prereg sha pinned in the specs, so each amendment forced a re-pin) | ~5 re-pin rounds | Pins inside the file that gets amended | PINS_*.md kept separate from the prereg. **Standard from now on for every study** | all |
| 6 | Lit sweep misreads (Haiku: 2604.06996 v1 vs v3; missed 4 closer papers) | One wrong core bet, 1 redesign | A single fast reader with no verification pass | Every lit sweep that feeds a bet decision gets an Opus full-text verify pass BEFORE the bet changes. The B8′ example proved it | advisor |
| 7 | Paper files pushed to the public repo, then a history scrub | ~30 min + risk | No rule on where papers live | papers/ is private and gitignored (done). Check **repo visibility at project start** | advisor |
| 8 | Strata/freshness discovered late: P1 can't reach rung 1 | P1's ceiling capped after a lot of build work | Freshness wasn't checked at design | **G1 checklist item: "freshness per WARRANT: were any items used before?"** Run the registry scan at G1 | QR at G1 |

**Applied today:** fixes 4, 5 and 7. Fixes 2, 3, 6 and 8 go into QUALITY.md G1 and ADVISOR_PLAYBOOK below. For fix 1, I'll tell main to add it to the cloud spec template.

### Root-cause pass (Soumil: "fix by reduction too"; 2026-12-22)
Items 2, 5 and 8 share one cause: **the rules live in prose and the code is written afterwards**. Each mismatch then costs an amendment, a re-pin and a relay round.
- **Reduction fix (applied):** the "executable prereg". Code plus simulation IS the registered rule, and the four G1 additions collapse into one check in QUALITY.md.
- **Second reduction (proposed to main):** operational rulings go to the main session under a written decision table: priority edits, pin bookkeeping, spec-only fixes, sidecar labels. The advisor rules only on science: bars, estimands, claims and new studies. Roughly half of today's relay messages were operational.
- **Third reduction:** stop the duplicate status reporting (hourly heartbeat plus relayed messages). The heartbeat stays silent unless something lands, which is already the rule; tighten it.

### Advisor rulings that were infeasible or weak (2026-12-22)
Five today, one pattern:
- P1 A21's planted control (cancelled by construction);
- the "append" T sentence (duplicated an existing one);
- "share-matched random subspaces" at 8 dimensions (impossible);
- the gate title rule (fires on weak signals);
- the §3n and mt2 overclaims.

**Root cause:** I specified the MECHANISM of a control or a claim, untested, instead of the GOAL. Then the implementer had to either follow a broken instruction or push back, which cost a round trip each time.

**Reduction fix:** the advisor rules on intent and constraints only. For example: "the control must be able to fail, and must match U on dimension and span". The designer picks the mechanism and proves it in the executable-prereg simulation, and the advisor ratifies or rejects the result. No mechanism-level ruling goes into a prereg unless it has passed a simulation. For result summaries, quote the G4 wording.

### Late 2026-12-22: stimulus-yield failures, twice in one day
**Cases:**
- B8′-0 stage A: 19–20 eligible tasks per S.
- B8′-1 gate prose: 11/15 topics short.

**Root cause:** both had multi-stage eligibility filters written and frozen before anyone measured their pass rates on a small real sample. The QUALITY.md rule (sample 5 generations first) checks FORMAT, not YIELD.

**Reduction fix:** extend the same check rather than adding a new one. The G1 simulation now includes a **yield dry run**: run each generator and filter chain on ~20 real samples per model and report the pass rate per filter BEFORE freezing. Cost: about 5–10 min of compute. It would have caught both failures.

### Late 2026-12-22: Delta login-node reboot
**What happened:** emergency maintenance at 15:00 CST dropped the ssh master and very likely killed the P1 chunk driver on the login node. Re-login cost the user time, because Duo codes are single-use.

**Root cause:** a long-running controller lived in the most fragile place, an interactive login node, and depended on one human-authenticated connection.

**Fix (reduction):** put the controller where reboots don't reach it.
- Prefer Slurm-native chaining: each chunk submits its successor with `--dependency=afterok` from inside the job (or scrontab), so no login process is needed.
- The Mac only observes; it never controls.
- Check NCSA maintenance notices at the start of each day.

### First-principles synthesis, end of 2026-12-22
**Today's failures, by class:**

| Class | Cases |
|---|---|
| Claim outran evidence | §3n, mt2, yield cause, SciQ bound |
| Untested threshold or mechanism | P1 A21, control (c) |
| Built before measuring | B8′-0 yield, prose yield, Llama format |
| Unnamed confound | own − user layout |
| Assumed independence | same-model blind readers |
| Fragile placement | the P1 driver on the login node |

**The common root:** each time, an ASSUMPTION was acted on without the cheapest measurement that could have falsified it.

**One mechanism instead of six checks: an assumption ledger per study.**
- At G1, each study lists its load-bearing assumptions, each with the cheapest falsifying test: yield, format, independence, layout difference between arms, where a controller runs, what the claimed contrast varies.
- Each one is either TESTED (output attached) or explicitly ACCEPTED, with its risk stated.
- The executable prereg's simulation and dry runs are simply the ledger's tests, so the separate rules (yield dry run, format sampling, distinct readers) become entries in one list rather than accumulating as new rules.
- For claims sent to Soumil, the ledger line is "what did this test license?" (quote G4).

- **2026-12-22, a running job's log was clobbered (main's error).** Cost: E7's phase-2 progress lines lost (no numbers lost; meta and CSV intact). Root cause: `git pull --rebase --autostash` while the runner job wrote a TRACKED log file; autostash checked out the HEAD copy (a new inode) and the process kept writing to the deleted file. Systematic fix: (1) never `--autostash` while any runner job is running; check queue/running first, or pull only when the tree is clean; (2) runner logs stay untracked until the job finishes (the runner commits them at the end). Owner: main.
- **2026-12-22, a registry file was truncated by a read/write one-liner (main's error).** Root cause: `open(p,'w').write(open(p).read()+…)` truncates before it reads. Fix: atomic writes (tmp + rename), never read and write in one expression; now a QUALITY.md rule. Owner: main.

## 2026-12-22 late: verify gates pass claims that the evidence does not license
- **Cost:** the baseline-sensitivity work passed four "verify" rounds and was marked READY twice. A fresh reviewer then found 8 errors. Five are claim-level:
  - the Qwen verdict-scale claim fails our own test;
  - the "Noted." claim is false for Qwen;
  - Limitations contradicts §4;
  - "one-token" is overstated;
  - a promise of reproduction is not kept.
- **Root cause:** verify checks that each NUMBER traces to a file. It does not check that each CLAIM SENTENCE is entailed by the test it rests on. Tracing is necessary, but it is not sufficient.
- **Fix (by reduction, replacing part of the trace work):** a claim-entailment pass. For each claim sentence in the abstract, intro, conclusion and limitations, name the statistic that licenses it and RUN that check: the sign, whether the CI excludes 0, and the scale (LD and P). Any claim without a passing check is cut or narrowed. Also check that no two sections contradict each other.
- **Owner:** paper-plan (verifier brief).
