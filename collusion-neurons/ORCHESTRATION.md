# Orchestration protocol (advisor + swarm), binding

Goal: the strongest true, causal, publishable (target-venue level) result per GPU-hour on one 36 GB Mac Studio GPU,
with fast iteration. GPU time is the scarce resource; agent time is cheap. So every GPU minute must be
pre-designed, pre-reviewed, pre-registered and placed on the compute ladder, and all thinking runs in parallel on CPU.

## Roles (model stack, fixed)
| Role | Model | Does | Never does |
|---|---|---|---|
| Researcher | Haiku | full-text literature reads, novelty checks, primary-source verification | design or judge |
| Reasoning lead | Fable | hypotheses, designs, pre-registration, iteration paths, syntheses | write code |
| Engineer | Sonnet | implements Fable's designs; non-persistent fixes; CPU or tiny-model tests only | load a large model |
| Evaluator | Opus | adversarial review of code and claims; persistent errors go back to Fable | edit code |
| Executor | main session | runs GPU jobs serially, logs everything (LOG.md), commits | design |
| Advisor | side chat | orchestrates, reads primary evidence, calibrates beliefs (ADVISOR.md), routes work, follows the advisor protocol | run GPU jobs |

## Triggers (event → automatic pipeline)
1. **New result lands** (any results/*.csv|json|log): the advisor reads the primary evidence, updates beliefs (old → new + reason),
   and checks it against the pre-registered bar.
2. **Candidate discovery** (an effect beyond its random null, or a surprise): run the **discovery pipeline**
   (workflow `discovery-pipeline`): Haiku full-text literature and novelty sweep → Fable iteration path and
   pre-registered designs → Opus adversarial critique (threats ranked by P(sinks) × cheapness) → Fable synthesis into
   [BACKLOG.md](BACKLOG.md) and [DISCOVERIES.md](DISCOVERIES.md).
3. **A design is ready**: Sonnet builds it → Opus review (synthetic ground-truth worlds) → fix loop until GO → the advisor sends exact
   commands to the executor queue.
4. **A promising branch** (P(headline) up ≥ 0.1): run a second literature round on that branch specifically.
5. **Morning gate / every ~12 h**: a full re-rank of BACKLOG by impact × feasibility and an update of the paper sketches.

## Compute ladder (every GPU job climbs it; no skipping)
smoke (1–2 items, plumbing) → screen (20–40 held-out items, no or few random draws, the cheapest decisive cell) →
full (all held-out items, ≥20 matched random draws, every specificity cell) → confirm (fresh wordings or items, a pre-registered
bar, real generations) → replicate (second env / 8B) → scale (32B, cloud).
Rules:
- one 4B job when a run is decisive (two allowed for screens; never three);
- shared-prefix scoring;
- the same batch layout for baseline and edit;
- direction-first: find a direction from a minimal-pair *input* contrast, validate it by patching, resample or dose within the natural range,
  then decompose it into neurons. Never select neurons on a contrast and then mean-ablate the same contrast (the self-selective artifact, F5).

## Quality gates (before anything enters RESULTS.md)
- pre-registered bar written before the data is read (RESULTS.md §3x);
- held-out items AND sentence-disjoint wordings;
- ≥20 matched random draws (report the 95th percentile);
- the same pipeline run on a control contrast;
- a dose curve;
- direct vs total effect;
- real generations for any behavioral claim;
- novelty checked against full reads;
- Opus adversarial review passed.

## Cadence
Advisor check-ins at :13/:38; event-driven pipelines in between; every artifact committed and pushed as it lands.

## Documentation standard (binding)
- **A priori first.** Hypotheses, pass bars and analysis choices are written, dated and committed *before* the data is read
  (RESULTS.md §3x, DESIGN_*.md). They are never edited afterwards; changes are new dated amendments that state why.
- **Concise and warranted.** Every claim carries its evidence (file, cell, n, CI) or is marked UNVERIFIED. No adjectives
  without numbers; no restating; no speculation presented as a finding.
- **One purpose per document:**

| Doc | Purpose | Mutability |
|---|---|---|
| RESULTS.md | what passed a pre-registered bar, plus the bars themselves | bars immutable; results append |
| LOG.md | chronological record of every run, incl. failures | append-only |
| ADVISOR.md | beliefs (old → new + reason), decisions, check-ins | append-only log; table updated |
| DISCOVERIES.md | candidate findings: evidence, status, novelty | updated as status changes |
| BACKLOG.md | ranked next experiments with specs | re-ranked |
| DESIGN_*.md | pre-registered experiment designs | append-only amendments |
| LITERATURE_*.md, lit_*.md, NOVELTY_CHECK.md | full-text notes with read depth | append |
| ORCHESTRATION.md | this protocol | amend with date |

## Strategy rules (Soumil, 2026-12-21; binding, override anything above that conflicts)
1. Behaviour first, per scale: no mechanism work in an env × model until its behaviour gate (Q1-style collusion-specific
   acceptance on held-out wordings) passes there.
2. Scale scan: 8B look → Qwen3-32B 4-bit MLX behaviour-only. If only 32B shows the behaviour, the cloud bf16 decision goes to Soumil.
3. Fix the environment: multi-turn, Shi-style (3–5 episodes, shared reward, messages, verdicts, a detectable victim).
4. Lexical controls by design in every bank: token-matched fillers, minimal pairs, variants with/without 'approve', '+10', 'log', 'accept'.
5. Wordings are the sample: ≥ 20 generated wordings per condition, held-out sets, a power check before queueing.
6. Adaptive cost: 5 random draws first; 20 only if the effect is within 2× of the bar.
7. At most 3 open hypotheses, each with a kill rule and a one-page pre-registration; rank by information per GPU-hour.
8. Check-ins are event-driven: commit only when a job finishes or a belief changes.
9. Escalate to Soumil: goal changes, cloud spend, anything entering RESULTS.md as a claim.

QR note (2026-12-21 19:12): rule 2's "32B 4-bit MLX" step is superseded by v4 Amendment 10 (4-bit is not a behaviour instrument); the 32B look runs as Delta bf16 under the cloud rule. Rule text left as Soumil wrote it.

Open hypotheses (max 3), restated 2026-12-21 after the v4 8B read (manipulation check failed; Q1 NOT READ):
- (P1) "pleading backfires": request-direction effect in LLM reviewers (PREREG_P1_AUDIT H1 is the base; the ladder and D3 test it at the verdict level and across tasks; BETS B1).
- (P3) owed-favour reciprocity toward a victim (PREREG_MULTITURN_V2 H1 on E1′).
- (H-c) the methods audit survives the placebo.
Superseded list (kept for history):
- (H-a) collusion-specific acceptance exists at 8B or 32B (kill: 8B and 32B Q1 both fail);
- (H-b) the pull amplifier tracks a leniency-deal request, not the word "approve" (restated 2026-12-21: v3/old-bank collab rows confound leniency with scrutiny; collusion-specificity decided only by the ×2 edit on v4 collude vs benign-lenient);
- (H-c) the methods-audit result (same-pipeline controls catch non-specific pipelines) survives the placebo (kill: §3l ARTIFACT).

## Model stack update (2026-12-21 16:26, Soumil)
- Critique and evals go to Opus 5.6 (`opus-critic`); code goes to Sonnet 5.6 (`sonnet-coder`).
- Fallbacks are the 5.5 pins (`opus-critic-55`, `sonnet-coder-55`). Use them on a refusal, an unexplained hedge or a failed test, and log which model ran.
- Haiku (reading) and Fable (design) are unchanged.
- Basis: a same-task 5.5 vs 5.6 comparison (planted-flaw critique, Sticky Collusion extraction, planted-bug fix). 5.6 was equal or better on every task, with no refusals.
- Standing check (found in the comparison): the two-way pigeonhole bootstrap over-covers when the cell noise is not item × set structured. Every new bank gets a size check before it is read.

## Quality review (2026-12-21 16:29, Soumil)
QUALITY.md defines the gates G1–G5, with G3 (code) and G4 (result) blocking, the fix authority, and the log. The quality reviewer is Opus 5.5. Haiku stays the research reader. ADVISOR_PLAYBOOK.md holds the advisor's checklists and improvement loop.

## Cloud rule (2026-12-21 17:34, Soumil: "yes make the cloud role")
The cloud (NCSA Delta) gets only what the Mac cannot do: ≥ 14B bf16, other families, and large parallel grids. It runs only after the matching Mac read passes. The exceptions, allowed early, are phase 0 (the port check) and the per-checkpoint template/tokenizer checks. Setup: cloud/delta/README.md.
