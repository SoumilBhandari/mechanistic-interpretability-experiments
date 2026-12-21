# Orchestration protocol (advisor + swarm), binding

Goal: the strongest true, causal, publishable (NeurIPS-level) result per GPU-hour on one 36 GB Mac Studio GPU,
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
