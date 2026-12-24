export const meta = {
  name: 'discovery-pipeline',
  description: 'Per discovery: full-text literature/novelty sweep, iteration-path design, adversarial critique; then a ranked synthesis',
  whenToUse: 'Whenever a candidate discovery appears in the collusion-neurons project',
  phases: [
    { title: 'Research', detail: 'Haiku full-text literature and novelty sweep per discovery', model: 'haiku' },
    { title: 'Design', detail: 'Fable iteration path and pre-registered experiments', model: 'fable' },
    { title: 'Critique', detail: 'Opus adversarial threats and fixes', model: 'opus' },
    { title: 'Synthesize', detail: 'Fable ranked plan across discoveries', model: 'fable' },
  ],
}

const ROOT = '/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons'
const RULES = `Project root: ${ROOT}. HARD RULES: never load any model or run GPU jobs; do not edit existing files except where told; no git. Read primary evidence (results CSVs/logs) rather than trusting summaries; mark anything unverified UNVERIFIED.`
const D = args.discoveries

const LIT = {
  type: 'object',
  properties: {
    closest_work: { type: 'array', items: { type: 'object', properties: {
      title: { type: 'string' }, url: { type: 'string' }, read_depth: { type: 'string' },
      overlap: { type: 'string' }, difference: { type: 'string' } }, required: ['title', 'url', 'read_depth', 'overlap', 'difference'] } },
    novelty: { type: 'string' },
    methods_to_reuse: { type: 'array', items: { type: 'string' } },
    notes_file: { type: 'string' },
  },
  required: ['closest_work', 'novelty', 'methods_to_reuse', 'notes_file'],
}

const results = await pipeline(D,
  (d) => agent(`${RULES}
You are the Researcher. Discovery ${d.id}: ${d.claim}
Evidence: ${d.evidence}
First read ${ROOT}/LITERATURE_REVIEW.md, LITERATURE_EXTRA.md, NOVELTY_CHECK.md (to avoid re-reading). Then use WebSearch (load via ToolSearch 'select:WebSearch') and WebFetch to find and READ IN FULL (arXiv HTML; not abstracts) the 3–6 most relevant papers for this specific discovery, including mechanistic-method papers that would let us test it. Write your notes to a NEW file ${ROOT}/lit_${d.id}.md (URL + section per claim; mark abstract-only items). Return the structured summary.`,
    { label: `research:${d.id}`, phase: 'Research', model: 'haiku', schema: LIT }),
  (lit, d) => agent(`${RULES}
You are the reasoning lead. Discovery ${d.id}: ${d.claim}
Evidence: ${d.evidence}
Literature summary for this discovery: ${JSON.stringify(lit)} (full notes: ${ROOT}/lit_${d.id}.md).
Also read ${ROOT}/ADVISOR.md, DISCOVERIES.md, BACKLOG.md, ORCHESTRATION.md, and the parts of LOG.md relevant to this discovery.
Write a NEW file ${ROOT}/path_${d.id}.md with:
(1) the claim in its strongest falsifiable form, plus the decisive result in each direction;
(2) its evidence grade now vs what's needed;
(3) an iteration path as a decision tree of 3–6 experiments, each with hypothesis, method on built code, ground truth, controls, a pre-registered bar, GPU-minutes on the compute ladder (smoke/screen/full/confirm), and a decision rule;
(4) what would make this a target-venue level contribution, and what is still missing;
(5) a probability that it survives to a publishable claim.
Return a 6-line summary.`,
    { label: `design:${d.id}`, phase: 'Design', model: 'fable' }),
  (design, d) => agent(`${RULES}
You are the Evaluator, adversarial. Read ${ROOT}/path_${d.id}.md and the primary evidence it cites (results/ files, LOG.md). Try to sink the claim and the plan. List threats ranked by P(sinks the conclusion) × cheapness to check (intervention, controls, generalisation, neuron-level, statistics/forking paths, confounds such as offer presence, length, the generic APPROVE readout, item difficulty, lexical echo). For each: the specific check and a pass criterion. Flag any plan step that would waste GPU or violate direction-first/compute-ladder rules (ORCHESTRATION.md). Append your critique to ${ROOT}/path_${d.id}.md under '## Opus critique' (append only). Return a 6-line summary with an overall P(claim survives).`,
    { label: `critique:${d.id}`, phase: 'Critique', model: 'opus' }).then(c => ({ id: d.id, design, critique: c }))
)

phase('Synthesize')
const synth = await agent(`${RULES}
You are the reasoning lead. Read ${ROOT}/path_*.md (each has an Opus critique), BACKLOG.md, DISCOVERIES.md, ADVISOR.md. Summaries: ${JSON.stringify(results.filter(Boolean))}.
Append a section '## Discovery-pipeline synthesis (${args.stamp})' to ${ROOT}/BACKLOG.md (append only). It must contain: a single ranked list merging these discoveries' experiments with the existing backlog by impact × feasibility, with the critique's fixes applied; the first 8 GPU jobs after the morning gate as exact unattended specs; and the updated paper-sketch probabilities. Return a 10-line summary.`,
  { label: 'synthesize', phase: 'Synthesize', model: 'fable' })
return { results: results.filter(Boolean), synth }
