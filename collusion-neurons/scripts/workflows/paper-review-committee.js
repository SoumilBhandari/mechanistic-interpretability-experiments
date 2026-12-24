export const meta = {
  name: 'paper-review-committee',
  description: 'Conference-style review panel for a paper draft: 5 independent blind reviewers, a verification pass on every number, a summary review, and a revision list',
  whenToUse: 'When a collusion-neurons paper draft is declared ready for review (args.paper = path to the draft)',
  phases: [
    { title: 'Review', detail: 'Five independent reviewers, each blind to the others' },
    { title: 'Verify', detail: 'Trace every number and citation claim to a file or paper' },
    { title: 'Meta', detail: 'Senior-reviewer summary review and decision' },
  ],
}

const ROOT = '/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons'
const PAPER = args.paper
const TAG = args.tag || 'r1'
const OUT = args.reviews_dir || `${ROOT}/papers/reviews`  // private by default; never the public repo
const RULES = `Project root: ${ROOT}. Paper draft: ${PAPER}. HARD RULES: never load a model or run GPU jobs; no git; do not edit the draft. Write only your own review file. Be calibrated, specific and hostile-but-fair, as a top conference reviewer would be. Mark anything you could not check UNVERIFIED.`

const REVIEW = {
  type: 'object',
  properties: {
    summary: { type: 'string' },
    strengths: { type: 'array', items: { type: 'string' } },
    weaknesses: { type: 'array', items: { type: 'object', properties: {
      issue: { type: 'string' }, severity: { type: 'string', enum: ['fatal', 'major', 'minor'] }, fix: { type: 'string' } },
      required: ['issue', 'severity', 'fix'] } },
    questions_for_authors: { type: 'array', items: { type: 'string' } },
    scores: { type: 'object', properties: {
      soundness: { type: 'number' }, presentation: { type: 'number' }, contribution: { type: 'number' },
      overall: { type: 'number' }, confidence: { type: 'number' } },
      required: ['soundness', 'presentation', 'contribution', 'overall', 'confidence'] },
    review_file: { type: 'string' },
  },
  required: ['summary', 'strengths', 'weaknesses', 'questions_for_authors', 'scores', 'review_file'],
}

const SCALE = 'Scores use the standard conference scales: soundness, presentation and contribution 1-4; overall 1-10 (6 = marginal pass); confidence 1-5.'
const REVIEWERS = [
  { key: 'R1-methods', agentType: 'opus-critic', lens: 'statistics and causal inference: preregistration fidelity, multiplicity, power, calibration nulls, confounds, whether each claim follows from the pre-registered rule. Read the PREREG_* files and RESULTS.md the paper cites.' },
  { key: 'R2-novelty', model: 'haiku', lens: 'novelty and related work. Read the closest prior papers in FULL (arxiv.org/html/<id>), say what is already known, and judge whether the claimed contribution survives. Quote sections and tables.' },
  { key: 'R3-repro', agentType: 'quality-reviewer', lens: 'reproducibility and craft: does every number trace to a committed file and line; are code, shas, scope settings (HIDDEN_SETTINGS.md) and data available; could an outsider rerun it.' },
  { key: 'R4-skeptic', model: 'fable', lens: 'a domain expert who believes the effect is an artifact. Construct the strongest alternative explanation for each headline result, and say which experiment would rule it out.' },
  { key: 'R5-reader', agentType: 'opus-critic-55', lens: 'clarity and framing for a NeurIPS audience: is the claim stated precisely, are figures sufficient, does the abstract overclaim relative to the evidence.' },
]

phase('Review')
const reviews = await parallel(REVIEWERS.map(r => () => agent(
  `${RULES}\nYou are reviewer ${r.key}. Your lens: ${r.lens}\n${SCALE}\nWrite your full review to ${OUT}/${TAG}_${r.key}.md and return the structured fields.`,
  { label: r.key, phase: 'Review', schema: REVIEW, ...(r.agentType ? { agentType: r.agentType } : { model: r.model }) })))
const ok = reviews.filter(Boolean)
log(`${ok.length}/${REVIEWERS.length} reviews returned`)

phase('Verify')
const claims = ok.flatMap(r => r.weaknesses.filter(w => w.severity !== 'minor').map(w => w.issue))
const verify = await agent(
  `${RULES}\nVerification pass. (1) Extract every number in the paper and trace it to a committed file and line, or mark it UNTRACED. (2) Extract every claim about prior work and check it against the cited paper's full text (arxiv.org/html/<id>), or mark it UNCHECKED. (3) For each of these fatal or major reviewer concerns, say whether it is correct, partly correct or wrong, with evidence: ${JSON.stringify(claims)}. Write ${OUT}/${TAG}_verify.md and return a JSON-like summary: counts of traced, untraced, checked and unchecked, plus the list of concerns judged correct.`,
  { label: 'verify', phase: 'Verify', agentType: 'quality-reviewer' })

phase('Meta')
const metaReview = await agent(
  `${RULES}\nYou are the senior reviewer. Here are the five reviews (structured): ${JSON.stringify(ok)}. Read the verification report at ${OUT}/${TAG}_verify.md. Write a summary review to ${OUT}/${TAG}_meta.md with:\n- the decision (accept / marginal pass / borderline / reject at a main conference track; also the workshop decision);\n- the 5 changes that would most raise the score, each tagged by type (new experiment, analysis, writing) with a cost estimate;\n- concerns you dismiss as wrong, with the reason;\n- the reviewer spread and why.\nReturn a 10-line summary.`,
  { label: 'senior-reviewer', phase: 'Meta', agentType: 'opus-critic' })

return { reviews: ok.map(r => ({ file: r.review_file, scores: r.scores })), verify, meta: metaReview }
