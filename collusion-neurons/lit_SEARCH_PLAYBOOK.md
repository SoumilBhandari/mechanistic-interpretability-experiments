# Literature search playbook (Researcher; derived from lit_MISSES.md)

Started 2026-12-23. Update it after every miss: add the query or rule that would have caught it.

## Why it exists
Out of 21 logged misses, every recorded cause was a process failure:
- 9: snippet, abstract or keyword-only reading;
- 5: vocabulary (inferred);
- 3: our own notes not grepped;
- 3: no search run;
- 1: mis-scoped question.

Idea-stage recall is 19% to 43% (lit_MISSES.md). Two papers were missed a second time while already in our notes.

## Mandatory steps for every check (in order)
0. **Grep our own notes first.** Grep every `*.md` outside papers/ and data/paper_c/ (lit_*, LITERATURE*, LIT_REVIEW_DEEP, NOVELTY_*, REVIEW_*, IDEAS, BACKLOG, docs/cycles, docs/literature). Use the candidate's key nouns and every id cited by the closest known paper. Paste the hits into the check. A hit counts as known until it is read.
1. **State the claim as components** (e.g. manipulation / site / readout / baselines / models / setting). Each one gets TAKEN, PARTLY or OPEN, with a cite.
2. **Haiku sweep.** At least 20 phrasings, drawn from at least 3 vocabularies (see below). Include citation search on the 2–3 closest known papers ("papers citing X", and X's own references).
3. **Sonnet full-text reads.** Read the top 5–8 in full, appendices included. Snippets never decide a verdict, and an abstract-only read is labelled UNVERIFIED and cannot clear a component.
4. **Critic.** opus-critic verifies the ids and the decisive citations, and runs about 8 searches of its own.
5. **Log misses.** Any closer paper found at step 3 or 4, or later, goes into lit_MISSES.md with the query that would have found it.

## Vocabularies by field (rotate in at least 3)
| Our concept | Mech-interp / ML words | Safety / security words | Econ / social words | Eval / NLP words |
|---|---|---|---|---|
| role/turn tag effect | chat template tokens, role header, special tokens, template region, post-instruction tokens | role confusion, prompt injection, instruction hierarchy, prefill attack | — | speaker attribution, self-attribution, user–assistant bias |
| patching at the role site | activation patching template positions, residual stream at header token, attention to role tokens | refusal anchored in template region, shallow alignment | — | — |
| judge leniency | logit margin, first-token verdict | untrusted monitoring, self-collusion, monitor going easy | — | LLM-as-judge bias, self-preference, bandwagon/authority bias |
| partner contingency | counterfactual replay, fork/branch saved state, yoked control | collusion, mutual oversight, verifier rubber-stamping | reward–punishment, grim trigger, tit-for-tat, forced deviation, persistent partners, algorithmic collusion, cartel enforcement | conformity, social influence, peer pressure, herding |
| numerical stack | bf16/fp32 nondeterminism, batch invariance, NF4/GPTQ/AWQ | quantised safety behaviour | — | reproducibility, measurement artifacts, flip rate |
| baseline choice | corrupted/counterfactual baseline in patching, reachable states | — | specification curve, multiverse analysis, preregistration | prompt sensitivity, control condition |

## Sources (all, every check)
arXiv (with listing searches by month for the last 6 months); OpenReview (ICLR 2026/27, NeurIPS 2026, COLM 2026); NeurIPS/ICML/ACL virtual pages, workshops included; LessWrong / Alignment Forum; Apart Research sprint projects; Semantic Scholar "cited by" for the closest papers.

## Rules from specific misses
- **Pricing-market collusion papers carry our fork designs** (2609.35402, 2612.15329, 2610.28787). Any partner-contingency check must use the econ vocabulary.
- **Safety and refusal papers patch template positions** (2502.13946, 2510.18081). Any role-site claim must search the refusal literature.
- **A paper filed under another line still counts** (2611.40519 was filed "Customer only"). Grep by id, not by line.
- **Re-check a paper we already have against the new claim, not the old one** (2603.04582 and 2611.03198 were each missed a second time).
- **Version check:** fetch the latest arXiv version (2604.06996 v1 vs v3).
- **Verify the id/title match by fetch** (2601.13433 and 2612.28125 have mismatches).

## Recall metric (weekly)
recall = (closest papers found at the idea stage) / (all closest papers eventually found for ideas checked that week). Report it in the weekly digest with the misses listed.
