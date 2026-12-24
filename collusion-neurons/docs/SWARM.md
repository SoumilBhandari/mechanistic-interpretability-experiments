# How the sessions work together

The advisor orchestrates. Each session owns one job, writes to its own files, and talks to the others through messages. Every miss feeds a loop that changes the system, not just the instance.

## Roles
| Session | Owns | Outputs | Never does |
|---|---|---|---|
| Advisor | strategy, rulings, priorities, compute asks to Soumil | rulings, BETS, PREDICTIONS, playbook | build code, touch papers/ text |
| Main | experiments, Mac and Delta, gates G3/G4 | code, results, registry, INSTRUMENTS | rule on science |
| Researcher | literature, novelty audits, monitoring | lit_AUDIT_*.md, weekly digest, miss log | run models |
| Paper plan | the paper portfolio, verification, committees | private papers/ drafts and reviews | edit public results |
| Paper review | Baseline-sensitivity work with Soumil | baseline-sensitivity revisions | change other papers |
| Root cause | why defects happen, structural fixes | ROOTCAUSE.md, scripts/rootcause/ tools | edit frozen files |
| Repo cleaner | repo structure and commit hygiene | layout, commit rules | rewrite pinned history |

## The loop: every miss becomes a system change
1. **Detect.** Whoever finds a defect or a missed paper logs one line to root cause (the symptom, where it was found, when it should have been found).
2. **Explain.** Root cause finds the root cause: the process decision, not the person.
3. **Fix structurally.** Make the miss impossible or automatic: code, a generated file, or a planted-fault test. Intentions don't count.
4. **Measure.** Recount the defects per class weekly. A class whose count doesn't fall gets a new fix.

## Literature recall loop (Researcher)
- **The miss log:** every closer paper found AFTER a stage it should have been caught at (idea → design → build → write-up), with which search would have found it.
- **The search playbook:** query templates, sources and vocabularies, updated from each miss. Step 0 is always our own lit_* files.
- **The metric:** the share of eventually-found closest papers that were caught at the idea stage. The target rises every week.

## Cadence
- **Daily:** advisor status; inefficiency review; the main session's ledger push.
- **On every result:** G4 → registry → paper fold-in (one revision, then a verify).
- **Weekly:** the root-cause recount, the Researcher digest and recall metric, the novelty cycle, and PREDICTIONS scoring.

## Rules all sessions share
Commit only meaningful units, with normal messages. Compute only on Soumil's approval and within caps. Never read papers/ or data/paper_c/private/ unless that's the session's role. Claims quote their source.
