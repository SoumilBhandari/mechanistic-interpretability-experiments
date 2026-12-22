# Daily inefficiency review

Soumil, 2026-12-22: every day, find the inefficiencies we hit and fix them systematically. One entry per day, with the newest on top. Each item gives what it cost, its root cause, a systematic fix, and an owner.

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
