# Reimplementation compare, first 5 fixtures (2026-12-23 14:38 EST)
Writer: claude-opus-5-6 (opus-critic); original analyzer: claude-sonnet-5-6 (sonnet-coder). Isolated workspace: PREREG + REASONS section 2 + DATA_CONTRACT + 5 fixtures renamed fx_A..E (map in fixture_map.json, applied after the reports were written).
scripts/confirm_qwen_compare.py, tolerance 1e-6: fx_A=null 0/349 differences; fx_B=rung_dependent 0/349; fx_C=planted 0/349; fx_D=instrument_null 0/27; fx_E=secondary_mixed 0/349. All five agree exactly.
Pending: the extra fixtures for LD-only, reversed, note and planted-fail (planted-fail may be unreachable on valid data: the planted control is data-independent by construction).

## Extra fixtures (2026-12-23 14:40 EST)
The reimplementation code was frozen (sha 9000a8cb) before these fixtures existed. Main ran it unchanged:
- ld_only: 0/349 differences
- reversed: 0/349
- with_note: 0/350 (the note key present)

Secondary-passed-without-claim is covered by ld_only and reversed. "planted control failed, not read" is UNREACHABLE on valid data (code-only control; advisor ruling).
**All 8 reachable fixtures agree exactly at 1e-6.**

## Rerun after the `note` wording change (Wed Dec 23 15:00:28 EST 2026)
Only change to either analyzer: `note` now reads "...was not confirmed at the neutral prompt (rung 0)" (was "...does not hold..."). The edit to the reimplementation was made by the cleanup builder (claude-sonnet-5-6), not by the independent writer; no computation changed. DATA_CONTRACT.md section 5 updated to match.
Shas: src/confirm_qwen.py 67661fae -> f300088c; scripts/confirm_qwen_reimpl_analyzer.py 9000a8cb -> 0f15d56f; DATA_CONTRACT.md 1518c00b -> c114f2f0; MANIFEST.sha256 3c2f3236 -> f5650f44.
All 8 fixtures and original reports regenerated (CQ_ANALYZER_SHA = f300088c; code digest 8da0087f). Against the previous set: same 1560 files; every CSV byte-identical; JSON differences only in code_sha256, rung_sha256, rung_file_sha256 and the one `note`. MANIFEST verifies 1560/1560.
scripts/confirm_qwen_compare.py, tolerance 1e-6: fx_A=null 0/349; fx_B=rung_dependent 0/349; fx_C=planted 0/349; fx_D=instrument_null 0/27; fx_E=secondary_mixed 0/349; ld_only 0/349; reversed 0/349; with_note 0/350. **8/8 agree.**
