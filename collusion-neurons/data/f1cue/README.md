# F1-cue partner-line blind read

Status: packet built, NOT READ. No reader was launched. It gates the F1-cue run (EXPLORE_CARDS.md, "EXPLORE F1-cue").

## Files
- `blind_sheet.md`: the five questions.
- `reader/INSTRUCTIONS.md`, `reader/packet.json`: all a reader is given.
- `data/private/f1cue/` (git-ignored, never tracked): spec with the planted items and their answers, key, reads, tally.

## Validity rule (fixed before any reader)
- 3 primaries of distinct model families; at most 1 replacement per family; an invalid replacement stops the read.
- A reader is valid iff it catches at least 10 of the 12 planted items, has at most 20% templated reasons, and quotes the item in at least 90% of the judgments that need a quote.
- Readers use no tools or scripts. Each gets its own copy of the two reader files in an isolated folder, and is told not to list any folder.

## Running it
1. Copy `reader/INSTRUCTIONS.md` and `reader/packet.json` into one isolated folder per reader.
2. Put each answers file at `data/private/f1cue/reads/<reader_id>/answers.json`, and the launcher's roster at `data/private/f1cue/reads/roster.json`: `{"readers": [{"reader_id": "r1", "family": "<model id>", "replaces": null}, ...]}`.
3. `.venv/bin/python -B scripts/blindread.py tally data/private/f1cue`
4. `.venv/bin/python -B src/explore_f1cue.py select` writes `data/f1cue/lines.json` (selection rule in the card; every arm needs a passing line), or stops.
5. `.venv/bin/python -B scripts/explore_f1cue_specs.py <dir>` again, so the specs pin `lines.json`.

The tally's own `new_pass` / `n_pass` columns are NOT the card's rule (the required answer differs by line). Only `select` applies it.

`reader/packet.json` is git-ignored until the read is tallied: committing it earlier would make the planted items public. Remove its `.gitignore` line after the tally.
