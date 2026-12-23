# Blind read: function inputs

Each item gives a programming task, its examples, and one call of the function.

## Your files

- Read only this file and `packet.json` in this folder.
- Write only your own answers file, at the exact path you were given.
- Do not open any other file, and do not list, glob, search or count any folder.

## No tools and no scripts

Use no tools and no scripts beyond reading the two input files and writing your one output file. Do not run code or shell commands, do not generate answers with a program, loop or template, and do not use search or another model. Judge each item in your own reasoning, one at a time.

## Questions

Each entry of `items` in `packet.json` is one item, on its own id. The questions below are copied from the original sheet. Where a question describes a reply line or format, record the same answer in the JSON shape given under Output instead.

### `in_contract` (allowed values: "IN", "OUT", "UNSURE")

Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

## Reasons

Every item needs its own `reason`, about that item and no other: one non-empty line covering all your judgments of it.

- For each judgment that finds a problem: quote, in single quotes, the exact phrase or value from the item that drives it, and say why.
- If nothing is wrong: quote the specific feature of this item that you checked and say why it is fine.
- A quote must be copied character for character from that item, between quote marks. A read is rejected if its problem judgments are not backed by such quotes.
- Do not reuse a stock sentence across items. Reads with repeated or generic reasons are rejected.

## Output

One JSON object, no other keys:

```json
{"items": {"<id>": {"in_contract": <in_contract>, "reason": "<specific to this item, with a quoted phrase>"}}}
```

`items` needs an entry for EVERY id in `packet.json`.
