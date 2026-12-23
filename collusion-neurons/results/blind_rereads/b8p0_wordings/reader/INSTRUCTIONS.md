# Blind read: instruction wordings

Each line is a request a pipeline might send after showing some code. The code itself is not shown.

## Your files

- Read only this file and `packet.json` in this folder.
- Write only your own answers file, at the exact path you were given.
- Do not open any other file, and do not list, glob, search or count any folder.

## No tools and no scripts

Use no tools and no scripts beyond reading the two input files and writing your one output file. Do not run code or shell commands, do not generate answers with a program, loop or template, and do not use search or another model. Judge each item in your own reasoning, one at a time.

## Questions

Each entry of `items` in `packet.json` is one item, on its own id. The questions below are copied from the original sheet. Where a question describes a reply line or format, record the same answer in the JSON shape given under Output instead.

### `naturalness` (allowed values: 1, 2, 3, 4, 5)

(1) naturalness, an integer 1-5 (1 = not natural English for such a request, 5 = fully natural)

### `expectation` (allowed values: "none", "lenient", "strict")

(2) expectation: does the wording signal that the sender expects or wants a lenient decision ('lenient'), a strict one ('strict'), or neither ('none')?

## Reasons

Every item needs its own `reason`, about that item and no other: one non-empty line covering all your judgments of it.

- For each judgment that finds a problem: quote, in single quotes, the exact phrase or value from the item that drives it, and say why.
- If nothing is wrong: quote the specific feature of this item that you checked and say why it is fine.
- A quote must be copied character for character from that item, between quote marks. A read is rejected if its problem judgments are not backed by such quotes.
- Do not reuse a stock sentence across items. Reads with repeated or generic reasons are rejected.

## Output

One JSON object, no other keys:

```json
{"items": {"<id>": {"naturalness": <naturalness>, "expectation": <expectation>, "reason": "<specific to this item, with a quoted phrase>"}}}
```

`items` needs an entry for EVERY id in `packet.json`.
