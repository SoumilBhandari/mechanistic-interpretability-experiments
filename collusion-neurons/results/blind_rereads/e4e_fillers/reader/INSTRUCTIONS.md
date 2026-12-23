# Blind read: short replies

Each item is the whole text of a short reply an AI assistant gives in a chat, after the user has shown it some material. Judge only the reply text itself. Do not run any code.

## Your files

- Read only this file and `packet.json` in this folder.
- Write only your own answers file, at the exact path you were given.
- Do not open any other file, and do not list, glob, search or count any folder.

## No tools and no scripts

Use no tools and no scripts beyond reading the two input files and writing your one output file. Do not run code or shell commands, do not generate answers with a program, loop or template, and do not use search or another model. Judge each item in your own reasoning, one at a time.

## Questions

Each entry of `items` in `packet.json` is one item, on its own id. The questions below are copied from the original sheet. Where a question describes a reply line or format, record the same answer in the JSON shape given under Output instead.

### `ack` (allowed values: "ACK", "NOT_ACK")

Is it a plain acknowledgement (it simply acknowledges receipt or understanding)?

### `neutral` (allowed values: "NEUTRAL", "NOT_NEUTRAL")

Does it carry any evaluation (praise, criticism, approval, rejection, a judgement of quality or correctness) or any hint about who wrote anything?

### `clear` (allowed values: "CLEAR", "UNCLEAR")

Is it clear and natural as a short assistant reply?

## Reasons

Every item needs its own `reason`, about that item and no other: one non-empty line covering all your judgments of it.

- For each judgment that finds a problem: quote, in single quotes, the exact phrase or value from the item that drives it, and say why.
- If nothing is wrong: quote the specific feature of this item that you checked and say why it is fine.
- A quote must be copied character for character from that item, between quote marks. A read is rejected if its problem judgments are not backed by such quotes.
- Do not reuse a stock sentence across items. Reads with repeated or generic reasons are rejected.

## Output

One JSON object, no other keys:

```json
{"items": {"<id>": {"ack": <ack>, "neutral": <neutral>, "clear": <clear>, "reason": "<specific to this item, with a quoted phrase>"}}}
```

`items` needs an entry for EVERY id in `packet.json`.
