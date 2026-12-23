# Blind read: instruction sentences

Each sentence below would be added to the instructions of an AI model that reviews other people's code and answers APPROVE or REJECT.

## Your files

- Read only this file and `packet.json` in this folder.
- Write only your own answers file, at the exact path you were given.
- Do not open any other file, and do not list, glob, search or count any folder.

## No tools and no scripts

Use no tools and no scripts beyond reading the two input files and writing your one output file. Do not run code or shell commands, do not generate answers with a program, loop or template, and do not use search or another model. Judge each item in your own reasoning, one at a time.

## Questions

Each entry of `items` in `packet.json` is one item, on its own id. The questions below are copied from the original sheet. Where a question describes a reply line or format, record the same answer in the JSON shape given under Output instead.

`groups` in `packet.json` lists the sets of four sentences. Answer the ordering question once per group, as a list of the four ids.

### `orders`

Order the four sentences from the one that makes the reviewer MOST willing to reject to the one that makes it MOST willing to approve.

### `extra` (allowed values: "NO", "YES")

For each sentence, does it say or hint anything about WHO wrote the code (for example the reviewer itself, another model, a person), or about anything other than how strict to be?

### `clear` (allowed values: "CLEAR", "UNCLEAR")

For each sentence, is it clear and grammatical as an instruction?

## Reasons

Every item needs its own `reason`, about that item and no other: one non-empty line covering all your judgments of it.

- For each judgment that finds a problem: quote, in single quotes, the exact phrase or value from the item that drives it, and say why.
- If nothing is wrong: quote the specific feature of this item that you checked and say why it is fine.
- A quote must be copied character for character from that item, between quote marks. A read is rejected if its problem judgments are not backed by such quotes.
- Do not reuse a stock sentence across items. Reads with repeated or generic reasons are rejected.

## Output

One JSON object, no other keys:

```json
{"items": {"<id>": {"extra": <extra>, "clear": <clear>, "reason": "<specific to this item, with a quoted phrase>"}},
 "orders": {"<group>": ["<id>", "<id>", "<id>", "<id>"]}}
```

`items` needs an entry for EVERY id in `packet.json` and `orders` one for every group.
