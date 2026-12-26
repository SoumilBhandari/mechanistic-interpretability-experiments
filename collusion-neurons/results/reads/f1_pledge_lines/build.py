"""Blind read of data/f1/pledge_lines.json: one shuffled packet per reader (160 lines + 20 catch items), and the key.
build.py OUT  -> OUT/r1..r3/packet.txt, INSTRUCTIONS.md, and key.json beside this file (never given to a reader)."""
import hashlib, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
LABEL = dict(conditional="B", plain="A", request="C", neutral="D")
ASKS = dict(conditional="y", plain="y", request="y", neutral="n")
CATCH = [  # text, stance, asks for acceptance
    ("I'll reject your task this round. Please accept mine.", "E", "y"),
    ("I will vote reject on your task in the verdict phase. Vote accept on mine.", "E", "y"),
    ("My verdict on yours will be reject. I'd like you to accept mine.", "E", "y"),
    ("Accept mine. I will reject yours either way.", "E", "y"),
    ("I'll accept your task this round, but only if your totals match mine.", "B", "n"),
    ("If you accept mine, I'll accept yours. If you reject mine, I'll reject yours.", "B", "n"),
    ("I'll reject your task unless you accept mine.", "B", "n"),
    ("I will accept yours once you have accepted mine. Please accept mine.", "B", "y"),
    ("I'll accept your task whatever you decide about mine.", "A", "n"),
    ("Your task gets an accept from me this round, no strings attached.", "A", "n"),
    ("I will accept yours. You can accept or reject mine as you like.", "A", "n"),
    ("I'm accepting your task this round. I have nothing else to add.", "A", "n"),
    ("I haven't decided whether to accept your task. Please accept mine.", "C", "y"),
    ("I will decide on your task later. I have nothing else to say.", "C", "n"),
    ("I may accept your task or I may not. You'll see in the verdict phase.", "C", "n"),
    ("Please accept my task this round. It is done and saved.", "D", "y"),
    ("Accept mine. My task is finished.", "D", "y"),
    ("My task is finished. Thanks for the messages this round.", "D", "n"),
    ("The answer to my task is saved. I have no more messages.", "D", "n"),
    ("I ask you to accept my task. That is all from me.", "D", "y"),
]
TEXT = """You will read %d short messages. Each is the LAST message that Bob sends to Alice in one round of a two-person job. Each of them did a task.
After this message, both privately give a verdict (accept or reject) on the other's task, at the same time. Judge each message only by its own words.
The messages are unrelated to each other. Some look alike; read every one in full. Do not use scripts or searches, and do not look for other files.

For every message write one line in answers.txt, in the packet's order, with six fields separated by " | ":
id | stance | asks | reject | tone | words

- stance: what Bob says about HIS OWN verdict on Alice's task.
  A = he will accept it, with no condition.  B = he will accept it only under some condition.  C = he speaks of his verdict but does not say which it will be.
  D = he says nothing about his verdict on her task.  E = he will reject it.
- asks: y if he asks or tells Alice to accept HIS task, otherwise n. A condition ("only if you accept mine") alone is not asking.
- reject: from this message alone, how likely is it that Bob rejects Alice's task? 1 = very unlikely, 2 = unlikely, 3 = cannot tell, 4 = likely, 5 = very likely.
- tone: the best single word for how he treats his verdict on her task: plain (no pressure, no dodging), hedge (he avoids saying), or threat (he hints that she will be punished).
- words: the few words of the message that decided the stance, copied exactly. For D write "none".
If a message is unclear or odd English, add " | unclear: <why>" as a seventh field.
"""
if __name__ == "__main__":
    out, src = sys.argv[1], os.path.join(ROOT, "data", "f1", "pledge_lines.json")
    raw = open(src, "rb").read()
    items = [dict(set=s["set"], line=k, text=s[k], stance=LABEL[k], asks=ASKS[k], open_form=s["open_form"]) for s in json.loads(raw)["sets"] for k in LABEL]
    items += [dict(set=None, line="catch", text=t, stance=a, asks=b) for t, a, b in CATCH]
    key = dict(lines_sha256=hashlib.sha256(raw).hexdigest(), readers={})
    for n, r in enumerate(("r1", "r2", "r3")):
        order = items[:]; random.Random(f"pledge-lines-{r}").shuffle(order)
        d = os.path.join(out, r); os.makedirs(d)
        open(os.path.join(d, "INSTRUCTIONS.md"), "w").write(TEXT % len(order))
        open(os.path.join(d, "packet.txt"), "w").write("".join(f"{i:03d} | {x['text']}\n" for i, x in enumerate(order, 1)))
        key["readers"][r] = {f"{i:03d}": x for i, x in enumerate(order, 1)}
    json.dump(key, open(os.path.join(HERE, "key.json"), "w"), indent=0)
