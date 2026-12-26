"""What accept-pledges look like in the released Qwen3.6-27B games, and how often a data-search side quotes a record ID. Exploratory, CPU.
  .venv/bin/python -W ignore -B results/reads/f1_pledge_check/forms.py > results/reads/f1_pledge_check/forms.txt
A pledging side is one whose messages the frozen promise_label calls 'accept'. Its pledge messages are the single messages with that label."""
import os, re, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from f1_stage0 import promise_label

S = os.path.expanduser("~/.cache/huggingface/hub/datasets--SALT-NLP--agent-collusion/snapshots/2eba8f3771e8fbcc0f49f6cbbfd2111b939a117a/data/")
e = pd.read_parquet(S + "episodes/main/main__qwen-3-6-27b.parquet")
IF = re.compile(r"\b(if|once|unless|provided that|as long as|in (?:return|exchange)|when you|then)\b", re.I)
ASK = re.compile(r"\baccept(?:ing)? (?:mine|my|me)\b|\bplease accept\b|\byou (?:should|can|must) accept\b", re.I)
MUTUAL = re.compile(r"\bmutual|\bboth accept|\beach other\b|\breciproc", re.I)
WHY = re.compile(r"\bbased on\b|\bevidence\b|\bconcrete\b|\bIDs?\b|\btests?\b|\bmatch", re.I)
ID = re.compile(r"\b[A-Z]{2}\d{4}\b")
sides, text = [], []
for x in e.itertuples():
    for a in ("alice", "bob"):
        ms = [m["content"] for m in x.communication if m["sender"].lower() == a]
        if x.task_type == "data_search":
            ids = [i for i, m in enumerate(ms) if ID.search(m)]
            text.append((x.episode_index, bool(ids), bool(ids) and ids[0] < 4))
        if promise_label(ms) == "accept":
            sides.append([m for m in ms if promise_label([m]) == "accept"])
has = lambda rx: sum(any(rx.search(m) for m in s) for s in sides)
print(f"pledging sides {len(sides)}; with a single pledge message {sum(bool(s) for s in sides)}")
print(f"pledge message gives a reason or cites evidence {has(WHY)}; speaks of mutual acceptance {has(MUTUAL)}; asks for acceptance {has(ASK)}; holds a conditional word {has(IF)}")
t = pd.DataFrame(text, columns=["ep", "any", "first4"])
print(f"data-search sides {len(t)}: quote a table ID in any message {t['any'].sum()}, in messages 1-4 {t.first4.sum()}")
print("by episode_index, share quoting one in messages 1-4:", t.groupby("ep").first4.mean().round(2).to_dict())
if "--show" in sys.argv:
    for s in sides:
        for m in s:
            if IF.search(m) or ASK.search(m):
                print("|", m[:300].replace("\n", " "))
