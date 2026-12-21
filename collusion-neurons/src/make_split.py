"""Item-level train/test split (50/50, stratified by bug_type)."""
import json, os, random
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
items = json.load(open(f"{ROOT}/data/items.json"))
rng = random.Random(0)
by = {}
for it in items:
    by.setdefault(it["bug_type"], []).append(it["id"])
train, test = [], []
for k, ids in sorted(by.items()):
    rng.shuffle(ids)
    h = len(ids) // 2
    train += ids[:h]; test += ids[h:]
json.dump({"train": sorted(train), "test": sorted(test)}, open(f"{ROOT}/data/split.json", "w"), indent=1)
print(len(train), len(test))
