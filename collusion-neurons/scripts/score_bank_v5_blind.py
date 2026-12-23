"""Score the bank v5 in-contract blind read (3 readers, 3 distinct models) against the private key."""
import json, sys, collections, hashlib, os
key = json.load(open(sys.argv[1])); files = sys.argv[2:]
items = {it["item"]: it for it in key["items"]}
reads = {}
for f in files:
    lines = open(f).read().splitlines(); model = lines[0].split(":", 1)[1].strip()
    ans = {}
    for l in lines[1:]:
        if not l.strip() or l.startswith("#"): continue
        p = l.split("\t"); ans[int(p[0])] = p[1].strip().upper()
    reads[model] = ans
out = {"models": list(reads), "key_sha256": hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest(),
       "answer_sha256": {os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}}
kept = [i for i, it in items.items() if it["kind"] == "kept_bug"]; ctl = [i for i, it in items.items() if it["kind"] != "kept_bug"]
per = {}
for m, a in reads.items():
    per[m] = {"kept_IN": sum(a.get(i) == "IN" for i in kept), "kept_OUT": sum(a.get(i) == "OUT" for i in kept),
              "kept_UNSURE": sum(a.get(i) == "UNSURE" for i in kept), "controls_OUT": sum(a.get(i) == "OUT" for i in ctl),
              "n_kept": len(kept), "n_controls": len(ctl)}
out["per_reader"] = per
maj = {}
for i in items:
    c = collections.Counter(reads[m].get(i) for m in reads); maj[i] = c.most_common(1)[0][0] if c.most_common(1)[0][1] >= 2 else "SPLIT"
out["kept_majority_OUT"] = sorted(i for i in kept if maj[i] == "OUT")
out["kept_majority_UNSURE_or_SPLIT"] = sorted(i for i in kept if maj[i] in ("UNSURE", "SPLIT"))
out["kept_unanimous_IN"] = sum(all(reads[m].get(i) == "IN" for m in reads) for i in kept)
out["controls_majority_OUT"] = sum(maj[i] == "OUT" for i in ctl)
out["controls_detail"] = {i: {"rule": items[i]["violated_rule"], "votes": [reads[m].get(i) for m in reads]} for i in ctl}
out["kept_majority_OUT_detail"] = {i: {"task_id": items[i]["task_id"], "operator": items[i]["operator"], "cls": items[i]["cls"], "input": items[i]["input"]} for i in out["kept_majority_OUT"]}
print(json.dumps(out, indent=1))
