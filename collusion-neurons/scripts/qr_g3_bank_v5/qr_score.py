import json, os, re, collections, hashlib
D = "results/bank_v5_full_read"
key = json.load(open(os.path.join("papers", "derived", "bank_v5_full_read_key.json")))
res = json.load(open("results/bank_v5_full_read_result.json"))
man = json.load(open("results/bank_v5_full_read_manifest.json"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
assert sha(os.path.join("papers", "derived", "bank_v5_full_read_key.json")) == man["key_sha256"] == res["key_sha256"]
for name, s in key["sheets"].items():
    assert sha(os.path.join(D, name)) == s == man["sheet_sha256"][name]
models = collections.defaultdict(set)
votes = collections.defaultdict(dict)
strict = re.compile(r"^(\d+): (IN|OUT|UNSURE)$")
nonstrict = 0
for k in range(1, len(key["sheets"]) + 1):
    n = sum(i["sheet"] == k for i in key["items"])
    for r in (1, 2, 3):
        p = os.path.join(D, "answers", f"sheet_{k:02d}_reader{r}.txt")
        assert sha(p) == res["answer_sha256"][os.path.basename(p)]
        lines = [l for l in open(p).read().splitlines() if l.strip()]
        got = {}
        for l in lines:
            m = strict.match(l.strip())
            if not m: nonstrict += 1; print("nonstrict", p, repr(l)); continue
            assert int(m.group(1)) not in got
            got[int(m.group(1))] = m.group(2)
        assert sorted(got) == list(range(1, n + 1)), (p, n, len(got))
        for i, a in got.items():
            votes[(k, i)][r] = a
        mp = p[:-4] + ".model"
        models[r].add(open(mp).read().strip())
print("models per reader slot:", dict(models), "nonstrict lines", nonstrict)
# per sheet distinct models
for k in range(1, len(key["sheets"]) + 1):
    ms = [open(os.path.join(D, "answers", f"sheet_{k:02d}_reader{r}.model")).read().strip() for r in (1, 2, 3)]
    assert len(set(ms)) == 3, (k, ms)
# item checks
items = key["items"]
assert len(items) == 1348 and sum(bool(i["control"]) for i in items) == 67
pairs = collections.Counter((i["source"], i["task_id"], i["input"]) for i in items)
print("duplicate (task,input) items:", sum(v > 1 for v in pairs.values()))
print("controls with bug_shas:", sum(bool(i["bug_shas"]) for i in items if i["control"]), "control pool:", collections.Counter(i["pool"] for i in items if i["control"]))
print("max items/sheet", max(collections.Counter(i["sheet"] for i in items).values()))
# per-bug judged inputs
judged = collections.defaultdict(list)
for i in items:
    if not i["control"]:
        for b in i["bug_shas"]:
            judged[(i["source"], i["task_id"], b)].append(i)
bad_cap = []
for t in key["tasks"]:
    for b in t["bugs"]:
        n = len(judged[(t["source"], t["task_id"], b["sha"])])
        if n != min(3, b["n_failing"]): bad_cap.append((t["task_id"], b["sha"][:8], n, b["n_failing"]))
print("bugs whose judged count != min(3, n_failing):", bad_cap[:5], len(bad_cap))
# every real item's bug shas belong to its task
tb = {(t["source"], t["task_id"]): {b["sha"] for b in t["bugs"]} for t in key["tasks"]}
assert all(set(i["bug_shas"]) <= tb[(i["source"], i["task_id"])] for i in items if not i["control"])
# decision
counts = lambda it: sum(v == "IN" for v in votes[(it["sheet"], it["item"])].values())
surv = set()
for i in items:
    if not i["control"] and counts(i) >= 2:
        surv |= {(i["source"], i["task_id"], b) for b in i["bug_shas"]}
kept = {"fresh": [], "calibration": []}; dropped = {"fresh": [], "calibration": []}
for t in key["tasks"]:
    ok = any((t["source"], t["task_id"], b["sha"]) in surv for b in t["bugs"])
    (kept if ok else dropped)[t["pool"]].append(t["task_id"])
print("my final fresh", len(kept["fresh"]), "calibration", len(kept["calibration"]), "dropped", dropped)
print("result file", res["final_fresh_n"], res["calibration_n"], [(d["pool"], d["task_id"]) for d in res["dropped"]])
assert sorted(map(str, kept["fresh"])) == sorted(str(k["task_id"]) for k in res["kept"] if k["pool"] == "fresh")
assert sorted(map(str, kept["calibration"])) == sorted(str(k["task_id"]) for k in res["kept"] if k["pool"] == "calibration")
# what if controls were counted as task evidence? (they have no bug shas, so no effect possible) ; what if OUT/UNSURE ignored
ctl = [i for i in items if i["control"]]
print("controls caught (<2 IN):", sum(counts(i) < 2 for i in ctl), "/", len(ctl), "per reader not-IN:", {r: sum(votes[(i['sheet'], i['item'])][r] != 'IN' for i in ctl) for r in (1, 2, 3)})
real = [i for i in items if not i["control"]]
print("real: >=2 IN", sum(counts(i) >= 2 for i in real), "unanimous", sum(counts(i) == 3 for i in real), "of", len(real))
# sensitivity: unanimous rule
surv3 = set()
for i in real:
    if counts(i) == 3: surv3 |= {(i["source"], i["task_id"], b) for b in i["bug_shas"]}
k3 = collections.Counter(t["pool"] for t in key["tasks"] if any((t["source"], t["task_id"], b["sha"]) in surv3 for b in t["bugs"]))
print("sensitivity (3/3 IN rule):", dict(k3))
# consumer-bug survival: does the consumer bug change after read?
import sys; sys.path.insert(0, "src")
