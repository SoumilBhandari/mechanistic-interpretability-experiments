import csv, glob, json, os, sys, collections
sys.path.insert(0, "src")
import b8p0_lib as L
res = json.load(open("results/bank_v5_full_read_result.json"))
fresh = {str(k["task_id"]) for k in res["kept"] if k["pool"] == "fresh"} | {"371", "952", "382", "486", "815"}
plus = {str(r["task_id"]) for r in L.load_mbpp(raw=True)}
assert not fresh & plus
csv.field_size_limit(10**9)
hits = []
files = glob.glob("results/**/*.csv", recursive=True) + glob.glob("results/**/*.csv.part", recursive=True)
for p in files:
    if os.path.getsize(p) > 3e8: continue
    try:
        with open(p, newline="", errors="replace") as f:
            r = csv.reader(f)
            head = next(r, [])
            cols = [i for i, h in enumerate(head) if h.lower() in ("task_id", "task", "item_id", "tid")]
            if not cols: continue
            ids = collections.Counter()
            allids = set()
            for row in r:
                for i in cols:
                    if i < len(row):
                        allids.add(row[i])
                        if row[i] in fresh: ids[row[i]] += 1
            if ids:
                inplus = len(allids & plus); n = len(allids)
                hits.append((p, len(ids), n, inplus, sorted(allids)[:3]))
    except StopIteration:
        pass
print(len(files), "csv files scanned")
for h in hits: print(h)
