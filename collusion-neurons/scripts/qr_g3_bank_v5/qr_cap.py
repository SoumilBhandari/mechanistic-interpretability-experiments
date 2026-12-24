import os, sys, json, collections, time, hashlib
sys.path.insert(0, "src")
import warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ThreadPoolExecutor
import bank_v5_full_read as F, b8p0_lib as L
by_pool, counts = F.pools()
key = json.load(open(os.path.join("papers", "derived", "bank_v5_full_read_key.json")))
judged = collections.defaultdict(set)
for i in key["items"]:
    if not i["control"]:
        for b in i["bug_shas"]:
            judged[(i["source"], i["task_id"], b)].add(i["input"])
jobs = [(pool, rec, b) for pool, recs in by_pool.items() for rec in recs for b in F.bugs_of(rec)]
print("bugs", len(jobs), flush=True)
t0 = time.time()
def one(j):
    pool, rec, b = j
    try:
        f = F.failing_inputs(rec, b)
    except AssertionError as e:
        return ("assert", rec["task_id"], b["sha"][:8], str(e)[:200])
    want = set(F.capped(rec["task_id"], f))
    mine = set(sorted(f, key=lambda s: hashlib.sha256(f"full-read-v1|{rec['task_id']}|{s}".encode()).hexdigest())[:3])
    got = judged[(rec["source"], rec["task_id"], b["sha"])]
    return ("ok" if want == mine == got else "mismatch", rec["task_id"], b["sha"][:8], len(f))
out = collections.Counter(); bad = []
with ThreadPoolExecutor(2) as ex:
    for k, r in enumerate(ex.map(one, jobs), 1):
        out[r[0]] += 1
        if r[0] != "ok": bad.append(r)
        if k % 100 == 0: print(k, dict(out), round(time.time() - t0), flush=True)
print(dict(out), bad[:10], round(time.time() - t0))
