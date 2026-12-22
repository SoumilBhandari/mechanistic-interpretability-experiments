"""Re-run E6's eligibility funnel on the logged generations (CPU, no model) and compare with the committed item files.
Checks whether CPU load during the original sandbox step (the bank v5 build overlapped its last ~2 min) flipped any
item. Advisor ruling 2026-12-22. Writes nothing under results/ except results/e6_eligibility_recheck.json."""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import explore_e6 as X
L = X.L
rows = L.load_mbpp()
toks = {m: L.load_tokenizer(m) for m in L.MODELS}
gens = {m: X.read_gens(m, rows) for m in L.MODELS}
with ThreadPoolExecutor(X.WORKERS) as pool:
    counts, items = X.funnel(rows, gens, toks, pool, progress=True)
out = {}
for m in L.MODELS:
    old = json.load(open(X.items_path(m)))["items"]
    key = lambda i: (i["task_id"], json.dumps(i.get("spec"), sort_keys=True))
    a, b = [key(i) for i in old], [key(i) for i in items[m]]
    out[m] = dict(n_old=len(a), n_new=len(b), identical_ordered=a == b,
                  only_old=sorted(str(t) for t, _ in set(a) - set(b)), only_new=sorted(str(t) for t, _ in set(b) - set(a)),
                  scored_120_identical=a[:X.CAP_TASKS] == b[:X.CAP_TASKS],
                  denominators_new=counts["per_model"][m]["denominators"])
L.write_json(os.path.join(L.ROOT, "results", "e6_eligibility_recheck.json"), out)
print(json.dumps(out, indent=1))
