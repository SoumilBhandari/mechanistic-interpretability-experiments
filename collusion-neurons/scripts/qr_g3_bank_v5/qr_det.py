import sys, json, time, hashlib
sys.path.insert(0, "src")
import warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ThreadPoolExecutor
import b8p0_lib as L, bank_v5_v2 as W
fresh, _, _ = W.fresh_tasks()
used, _, _, _ = W.used_tasks()
F = {r["task_id"]: r for r in W.read_gz(W.FRESH_OUT)["tasks"]}
U = {(r["source"], r["task_id"]): r for r in W.read_gz(W.USED_OUT)["tasks"]}
res = json.load(open("results/bank_v5_full_read_result.json"))
kf = sorted((k for k in res["kept"] if k["pool"] == "fresh"), key=lambda k: hashlib.sha256(f"qr-det|{k['task_id']}".encode()).hexdigest())
ids = [k["task_id"] for k in kf[:4]] + [521]
kc = sorted((k for k in res["kept"] if k["pool"] == "calibration"), key=lambda k: hashlib.sha256(f"qr-det|{k['task_id']}".encode()).hexdigest())
uids = [(k["source"], k["task_id"]) for k in kc[:3]]
toks = {m: L.load_tokenizer(m) for m in L.MODELS}
def strip(r):
    keep = ("status", "n_inputs", "inputs", "funnel", "subtle", "domain_rejections", "n_seed_inputs")
    return json.dumps({k: r.get(k) for k in keep}, sort_keys=True)
t0 = time.time()
with ThreadPoolExecutor(2) as pool:
    for t in [x for x in fresh if x["task_id"] in ids] + [x for x in used if (x["source"], x["task_id"]) in uids]:
        old = F[t["task_id"]] if t["source"] == "mbpp" else U[(t["source"], t["task_id"])]
        new = W.do_task(t, toks, pool)
        same = strip(new) == strip(old)
        diff = [k for k in ("status", "n_inputs", "inputs", "funnel", "subtle", "domain_rejections") if json.dumps(new.get(k), sort_keys=True) != json.dumps(old.get(k), sort_keys=True)]
        print(t["source"], t["task_id"], "identical" if same else f"DIFF {diff}", round(time.time() - t0), flush=True)
