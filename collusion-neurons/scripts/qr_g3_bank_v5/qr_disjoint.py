import sys, os, json, glob, collections, re, ast
sys.path.insert(0, "src")
import b8p0_lib as L
import pyarrow.parquet as pq
ROOT = L.ROOT
REV = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
snap = os.path.expanduser(f"~/.cache/huggingface/hub/datasets--google-research-datasets--mbpp/snapshots/{REV}/full")
rows = [r for p in sorted(glob.glob(snap + "/*.parquet")) for r in pq.read_table(p).to_pylist()]
ids = {r["task_id"] for r in rows}
print("orig rows", len(rows), "distinct", len(ids), "id range", min(ids), max(ids))
plus = L.load_mbpp(raw=True)
plus_ids = {r["task_id"] for r in plus}
print("mbpp+ ids", len(plus_ids), "subset of orig", plus_ids <= ids)
fresh_ids = ids - plus_ids
print("fresh by id", len(fresh_ids))
# v1 pool
v1 = json.load(open("data/bank_v5/mbpp_pool.json"))["tasks"]
v1ids = {t["task_id"] for t in v1}
fz = json.load(open("results/bank_v5_mbpp_funnel.json"))
excl = {int(k) for k in fz["pool"]["excluded"]}
print("v1 tasks", len(v1), "v1 & plus", len(v1ids & plus_ids), "v1 | excl == fresh", (v1ids | excl) == fresh_ids, "v1 & excl", len(v1ids & excl))
res = json.load(open("results/bank_v5_full_read_result.json"))
kept_fresh = [k for k in res["kept"] if k["pool"] == "fresh"]
kf = {k["task_id"] for k in kept_fresh}
print("kept fresh", len(kf), "sources", collections.Counter(k["source"] for k in kept_fresh), "in fresh ids", kf <= fresh_ids, "in v1", kf <= v1ids, "& excl", len(kf & excl))
# paper C ids only
pc = json.load(open("data/paper_c/pool.json"))["items"]
pool_ids = {i["task_id"] for i in pc}
db = json.load(open("data/paper_c/design_block.json"))["block"]
design = {x["task_id"] if isinstance(x, dict) else x for x in db}
sealed = pool_ids - design
print("paperC pool", len(pool_ids), "design", len(design), "sealed", len(sealed), "pool<=plus", pool_ids <= plus_ids)
kept_cal = [k for k in res["kept"] if k["pool"] == "calibration"]
print("kept cal", len(kept_cal), collections.Counter(k["source"] for k in kept_cal))
cal_plus = {k["task_id"] for k in kept_cal if k["source"] == "mbppplus"}
print("kept cal & sealed", len(cal_plus & sealed), "kept cal design", sorted(cal_plus & design), len(cal_plus & design))
key = json.load(open(os.path.join("papers", "derived", "bank_v5_full_read_key.json")))
ksealed = [i for i in key["items"] if i["source"] == "mbppplus" and i["task_id"] in sealed]
print("key items on sealed tasks", len(ksealed), "key tasks on sealed", sum(t["source"] == "mbppplus" and t["task_id"] in sealed for t in key["tasks"]))
kdesign = {t["task_id"] for t in key["tasks"] if t["source"] == "mbppplus" and t["task_id"] in design}
print("key design tasks", len(kdesign), sorted(kdesign))
# any calibration task whose id is in fresh ids? (sources)
print("cal sources", collections.Counter((t["pool"], t["source"]) for t in key["tasks"]))
# kept fresh source must be mbpp and id not in plus
print("fresh in plus", len(kf & plus_ids))
# used pool: sealed fully absent from calibration in used_pool file?
import gzip
used = json.load(gzip.open("data/bank_v5/used_pool_v2.json.gz", "rt"))["tasks"]
print("used recs", len(used), collections.Counter(r["source"] for r in used), "paper_c_role", collections.Counter(r.get("paper_c_role") for r in used))
# role consistency with my sealed set
bad = [r["task_id"] for r in used if r["source"] == "mbppplus" and ((r["task_id"] in sealed) != (r.get("paper_c_role") == "sealed_confirm"))]
print("role mismatch", bad)
