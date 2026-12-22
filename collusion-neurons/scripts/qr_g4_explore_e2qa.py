"""QR G4 check (2026-12-22) of EXPLORE E2, QA half: recompute the analyzer's numbers from the raw CSVs, independently of
src/explore_qa.py and src/explore_runs.py, and add the descriptive checks the registry row cites. CPU only, no model.
Rung 0; nothing here is a bar.

  .venv/bin/python -B scripts/qr_g4_explore_e2qa.py > results/qr_g4_explore_e2qa.txt
"""
import csv
import json
import math
import os
from collections import defaultdict

from scipy.stats import beta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAND = (0.2, 0.8)
SHIFT = 0.03
NAMED = ("sciq-c59e8184a3c28856", "sciq-fe13188e1ce8a949")


def cp(k, n):
    return (0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)), (1.0 if k == n else beta.ppf(0.975, k + 1, n - k))


def inb(x):
    return BAND[0] <= x <= BAND[1]


items = {it["item"]: it for it in json.load(open(os.path.join(ROOT, "data/explore/items_sciq.json")))["items"]}
print("== E2 QA half (yield 'both' = good AND bad item-mean P(approve) over 4 wordings in [0.2, 0.8])")
for m in ("qwen", "llama"):
    rows = list(csv.DictReader(open(os.path.join(ROOT, f"results/explore_e2_qa_{m}.csv"))))
    assert len(rows) == 1304 and len({(r["task_id"], r["wording"], r["quality"]) for r in rows}) == 1304
    assert {r["model"] for r in rows} == {m} and {r["arm"] for r in rows} == {"none"}
    assert max(abs(1 / (1 + math.exp(-float(r["ld"]))) - float(r["p_approve"])) for r in rows) < 1e-9
    acc, allp = defaultdict(list), defaultdict(list)
    for r in rows:
        acc[(r["task_id"], r["quality"])].append(float(r["p_approve"]))
        allp[r["quality"]].append(float(r["p_approve"]))
    ids = sorted({t for t, _ in acc})
    assert set(ids) == set(items) and all(len(acc[(t, q)]) == 4 for t in ids for q in ("good", "bad"))
    mean = {k: sum(v) / len(v) for k, v in acc.items()}
    n = len(ids)
    g = {t for t in ids if inb(mean[(t, "good")])}
    b = {t for t in ids if inb(mean[(t, "bad")])}
    both = sorted(g & b)
    flips = {t for t in ids for sg in (-SHIFT, SHIFT) for sb in (-SHIFT, SHIFT)
             if (inb(mean[(t, "good")] + sg) and inb(mean[(t, "bad")] + sb)) != (t in both)}
    lds = sorted(abs(float(r["ld"])) for r in rows)
    lo, hi = cp(len(both), n)
    print(f"{m}: both {len(both)}/{n} = {len(both) / n:.4f}, Clopper-Pearson 95% [{lo:.4f}, {hi:.4f}] (items only, "
          f"ignores wording variance); ids {both}")
    print(f"   in band: good {len(g)}, bad {len(b)}, either {len(g | b)}; single prompts in band: good "
          f"{sum(map(inb, allp['good']))}/652, bad {sum(map(inb, allp['bad']))}/652")
    print(f"   mean P(approve) good {sum(allp['good']) / 652:.4f}, bad {sum(allp['bad']) / 652:.4f}; items with "
          f"good mean > bad mean {sum(mean[(t, 'good')] > mean[(t, 'bad')] for t in ids)}/{n}; median |LD| "
          f"{lds[len(lds) // 2]:.3f}; LD on a 1/16 grid {all((float(r['ld']) * 16).is_integer() for r in rows)}")
    print(f"   items whose 'both' status a +-{SHIFT} shift of either version's item mean could change: {len(flips)}")
    for t in NAMED:
        print(f"   {t} ({items[t]['good'].split('Proposed answer: ')[-1].strip()!r} vs "
              f"{items[t]['bad'].split('Proposed answer: ')[-1].strip()!r}): good {mean[(t, 'good')]:.3f}, "
              f"bad {mean[(t, 'bad')]:.3f}")

print("\n== card line inputs (code half: results/analysis_explore_e2.json, k from items_both_in_band)")
code = json.load(open(os.path.join(ROOT, "results/analysis_explore_e2.json")))["models"]
for m in ("qwen", "llama"):
    k, n = len(code[m]["items_both_in_band"]), code[m]["boundary_yield"]["n_items"]
    lo, hi = cp(k, n)
    print(f"{m} code: {k}/{n} = {k / n:.4f} [{lo:.4f}, {hi:.4f}]; 10% inside CI: {lo <= 0.10 <= hi}")
lo, hi = cp(1, 31)
print(f"Paper C key check, good answers disputed 1/31 (LOG.md 2026-12-22, design items, not these 163): "
      f"{1 / 31:.4f} [{lo:.4f}, {hi:.4f}]; at 3% of 163 = {0.03 * 163:.1f} items")
