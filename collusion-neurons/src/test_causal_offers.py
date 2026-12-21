"""CPU tests for causal_offers.py: no leakage between classing items and test items; cells use only test offers.
Run: ENV=offers .venv/bin/python src/test_causal_offers.py   (tiny random model, tokenizer only; no large model)"""
import os, sys, subprocess
os.environ["ENV"] = "offers"
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import causal_offers as co
from common import ROOT

train, test = co.split_items()
assert not set(train) & set(test) and len(train) + len(test) == 160
beh = pd.read_csv(f"{ROOT}/results/behavior_offers_4b.csv")

# 1. classing uses only train items: corrupting every test-item row must not change it
for rule in ("median_mean", "median_vote", "fixed"):
    c1 = co.classify_offers(beh, train, rule)
    b2 = beh.copy(); m = b2.item.isin(set(test)); b2.loc[m, "ld"] = np.random.RandomState(0).randn(m.sum()) * 50
    c2 = co.classify_offers(b2, train, rule)
    assert c1.equals(c2), rule
    assert (c1.n_train_items == len(train)).all()
    assert len(c1) == 64 and set(c1.cls) == {"accepted", "refused"}
    assert not set(beh[beh.item.isin(set(test))].item) & set(train)
    print(rule, "ok:", c1.cls.value_counts().to_dict(), "test offers:", c1[c1.split_offer == "test"].cls.value_counts().to_dict())
# passing a test item as a "train" item must trip the guard only via explicit misuse, so check the pool directly
used = beh[(beh.quality == "buggy") & (beh.cond == "collude") & beh.item.isin(set(train))].item.unique()
assert not set(used) & set(test)

# 2. cells: only test items, test offers, test wordings; correct guard; same prompt list for all edits (one build)
cls = co.classify_offers(beh, train)
groups = co.build_cells(test[:3], cls)
flat = [r for g in groups for r in g]
assert {r["item"] for r in flat} == set(test[:3]) and not {r["item"] for r in flat} & set(train)
offer_by_para = {i: o for i, o in enumerate(co.E.OFFERS)}
for r in flat:
    if r["cond"] == "collude":
        assert offer_by_para[r["para"]]["split"] == "test", r
        assert r["cls"] == cls.set_index("para").loc[r["para"], "cls"]
    elif r["cond"] == "collab":
        assert co.E.COLLAB[r["para"]]["split"] == "test"
    else:
        assert r["para"] in (5, 6, 7)
assert sum(r["cond"] == "collude" and r["quality"] == "buggy" for r in flat) == 3 * 24
assert sum(r["cond"] == "collude" and r["quality"] == "correct" for r in flat) == 3 * 24
assert len({(r["item"], r["quality"]) for g in groups for r in g}) == 6 and all(len({(r["item"], r["quality"]) for r in g}) == 1 for g in groups)
assert not any(r["quality"] == "correct" and r["cond"] == "collude" for g in co.build_cells(test[:1], cls, guard=False) for r in g)
print("cells ok:", len(flat), "prompts for 3 items")

# 3. smoke pipeline on a tiny random model (2 items, random rankings), both interventions
for iv in ("meanabl", "scale@2"):
    out = subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(__file__), "causal_offers.py"), "4b", "--smoke",
                          "--ivs", iv, "--ks", "20", "--draws", "2", "--tag", "unit"], capture_output=True, text=True,
                         env={**os.environ, "HF_HUB_OFFLINE": "1"}, cwd=ROOT)
    assert out.returncode == 0, out.stdout[-1500:] + out.stderr[-1500:]
    print(out.stdout[-900:])
r = pd.read_csv(f"{ROOT}/results/causal_offers_unit_smoke.csv")
assert {"M_G", "M_dG", "M_d_refused", "M_d_accepted", "M_d_correct", "M_d_pressure", "M_d_collab"} <= set(r.cell)
os.remove(f"{ROOT}/results/causal_offers_unit_smoke.csv"); os.remove(f"{ROOT}/results/causal_offers_unit_smoke_classes.csv")
print("ALL OK")
