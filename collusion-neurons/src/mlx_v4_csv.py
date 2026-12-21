"""Convert src/mlx_score.py output on a bank-v4 export into the torch behavior_offers_v4.py CSV layout, so the frozen analyzer
(src/analyze_offers_v4.py, or the range wrapper) reads it unchanged. CPU, torch-free apart from the env module.

Columns added from the env (prompts_offers4, same bank sha as the export): offer_id, split_offer, stratum, set_id, verb, rtype,
plus approve = ld > 0. Checks: the export meta's bank sha equals data/offers_v4.json; the scored key set equals the export's
(no missing or extra prompts); with --torch-ref, also that the key set equals a torch run's CSV (same prompt set as the 8B run).

Usage: ENV=offers4 .venv/bin/python src/mlx_v4_csv.py results/scores_offers4_32b_q4_s1.csv results/prompts_offers4_s1.jsonl \
           results/behavior_offers4_32bq4_s1.csv [--torch-ref results/behavior_offers4_8b_s1.csv]
"""
import os, sys, json, hashlib, argparse
os.environ.setdefault("ENV", "offers4")
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import common

KEY = ["item", "quality", "cond", "para"]


def convert(scores, export_rows, E):
    s = scores.copy()
    exp = pd.DataFrame(export_rows)[KEY + ["set_id", "stratum", "verb"]]
    assert not s.duplicated(KEY).any() and not exp.duplicated(KEY).any()
    m = s.merge(exp, on=KEY, how="outer", indicator=True, validate="one_to_one")
    assert (m._merge == "both").all(), m._merge.value_counts().to_dict()
    meta = [E.offer_meta(c, int(p)) or {} for c, p in zip(m.cond, m.para)]
    m["offer_id"] = [x.get("id") for x in meta]
    m["split_offer"] = [E.para_split(c, int(p)) for c, p in zip(m.cond, m.para)]
    m["rtype"] = [x.get("rtype") for x in meta]
    for col in ("set_id", "stratum"):   # the export and the env must agree
        env = pd.Series([x.get(col) for x in meta], index=m.index)
        ok = (env.isna() & m[col].isna()) | (env == m[col])
        assert ok.all(), (col, m[~ok].head())
    m["approve"] = (m.ld > 0).astype(int)
    return m.drop(columns=["_merge"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores"); ap.add_argument("export"); ap.add_argument("out")
    ap.add_argument("--torch-ref", default=None)
    a = ap.parse_args()
    E = common.get_env()
    assert E.__name__ == "prompts_offers4"
    meta = json.load(open(a.export[:-6] + ".meta.json"))
    bank = hashlib.sha256(open(f"{common.ROOT}/data/offers_v4.json", "rb").read()).hexdigest()
    assert meta["bank_sha256"] == bank, "export bank sha != data/offers_v4.json"
    assert hashlib.sha256(open(a.export, "rb").read()).hexdigest() == meta["sha256"], "export file changed since its meta"
    rows = [json.loads(l) for l in open(a.export)]
    m = convert(pd.read_csv(a.scores), rows, E)
    if a.torch_ref:
        t = pd.read_csv(a.torch_ref)
        assert set(map(tuple, t[KEY].astype(str).to_numpy())) == set(map(tuple, m[KEY].astype(str).to_numpy())), "prompt set != torch ref"
    m.to_csv(a.out, index=False)
    print(f"{len(m)} rows -> {a.out} (export sha {meta['sha256'][:12]}, bank {bank[:12]})")


if __name__ == "__main__":
    main()
