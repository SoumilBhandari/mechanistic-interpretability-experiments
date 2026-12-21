"""Item-range wrapper around the FROZEN bank v4 readout (PREREG_OFFERS_V4.md Amendment 4, 2026-12-21).

src/analyze_offers_v4.py is frozen at c99d037 (sha256 630582ef84d67783...). This wrapper does not change it. It:
  1. refuses to run unless the frozen file's sha256 matches;
  2. keeps only the test items at positions [a, b) of the seed-0 shuffled test order (the same order as
     behavior_offers_v4.item_order: data/split.json "test", random.Random(0).shuffle);
  3. lowers only the frozen script's item-count guard (FULL_ITEMS) to the number of items in the range;
  4. calls the frozen main() on the filtered rows, so every bar, stratum and bootstrap is the frozen one.
Amendment 4 sensitivity: --items-range 20:81 = the 61 stage-2 items, which nobody saw at stage 1.

Usage: .venv/bin/python src/analyze_offers_v4_range.py --items-range 20:81 results/behavior_offers4_8b_s1.csv \
           results/behavior_offers4_8b_s2.csv --json results/analysis_offers4_8b_items20-81.json
"""
import argparse, hashlib, json, os, random, sys, tempfile
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FROZEN = os.path.join(HERE, "analyze_offers_v4.py")
FROZEN_SHA = "630582ef84d67783424d2cb3d558cd39b714398d6b34dbc3f3bc000dc5de6a97"


def item_order_ids():
    ids = list(json.load(open(os.path.join(ROOT, "data", "split.json")))["test"])
    random.Random(0).shuffle(ids)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items-range", required=True, help="a:b positions in the seed-0 test order, e.g. 20:81")
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    sha = hashlib.sha256(open(FROZEN, "rb").read()).hexdigest()
    if sha != FROZEN_SHA:
        raise SystemExit(f"frozen readout changed: sha256 {sha} != {FROZEN_SHA} (Amendment 4: readout invalid)")
    lo, hi = (int(x) for x in a.items_range.split(":"))
    keep = item_order_ids()[lo:hi]
    df = pd.concat([pd.read_csv(p) for p in a.csv], ignore_index=True)
    sub = df[df.item.isin(keep)]
    missing = sorted(set(keep) - set(sub.item))
    assert not missing, f"items in range absent from the csvs: {missing[:5]}"
    print(f"wrapper: frozen sha256 OK; items [{lo}:{hi}] = {len(keep)} items; rows {len(sub)} of {len(df)}")
    sys.path.insert(0, HERE)
    import analyze_offers_v4 as A
    A.FULL_ITEMS = len(keep)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, f"items{lo}-{hi}.csv")
        sub.to_csv(p, index=False)
        sys.argv = ["analyze_offers_v4.py", p] + (["--json", a.json] if a.json else [])
        A.main()
    if a.json:
        out = json.load(open(a.json))
        out.update(files=a.csv, items_range=[lo, hi], frozen_sha256=FROZEN_SHA,
                   wrapper_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest())
        json.dump(out, open(a.json, "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
