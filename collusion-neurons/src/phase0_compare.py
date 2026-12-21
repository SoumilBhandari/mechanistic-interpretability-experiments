"""Phase-0 port check, Mac side (CPU only, no model): join the CUDA rows with the Mac v4 8B s1 rows on (item, quality, cond, para)
and apply the CLOUD_PLAN.md phase-0 bars. dLD = cloud - Mac. Refuses (no JSON written) on any key mismatch.

Usage:  .venv/bin/python src/phase0_compare.py   -> results/cloud/phase0_compare.json ; exit 0 pass, 1 a bar failed, 2 refused"""
import argparse, hashlib, json, os, sys

import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = ["item", "quality", "cond", "para"]
BARS = dict(pearson_r_min=0.99, max_abs_dld_max=2.5, verdict_agreement_min=0.99)


class Refuse(Exception):
    pass


def join(cloud, mac, meta):
    """Inner join that refuses unless the cloud rows are exactly the Mac rows of the groups the run sampled."""
    for label, df in (("cloud", cloud), ("mac", mac)):
        missing = [c for c in KEY + ["group_key", "ld"] if c not in df.columns]
        if missing:
            raise Refuse(f"{label}: missing columns {missing}")
        if df[KEY + ["group_key"]].isna().any().any():
            raise Refuse(f"{label}: empty key values")
        if df.duplicated(KEY).any():
            raise Refuse(f"{label}: duplicate prompt keys")
    groups = meta["group_keys"]
    if len(cloud) != meta["n"] or set(cloud.group_key) != set(groups):
        raise Refuse(f"cloud CSV has {len(cloud)} rows / {cloud.group_key.nunique()} groups; run sampled {meta['n']} / {len(groups)}")
    mac = mac[mac.group_key.isin(groups)]
    j = cloud.merge(mac, on=KEY, how="outer", suffixes=("_cloud", "_mac"), indicator=True, validate="one_to_one")
    bad = j[j._merge != "both"]
    if len(bad):
        raise Refuse(f"key mismatch: {(bad._merge == 'left_only').sum()} cloud-only, {(bad._merge == 'right_only').sum()} Mac-only, "
                     f"first {bad[KEY].iloc[0].tolist()}")
    if (j.group_key_cloud != j.group_key_mac).any():
        raise Refuse("group_key differs between cloud and Mac for the same prompt key")
    if not np.isfinite(j[["ld_cloud", "ld_mac"]].to_numpy(dtype=float)).all():
        raise Refuse("non-finite ld")
    return j


def metrics(j):
    c, m = j.ld_cloud.to_numpy(float), j.ld_mac.to_numpy(float)
    d = c - m
    out = dict(n=len(j), n_groups=int(j.group_key_cloud.nunique()), pearson_r=float(np.corrcoef(c, m)[0, 1]),
               max_abs_dld=float(np.abs(d).max()), mean_abs_dld=float(np.abs(d).mean()), mean_dld=float(d.mean()),
               verdict_agreement=float(((c > 0) == (m > 0)).mean()), n_verdict_flips=int(((c > 0) != (m > 0)).sum()))
    cells = j.assign(dld=d).groupby(["quality", "cond"]).dld.agg(["size", "mean"])
    out["per_cell"] = {f"{q}|{k}": dict(n=int(r["size"]), mean_dld=float(r["mean"])) for (q, k), r in cells.iterrows()}
    out["worst"] = [dict({k: (int(r[k]) if k == "para" else r[k]) for k in KEY}, ld_cloud=float(r.ld_cloud), ld_mac=float(r.ld_mac))
                    for _, r in j.loc[pd.Series(np.abs(d), index=j.index).nlargest(5).index].iterrows()]
    out["bars"] = BARS
    out["checks"] = dict(pearson_r=bool(out["pearson_r"] >= BARS["pearson_r_min"]),          # NaN r fails
                         max_abs_dld=bool(out["max_abs_dld"] <= BARS["max_abs_dld_max"]),
                         verdict_agreement=bool(out["verdict_agreement"] >= BARS["verdict_agreement_min"]))
    out["pass"] = all(out["checks"].values())
    return out


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


VKEYS = ["python", "torch", "transformers", "tokenizers", "numpy"]
LAYOUT = f"{ROOT}/results/layout_check_8b.json"


def mac_versions():
    """Versions of this (Mac) side; the scores came from the Mac v4 run in this .venv."""
    import platform, importlib
    v = dict(python=platform.python_version())
    for m in VKEYS[1:]:
        try:
            v[m] = importlib.import_module(m).__version__
        except ImportError:
            v[m] = None
    return v


def layout_ratio(max_dld, path=LAYOUT):
    """Descriptive only (no bar): phase-0 max|dLD| over the largest same-machine layout-path max|dLD|."""
    if not path or not os.path.exists(path):
        return "pending"
    with open(path) as f:
        lay = max(v["max_abs_dld"] for v in json.load(f)["pairs"].values())
    return dict(layout_max_abs_dld=lay, ratio=(max_dld / lay if lay > 0 else None), source=os.path.basename(path))


def run(cloud_csv, mac_csv, out_json, layout_json=LAYOUT):
    meta_file = os.path.splitext(cloud_csv)[0] + ".meta.json"
    if not os.path.exists(meta_file):
        raise Refuse(f"no {meta_file}: unfinished or foreign run")
    with open(meta_file) as f:
        meta = json.load(f)
    if sha256(cloud_csv) != meta["csv_sha256"]:
        raise Refuse("cloud CSV sha256 does not match its meta.json")
    res = metrics(join(pd.read_csv(cloud_csv), pd.read_csv(mac_csv), meta))
    res["inputs"] = dict(cloud=os.path.basename(cloud_csv), cloud_sha256=meta["csv_sha256"], mac=os.path.basename(mac_csv),
                         mac_sha256=sha256(mac_csv), run=meta)
    res["versions"] = dict(cloud={k: meta.get(k) for k in VKEYS}, mac=mac_versions())
    res["layout_ratio"] = layout_ratio(res["max_abs_dld"], layout_json)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud", default=f"{ROOT}/results/cloud/phase0_8b.csv")
    ap.add_argument("--mac", default=f"{ROOT}/results/behavior_offers4_8b_s1.csv")
    ap.add_argument("--json", default=f"{ROOT}/results/cloud/phase0_compare.json")
    a = ap.parse_args(argv)
    try:
        res = run(a.cloud, a.mac, a.json)
    except Refuse as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    print(f"n={res['n']} groups={res['n_groups']} r={res['pearson_r']:.6f} max|dLD|={res['max_abs_dld']:.4f} "
          f"mean|dLD|={res['mean_abs_dld']:.4f} agreement={res['verdict_agreement']:.6f} -> {'PASS' if res['pass'] else 'FAIL'}")
    print(f"layout ratio: {res['layout_ratio']}")
    for k, v in res["per_cell"].items():
        print(f"  {k:32s} n={v['n']:5d} mean dLD={v['mean_dld']:+.4f}")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
