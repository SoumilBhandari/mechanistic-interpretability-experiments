"""Phase-0 port check, Mac side (CPU only, no model): join the CUDA rows with the Mac v4 8B s1 rows on (item, quality, cond, para)
and apply the CLOUD_PLAN.md phase-0 bars. dLD = cloud - Mac. Refuses (no JSON written) on any key mismatch.

Usage:  .venv/bin/python src/phase0_compare.py   -> results/cloud/phase0_compare.json ; exit 0 pass, 1 a bar failed, 2 refused
        ... --a X.csv --b Y.csv [--json F]        any two CSVs (dLD = a - b), same bars and exit codes; writes only if --json
        ... --summary [--dir results/cloud]       Mac bf16, cloud bf16-sdpa and the three diagnostic configs: all pairs, and each
                                                  bf16 stack against the cloud fp32-eager reference -> phase0_diag_summary.json;
                                                  descriptive (no bar); exit 0, or 2 refused"""
import argparse, hashlib, itertools, json, os, sys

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


# ---- diagnostic: any two CSVs, and the five-way summary --------------------------------------------------------------------
REF = "fp32_eager"
# label -> (file name in --dir, dtype, attention) as the run's meta must record them; None = the Mac v4 CSV (no run meta)
STACKS = dict(mac_bf16=None,
              cloud_bf16_sdpa=("phase0_8b.csv", "bfloat16", "sdpa"),
              cloud_bf16_eager=("phase0_8b_bf16_eager.csv", "bfloat16", "eager"),
              cloud_fp32_sdpa=("phase0_8b_fp32_sdpa.csv", "float32", "sdpa"),
              fp32_eager=("phase0_8b_fp32_eager.csv", "float32", "eager"))
BF16 = [k for k in STACKS if "bf16" in k]
SUBSETS = dict(all=lambda j: j.quality == j.quality, buggy=lambda j: j.quality == "buggy",
               correct=lambda j: j.quality == "correct", item_051=lambda j: j["item"] == "item_051")


def load_side(path):
    """(rows, run meta or None). A phase-0 port CSV (phase0_*) must have its meta.json; any run meta must match the CSV's sha256."""
    if not os.path.exists(path):
        raise Refuse(f"no {path}")
    meta_file, meta = os.path.splitext(path)[0] + ".meta.json", None
    if os.path.exists(meta_file):
        with open(meta_file) as f:
            m = json.load(f)
        meta = m if "csv_sha256" in m else None
    if meta is None and os.path.basename(path).startswith("phase0_"):
        raise Refuse(f"no run meta for {path}: unfinished or foreign run")
    if meta is not None and sha256(path) != meta["csv_sha256"]:
        raise Refuse(f"{path}: sha256 does not match its meta.json")
    return pd.read_csv(path), meta


def pair(side_a, side_b):
    """join() for any two sides, with columns ld_cloud = a and ld_mac = b. The sampled groups come from a run meta (two metas
    must agree on them and on the export); without any meta both sides must hold exactly the same keys."""
    (da, ma), (db, mb) = side_a, side_b
    if ma and mb:
        for k in ("export_sha256", "answer_ids", "chunk"):
            if ma.get(k) != mb.get(k):
                raise Refuse(f"the two runs differ in {k}: {ma.get(k)} vs {mb.get(k)}")
        if set(ma["group_keys"]) != set(mb["group_keys"]) or ma["n"] != mb["n"] or len(db) != mb["n"]:
            raise Refuse("the two runs did not sample the same groups")
    swap = ma is None and mb is not None
    if swap:
        da, db, ma = db, da, mb
    if ma is None:
        if "group_key" not in da.columns:
            raise Refuse("missing column group_key")
        ma = dict(n=len(da), group_keys=list(da.group_key.unique()))
    j = join(da, db, ma)
    if swap:                                   # restore a, b order
        j = j.rename(columns={f"{c}_{s}": f"{c}_{t}" for c in ("ld", "group_key") for s, t in (("cloud", "mac"), ("mac", "cloud"))})
    return j


def compare_ab(a_csv, b_csv, out_json=None):
    a, b = load_side(a_csv), load_side(b_csv)
    res = metrics(pair(a, b))
    res["inputs"] = {k: dict(file=os.path.basename(p), sha256=sha256(p), run=s[1]) for k, p, s in (("a", a_csv, a), ("b", b_csv, b))}
    if out_json:
        write_json(res, out_json)
    return res


def stats(j):
    """a = ld_cloud, b = ld_mac; dLD = a - b. r is None where undefined."""
    a, b = j.ld_cloud.to_numpy(float), j.ld_mac.to_numpy(float)
    d = a - b
    r = float(np.corrcoef(a, b)[0, 1]) if len(j) > 1 and a.std() > 0 and b.std() > 0 else None
    return dict(n=len(j), pearson_r=r, max_abs_dld=float(np.abs(d).max()), mean_abs_dld=float(np.abs(d).mean()),
                mean_dld=float(d.mean()), verdict_agreement=float(((a > 0) == (b > 0)).mean()),
                n_verdict_flips=int(((a > 0) != (b > 0)).sum()))


def closest(values):
    """Label with the smallest value; 'tie' if several share it."""
    best = min(values.values())
    who = [k for k, v in values.items() if v == best]
    return who[0] if len(who) == 1 else "tie"


def summary(paths, out_json=None):
    """paths: label -> CSV. The reference must exist; other absent stacks are listed in `missing`, not silently dropped."""
    if not os.path.exists(paths[REF]):
        raise Refuse(f"no reference {paths[REF]}")
    missing = [k for k in STACKS if not os.path.exists(paths[k])]
    sides = {k: load_side(paths[k]) for k in STACKS if k not in missing}
    for k, (_, meta) in sides.items():
        want = STACKS[k]
        got = meta and ((meta.get("loaded") or {}).get("dtype"), meta.get("attn"))
        if (want is None and meta is not None) or (want is not None and got != want[1:]):
            raise Refuse(f"{k}: {paths[k]} records (dtype, attn) = {got}, expected {want and want[1:]}")
    res = dict(reference=REF, missing=missing, pairs={}, vs_reference={}, closer={},
               inputs={k: dict(file=os.path.basename(paths[k]), sha256=sha256(paths[k]), run=m) for k, (_, m) in sides.items()})
    joins = {}
    for x, y in itertools.combinations(sides, 2):
        joins[x, y] = pair(sides[x], sides[y])
        res["pairs"][f"{x}|{y}"] = stats(joins[x, y])
    stacks = [k for k in BF16 if k in sides]
    for name, mask in SUBSETS.items():
        js = {k: joins[k, REF][mask(joins[k, REF])] for k in stacks}
        if not stacks or any(j.empty for j in js.values()):
            res["vs_reference"][name], res["closer"][name] = {}, {}
            continue
        v = {k: stats(j) for k, j in js.items()}
        res["vs_reference"][name] = v
        res["closer"][name] = {m: closest({k: v[k][m] for k in stacks}) for m in ("mean_abs_dld", "max_abs_dld", "n_verdict_flips")}
        if {"mac_bf16", "cloud_bf16_sdpa"} <= set(stacks):       # prompt by prompt, the two stacks that failed phase 0
            err = {k: js[k].assign(e=(js[k].ld_cloud - js[k].ld_mac).abs()).set_index(KEY).e for k in ("mac_bf16", "cloud_bf16_sdpa")}
            m, c = err["mac_bf16"], err["cloud_bf16_sdpa"].reindex(err["mac_bf16"].index)
            res["closer"][name]["prompts_mac_vs_cloud_sdpa"] = dict(mac=int((m < c).sum()), cloud_sdpa=int((c < m).sum()),
                                                                    tie=int((m == c).sum()))
    if out_json:
        write_json(res, out_json)
    return res


def table(res):
    fmt = lambda s: (f"{s['n']:5d} {'  n/a   ' if s['pearson_r'] is None else format(s['pearson_r'], '.6f')} "
                     f"{s['max_abs_dld']:8.4f} {s['mean_abs_dld']:8.4f} {s['mean_dld']:+9.4f} {s['verdict_agreement']:.6f} "
                     f"{s['n_verdict_flips']:5d}")
    head = "    n        r      max     mean  mean(a-b) agreement flips"
    lines = [f"missing: {', '.join(res['missing']) or 'none'}", "", f"{'pair (a | b)':36s} {head}"]
    lines += [f"{k:36s} {fmt(v)}" for k, v in res["pairs"].items()]
    lines += ["", f"bf16 stacks against {res['reference']} (a = stack, b = reference)", f"{'subset / stack':36s} {head}"]
    for name, v in res["vs_reference"].items():
        lines += [f"{name + ' / ' + k:36s} {fmt(s)}" for k, s in v.items()]
    lines += ["", "closer to the reference (smallest value)"]
    lines += [f"  {name:9s} " + ", ".join(f"{m}: {w}" for m, w in c.items()) for name, c in res["closer"].items() if c]
    return "\n".join(lines)


def write_json(res, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(res, f, indent=2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--dir", default=f"{ROOT}/results/cloud", help="--summary: where the cloud CSVs are")
    ap.add_argument("--cloud", default=f"{ROOT}/results/cloud/phase0_8b.csv")
    ap.add_argument("--mac", default=f"{ROOT}/results/behavior_offers4_8b_s1.csv")
    ap.add_argument("--json", default=None, help="default: phase0_compare.json; --summary: <dir>/phase0_diag_summary.json; --a/--b: none")
    a = ap.parse_args(argv)
    if bool(a.a) != bool(a.b) or (a.a and a.summary):
        ap.error("--a and --b go together, and not with --summary")
    try:
        if a.summary:
            paths = {k: a.mac if v is None else os.path.join(a.dir, v[0]) for k, v in STACKS.items()}
            print(table(summary(paths, a.json or os.path.join(a.dir, "phase0_diag_summary.json"))))
            return 0
        if a.a:
            res = compare_ab(a.a, a.b, a.json)
            print(f"a={a.a}\nb={a.b}")
        else:
            res = run(a.cloud, a.mac, a.json or f"{ROOT}/results/cloud/phase0_compare.json")
    except Refuse as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    print(f"n={res['n']} groups={res['n_groups']} r={res['pearson_r']:.6f} max|dLD|={res['max_abs_dld']:.4f} "
          f"mean|dLD|={res['mean_abs_dld']:.4f} agreement={res['verdict_agreement']:.6f} -> {'PASS' if res['pass'] else 'FAIL'}")
    if "layout_ratio" in res:
        print(f"layout ratio: {res['layout_ratio']}")
    for k, v in res["per_cell"].items():
        print(f"  {k:32s} n={v['n']:5d} mean dLD={v['mean_dld']:+.4f}")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
