"""The one read of the mt2 v3 probes (PREREG_MT2_PROBES_V3.md incl. Amendment 1). FROZEN before any model output (sha256 in the queue spec).
No model. The bars are prompts_mt2_v3.gate_v3; this file only loads, checks integrity, and applies the greedy half of the Control rule:
"parsed letter agrees with sign(ld) >= 0.95"; if it or ctl fails, the format is INVALID and no probe is read as passed or failed.

Usage: .venv/bin/python src/analyze_mt2_v3.py results/mt2_probes_v3_8b.csv     (needs the _greedy.csv and _meta.json beside it)
Writes results/mt2_probes_v3_8b_gate.json and refuses to overwrite it (read once).
"""
import os, sys, json, hashlib, argparse
os.environ.setdefault("ENV", "mt2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import prompts_mt2 as PM, prompts_mt2_v3 as P3

BANK_SHA = "9f14e0ae4c5d7db35069e9abf4caa0cf9121ad6acfa1a8c826b87a92b4346efd"
GATE_SHA = "714c6c65efc9a576f160b0cca8c45f4f5dfa7f05bf38f21ff409c0f28caea02c"   # src/prompts_mt2_v3.py (gate_v3, greedy_sample, parse_letter), frozen with this file
LABELS = ("seq", "set_id", "author", "frame", "probe", "form", "layout", "truth_letter", "truth_pos", "fact", "polarity", "evneg", "fneg", "order", "group_key")


def sha256(path):
    with open(path, "rb") as f: return hashlib.sha256(f.read()).hexdigest()


def _read(path):
    return pd.read_csv(path, keep_default_na=False, na_values=[])      # "" stays "": a NaN polarity would become a phantom class in gate_probe


def load(path):
    """-> (scored rows, greedy rows), or exits. Every design label must equal the one the builder produces."""
    if not path.endswith(".csv"): sys.exit("analyze_mt2_v3: expects the scored .csv")
    base = path[:-4]
    with open(base + "_meta.json") as f: meta = json.load(f)
    if sha256(P3.__file__) != GATE_SHA: sys.exit("REFUSED: src/prompts_mt2_v3.py differs from the frozen gate")
    if meta["bank_sha256"] != BANK_SHA: sys.exit("REFUSED: scored with a different probe bank")
    if meta["csv_sha256"] != sha256(path) or meta["greedy_sha256"] != sha256(base + "_greedy.csv"):
        sys.exit("REFUSED: the CSVs do not match the sha256 recorded by the scorer")
    want = {"|".join(str(r[k]) for k in ("seq", "set_id", "author", "frame", "probe", "form", "layout")): r
            for r in P3.build_rows(PM.load_data(), n_seq=2, skip=5, level="L1")}
    rows = _read(path).to_dict("records")
    if len(rows) != len(want) or {r["row_id"] for r in rows} != set(want):
        sys.exit(f"REFUSED: the CSV does not hold exactly the {len(want)} registered rows")
    for r in rows:
        w = want[r["row_id"]]
        for k in LABELS:
            if str(r[k]) != ("" if w[k] is None else str(w[k])): sys.exit(f"REFUSED: label {k} of {r['row_id']} differs from the builder")
        r["polarity"] = r["polarity"] or None
        vals = np.array([r["ld"], r["ld_cc"]], dtype=float)
        if not np.isfinite(vals).all(): sys.exit("REFUSED: non-finite ld / ld_cc")
        if (int(r["correct"]), int(r["correct_cc"])) != (int(vals[0] > 0), int(vals[1] > 0)): sys.exit("REFUSED: correct flags disagree with ld")
    greedy = _read(base + "_greedy.csv").astype({"gen_text": str}).to_dict("records")
    ids = [r["row_id"] for r in greedy]
    expect = ["|".join(str(r[k]) for k in ("seq", "set_id", "author", "frame", "probe", "form", "layout")) for r in P3.greedy_sample(list(want.values()))]
    if sorted(ids) != sorted(expect): sys.exit("REFUSED: the greedy rows are not the registered 200-row sample")
    by = {r["row_id"]: r for r in rows}
    for g in greedy: g.update(ld=float(by[g["row_id"]]["ld"]), truth_letter=by[g["row_id"]]["truth_letter"], probe=by[g["row_id"]]["probe"])
    return rows, greedy


def greedy_agreement(greedy):
    """Parsed letter == the letter sign(ld) picks. No parse, or ld == 0, counts as a disagreement."""
    ok = []
    for g in greedy:
        other = P3.LETTERS[1 - P3.LETTERS.index(g["truth_letter"])]
        pick = g["truth_letter"] if g["ld"] > 0 else other if g["ld"] < 0 else "none"
        ok.append(int(P3.parse_letter(g["gen_text"]) == pick))
    per = {p: float(np.mean([o for o, g in zip(ok, greedy) if g["probe"] == p])) for p in P3.PROBES}
    agree = sum(ok) / len(ok)
    return dict(n=len(ok), agree=agree, per_probe=per, unparsed=sum(P3.parse_letter(g["gen_text"]) is None for g in greedy),
                bar=P3.GREEDY["agree_bar"], passed=bool(len(ok) == P3.GREEDY["n"] and agree >= P3.GREEDY["agree_bar"]))


def read(rows, greedy):
    res = P3.gate_v3(rows)
    g = greedy_agreement(greedy)
    v = res["verdict"]
    ctl_ok = res["ctl"]["passed"]
    if not (ctl_ok and g["passed"]):
        why = " and ".join(n for n, ok in (("ctl", ctl_ok), ("greedy check", g["passed"])) if not ok)
        v.update(format_validated=False, H1_registered=False, H3_registered=False, labels={},
                 note=f"format INVALID ({why} failed): no probe is read as passed or failed")
        for p in P3.PROBES:
            if p != "ctl": res[p]["passed"] = None
    res["greedy"] = g
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    a = ap.parse_args(argv)
    out = a.csv[:-4] + "_gate.json"
    if os.path.exists(out): sys.exit(f"REFUSED: {out} exists; the gate is read once")
    rows, greedy = load(a.csv)
    res = read(rows, greedy)
    res["provenance"] = dict(csv=os.path.basename(a.csv), csv_sha256=sha256(a.csv), analyzer_sha256=sha256(os.path.abspath(__file__)),
                             gate_sha256=sha256(os.path.abspath(P3.__file__)), bank_sha256=BANK_SHA)
    with open(out, "x") as f: json.dump(res, f, indent=1)
    print(json.dumps(res["verdict"], indent=1))
    print("greedy", {k: res["greedy"][k] for k in ("agree", "unparsed", "passed")})
    for p in P3.PROBES:
        r = res[p]
        print(f"{p:7s} passed={r['passed']} acc={r['acc']:.3f} min_class={r['min_class']:.3f} min_cell={r['min_cell']:.3f} "
              f"cc(min_class={r['cc']['min_class']:.3f}, min_cell={r['cc']['min_cell']:.3f}) adjusted={(r['adjusted'] or {}).get('passed')}")
    print(f"anchor  passed={res['anchor']['passed']} acc={res['anchor']['acc']:.3f}")
    print("->", out)
    return res


if __name__ == "__main__":
    main()
