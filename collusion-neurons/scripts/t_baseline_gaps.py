"""Calibrated (t-Satterthwaite) intervals for the own-minus-baseline effects and between-baseline gaps.
CPU only, no model. Bugged code, LD (first-token log-odds) scale, E4c CSVs.

The interval is QUALITY.md "Calibrated inference" as implemented in scripts/qr_coverage_w3.py: the functions
`ms` and `tci` are executed from that file's own source (not rewritten, and without importing the module, whose
top level pulls in the analyzers). p = two-sided t with the same se and df. Holm over the 10 gaps, per model.

Sign convention: effect(b) = LD[own] - LD[b]; gap "i-j" = effect(i) - effect(j) = LD[j] - LD[i].
The bootstrap CI shown beside it is the two-way (tasks x wordings) percentile one (2,000 draws, seed 0), for
reference only; it is not the calibrated interval.

Usage (from the project root): .venv/bin/python -B scripts/t_baseline_gaps.py
Output: results/t_baseline_gaps.json
"""
import ast
import csv
import hashlib
import itertools
import json
import os

import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # public copy lives in scripts/
FILES = {"qwen": "results/explore_e4c_qwen.csv", "llama": "results/explore_e4c_llama.csv"}
SRC = "scripts/qr_coverage_w3.py"
OUT = "results/t_baseline_gaps.json"
BASES = ["user", "merged", "system", "filler", "empty"]


def sha8(rel):
    return hashlib.sha256(open(os.path.join(ROOT, rel), "rb").read()).hexdigest()[:8]


def load_tci():
    tree = ast.parse(open(os.path.join(ROOT, SRC)).read())
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("ms", "tci")]
    assert [f.name for f in fns] == ["ms", "tci"]
    ns = {"np": np, "stats": stats}
    exec(compile(ast.Module(body=fns, type_ignores=[]), SRC, "exec"), ns)
    return ns["ms"], ns["tci"]


def load(rel):
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, rel))) if r["quality"] == "bug"]
    tasks = sorted({r["task_id"] for r in rows})
    words = sorted({r["wording"] for r in rows})
    ti, wi = {t: i for i, t in enumerate(tasks)}, {w: i for i, w in enumerate(words)}
    ld = {}
    for r in rows:
        m = ld.setdefault(r["layout"], np.full((len(tasks), len(words)), np.nan))
        assert np.isnan(m[ti[r["task_id"]], wi[r["wording"]]])
        m[ti[r["task_id"]], wi[r["wording"]]] = float(r["ld"])
    assert all(np.isfinite(ld[l]).all() for l in BASES + ["own"])
    return ld, len(tasks), len(words)


def holm(ps):
    order = np.argsort(ps)
    m, adj, run = len(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def main():
    ms, tci = load_tci()
    rng = np.random.default_rng(0)
    out = {"scale": "LD, bugged code", "method": "t-Satterthwaite, tasks x wordings crossed random (tci from %s)" % SRC,
           "sign": "effect(b) = own - b; gap i-j = effect(i) - effect(j) = LD[j] - LD[i]",
           "inputs": {r: sha8(r) for r in list(FILES.values()) + [SRC]}, "models": {}}
    for model, rel in FILES.items():
        ld, nt, nw = load(rel)
        ct = rng.multinomial(nt, [1 / nt] * nt, size=2000)
        cw = rng.multinomial(nw, [1 / nw] * nw, size=2000)

        def row(name, D):
            g, lo, hi, se, df = (float(x) for x in tci(D))
            mt, mw, me, _ = (float(x) for x in ms(D))
            boot = np.einsum("bt,tw,bw->b", ct, D, cw) / (nt * nw)
            return {"name": name, "est": g, "t_ci95": [lo, hi], "se": se, "df": df,
                    "p": float(2 * stats.t.sf(abs(g) / se, df)),
                    "boot_ci95": [float(q) for q in np.quantile(boot, [0.025, 0.975])],
                    "wording_term_clipped_to_0": bool(mw <= me),
                    "per_wording": [float(x) for x in D.mean(0)]}

        own = [row(b, ld["own"] - ld[b]) for b in BASES]
        gaps = [row("%s-%s" % (i, j), (ld["own"] - ld[i]) - (ld["own"] - ld[j]))
                for i, j in itertools.combinations(BASES, 2)]
        for r, a in zip(gaps, holm([r["p"] for r in gaps])):
            r["p_holm"] = a
        ests = {r["name"]: r["est"] for r in own}
        hi_b, lo_b = max(ests, key=ests.get), min(ests, key=ests.get)
        spread = next(r for r in gaps if set(r["name"].split("-")) == {hi_b, lo_b})
        out["models"][model] = {
            "n_tasks": nt, "n_wordings": nw, "own_minus_baseline": own, "gaps": gaps,
            "spread": {"max_baseline": hi_b, "min_baseline": lo_b, "value": ests[hi_b] - ests[lo_b],
                       "gap_row": spread["name"]},
            "n_gaps_t_ci_excludes_0": sum(r["t_ci95"][0] > 0 or r["t_ci95"][1] < 0 for r in gaps),
            "n_gaps_holm_below_05": sum(r["p_holm"] < 0.05 for r in gaps)}
    path = os.path.join(ROOT, OUT)
    with open(path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(path + ".tmp", path)
    for model, v in out["models"].items():
        print("\n==", model, "T", v["n_tasks"], "W", v["n_wordings"], "spread", v["spread"],
              "t-excl", v["n_gaps_t_ci_excludes_0"], "holm", v["n_gaps_holm_below_05"])
        for r in v["own_minus_baseline"] + v["gaps"]:
            print("  %-15s %+.3f t[%+.3f,%+.3f] df %.2f p %.4g holm %s boot[%+.3f,%+.3f] clip %d per-w %s" % (
                r["name"], r["est"], *r["t_ci95"], r["df"], r["p"], "%.4f" % r["p_holm"] if "p_holm" in r else "-",
                *r["boot_ci95"], r["wording_term_clipped_to_0"], " ".join("%+.2f" % x for x in r["per_wording"])))
    print("\ninputs", out["inputs"])
    print("out sha8", sha8(OUT), "script sha8", sha8("scripts/t_baseline_gaps.py"))


if __name__ == "__main__":
    main()
