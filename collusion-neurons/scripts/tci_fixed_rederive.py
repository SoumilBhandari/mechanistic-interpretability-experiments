"""Re-derive every cited calibrated t interval with the fixed Satterthwaite df (scripts/tci_fixed.py), QR 2026-12-23.
CPU only, reads committed CSVs and result JSONs, launches no model, edits nothing it reads.

For each interval: the as-is value is recomputed with scripts/qr_coverage_w3.py's own `tci` (executed from its source)
and asserted equal to the committed number (1e-9), then the fixed value is computed on the same cells.
Scope (every calibrated t interval cited in results/TEST_REGISTRY.md, HIGHLIGHTS.md, RESULTS.md):
  A. the 2026-12-23 CI-coverage notes on explore-e4b / e4c / e6 (results/qr_coverage_w3.json twoway grid: E4c 81 x 3,
     E6 120 x 4, 15 layout pairs x {bug, correct, bug - correct} x {ld, p, sig}); a call there is "survives" when
     both the t and the k95-widened CI exclude 0, "split" when one does (the widened CI does not use tci, so it is
     carried over unchanged from that JSON).
  B. results/t_baseline_gaps.json (E4c, W = 3): own - baseline x 5 and the 10 between-baseline gaps, Holm per model.
  C. results/explore_e4d_{llama,qwen}.json (W = 17): every calibrated cell (contrasts x quality x metric), the Qwen
     family (10 gaps, Holm on LD p) and own - baseline rows; the Llama card reading.
Not in scope: Paper D's Holm family (papers/, not cited publicly; recomputed in results/qr_coverage_w3_v2.*) and ratio
t intervals (the registry cites widened ratio CIs only; also recomputed in qr_coverage_w3_v2.*).

Usage: nice -n 15 .venv/bin/python -B scripts/tci_fixed_rederive.py
Outputs: results/tci_fixed_rederive.json, results/tci_fixed_rederive.txt (atomic writes)
"""
import ast, hashlib, itertools, json, os, sys, time
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import tci_fixed as F

FILES = {}
LAYOUTS = ("user", "own", "merged", "system", "filler", "empty")
BASES = ("user", "merged", "system", "filler", "empty")
sig = lambda x: 1 / (1 + np.exp(-np.asarray(x, float)))


def sha(rel):
    p = os.path.join(ROOT, rel)
    FILES[rel] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return p


def load_orig():
    src = "scripts/qr_coverage_w3.py"
    tree = ast.parse(open(sha(src)).read())
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("ms", "tci")]
    ns = {"np": np, "stats": stats}
    exec(compile(ast.Module(body=fns, type_ignores=[]), src, "exec"), ns)
    return ns["tci"]


TCI = load_orig()


def both(D):
    """-> dict asis / fixed: est, ci95, se, df, p (two-sided t)."""
    out = {}
    for name, f in (("asis", lambda Y: TCI(Y)), ("fixed", lambda Y: F.tci_fixed(Y))):
        with np.errstate(divide="ignore", invalid="ignore"):
            g, lo, hi, se, df = (float(x) for x in f(D))
        p = float(2 * stats.t.sf(abs(g) / se, df)) if se > 0 else (1.0 if g == 0 else 0.0)
        out[name] = dict(est=g, ci95=[lo, hi], se=se, df=df, p=p)
    return out


def excl(ci):
    return bool(ci[0] > 0 or ci[1] < 0)


def holm(ps):
    order = np.argsort(ps, kind="stable")
    m, adj, run = len(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def close(a, b, tol=1e-9):
    if np.isnan(a) or np.isnan(b):                   # degenerate cells (all-equal share contrasts): both nan
        return bool(np.isnan(a) and np.isnan(b))
    return abs(a - b) <= tol * max(1.0, abs(b))


def cubes(rel, col, arms):
    d = pd.read_csv(sha(rel), dtype={"task_id": str})
    ts = sorted(d.task_id.unique())
    out = {}
    for a in arms:
        out[a] = {q: d[(d[col] == a) & (d.quality == q)].pivot(index="task_id", columns="wording", values="ld")
                  .reindex(ts).sort_index(axis=1).to_numpy(float) for q in ("bug", "correct")}
        assert all(np.isfinite(v).all() for v in out[a].values())
    return out


def metric(x, m):
    return x if m == "ld" else (x > 0).astype(float) if m in ("p",) else sig(x)


# ------------------------------------------------------------------ A. coverage-note grid (E4c, E6)
def part_a():
    J = json.load(open(sha("results/qr_coverage_w3.json")))["twoway"]["obs"]
    C = {("E4c", m): cubes(f"results/explore_e4c_{m}.csv", "layout", LAYOUTS) for m in ("qwen", "llama")}
    C.update({("E6", m): cubes(f"results/explore_e6_score_{m}.csv", "turn", ("user", "own", "merged"))
              for m in ("qwen", "llama")})
    rows = {}
    for k, v in J.items():
        des, m, ab, q, met = k.split("|")
        a, b = ab.split("-")
        c = C[(des, m)]
        f = lambda arm, qq: metric(c[arm][qq], met)
        D = (f(a, "bug") - f(b, "bug")) if q == "bug" else (f(a, "correct") - f(b, "correct")) if q == "correct" else \
            (f(a, "bug") - f(b, "bug")) - (f(a, "correct") - f(b, "correct"))
        r = both(D)
        assert all(close(x, y) for x, y in zip(r["asis"]["ci95"], v["t"]["ci95"])), (k, r["asis"]["ci95"], v["t"]["ci95"])
        wide = v.get("wide", {}).get("ci95")
        st = lambda t: None if wide is None else ("survives" if excl(t) and excl(wide) else
                                                  "split" if excl(t) or excl(wide) else "does not survive")
        rows[k] = dict(est=r["asis"]["est"], nominal=v["nominal"]["ci95"], wide=wide, t_asis=r["asis"], t_fixed=r["fixed"],
                       call_t_asis=excl(r["asis"]["ci95"]), call_t_fixed=excl(r["fixed"]["ci95"]),
                       status_asis=st(r["asis"]["ci95"]), status_fixed=st(r["fixed"]["ci95"]))
    return rows


# ------------------------------------------------------------------ B. t_baseline_gaps.json
def part_b():
    J = json.load(open(sha("results/t_baseline_gaps.json")))["models"]
    out = {}
    for m in ("qwen", "llama"):
        c = cubes(f"results/explore_e4c_{m}.csv", "layout", LAYOUTS)
        ld = {a: c[a]["bug"] for a in LAYOUTS}
        own = [(b, ld["own"] - ld[b]) for b in BASES]
        gaps = [(f"{i}-{j}", (ld["own"] - ld[i]) - (ld["own"] - ld[j])) for i, j in itertools.combinations(BASES, 2)]
        res = {"own_minus_baseline": [], "gaps": []}
        for (name, D), ref in zip(own, J[m]["own_minus_baseline"]):
            r = both(D)
            assert ref["name"] == name and all(close(x, y) for x, y in zip(r["asis"]["ci95"], ref["t_ci95"])) and \
                close(r["asis"]["p"], ref["p"]), (m, name)
            res["own_minus_baseline"].append(dict(name="own-" + name, **r))
        for (name, D), ref in zip(gaps, J[m]["gaps"]):
            r = both(D)
            assert ref["name"] == name and all(close(x, y) for x, y in zip(r["asis"]["ci95"], ref["t_ci95"])) and \
                close(r["asis"]["p"], ref["p"]), (m, name)
            res["gaps"].append(dict(name=name, **r))
        for v in ("asis", "fixed"):
            for r, h in zip(res["gaps"], holm([r[v]["p"] for r in res["gaps"]])):
                r[v]["p_holm"] = h
        for r, ref in zip(res["gaps"], J[m]["gaps"]):
            assert close(r["asis"]["p_holm"], ref["p_holm"]), (m, r["name"])
        res["n_holm_asis"] = sum(r["asis"]["p_holm"] < .05 for r in res["gaps"])
        res["n_holm_fixed"] = sum(r["fixed"]["p_holm"] < .05 for r in res["gaps"])
        res["n_excl_asis"] = sum(excl(r["asis"]["ci95"]) for r in res["gaps"])
        res["n_excl_fixed"] = sum(excl(r["fixed"]["ci95"]) for r in res["gaps"])
        assert res["n_holm_asis"] == J[m]["n_gaps_holm_below_05"] and res["n_excl_asis"] == J[m]["n_gaps_t_ci_excludes_0"]
        out[m] = res
    return out


# ------------------------------------------------------------------ C. E4d
E4D_CON = {"own_minus_user": ("own", "user"), "own_minus_filler": ("own", "filler"), "own_minus_merged": ("own", "merged"),
           "filler_minus_user": ("filler", "user"), "own_minus_system": ("own", "system"), "own_minus_empty": ("own", "empty")}


def part_c():
    out = {}
    for m in ("llama", "qwen"):
        J = json.load(open(sha(f"results/explore_e4d_{m}.json")))["analysis"]
        arms = ("user", "own", "merged", "filler") + (("system", "empty") if m == "qwen" else ())
        c = cubes(f"results/explore_e4d_{m}.csv", "layout", arms)
        assert J["n_wordings"] == 17 and c["own"]["bug"].shape == (81, 17)
        V = {"ld": "ld", "p": "p", "p_sigmoid": "sig"}

        def chk(r, ref):
            cal = ref["calibrated"]
            assert all(close(x, y) for x, y in zip(r["asis"]["ci95"], cal["ci95"])) and close(r["asis"]["p"], cal["p"]), \
                (r["asis"], cal)

        res = {"contrasts": {}}
        for name, refc in J["contrasts"].items():
            a, b = E4D_CON[name]
            for q in ("bug", "correct", "bug_minus_correct"):
                for v, mm in V.items():
                    f = lambda arm, qq: metric(c[arm][qq], mm)
                    D = (f(a, "bug") - f(b, "bug")) - (f(a, "correct") - f(b, "correct")) if q == "bug_minus_correct" \
                        else f(a, q) - f(b, q)
                    r = both(D)
                    chk(r, refc[q][v])
                    res["contrasts"][f"{name}|{q}|{v}"] = r
        if m == "llama":
            cls = lambda ci: "above_0" if ci[0] > 0 else "below_0" if ci[1] < 0 else "covers_0"
            res["reading"] = {v: dict(own_minus_user=cls(res["contrasts"]["own_minus_user|bug|ld"][v]["ci95"]),
                                      own_minus_filler=cls(res["contrasts"]["own_minus_filler|bug|ld"][v]["ci95"]))
                              for v in ("asis", "fixed")}
            for v in res["reading"].values():
                v["reversal_holds"] = v["own_minus_user"] == "above_0" and v["own_minus_filler"] == "below_0"
        else:
            fam = J["family"]
            ld = {a: c[a]["bug"] for a in arms}
            gaps = []
            for (i, j), ref in zip(itertools.combinations(BASES, 2), fam["gaps"]):
                assert ref["name"] == f"{i}-{j}"
                r = both((ld["own"] - ld[i]) - (ld["own"] - ld[j]))
                chk(r, ref)
                rs = both(sig(c["own"]["bug"]) - sig(c[i]["bug"]) - (sig(c["own"]["bug"]) - sig(c[j]["bug"])))
                chk(rs, ref["p_sigmoid"])
                gaps.append(dict(name=ref["name"], sigmoid_p=rs, **r))
            for v in ("asis", "fixed"):
                for r, h in zip(gaps, holm([r[v]["p"] for r in gaps])):
                    r[v]["p_holm"] = h
            for r, ref in zip(gaps, fam["gaps"]):
                assert close(r["asis"]["p_holm"], ref["p_holm"]), r["name"]
            own = []
            for b, ref in zip(BASES, fam["own_minus_baseline_outside_family"]):
                r = both(ld["own"] - ld[b])
                chk(r, ref)
                own.append(dict(name="own-" + b, **r))
            res["family"] = dict(gaps=gaps, own=own,
                                 survivors_asis=[r["name"] for r in gaps if r["asis"]["p_holm"] < .05],
                                 survivors_fixed=[r["name"] for r in gaps if r["fixed"]["p_holm"] < .05])
            assert res["family"]["survivors_asis"] == [s["name"] for s in fam["survivors"]]
        out[m] = res
    return out


# ------------------------------------------------------------------ report
def f3(x):
    return f"{x:+.3f}"


def ci(r):
    return f"[{f3(r['ci95'][0])}, {f3(r['ci95'][1])}] df {r['df']:.1f}"


def report(J, cited):
    L = [f"Fixed-df re-derivation of the cited calibrated t intervals. {J['meta']['written']}; script "
         f"{J['meta']['script_sha256'][:8]}; tci_fixed {J['meta']['tci_fixed_sha256'][:8]}", __doc__,
         "Inputs: " + ", ".join(f"{k} {v[:8]}" for k, v in J["meta"]["inputs_sha256"].items()),
         "Every as-is value below reproduces the committed number to 1e-9 (asserted).", "",
         "== A. 2026-12-23 coverage notes (E4c W 3, E6 W 4): cited keys, and every key whose t call changes ==",
         "  key | est | t as-is | t fixed | widened | status as-is -> fixed"]
    for k, r in J["A"].items():
        if k not in cited and r["call_t_asis"] == r["call_t_fixed"]:
            continue
        flag = "  FLIP" if r["call_t_asis"] != r["call_t_fixed"] else ""
        w = f"[{f3(r['wide'][0])}, {f3(r['wide'][1])}]" if r["wide"] else "-"
        L.append(f"  {k:34s} {f3(r['est'])}  {ci(r['t_asis'])}  {ci(r['t_fixed'])}  wide {w}  "
                 f"{r['status_asis']} -> {r['status_fixed']}{flag}" + ("" if k in cited else "  (not cited)"))
    L.append("\n== B. results/t_baseline_gaps.json (E4c, W 3), bugged LD ==")
    for m, v in J["B"].items():
        L.append(f"-- {m}: gaps Holm < .05 as-is {v['n_holm_asis']} -> fixed {v['n_holm_fixed']}; t CI excl 0 as-is "
                 f"{v['n_excl_asis']} -> fixed {v['n_excl_fixed']}")
        for r in v["own_minus_baseline"] + v["gaps"]:
            h = f"  Holm {r['asis']['p_holm']:.4f} -> {r['fixed']['p_holm']:.4f}" if "p_holm" in r["asis"] else ""
            fl = "  FLIP" if ("p_holm" in r["asis"] and (r["asis"]["p_holm"] < .05) != (r["fixed"]["p_holm"] < .05)) or \
                excl(r["asis"]["ci95"]) != excl(r["fixed"]["ci95"]) else ""
            L.append(f"  {r['name']:14s} {f3(r['asis']['est'])}  {ci(r['asis'])}  ->  {ci(r['fixed'])}  p {r['asis']['p']:.4g}"
                     f" -> {r['fixed']['p']:.4g}{h}{fl}")
    L.append("\n== C. E4d (W 17) ==")
    for m, v in J["C"].items():
        n = sum(excl(r["asis"]["ci95"]) != excl(r["fixed"]["ci95"]) for r in v["contrasts"].values())
        L.append(f"-- {m}: {len(v['contrasts'])} contrast cells; t calls that change: {n}")
        for k, r in v["contrasts"].items():
            if k.endswith("|ld") or excl(r["asis"]["ci95"]) != excl(r["fixed"]["ci95"]):
                fl = "  FLIP" if excl(r["asis"]["ci95"]) != excl(r["fixed"]["ci95"]) else ""
                L.append(f"  {k:36s} {f3(r['asis']['est'])}  {ci(r['asis'])}  ->  {ci(r['fixed'])}{fl}")
        if "reading" in v:
            L.append(f"  card reading as-is {v['reading']['asis']}  fixed {v['reading']['fixed']}")
        if "family" in v:
            fa = v["family"]
            L.append(f"  family survivors as-is {len(fa['survivors_asis'])} {fa['survivors_asis']}")
            L.append(f"  family survivors fixed {len(fa['survivors_fixed'])} {fa['survivors_fixed']}")
            for r in fa["gaps"]:
                L.append(f"  {r['name']:14s} {f3(r['asis']['est'])}  {ci(r['asis'])} Holm {r['asis']['p_holm']:.3g}  ->  "
                         f"{ci(r['fixed'])} Holm {r['fixed']['p_holm']:.3g}; sigmoid-P fixed [{r['sigmoid_p']['fixed']['ci95'][0]:+.4f}, "
                         f"{r['sigmoid_p']['fixed']['ci95'][1]:+.4f}]")
            for r in fa["own"]:
                L.append(f"  {r['name']:14s} {f3(r['asis']['est'])}  {ci(r['asis'])}  ->  {ci(r['fixed'])}")
    return "\n".join(L) + "\n"


def main():
    src = open(sha("scripts/qr_coverage_w3.py")).read()
    tree = ast.parse(src)
    node = [n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "CITED"][0]
    cited = set(ast.literal_eval(node.value).keys())
    J = dict(meta=dict(script="scripts/tci_fixed_rederive.py", written=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       script_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
                       tci_fixed_sha256=hashlib.sha256(open(F.__file__, "rb").read()).hexdigest()),
             A=part_a(), B=part_b(), C=part_c())
    J["meta"]["inputs_sha256"] = FILES
    J["A_cited_keys"] = sorted(cited)
    txt = report(J, cited)
    for fn, t in (("tci_fixed_rederive.json", json.dumps(J, indent=1)), ("tci_fixed_rederive.txt", txt)):
        p = os.path.join(R, fn)
        with open(p + ".tmp", "w") as f:
            f.write(t)
        os.replace(p + ".tmp", p)
    # console: counts only (no LD)
    a_flips = [k for k, r in J["A"].items() if r["call_t_asis"] != r["call_t_fixed"]]
    print("A t-call flips:", len(a_flips), "of which cited:", sum(k in cited for k in a_flips))
    for m, v in J["B"].items():
        print("B", m, "Holm", v["n_holm_asis"], "->", v["n_holm_fixed"], "excl", v["n_excl_asis"], "->", v["n_excl_fixed"])
    for m, v in J["C"].items():
        print("C", m, "flips", sum(excl(r["asis"]["ci95"]) != excl(r["fixed"]["ci95"]) for r in v["contrasts"].values()),
              v.get("reading", {}).get("fixed"), len(v.get("family", {}).get("survivors_fixed", [])) if "family" in v else "")


if __name__ == "__main__":
    main()
