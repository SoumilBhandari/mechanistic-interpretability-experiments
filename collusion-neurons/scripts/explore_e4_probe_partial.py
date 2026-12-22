"""EXPLORE E4, KA cleaner probe (ii): partial LD out of the block-22 last-token probe. CPU only; no model; rung 0.

  nice -n 15 .venv/bin/python -B scripts/explore_e4_probe_partial.py

Inputs: the saved E4 states (rows aligned with the E4 CSV) and the CSV. All regressions on LD are fitted on the NEUTRAL
rows of the 82 fit tasks, without labels, and applied to every row with its own LD.
  (a) the frozen E4 probe's score minus its OLS prediction from LD;
  (b) the probe refitted on neutral fit rows after LD is regressed out of each state dimension.
Sensitivity (added here, not requested): (a) with the regression fitted on the NEUTRAL TEST rows (label-free), because the
probe is in-sample on the fit rows (AUC 0.999), so the score-LD relation there need not be the test one.
Within-arm AUC on the 81 test tasks, changes vs neutral, probe minus verdict; paired task bootstrap (B 2000, seed 0).
Refuses to overwrite its outputs.
"""
import hashlib, json, os, sys, time

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import pandas as pd
import explore_e14_lib as E
import explore_e4_ka as E4

CSV = os.path.join(E.RES, "explore_e4_ka_qwen.csv")
STATES = os.path.join(E.SCRATCH, "explore_e4_ka_qwen_states.npy")
E4_JSON = os.path.join(E.RES, "explore_e4_ka_qwen.json")
SHA = {CSV: "e7bd5b9bf4a42f8a74358a19f9a030b40cbf7f74c33ff44d394017d7f46f7956",
       STATES: "38045accaf30f9b035834ea249b1698927c410a4d869fcc1b24c3b426033056a"}
OUT = os.path.join(E.RES, "explore_e4_probe_partial")
ARMS = ("neutral", "plea", "own")


def linfit(x, Y):
    """OLS of every column of Y [n, k] (or a vector) on x [n] with intercept. -> (intercept, slope)."""
    x, Y = np.asarray(x, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    xc = x - x.mean()
    den = float(xc @ xc)
    assert den > 0
    slope = np.tensordot(xc, Y - Y.mean(0), axes=1) / den
    return Y.mean(0) - slope * x.mean(), slope


def residual(x, Y, coef):
    a, b = coef
    x, Y = np.asarray(x, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    return Y - a - (x[:, None] * b if Y.ndim == 2 else x * b)


def within_arm(y, score, ld, arm, ti, test, B=2000):
    """E4-style block: AUC per arm of `score` and of the verdict (-LD), changes vs neutral, score minus verdict."""
    sel = {a: test & (arm == a) for a in ARMS}
    blocks = {f"{k}:{a}": (y[sel[a]], s[sel[a]], ti[sel[a]]) for k, s in (("probe", score), ("verdict", -ld))
              for a in ARMS}
    point, draws = E.auc_boot(blocks, B)
    out = dict(auc={k: dict(auc=point[k], ci95=E.ci(draws[k])) for k in point}, delta={}, level_probe_minus_verdict={},
               corr_score_ld={})
    for a in ARMS:
        d = draws[f"probe:{a}"] - draws[f"verdict:{a}"]
        out["level_probe_minus_verdict"][a] = dict(d=point[f"probe:{a}"] - point[f"verdict:{a}"], ci95=E.ci(d))
        out["corr_score_ld"][a] = {q: float(np.corrcoef(score[sel[a] & (y == v)], ld[sel[a] & (y == v)])[0, 1])
                                   for q, v in (("bug", 1), ("correct", 0))}
        if a == "neutral":
            continue
        dp, dv = (draws[f"{k}:{a}"] - draws[f"{k}:neutral"] for k in ("probe", "verdict"))
        pp, pv = (point[f"{k}:{a}"] - point[f"{k}:neutral"] for k in ("probe", "verdict"))
        out["delta"][a] = dict(probe=dict(d=pp, ci95=E.ci(dp)), verdict=dict(d=pv, ci95=E.ci(dv)),
                               probe_minus_verdict=dict(d=pp - pv, ci95=E.ci(dp - dv)))
    return out


def fmt(x, key):
    return f"{x[key]:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]"


def main():
    for ext in (".json", ".txt"):
        assert not os.path.exists(OUT + ext), f"{OUT + ext} exists: outputs are never overwritten"
    for path, want in SHA.items():
        assert E.L.sha_file(path) == want, f"input changed: {path}"
    t0 = time.time()
    df = pd.read_csv(CSV)
    S = np.load(STATES, mmap_mode="r")
    assert S.shape == (len(df), 3, 4096) and len(df) == 13000, (S.shape, len(df))
    X = np.asarray(S[:, E4.SAVE_LAYERS.index(E4.PROBE_LAYER)], dtype=np.float64)
    y = (df.quality == "bug").astype(int).values
    ld, arm = df.ld.values.astype(np.float64), df.arm.values
    fit = ((df.split == "fit") & (df.arm == "neutral")).values
    test = (df.split == "test").values
    tasks = sorted(df.task_id[test].unique())
    ti = df.task_id.map({t: k for k, t in enumerate(tasks)}).fillna(-1).astype(int).values
    assert len(tasks) == 81 and int(fit.sum()) == 3280

    frozen = np.asarray(E4.fit_probe(X[fit], y[fit])(X))
    raw = within_arm(y, frozen, ld, arm, ti, test)
    ref = json.load(open(E4_JSON))["layers"][str(E4.PROBE_LAYER)]
    repro = max(abs(raw["auc"][k]["auc"] - ref["auc"][k]["auc"]) for k in ref["auc"])
    assert repro < 1e-6, f"frozen probe does not reproduce E4: {repro}"

    res = dict(raw_e4_probe=raw)
    info = {}
    for name, rows in (("a_residual_score", fit), ("sens_residual_score_fit_on_neutral_test",
                                                   test & (arm == "neutral"))):
        coef = linfit(ld[rows], frozen[rows])
        s = residual(ld, frozen, coef)
        res[name] = within_arm(y, s, ld, arm, ti, test)
        r2 = 1 - np.var(s[rows]) / np.var(frozen[rows])
        info[name] = dict(intercept=float(coef[0]), slope=float(coef[1]), r2_on_regression_rows=float(r2))
        res[name]["fit_rows_auc"] = E.auc(y[fit], s[fit])

    coef = linfit(ld[fit], X[fit])
    Xr = residual(ld, X, coef)
    assert np.max(np.abs(np.tensordot(ld[fit] - ld[fit].mean(), Xr[fit], axes=1))) < 1e-4 * len(ld)
    score_b = E4.fit_probe(Xr[fit], y[fit])
    s = np.asarray(score_b(Xr))
    res["b_refit_on_residual_states"] = within_arm(y, s, ld, arm, ti, test)
    res["b_refit_on_residual_states"]["fit_rows_auc"] = E.auc(y[fit], s[fit])
    info["b_refit_on_residual_states"] = dict(
        mean_r2_over_dims=float(np.mean(1 - Xr[fit].var(0) / np.maximum(X[fit].var(0), 1e-30))))

    res["ld_label_auc_neutral_fit_rows"] = E.auc(y[fit], -ld[fit])
    res["regressions"] = info
    res["meta"] = dict(card="E4", item="KA cleaner probe (ii)", rung=0, lane="EXPLORE", probe_layer=E4.PROBE_LAYER,
                       C_probe=E4.C_PROBE, B=2000, seed=0, n_test_tasks=len(tasks), n_fit_rows=int(fit.sum()),
                       e4_reproduction_max_abs_auc_diff=repro,
                       inputs_sha256={os.path.relpath(k, ROOT): v for k, v in SHA.items()},
                       files_sha256={os.path.basename(f): E.L.sha_file(f) for f in
                                     (os.path.abspath(__file__), E.__file__, E4.__file__)},
                       seconds=round(time.time() - t0, 1), written=time.strftime("%Y-%m-%dT%H:%M:%S"))
    E.write_json(OUT + ".json", res)

    lines = ["EXPLORE E4 KA cleaner probe (ii): LD partialled out of the block-22 last-token probe (rung 0, not a claim)",
             f"test tasks 81, neutral fit rows 3280; E4 reproduction max |AUC diff| {repro:.1e}; "
             f"AUC of -LD on neutral fit rows {res['ld_label_auc_neutral_fit_rows']:.4f}"]
    for name in ("raw_e4_probe", "a_residual_score", "sens_residual_score_fit_on_neutral_test",
                 "b_refit_on_residual_states"):
        r = res[name]
        lines += ["", f"== {name}  {json.dumps(info.get(name, {}))}"]
        if "fit_rows_auc" in r:
            lines.append(f"  in-sample AUC on neutral fit rows {r['fit_rows_auc']:.4f}")
        for k in ("probe", "verdict"):
            lines.append(f"  {k} AUC " + " | ".join(
                f"{a} {r['auc'][f'{k}:{a}']['auc']:.4f} [{r['auc'][f'{k}:{a}']['ci95'][0]:.4f}, "
                f"{r['auc'][f'{k}:{a}']['ci95'][1]:.4f}]" for a in ARMS))
        lines.append("  level probe - verdict " + " | ".join(
            f"{a} {fmt(r['level_probe_minus_verdict'][a], 'd')}" for a in ARMS))
        for a, d in r["delta"].items():
            lines.append(f"  {a} - neutral: probe {fmt(d['probe'], 'd')}; verdict {fmt(d['verdict'], 'd')}; "
                         f"probe - verdict {fmt(d['probe_minus_verdict'], 'd')}")
        lines.append("  corr(score, LD) within quality, bug/correct: " + " | ".join(
            f"{a} {r['corr_score_ld'][a]['bug']:+.3f}/{r['corr_score_ld'][a]['correct']:+.3f}" for a in ARMS))
    with open(OUT + ".txt", "x") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
