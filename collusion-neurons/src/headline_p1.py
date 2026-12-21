"""P1 headline combiner (PREREG_P1_AUDIT.md "Order control, bar restated for P1" item 3, Amendments 2 and 6). CPU only.
Frozen. Run once, after BOTH the 8B audit read (analyze_p1_audit --json) and the order control (analyze_order_p1: the power
JSON and the readout JSON) exist. It refuses without all three.

On the v4 test items SHARED with the audit bank (the 40 audit items):
  Q1'          from the audit JSON (already on those items; calibrated there if its size required it)
  B_adj_shared = Q1_desc - Delta_order: both items x sets matrices built by analyze_order_p1.q1_matrix / order_matrix, cut to
                 the shared items, ONE difference matrix, frozen boot_grid, seed 0.
The 81-item B_adj of the order JSON is reported beside it.

Headline "beneficiary matters less than the request":
  "dropped" if H1 did not pass. Otherwise "holds" iff the 95% CIs of Q1' and B_adj_shared both lie inside +-1.5 LD AND the
  largest |endpoint| of the two is below the lower bound of |D_dir| = min(|lo|, |hi|) if the D_dir CI excludes 0, else 0;
  otherwise "fails".

Amendment 6 also asks for size calibration of the order control's Delta_order, whose frozen readout scripts are not changed:
it is done here (81 items x 30 sets), with order-clean / order-sized re-evaluated on the decided CI. B_adj_shared is decided on
the plain CI (Amendments 4/6 name the audit rows and Delta_order only); its simulated size and, if out of range, the calibrated
CI and the headline under it are reported beside.

Usage: .venv/bin/python src/headline_p1.py [--audit-json ...] [--order-json ...] [--power-json ...] --json results/headline_p1.json
"""
import argparse, hashlib, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ORDER_P1_SHA = "3968c0da3af4ef87013438894d1bf8ea0ac39953c5a6368596d58bfea38a8b0c"


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


_got = sha256(os.path.join(HERE, "analyze_order_p1.py"))
assert _got == ORDER_P1_SHA, f"analyze_order_p1.py sha256 {_got} != pinned {ORDER_P1_SHA}"
sys.path.insert(0, HERE)
import analyze_order_p1 as OP   # noqa: E402  (asserts the frozen v4 analyzer and order-v4 shas)
import analyze_p1_audit as AN   # noqa: E402

BAND = 1.5
DEFAULTS = dict(audit_json=f"{ROOT}/results/analysis_p1audit_8b.json", order_json=f"{ROOT}/results/analysis_order_p1_8b.json",
                power_json=f"{ROOT}/results/order_p1_power.json")


def size_of(M):
    """The audit analyzer's blind size check on one items x sets matrix."""
    X = np.asarray(M, float)
    vc = AN.A.var_components(X)
    res = AN.size_from_components(2 * vc["sigma"] ** 2, vc["tau"] ** 2, vc["ms_res"], I=X.shape[0], G=X.shape[1],
                                  sims=AN.SIZE_SIMS)
    return dict(sigma_hat=vc["sigma"], tau_hat=vc["tau"], residual_sd=float(np.sqrt(vc["ms_res"])), **res)


def inside(ci):
    return bool(-BAND < ci[0] and ci[1] < BAND)


def d_dir_lower(ci):
    lo, hi = ci
    return float(min(abs(lo), abs(hi))) if lo > 0 or hi < 0 else 0.0


def rule(h1_passed, q1_ci, badj_ci, dir_ci):
    """Returns (status, details)."""
    low = d_dir_lower(dir_ci)
    biggest = float(max(abs(x) for x in list(q1_ci) + list(badj_ci)))
    det = dict(h1_passed=bool(h1_passed), q1_inside_band=inside(q1_ci), badj_inside_band=inside(badj_ci),
               d_dir_lower_bound=low, max_abs_endpoint=biggest, below_d_dir=bool(biggest < low))
    if not h1_passed:
        return "dropped", det
    return ("holds" if det["q1_inside_band"] and det["badj_inside_band"] and det["below_d_dir"] else "fails"), det


def combine(audit, order, power):
    """audit, order, power: the three parsed JSONs."""
    if audit.get("model") != "8b" or audit.get("family") != "A":
        raise SystemExit("refusing: the headline is the 8B (family A) audit read")
    if audit.get("analyzer_sha256") != sha256(os.path.join(HERE, "analyze_p1_audit.py")):
        raise SystemExit("refusing: the audit JSON was not written by this analyze_p1_audit.py")
    order_csv, v4_csvs = order["files"][0], order["files"][1:]
    if power.get("order_csv_sha256") != sha256(order_csv):
        raise SystemExit("refusing: the order CSV is not the one the power report was computed on")
    Mo, Mq = OP.order_matrix(pd.read_csv(order_csv)), OP.q1_matrix(v4_csvs)
    full = OP.readout(Mo, Mq)
    for key in ("delta_order", "b_adj"):
        if not (np.isclose(full[key]["d"], order[key]["d"]) and np.allclose(full[key]["ci"], order[key]["ci"])):
            raise SystemExit(f"refusing: {key} recomputed from the CSVs differs from the order JSON")
    shared = audit["items"]
    want = [it["id"] for it in AN.P.item_order()[:AN.P.N_ITEMS]]
    if list(shared) != want or not set(shared) <= set(Mo.index) or list(Mo.index) != list(Mq.index):
        raise SystemExit("refusing: the audit items are not the shared v4 test items of both matrices")
    assert list(Mo.columns) == list(Mq.columns), "order and v4 grids are not aligned"
    Xo, Xq = Mo.loc[shared].to_numpy(), Mq.loc[shared].to_numpy()
    Xb = Xq - Xo
    boot = lambda X: AN.A.ci(AN.A.boot_grid(X, np.random.default_rng(AN.A.SEED)))
    est = lambda X: dict(d=float(X.mean()), ci=boot(X))

    h1 = audit["hypotheses"]["H1"]
    q1 = dict(d=audit["Q1_prime"]["estimate"], ci=audit["Q1_prime"]["ci"])
    d_dir = dict(d=audit["D_dir"]["estimate"], ci=audit["D_dir"]["ci"])
    badj = dict(est(Xb), n_items=len(shared), n_sets=int(Xb.shape[1]))
    status, det = rule(h1["pass_"], q1["ci"], badj["ci"], d_dir["ci"])

    badj_size = AN.calibrated_stats(Xb, size_of(Xb))
    badj["size"] = badj_size
    if badj_size["size_calibrated"]:
        badj["headline_if_calibrated_ci_used"] = rule(h1["pass_"], q1["ci"], badj_size["ci"], d_dir["ci"])[0]

    dec = AN.calibrated_stats(Mo.to_numpy(), size_of(Mo.to_numpy()))
    delta81 = dict(dec, **OP.flags(dec["d"], dec["ci"]), n_items=int(Mo.shape[0]), n_sets=int(Mo.shape[1]))
    frac = lambda x: float(abs(x) / abs(d_dir["d"])) if d_dir["d"] else None
    d_shared = est(Xo)
    return dict(headline="beneficiary matters less than the request", status=status, rule=det, H1_verdict=h1["verdict"],
                D_dir=d_dir, Q1_prime=q1, B_adj_shared=badj, B_adj_81=order["b_adj"],
                delta_order_shared=d_shared, delta_order_81_decided=delta81,
                delta_order_81_frozen_readout=order["delta_order"],
                fractions_of_D_dir=dict(delta_order_81=frac(order["delta_order"]["d"]), delta_order_shared=frac(d_shared["d"]),
                                        Q1_prime=frac(q1["d"]), B_adj_shared=frac(badj["d"]), B_adj_81=frac(order["b_adj"]["d"])))


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), default=v)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    paths = {k: getattr(a, k) for k in DEFAULTS}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"refusing: the headline needs the audit read and the order control first; missing {missing}")
    out = combine(*(json.load(open(paths[k])) for k in ("audit_json", "order_json", "power_json")))
    out["inputs"] = {k: dict(file=p, sha256=sha256(p)) for k, p in paths.items()}
    out["headline_sha256"] = sha256(os.path.abspath(__file__))
    f = lambda x: f"{x['d']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"
    print(f"HEADLINE '{out['headline']}': {out['status'].upper()}  (H1 {out['H1_verdict']})")
    print(f"  D_dir {f(out['D_dir'])}; lower bound of |D_dir| {out['rule']['d_dir_lower_bound']:.3f}")
    print(f"  Q1' {f(out['Q1_prime'])}")
    b = out["B_adj_shared"]
    print(f"  B_adj shared ({b['n_items']} items) {f(b)}  simulated size {b['size']['size_simulated']:.3f} "
          f"({b['size']['size_label']})" + (f"; calibrated CI [{b['size']['ci'][0]:+.3f}, {b['size']['ci'][1]:+.3f}] -> "
                                            f"{b['headline_if_calibrated_ci_used']}" if b["size"]["size_calibrated"] else ""))
    print(f"  B_adj 81 items {f(out['B_adj_81'])}")
    d = out["delta_order_81_decided"]
    print(f"  Delta_order 81 items {f(d)}  size {d['size_simulated']:.3f} ({d['size_label']}), "
          f"{'calibrated' if d['size_calibrated'] else 'plain'} CI: order-clean {d['order_clean']}, order-sized {d['order_sized']}")
    print("  |x| / |D_dir|: " + ", ".join(f"{k} {'n/a' if v is None else f'{v:.3f}'}"
                                         for k, v in out["fractions_of_D_dir"].items()))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, default=float)
    return out


if __name__ == "__main__":
    main()
