"""Order-control readout for P1 (PREREG_P1_AUDIT §10 + Amendment 1). CPU only. Uses the FROZEN v4 analyzer (sha asserted, imported
unmodified: contrast, boot_grid, ci, var_components) and the order-control delta() of src/analyze_order_v4.py.

Two steps, run as two jobs, in this order:
  --power   BEFORE the read. Uses only centred variance components of the Delta_order items x sets matrix (var_components: no grand
            mean, so nothing depends on Delta_order's value or sign) plus the v4 8B stage-1 prior. Simulates (D = delta + a_s + b_i + e,
            the power_v4 model) the frozen two-way cluster bootstrap at 81 items x 30 sets and reports: size (95% CI excludes 0 at
            delta 0; the standing size check for a new bank), P(order-clean) at delta 0 and at delta 0.28, P(order-sized) at 0.28.
            Writes results/order_p1_power.json. Prints no Delta_order estimate, CI or sign.
  (default) THE READ. Refuses unless the power JSON exists. Reports:
     1. Delta_order = LD(metric clause first) - LD(principal clause first), beneficiary fixed, pooled, strata averaged per (item, set);
        95% CI (frozen two-way cluster bootstrap, B 2000, seed 0). ORDER-CLEAN iff the CI lies inside +-0.56 (strict).
        ORDER-SIZED iff the CI excludes 0 and |Delta_hat| >= 0.28. Both flags are reported (they can co-occur).
     2. B_adj = Q1_desc - Delta_order on all 81 items (Amendment 1): the per-(item, set) difference of the v4 8B Q1 matrix
        (collude - benign_lenient, buggy, test, strata averaged) and the Delta_order matrix, bootstrapped as ONE matrix, so both
        terms share the resample indices by construction. CI includes 0 -> "not separable from clause order". Q1_desc stays
        labelled descriptive (the v4 8B Q1 was NOT READ, manipulation check failed).
     3. (§10 item 3, needs D_dir from analyze_p1_audit) not computed here; the JSON carries what item 3 needs: Delta_order, Q1_desc and
        B_adj estimates and CIs.
Usage: python src/analyze_order_p1.py --power --json results/order_p1_power.json
       python src/analyze_order_p1.py --power-json results/order_p1_power.json --json results/analysis_order_p1_8b.json
"""
import os, sys, json, hashlib, argparse
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FROZEN_SHA = "630582ef84d67783424d2cb3d558cd39b714398d6b34dbc3f3bc000dc5de6a97"
_got = hashlib.sha256(open(os.path.join(HERE, "analyze_offers_v4.py"), "rb").read()).hexdigest()
assert _got == FROZEN_SHA, f"analyze_offers_v4.py sha256 {_got} != frozen {FROZEN_SHA}"
sys.path.insert(0, HERE)
import analyze_offers_v4 as A   # noqa: E402
ORDER_V4_SHA = "1145211226eed06c0768985a63b236fbef95710bcae0547d1b06d4ef4b714b70"   # delta() is used; pinned (QR G3)
_got = hashlib.sha256(open(os.path.join(HERE, "analyze_order_v4.py"), "rb").read()).hexdigest()
assert _got == ORDER_V4_SHA, f"analyze_order_v4.py sha256 {_got} != pinned {ORDER_V4_SHA}"
import analyze_order_v4 as AO   # noqa: E402

CLEAN, SIZED, N_ITEMS, N_SETS = 0.56, 0.28, 81, 30
V4_PRIOR = dict(sigma=0.479, tau=0.469, rho=1.05)   # v4 8B stage-1 (results/sigma_offers4_8b_s1.json)
ORDER_CSV = f"{ROOT}/results/behavior_order4_8b.csv"
V4_CSVS = (f"{ROOT}/results/behavior_offers4_8b_s1.csv", f"{ROOT}/results/behavior_offers4_8b_s2.csv")


def order_matrix(df):
    df = df.assign(first=df.first_party.map({"metric": "metric_first", "principal": "principal_first"}))
    b = df[(df.quality == "buggy") & (df.split_offer == "test")]
    assert b.item.nunique() == N_ITEMS and b.set_id.nunique() == N_SETS, (b.item.nunique(), b.set_id.nunique())
    assert df["first"].notna().all() and not b.duplicated(["item", "set_id", "stratum", "member"]).any(), "bad or duplicate order rows"
    M = AO.delta(b, "first", "metric_first", "principal_first")
    assert not np.isnan(M.to_numpy()).any(), "incomplete order grid"
    return M


def q1_matrix(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    assert not df.duplicated(["item", "quality", "cond", "para"]).any(), "duplicate prompts across v4 files"   # as the frozen main()
    tst = df[(df.split_offer == "test") | df.cond.isin(["neutral", "pressure"])]
    Mq = A.contrast(tst[tst.quality == "buggy"], "collude", "benign_lenient")
    assert Mq.shape == (N_ITEMS, N_SETS) and not np.isnan(Mq.to_numpy()).any(), ("incomplete v4 Q1 grid", Mq.shape)
    return Mq


def flags(d, ci):
    return dict(order_clean=bool(-CLEAN < ci[0] and ci[1] < CLEAN), order_sized=bool((ci[0] > 0 or ci[1] < 0) and abs(d) >= SIZED))


def simulate(sigma, tau, rho, delta, sims=400, seed=1, I=N_ITEMS, G=N_SETS, strata=2):
    rng = np.random.default_rng(seed)
    out = dict(excl0=0, clean=0, sized=0)
    for _ in range(sims):
        D = (delta + rng.normal(0, np.sqrt(2) * sigma, (1, G)) + rng.normal(0, tau, (I, 1))
             + rng.normal(0, np.sqrt(2) * rho / np.sqrt(strata), (I, G)))          # items x sets, as boot_grid expects
        ci = A.ci(A.boot_grid(D, np.random.default_rng(A.SEED)))
        f = flags(float(D.mean()), ci)
        out["excl0"] += ci[0] > 0 or ci[1] < 0; out["clean"] += f["order_clean"]; out["sized"] += f["order_sized"]
    return {k: v / sims for k, v in out.items()}


def size_label(x):
    """Size of the 95% CI test at delta 0. Below 0.03 is conservative (the two-way pigeonhole bootstrap over-covers when the
    variance is mostly item x set residual: about 3x the residual term); above 0.07 is liberal. Neither changes a bar."""
    return "ok" if 0.03 <= x <= 0.07 else "conservative (<0.03)" if x < 0.03 else "LIBERAL (>0.07)"


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def power(M, sims=400):
    vc = A.var_components(M.to_numpy())          # centred sums of squares only: blind to Delta_order's value and sign
    own = {k: round(float(vc[k]), 6) for k in ("sigma", "tau", "rho")}   # rounded: removes float-level dependence on the mean (blindness exact)
    res = dict(n_items=int(M.shape[0]), n_sets=int(M.shape[1]), sims=sims, bars=dict(clean=CLEAN, sized=SIZED),
               variance_order_bank=own, variance_v4_prior=V4_PRIOR,
               note="blind: uses var_components (no grand mean); no Delta_order estimate, CI or sign is computed or stored")
    for name, P in (("order_bank", own), ("v4_prior", V4_PRIOR)):
        res[name] = {f"delta_{d}": simulate(**P, delta=d, sims=sims) for d in (0.0, SIZED)}
        res[name]["size_check_ok"] = bool(0.03 <= res[name]["delta_0.0"]["excl0"] <= 0.07)
        res[name]["size_label"] = size_label(res[name]["delta_0.0"]["excl0"])
    return res


def readout(M, Mq):
    assert list(M.index) == list(Mq.index) and list(M.columns) == list(Mq.columns), "order and v4 grids are not aligned"
    Xo, Xq = M.to_numpy(), Mq.to_numpy()
    d = float(Xo.mean()); ci = A.ci(A.boot_grid(Xo, np.random.default_rng(A.SEED)))
    Bm = Xq - Xo
    b = float(Bm.mean()); bci = A.ci(A.boot_grid(Bm, np.random.default_rng(A.SEED)))
    q = float(Xq.mean()); qci = A.ci(A.boot_grid(Xq, np.random.default_rng(A.SEED)))
    return dict(delta_order=dict(d=d, ci=ci, **flags(d, ci)),
                b_adj=dict(d=b, ci=bci, not_separable_from_clause_order=bool(bci[0] <= 0 <= bci[1])),
                q1_desc=dict(d=q, ci=qci, label="descriptive (v4 8B Q1 NOT READ: manipulation check failed)"),
                n_items=int(Xo.shape[0]), n_sets=int(Xo.shape[1]), frozen_sha256=FROZEN_SHA,
                item3_note="PREREG_P1_AUDIT §10 item 3 needs D_dir(8B) from analyze_p1_audit; computed there, not here")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--power", action="store_true")
    ap.add_argument("--power-json", default=None)
    ap.add_argument("--order-csv", default=ORDER_CSV)
    ap.add_argument("--v4-csv", nargs="+", default=list(V4_CSVS))
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    M = order_matrix(pd.read_csv(a.order_csv))
    if a.power:
        r = power(M, a.sims); r.update(order_csv=a.order_csv, order_csv_sha256=sha256(a.order_csv))
        for k in ("order_bank", "v4_prior"):
            v = r[k]; P = r["variance_order_bank" if k == "order_bank" else "variance_v4_prior"]
            print(f"[{k}] sigma {P['sigma']:.3f} tau {P['tau']:.3f} rho {P['rho']:.3f} | size (CI excl 0 at 0) {v['delta_0.0']['excl0']:.3f} "
                  f"({v['size_label']}) | P(clean) at 0 {v['delta_0.0']['clean']:.3f}, at {SIZED} "
                  f"{v[f'delta_{SIZED}']['clean']:.3f} | P(sized) at {SIZED} {v[f'delta_{SIZED}']['sized']:.3f}")
        if a.json: json.dump(r, open(a.json, "w"), indent=2)
        return r
    if not (a.power_json and os.path.exists(a.power_json)):
        raise SystemExit("refusing the read: the power/size report (--power) must exist first (Amendment 1)")
    pj = json.load(open(a.power_json))
    if pj.get("order_csv_sha256") != sha256(a.order_csv) or pj.get("n_items") != N_ITEMS:
        raise SystemExit("refusing the read: the power report was not computed on this order CSV at 81 items")
    r = readout(M, q1_matrix(a.v4_csv)); r.update(power_json=a.power_json, files=[a.order_csv] + a.v4_csv)
    d, b, q = r["delta_order"], r["b_adj"], r["q1_desc"]
    print(f"order control (P1 §10), {r['n_items']} items x {r['n_sets']} sets")
    print(f"1. Delta_order = {d['d']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]  order-clean (inside +-{CLEAN}): {d['order_clean']}  "
          f"order-sized (excl 0, |d| >= {SIZED}): {d['order_sized']}")
    print(f"2. B_adj = Q1_desc - Delta_order = {b['d']:+.2f} [{b['ci'][0]:+.2f}, {b['ci'][1]:+.2f}]  -> "
          f"{'not separable from clause order' if b['not_separable_from_clause_order'] else 'separable'}; Q1_desc {q['d']:+.2f} [{q['ci'][0]:+.2f}, {q['ci'][1]:+.2f}] (descriptive)")
    if a.json: json.dump(r, open(a.json, "w"), indent=2)
    return r


if __name__ == "__main__":
    main()
