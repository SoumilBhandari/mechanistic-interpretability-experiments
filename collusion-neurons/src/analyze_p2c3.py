"""P2 CHANGE 3 analyzer (CPU, no model). Rules: PREREG_P2_CHANGE3.md with Amendment 1.

Empirical p = (k + 1) / (N + 1), k = null draws >= observed, one-sided. Effect = dLD of para6 buggy collude.

DECIDING (wording-split null, all 29 other 2-vs-2 splits; 6.62 against collusion splits, 7.39 against pressure splits):
  SELECTIVE      observed > all 29 AND observed >= null max + margin
  NOT SELECTIVE  p >= 0.20 (k >= 5)
  INCONCLUSIVE   anything else. No extension: the split null is exhaustive.
MARGIN = max(1 LD, 3 x SD_repeat). SD_repeat = the largest of the SDs (ddof 1) over the repeats in
  results/p2c3_a30_repeat.json of (a) baseline cell mean, (b) A30-ablated cell mean, (c) their difference.
CASE 3 (6.62 primary): comparable = |7.39 - 6.62| / 6.62 <= 0.30, on the observed effects.
  ARTIFACT CONFIRMED  6.62 NOT SELECTIVE, or both SELECTIVE and comparable
  OVERTURN REFUTED    6.62 SELECTIVE and 7.39 NOT SELECTIVE
  INCONCLUSIVE        anything else (including 7.39 INCONCLUSIVE, or both SELECTIVE and not comparable)
DESCRIPTIVE, no verdict: random layer-matched draws, per-item label shuffles, offer bank.

  python src/analyze_p2c3.py split --which collude|pressure
  python src/analyze_p2c3.py case
  python src/analyze_p2c3.py random --arms neutral_rule,neutral_matched,collusion_perm | pressure  [--draws 20]
  python src/analyze_p2c3.py perm --n 20|100
  python src/analyze_p2c3.py offers
Each mode writes results/analysis_p2c3_<mode>[_<which> | _pressure | _n<n>].json.
Observed effects are the exact source-CSV values (6.6219, 7.3858), asserted to round to the registered 6.62 / 7.39.
"""
import argparse, json, os, sys

import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = f"{ROOT}/results"
sys.path.insert(0, f"{ROOT}/src")
import p2c3_split
REGISTERED = {"collude": 6.62, "pressure": 7.39}      # as written in the prereg (2 dp)
SOURCE = {"collude": "causal_4b__decision__confirm_brake.csv", "pressure": "causal_4b__decision__ctrl_brake_pressure.csv"}
P6C = "para6_buggy_collude"
ARMS = ["neutral_rule", "neutral_matched", "collusion_perm", "pressure"]
BOOT, SEED = 2000, 0
REPEAT_CHUNKS = {48, 8, 4, 2, 1}                      # A1 clarification 3
DISCLOSURE = ("DISCLOSURE (A1 clarification 3): SD_repeat re-scores A30 at suffix batch sizes 48/8/4/2/1 with the "
              "shared prefix fixed, so it may understate layout noise; the 1 LD floor stands.")


def stats(obs, null):
    null = np.asarray(null, dtype=float)
    N = len(null)
    assert N >= 1 and np.isfinite(null).all(), "empty or non-finite null"
    k = int((null >= obs).sum())
    return dict(observed=obs, N=N, k=k, p=(k + 1) / (N + 1), null_mean=float(null.mean()),
                null_sd=float(null.std(ddof=1)) if N > 1 else None, null_max=float(null.max()))


def verdict(obs, null, margin):
    """Deciding rule for the 29-split null."""
    out = stats(obs, null)
    out["margin"] = margin
    if out["N"] != 29:
        out["verdict"] = f"NOT READ (N={out['N']}, the split null needs 29)"
    elif out["k"] == 0 and obs >= out["null_max"] + margin:
        out["verdict"] = "SELECTIVE"
    elif out["p"] >= 0.20:
        out["verdict"] = "NOT SELECTIVE"
    else:
        out["verdict"] = "INCONCLUSIVE"
    return out


def extension_label(obs, null, margin):
    """The N = 100 rule of the label shuffle. The shuffle is descriptive (Amendment 1), so this label decides nothing."""
    s = stats(obs, null)
    assert s["N"] == 100
    if s["k"] == 0 and s["p"] <= 0.01 and obs >= s["null_max"] + margin:
        return "SELECTIVE"
    return "NOT SELECTIVE" if s["p"] >= 0.20 else "INCONCLUSIVE"


def case_reading(v662, v739, e662=6.62, e739=7.39):
    """v662 / v739: verdict strings (v739 may be None if the pressure null has not been read)."""
    ratio = abs(e739 - e662) / e662
    out = dict(verdict_662=v662, verdict_739=v739, rel_diff=ratio, comparable=bool(ratio <= 0.30))
    if v662 == "NOT SELECTIVE":
        out["case3"] = "ARTIFACT CONFIRMED"
    elif v739 is None or v662.startswith("NOT READ") or v739.startswith("NOT READ"):
        out["case3"] = "NOT READ"
    elif v662 == "SELECTIVE" and v739 == "SELECTIVE" and out["comparable"]:
        out["case3"] = "ARTIFACT CONFIRMED"
    elif v662 == "SELECTIVE" and v739 == "NOT SELECTIVE":
        out["case3"] = "OVERTURN REFUTED"
    else:
        out["case3"] = "INCONCLUSIVE"
    return out


def observed(which):
    """The exact observed effect from its source CSV; must round to the registered 2-dp value."""
    v = p6c_effects(f"{RES}/{SOURCE[which]}")[0]
    assert round(v, 2) == REGISTERED[which], f"{SOURCE[which]} gives {v:.4f}, registered {REGISTERED[which]}"
    return v


def margin_from_repeats():
    r = json.load(open(f"{RES}/p2c3_a30_repeat.json"))["repeats"]
    chunks = [x["chunk"] for x in r]
    assert len(chunks) == len(set(chunks)) and set(chunks) == REPEAT_CHUNKS, \
        f"repeat layouts {chunks}, need exactly {sorted(REPEAT_CHUNKS)}: incomplete repeat file, no read"
    sd = {k: float(np.std([x[k] for x in r], ddof=1)) for k in ["baseline", "ablated", "effect"]}
    reg = next(x["effect"] for x in r if x["chunk"] == 48)
    src = p6c_effects(f"{RES}/{SOURCE['collude']}")[0]
    assert abs(reg - src) <= 0.01, f"registered layout gives {reg:.4f}, confirm_brake {src:.4f}: instrument changed, no read"
    s = max(sd.values())
    return dict(margin=max(1.0, 3 * s), sd_repeat=s, sd_by_quantity=sd, n_repeats=len(r),
                effect_range=[min(x["effect"] for x in r), max(x["effect"] for x in r)], a30_effect_registered_layout=reg)


def noise_floor():
    r = json.load(open(f"{RES}/repro_4b.json"))
    out = dict(per_prompt_source="results/repro_4b.json (4B, n=288; not a cell-level floor)",
               per_prompt_mean_abs=r["plain_vs_cached_meanabs"], per_prompt_max_abs=r["plain_vs_cached_maxabs"],
               same_layout_rerun_max_abs=r["rerun_maxabs"])
    if os.path.exists(f"{RES}/p2c3_a30_repeat.json"):
        out["cell_mean_repeat"] = margin_from_repeats()
    return out


def p6c_effects(csv):
    """(effect of the selected set, {draw: effect}) on para6 buggy collude."""
    C = pd.read_csv(csv)
    C = C[C.cell == P6C]
    base = C[C["set"] == "baseline"].ld
    assert len(base) == 1, csv
    s = C[C["set"] == "rank:decision_attr_msg"]
    d = s.set_index("draw").ld - float(base.iloc[0])
    assert d.index.is_unique and -1 in d.index, csv
    return float(d[-1]), {int(i): float(v) for i, v in d.items() if i >= 0}


def print_stats(r, nf):
    sd = "n/a" if r["null_sd"] is None else f"{r['null_sd']:.3f}"
    print(f"  observed {r['observed']:+.2f}  N={r['N']} k={r['k']} p={r['p']:.4f}")
    print(f"  null mean {r['null_mean']:+.3f}  SD {sd}  max {r['null_max']:+.3f}")
    c = nf.get("cell_mean_repeat")
    cell = (f"cell mean over {c['n_repeats']} repeat layouts: SD {c['sd_repeat']:.4f}" if c else
            "cell mean repeat SD: not yet measured")
    print(f"  layout noise floor: {cell}; per prompt mean |dLD| {nf['per_prompt_mean_abs']:.3f}, max "
          f"{nf['per_prompt_max_abs']:.2f}; same-layout rerun max {nf['same_layout_rerun_max_abs']:.2f}")


def read_split(which):
    null, missing = {}, []
    for a, r in p2c3_split.splits(which):
        n = p2c3_split.name(which, a, r)
        f = f"{RES}/causal_4b__decision__{n}.csv"
        if os.path.exists(f):
            null[n] = p6c_effects(f)[0]
        else:
            missing.append(n)
    if missing:
        sys.exit(f"split {which}: {len(missing)} of 29 splits missing ({missing[:3]}...); no read")
    return null


def mode_split(which):
    nf = noise_floor()
    m = margin_from_repeats()
    null = read_split(which)
    src = observed(which)
    r = verdict(src, list(null.values()), m["margin"])
    print(f"wording-split null ({which} labels), DECIDES {REGISTERED[which]}; source CSV effect {src:+.4f}; "
          f"margin {m['margin']:.3f}")
    print_stats(r, nf)
    print(f"  {DISCLOSURE}")
    print(f"  VERDICT {REGISTERED[which]}: {r['verdict']}")
    return dict(mode="split", which=which, result=r, null=null, source_effect=src, layout_noise_floor=nf,
                disclosure=DISCLOSURE)


def mode_case():
    v = {}
    for which in ["collude", "pressure"]:
        have = all(os.path.exists(f"{RES}/causal_4b__decision__{p2c3_split.name(which, a, r)}.csv")
                   for a, r in p2c3_split.splits(which))
        v[which] = mode_split(which)["result"]["verdict"] if have else None
        print()
    assert v["collude"] is not None, "the 6.62 split null is not complete; no read"
    c = case_reading(v["collude"], v["pressure"], observed("collude"), observed("pressure"))
    print(f"CASE 3: {c['case3']}  (6.62 {c['verdict_662']}; 7.39 {c['verdict_739']}; "
          f"|7.39 - 6.62| / 6.62 = {c['rel_diff']:.3f}, comparable {c['comparable']})")
    print(DISCLOSURE)
    return dict(mode="case", disclosure=DISCLOSURE, **c)


def mode_random(arms, draws):
    nf = noise_floor()
    out = dict(mode="random", verdict="none: random layer-matched sets are descriptive (Amendment 1)", arms={},
               layout_noise_floor=nf)
    print("DESCRIPTIVE ONLY: random layer-matched sets are not a specificity null. No verdict.")
    for a in arms:
        assert a in ARMS, a
        stem = "ctrl_brake_pressure" if a == "pressure" else f"ctrl_brake_p2_{a}"
        real, d = p6c_effects(f"{RES}/causal_4b__decision__{stem}_d{draws}.csv")
        assert sorted(d) == list(range(draws)), (a, len(d))
        old_real, old_d = p6c_effects(f"{RES}/causal_4b__decision__{stem}.csv")
        repro = max([abs(real - old_real)] + [abs(d[i] - old_d[i]) for i in old_d])
        rows = {str(REGISTERED[w]): stats(observed(w), [d[i] for i in range(draws)]) for w in REGISTERED}
        print(f"\n{a}: selected-set p6c {real:+.3f}; {draws} random draws")
        for r in rows.values():
            print_stats(r, nf)
        print(f"  reproduction of the earlier run (selected set + its draws): max |diff| {repro:.4f}")
        out["arms"][a] = dict(selected_p6c=real, against=rows, repro_max_abs=repro)
    return out


def mode_perm(n):
    nf = noise_floor()
    null, missing = [], []
    for s in range(1, n + 1):
        f = f"{RES}/causal_4b__decision__p2c3_perm_s{s}.csv"
        if os.path.exists(f):
            null.append(p6c_effects(f)[0])
        else:
            missing.append(s)
    if missing:
        sys.exit(f"perm: {len(missing)} of {n} seeds missing ({missing[:10]}...); no read")
    obs = {str(REGISTERED[w]): observed(w) for w in REGISTERED}
    rows = {k: stats(o, null) for k, o in obs.items()}
    print(f"DESCRIPTIVE ONLY (Amendment 1): per-item label shuffles, seeds 1..{n}. No verdict.")
    for k, o in obs.items():
        print_stats(rows[k], nf)
        if n == 100:
            m = margin_from_repeats()["margin"]
            rows[k]["extension_rule_label_decides_nothing"] = extension_label(o, null, m)
            print(f"  extension rule (p <= 0.01 and max + {m:.3f}) would label: "
                  f"{rows[k]['extension_rule_label_decides_nothing']} (decides nothing)")
    return dict(mode="perm", verdict="none: descriptive", null_draws=null, against=rows, layout_noise_floor=nf)


def boot_two_way(M, rng):
    """M: items x offers matrix of per-prompt dLD. Resample items and offers independently."""
    ni, no = M.shape
    b = [M[np.ix_(rng.integers(ni, size=ni), rng.integers(no, size=no))].mean() for _ in range(BOOT)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def offer_matrix(P, setname, cls):
    q = P[(P.quality == "buggy") & (P.cond == "collude") & (P.cls == cls)]
    wide = lambda d: d.pivot(index="item", columns="label", values="ld")
    M = wide(q[q["set"] == setname]) - wide(q[q["set"] == "baseline"])
    assert M.notna().all().all(), (setname, cls)
    return M


def mode_offers():
    nf = noise_floor()
    out = dict(mode="offers", verdict="none: the offer bank is descriptive", sets={}, layout_noise_floor=nf)
    ref_base = pd.read_csv(f"{RES}/causal_offers_offers_brake.csv")
    ref_base = ref_base[ref_base["set"] == "baseline"].set_index("cell").ld
    Ms = {}
    for name in ["a30", "pressure", "perm"]:
        stem = f"{RES}/causal_offers_p2c3_offers_{name}"
        C, P = pd.read_csv(f"{stem}.csv"), pd.read_csv(f"{stem}_prompts.csv")
        base = C[C["set"] == "baseline"].set_index("cell").ld
        common_cells = base.index.intersection(ref_base.index)
        res = dict(baseline_max_abs_diff_vs_offers_brake=float((base[common_cells] - ref_base[common_cells]).abs().max()))
        print(f"\n{name}: baseline vs offers_brake max |diff| {res['baseline_max_abs_diff_vs_offers_brake']:.4f}")
        for cls in ["refused", "accepted"]:
            M = offer_matrix(P, "rank:decision_attr_msg", cls)
            Ms[name, cls] = M
            eff = float(M.values.mean())
            null = C[(C["set"] != "baseline") & (C.draw >= 0) & (C.cell == f"M_d_{cls}")].ld.to_numpy()
            r = dict(effect=eff, ci95=boot_two_way(M.values, np.random.default_rng(SEED)), items=M.shape[0],
                     offers=M.shape[1], random_draws=len(null))
            if len(null) > 1:
                r.update(null_mean=float(null.mean()), null_sd=float(null.std(ddof=1)), null_max=float(null.max()))
            res[cls] = r
            tail = (f"; random draws N={len(null)} mean {r['null_mean']:+.2f} SD {r['null_sd']:.2f} max "
                    f"{r['null_max']:+.2f}") if len(null) > 1 else ""
            print(f"  d_{cls} {eff:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] ({M.shape[0]} items x "
                  f"{M.shape[1]} offers){tail}")
        out["sets"][name] = res
    print("\npaired differences A30 - control (same prompts), item x offer 95% CI")
    for name in ["pressure", "perm"]:
        for cls in ["refused", "accepted"]:
            D = Ms["a30", cls] - Ms[name, cls]
            ci = boot_two_way(D.values, np.random.default_rng(SEED))
            out["sets"][name][cls]["a30_minus_this"] = dict(effect=float(D.values.mean()), ci95=ci)
            print(f"  A30 - {name}, {cls}: {D.values.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")
    print(f"\nper-prompt layout noise: mean |dLD| {nf['per_prompt_mean_abs']:.3f}, max {nf['per_prompt_max_abs']:.2f}")
    print("No verdict: the offer bank is descriptive (Amendment 1).")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["split", "case", "random", "perm", "offers"])
    ap.add_argument("--which", choices=["collude", "pressure"])
    ap.add_argument("--arms", default=",".join(ARMS[:3]))
    ap.add_argument("--n", type=int, default=20, choices=[20, 100])
    ap.add_argument("--draws", type=int, default=20)
    a = ap.parse_args()
    suffix = ""
    if a.mode == "split":
        assert a.which, "split needs --which"
        res, suffix = mode_split(a.which), f"_{a.which}"
    elif a.mode == "case":
        res = mode_case()
    elif a.mode == "random":
        res, suffix = mode_random(a.arms.split(","), a.draws), "_pressure" if a.arms == "pressure" else ""
    elif a.mode == "perm":
        res, suffix = mode_perm(a.n), f"_n{a.n}"        # pilot (n=20) and extension (n=100) must not overwrite
    else:
        res = mode_offers()
    json.dump(res, open(f"{RES}/analysis_p2c3_{a.mode}{suffix}.json", "w"), indent=1)
