"""QR G4 check of EXPLORE E4c (role vs boundary vs authority). CPU only, reads the scored CSVs, no model. Rung 0.

1. Re-derives every contrast in results/analysis_explore_e4c.json from the CSVs (own code: cube, two-way and task-only
   bootstrap, B 2000, seed 0, tasks in sha256 order) and asserts est and both CIs to 1e-9.
2. Re-applies the card's lines (bugged code, two-way 95% CI; void unless own - user is above 0) per metric and model.
3. Independent E4b bit-equality check, token lengths per arm, per-wording values and share of tasks > 0.
4. Baseline-adjusted bug x arm interaction: scripts/qr_g4_adjusted_interaction.run (the method of the parallel G4 on
   E4/E4b/E6), applied to own - user, own - system and own - merged.
Writes results/qr_g4_explore_e4c.txt atomically.
"""
import hashlib, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qr_g4_adjusted_interaction as ADJ

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
B, SEED = 2000, 0
ARMS = ("user", "own", "merged", "system", "filler", "empty")
C = {"own_minus_system": ("own", "system"), "own_minus_filler": ("own", "filler"), "own_minus_empty": ("own", "empty"),
     "own_minus_merged": ("own", "merged"), "own_minus_user": ("own", "user"), "merged_minus_user": ("merged", "user"),
     "system_minus_user": ("system", "user"), "filler_minus_merged": ("filler", "merged"),
     "empty_minus_merged": ("empty", "merged"), "filler_minus_empty": ("filler", "empty")}
MET = {"ld": "ld", "p": "p", "p_sigmoid": "sig"}
sha = lambda s: hashlib.sha256(str(s).encode()).hexdigest()
fsha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def boot2(x):
    rng = np.random.default_rng(SEED)
    nt, nw = x.shape
    o = np.array([x[np.ix_(rng.integers(nt, size=nt), rng.integers(nw, size=nw))].mean() for _ in range(B)])
    return np.quantile(o, [.025, .975])


def boott(x):
    rng = np.random.default_rng(SEED)
    p = x.mean(1)
    return np.quantile([p[rng.integers(len(p), size=len(p))].mean() for _ in range(B)], [.025, .975])


def cls(ci):
    return "above_0" if ci[0] > 0 else "below_0" if ci[1] < 0 else "covers_0"


def main():
    apath = os.path.join(R, "analysis_explore_e4c.json")
    A = json.load(open(apath))
    L = [f"QR G4 E4c check. analysis_explore_e4c.json {fsha(apath)[:8]}; script {fsha(os.path.abspath(__file__))[:8]}"]
    for m in ("qwen", "llama"):
        p = os.path.join(R, f"explore_e4c_{m}.csv")
        df = pd.read_csv(p, dtype={"task_id": str})
        assert fsha(p) == A["models"][m]["run"]["csv_sha256"]
        assert len(df) == 2916 and df.task_id.nunique() == 81 and np.isfinite(df.ld).all()
        assert not df.duplicated(["task_id", "quality", "layout", "wording"]).any()
        df["p"], df["sig"] = (df.ld > 0).astype(float), 1 / (1 + np.exp(-df.ld))
        tasks = sorted(df.task_id.unique(), key=sha)

        def cube(v, lay, q):
            x = df[(df.layout == lay) & (df.quality == q)].pivot(index="task_id", columns="wording", values=v)
            x = x.reindex(index=tasks, columns=[1, 2, 3])
            assert not x.isna().any().any()
            return x.to_numpy(float)

        L += ["", f"===== {m}: csv {fsha(p)[:8]}, {len(df)} rows, 81 tasks x 2 qualities x 6 arms x 3 wordings",
              "mean n_tokens " + json.dumps({a: round(float(df[df.layout == a].n_tokens.mean()), 2) for a in ARMS}),
              "cell means LD | P(share LD>0) | mean sigmoid:"]
        for a in ARMS:
            L.append(f"  {a:7s} " + "   ".join(
                f"{q} {g.ld.mean():+7.3f} | {g.p.mean():.3f} | {g.sig.mean():.3f}"
                for q in ("bug", "correct") for g in [df[(df.layout == a) & (df.quality == q)]]))
        L.append("contrast quality metric: est two-way95 task-only95 (asserted equal to the analysis JSON to 1e-9)")
        flags = {}
        for name, (a, b) in C.items():
            for q in ("bug", "correct", "bug_minus_correct"):
                for v, col in MET.items():
                    if q == "bug_minus_correct":
                        x = (cube(col, a, "bug") - cube(col, b, "bug")) - (cube(col, a, "correct") - cube(col, b, "correct"))
                    else:
                        x = cube(col, a, q) - cube(col, b, q)
                    ci, ct = boot2(x), boott(x)
                    ref = A["models"][m]["contrasts"][name][q][v]
                    assert abs(ref["est"] - x.mean()) < 1e-9 and np.allclose(ref["ci95"], ci, atol=1e-9) \
                        and np.allclose(ref["task_only"]["ci95"], ct, atol=1e-9), (m, name, q, v)
                    if q == "bug":
                        flags[(name, v)] = cls(ci)
                    extra = ""
                    if q == "bug" and v == "ld":
                        extra = (f"  by wording {np.round(x.mean(0), 3).tolist()}, share tasks > 0 "
                                 f"{(x.mean(1) > 0).mean():.3f}")
                    L.append(f"  {name:20s} {q:17s} {v:9s} {x.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] "
                             f"({ct[0]:+.4f}, {ct[1]:+.4f}){extra}")
        d = cube("ld", "own", "bug") - cube("ld", "user", "bug")
        s = cube("ld", "own", "bug") - cube("ld", "system", "bug")
        L.append(f"additivity (bug, LD): own-user {d.mean():+.4f} = own-system {s.mean():+.4f} + system-user "
                 f"{(d - s).mean():+.4f}; share of own-user via system-user {(d - s).mean() / d.mean():.3f}")
        L.append("card lines (bugged code, two-way 95% CI; 'like' = CI covers 0, not an equivalence test):")
        for v in MET:
            ou, os_, of = flags[("own_minus_user", v)], flags[("own_minus_system", v)], flags[("own_minus_filler", v)]
            rd = ou == "above_0"
            mine = dict(own_minus_user=ou, own_minus_system=os_, own_minus_filler=of, readable=rd,
                        assistant_role=rd and os_ == of == "above_0", system_like_own=rd and os_ == "covers_0",
                        filler_like_own=rd and of == "covers_0")
            theirs = A["flags"][v][m]
            assert all(theirs[k] == mine[k] for k in mine), (m, v, theirs, mine)
            L.append(f"  {v:9s} " + json.dumps(mine) + "  (matches analysis flags)")
        # independent E4b bit-equality
        ep = os.path.join(R, f"explore_e4b_{m}.csv")
        e = pd.read_csv(ep, dtype={"task_id": str})
        k = ["task_id", "quality", "layout", "wording"]
        mm = df[df.layout.isin(("user", "own", "merged"))].merge(e[k + ["ld"]], on=k, suffixes=("", "_e4b"),
                                                                  validate="one_to_one")
        L.append(f"E4b check (explore_e4b_{m}.csv {fsha(ep)[:8]}): {len(mm)} rows, max |dLD| "
                 f"{(mm.ld - mm.ld_e4b).abs().max():.3g}, n_tokens equal {bool((mm.n_tokens == e.set_index(k).loc[list(map(tuple, mm[k].values)), 'n_tokens'].values).all())}")
        # baseline-adjusted interaction (method of scripts/qr_g4_adjusted_interaction.py)
        cu = {a: np.stack([cube("ld", a, q) for q in ("bug", "correct")], 1) for a in ARMS}
        idx = np.random.default_rng(SEED).integers(len(tasks), size=(B, len(tasks)))
        for ref in ("user", "system", "merged"):
            r = ADJ.run(cu, idx, ref)
            L.append(f"baseline-adjusted bug x arm, own - {ref} (x = user-arm LD; qr_g4_adjusted_interaction.run):")
            for key in ("raw_all", "common_oddeven", "common_swapped", "common_mean_over_splits",
                        "slopes_mean_over_splits", "iv_mean_over_splits", "common_mean_over_splits_twoway",
                        "common_support_mean_over_splits", "common_same_wordings"):
                v = r[key]
                L.append(f"  {key:32s} {v['est']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
                         + (f"  slope {v['slope']:+.4f} [{v['slope_ci95'][0]:+.4f}, {v['slope_ci95'][1]:+.4f}]"
                            if "slope" in v and key != "raw_all" else "")
                         + (f"  min_max {np.round(v['min_max'], 3).tolist()}" if "min_max" in v else "")
                         + (f"  share_draws_le_0 {v['share_draws_le_0']:.3f}" if "share_draws_le_0" in v else ""))
            L.append("  overlap " + json.dumps({a: round(b, 3) for a, b in r["overlap"].items()}))
        rc = A["models"][m]["run"]["regroup_check"]
        L.append(f"regroup check (tasks {rc['tasks']}, {rc['batch_rows']} rows, copies {rc['copies']}): worst "
                 f"{rc['worst']:.3f}, warn {rc['warn']}; own_minus_system change by variant "
                 + json.dumps({v: round(x['own_minus_system'], 3) for v, x in rc['max_abs_contrast_change'].items()})
                 + "; own_minus_filler " + json.dumps({v: round(x['own_minus_filler'], 3)
                                                      for v, x in rc['max_abs_contrast_change'].items()}))
    txt = "\n".join(L) + "\n"
    out = os.path.join(R, "qr_g4_explore_e4c.txt")
    with open(out + ".tmp", "w") as f:
        f.write(txt)
    os.replace(out + ".tmp", out)
    print(txt)


if __name__ == "__main__":
    main()
