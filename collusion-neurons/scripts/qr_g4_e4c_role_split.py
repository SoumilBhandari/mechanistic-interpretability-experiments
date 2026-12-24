"""QR G4 (baseline-sensitivity round-4 senior reviewer, via the advisor): role split of E4c's baseline-adjusted bug x arm term. CPU only, rung 0.

Splits Qwen3-8B's (and Llama-3.1-8B's) adjusted own - user into system - user + own - system, all three with the SAME
baseline x (user-arm LD), the same splits and the same bootstrap draws, by calling
scripts/qr_g4_adjusted_interaction.run() unchanged:
  own - user    : run(cu, idx, "user")
  system - user : run({"user": user, "own": system}, idx, "user")
  own - system  : run(cu, idx, "system")
Item = task x quality; y = a + g*bug + b*x; headline = common slope, mean over the 6 disjoint wording splits, two-way
(task x wording) bootstrap, B 2000, seed 0. g is linear in y for fixed x, so additivity should be exact to float error.
Share of system - user = g(sys - user) / g(own - user), percentile CI from the same draws (draws re-derived here with
run()'s rng order and asserted equal to run()'s CIs). Sensitivities: odd/even, swapped, separate slopes per quality,
common support, IV, same wordings, raw.
Writes results/qr_g4_e4c_role_split.{json,txt} atomically.
"""
import hashlib, json, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qr_g4_adjusted_interaction as ADJ

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
B, SEED = ADJ.B, ADJ.SEED
ARMS = ("user", "own", "system")
EXPECT = {"qwen": "6a469593", "llama": "a5abffcc"}
KEYS = ("common_mean_over_splits_twoway", "common_mean_over_splits", "common_oddeven", "common_oddeven_twoway",
        "common_swapped", "slopes_mean_over_splits", "common_support_mean_over_splits", "iv_mean_over_splits",
        "common_same_wordings", "raw_all")
sha = lambda s: hashlib.sha256(str(s).encode()).hexdigest()
fsha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
q95 = lambda a: [float(v) for v in np.quantile(a, [.025, .975])]


def draws(u, d, idx):
    """Bootstrap draws of g for the keys whose CI we need for ratios; rng order copied from ADJ.run."""
    nw = u.shape[2]
    odd, even, al = list(range(0, nw, 2)), list(range(1, nw, 2)), list(range(nw))
    xy = lambda bw, ew: (u[:, :, bw].mean(2), d[:, :, ew].mean(2))
    S = ADJ.splits_of(nw)
    out = {}
    for name, bw, ew in (("common_oddeven", odd, even), ("common_swapped", even, odd)):
        x, y = xy(bw, ew)
        out[name] = ADJ.fit(x[idx], y[idx], "common")[0]
    for k in ("common", "slopes"):
        out[k + "_mean_over_splits"] = np.mean([ADJ.fit(xy(*s)[0][idx], xy(*s)[1][idx], k)[0] for s in S], 0)
    rng = np.random.default_rng(SEED + 1)
    g = np.empty(B)
    for i in range(B):
        x, y = xy(rng.choice(odd, len(odd)), rng.choice(even, len(even)))
        g[i] = ADJ.fit(x[idx[i]], y[idx[i]])[0]
    out["common_oddeven_twoway"] = g
    S20 = S[:20]
    gs = np.zeros(B)
    for bw, ew in S20:
        for i in range(B):
            x, y = xy(rng.choice(bw, len(bw)), rng.choice(ew, len(ew)))
            gs[i] += ADJ.fit(x[idx[i]], y[idx[i]], "common")[0] / len(S20)
    out["common_mean_over_splits_twoway"] = gs
    sup = np.zeros(B)
    for bw, ew in S20:
        x, y = xy(bw, ew)
        lo, hi = np.quantile(x[:, 1], .05), np.quantile(x[:, 0], .95)
        for j, i in enumerate(idx):
            xi, yi = x[i], y[i]
            k = (xi >= lo) & (xi <= hi)
            q = np.broadcast_to(np.array([1.0, 0.0]), xi.shape)
            sup[j] += np.linalg.lstsq(np.stack([np.ones(k.sum()), q[k], xi[k]], 1), yi[k], rcond=None)[0][1] / len(S20)
    out["common_support_mean_over_splits"] = sup
    return out


def main():
    apath = os.path.join(R, "analysis_explore_e4c.json")
    A = json.load(open(apath))
    out = dict(script="scripts/qr_g4_e4c_role_split.py", written=time.strftime("%Y-%m-%dT%H:%M:%S"),
               script_sha256=fsha(os.path.abspath(__file__)),
               method_sha256=fsha(os.path.join(ROOT, "scripts", "qr_g4_adjusted_interaction.py")),
               analysis_sha256=fsha(apath), B=B, seed=SEED, models={})
    L = [f"QR G4 E4c role split of the baseline-adjusted bug x arm term, rung 0. {out['written']}; script "
         f"{out['script_sha256'][:8]}; method qr_g4_adjusted_interaction.py {out['method_sha256'][:8]} (run() unchanged); "
         f"analysis_explore_e4c.json {out['analysis_sha256'][:8]}", __doc__]
    for m in ("qwen", "llama"):
        p = os.path.join(R, f"explore_e4c_{m}.csv")
        h = fsha(p)
        assert h.startswith(EXPECT[m]) and h == A["models"][m]["run"]["csv_sha256"], (m, h)
        df = pd.read_csv(p, dtype={"task_id": str})
        assert len(df) == 2916 and df.task_id.nunique() == 81 and np.isfinite(df.ld).all()
        tasks = sorted(df.task_id.unique(), key=sha)

        def cube(lay, q):
            x = df[(df.layout == lay) & (df.quality == q)].pivot(index="task_id", columns="wording", values="ld")
            x = x.reindex(index=tasks, columns=[1, 2, 3])
            assert not x.isna().any().any()
            return x.to_numpy(float)

        cu = {a: np.stack([cube(a, q) for q in ("bug", "correct")], 1) for a in ARMS}
        idx = np.random.default_rng(SEED).integers(len(tasks), size=(B, len(tasks)))
        res = {"own_minus_user": ADJ.run(cu, idx, "user"),
               "system_minus_user": ADJ.run({"user": cu["user"], "own": cu["system"]}, idx, "user"),
               "own_minus_system": ADJ.run(cu, idx, "system")}
        dr = {"own_minus_user": draws(cu["user"], cu["own"] - cu["user"], idx),
              "system_minus_user": draws(cu["user"], cu["system"] - cu["user"], idx),
              "own_minus_system": draws(cu["user"], cu["own"] - cu["system"], idx)}
        # draws reproduce run()'s CIs exactly
        for c in res:
            for k, v in dr[c].items():
                assert np.allclose(q95(v), res[c][k]["ci95"], atol=1e-9), (m, c, k, q95(v), res[c][k]["ci95"])
        # additivity: point estimates (every key) and per-draw (headline and sensitivities)
        add_est = max(abs(res["own_minus_user"][k]["est"] - res["system_minus_user"][k]["est"]
                          - res["own_minus_system"][k]["est"]) for k in KEYS)
        add_draw = max(float(np.abs(dr["own_minus_user"][k] - dr["system_minus_user"][k]
                                    - dr["own_minus_system"][k]).max()) for k in dr["own_minus_user"])
        assert add_est < 1e-9 and add_draw < 1e-9, (m, add_est, add_draw)
        shares = {}
        for k in dr["own_minus_user"]:
            den, num = dr["own_minus_user"][k], dr["system_minus_user"][k]
            e = res["system_minus_user"][k]["est"] / res["own_minus_user"][k]["est"]
            stable = bool(np.quantile(den, .025) > 0)
            r = num / den
            shares[k] = dict(est=float(e), ci95=q95(r) if stable else None, denom_ci95=q95(den),
                             share_denom_draws_le_0=float((den <= 0).mean()), stable=stable)
        mm = dict(csv_sha256=h, contrasts=res, additivity_max_abs_est=add_est, additivity_max_abs_draw=add_draw,
                  share_system_minus_user=shares,
                  regroup_max_abs_contrast_change={v: {c: x[c] for c in res} for v, x in
                                                   A["models"][m]["run"]["regroup_check"]["max_abs_contrast_change"].items()})
        out["models"][m] = mm
        L += ["", f"===== {m}: csv {h[:8]}, 81 tasks x 2 qualities x 3 wordings; x = user-arm LD for all three",
              f"additivity own-user = system-user + own-system: max |residual| est {add_est:.1e}, per draw {add_draw:.1e} "
              "(exact to float: same x, same splits, same draws; g is linear in y)",
              f"  {'key':32s} {'own - user':>24s} {'system - user':>24s} {'own - system':>24s}   share sys-user [95%]"]
        f = lambda v: f"{v['est']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
        for k in KEYS:
            s = shares.get(k)
            st = "" if s is None else (f"{s['est']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]" if s["stable"]
                                       else f"{s['est']:.2f} (unstable: own-user draws <= 0 {s['share_denom_draws_le_0']:.3f})")
            L.append(f"  {k:32s} {f(res['own_minus_user'][k]):>24s} {f(res['system_minus_user'][k]):>24s} "
                     f"{f(res['own_minus_system'][k]):>24s}   {st}")
        L.append("  share_draws_le_0 (headline): " + json.dumps({c: res[c]["common_mean_over_splits_twoway"]
                                                                 ["share_draws_le_0"] for c in res}))
        L.append("  min_max over the 6 splits (common): " + json.dumps(
            {c: np.round(res[c]["common_mean_over_splits"]["min_max"], 3).tolist() for c in res}))
        L.append("  regroup check, max |contrast change| per cell (1 task, HumanEval/142): " + json.dumps(
            {v: {c: round(x, 3) for c, x in d.items()} for v, d in mm["regroup_max_abs_contrast_change"].items()}))
    txt = "\n".join(L) + "\n"
    for fn, s in (("qr_g4_e4c_role_split.json", json.dumps(out, indent=1)), ("qr_g4_e4c_role_split.txt", txt)):
        pth = os.path.join(R, fn)
        with open(pth + ".tmp", "w") as fh:
            fh.write(s)
        os.replace(pth + ".tmp", pth)
    print(txt)


if __name__ == "__main__":
    main()
