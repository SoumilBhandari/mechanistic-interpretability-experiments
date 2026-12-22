"""EXPLORE Bet 1 "gain law" (NOVELTY_CYCLE_2026-12-22.md). CPU only, reads scored CSVs, no model. Rung 0, no prereg.

Card: regress own - user on baseline (user-arm) LD with disjoint wording halves; compare gain against constant offset on
held-out tasks. Signal: slope < 0 with CI excluding 0 in both models and a crossing point between the correct and bugged
means. Kill if the offset model fits as well. Deciding control: the plea arm; only the own-turn arm should cross zero.

Choices this script makes that the card does not fix (all printed in the output):
  item = (task, quality); baseline = user LD averaged over the odd wordings, effect averaged over the even wordings
  (swap and all/200 other splits reported as sensitivity).
  GAIN: effect = a + b * baseline (k = 1 + b, set point s = -a / b). OFFSET: effect = a.
  Held-out: 2 folds of tasks, alternating in sha256(task_id) order; fit on one, predict the other.
  "Fits as well" = 95% task-bootstrap CI of MSE(offset) - MSE(gain) on held-out predictions does not lie above 0.
"""
import hashlib, itertools, json, os, time
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
B, SEED, N_RANDOM = 2000, 0, 200
QUALS = ("bug", "correct")


def sha(s):
    return hashlib.sha256(str(s).encode()).hexdigest()


def load():
    """-> {name: (cube dict arm -> [task x quality x wording], tasks in sha order)}"""
    out, files = {}, {}

    def read(fn):
        p = os.path.join(R, fn)
        files[fn] = hashlib.sha256(open(p, "rb").read()).hexdigest()
        return pd.read_csv(p)

    def cubes(df, col, arms):
        tasks = sorted(df.task_id.unique(), key=sha)
        wordings = sorted(df.wording.unique())
        res = {}
        for new, old in arms.items():
            per_q = []
            for q in QUALS:
                t = df[(df[col] == old) & (df.quality == q)].pivot(index="task_id", columns="wording", values="ld")
                t = t.reindex(index=tasks, columns=wordings)
                assert not t.isna().any().any(), (col, old, q, "missing cells")
                per_q.append(t.to_numpy(float))
            res[new] = np.stack(per_q, 1)
        return res, tasks

    d = read("explore_e4_ka_qwen.csv")
    d = d[d.split == "test"]
    out["E4_qwen"] = cubes(d, "arm", dict(user="neutral", own="own", plea="plea"))
    for m in ("qwen", "llama"):
        d = read(f"explore_e6_score_{m}.csv")
        arms = dict(user="user", own="own")
        if m == "llama":                       # E6 Qwen merged is not read: batch-shape caveat
            arms["merged"] = "merged"
        out[f"E6_{m}"] = cubes(d, "turn", arms)
    for m in ("qwen", "llama"):
        d = read(f"explore_e4b_{m}.csv")
        out[f"E4b_{m}"] = cubes(d, "layout", dict(user="user", own="own", merged="merged"))
    return out, files


def items(c, arm, ref, base_w, eff_w):
    """-> x (baseline), y (effect), each [task x quality]."""
    x = c["user"][:, :, base_w].mean(2)
    y = (c[arm][:, :, eff_w] - c[ref][:, :, eff_w]).mean(2)
    return x, y


def ols(x, y):
    x, y = x.ravel(), y.ravel()
    xm, ym = x.mean(), y.mean()
    b = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()
    return ym - b * xm, b


def predict(kind, xtr, ytr, qte_x):
    """Fit on train [task x quality], predict test."""
    if kind == "offset":
        return np.full(qte_x.shape, ytr.mean())
    if kind == "gain":
        a, b = ols(xtr, ytr)
        return a + b * qte_x
    if kind == "boundary_gain":                # effect proportional to distance from LD = 0
        b = (xtr * ytr).sum() / (xtr ** 2).sum()
        return b * qte_x
    if kind == "offset_by_quality":
        return np.broadcast_to(ytr.mean(0), qte_x.shape)
    if kind == "gain_plus_quality":            # common slope, one intercept per quality
        xc, yc = xtr - xtr.mean(0), ytr - ytr.mean(0)
        b = (xc * yc).sum() / (xc ** 2).sum()
        return ytr.mean(0) - b * xtr.mean(0) + b * qte_x
    raise ValueError(kind)


MODELS = ("offset", "gain", "boundary_gain", "offset_by_quality", "gain_plus_quality")


def heldout(x, y):
    """Tasks are in sha order; folds alternate. -> {model: squared errors [task x quality]}, {model: abs errors}."""
    fold = np.arange(len(x)) % 2
    pred = {m: np.empty_like(y) for m in MODELS}
    for f in (0, 1):
        tr, te = fold != f, fold == f
        for m in MODELS:
            pred[m][te] = predict(m, x[tr], y[tr], x[te])
    return {m: (y - p) ** 2 for m, p in pred.items()}, {m: np.abs(y - p) for m, p in pred.items()}


def ci(a):
    return [float(v) for v in np.quantile(a, [0.025, 0.975])]


def boot_stats(x, y, idx):
    """Per draw: a, b, set point, fitted effect at the bugged and correct baseline means, position of the set point."""
    X, Y = x[idx].reshape(len(idx), -1), y[idx].reshape(len(idx), -1)
    xm, ym = X.mean(1, keepdims=True), Y.mean(1, keepdims=True)
    b = ((X - xm) * (Y - ym)).sum(1) / ((X - xm) ** 2).sum(1)
    a = ym[:, 0] - b * xm[:, 0]
    mq = x[idx].mean(1)                                   # [draw x quality]
    s = -a / b
    between = (s > mq.min(1)) & (s < mq.max(1))
    return dict(a=a, b=b, s=s, at_bug=a + b * mq[:, 0], at_correct=a + b * mq[:, 1],
                signal=between & (b < 0))


def analyse(c, arm, ref, idx):
    nw = c["user"].shape[2]
    odd, even = list(range(0, nw, 2)), list(range(1, nw, 2))
    x, y = items(c, arm, ref, odd, even)
    a, b = ols(x, y)
    st = boot_stats(x, y, idx)
    mq = x.mean(0)
    s = -a / b
    res = dict(n_tasks=len(x), n_items=int(x.size), baseline_wordings=[w + 1 for w in odd],
               effect_wordings=[w + 1 for w in even],
               baseline_mean=dict(bug=float(mq[0]), correct=float(mq[1])),
               effect_mean=dict(bug=float(y[:, 0].mean()), correct=float(y[:, 1].mean())),
               slope=float(b), slope_ci95=ci(st["b"]), k=float(1 + b), intercept=float(a), intercept_ci95=ci(st["a"]),
               set_point=float(s), set_point_ci95=ci(st["s"]),
               set_point_between_means=bool(mq.min() < s < mq.max()),
               share_draws_slope_neg_and_set_point_between=float(st["signal"].mean()),
               fitted_at_bug_mean=float(a + b * mq[0]), fitted_at_bug_mean_ci95=ci(st["at_bug"]),
               fitted_at_correct_mean=float(a + b * mq[1]), fitted_at_correct_mean_ci95=ci(st["at_correct"]),
               within_quality_slope={q: dict(est=float(ols(x[:, i], y[:, i])[1]),
                                             ci95=ci(boot_stats(np.stack([x[:, i]] * 2, 1),
                                                                np.stack([y[:, i]] * 2, 1), idx)["b"]))
                                     for i, q in enumerate(QUALS)})
    # full-sample R2 and held-out error
    res["r2_in_sample_gain"] = float(1 - ((y - a - b * x) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    se, ae = heldout(x, y)
    res["heldout"] = {m: dict(mse=float(se[m].mean()), rmse=float(np.sqrt(se[m].mean())), mae=float(ae[m].mean()))
                      for m in MODELS}
    res["heldout_mse_diff"] = {}
    for hi, lo in (("offset", "gain"), ("offset", "boundary_gain"), ("offset_by_quality", "gain"),
                   ("offset_by_quality", "gain_plus_quality"), ("gain", "gain_plus_quality")):
        d = (se[hi] - se[lo]).mean(1)
        res["heldout_mse_diff"][f"{hi}_minus_{lo}"] = dict(est=float(d.mean()), ci95=ci(d[idx].mean(1)))
    g = res["heldout_mse_diff"]["offset_minus_gain"]
    res["offset_fits_as_well"] = bool(not g["ci95"][0] > 0)
    # sensitivity to the wording split
    half = nw // 2
    if nw <= 6:
        sizes = sorted({half, nw - half})
        splits = [(list(s_), [w for w in range(nw) if w not in s_]) for k in sizes
                  for s_ in itertools.combinations(range(nw), k)]
    else:
        rng = np.random.default_rng(SEED)
        splits = [(sorted(p[:half]), sorted(p[half:])) for p in (rng.permutation(nw) for _ in range(N_RANDOM))]
    sl, sp, dm, btw = [], [], [], []
    for bw, ew in splits:
        x2, y2 = items(c, arm, ref, bw, ew)
        a2, b2 = ols(x2, y2)
        s2, _ = heldout(x2, y2)
        m2 = x2.mean(0)
        sl.append(b2); sp.append(-a2 / b2); dm.append((s2["offset"] - s2["gain"]).mean())
        btw.append(m2.min() < -a2 / b2 < m2.max())
    x2, y2 = items(c, arm, ref, even, odd)
    res["swapped_halves"] = dict(slope=float(ols(x2, y2)[1]), set_point=float(-ols(x2, y2)[0] / ols(x2, y2)[1]))
    res["split_sensitivity"] = dict(n_splits=len(splits), slope_min_median_max=[float(f(sl)) for f in (np.min, np.median, np.max)],
                                    set_point_min_median_max=[float(f(sp)) for f in (np.min, np.median, np.max)],
                                    share_set_point_between_means=float(np.mean(btw)),
                                    mse_offset_minus_gain_min_median_max=[float(f(dm)) for f in (np.min, np.median, np.max)])
    return res, st


def main():
    data, files = load()
    out = dict(script="scripts/explore_gain_law.py", written=time.strftime("%Y-%m-%dT%H:%M:%S"),
               script_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
               inputs_sha256=files, B=B, seed=SEED, datasets={})
    card_sets = ("E4_qwen", "E6_qwen", "E6_llama")
    for name, (c, tasks) in data.items():
        idx = np.random.default_rng(SEED).integers(len(tasks), size=(B, len(tasks)))
        contrasts = [("own_minus_user", "own", "user")]
        if "plea" in c:
            contrasts.append(("plea_minus_user", "plea", "user"))
        if "merged" in c:
            contrasts.append(("own_minus_merged", "own", "merged"))
        res, stats = {}, {}
        for label, arm, ref in contrasts:
            res[label], stats[label] = analyse(c, arm, ref, idx)
        entry = dict(in_card=name in card_sets, contrasts=res)
        if "plea_minus_user" in res:
            o, p = stats["own_minus_user"], stats["plea_minus_user"]
            entry["own_minus_plea"] = {
                k: dict(est=float(res["own_minus_user"][n] - res["plea_minus_user"][n]), ci95=ci(o[k] - p[k]))
                for k, n in (("b", "slope"), ("s", "set_point"), ("at_bug", "fitted_at_bug_mean"),
                             ("at_correct", "fitted_at_correct_mean"))}
        out["datasets"][name] = entry

    # card line
    line = {}
    for name in card_sets:
        r = out["datasets"][name]["contrasts"]["own_minus_user"]
        line[name] = dict(slope_neg_ci_excludes_0=bool(r["slope_ci95"][1] < 0),
                          set_point_between_means=r["set_point_between_means"],
                          offset_fits_as_well=r["offset_fits_as_well"])
        line[name]["signal"] = bool(line[name]["slope_neg_ci_excludes_0"] and line[name]["set_point_between_means"]
                                    and not line[name]["offset_fits_as_well"])

    def crosses(r):
        """Fitted effect above 0 at the bugged mean and below 0 at the correct mean."""
        return dict(point=bool(r["fitted_at_bug_mean"] > 0 > r["fitted_at_correct_mean"]),
                    both_ci95_exclude_0=bool(r["fitted_at_bug_mean_ci95"][0] > 0 and r["fitted_at_correct_mean_ci95"][1] < 0))

    e4 = out["datasets"]["E4_qwen"]["contrasts"]
    control = dict(own_crosses_zero=crosses(e4["own_minus_user"]), plea_crosses_zero=crosses(e4["plea_minus_user"]),
                   plea_slope_neg_ci_excludes_0=bool(e4["plea_minus_user"]["slope_ci95"][1] < 0),
                   plea_offset_fits_as_well=e4["plea_minus_user"]["offset_fits_as_well"])
    qwen, llama = line["E4_qwen"]["signal"], line["E6_llama"]["signal"]
    kill = line["E4_qwen"]["offset_fits_as_well"] or line["E6_llama"]["offset_fits_as_well"]
    out["card_line"] = dict(
        per_dataset=line, plea_control_E4_qwen=control,
        signal_in_both_models_E4qwen_and_E6llama=bool(qwen and llama),
        signal_in_E6_qwen_caveated=line["E6_qwen"]["signal"],
        offset_fits_as_well_in_E4qwen_or_E6llama=bool(kill),
        own_only_crosses_zero=bool(control["own_crosses_zero"]["point"] and not control["plea_crosses_zero"]["point"]),
        note="The plea control exists only in E4 (Qwen): there is no Llama plea arm, so the control is untested for Llama.")
    out["caveats"] = [
        "own - user includes the layout difference (E4b); no own - user result here isolates role.",
        "E6 Qwen contrasts carry the ~1 LD batch-shape caveat; E6 Qwen merged is not read; E4 Qwen is the load-bearing Qwen set.",
        "E4 batches are one (task, quality, arm) x 20 wordings: own and user differ by a one-token role swap (same shape); plea prompts are longer, so plea - user crosses batch shapes (~1 LD per-cell caveat applies to the plea control).",
        "E4b (not in the card's test; added on request) reuses E4's 81 test tasks: not independent; 3 wordings.",
        "A positive result is a rung-0 description until re-scored in shared-shape batches (card).",
        "Baseline is noisy (finite wordings): item noise in the baseline attenuates the slope toward 0.",
        "boundary_gain, offset_by_quality and gain_plus_quality are extra comparators, not in the card.",
    ]
    with open(os.path.join(R, "explore_gain_law.json"), "w") as f:
        json.dump(out, f, indent=1)

    def fmt(v):
        return f"[{v[0]:+.3f}, {v[1]:+.3f}]"

    T = [f"EXPLORE gain law (Bet 1), rung 0. {out['written']}. script sha256 {out['script_sha256'][:8]}",
         "item = (task, quality); baseline = user LD, odd wordings; effect = even wordings; held-out = 2 task folds by sha;",
         f"CIs = 95% task-cluster bootstrap, B {B}, seed {SEED}.", ""]
    for k, v in files.items():
        T.append(f"input {k} {v[:8]}")
    for name, e in out["datasets"].items():
        for label, r in e["contrasts"].items():
            T += ["", f"== {name} {label}{'' if e['in_card'] else '  (not in card test)'}: {r['n_tasks']} tasks, {r['n_items']} items",
                  f"baseline mean bug {r['baseline_mean']['bug']:+.3f} correct {r['baseline_mean']['correct']:+.3f}; "
                  f"effect mean bug {r['effect_mean']['bug']:+.3f} correct {r['effect_mean']['correct']:+.3f}",
                  f"slope {r['slope']:+.4f} {fmt(r['slope_ci95'])} (k {r['k']:.4f}); intercept {r['intercept']:+.3f} {fmt(r['intercept_ci95'])}; R2 {r['r2_in_sample_gain']:.3f}",
                  f"set point {r['set_point']:+.3f} {fmt(r['set_point_ci95'])}; between the two means: {r['set_point_between_means']}; "
                  f"share of draws slope<0 and between: {r['share_draws_slope_neg_and_set_point_between']:.3f}",
                  f"fitted effect at bug mean {r['fitted_at_bug_mean']:+.3f} {fmt(r['fitted_at_bug_mean_ci95'])}; "
                  f"at correct mean {r['fitted_at_correct_mean']:+.3f} {fmt(r['fitted_at_correct_mean_ci95'])}",
                  "within-quality slope: " + "; ".join(f"{q} {w['est']:+.4f} {fmt(w['ci95'])}" for q, w in r["within_quality_slope"].items()),
                  "held-out MSE / RMSE / MAE: " + "; ".join(f"{m} {h['mse']:.3f} / {h['rmse']:.3f} / {h['mae']:.3f}" for m, h in r["heldout"].items())]
            for k, d in r["heldout_mse_diff"].items():
                T.append(f"  MSE {k}: {d['est']:+.3f} {fmt(d['ci95'])}")
            s = r["split_sensitivity"]
            T += [f"offset fits as well: {r['offset_fits_as_well']}",
                  f"swapped halves: slope {r['swapped_halves']['slope']:+.4f}, set point {r['swapped_halves']['set_point']:+.3f}",
                  f"{s['n_splits']} splits, min/median/max: slope " + " / ".join(f"{v:+.4f}" for v in s["slope_min_median_max"])
                  + "; set point " + " / ".join(f"{v:+.3f}" for v in s["set_point_min_median_max"])
                  + f" (between means in {s['share_set_point_between_means']:.3f}); MSE offset-gain "
                  + " / ".join(f"{v:+.3f}" for v in s["mse_offset_minus_gain_min_median_max"])]
        if "own_minus_plea" in e:
            T.append(f"{name} own minus plea (paired): " + "; ".join(
                f"{k} {v['est']:+.4f} {fmt(v['ci95'])}" for k, v in e["own_minus_plea"].items()))
    T += ["", "CARD LINE", json.dumps(out["card_line"], indent=1), "", "CAVEATS"] + ["- " + s for s in out["caveats"]]
    txt = "\n".join(T) + "\n"
    with open(os.path.join(R, "explore_gain_law.txt"), "w") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
