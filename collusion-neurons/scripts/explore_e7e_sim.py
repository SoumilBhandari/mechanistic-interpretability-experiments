"""Coverage of E7e's ratio CI (src/explore_e7e.ratio_ci: linearisation + scripts/tci_fixed.py). CPU only; no model.

  nice -n 15 .venv/bin/python -B scripts/explore_e7e_sim.py          pre-run: 3-wording pilot
  nice -n 15 .venv/bin/python -B scripts/explore_e7e_sim.py --own    post-run: E7e's own CSV, its own W and components

Worlds are built from the committed 3-wording CSVs of E7 (forward), E7c and E7d (reverse): for every site x direction
and every numerator (each arm, and each real - control), the joint (num, den) moment variance components of the crossed
task x wording design (2 x 2, clipped to positive semi-definite). T = 81, W in {12, 17}, truth R = mean num / mean den.
  normal  Gaussian task, wording and residual effects
  semi    task effects and residual rows resampled from the observed ones (rescaled to the moment variance), Gaussian
          wording effects
The 3-wording estimate of the wording variance is very imprecise, so its covariance is also multiplied by 0, 4 and 16.
Outputs: results/explore_e7e_ratio_ci_sim.{json,txt}, with --own ..._sim_own.{json,txt} (atomic).
"""
import json, os, sys, time

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import pandas as pd
import explore_e7e as S

T, NSIM, CHUNK = 81, 20000, 2000
W_SET = (12, 17)
MULT = (1.0, 0.0, 4.0, 16.0)                       # multiplier of the wording covariance (normal generator)


def cubes(path, kinds_of):
    d = pd.read_csv(os.path.join(ROOT, path), dtype={"task_id": str})
    return {name: d[m].groupby(["task_id", "wording"]).ld.mean().unstack().to_numpy() for name, m in kinds_of(d).items()}


def pilots():
    """-> {cell name: (num [81 x 3], den [81 x 3])}."""
    out = {}
    for site, layer in S.PAIRS:
        for path, direction, sel in (
                ("results/explore_e7_patch_qwen.csv", "forward", lambda d, k: (d.site == site) & (d.kind == k)),
                ("results/explore_e7c_qwen.csv", "reverse", lambda d, k: (d.site == f"rev_{site}") & (d.kind == k)),
                ("results/explore_e7d_qwen.csv", "reverse_e7d",
                 lambda d, k: (d.site == f"rev_{site}") & (d.kind == k) & (d.batch == "A"))):
            d = pd.read_csv(os.path.join(ROOT, path), dtype={"task_id": str})
            d = d[d.layer == layer]
            c = lambda m: d[m].groupby(["task_id", "wording"]).ld.mean().unstack().to_numpy()
            if direction == "forward":
                base = d.drop_duplicates(["task_id", "wording"]).set_index(["task_id", "wording"])
                user, own = (base[v].unstack().to_numpy() for v in ("ld_user", "ld_own"))
                num = {k: c(sel(d, k)) - user for k in ("real", "shuf", "rand")}
            else:
                extra = (d.batch == "A") if "batch" in d else True
                user, own = (c((d.site == s) & (d.kind == "base") & extra) for s in ("user", "own"))
                kinds = ("real", "rand") if direction == "reverse" else ("real", "shuf", "shufdiff")
                num = {k: own - c(sel(d, k)) for k in kinds}
            den = own - user
            assert den.shape == (81, 3) and not np.isnan(den).any()
            for k in list(num):
                assert num[k].shape == (81, 3) and not np.isnan(num[k]).any()
                if direction != "reverse_e7d" or k != "real":
                    out[f"{site}@{layer}|{direction}|{k}"] = (num[k], den)
                if k != "real":
                    out[f"{site}@{layer}|{direction}|real-{k}"] = (num["real"] - num[k], den)
    return out


def pilots_own(path="results/explore_e7e_qwen.csv"):
    """-> ({cell name: (num [81 x W], den [81 x W])}, W) from E7e's own rows."""
    all_ = pd.read_csv(os.path.join(ROOT, path), dtype={"task_id": str})
    out, W = {}, all_.wording.nunique()
    for site, layer in S.PAIRS:
        d = all_[all_.layer == layer]
        c = lambda s, kind: d[(d.site == s) & (d.kind == kind)].groupby(["task_id", "wording"]).ld.mean().unstack().to_numpy()
        user, own = c("user", "base"), c("own", "base")
        for direction, (prefix, _, kinds) in S.DIRECTIONS.items():
            base, sign = (user, 1.0) if direction == "forward" else (own, -1.0)
            num = {k: sign * (c(f"{prefix}_{site}", k) - base) for k in kinds}
            for k in kinds:
                assert num[k].shape == (T, W) and not np.isnan(num[k]).any()
                out[f"{site}@{layer}|{direction}|{k}"] = (num[k], own - user)
                if k != "real":
                    out[f"{site}@{layer}|{direction}|real-{k}"] = (num["real"] - num[k], own - user)
    return out, W


def psd(m):
    v, q = np.linalg.eigh(m)
    return (q * np.clip(v, 0, None)) @ q.T


def components(num, den):
    """2 x 2 (num, den) covariance components: task, wording, residual; and the observed effects."""
    Y = np.stack([num, den])                                       # [2, T, W]
    t_, w_ = Y.shape[1:]
    g = Y.mean((1, 2), keepdims=True)
    a = Y.mean(2, keepdims=True) - g
    b = Y.mean(1, keepdims=True) - g
    e = Y - g - a - b
    cross = lambda x: np.einsum("itw,jtw->ij", x, x)
    ms_t = w_ * cross(a) / (t_ - 1)
    ms_w = t_ * cross(b) / (w_ - 1)
    ms_e = cross(e) / ((t_ - 1) * (w_ - 1))
    return dict(mean=g[:, 0, 0], task=psd((ms_t - ms_e) / w_), wording=psd((ms_w - ms_e) / t_), resid=psd(ms_e),
                a=a[:, :, 0].T, e=e.reshape(2, -1).T)


def root(m):
    v, q = np.linalg.eigh(m)
    return q * np.sqrt(np.clip(v, 0, None))


def draw(c, W, n, rng, gen, mult):
    """-> num, den [n, T, W]."""
    y = c["mean"] + (rng.standard_normal((n, 1, W, 2)) @ (root(c["wording"] * mult).T))
    if gen == "normal":
        y = y + rng.standard_normal((n, T, 1, 2)) @ root(c["task"]).T
        y = y + rng.standard_normal((n, T, W, 2)) @ root(c["resid"]).T
    else:
        a = c["a"]                                                  # observed task means, centred [81, 2]
        a = a @ np.linalg.pinv(root(np.cov(a.T, bias=True))).T @ root(c["task"]).T
        e = c["e"]
        e = e @ np.linalg.pinv(root(np.cov(e.T, bias=True))).T @ root(c["resid"]).T
        y = y + a[rng.integers(len(a), size=(n, T))][:, :, None, :]
        y = y + e[rng.integers(len(e), size=(n, T, W))]
    return y[..., 0], y[..., 1]


def coverage(c, W, gen, mult, nsim=NSIM, seed=0):
    rng = np.random.default_rng(seed)
    truth = c["mean"][0] / c["mean"][1]
    hit = below = above = done = 0
    while done < nsim:
        n = min(CHUNK, nsim - done)
        _, lo, hi, *_ = S.ratio_ci(*draw(c, W, n, rng, gen, mult))
        hit += int(((lo <= truth) & (truth <= hi)).sum())
        below += int((hi < truth).sum())
        above += int((lo > truth).sum())
        done += n
    return dict(coverage=hit / nsim, miss_high=above / nsim, miss_low=below / nsim)


def atomic(path, text):
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def main(argv=None):
    own = "--own" in (sys.argv[1:] if argv is None else argv)
    t0 = time.time()
    worlds = [("normal", m) for m in MULT] + [("semi", 1.0)]
    res = {}
    if own:
        data, w_own = pilots_own()
        w_set, worlds = (w_own,), [("normal", 1.0), ("semi", 1.0)]
    else:
        data, w_set = pilots(), W_SET
    for i, (name, (num, den)) in enumerate(sorted(data.items())):
        c = components(num, den)
        R = c["mean"][0] / c["mean"][1]
        r = dict(truth=float(R), pilot_var={k: c[k].tolist() for k in ("task", "wording", "resid")}, cov={})
        for W in w_set:
            for gen, m in worlds:
                r["cov"][f"W{W}|{gen}|x{m:g}"] = coverage(c, W, gen, m, seed=1000 * i + W)
        res[name] = r
        print(name, {k: round(v["coverage"], 3) for k, v in r["cov"].items()
                     if k.startswith(f"W{max(w_set)}|")}, flush=True)
    lines = ["Coverage of E7e's ratio CI (linearisation + tci_fixed), nominal 0.95; " +
             f"T = {T}, {NSIM} sims per entry, MC SE about 0.0015. {time.strftime('%Y-%m-%dT%H:%M:%S')}",
             ("Components: E7e's own CSV" if own else "Pilot: the 3-wording CSVs of E7 / E7c / E7d") +
             ". Columns: generator and multiplier of the wording covariance.",
             ""]
    keys = [f"{g}|x{m:g}" for g, m in worlds]
    for W in w_set:
        lines.append(f"== W = {W} ==")
        lines.append(f"{'cell':36s}" + "".join(f"{k:>13s}" for k in keys))
        for name, r in sorted(res.items()):
            lines.append(f"{name:36s}" + "".join(f"{r['cov'][f'W{W}|{k}']['coverage']:13.3f}" for k in keys))
        allv = [r["cov"][f"W{W}|{k}"]["coverage"] for r in res.values() for k in keys]
        lines.append(f"min {min(allv):.4f}  median {np.median(allv):.4f}  max {max(allv):.4f}  "
                     f"entries below 0.94: {sum(v < 0.94 for v in allv)}/{len(allv)}")
        lines.append("")
    meta = dict(T=T, nsim=NSIM, seconds=round(time.time() - t0, 1))
    stem = "explore_e7e_ratio_ci_sim" + ("_own" if own else "")
    atomic(os.path.join(ROOT, "results", stem + ".json"),
           json.dumps(dict(meta=meta, cells=res), indent=1) + "\n")
    atomic(os.path.join(ROOT, "results", stem + ".txt"), "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
