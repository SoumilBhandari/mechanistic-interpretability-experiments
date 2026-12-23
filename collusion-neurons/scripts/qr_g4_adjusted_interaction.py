"""QR G4 (Paper D r3 area-chair recomputation): bug x arm interaction of own - user, adjusted for user-arm baseline LD.
CPU only, reads scored CSVs, no model. Rung 0.

Item = (task, quality). x = mean user-arm LD over the baseline wordings; y = mean (own - user) LD over the effect wordings.
common : y = a + g*bug + b*x                       -> g (common slope; the primary)
slopes : y = a + g*bug + b*xc + d*bug*xc, xc = x - midpoint of the two quality means -> g = adjusted gap at that midpoint
quad   : common + x^2.   iv : common, x instrumented by the user-arm mean over a third disjoint wording set
Headline: common slope, mean over disjoint splits, two-way CI (common_mean_over_splits_twoway).
raw    : mean y(bug) - mean y(correct), no adjustment
Splits: odd/even (baseline odd, effect even), swapped, mean over all splits (all of size floor/ceil(n/2) if n <= 6,
else 200 random halves), and same (all wordings in both x and y: NOT disjoint, shows the regression-to-the-mean bias).
CI: 95% task-cluster bootstrap (B 2000, seed 0); two-way = tasks and, within each split half, wordings resampled.
"""
import hashlib, itertools, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import explore_gain_law as G

B, SEED = 2000, 0
R = G.R


def fit(x, y, kind="common", z=None):
    """x, y, z: [..., task, quality(bug, correct)] -> g (bug coefficient), b (slope); vectorised over leading axes."""
    q = np.broadcast_to(np.array([1.0, 0.0]), x.shape)
    f = lambda a: a.reshape(a.shape[:-2] + (-1,))
    one = np.ones_like(x)
    if kind == "raw":
        return y[..., 0].mean(-1) - y[..., 1].mean(-1), np.zeros(x.shape[:-2])
    if kind == "common":
        cols = [one, q, x]
    elif kind == "iv":
        cols = [one, q, x]
    else:
        mid = x.mean(-2).mean(-1)[..., None, None]
        c = x - mid
        cols = [one, q, c, q * c] if kind == "slopes" else [one, q, c, c ** 2]
    X = np.stack([f(c) for c in cols], -1)
    Z = X if kind != "iv" else np.stack([f(c) for c in (one, q, z)], -1)
    Zt = np.swapaxes(Z, -1, -2)
    beta = np.linalg.solve(Zt @ X, Zt @ f(y)[..., None])[..., 0]
    return beta[..., 1], beta[..., 2]


def ci(a):
    return [float(v) for v in np.quantile(a, [0.025, 0.975])]


def splits_of(nw):
    if nw <= 6:
        s = sorted({nw // 2, nw - nw // 2})
        return [(list(c), [w for w in range(nw) if w not in c]) for k in s for c in itertools.combinations(range(nw), k)]
    rng = np.random.default_rng(SEED)
    return [(sorted(p[:nw // 2]), sorted(p[nw // 2:])) for p in (rng.permutation(nw) for _ in range(200))]


def run(c, idx, ref="user"):
    u, d = c["user"], c["own"] - c[ref]                       # [task, quality, wording]
    nw = u.shape[2]
    odd, even, al = list(range(0, nw, 2)), list(range(1, nw, 2)), list(range(nw))
    xy = lambda bw, ew: (u[:, :, bw].mean(2), d[:, :, ew].mean(2))
    out = {}

    def rec(name, bw, ew, kind, z=None):
        x, y = xy(bw, ew)
        zz = None if z is None else u[:, :, z].mean(2)
        g, b = fit(x, y, kind, zz)
        gb, bb = fit(x[idx], y[idx], kind, None if z is None else zz[idx])
        out[name] = dict(est=float(g), ci95=ci(gb), slope=float(b), slope_ci95=ci(bb))
    rec("raw_all", al, al, "raw")
    for k in ("raw", "common", "slopes", "quad"):
        rec(k + "_oddeven", odd, even, k)
    for k in ("common", "slopes"):
        rec(k + "_swapped", even, odd, k)
        rec(k + "_same_wordings", al, al, k)
    # all splits: average the estimate over splits inside each bootstrap draw
    for k in ("common", "slopes"):
        S = splits_of(nw)
        est = [fit(*xy(*s), k)[0] for s in S]
        bt = np.mean([fit(xy(*s)[0][idx], xy(*s)[1][idx], k)[0] for s in S], 0)
        out[k + "_mean_over_splits"] = dict(est=float(np.mean(est)), ci95=ci(bt), n_splits=len(S),
                                           min_max=[float(min(est)), float(max(est))])
    # errors-in-variables: three disjoint sets, averaged over cyclic assignments (n = 3, 4: single-wording x and z)
    if nw == 20:
        T = [(al[i::3], al[(i + 1) % 3::3], al[(i + 2) % 3::3]) for i in range(3)]
        T += [(z, x, e) for x, z, e in T]
    else:
        T = [(x, z, [w for w in al if w not in (x, z)]) for x, z in itertools.permutations(al, 2)]
        T = [([x], [z], e) for x, z, e in T]
    f = lambda t, i: fit(u[:, :, t[0]].mean(2)[i], d[:, :, t[2]].mean(2)[i], "iv", u[:, :, t[1]].mean(2)[i])[0]
    full = np.arange(len(u))
    out["iv_mean_over_splits"] = dict(est=float(np.mean([f(t, full) for t in T])),
                                      ci95=ci(np.mean([f(t, idx) for t in T], 0)), n_splits=len(T))
    # two-way bootstrap of the primary
    rng = np.random.default_rng(SEED + 1)
    g = np.empty(B)
    for i in range(B):
        x, y = xy(rng.choice(odd, len(odd)), rng.choice(even, len(even)))
        g[i] = fit(x[idx[i]], y[idx[i]])[0]
    out["common_oddeven_twoway"] = dict(est=out["common_oddeven"]["est"], ci95=ci(g))
    # headline: common slope averaged over the disjoint splits, two-way CI (wordings resampled inside each split half)
    S = splits_of(nw)[:20]                                    # 20 of the 200 splits for E4 (cost); all 6 elsewhere
    for k in ("common", "quad"):
        gs = np.zeros(B)
        for bw, ew in S:
            for i in range(B):
                x, y = xy(rng.choice(bw, len(bw)), rng.choice(ew, len(ew)))
                gs[i] += fit(x[idx[i]], y[idx[i]], k)[0] / len(S)
        e = [float(fit(*xy(*s), k)[0]) for s in S]
        out[k + "_mean_over_splits_twoway"] = dict(est=float(np.mean(e)), ci95=ci(gs), n_splits=len(S),
                                                   share_draws_le_0=float((gs <= 0).mean()))
    # common slope on the common support only: items whose baseline lies between correct p5 and bug p95 (per split)
    def supp(i):
        v = []
        for bw, ew in S:
            x, y = xy(bw, ew)
            lo, hi = np.quantile(x[:, 1], .05), np.quantile(x[:, 0], .95)
            x, y = x[i], y[i]
            k = (x >= lo) & (x <= hi)
            q = np.broadcast_to(np.array([1.0, 0.0]), x.shape)
            v.append(np.linalg.lstsq(np.stack([np.ones(k.sum()), q[k], x[k]], 1), y[k], rcond=None)[0][1])
        return float(np.mean(v))
    out["common_support_mean_over_splits"] = dict(est=supp(full), ci95=ci([supp(i) for i in idx]))
    # baseline overlap (user LD, all wordings)
    m = u.mean(2)
    lo, hi = np.quantile(m[:, 1], .05), np.quantile(m[:, 0], .95)
    out["overlap"] = dict(mean_bug=float(m[:, 0].mean()), mean_correct=float(m[:, 1].mean()),
                          share_bug_above_correct_p5=float((m[:, 0] > lo).mean()),
                          share_correct_below_bug_p95=float((m[:, 1] < hi).mean()))
    return out


def self_test():
    """Planted: y = 1 - 0.4*x (gap 0) and the same + 1.0*bug, noisy wordings."""
    rng = np.random.default_rng(3)
    for gap in (0.0, 1.0):
        gs = []
        for _ in range(200):
            t = rng.normal(0, 1.5, (120, 2)) + np.array([1.0, 4.5])
            u = t[..., None] + rng.normal(0, .3, (120, 2, 20))
            o = u.mean(2, keepdims=True) * 0 + t[..., None] + (1 - .4 * t + gap * np.array([1, 0]))[..., None] + rng.normal(0, .3, (120, 2, 20))
            gs.append(fit(u[:, :, ::2].mean(2), (o - u)[:, :, 1::2].mean(2))[0])
        assert abs(np.mean(gs) - gap) < 0.03, (gap, np.mean(gs))
    print("self-test ok: planted gaps 0 and 1 recovered")


def p_both(c, idx):
    """own - user (and plea - user) in P, both definitions; ci95 = task clusters, ci95_twoway = task x wording."""
    fns = dict(share_ld_gt_0=lambda a: (a > 0).astype(float), mean_sigmoid=lambda a: 1 / (1 + np.exp(-a)))
    out = {}
    nw = c["user"].shape[2]
    widx = np.random.default_rng(SEED + 2).integers(nw, size=(B, nw))
    for arm in [a for a in ("own", "plea") if a in c]:
        for nm, fn in fns.items():
            d = fn(c[arm]) - fn(c["user"])
            for k, x in dict(bug=d[:, 0], correct=d[:, 1], bug_minus_correct=d[:, 0] - d[:, 1]).items():
                r = dict(est=float(x.mean()), ci95=ci(x.mean(1)[idx].mean(1)),
                         ci95_twoway=ci([x[i][:, w].mean() for i, w in zip(idx, widx)]))
                if k != "bug_minus_correct":
                    r.update(user_level=float(fn(c["user"][:, G.QUALS.index(k)]).mean()))
                out[f"{arm}_{k}_{nm}"] = r
    return out


def main():
    self_test()
    data, files = G.load()
    out = dict(script="scripts/qr_g4_adjusted_interaction.py", written=time.strftime("%Y-%m-%dT%H:%M:%S"),
               script_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
               inputs_sha256=files, B=B, seed=SEED, own_minus_user={}, own_minus_merged={}, p_own_minus_user={})
    for name, (c, tasks) in data.items():
        idx = np.random.default_rng(SEED).integers(len(tasks), size=(B, len(tasks)))
        out["own_minus_user"][name] = run(c, idx)
        if "merged" in c:
            out["own_minus_merged"][name] = run(c, idx, "merged")
        out["p_own_minus_user"][name] = p_both(c, idx)
    L = [f"QR G4 adjusted interaction, rung 0. {out['written']}; script {out['script_sha256'][:8]}. {__doc__}"]
    for sec in ("own_minus_user", "own_minus_merged", "p_own_minus_user"):
        for name, r in out[sec].items():
            L.append(f"\n== {sec} {name}")
            for k, v in r.items():
                L.append(f"  {k:28s} " + (f"{v['est']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  " +
                         " ".join(f"{a} {np.round(v[a], 3)}" for a in v if a not in ("est", "ci95")) if "est" in v else str({a: round(b, 3) for a, b in v.items()})))
    txt = "\n".join(L) + "\n"
    for fn, s in (("qr_g4_adjusted_interaction.json", json.dumps(out, indent=1)), ("qr_g4_adjusted_interaction.txt", txt)):
        p = os.path.join(R, fn)
        with open(p + ".tmp", "w") as f:
            f.write(s)
        os.replace(p + ".tmp", p)
    print(txt)


if __name__ == "__main__":
    main()
