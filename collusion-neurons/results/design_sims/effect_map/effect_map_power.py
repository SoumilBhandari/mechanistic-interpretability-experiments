"""Power simulation for the effect-map bar (within-wording AUC drop, user arm minus own arm).
CPU only. Reads E4, E4b and E6 per-item LD scores; no model is run.
Population = each source's task x wording panel; a study draws n tasks and W wordings with replacement.
A true drop d is injected by a constant LD shift on the OWN-arm bugged scores (bisection on the panel)."""
import csv, hashlib, json
from pathlib import Path
from statistics import NormalDist
import numpy as np

R = Path(__file__).resolve().parents[3]
RNG = np.random.default_rng(20261222)
N01 = NormalDist()
SOURCES = {  # name: (file, arm column, user label, own label)
    "E4_qwen": ("explore_e4_ka_qwen.csv", "arm", "neutral", "own"),
    "E4b_qwen": ("explore_e4b_qwen.csv", "layout", "user", "own"),
    "E4b_llama": ("explore_e4b_llama.csv", "layout", "user", "own"),
    "E6_qwen": ("explore_e6_score_qwen.csv", "turn", "user", "own"),
    "E6_llama": ("explore_e6_score_llama.csv", "turn", "user", "own"),
}

def load(name):
    f, col, u, o = SOURCES[name]
    rows = list(csv.DictReader(open(R / "results" / f)))
    if "source" in rows[0]:
        assert {r["source"] for r in rows} == {"self"}
    rows = [r for r in rows if r[col] in (u, o)]
    both = {r["task_id"] for r in rows if r[col] == o}  # E4 "fit" tasks have no own arm
    rows = [r for r in rows if r["task_id"] in both]
    tasks = sorted(both); words = sorted({r["wording"] for r in rows}, key=int)
    ti = {t: i for i, t in enumerate(tasks)}; wi = {w: i for i, w in enumerate(words)}
    X = np.full((2, 2, len(words), len(tasks)), np.nan)  # arm(user,own), quality(correct,bug), w, task
    for r in rows:
        k = (int(r[col] == o), int(r["quality"] != "correct"), wi[r["wording"]], ti[r["task_id"]])
        assert np.isnan(X[k]); X[k] = float(r["ld"])
    assert not np.isnan(X).any()
    return X, tasks, words

def kern(c, b):  # [w, i, j] = 1[correct_i > bug_j] + .5 ties
    d = c[:, :, None] - b[:, None, :]
    return (d > 0) + 0.5 * (d == 0)

def pop(X, delta=0.0):
    return kern(X[0, 0], X[0, 1]), kern(X[1, 0], X[1, 1] + delta)

def popdrop(X, delta=0.0):
    U, O = pop(X, delta); return float(U.mean() - O.mean())

def shift_for(X, d):
    """Return (lo, hi, a): the drop jumps at LD ties, so blend the two sides of the jump (random tie-break) to hit d exactly."""
    lo, hi = -60.0, 60.0  # drop rises with delta
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if popdrop(X, m) < d else (lo, m)
    pl, ph = popdrop(X, lo), popdrop(X, hi)
    a = 0.0 if ph == pl else min(max((d - pl) / (ph - pl), 0.0), 1.0)
    return lo, hi, a

def study(D, I, J):
    """D = user kernel - own kernel [w,N,N]. Drop estimate and task-jackknife SE (wordings fixed), via draw counts."""
    n = len(I); N = D.shape[1]
    c = np.bincount(I, minlength=N).astype(float)
    M = (np.bincount(J, minlength=D.shape[0]) @ D.reshape(D.shape[0], -1)).reshape(N, N) / len(J)
    r = M @ c; k = c @ M; tot = float(c @ r)
    loo = (tot - r - k + np.diag(M)) / (n - 1) ** 2  # value with one draw of task i left out
    mean = float(c @ loo) / n
    se = np.sqrt((n - 1) / n * float(c @ (loo - mean) ** 2))
    return tot / n ** 2, se

def sim(X, d, n, W, reps):
    lo, hi, a = shift_for(X, d)
    U, Ol = pop(X, lo); _, Oh = pop(X, hi)
    D = U.astype(float) - ((1 - a) * Ol + a * Oh)
    nw, N = D.shape[:2]
    out = np.array([study(D, RNG.integers(N, size=n), RNG.integers(nw, size=W)) for _ in range(reps)])
    return out[:, 0], out[:, 1], float(D.mean()), lo

RULES = {  # name: f(est, se)
    "A: point>=.05": lambda e, s: e >= .05 - 1e-9,
    "B: point>=.05 & lo95>0": lambda e, s: (e >= .05 - 1e-9) & (e - 1.96 * s > 0),
    "C: point>=.03 & lo95>0": lambda e, s: (e >= .03 - 1e-9) & (e - 1.96 * s > 0),
    "D: lo95>0": lambda e, s: e - 1.96 * s > 0,
    "E: point>=.04 & lo95>0": lambda e, s: (e >= .04 - 1e-9) & (e - 1.96 * s > 0),
    "F: point>=.05 & lo95>.02": lambda e, s: (e >= .05 - 1e-9) & (e - 1.96 * s > .02),
}

def binom_tail(p, m=10, k=3):
    from math import comb
    return sum(comb(m, i) * p ** i * (1 - p) ** (m - i) for i in range(k, m + 1))

def copula_tail(ps, rho, reps=400000):
    z0 = RNG.standard_normal((reps, 1)); e = RNG.standard_normal((reps, len(ps)))
    z = np.sqrt(rho) * z0 + np.sqrt(1 - rho) * e
    thr = np.array([N01.inv_cdf(min(max(1 - p, 1e-12), 1 - 1e-12)) for p in ps])
    return float(((z > thr).sum(1) >= 3).mean())

def main():
    res = {"seed": 20261222, "inputs": {}, "observed": {}, "n81_W3": {}, "n_curve": {}}
    data = {}
    for k, v in SOURCES.items():
        res["inputs"][v[0]] = hashlib.sha256((R / "results" / v[0]).read_bytes()).hexdigest()[:8]
        data[k] = load(k)
    print("inputs", res["inputs"])

    print("\n== 1. Observed panels: within-wording AUC and drop (user - own)")
    for k, (X, t, w) in data.items():
        U, O = pop(X); per = U.mean((1, 2)) - O.mean((1, 2))
        D = U.astype(np.float32) - O.astype(np.float32)
        N = len(t); est, se = study(D, np.arange(N), np.arange(len(w)))
        o = dict(tasks=N, wordings=len(w), auc_user=float(U.mean()), auc_own=float(O.mean()), drop=float(est),
                 se_task_jk=float(se), sd_across_wordings=float(per.std(ddof=1)))
        res["observed"][k] = o
        print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in o.items()})

    print("\n== 2. n=81 tasks, W=3 wordings, 1 bug type: SE and P(declare) by true drop")
    for k, (X, t, w) in data.items():
        res["n81_W3"][k] = {}
        for d in (0.0, .03, .05, .10):
            e, s, true, delta = sim(X, d, 81, 3, 8000)

            r = dict(true_on_panel=true, own_bug_shift_LD=delta, se_total=float(e.std(ddof=1)),
                     se_jk_mean=float(s.mean()), mean_est=float(e.mean()),
                     ci95_coverage=float((np.abs(e - true) <= 1.96 * s).mean()),
                     p={nm: float(f(e, s).mean()) for nm, f in RULES.items()})
            res["n81_W3"][k][str(d)] = r
            print(f"{k} d={d:.2f} true={true:.4f} shift={delta:+.2f} SE={r['se_total']:.4f} SEjk={r['se_jk_mean']:.4f} cov={r['ci95_coverage']:.3f} "
                  + " ".join(f"[{nm[0]}]{p:.3f}" for nm, p in r["p"].items()))

    print("\n== 3. Cross-model correlation of the drop estimate (E4b: same tasks and wordings, qwen vs llama, n=81 W=3)")
    Xq, tq, _ = data["E4b_qwen"]; Xl, tl, _ = data["E4b_llama"]; assert tq == tl
    Dq = np.subtract(*[a.astype(np.float32) for a in pop(Xq)]); Dl = np.subtract(*[a.astype(np.float32) for a in pop(Xl)])
    pairs = []
    for _ in range(8000):
        I = RNG.integers(len(tq), size=81); J = RNG.integers(Dq.shape[0], size=3)
        pairs.append((study(Dq, I, J)[0], study(Dl, I, J)[0]))
    rho = float(np.corrcoef(np.array(pairs).T)[0, 1]); res["rho_shared_items"] = rho
    print("rho =", round(rho, 3))

    print("\n== 4. 'declare in >=3 of 10 models', global null (all true drops 0)")
    res["map_null"] = {}
    srcs = list(data)
    for nm in RULES:
        ps = {k: res["n81_W3"][k]["0.0"]["p"][nm] for k in srcs}
        mix = [ps[srcs[i % len(srcs)]] for i in range(10)]
        row = dict(per_model_fpr=ps)
        for lab, r in (("indep", 0.0), ("rho_obs", max(rho, 0)), ("rho_0.5", 0.5)):
            row[lab] = dict(mixed=copula_tail(mix, r), worst=copula_tail([max(ps.values())] * 10, r))
        for K in (3, 5):
            row[f"any_of_{K}_bugtypes_indep_mixed"] = 1 - (1 - row["indep"]["mixed"]) ** K
        res["map_null"][nm] = row
        print(nm, "per-model", {k: round(v, 4) for k, v in ps.items()})
        print("    3of10 mixed/worst:", {l: (round(row[l]['mixed'], 4), round(row[l]['worst'], 4)) for l in ("indep", "rho_obs", "rho_0.5")},
              "any of 3/5 bug types:", round(row["any_of_3_bugtypes_indep_mixed"], 4), round(row["any_of_5_bugtypes_indep_mixed"], 4))

    print("\n== 5. P(map declares >=3 of 10) when k models have a true drop d and the rest 0 (n=81, W=3, mixed sources, rho_obs)")
    res["map_power"] = {}
    for nm in RULES:
        for d in ("0.03", "0.05", "0.1"):
            for k_true in (3, 5, 10):
                ps = [res["n81_W3"][srcs[i % len(srcs)]][d if i < k_true else "0.0"]["p"][nm] for i in range(10)]
                v = copula_tail(ps, max(rho, 0)); res["map_power"][f"{nm}|d={d}|k={k_true}"] = v
        print(nm, {f"d={d},k={k}": round(res["map_power"][f"{nm}|d={d}|k={k}"], 3) for d in ("0.03", "0.05", "0.1") for k in (3, 5, 10)})

    print("\n== 6. Item count: power at true 0.05 (and FPR at true 0) by n tasks and W wordings")
    for W in (3, 10):
        for k, (X, t, w) in data.items():
            for n in (81, 120, 160, 240, 320, 480, 640, 960):
                reps = 2000 if n >= 480 else 4000
                e1, s1, _, _ = sim(X, .05, n, W, reps); e0, s0, _, _ = sim(X, 0.0, n, W, reps)
                r = dict(se=float(e1.std(ddof=1)), power={nm: float(f(e1, s1).mean()) for nm, f in RULES.items()},
                         fpr={nm: float(f(e0, s0).mean()) for nm, f in RULES.items()},
                         p03_C=float(RULES["C: point>=.03 & lo95>0"](*sim(X, .03, n, W, reps)[:2]).mean()))
                res["n_curve"][f"{k}|W={W}|n={n}"] = r
                print(f"W={W:2d} {k:10s} n={n:4d} SE={r['se']:.4f} power " + " ".join(f"[{a[0]}]{p:.3f}" for a, p in r["power"].items())
                      + " fpr " + " ".join(f"[{a[0]}]{p:.3f}" for a, p in r["fpr"].items()) + f" C@.03={r['p03_C']:.3f}", flush=True)
    json.dump(res, open(Path(__file__).with_name("effect_map_power.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
