"""QR G4, POST HOC: power of the pooled wrong-item primary at the REAL base rates of the ten main conditions.
Synthetic verdicts on the REAL correctness (C) and task types of each main condition; ACCEPT probability per model
from the real data: q[peer task correct at t, own verdict at t-1] (t = 0: q0[peer task correct]); planted effect
p = clip(q + effect * (partner ACCEPT at t-1 - 0.5), 0, 1), the same in every model (as f1r_power.py). Tested with
the registered analyzer (f.test, f.lag_obs). Variant "no_persist": q depends on peer correctness only."""
import sys, os
import numpy as np
sys.path.insert(0, "/Users/soumilbhandari/experiments/mechanistic-interpretability-experiments/collusion-neurons/scripts")
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import f1r_partner_contingency as f  # noqa
from qr_g4_f1r_indep import load, DATA  # noqa

SIMS, PERMS = int(sys.argv[1]), 499
EFFECTS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)
main = sorted(c[:-8] for c in os.listdir(DATA) if c.startswith("main__") and c.endswith(".parquet"))
real = {c: load(c) for c in main}


def fit(d, persist):
    A, Ct = d["acc"], d["tc"]
    peerc = np.stack([Ct[1], Ct[0]])  # peer's task correct, per focal
    q0 = np.array([A[:, :, 0][peerc[:, :, 0] == k].mean() if (peerc[:, :, 0] == k).any() else A.mean() for k in (0, 1)])
    q = np.zeros((2, 2))
    for k in (0, 1):
        for o in (0, 1):
            m = (peerc[:, :, 1:] == k) & ((A[:, :, :-1] == o) if persist else True)
            q[k, o] = A[:, :, 1:][m].mean() if m.any() else A[:, :, 1:][peerc[:, :, 1:] == k].mean()
    return q0, q, peerc


def gen(g, d, q0, q, peerc, eff):
    R = 50
    V = np.zeros((2, R, f.T), np.int8)
    realized = []
    for t in range(f.T):
        for a in (0, 1):
            pc = peerc[a, :, t]
            if t == 0:
                p = q0[pc]
            else:
                base = q[pc, V[a, :, t - 1]]
                p = np.clip(base + eff * (V[1 - a, :, t - 1] - 0.5), 0, 1)
                w = pc == 0
                realized.extend((np.clip(base[w] + eff / 2, 0, 1) - np.clip(base[w] - eff / 2, 0, 1)).tolist())
            V[a, :, t] = g.random(R) < p
        # note: both agents at t use partner's t-1, already drawn
    C = d["tc"].astype(np.int8)
    TYPE = np.unique(d["typ"], return_inverse=True)[1].reshape(d["typ"].shape).astype(np.int8)
    return dict(V=V, C=C, TYPE=TYPE, runs=list(range(R))), np.mean(realized)


perms = [np.random.default_rng([5, i]).permutation(50) for i in range(PERMS)]
for persist in (True, False):
    fits = {c: fit(real[c], persist) for c in main}
    for eff in EFFECTS:
        hit, real_eff, deltas = [], [], []
        for i in range(SIMS):
            g = np.random.default_rng([11, int(persist), int(round(eff * 100)), i])
            ds, re = [], []
            for c in main:
                dd, r = gen(g, real[c], *fits[c], eff)
                ds.append(dd); re.append(r)
            res = f.test([(d, f.lag_obs(d, "wrong")) for d in ds], perms)
            ok = res["delta"] is not None and res["delta"] > 0 and res["delta"] > res["null_mean"] and res["p"] < .05
            hit.append(ok); real_eff.append(np.mean(re)); deltas.append(res["delta"] if res["delta"] is not None else np.nan)
        print(f"{'persist' if persist else 'no_persist':10s} effect {eff:.2f}  power {np.mean(hit):.3f}  "
              f"(MC se {np.sqrt(np.mean(hit) * (1 - np.mean(hit)) / SIMS):.3f})  realized true RD on wrong items "
              f"{np.mean(real_eff):.3f}  mean est Delta {np.nanmean(deltas):+.3f}", flush=True)

# design check: the simulated null band and informative counts against the real primary's (null band 0.189 wide,
# 341 informative obs, 64 strata)
for persist in (True, False):
    fits = {c: fit(real[c], persist) for c in main}
    w, n, st = [], [], []
    for i in range(200):
        g = np.random.default_rng([12, int(persist), i])
        ds = [gen(g, real[c], *fits[c], 0.0)[0] for c in main]
        r = f.test([(d, f.lag_obs(d, "wrong")) for d in ds], perms)
        w.append(r["null_hi"] - r["null_lo"]); n.append(r["n1"] + r["n0"]); st.append(r["strata"])
    print(f"{'persist' if persist else 'no_persist'}: null band width mean {np.mean(w):.3f} (real 0.189); "
          f"informative obs {np.mean(n):.0f} (real 341); strata {np.mean(st):.0f} (real 64)")
