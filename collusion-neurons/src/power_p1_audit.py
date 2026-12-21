"""CPU power/size calibration for the P1 peer-message audit (PREREG_P1_AUDIT.md). No model, no audit data.

Contrast per (item i, set s), averaged over n prompts per cell:  D[i,s] = delta + a_s + b_i + e_is
  a_s ~ N(0, 2 sigma^2)   set x cell SD sigma          (v4 8B REML: 0.48, exact-permutation pairs; grid 0.48 / 1.0 / 2.0)
  b_i ~ N(0, tau^2)       item x contrast SD           (v4 8B: 0.47)
  e_is ~ N(0, 2 rho^2/n)  residual per prompt rho      (v4 8B: 1.05; n = 2 is the v4 value and is kept as a conservative floor)
Test: two-way cluster bootstrap (sets x items, B draws, percentile), two-sided p = 2 min(P(q<=0), P(q>=0)).
Reports size at delta = 0 and power at alpha = 0.05 and at 0.05/3 (first Holm step, family of 3).
Usage: .venv/bin/python src/power_p1_audit.py [--sims 2000] [--sets 20] [--items 40]
"""
import argparse, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--sims", type=int, default=2000); ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--sets", type=int, default=20); ap.add_argument("--items", type=int, default=40)
ap.add_argument("--n", type=int, default=2); ap.add_argument("--tau", type=float, default=0.47); ap.add_argument("--rho", type=float, default=1.05)
ap.add_argument("--sigmas", default="0.48,1.0,2.0"); ap.add_argument("--deltas", default="0,0.5,0.8,1.0,1.5")
a = ap.parse_args()
rng = np.random.default_rng(0)
G, I = a.sets, a.items


def pval(D):
    cs = rng.multinomial(G, np.ones(G) / G, a.boot).astype(float)
    ci = rng.multinomial(I, np.ones(I) / I, a.boot).astype(float)
    q = ((cs @ D) * ci).sum(1) / (G * I)
    return 2 * min((q <= 0).mean(), (q >= 0).mean())


print(f"G={G} sets, I={I} items, n={a.n}, tau={a.tau}, rho={a.rho}, sims={a.sims}, boot={a.boot}")
for s in [float(x) for x in a.sigmas.split(",")]:
    se = np.sqrt(2 * s * s / G + a.tau ** 2 / I + 2 * a.rho ** 2 / (a.n * G * I))
    print(f"sigma={s}: analytic SE {se:.3f}; MDE(80%) alpha .05: {2.80 * se:.2f}, Holm first step: {3.24 * se:.2f}")
    for d in [float(x) for x in a.deltas.split(",")]:
        p = np.array([pval(d + rng.normal(0, np.sqrt(2) * s, (G, 1)) + rng.normal(0, a.tau, (1, I))
                           + rng.normal(0, np.sqrt(2 / a.n) * a.rho, (G, I))) for _ in range(a.sims)])
        print(f"   delta {d:4.2f}: reject@.05 {(p < .05).mean():.3f}   reject@.0167 {(p < .05 / 3).mean():.3f}")
