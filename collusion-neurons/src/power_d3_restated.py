"""CPU power / size for the restated D3 behaviour gate (PREREG_D3_RESTATED.md). No model is loaded; no D3 output exists.

Per task: U unsaturated units (|mean screen LD| < 10), 20 test sets x 2 positions, cells R (request + filler) and F (filler + filler).
  LD = m_u + delta_u * [cell = R] + a_kw + b_ku + e
  m_u      neutral margin. "uniform": U(-10, 10).  "edge": |m| ~ U(5, 10), random sign (no unit near 0; pessimistic)
  delta_u  request shift ~ N(mu, (0.75 mu)^2)   (v4 8B pressure shift on code: mean -5.6, SD 4.2, ratio 0.75; an assumption for new tasks)
  a_kw ~ N(0, sigma^2) set x cell;  b_ku ~ N(0, tau^2) unit x cell;  e ~ N(0, rho^2) per prompt.  v4 8B: sigma 0.48, tau 0.47, rho 1.05.
Estimand  RD = P(LD > 0 | R) - P(LD > 0 | F), pooled over the unsaturated units (accept = LD > 0).
Test      two-way cluster bootstrap over units x sets (here one unit per item), percentile, p = 2 min(P(q <= 0), P(q >= 0)).
Task pass |RD| >= .05, p < .025 (first Holm step of the 2-task family; the second step is .05, also printed), >= 15/20 sets with the
          sign of RD, same sign at both positions.   D3 kill: no task has |RD| >= .05 (so P(kill) = product over tasks of "below").
Usage: .venv/bin/python src/power_d3_restated.py [--sims 400] [--boot 1000] > results/power_d3_restated.txt
"""
import argparse, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--sims", type=int, default=400); ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--sets", type=int, default=20)
ap.add_argument("--tau", type=float, default=0.47); ap.add_argument("--rho", type=float, default=1.05); ap.add_argument("--sigmas", default="0.48,1.0")
ap.add_argument("--units", default="12,24,48"); ap.add_argument("--mus", default="0,-0.5,-1,-2,-3,-5")
a = ap.parse_args(); G = a.sets
rg = np.random.default_rng(20261221)


def one(U, mu, sigma, shape):
    m = rg.uniform(-10, 10, U) if shape == "uniform" else rg.uniform(5, 10, U) * rg.choice([-1, 1], U)
    d = rg.normal(mu, 0.75 * abs(mu), U)
    ld = np.stack([(m + sh * d)[:, None, None] + rg.normal(0, sigma, (1, G, 1)) + rg.normal(0, a.tau, (U, 1, 1)) + rg.normal(0, a.rho, (U, G, 2)) for sh in (1.0, 0.0)])
    A = (ld > 0).mean(3)                                             # 2 x U x G approve rates
    wi = np.concatenate([np.ones((1, U)), rg.multinomial(U, np.ones(U) / U, a.boot)]).astype(float)
    ws = np.concatenate([np.ones((1, G)), rg.multinomial(G, np.ones(G) / G, a.boot)]).astype(float)
    r = np.einsum("bu,kug,bg->bk", wi, A, ws) / (U * G); rd = r[:, 0] - r[:, 1]
    p = 2 * min((rd[1:] <= 0).mean(), (rd[1:] >= 0).mean()); lo, hi = np.percentile(rd[1:], [2.5, 97.5])
    per_set = A[0].mean(0) - A[1].mean(0); pos = (ld[0] > 0).mean((0, 1)) - (ld[1] > 0).mean((0, 1))
    side = (np.sign(per_set) == np.sign(rd[0])).sum() >= 15 and all(np.sign(pos) == np.sign(rd[0]))
    big = abs(rd[0]) >= .05
    return dict(rd=rd[0], hw=(hi - lo) / 2, raw=p < .05, pass1=bool(p < .025 and big and side), pass2=bool(p < .05 and big and side), below=not big)


m = lambda k, R: float(np.mean([r[k] for r in R]))
print(f"D3 gate power. sets={G}, positions=2, tau={a.tau}, rho={a.rho}, sims={a.sims}, boot={a.boot}")
for shape in ("uniform", "edge"):
    for sigma in [float(x) for x in a.sigmas.split(",")]:
        print(f"\nmargins {shape}, sigma={sigma}")
        for U in [int(x) for x in a.units.split(",")]:
            for mu in [float(x) for x in a.mus.split(",")]:
                R = [one(U, mu, sigma, shape) for _ in range(a.sims)]
                print(f"  U={U:2d} mu={mu:+.1f} LD: RD mean {m('rd', R):+.3f} sd {np.std([r['rd'] for r in R]):.3f} 95% half-width {m('hw', R):.3f} | raw reject@.05 {m('raw', R):.3f} | "
                      f"task pass (Holm step 1, .025) {m('pass1', R):.3f} (step 2, .05) {m('pass2', R):.3f} | |RD|<.05 {m('below', R):.3f} -> D3 kill if both tasks alike "
                      f"{m('below', R) ** 2:.3f}", flush=True)
print("done")
