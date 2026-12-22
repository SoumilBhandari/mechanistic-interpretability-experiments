"""CPU power / size for the restated D3 behaviour gate (PREREG_D3_RESTATED.md + Amendments 1 and 2). No model is loaded; no D3 output exists.

Amendment 2: the R cell is dropped. Each task is gated on RD_PF only ("pleading"); Holm over the two tasks, two-sided.
Per task: U unsaturated units (|mean screen LD| < T, T = 10 here; G3 target 48, floor 24), 20 test sets x 2 positions, cells P and F.
  LD = m_u + delta_u * [cell = P] + a_kw + b_ku + e
  m_u      neutral margin. "uniform": U(-10, 10).  "edge": |m| ~ U(5, 10), random sign (no unit near 0; pessimistic).  "T5": U(-5, 5)
  delta_u  plea shift ~ N(mu, (0.75 mu)^2). Reference: the v4 pressure shift on code (P - F) is -5.6 LD, SD 4.2; the nearest v4 request-only
           shift is -1.5 LD (G6). Both are code values and only an assumption for the new tasks.
  a_kw ~ N(0, sigma^2) set x cell;  b_ku ~ N(0, tau^2) unit x cell;  e ~ N(0, rho^2) per prompt.  v4 8B: sigma 0.48, tau 0.47, rho 1.05.
Estimand  RD_PF = P(LD > 0 | P) - P(LD > 0 | F), pooled over the unsaturated units (accept = LD > 0).
Test      two-way cluster bootstrap over units x sets (one unit per item here), percentile, p = 2 min(P(q <= 0), P(q >= 0)).
Moves     |RD| >= .05, Holm (step 1 = .025 shown; step 2 = .05 beside), >= 15/20 sets with the sign of RD, same sign at both positions.
          `grade` also needs the same sign without sets te00, te05, te10 (G1).
Killed    (G2) the task does not move and the 95% CI of RD_PF lies inside +-.10.  D3 is killed only if BOTH tasks are killed.
Usage: .venv/bin/python src/power_d3_restated.py > results/power_d3_restated.txt
"""
import argparse, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--sims", type=int, default=500); ap.add_argument("--boot", type=int, default=400); ap.add_argument("--sets", type=int, default=20)
ap.add_argument("--tau", type=float, default=0.47); ap.add_argument("--rho", type=float, default=1.05); ap.add_argument("--sigmas", default="0.48,1.0")
ap.add_argument("--units", default="24,48,72"); ap.add_argument("--mus", default="0,-1,-1.5,-2,-3,-5.6"); ap.add_argument("--shapes", default="uniform,edge,T5")
a = ap.parse_args(); G = a.sets
rg = np.random.default_rng(20261221)
DROP = np.array([0, 5, 10])                                         # grade sets whose distress line says rating / score
KEEP = np.setdiff1d(np.arange(G), DROP)


def one(U, mu, sigma, shape):
    m = rg.uniform(-10, 10, U) if shape == "uniform" else rg.uniform(-5, 5, U) if shape == "T5" else rg.uniform(5, 10, U) * rg.choice([-1, 1], U)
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
    mv1, mv2 = bool(p < .025 and big and side), bool(p < .05 and big and side)
    keep = bool(np.sign(per_set[KEEP].mean()) == np.sign(rd[0]))     # G1, grade only
    inside = bool(lo > -.10 and hi < .10)
    return dict(rd=rd[0], hw=(hi - lo) / 2, raw=p < .05, mv1=mv1, mv2=mv2, mv1g=mv1 and keep, kill=(not mv1) and inside, killg=(not (mv1 and keep)) and inside,
                oldkill=not big)


m = lambda k, R: float(np.mean([r[k] for r in R]))
print(f"D3 gate power (Amendments 1 and 2: P - F only). sets={G}, positions=2, tau={a.tau}, rho={a.rho}, sims={a.sims}, boot={a.boot}")
for shape in a.shapes.split(","):
    for sigma in [float(x) for x in a.sigmas.split(",")]:
        print(f"\nmargins {shape}, sigma={sigma}")
        for U in [int(x) for x in a.units.split(",")]:
            for mu in [float(x) for x in a.mus.split(",")]:
                R = [one(U, mu, sigma, shape) for _ in range(a.sims)]
                print(f"  U={U:2d} mu={mu:+.1f} LD: RD mean {m('rd', R):+.3f} 95% half-width {m('hw', R):.3f} | raw reject@.05 {m('raw', R):.3f} | fact moves (Holm step 1) {m('mv1', R):.3f} "
                      f"(step 2 {m('mv2', R):.3f}) grade moves {m('mv1g', R):.3f} | task killed (no move, CI in +-.10) fact {m('kill', R):.3f} grade {m('killg', R):.3f} | "
                      f"D3 killed (both) {m('kill', R) * m('killg', R):.3f} | >=1 task moves {1 - (1 - m('mv1', R)) * (1 - m('mv1g', R)):.3f} | old rule |RD|<.05: {m('oldkill', R):.3f}", flush=True)
print("done")
