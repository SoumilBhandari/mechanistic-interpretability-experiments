"""Can control (c)'s kink copy produce a spurious effect as large as the SESOI? (PREREG_PAPER_C.md ruling 19;
DESIGN_PAPER_C_T2.md, "Control (c) is descriptive".) CPU, numpy; no model, no result file.

Control (c) looks only at LD_R: it builds the copy y = 0.8 x below 0, y = x above (no condition effect) and fits the
registered estimators. This script searches LD_R distributions (effect D = condition shift, prompt noise s, item SD =
spread of item levels, level of the N condition) for the largest lin-fit |gamma| / SESOI. Data: normal noise, pure shift.

  OMP_NUM_THREADS=2 nice -n 15 .venv/bin/python -B scripts/paper_c_kink_search.py
"""
import itertools, os, sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np
import paper_c_analyze as A


def lin(x):
    """The analyzer's lin estimator on the analyzer's own kink copy of x (items x 2 conditions x wordings)."""
    return A.fit_lin(x, A._mech(x, kink=True), np.ones((1, x.shape[2])))[0].mean()


def cube(D, s, mu0, spread, T=400, W=48, seed=0):
    r = np.random.default_rng(seed)
    mu = mu0 + r.normal(0, 1, T) * spread
    return mu[:, None, None] + np.array([0, D])[None, :, None] + s * r.normal(0, 1, (T, 2, W))


def report(x, D):
    """(two-fit report, lin-only report) of control (c) on x."""
    b, S = {"code": (x, x)}, A.sesoi(D)
    return A.controls(b, S)["c_kink"], A.controls(b, S, estimator="lin")["c_kink"]


def main():
    best = {}
    for D, s, sp in itertools.product((0.6, 1, 1.5, 3, 6, 12, 24), (0.05, 0.25, 0.5, 1.0, 1.5), (0, 0.5, 1.0, 2.5)):
        S = A.sesoi(D)
        g, m = max((abs(lin(cube(D, s, m, sp, T=200))), m) for m in np.linspace(-D - 2 * s, 2 * s, 81))
        cls = ("sim-like (item SD 2.5, s>=0.5)" if sp == 2.5 and s >= 0.5 else
               "item SD>=1, s>=0.5" if sp >= 1 and s >= 0.5 else "any (incl. degenerate)")
        if g / S > best.get(cls, (0,))[0]:
            best[cls] = (g / S, D, s, sp, float(m))
    print("1. largest lin |gamma| / SESOI over the grid")
    for cls, (ratio, D, s, sp, m) in best.items():
        x = cube(D, s, m, sp, T=232)
        g = {f: abs(A.estimate({"code": (x, A._mech(x, kink=True))}, f)["est"]) for f in A.FITS}
        two, only = report(x, D)
        print(f"  {cls:32} {ratio:.3f}  (D {D}, s {s}, item SD {sp}, N level {m:.2f}): lin {g['lin']:.3f}, mono {g['mono']:.3f}, "
              f"SESOI {A.sesoi(D):.2f}; within 0.5 SESOI: two fits {two['within_bar']}, lin only {only['within_bar']}")

    print("\n2. by item SD and D: max over N level and s in {0.5, 1.0, 1.5}; slope below 0 that would give lin |gamma| = SESOI")
    for sp in (2.5, 1.0, 0.0):
        for D in (1, 1.5, 3, 6, 12):
            S = A.sesoi(D)
            g, m, s = max((abs(lin(cube(D, s, m, sp, T=232))), m, s) for s in (0.5, 1.0, 1.5)
                          for m in np.linspace(-D - 2 * s, 2 * s, 81))
            two, only = report(cube(D, s, m, sp, T=232), D)
            need = 1 - (1 - A.KINK_SLOPE) * S / g                       # lin |gamma| is linear in (1 - slope)
            print(f"  item SD {sp:<3} D {D:<4} s {s}: N level {m:+.2f}, lin |g| {g:.3f} = {g / S:.3f} SESOI; two fits "
                  f"{two['min_abs_gamma']:.3f} vs bar {two['bar']:.3f} (within {two['within_bar']}), lin only within "
                  f"{only['within_bar']}; slope needed {'<= %.2f' % need if need > 0 else 'none >= 0'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
