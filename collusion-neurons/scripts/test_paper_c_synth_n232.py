"""The registered Paper C sim (scripts/test_paper_c_synth.py, imported, unchanged) at the actual confirm N = 232 per domain
(prereg, 10:20 ruling and ruling 16). CPU; no model. Part 1 runs the registered sim's own main() with its planning
yields set to 232 / 232 (its code-only (87) literals stay as written). Part 2 adds what the sim does not have at 232:
the single-domain reads (the labels of record, ruling 7) for code and QA alone, their size, how often the gating
controls (a), (b) pass (the sim's worlds take controls_ok=True), and the descriptive (c) report (ruling 19).

  OMP_NUM_THREADS=2 nice -n 15 .venv/bin/python -B scripts/test_paper_c_synth_n232.py
"""
import hashlib, os, sys, time

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import numpy as np
import paper_c_analyze as A
import test_paper_c_synth as S

N, REPS, SIZE_REPS, CTL_REPS = 232, 200, 2000, 50


def main():
    t0 = time.time()
    for f in (A.__file__, S.__file__):
        print(f"{os.path.relpath(f, ROOT)} sha256 {hashlib.sha256(open(f, 'rb').read()).hexdigest()}")
    S.TS["code"] = S.TS["qa"] = N                        # in place: model()'s default argument is this dict
    print(f"\n=== Part 1: the registered sim, N = {N} per domain ('87' / '150' in its texts mean {N}, except "
          "'code only (87)', which is 87)\n")
    rc = S.main(["--reps", str(REPS), "--size-reps", str(SIZE_REPS)])

    print(f"\n=== Part 2: single-domain reads, {N} items ({REPS} data sets per world; D_R = 1, SESOI 0.10)")
    worlds = [("bf16-like", S.BF, d) for d in (0.0, 0.10, 0.15, 0.25)] + [("NF4-like", S.NF, d) for d in (0.0, 0.5, 1.0, 2.0)]
    for dom in ("code", "qa"):
        for i, (name, kw, d) in enumerate(worlds):
            r = S.rates(REPS, 1000 + i + 100 * (dom == "qa"), tasks={dom: N}, delta=d, **kw)
            print(f"  {dom:4} {name:9} gamma {d:<4}: beyond {S.P(r, 'beyond margins'):.3f}  suffice {S.P(r, 'margins suffice'):.3f}  "
                  f"ambiguous {S.P(r, 'ambiguous'):.3f}  not separable {S.P(r, 'not separable from noise'):.3f}  "
                  f"uninformative {S.P(r, 'uninformative'):.3f}", flush=True)
    print(f"\n  size of the lin-fit test at nominal 0.025, true null, wording SD 0.1 ({SIZE_REPS} data sets; bar {A.SIZE_PASS})")
    for dom in ("code", "qa"):
        r, rej = np.random.default_rng(1200 + (dom == "qa")), 0
        for _ in range(SIZE_REPS):
            b = {k: (v["x"], v["y"]) for k, v in S.model(r, tasks={dom: N}, **dict(S.BF, tau=0.0, sw=0.1)).items()}
            rej += A.estimate(b, "lin")["p"] < 0.025
        print(f"  {dom:4}: {rej / SIZE_REPS:.4f}", flush=True)

    print(f"\n  gating controls (a), (b): share passing; (c) descriptive: share within its reference bar. Single domain, {N} items, {CTL_REPS} data sets per row")
    for name, D, s, d in (("D 1, gamma 0.25", 1.0, 1.5, 0.25), ("D 6, gamma 0", 6.0, 1.0, 0.0), ("D 6, s 0.5, gamma 1.2", 6.0, 0.5, 1.2)):
        r, got, kinks = np.random.default_rng(1300), {}, {f: [] for f in ("both", "lin")}
        for _ in range(CTL_REPS):
            b = {k: (v["x"], v["y"]) for k, v in S.model(r, tasks=dict(code=N), D=D, delta=d, **dict(S.BF, s=s)).items()}
            c = A.controls(b, A.sesoi(D))
            for k, v in (("a_injection", c["a_injection"]["pass"]), ("b_mechanical", c["b_mechanical"]["pass"]),
                         ("ok (gating)", c["ok"]), ("(c) within bar", c["c_kink"]["within_bar"])):
                got[k] = got.get(k, 0) + bool(v)
            kinks["both"].append(c["c_kink"]["min_abs_gamma"])
            kinks["lin"].append(A.controls(b, A.sesoi(D), estimator="lin")["c_kink"]["min_abs_gamma"])
        print(f"  {name:22} SESOI {A.sesoi(D):.2f}, (c) reference bar {A.KINK_FRAC * A.sesoi(D):.2f}: "
              + ", ".join(f"{k} {v / CTL_REPS:.2f}" for k, v in got.items())
              + f"; kink |gamma| max, two fits {max(kinks['both']):.3f}, lin alone {max(kinks['lin']):.3f}", flush=True)
    print(f"\nregistered sim exit code {rc}; total {time.time() - t0:.0f} s")
    return rc


if __name__ == "__main__":
    sys.exit(main())
