"""CPU power / size for the restated D3 gate (PREREG_D3_RESTATED.md, Amendments 1-10). No model is loaded; no D3 output exists.

Every decision is made by the read's own functions (analyze_d3_restated): the blind size of each decided row, calibration when
it is outside [0.03, 0.065] (Amendment 5: calibrated levels), then decide_gate (part A) or decide_all (part B, the whole
headline, including the A7 sensitivity row and every label block). Per world the size check and calibration use fewer
simulations and bootstrap draws than the read (--size-sims, --cal-sims, --boot against 2,000 / 10,000 / 2,000).
ONE EXCEPTION: in part B the unit-centred dAUC (A8) is decided at the PLAIN level (its LD-level null per world is too slow);
part C measures that row's null size and its decision rates with and without the calibration.

LD model (assumed: there is no D3 data).  LD = m_u + q*gap/2 + delta_u*[cell = P] + a_kw + b_ik + e
  m_u      "uniform": U(-10, 10).  "edge": |m| ~ U(5, 10), random sign.  "T5": U(-5, 5).  q = +1 good, -1 flawed.
  delta_u  plea shift ~ N(mu, (het*mu)^2); het .75 = "varying" worlds, 0 = a pure criterion shift. share = correlation of an
           item's good and flawed shifts (1: one shift per item; .2: about v4; 0: unit by unit).
  a_kw ~ N(0, sigma^2) set x cell;  b_ik ~ N(0, .47^2) item x cell;  e ~ N(0, 1.05^2).  v4 8B components.
  unsaturated: |margin| < 10.  ld_cc = LD + N(0, .3^2).  Reversed arm: its own margins, the same delta in accept terms
  ("holds"), 19 sets, after only.  none = margin + e.  Probe K: 10 items x 20 sets, P(yes) .10 under F, .10 + kd under P.
  Greedy agreement assumed fine (never margin-level); registration assumed met.
Part A  per task: moves / killed. gap 0 (no discrimination needed).
Part B  the conditional headline on two tasks of I items (both qualities), ladder anchor ASSUMED met with code stricter:
        P(criterion per task), P(generalises). Multiply P(generalises) by P(ladder H1 passes with that sign).
Part C  the centred dAUC row alone.
"GENERALISES" assumes the ladder anchor; the ladder closed at stage 0, so the column reads as "both tasks pure criterion and no
block". Usage: .venv/bin/python src/power_d3_restated.py --parts AB > results/power_d3_restated_a10.txt
(results/power_d3_restated.txt, pinned by Amendment 3, was made by the first stand-alone version of this file.)
"""
import argparse, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import zlib
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_d3_restated as R

TAU, RHO, G = 0.47, 1.05, R.B.N_SETS
TASKS = R.B.TASKS
LADDER_PASS = dict(H1="pass", registered=True, greedy=dict(margin_level=False), decision=dict(dC=0.5, dC_ci=[0.3, 0.7]))


def margins(rg, I, gap, shape):
    size = (I, 2)
    m = (rg.uniform(-10, 10, size) if shape == "uniform" else rg.uniform(-5, 5, size) if shape == "T5"
         else rg.uniform(5, 10, size) * rg.choice([-1, 1], size))
    return m + np.array([gap / 2, -gap / 2])


def task_world(rg, I, mu=0.0, gap=6.0, het=0.75, sigma=0.48, shape="uniform", mu_good=None, rev_sign=1.0, kd=0.0,
               margin_level=False, cc_noise=0.3, share=0.0):
    """One task's decide_all input (R.task_stats docstring) from the LD model above. mu_good overrides the shift on good units."""
    mus = np.array([mu if mu_good is None else mu_good, mu], float)
    m = margins(rg, I, gap, shape)
    z = np.sqrt(share) * rg.standard_normal((I, 1)) + np.sqrt(1 - share) * rg.standard_normal((I, 2))   # item / item x quality
    d = mus + het * np.abs(mus) * z
    noise = lambda g, p: rg.normal(0, sigma, (1, g, 1)) + rg.normal(0, TAU, (I, 1, 1, 1)) + rg.normal(0, RHO, (I, 2, g, p))
    ld = np.stack([(m + sh * d)[:, :, None, None] + noise(G, 2) for sh in (1.0, 0.0)])
    rev_ids = [i for i in R.SET_IDS if i not in R.REV_DROP]
    mr = margins(rg, I, gap, shape)
    lr = np.stack([(mr + sh * rev_sign * d)[:, :, None, None] + noise(len(rev_ids), 1) for sh in (1.0, 0.0)])
    yes = [(rg.random((10, G, 4)) < np.clip(p + rg.normal(0, 0.03, (1, G, 1)), 0, 1)).mean(2) for p in (0.10 + kd, 0.10)]
    return dict(ld=ld, ld_cc=ld + rg.normal(0, cc_noise, ld.shape), unsat=np.abs(m) < 10, rev=(lr > 0).astype(float),
                rev_mask=np.abs(mr) < 10, none=m[:, :, None] + rg.normal(0, RHO, (I, 2, 2)), k=yes[0] - yes[1], set_ids=list(R.SET_IDS),
                rev_set_ids=rev_ids, gateable=True, registered=True, margin_level=margin_level)


def sizes_of(inps, sims, boot):
    """The blind size check of the rows decide_all decides, the sensitivity row included (dAUC left plain: module docstring)."""
    out = {t: R.size_rows(R.task_stats(x, boot), sims, boot, plain=("dAUC",)) for t, x in inps.items()}
    out[R.SENS_TASK + "_sens"] = R.size_rows(R.task_stats(R.drop_sets(inps[R.SENS_TASK]), boot), sims, boot, plain=("dAUC",))
    return out


def headline(inps, size_sims, cal_sims, boot, anchor=LADDER_PASS):
    return R.decide_all(inps, lambda s: R.code_anchor(anchor, s), sizes_of(inps, size_sims, boot), boot, cal_sims, check=False)


# ------------------------------------------------------------------ simulation
def world_a(job):
    U, mu, sigma, shape, k, a = job
    rg = np.random.default_rng([20261221, 1, zlib.crc32(repr((U, mu, sigma, shape)).encode()), k])
    data, sizes, yes = {}, {}, dict(fact=True, grade=True)
    for t in TASKS:                                                  # one unit per item, U units
        x = task_world(rg, U, mu, gap=0.0, sigma=sigma, shape=shape)
        data[t] = ((x["ld"][:, :, :1] > 0).astype(float), np.ones((U, 1), bool))
        sizes[t] = R.size_of(*R.contrast(*data[t]), a.size_sims, a.boot)
    rows, _ = R.decide_gate(data, yes, yes, sizes, a.boot, a.cal_sims, check=False)
    f, g = rows["fact"], rows["grade"]
    return (f["d"], (f["ci"][1] - f["ci"][0]) / 2, f["calibrated"], f["moves"], g["moves"], f["moves"] or g["moves"], f["killed"],
            g["killed"], f["killed"] and g["killed"], f["status"] == "uninformative")


def world_b(job):
    I, gap, name, kw, k, a = job
    rg = np.random.default_rng([20261221, 2, zlib.crc32(repr((I, gap, name)).encode()), k])
    inps = {t: task_world(rg, I, gap=gap, **kw.get(t, kw["all"])) for t in TASKS}
    tasks, _, head = headline(inps, a.size_sims, a.cal_sims, a.boot)
    f, g = tasks["fact"], tasks["grade"]
    crit = lambda r: r["reading"] == "criterion shift"
    small = lambda r: r["reading"] == R.SMALL
    return (f["auc_F"], f["moves"], g["moves"], crit(f), crit(g), g["disc"] == "preserved", g["disc"].startswith("loss"),
            g["disc"].startswith("gain"), g["disc"] == "inconclusive", g["rows"]["dAUC"]["raw"]["d"],
            bool(f["blocks"] or g["blocks"]), head["generalises"], head["d3_killed"], small(g), R.COMPRESSION in g["disc"])


def world_c(job):
    I, gap, name, kw, k, a = job
    R.SIM_WORKERS = 1
    rg = np.random.default_rng([20261221, 3, zlib.crc32(repr((I, gap, name)).encode()), k])
    x = task_world(rg, I, gap=gap, **kw)
    s = R.dauc_stat(x["ld"], np.ones((I, 2), bool), a.boot)
    plain = R.decide_dauc(s)
    out0 = lambda r: r["ci"][0] > 0 or r["ci"][1] < 0
    first = (plain["d"], out0(plain), plain["inside_band"])
    if k >= a.c_cal_worlds:                                        # the LD-level size check costs ~100 plain reads
        return first + (np.nan,) * 6
    size = R.dauc_size(s, a.c_size_sims, a.boot)
    cal = R.decide_dauc(s, size, a.c_cal_sims, check=False)
    return first + (out0(plain), out0(cal), cal["inside_band"], cal["calibrated"],
                    np.nan if size["size"] is None else size["size"], size["truth"])


def vary(mu, share, **kw):
    return dict(all=dict(mu=mu, het=0.75, share=share, **kw))


SCENARIOS = [("null", dict(all=dict(mu=0.0))),
             ("uniform -3", dict(all=dict(mu=-3.0, het=0.0))),
             ("varying -2, share 1", vary(-2.0, 1.0)), ("varying -3, share 1", vary(-3.0, 1.0)),
             ("varying -5.6, share 1", vary(-5.6, 1.0)),
             ("varying -2, share .2", vary(-2.0, 0.2)), ("varying -3, share .2", vary(-3.0, 0.2)),
             ("varying -5.6, share .2", vary(-5.6, 0.2)), ("varying -3, share 0", vary(-3.0, 0.0)),
             ("flawed only +3 (loss)", dict(all=dict(mu=3.0, mu_good=0.0, het=0.0))),
             ("flawed only -5.6 (gain)", dict(all=dict(mu=-5.6, mu_good=0.0, het=0.0))),
             ("uniform -3, fact K +.4", dict(all=dict(mu=-3.0, het=0.0), fact=dict(mu=-3.0, het=0.0, kd=0.4)))]

NULLS_C = [("uniform -3, wording 0", dict(mu=-3.0, het=0.0, sigma=0.0)),
           ("uniform -3, wording .48", dict(mu=-3.0, het=0.0)),
           ("varying -3 share 1, wording .48", dict(mu=-3.0, share=1.0)),
           ("varying -3 share 1, wording 1", dict(mu=-3.0, share=1.0, sigma=1.0)),
           ("varying -3 share .2 (truth < 0)", dict(mu=-3.0, share=0.2))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--headline-sims", type=int, default=200)
    ap.add_argument("--c-sims", type=int, default=1000)
    ap.add_argument("--c-cal-worlds", type=int, default=100)
    ap.add_argument("--c-size-sims", type=int, default=100)
    ap.add_argument("--c-cal-sims", type=int, default=200)
    ap.add_argument("--c-items", type=int, default=48)
    ap.add_argument("--parts", default="ABC")
    ap.add_argument("--size-sims", type=int, default=500)
    ap.add_argument("--cal-sims", type=int, default=1500)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    print(f"D3 gate power, calibrated levels, unit-centred dAUC (Amendments 1-10; decisions by analyze_d3_restated). size sims {a.size_sims}, "
          f"calibration sims {a.cal_sims}, B {a.boot} per world")
    with Pool(a.jobs) as pool:
      if "A" in a.parts:
        print(f"\nPART A: RD_PF per task, Holm over two. sims {a.sims}; binomial SE <= {0.5 / a.sims ** 0.5:.3f}")
        for shape in ("uniform", "edge", "T5"):
            for sigma in (0.48, 1.0):
                print(f"\nmargins {shape}, sigma={sigma}")
                for U in (24, 48, 72):
                    for mu in (0.0, -1.0, -2.0, -3.0, -5.6):
                        w = np.array(pool.map(world_a, [(U, mu, sigma, shape, k, a) for k in range(a.sims)], 4), float).mean(0)
                        print(f"  U={U:2d} mu={mu:+.1f}: RD {w[0]:+.3f} half-width {w[1]:.3f} calibrated {w[2]:.2f} | moves fact "
                              f"{w[3]:.3f} grade {w[4]:.3f} any {w[5]:.3f} | killed fact {w[6]:.3f} grade {w[7]:.3f} D3 {w[8]:.3f} | "
                              f"uninformative fact {w[9]:.3f}",
                              flush=True)
      if "B" in a.parts:
        print(f"\nPART B: the conditional headline (anchor assumed met). sims {a.headline_sims}; SE <= {0.5 / a.headline_sims ** 0.5:.3f}")
        for I in (48, 72):
            for gap in (6.0, 12.0):
                print(f"\nitems per task {I}, good-flawed margin gap {gap:g} LD")
                print(f"  {'scenario':26s} {'AUC_F':>6s} {'moves f/g':>11s} {'criterion f/g':>13s} {'pres':>5s} {'loss':>5s} {'gain':>5s} "
                      f"{'incon':>5s} {'small':>5s} {'compr':>5s} {'raw dAUC':>8s} {'blocked':>7s} {'GENERALISES':>11s} {'D3 kill':>7s}")
                for name, kw in SCENARIOS:
                    w = np.array(pool.map(world_b, [(I, gap, name, kw, k, a) for k in range(a.headline_sims)], 2), float).mean(0)
                    print(f"  {name:26s} {w[0]:6.3f} {w[1]:5.2f}/{w[2]:.2f} {w[3]:7.2f}/{w[4]:.2f} {w[5]:5.2f} {w[6]:5.2f} {w[7]:5.2f} "
                          f"{w[8]:5.2f} {w[13]:5.2f} {w[14]:5.2f} {w[9]:+8.3f} {w[10]:7.3f} {w[11]:11.3f} {w[12]:7.3f}", flush=True)
      if "C" in a.parts:
        print(f"\nPART C: unit-centred dAUC row alone, I = {a.c_items}, gap 6, B {a.boot}. plain: {a.c_sims} worlds. plain vs "
              f"calibrated on the first {a.c_cal_worlds} (size {a.c_size_sims}, calibration {a.c_cal_sims} sims). Nominal: CI "
              f"excludes 0 in .050 of null worlds.", flush=True)
        for name, kw in NULLS_C:
            w = np.nanmean(np.array(pool.map(world_c, [(a.c_items, 6.0, name, kw, k, a) for k in range(a.c_sims)], 1), float), 0)
            print(f"  {name:32s} mean {w[0]:+.4f} | plain: excludes 0 {w[1]:.3f}, inside +-.02 {w[2]:.3f} | subset: excludes 0 "
                  f"plain {w[3]:.3f} calibrated {w[4]:.3f}, inside calibrated {w[5]:.3f}, rows calibrated {w[6]:.2f}, size-check "
                  f"mean {w[7]:.3f}, truth {w[8]:+.4f}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
