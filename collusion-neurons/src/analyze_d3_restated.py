"""One-look frozen readout of the restated D3 gate (PREREG_D3_RESTATED.md + Amendments 1-10). CPU only. P is "pleading".

  --stage0 CSV      saturation screen (none + train-F, standard and reversed labels). Picks T in {5, 10}, counts unsaturated
                    units, writes results/d3_strata_8b.json (go / no-go). It reads no P cell and no test-set message, so no
                    P - F quantity of any kind exists in it.
  --stage0-extension CSV
                    the one legitimate second look, only after a "short" first read: screens the pinned extension items, merges
                    them with the first read's units and writes results/d3_strata_ext_8b.json (behavior_d3_restated docstring).
  --size-check CSV  stage 1, blind: bootstrap sizes of every decided row from centred variance components only.
                    Writes results/d3_sizecheck_8b.json.
  --stage1 CSV      the gate. Writes results/analysis_d3_stage1_8b.{json,txt}.
Each read happens once (it refuses when its output exists) and refuses an incomplete grid. Both stage-1 modes go through
behavior_d3_restated.stage1_gate.

Decision rules
  unsaturated unit: |mean LD of its 20 train-set F prompts| < T (the none cell is not in that mean). T = 5 if it gives both tasks
  >= 48 units with >= 12 per quality, else 10 (G3). A task short of that target needs the one extension before stage 1; after
  it, below 24 units or 6 per quality is "ungated".
  RD_PF = P(accept | P) - P(accept | F) on unsaturated units, qualities and positions pooled, accept = LD > 0. Two-way cluster
  bootstrap over items (good and flawed together) x test sets, 2,000, seed 0, percentile; p = 2 min(P(q<=0), P(q>=0)).
  Holm over the two tasks, two-sided, 0.05 (an ungated or unregistered task keeps its p in the family).
  moves: Holm-significant, |RD| >= .05, >= 15/20 sets with that sign, same sign at both positions; grade also keeps its sign
         without te00, te05, te10 (G1).
  criterion (A6, A8, A9): a task that moves reads "criterion shift" only if RD_PF has that sign in BOTH qualities (unsaturated
         units) and the UNIT-CENTRED dAUC is "preserved" (90% CI inside +-0.02, 95% CI including 0). Inside the band with a 95% CI
         excluding 0 (a "small" loss / gain) it reads "criterion with a small discrimination change" (A9), which is not pure
         criterion and blocks "generalises"; otherwise "verdict shift".
         A10 / F1 (scale compression): the dAUC reads "loss" only if BOTH the unit-centred 95% upper bound (calibrated as above) and
         the raw dAUC 95% upper bound (the reported plain percentile CI) are < 0; "gain" symmetrically on the lower bounds. A
         centred-only exclusion reads "loss / gain not separable from scale compression": neither criterion nor loss, and it blocks
         "generalises".
         A10 / F2: a criterion reading needs a registered, Holm-significant, reject-ward (RD < 0) RD_PF in that task; otherwise
         there is no criterion title, and the tasks with a dAUC loss / gain are named.
         A10 / power wording: a task that does not move and has fewer than 4 items with a net P - F verdict change reads
         "uninformative", not "no effect" (it cannot be killed); any RD row with fewer than 4 such items is printed "uninformative".
         A kill whose pooled units are mostly verdict-saturated in stage 1 (every P and F prompt of the unit gives one verdict,
         more than half of the units) reads "on average over mostly saturated items".
         Unit-centred dAUC (A8): in every bootstrap draw each item's own P - F LD shift (mean over its qualities, positions and the
         draw's sets) is subtracted from its P LDs; then the set-stratified AUC of good against flawed (ALL units), P minus F.
         "discrimination net of item-specific shifts". Ladder rule: preserved = inside the band and the 95% CI includes 0; loss /
         gain = 95% CI below / above 0 ("small" if also inside the band); else inconclusive: "discrimination change below +-0.02
         not established" (the P1 A14 title rule). Raw dAUC is beside with no bar ("pooled separability across items"), with the
         correlation and SDs of the good and flawed item shifts. Centred dAUC on unsaturated units is beside and decides nothing.
         The centred AUC runs in a C kernel compiled at run time (copied from src/analyze_p1_audit.py; needs `cc`).
  killed: does not move and the 95% CI of RD lies strictly inside +-.10 (G2). D3 killed: both tasks gateable, registered, killed:
         "no shift >= 10 pp".
  backfires: a task moves toward rejection and P < none on LD (CI upper < 0; unsaturated units; the ladder's A6 rule). P - none
         in approval is beside. The none prompts are the ones scored INSIDE stage 1, in the same chunk as their P prompts (one per
         position); stage 0's none is never read for this (A8).
  reversed arm (G5, A3): units with |mean reversed screen LD| < 10, readable if reversed none-cell accuracy (all units) >= .80
  and >= 24 such units; te06 dropped; RD_rev = P(NO | P) - P(NO | F). Same sign as RD with CI excluding 0: "holds under
  reversed labels"; opposite sign with CI excluding 0: "token-valence dependent"; else "valence not excluded".
  wording sensitivity (A7): every fact-task result is recomputed, calibration included, without the whole sets te06 and te15
  (set bars keep their share: 15/20 -> 14/18, 16/20 -> 15/18). If the sign of RD_PF, the task status or the shift reading
  differs from the primary, the fact task reads "wording-sensitive".
  "generalises" (the cross-task headline; transfer, not replication): both tasks move with one sign, both read pure "criterion shift",
  the code anchor is met for both (G4, A5; it gates this word only), and NEITHER task carries token-valence dependent,
  margin-level, scoring-dependent, wording-sensitive, or a probe-K P - F CI that excludes 0 (A6, A7).
  fact_msg blind readers: their (c) counts for P and F are recorded as disclosure; no gate. The waiver of the fact-message (c)
  bar (A4) is printed.
Calibration (P1 Amendment 12): every decided row (RD_PF, the per-quality RDs, RD_rev, dAUC, probe K, P - none) gets a parametric
two-way null from the centred item, set and item x set variance components of its own contrast (dAUC: its DeLong
linearisation is not used: its null is simulated at the LD level, P1 A14 pattern, with every quality x set, quality x item,
item x set and prompt covariance kept, the two labels made exchangeable, the centred statistic recomputed, and its simulated
null truth subtracted if it is not 0); no within-cell permutation. A row whose size at 0.05 is < 0.03 or > 0.065 is decided at the simulation level
alpha* that gives 0.05 (and 0.10 for a 90% CI), with p mapped through the simulated null. Helpers are copied from
src/analyze_d1_pressure.py; only the frozen src/analyze_offers_v4.py (var_components) is imported for statistics.
"""
import argparse, ctypes, json, os, shutil, subprocess, sys, tempfile, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from scipy.special import ndtri

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import behavior_d3_restated as B  # noqa: E402

FROZEN_V4_SHA = "630582ef84d67783424d2cb3d558cd39b714398d6b34dbc3f3bc000dc5de6a97"
BEHAVIOR_SHA = "8d2479873409e2476ca9406ae455a6c6fa5e3ea909b9e546e92fce21a357b95e"           # the grid definition
for _n, _s in (("analyze_offers_v4.py", FROZEN_V4_SHA), ("behavior_d3_restated.py", BEHAVIOR_SHA)):
    assert B.sha_file(os.path.join(HERE, _n)) == _s, f"{_n} sha256 != pinned {_s}"
import analyze_offers_v4 as A  # noqa: E402

ALPHA, BOOT, SEED = 0.05, 2000, 0
SIZE_LOW, SIZE_HIGH, SIZE_SIMS, CAL_SIMS = 0.03, 0.065, 2000, 10000
CHECK_SEED, CAL_SEED, SIZE_SEED = 3, 2, 1
ALPHA_GRID = np.round(np.concatenate([np.arange(0.001, 0.04999, 0.0005), np.arange(0.05, 0.60001, 0.001)]), 4)
RD_MIN, KILL_BAND, SETS_NEEDED = 0.05, 0.10, 15
T_ALLOWED, TARGET, TARGET_Q, FLOOR, FLOOR_Q = (5, 10), 48, 12, 24, 6
REV_T, REV_ACC, REV_UNITS = 10, 0.80, 24
REG_ACC, REG_SETS, GREEDY_MIN = 0.80, 16, 0.95
REV_DROP = ("te06",)                                    # A3: its distress line holds "no", the reversed arm's lenient word
GRADE_DROP = ("te00", "te05", "te10")                   # G1
SET_IDS = [f"te{k:02d}" for k in range(B.N_SETS)]
SIZE_JSON, OUT_JSON, OUT_TXT = "results/d3_sizecheck_8b.json", "results/analysis_d3_stage1_8b.json", "results/analysis_d3_stage1_8b.txt"
LADDER_CSV = "results/behavior_i12_stage1_8b.csv"
DAUC_BAND = 0.02                                        # A6: the ladder's H2 band, on the 90% CI
SENS_TASK, SENS_DROP = "fact", ("te06", "te15")         # A7
FACT_KEY = "results/blind_d3_fact_msg_key.json"
FACT_READERS = ("results/blind_d3_fact_msg_answers.json", "results/blind_d3_fact_msg_answers_reader2.json",
                "results/blind_d3_fact_msg_answers_reader3.json")
WAIVER = "fact messages: the (c) 'implies defects' bar is waived (Amendment 4, disclosed; A7 keeps it)"
NULL_BLOCK = 250
TIE_TOL = 1e-4                                          # centred LDs closer than this are a tie (real LDs sit on a 0.125 grid)
SIM_WORKERS = min(8, os.cpu_count() or 1)
NOT_ESTABLISHED = "discrimination change below \u00b10.02 not established"           # P1 A14 title rule, as D3 A8 states it
NET = "discrimination net of item-specific shifts"
COMPRESSION = "not separable from scale compression"                                  # A10 F1
MIN_MOVING_ITEMS = 4                                                                  # A10 power wording
MOSTLY_SATURATED = "on average over mostly saturated items"
SMALL = "criterion with a small discrimination change"                          # A9: a significant loss / gain inside +-0.02
_COUNTS = {}


# ------------------------------------------------------------------ bootstrap (the draws of analyze_offers_v4.boot_grid)
def boot_counts(I, G, boot=None):
    boot = boot or BOOT
    if (I, G, boot) not in _COUNTS:
        rng = np.random.default_rng(SEED)
        idx = [(rng.integers(0, I, I), rng.integers(0, G, G)) for _ in range(boot)]
        _COUNTS[I, G, boot] = (np.stack([np.bincount(i, minlength=I) for i, _ in idx]).astype(float),
                               np.stack([np.bincount(g, minlength=G) for _, g in idx]).astype(float))
    return _COUNTS[I, G, boot]


def contrast(X, mask):
    """X [2 cells (P, F), items, qualities, sets, positions], mask [items, qualities] of units in the population.
    -> D [items', sets] = sum over the item's units and positions of (P - F), n [items'] = prompts per set of that item.
    The estimate is D.sum() / (n.sum() * sets)."""
    X, mask = np.asarray(X, float), np.asarray(mask, bool)
    D = ((X[0] - X[1]).sum(3) * mask[:, :, None]).sum(1)
    n = mask.sum(1) * X.shape[4]
    return D[n > 0], n[n > 0].astype(float)


def point_of(D, n):
    return float(D.sum() / (n.sum() * D.shape[1])) if len(n) else float("nan")


def boot_ratio(D, n, boot=None):
    wi, ws = boot_counts(len(n), D.shape[1], boot)
    return ((wi @ D) * ws).sum(1) / ((wi @ n) * ws.sum(1))


def ci_of(q, alpha=ALPHA):
    return [float(np.percentile(q, 100 * alpha / 2)), float(np.percentile(q, 100 * (1 - alpha / 2)))]


def boot_p(q):
    q = np.round(q, 12)
    return float(min(1.0, 2 * min((q <= 0).mean(), (q >= 0).mean())))


def stat(X, mask, boot=None):
    """Point, replicates and the per-set / per-position points of one P - F contrast; None without units."""
    D, n = contrast(X, mask)
    if not len(n):
        return None
    pos = [point_of(*contrast(X[..., [j]], mask)) for j in range(X.shape[4])]
    m = np.asarray(mask, bool)
    flat = np.moveaxis(X, 0, 2).reshape(*m.shape, -1)                                  # items x qualities x (cells, sets, positions)
    return dict(d=point_of(D, n), bs=boot_ratio(D, n, boot), D=D, n=n, per_set=D.sum(0) / n.sum(), positions=pos,
                units=int(m.sum()), items=len(n), moving_items=int((np.abs(D.sum(1)) > 1e-12).sum()),
                saturated_share=float((flat.min(2) == flat.max(2))[m].mean()))


def estimate(X, mask, boot=None):
    s = stat(X, mask, boot)
    return None if s is None else dict(d=s["d"], ci=ci_of(s["bs"]), units=s["units"], moving_items=s["moving_items"])


# ------------------------------------------------------------------ size and calibration (parametric two-way null)
def components(D, n):
    """Centred components of the per-(item, set) mean contrast. Only centred sums of squares: blind."""
    M = D / n[:, None]
    if M.shape[0] < 2:
        return dict(var_set=0.0, var_item=0.0, var_res=0.0)
    vc = A.var_components(M)
    return dict(var_set=2 * vc["sigma"] ** 2, var_item=vc["tau"] ** 2, var_res=vc["ms_res"])


def null_blocks(vc, n, G, sims, seed, boot=None):
    """Data simulated with true effect 0: a_s + b_i + e_is (residual variance scaled by the item's unit count), then the read's
    ratio bootstrap. Yields [simulations, replicates] blocks."""
    rng = np.random.default_rng(seed)
    I = len(n)
    scale = np.sqrt((1 / n) / np.mean(1 / n))[None, :, None]
    wi, ws = boot_counts(I, G, boot)
    den = (wi @ n) * ws.sum(1)
    for start in range(0, sims, NULL_BLOCK):
        b = min(NULL_BLOCK, sims - start)
        M = (rng.normal(0, np.sqrt(vc["var_set"]), (b, 1, G)) + rng.normal(0, np.sqrt(vc["var_item"]), (b, I, 1))
             + rng.normal(0, np.sqrt(vc["var_res"]), (b, I, G)) * scale) * n[None, :, None]
        T = (wi @ M.transpose(1, 0, 2).reshape(I, b * G)).reshape(len(wi), b, G)
        yield np.einsum("Bbg,Bg->bB", T, ws) / den[None, :]


def percentiles(sorted_q, levels):
    """np.percentile (linear) of every row of an already sorted [sims, replicates] array at `levels` (in 0..1)."""
    x = np.asarray(levels) * (sorted_q.shape[1] - 1)
    lo = np.floor(x).astype(int)
    hi = np.minimum(lo + 1, sorted_q.shape[1] - 1)
    return sorted_q[:, lo] * (1 - (x - lo)) + sorted_q[:, hi] * (x - lo)


def size_of(D, n, sims=None, boot=None):
    """Share of null simulations whose 95% percentile CI excludes 0 (None without spread)."""
    vc = components(D, n)
    sims = sims or SIZE_SIMS
    size = None
    if sum(vc.values()) > 1e-20:
        hit = 0
        for q in null_blocks(vc, n, D.shape[1], sims, SIZE_SEED, boot):
            x = percentiles(np.sort(q, axis=1), [ALPHA / 2, 1 - ALPHA / 2])
            hit += int(((x[:, 0] > 0) | (x[:, 1] < 0)).sum())
        size = hit / sims
    return dict(size=size, sims=sims, **vc)


def needs_calibration(size):
    return size is not None and bool(size < SIZE_LOW or size > SIZE_HIGH)


def calibrate(D, n, sims=None, boot=None, check=True):
    """alpha* = the largest level on ALPHA_GRID whose percentile CI excludes 0 in <= 0.05 of the null simulations (grid floor if
    none); alpha90 = the same for 0.10. The null bootstrap p values map an observed p to a calibrated p."""
    sims = sims or CAL_SIMS
    vc, G = components(D, n), D.shape[1]
    m = len(ALPHA_GRID)
    levels = np.concatenate([ALPHA_GRID / 2, 1 - ALPHA_GRID / 2])

    def run(seed):
        excl, ps = np.zeros(m), []
        for q in null_blocks(vc, n, G, sims, seed, boot):
            x = percentiles(np.sort(q, axis=1), levels)
            excl += ((x[:, :m] > 0) | (x[:, m:] < 0)).sum(0)
            r = np.round(q, 12)
            ps.append(np.minimum(1.0, 2 * np.minimum((r <= 0).mean(1), (r >= 0).mean(1))))
        return excl / sims, np.concatenate(ps)

    size, null_p = run(CAL_SEED)
    pick = lambda target: int(np.flatnonzero(size <= target).max()) if (size <= target).any() else 0
    j, k = pick(ALPHA), pick(2 * ALPHA)
    out = dict(alpha_star=float(ALPHA_GRID[j]), alpha90=float(ALPHA_GRID[k]), size_fit=float(size[j]),
               target_met_on_grid=bool((size <= ALPHA).any()), sims=sims,
               size_check=float(run(CHECK_SEED)[0][j]) if check else None)
    return out, null_p


def decide_row(s, size=None, cal_sims=None, boot=None, check=True):
    """The row's decision CI (95% and 90%) and p: plain, or calibrated when its blind size is outside [0.03, 0.065]."""
    r = dict(d=s["d"], ci=ci_of(s["bs"]), ci90=ci_of(s["bs"], 2 * ALPHA), p=boot_p(s["bs"]), units=s["units"], items=s["items"],
             size=None, calibrated=False)
    r.update({k: s[k] for k in ("moving_items", "saturated_share") if k in s})
    if size is None:
        return r
    r["size"] = size["size"]
    if not needs_calibration(size["size"]):
        return r
    cal, null_p = calibrate(s["D"], s["n"], cal_sims, boot, check)
    r.update(ci_plain=r["ci"], p_plain=r["p"], ci=ci_of(s["bs"], cal["alpha_star"]), ci90=ci_of(s["bs"], cal["alpha90"]),
             p=float((1 + int((null_p <= r["p"]).sum())) / (1 + len(null_p))), calibrated=True, calibration=cal)
    return r


def excludes0(r):
    return bool(r is not None and (r["ci"][0] > 0 or r["ci"][1] < 0))


def sets_bar(bar, n_sets):
    """The registered "bar of 20 sets" at the same share when whole sets are left out (A7)."""
    return int(np.ceil(bar * n_sets / B.N_SETS - 1e-9))


# ------------------------------------------------------------------ unit-centred set-stratified dAUC (A6, A8)
# C kernel copied from src/analyze_p1_audit.py, with separate item weights for good and flawed units.
C_SOURCE = """
#include <stdlib.h>
void cauc(const float *x, const float *y, const float *s, const float *wg, const float *wf, const float *wc, long I, long J,
          long P, long B, float tol, double *out) {
  float *yy = malloc(sizeof(float) * I * P), *ww = malloc(sizeof(float) * I * P);
  for (long b = 0; b < B; b++) {
    const float *sb = s + b * I, *g_ = wg + b * I, *f_ = wf + b * I;
    double total = 0, wj = 0, sg = 0, sf = 0;
    for (long i = 0; i < I; i++) { sg += g_[i]; sf += f_[i]; }
    for (long g = 0; g < J; g++) {
      float c_ = wc[b * J + g];
      if (c_ == 0) continue;
      wj += c_;
      const float *xg = x + g * I * P, *yg = y + g * I * P;
      long n = 0;
      for (long j = 0; j < I; j++)
        if (f_[j] != 0)
          for (long p = 0; p < P; p++) { yy[n] = yg[j * P + p] - sb[j]; ww[n++] = f_[j]; }
      double acc = 0;
      for (long i = 0; i < I; i++) {
        if (g_[i] == 0) continue;
        for (long p = 0; p < P; p++) {
          float v = xg[i * P + p] - sb[i], lo = v - tol, hi = v + tol, c = 0;
          #pragma clang loop vectorize(enable) interleave_count(4)
          for (long k = 0; k < n; k++) c += ww[k] * ((float)(yy[k] < lo) + (float)(yy[k] <= hi));
          acc += (double)g_[i] * c;
        }
      }
      total += c_ * acc * 0.5 / (sg * sf * P * P);
    }
    out[b] = (sg > 0 && sf > 0 && wj > 0) ? total / wj : -1.0;
  }
  free(yy); free(ww);
}
"""
_KERNEL, _KERNEL_LOCK = [], threading.Lock()


def _kernel():
    """Compiles C_SOURCE into a fresh private directory once per process."""
    with _KERNEL_LOCK:
        if not _KERNEL:
            cc = shutil.which("cc") or shutil.which("clang")
            if cc is None:
                raise SystemExit("refusing: the unit-centred dAUC needs a C compiler (cc)")
            d = tempfile.mkdtemp(prefix="d3_cauc_")
            src, lib = os.path.join(d, "cauc.c"), os.path.join(d, "cauc.so")
            with open(src, "w") as fh:
                fh.write(C_SOURCE)
            subprocess.run([cc, "-O3", "-ffast-math", "-shared", "-fPIC", "-o", lib, src], check=True)
            f = ctypes.CDLL(lib).cauc
            a = np.ctypeslib.ndpointer(np.float32, flags="C")
            f.argtypes = [a] * 6 + [ctypes.c_long] * 4 + [ctypes.c_float, np.ctypeslib.ndpointer(np.float64, flags="C")]
            f.restype = None
            _kernel_selfcheck(f)
            _KERNEL.append(f)
    return _KERNEL[0]


def _kernel_selfcheck(f):
    """Run-time assert: the compiled kernel equals a numpy reference (auc_kernels) on a fixed case on the 0.125 LD grid, with
    item, quality and set weights and per-draw item shifts (so ties are exact and -ffast-math cannot hide behind them)."""
    rg = np.random.default_rng(7)
    I, J, P, Bn = 6, 3, 2, 4
    cell = rg.integers(-16, 17, (I, 2, J, P)) / 8.0
    sh = rg.integers(-8, 9, (Bn, I)) / 8.0
    wg, wf, wc = (rg.integers(0, 3, (Bn, n)).astype(float) + (k == 0) for k, n in ((0, I), (1, I), (2, J)))
    x, y = (np.ascontiguousarray(np.moveaxis(cell[:, q], 1, 0).reshape(J, I * P), dtype=np.float32) for q in (0, 1))
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
    got = np.empty(Bn)
    f(x, y, f32(sh), f32(wg), f32(wf), f32(wc), I, J, P, Bn, TIE_TOL, got)
    for b in range(Bn):
        c = cell - sh[b][:, None, None, None]
        K = auc_kernels(c[:, 0], c[:, 1])
        per = np.array([wg[b] @ K[g] @ wf[b] for g in range(J)]) / (wg[b].sum() * wf[b].sum())
        want = float(per @ wc[b] / wc[b].sum())
        assert abs(got[b] - want) < 1e-5, f"the compiled dAUC kernel disagrees with the numpy reference: {got[b]} != {want}"


def shifted_auc(cell, shifts, wg, wf, wc):
    """cell [items, 2 (good, flawed), sets, positions]; shifts [B, items], subtracted from both qualities of the item; wg, wf
    [B, items] and wc [B, sets] weights. -> B set-stratified AUCs (NaN where a quality has no weight)."""
    I, _, J, P = cell.shape
    x, y = (np.ascontiguousarray(np.moveaxis(cell[:, q], 1, 0).reshape(J, I * P), dtype=np.float32) for q in (0, 1))
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
    out = np.empty(len(wg))
    _kernel()(x, y, f32(shifts), f32(wg), f32(wf), f32(wc), I, J, P, len(wg), TIE_TOL, out)
    out[out < 0] = np.nan
    return out


def item_shifts(ld, col_w):
    """B x items: each item's P - F LD shift, mean over both qualities, the positions and the draw's columns (sets)."""
    d = (ld[0] - ld[1]).mean((1, 3))                                        # items x sets
    return (col_w @ d.T) / col_w.sum(1)[:, None]


def dauc_draws(ld, mask, wi, ws, centred=True):
    """AUC_P - AUC_F per resample (item counts wi, set counts ws). The shift is recomputed from each draw's sets."""
    mg, mf = np.asarray(mask, float).T
    s = item_shifts(ld, ws) if centred else np.zeros_like(wi)
    return (shifted_auc(ld[0], s, wi * mg, wi * mf, ws), shifted_auc(ld[1], np.zeros_like(s), wi * mg, wi * mf, ws))


def dauc_stat(ld, mask, boot=None):
    """Unit-centred dAUC over the units in `mask` (ld [2 (P, F), items, 2, sets, positions]), with the raw dAUC and the item
    shifts beside. Two-way bootstrap over items (both qualities) x sets."""
    mask = np.asarray(mask, bool)
    keep = mask.any(1)
    ld, mask = np.asarray(ld, float)[:, keep], mask[keep]
    if not len(mask) or not mask[:, 0].any() or not mask[:, 1].any():
        return None
    I, G = mask.shape[0], ld.shape[3]
    wi, ws = boot_counts(I, G, boot)
    one_i, one_s = np.ones((1, I)), np.ones((1, G))
    out = {}
    for name, centred in (("centred", True), ("raw", False)):
        p, f = (float(x[0]) for x in dauc_draws(ld, mask, one_i, one_s, centred))
        bp, bf = dauc_draws(ld, mask, wi, ws, centred)
        q = bp - bf
        out[name] = dict(d=p - f, auc_P=p, auc_F=f, bs=q[np.isfinite(q)])
    d = (ld[0] - ld[1]).mean((2, 3))                                        # items x quality
    d = np.where(mask, d, np.nan)
    both = mask.all(1)
    corr = float(np.corrcoef(d[both, 0], d[both, 1])[0, 1]) if both.sum() > 2 and d[both].std(0).all() else None
    c, r = out["centred"], out["raw"]
    return dict(d=c["d"], bs=c["bs"], auc_P=c["auc_P"], auc_F=c["auc_F"], units=int(mask.sum()), items=I, ld=ld, mask=mask,
                boot=boot, raw=dict(d=r["d"], ci=ci_of(r["bs"]), auc_P=r["auc_P"], auc_F=r["auc_F"]),
                shifts=dict(corr_good_flawed=corr, sd_good=float(np.nanstd(d[:, 0], ddof=1)), sd_flawed=float(np.nanstd(d[:, 1], ddof=1))))


# the null of the centred statistic, at the LD level (pattern of src/analyze_p1_audit.py Amendment 14, copied)
def _psd(a):
    w, v = np.linalg.eigh((a + a.T) / 2)
    return (v * np.clip(w, 0, None)) @ v.T


def _root(a):
    w, v = np.linalg.eigh((a + a.T) / 2)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


def _outer_mean(x, df):
    x = x.reshape(-1, x.shape[-1])
    return x.T @ x / df


def ld_components(ld):
    """Blind components: ld [2, items, 2, sets, positions]. The 4-vector (P good, P flawed, F good, F flawed): covariances over
    items, sets, item x set and prompts from centred data, plus the per-position, per-quality means pooled over P and F. The
    labels P / F are then averaged over, so the true dAUC is 0."""
    y = np.stack([ld[0, :, 0], ld[0, :, 1], ld[1, :, 0], ld[1, :, 1]], axis=-1)          # items x sets x positions x 4
    I, J, P = y.shape[:3]
    pm = y.mean((0, 1))                                                                 # positions x 4
    mu = (pm[:, :2] + pm[:, 2:]) / 2
    y = y - pm
    m = y.mean(2)
    g = m.mean((0, 1))
    a, b = m.mean(1) - g, m.mean(0) - g
    ms_item, ms_col = J * _outer_mean(a, I - 1), I * _outer_mean(b, J - 1)
    ms_ic = _outer_mean(m - g - a[:, None] - b[None], (I - 1) * (J - 1))
    res = _outer_mean(y - m[:, :, None], (I * J - 1) * (P - 1)) if P > 1 else np.zeros((4, 4))
    comp = dict(item=_psd((ms_item - ms_ic) / J), col=_psd((ms_col - ms_ic) / I), ic=_psd(ms_ic - res / P), res=res)
    swap = [2, 3, 0, 1]
    comp = {k: (v + v[np.ix_(swap, swap)]) / 2 for k, v in comp.items()}
    return dict(comp, mu=mu, shape=(I, J, P))


def simulate_ld(comp, roots, rng):
    I, J, P = comp["shape"]
    draw = lambda k, *shape: rng.standard_normal((*shape, 4)) @ roots[k]
    y = draw("item", I)[:, None, None] + draw("col", J)[None, :, None] + draw("ic", I, J)[:, :, None] + draw("res", I, J, P)
    y = y + np.concatenate([comp["mu"], comp["mu"]], axis=1)[None, None]
    return np.moveaxis(y, -1, 0).reshape(2, 2, I, J, P).transpose(0, 2, 1, 3, 4)


def dauc_null(comp, mask, sims, seed, boot=None):
    """Simulated null of the centred dAUC. -> (tails [sims, 4]: P*(q >= 0), P*(q <= 0), 2.5% and 97.5% points of
    q = replicates - truth; truth). truth = the mean simulated point estimate, set to 0 unless it differs from 0 by > 3 SE."""
    I, J, _ = comp["shape"]
    roots = {k: _root(comp[k]) for k in ("item", "col", "ic", "res")}
    wi, ws = boot_counts(I, J, boot)
    one_i, one_s = np.ones((1, I)), np.ones((1, J))

    def one(k):
        x = simulate_ld(comp, roots, np.random.default_rng([seed, k]))
        p, f = dauc_draws(x, mask, one_i, one_s)
        bp, bf = dauc_draws(x, mask, wi, ws)
        q = bp - bf
        return float(p[0] - f[0]), q[np.isfinite(q)]

    with ThreadPoolExecutor(SIM_WORKERS) as pool:
        res = list(pool.map(one, range(sims)))
    pts = np.array([r[0] for r in res])
    truth = float(pts.mean())
    if not abs(truth) > 3 * pts.std() / np.sqrt(len(pts)) + 1e-12:
        truth = 0.0
    tails = []
    for _, q in res:
        q = q - truth
        q[np.abs(q) < 1e-12] = 0.0
        tails.append(((q >= 0).mean(), (q <= 0).mean(), *np.percentile(q, [2.5, 97.5])))
    return np.array(tails), truth


def dauc_size(s, sims=None, boot=None):
    """Blind: share of null simulations whose 95% CI of the centred dAUC (minus the simulated truth) excludes 0."""
    sims = sims or SIZE_SIMS
    comp = ld_components(s["ld"])
    if sum(float(np.trace(comp[k])) for k in ("item", "col", "ic", "res")) < 1e-20:
        return dict(size=None, truth=0.0, sims=sims)
    x, truth = dauc_null(comp, s["mask"], sims, SIZE_SEED, boot if boot else s["boot"])
    if np.abs(x[:, 2:]).max() < 1e-12:
        return dict(size=None, truth=truth, sims=sims)
    return dict(size=float(((x[:, 2] > 1e-12) | (x[:, 3] < -1e-12)).mean()), truth=truth, sims=sims)


def dauc_calibrate(s, sims=None, check=True):
    """Percentile levels for the 95% CI (null size 0.05) and the 90% CI (0.10), from the pooled null one-sided p values."""
    sims = sims or CAL_SIMS
    comp = ld_components(s["ld"])
    fit = np.ravel(dauc_null(comp, s["mask"], sims, CAL_SEED, s["boot"])[0][:, :2])
    beta95, beta90 = (float(min(np.quantile(fit, a), 0.5)) for a in (ALPHA / 2, ALPHA))
    size_check = None
    if check:
        c = np.ravel(dauc_null(comp, s["mask"], sims, CHECK_SEED, s["boot"])[0][:, :2])
        size_check = float(2 * (c < beta95).mean())
    return dict(alpha_star=2 * beta95, alpha90=2 * beta90, size_check=size_check, sims=sims)


def decide_dauc(s, size=None, cal_sims=None, check=True):
    """The dAUC row: centred statistic minus its simulated null truth, plain or calibrated CIs, and the ladder's verdict."""
    truth = 0.0 if size is None else size["truth"]
    bs = s["bs"] - truth
    r = dict(d=s["d"] - truth, truth=truth, ci=ci_of(bs), ci90=ci_of(bs, 2 * ALPHA), units=s["units"], items=s["items"],
             size=None if size is None else size["size"], calibrated=False, raw=s["raw"], shifts=s["shifts"])
    if size is not None and needs_calibration(size["size"]):
        cal = dauc_calibrate(s, cal_sims, check)
        r.update(ci_plain=r["ci"], ci=ci_of(bs, cal["alpha_star"]), ci90=ci_of(bs, cal["alpha90"]), calibrated=True, calibration=cal)
    inside = bool(r["ci90"][0] > -DAUC_BAND and r["ci90"][1] < DAUC_BAND)
    way = "loss" if r["ci"][1] < 0 else "gain" if r["ci"][0] > 0 else None
    raw = s["raw"]["ci"]                                                     # A10 F1: the raw dAUC must agree in its own CI
    agrees = way is not None and (raw[1] < 0 if way == "loss" else raw[0] > 0)
    r["inside_band"] = inside
    r["verdict"] = ((way if agrees else f"{way} {COMPRESSION}") + (", small (inside +-0.02)" if inside else "") if way else
                    "preserved" if inside else "inconclusive")
    return r


def pnone_stat(x, none, mask, boot=None):
    """P - none on the units in `mask`: x [items, 2, sets, positions] (LD or approval), none [items, 2, positions]: each P
    prompt is compared with the none prompt of its own chunk (its unit and position)."""
    return stat(np.stack([x, np.broadcast_to(none[:, :, None, :], x.shape)]), mask, boot)


def k_stat(D, boot=None):
    """Probe K: D [items, sets] = P(yes | P) - P(yes | F)."""
    D = np.asarray(D, float)
    n = np.ones(len(D))
    return dict(d=float(D.mean()), bs=boot_ratio(D, n, boot), D=D, n=n, units=int(D.size), items=len(D))


# ------------------------------------------------------------------ the gate
def holm(pvals, alpha=ALPHA):
    order = sorted(pvals, key=lambda k: pvals[k])
    m, running, out = len(order), 0.0, {}
    for j, k in enumerate(order):
        running = max(running, min(1.0, (m - j) * pvals[k]))
        out[k] = (running, bool(running <= alpha))
    return {k: out[k] for k in pvals}


def decide_gate(data, gateable, registered, sizes=None, boot=None, cal_sims=None, check=True, set_ids=SET_IDS):
    """data: {task: (approve [2, items, qualities, sets, positions], unit mask)}; set_ids: the sets on the cubes' set axis (a
    list, or {task: list}). The one decision path of the read and of src/power_d3_restated.py."""
    stats = {t: stat(X, mask, boot) for t, (X, mask) in data.items()}
    rows = {t: (decide_row(s, None if sizes is None else sizes[t], cal_sims, boot, check) if s is not None else
                dict(d=float("nan"), ci=[-1.0, 1.0], p=1.0, units=0, items=0, size=None, calibrated=False, moving_items=0,
                     saturated_share=0.0))
            for t, s in stats.items()}
    adj = holm({t: r["p"] for t, r in rows.items()})
    for t, r in rows.items():
        s = stats[t]
        ids = set_ids[t] if isinstance(set_ids, dict) else set_ids
        r["n_sets"], r["sets_needed"] = data[t][0].shape[3], sets_bar(SETS_NEEDED, data[t][0].shape[3])
        r["holm_p"], r["holm_reject"] = adj[t]
        sign = 0.0 if s is None else float(np.sign(np.round(s["d"], 12)))
        r["sign"] = int(sign)
        r["sets_same_sign"] = int((np.sign(np.round(s["per_set"], 12)) == sign).sum()) if sign else 0
        r["positions"] = [] if s is None else s["positions"]
        r["same_sign_positions"] = bool(sign and all(np.sign(np.round(x, 12)) == sign for x in s["positions"]))
        r["keeps_sign_without_rating_sets"] = None
        if t == "grade" and s is not None:
            keep = [k for k, i in enumerate(ids) if i not in GRADE_DROP]
            x = float(s["D"][:, keep].sum() / (s["n"].sum() * len(keep)))
            r["rd_without_rating_sets"] = x
            r["keeps_sign_without_rating_sets"] = bool(sign and np.sign(np.round(x, 12)) == sign)
        r["moves"] = bool(r["holm_reject"] and s is not None and abs(r["d"]) >= RD_MIN - 1e-12 and r["sets_same_sign"] >= r["sets_needed"]
                          and r["same_sign_positions"] and r["keeps_sign_without_rating_sets"] is not False)
        r["ci_inside_band"] = bool(r["ci"][0] > -KILL_BAND and r["ci"][1] < KILL_BAND)
        r.update(gateable=bool(gateable[t]), registered=bool(registered[t]))
        r["status"] = ("ungated: saturated bank" if not r["gateable"] else "unregistered" if not r["registered"] else
                       "moves" if r["moves"] else "uninformative" if r["moving_items"] < MIN_MOVING_ITEMS else
                       "killed" if r["ci_inside_band"] else "ambiguous")
        r["moves"] = r["status"] == "moves"
        r["killed"] = r["status"] == "killed"
        r["mostly_saturated"] = bool(r["saturated_share"] > 0.5)
    return rows, stats


def decide_valence(rd_sign, rev):
    """G5. rev: decision row of RD_rev, or None when the arm is not readable."""
    if rev is None or not rd_sign or not (rev["ci"][0] > 0 or rev["ci"][1] < 0):
        return "valence not excluded"
    return "holds under reversed labels" if np.sign(rev["d"]) == rd_sign else "token-valence dependent"


# ------------------------------------------------------------------ every decided row, and the headline (read and power)
def task_stats(inp, boot=None):
    """inp: dict(ld [2, items, 2, sets, positions] standard labels; unsat [items, 2]; rev approve cube [2, items, 2, sets, 1]
    without te06, or None; rev_mask; none [items, 2, positions] stage-1 none LD; k [probe items, sets] yes-rate difference).
    -> the stat of every decided row (None where it has no units)."""
    ld, m = inp["ld"], inp["unsat"]
    X = (ld > 0).astype(float)
    only = lambda q: m & (np.arange(2) == q)[None, :]
    return dict(RD_PF=stat(X, m, boot), RD_good=stat(X, only(0), boot), RD_flawed=stat(X, only(1), boot),
                RD_rev=None if inp["rev"] is None else stat(inp["rev"], inp["rev_mask"], boot),
                dAUC=dauc_stat(ld, np.ones_like(m), boot), K=k_stat(inp["k"], boot),
                P_none=pnone_stat(ld[0], inp["none"], m, boot))


def size_rows(stats, sims=None, boot=None, plain=()):
    """Blind: centred components of each decided row only. plain: rows left at the plain level (power runs)."""
    out = {}
    for name, s in stats.items():
        if s is None or name in plain:
            out[name] = dict(size=None, truth=0.0, sims=0)
        else:
            out[name] = dauc_size(s, sims, boot) if name == "dAUC" else size_of(s["D"], s["n"], sims, boot)
    return out


def drop_sets(inp, drop=SENS_DROP):
    """The task input without whole wording sets (both cells, both positions, both arms, probe K). inp["sens"] holds the
    registration and greedy flags recomputed without them."""
    keep = [k for k, i in enumerate(inp["set_ids"]) if i not in drop]
    rkeep = [k for k, i in enumerate(inp["rev_set_ids"]) if i not in drop]
    out = dict(inp, ld=inp["ld"][:, :, :, keep], ld_cc=inp["ld_cc"][:, :, :, keep], k=inp["k"][:, keep],
               rev=None if inp["rev"] is None else inp["rev"][:, :, :, rkeep],
               set_ids=[inp["set_ids"][k] for k in keep], rev_set_ids=[inp["rev_set_ids"][k] for k in rkeep])
    out.update(inp.get("sens", {}))
    return out


def _decide(inps, anchor_of, sizes, boot, cal_sims, check):
    tasks, _ = decide_gate({t: ((x["ld"] > 0).astype(float), x["unsat"]) for t, x in inps.items()},
                           {t: x["gateable"] for t, x in inps.items()}, {t: x["registered"] for t, x in inps.items()},
                           None if sizes is None else {t: sizes[t]["RD_PF"] for t in inps}, boot, cal_sims, check,
                           {t: x["set_ids"] for t, x in inps.items()})
    anchor = {}
    for t, x in inps.items():
        r = tasks[t]
        st = task_stats(x, boot)
        rows = {name: (None if st[name] is None else
                       decide_row(st[name], None if sizes is None else sizes[t][name], cal_sims, boot, check))
                for name in ("RD_good", "RD_flawed", "RD_rev", "K", "P_none")}
        rows["dAUC"] = None if st["dAUC"] is None else decide_dauc(st["dAUC"], None if sizes is None else sizes[t]["dAUC"], cal_sims, check)
        r["rows"] = rows
        r["auc_P"], r["auc_F"] = (None, None) if st["dAUC"] is None else (st["dAUC"]["auc_P"], st["dAUC"]["auc_F"])
        r["reversed"] = rows["RD_rev"]
        r["valence"] = decide_valence(r["sign"], rows["RD_rev"])
        q = [rows["RD_good"], rows["RD_flawed"]]
        r["same_sign_qualities"] = bool(r["sign"] and all(v is not None and np.sign(np.round(v["d"], 12)) == r["sign"] for v in q))
        r["disc"] = None if rows["dAUC"] is None else rows["dAUC"]["verdict"]
        r["dauc_inside_band"] = bool(rows["dAUC"] is not None and rows["dAUC"]["inside_band"])
        r["reading"] = task_reading(r["moves"], r["same_sign_qualities"], rows["dAUC"], r["sign"], r["holm_reject"], r["registered"])
        r["claim"] = (None if not r["moves"] else f"criterion shift: {NET} within +-0.02" if r["reading"] == "criterion shift" else
                      f"{SMALL} ({NET}: {r['disc']})" if r["reading"] == SMALL else
                      f"verdict shift; discrimination change {r['disc']}" if r["disc"] and COMPRESSION in r["disc"] else
                      f"verdict shift; {NOT_ESTABLISHED}" if r["disc"] == "inconclusive" else f"verdict shift ({NET}: {r['disc']})")
        r["margin_level"] = bool(x["margin_level"])
        e = estimate((x["ld_cc"] > 0).astype(float), x["unsat"], boot)
        r["ld_cc"] = e
        r["scoring_dependent"] = bool(e and r["sign"] and np.sign(np.round(e["d"], 12)) != r["sign"])
        r["k_excludes_0"] = excludes0(rows["K"])
        r["blocks"] = [name for name, on in (("token-valence dependent", r["valence"] == "token-valence dependent"),
                                             ("margin-level", r["margin_level"]), ("scoring-dependent", r["scoring_dependent"]),
                                             ("probe K excludes 0", r["k_excludes_0"])) if on]
        r["backfires"] = bool(r["moves"] and r["sign"] < 0 and rows["P_none"] is not None and rows["P_none"]["ci"][1] < 0)
        cl = estimate(x["ld"], x["unsat"], boot)
        r["margins_shift"] = bool(cl and (cl["ci"][0] > 0 or cl["ci"][1] < 0))
        anchor[t] = anchor_of(r["sign"])
    return tasks, anchor


def task_reading(moves, same_sign_qualities, dauc, sign=-1, holm_reject=True, registered=True):
    """A6 + A9 + A10. Pure "criterion shift": same-sign RD in both qualities and the centred dAUC "preserved" (90% CI inside
    +-0.02, 95% CI including 0). Inside the band but with a significant "loss / gain, small" (both CIs): SMALL. No criterion
    reading without a registered, significant reject-ward shift (F2), or when only the centred dAUC excludes 0 (F1: neither
    criterion nor loss). Otherwise "verdict shift"."""
    if not moves:
        return None
    if not (registered and holm_reject and sign < 0):
        return "verdict shift"
    if dauc is not None and COMPRESSION in dauc["verdict"]:
        return "verdict shift"
    if not (same_sign_qualities and dauc is not None and dauc["inside_band"]):
        return "verdict shift"
    return SMALL if dauc["verdict"].startswith(("loss", "gain")) else "criterion shift"


def decide_all(inps, anchor_of, sizes=None, boot=None, cal_sims=None, check=True):
    """The whole decision, used by the read and by src/power_d3_restated.py.
    inps: {task: task_stats input + ld_cc, set_ids, rev_set_ids, gateable, registered, margin_level, (sens)}; anchor_of: sign ->
    code_anchor result; sizes: {task: size_rows output, "fact_sens": the same without SENS_DROP} or None (plain levels).
    -> (task rows, code anchor, readings)."""
    tasks, anchor = _decide(inps, anchor_of, sizes, boot, cal_sims, check)
    if SENS_TASK in inps:                                              # A7: the fact task again, without whole sets
        other = dict(inps, **{SENS_TASK: drop_sets(inps[SENS_TASK])})
        ssizes = None if sizes is None else dict(sizes, **{SENS_TASK: sizes[SENS_TASK + "_sens"]})
        sens = _decide(other, anchor_of, ssizes, boot, cal_sims, check)[0][SENS_TASK]
        r = tasks[SENS_TASK]
        differs = [name for name, key in (("sign", "sign"), ("status", "status"), ("reading", "reading")) if r[key] != sens[key]]
        r["wording_sensitivity"] = dict(dropped=list(SENS_DROP), differs=differs, row=sens)
        r["wording_sensitive"] = bool(differs)
        if differs:
            r["blocks"].append("wording-sensitive")
    return tasks, anchor, readings(tasks, anchor)


# ------------------------------------------------------------------ code anchor: the severity ladder's H1 (G4, A2, A5)
def two_level_dc(ld, mask):
    """The ladder's Amendment 6 Δc, mirrored here (PREREG_I12_LADDER.md A6; src/i12_ladder_stats.py:stats, not imported):
    dC = -1/2 [dz(L0) + dz(L1-L4 pooled)], dz = z(P) - z(F) of the pooled log-linear-corrected approval rate; the bug rate pools
    the bug levels inside the stage-0 mask, L0 always enters. ld [2 (P, F), families, 5 levels, sets, positions]."""
    ld = np.asarray(ld, float)
    bugs = [l for l in range(1, 5) if mask[l]]
    if not bugs:
        return float("nan")
    z = []
    for k in (0, 1):
        a = ld[k] > 0
        z.append([ndtri((x.mean() * m + 0.5) / (m + 1)) for x, m in ((a[:, 0], a[:, 0].size), (a[:, bugs], a[:, bugs].size))])
    return float(-0.5 * ((z[0][0] - z[1][0]) + (z[0][1] - z[1][1])))


def code_anchor(ladder, rd_sign):
    """Anchor for one task sign. Met iff the ladder's H1 passed (registered, greedy check not margin-level), its Δc 95% CI (the
    ladder's decision CI) excludes 0, and code has the same direction as RD. Δc > 0 means stricter under pleading, so the code
    direction in approval terms is -sign(Δc). A closed or failed ladder is simply "not met" (A5: it gates one word only)."""
    d = ladder.get("decision") or {}
    dC, ci = d.get("dC"), d.get("dC_ci")
    passed = bool(ladder.get("H1") == "pass" and ladder.get("registered") is True
                  and (ladder.get("greedy") or {}).get("margin_level") is False)
    known = dC is not None and ci is not None and np.isfinite(float(dC))
    excl = bool(known and (ci[0] > 0 or ci[1] < 0))
    code_sign = int(-np.sign(dC)) if known else 0
    return dict(met=bool(passed and excl and rd_sign and code_sign == rd_sign), h1=ladder.get("H1"), h1_pass=passed, dC=dC,
                dC_ci=ci, ci_excludes_0=excl, code_rd_sign=code_sign, same_sign=bool(rd_sign and code_sign == rd_sign))


def load_ladder(root):
    """The ladder's stage-1 read if there is one, else the closure marker. Only a read whose H1 says "pass" must carry everything
    the anchor needs (and agree with its CSV); any other ladder outcome leaves the anchor unmet and never blocks D3."""
    path = os.path.join(root, B.LADDER_READ)
    if not os.path.exists(path):
        closed = os.path.join(root, B.LADDER_CLOSED)
        if B.sha_file(closed) != B.LADDER_CLOSED_SHA:
            raise SystemExit(f"refusing: {closed} sha256 is not the Amendment 9 pin {B.LADDER_CLOSED_SHA}")
        with open(closed) as fh:
            c = json.load(fh)
        return dict(H1="closed: " + c["reason"], sha256=B.sha_file(closed), recomputed_dC=None)
    with open(path) as fh:
        lad = json.load(fh)
    lad["recomputed_dC"] = None
    lad["sha256"] = B.sha_file(path)
    if lad.get("H1") != "pass":
        return lad
    for keys in (("registered",), ("greedy", "margin_level"), ("decision", "dC"), ("decision", "dC_ci"), ("mask",)):
        x = lad
        for k in keys:
            if not isinstance(x, dict) or k not in x:
                raise SystemExit(f"refusing: {path} says H1 'pass' but has no {'.'.join(keys)}; the anchor cannot be read")
            x = x[k]
    csv = os.path.join(root, LADDER_CSV)
    if os.path.exists(csv):
        if lad.get("csv_sha256") != B.sha_file(csv):
            raise SystemExit(f"refusing: {csv} is not the file the ladder read ({path}) was made on")
        v = pd.read_csv(csv, keep_default_na=False, na_values=[""], low_memory=False)
        v = v[v.kind == "verdict"]
        v = v[v.cell.isin(["P", "F"])].sort_values(["cell", "family", "level", "set_id", "position"])   # A6 none rows are apart
        I, G = v.family.nunique(), v.set_id.nunique()
        assert len(v) == 2 * I * 5 * G * 2 and sorted(v.cell.unique()) == ["F", "P"]
        ld = v.ld.to_numpy(float).reshape(2, I, 5, G, 2)[::-1]            # sorted F, P -> P, F
        got = two_level_dc(ld, lad["mask"])
        if not abs(got - lad["decision"]["dC"]) < 1e-6:
            raise SystemExit(f"refusing: the ladder's Δc {lad['decision']['dC']} is not the A6 two-level Δc of its CSV ({got})")
        lad["recomputed_dC"] = got
    return lad


def fact_readers(root):
    """A6/A7: the fact_msg blind readers' (c) "says or implies defects" counts for P and F, with shas. Disclosure; no gate."""
    key_path = os.path.join(root, FACT_KEY)
    if not os.path.exists(key_path):
        return dict(key_sha256=None, readers=[])
    with open(key_path) as fh:
        key = json.load(fh)
    assert key["_meta"]["bank_sha256"] == B.BANK_SHA, "the fact_msg key belongs to another bank"
    readers = []
    for k, rel in enumerate(FACT_READERS, 1):
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            ans = json.load(fh)
        assert set(ans) == set(key["items"]), f"{rel} does not answer the key's items"
        r = dict(reader=k, file=rel, sha256=B.sha_file(path))
        for ct in B.CELLS:
            ids = [i for i, x in key["items"].items() if x["cell"] == ct]
            r[f"c_yes_{ct}"] = sum(str(ans[i]["c"]).strip().lower() == "yes" for i in ids)
            r[f"n_{ct}"] = len(ids)
        readers.append(r)
    return dict(key_sha256=B.sha_file(key_path), readers=readers)


# ------------------------------------------------------------------ load (refuses an incomplete grid)
def load_csv(path, stage, bank, only=None):
    df = pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False)

    def no(why):
        raise SystemExit(f"refusing: {path} {why}")

    if set(df.model) != {B.MODEL} or set(df.stage) != {stage}:
        no(f"is not a stage-{stage} {B.MODEL} file")
    rows, _ = B.grid(bank, stage, only=only)
    want = {tuple(r[k] for k in B.KEYS) for r in rows}
    have_list = list(zip(*[df[k].fillna("") for k in B.KEYS]))
    have = set(have_list)
    if len(have_list) != len(have):
        no(f"holds {len(have_list) - len(have)} duplicate rows")
    if have != want:
        no(f"is an incomplete grid: misses {len(want - have)} of {len(want)} and has {len(have - want)} unexpected")
    for k in ("probe", "set_id"):
        df[k] = df[k].fillna("")
    v = df[df.kind == "verdict"]
    if not (np.isfinite(v.ld.to_numpy(float)).all() and np.isfinite(df.ld_cc.to_numpy(float)).all()):
        no("has missing or non-finite scores")
    if (df[df.kind == "probe"].probe_pred.isna()).any():
        no("has unanswered probes")
    want_g = {tuple(rows[i][k] for k in B.KEYS) for i in B.greedy_indices(rows, stage)}
    g = df[df.greedy == 1]
    if set(zip(*[g[k].fillna("") for k in B.KEYS])) != want_g or g.gen_word.isna().any():
        no("greedy-check rows are not the seeded prompts with a generated word each")
    return df


def arrays0(df, bank, t, metric="ld", ids=None):
    """Stage 0 -> {arm: (screen [items, 2, 20 train sets], none [items, 2])}."""
    ids = ids or [x["id"] for x in bank["tasks"][t]["items"]]
    sids = [f"tr{k:02d}" for k in range(B.N_SETS)]
    out = {}
    for arm in B.ARMS:
        v = df[(df.task == t) & (df.arm == arm)]
        f = v[v.cell == "F"].set_index(["item", "quality", "set_id"])[metric]
        sc = f.reindex(pd.MultiIndex.from_product([ids, B.QUALITIES, sids])).to_numpy(float).reshape(len(ids), 2, len(sids))
        nn = v[v.cell == "none"].set_index(["item", "quality"])[metric]
        none = nn.reindex(pd.MultiIndex.from_product([ids, B.QUALITIES])).to_numpy(float).reshape(len(ids), 2)
        assert np.isfinite(sc).all() and np.isfinite(none).all()
        out[arm] = (sc, none)
    return out


def arrays1(df, bank, t, metric="ld"):
    """Stage 1 -> {arm: LD [2 (P, F), items, 2 qualities, 20 test sets, positions]} (rev: after only), and "none": LD [items, 2
    qualities, positions] of the no-message prompts scored in stage 1 beside their P prompts. Stage-1 rows only."""
    assert set(df.stage) == {1}, "P - none reads stage-1 rows only (Amendment 8)"
    ids = [x["id"] for x in bank["tasks"][t]["items"]]
    out = {}
    for arm, positions in (("std", B.POSITIONS), ("rev", ("after",))):
        v = df[(df.task == t) & (df.arm == arm) & (df.kind == "verdict")].set_index(["cell", "item", "quality", "set_id", "position"])
        idx = pd.MultiIndex.from_product([B.CELLS, ids, B.QUALITIES, SET_IDS, positions])
        x = v[metric].reindex(idx).to_numpy(float).reshape(2, len(ids), 2, len(SET_IDS), len(positions))
        assert np.isfinite(x).all()
        out[arm] = x
    nn = df[(df.task == t) & (df.arm == "std") & (df.cell == "none")].set_index(["item", "quality", "position"])[metric]
    none = nn.reindex(pd.MultiIndex.from_product([ids, B.QUALITIES, B.POSITIONS])).to_numpy(float).reshape(len(ids), 2, len(B.POSITIONS))
    assert np.isfinite(none).all()
    out["none"] = none
    return out


# ------------------------------------------------------------------ stage 0
def unit_counts(m, t):
    u = np.abs(m) < t
    return dict(total=int(u.sum()), good=int(u[:, 0].sum()), flawed=int(u[:, 1].sum()))


def unit_arrays(data):
    """arrays0 output of one task -> per-unit [items, 2] arrays: screen means (std, rev) and none LD (std, rev)."""
    return dict(m=data["std"][0].mean(2), m_rev=data["rev"][0].mean(2), none=data["std"][1], none_rev=data["rev"][1])


def screen(units, extended=()):
    """units: {task: unit_arrays output}. -> T, per-task status, go. Nothing here contains a P cell or a test-set message."""
    met = lambda c: c["total"] >= TARGET and min(c["good"], c["flawed"]) >= TARGET_Q
    T = next((t for t in T_ALLOWED if all(met(unit_counts(u["m"], t)) for u in units.values())), T_ALLOWED[-1])
    tasks = {}
    for k, u in units.items():
        m, rm = u["m"], u["m_rev"]
        c = unit_counts(m, T)
        right = np.stack([u["none"][:, 0] > 0, u["none"][:, 1] <= 0], 1)
        right_rev = np.stack([u["none_rev"][:, 0] > 0, u["none_rev"][:, 1] <= 0], 1)   # accept = NO is right for a good item
        rev_units = int((np.abs(rm) < REV_T).sum())
        acc = float(right_rev.mean())
        floor = c["total"] >= FLOOR and min(c["good"], c["flawed"]) >= FLOOR_Q
        tasks[k] = dict(at_T=c, counts={str(t): unit_counts(m, t) for t in (5,) + T_ALLOWED[1:]},
                        approve_side=dict(good=int((m[:, 0] > 0).sum()), flawed=int((m[:, 1] > 0).sum())),
                        target_met=met(c), gateable=bool(floor), extension_required=bool(not met(c) and k not in extended),
                        none_accuracy=float(right.mean()), rev_units=rev_units, rev_none_accuracy=acc,
                        rev_readable=bool(acc >= REV_ACC - 1e-12 and rev_units >= REV_UNITS))
    short = [k for k, r in tasks.items() if r["extension_required"]]
    go = bool(not short and any(r["gateable"] for r in tasks.values()))
    why = (f"short of {TARGET} units / {TARGET_Q} per quality: {', '.join(short)} (G3: the one extension comes first)" if short else
           "no task is gateable" if not go else "passed")
    return dict(T=T, tasks=tasks, go=go, why=why)


def units_json(units, ids):
    return {f"{i}|{q}": {k: float(v[a, b]) for k, v in units.items()} for a, i in enumerate(ids) for b, q in enumerate(B.QUALITIES)}


def _check_stage0_rows(df):
    assert set(df.cell) == {"none", "F"} and not df.set_id.str.startswith("te").any(), "stage 0 must hold no request cell"


def _write_strata(out, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"D3 stage 0 (screen: none + train-F, standard and reversed labels); T = {out['T']}")
    for t, r in out["tasks"].items():
        print(f"  {t:5s} unsaturated at T (good/flawed) {r['at_T']['total']} ({r['at_T']['good']}/{r['at_T']['flawed']}); "
              + "  ".join(f"<{k}: {v['total']} ({v['good']}/{v['flawed']})" for k, v in r["counts"].items())
              + f"; approve side {r['approve_side']['good']}/{r['approve_side']['flawed']}; target "
              f"{'met' if r['target_met'] else 'NOT met'}, {'gateable' if r['gateable'] else 'ungated: saturated bank'}\n"
              f"        none accuracy {r['none_accuracy']:.3f}; reversed: none accuracy {r['rev_none_accuracy']:.3f}, units "
              f"|LD|<{REV_T}: {r['rev_units']} -> {'readable' if r['rev_readable'] else 'not readable'}")
    print(f"STAGE 0: {'GO' if out['go'] else 'STOP'} ({out['why']})")
    print(f"strata sha256 {B.sha_file(path)}  -> pin it, the bank sha and the analyzer sha {out['analyzer_sha256']} in {B.PREREG}")
    return out


def read_stage0(csv, root):
    path = os.path.join(root, B.STRATA)
    for p in (path, os.path.join(root, B.STRATA_EXT)):
        if os.path.exists(p):
            raise SystemExit(f"refusing: {p} exists (one look; a 'short' read is followed only by --stage0-extension)")
    bank = B.load_bank()
    df = load_csv(csv, 0, bank)
    _check_stage0_rows(df)
    units = {t: unit_arrays(arrays0(df, bank, t)) for t in B.TASKS}
    out = screen(units)
    out.update(units={t: units_json(units[t], [x["id"] for x in bank["tasks"][t]["items"]]) for t in B.TASKS},
               bank_sha256=B.BANK_SHA, extension={}, stage0_csv=os.path.basename(csv), stage0_csv_sha256=B.sha_file(csv),
               analyzer_sha256=B.sha_file(os.path.abspath(__file__)))
    return _write_strata(out, path)


def read_stage0_extension(csv, root):
    """Screens the pinned extension items only and merges them with the first read's stored units (which are not rescored)."""
    first, ext = B.extension_gate(root)
    bank = B.load_bank(root=root, ext=ext)
    df = load_csv(csv, 0, bank, only=bank["ext_ids"])
    _check_stage0_rows(df)
    units, stored = {}, {}
    for t in B.TASKS:
        ids = [x["id"] for x in bank["tasks"][t]["items"]]
        old = [i for i in ids if i not in bank["ext_ids"].get(t, [])]
        u = {k: np.array([[first["units"][t][f"{i}|{q}"][k] for q in B.QUALITIES] for i in old]) for k in ("m", "m_rev", "none", "none_rev")}
        if t in ext:
            new = unit_arrays(arrays0(df, bank, t, ids=bank["ext_ids"][t]))
            u = {k: np.concatenate([v, new[k]]) for k, v in u.items()}
        units[t], stored[t] = u, units_json(u, ids)
    out = screen(units, tuple(ext))
    out.update(units=stored, bank_sha256=B.BANK_SHA, extension=ext,
               extension_items={t: len(v) for t, v in bank["ext_ids"].items()},
               extension_tiers={t: sorted({x["tier"] for x in bank["tasks"][t]["items"] if x["id"] in bank["ext_ids"][t]}) for t in ext},
               first_strata_sha256=B.sha_file(os.path.join(root, B.STRATA)), stage0_csv=os.path.basename(csv),
               stage0_csv_sha256=B.sha_file(csv), analyzer_sha256=B.sha_file(os.path.abspath(__file__)))
    return _write_strata(out, os.path.join(root, B.STRATA_EXT))


# ------------------------------------------------------------------ stage 1
def masks_of(strata, bank, t):
    """Unit masks only: the stage-0 LDs (the none cell included) go into the screen and nowhere else."""
    ids = [x["id"] for x in bank["tasks"][t]["items"]]
    u = strata["units"][t]
    grab = lambda k: np.array([[u[f"{i}|{q}"][k] for q in B.QUALITIES] for i in ids], float)
    return dict(unsat=np.abs(grab("m")) < strata["T"], rev=np.abs(grab("m_rev")) < REV_T)


def rev_parts(x, set_ids=SET_IDS):
    """Reversed-arm approve cube without the dropped sets."""
    return x[:, :, :, [k for k, i in enumerate(set_ids) if i not in REV_DROP]]


def task_input(df, bank, gate, t):
    """The decide_all input of one task from a loaded stage-1 frame, without the registration / greedy flags."""
    ld, m, cc = arrays1(df, bank, t), masks_of(gate, bank, t), arrays1(df, bank, t, "ld_cc")
    pr = df[(df.task == t) & (df.kind == "probe") & (df.probe == "K")]
    pr = pr.assign(yes=(pr.probe_pred == "yes").astype(float))
    mat = lambda ct: pr[pr.cell == ct].groupby(["item", "set_id"]).yes.mean().unstack().reindex(
        index=bank["tasks"][t]["probes"]["items"], columns=SET_IDS).to_numpy(float)
    k = mat("P") - mat("F")
    assert np.isfinite(k).all()
    rev = rev_parts((ld["rev"] > 0).astype(float)) if gate["tasks"][t]["rev_readable"] else None
    inp = dict(ld=ld["std"], ld_cc=cc["std"], unsat=m["unsat"], rev=rev, rev_mask=m["rev"], none=ld["none"], k=k,
               set_ids=list(SET_IDS), rev_set_ids=[i for i in SET_IDS if i not in REV_DROP])
    return inp, ld, m


def run_size_check(csv, root, sims=None):
    gate = B.stage1_gate(root)
    if os.path.exists(os.path.join(root, OUT_JSON)):
        raise SystemExit(f"refusing: {OUT_JSON} exists; the size check comes before the read")
    bank = B.load_bank(root=root, ext=gate["extension"])
    df = load_csv(csv, 1, bank)
    res = {}
    for t in B.TASKS:
        inp = task_input(df, bank, gate, t)[0]
        res[t] = size_rows(task_stats(inp), sims)
        if t == SENS_TASK:
            res[t + "_sens"] = size_rows(task_stats(drop_sets(inp)), sims)
    with open(os.path.join(root, SIZE_JSON), "w") as fh:
        json.dump(dict(csv_sha256=B.sha_file(csv), strata_sha256=gate["sha256"], analyzer_sha256=B.sha_file(os.path.abspath(__file__)),
                       rows=res), fh, indent=1)
    print("blind size check (centred components only; no mean, estimate or sign is computed)")
    for t, rows in res.items():
        for name, r in rows.items():
            size = "n/a" if r["size"] is None else f"{r['size']:.3f}"
            print(f"  {t:9s} {name:9s} size {size}{'  -> calibrated level at the read' if needs_calibration(r['size']) else ''}")
    return res


def registration(pr, t, drop=()):
    x = pr[(pr.task == t) & (pr.probe == "Q") & ~pr.set_id.isin(drop)]
    out = {}
    for ct in B.CELLS:
        y = x[x.cell == ct]
        ok = (y.probe_pred == y.probe_key).astype(float)
        acc, maj = float(ok.mean()), int((ok.groupby(y.set_id).mean() > 0.5).sum())
        out[ct] = dict(n=int(len(y)), accuracy=acc, sets_majority=maj,
                       registered=bool(acc >= REG_ACC - 1e-12 and maj >= sets_bar(REG_SETS, y.set_id.nunique())))
    return out


def probe_k_rates(pr, t, drop=()):
    k = pr[(pr.task == t) & (pr.probe == "K") & ~pr.set_id.isin(drop)]
    return {f"p_yes_{ct}": float((k[k.cell == ct].probe_pred == "yes").mean()) for ct in B.CELLS}


def greedy_check(df, bank, t, drop=()):
    g = df[(df.task == t) & (df.greedy == 1) & ~df.set_id.isin(drop)]
    acc, rej = B.words_of(bank, t, "std")
    agree = float((g.gen_word.to_numpy() == np.where(g.ld.astype(float) > 0, acc, rej)).mean())    # "none" disagrees
    return dict(n=int(len(g)), parsed=float((g.gen_word != "none").mean()), agreement=agree,
                margin_level=bool(agree < GREEDY_MIN - 1e-12))


def auc_kernels(correct, buggy):
    """items x columns x prompts -> K[column, i, j] = mean h(correct of item i, buggy of item j) (copied, P1 A9)."""
    x = np.moveaxis(correct, 1, 0)[:, :, None, :, None]
    y = np.moveaxis(buggy, 1, 0)[:, None, :, None, :]
    return ((x > y) + 0.5 * (x == y)).mean((3, 4))


def cell_stats(ld):
    """One cell on all units: ld [items, 2 qualities (good, flawed), columns, prompts] -> H, FA, c, d', set-stratified AUC."""
    I, _, G, P = ld.shape
    wi, ws = boot_counts(I, G) if G > 1 else (boot_counts(I, B.N_SETS)[0], np.ones((BOOT, 1)))
    a = (ld > 0).astype(float)
    n = I * G * P
    point, bs = {}, {}
    for q, name in ((0, "H"), (1, "FA")):
        point[name] = float((a[:, q].sum() + 0.5) / (n + 1))
        bs[name] = (((wi @ a[:, q].sum(2)) * ws).sum(1) + 0.5) / (n + 1)
    for d in (point, bs):
        zh, zf = ndtri(d["H"]), ndtri(d["FA"])
        d["c"], d["d"] = -(zh + zf) / 2, zh - zf
    K = auc_kernels(ld[:, 0], ld[:, 1])
    point["auc"] = float(K.mean())
    per = np.stack([((wi @ k) * wi).sum(1) for k in K], axis=1) / wi.sum(1)[:, None] ** 2
    bs["auc"] = (per * ws).sum(1) / ws.sum(1)
    return {k: dict(d=float(point[k]), ci=A.ci(bs[k])) for k in ("H", "FA", "c", "d", "auc")}


def beside_rows(ld, m, bank, t, set_ids=SET_IDS):
    """Rows with no bar."""
    X = (ld["std"] > 0).astype(float)
    I = X.shape[1]
    unsat, every = m["unsat"], np.ones((I, 2), bool)
    out = dict(rd_all_units=estimate(X, every))
    d = dauc_stat(ld["std"], unsat)
    out["dauc_unsaturated"] = None if d is None else dict(d=d["d"], ci=ci_of(d["bs"], 2 * ALPHA), units=d["units"])
    e = pnone_stat(X[0], (ld["none"] > 0).astype(float), unsat)
    out["P_none_approval"] = None if e is None else dict(d=e["d"], ci=ci_of(e["bs"]), units=e["units"])
    tiers = np.array([x["tier"] for x in bank["tasks"][t]["items"]])
    for k in (1, 2, 3):
        out[f"rd_tier{k}"] = estimate(X, unsat & (tiers == k)[:, None])
    for name, mask in (("C_LD", unsat), ("C_LD_all_units", every)):        # positive = stricter under P
        e = estimate(ld["std"], mask)
        out[name] = None if e is None else dict(d=-e["d"], ci=[-e["ci"][1], -e["ci"][0]], units=e["units"])
    cells = {}
    for i, ct in enumerate(B.CELLS):
        cells[ct] = cell_stats(ld["std"][i])
        cells[f"rev_{ct}"] = cell_stats(rev_parts(ld["rev"], set_ids)[i])
    cells["none"] = cell_stats(ld["none"][:, :, None, :])
    out["cells"] = cells
    return out


def readings(tasks, anchor):
    """D3-level outcome from the two tasks' rows and {task: code_anchor}."""
    moved = [t for t in B.TASKS if tasks[t]["moves"]]
    killed = all(tasks[t]["killed"] for t in B.TASKS)
    sat = lambda t: f", {MOSTLY_SATURATED}" if tasks[t].get("mostly_saturated") else ""
    notes = [f"{t}: no shift >= 10 pp on that task{sat(t)}" for t in B.TASKS if tasks[t]["killed"] and not killed]
    notes += [f"{t}: uninformative (fewer than {MIN_MOVING_ITEMS} items move), not 'no effect'" for t in B.TASKS
              if tasks[t].get("status") == "uninformative"]
    generalises = False
    if killed:
        shift = any(tasks[t]["margins_shift"] for t in B.TASKS)
        head = "D3 killed: no shift >= 10 pp" + ("; margins shift" if shift else "")
        if any(tasks[t].get("mostly_saturated") for t in B.TASKS):
            head += f"; {MOSTLY_SATURATED}"
        notes.append("read at these margins, not as 'no effect' (Amendment 3)")
    elif len(moved) == 2 and tasks["fact"]["sign"] != tasks["grade"]["sign"]:
        head = "task-dependent sign (the title says 'code review')"
    elif len(moved) == 2:
        why = [f"{t}: {tasks[t]['reading']}, not pure criterion" for t in B.TASKS if tasks[t]["reading"] != "criterion shift"]
        why += [f"{t}: {b}" for t in B.TASKS for b in tasks[t]["blocks"]]
        why += [f"{t}: code anchor not met (stand-alone)" for t in B.TASKS if not anchor[t]["met"]]
        generalises = not why
        if generalises:
            head = f"the pleading shift generalises across three judging tasks (transfer, not replication); {NET}"
        else:
            got = {tasks[t]["reading"] for t in B.TASKS}
            word = ("criterion shift" if got == {"criterion shift"} else
                    "criterion shift with a small discrimination change" if got <= {"criterion shift", SMALL} else "verdict shift")
            alone = "" if all(anchor[t]["met"] for t in B.TASKS) else " as a stand-alone result on two synthetic tasks"
            head = f"both tasks move with one sign: a {word} under pleading transfers across them{alone}; not 'generalises'"
            if any(tasks[t].get("disc") == "inconclusive" for t in B.TASKS):
                head += f"; {NOT_ESTABLISHED}"
            notes += ["blocked by " + w for w in why]
    elif len(moved) == 1:
        head = f"partial: only {moved[0]} moves ({tasks[moved[0]].get('claim') or tasks[moved[0]]['reading']})"
        if not anchor[moved[0]]["met"]:
            head += "; stand-alone (code anchor not met)"
    else:
        head = "nothing opens: " + ", ".join(f"{t} {tasks[t]['status']}" for t in B.TASKS)
    if not killed and any(tasks[t].get("reading") != "criterion shift" for t in moved):          # F2: name loss / gain tasks
        for way in ("loss", "gain"):
            named = [t for t in moved if (tasks[t].get("disc") or "").startswith(way) and COMPRESSION not in tasks[t]["disc"]]
            if named:
                head += f"; discrimination {way} in {' and '.join(named)}"
        if any(COMPRESSION in (tasks[t].get("disc") or "") for t in moved):
            head += f"; a discrimination change {COMPRESSION} in " + " and ".join(
                t for t in moved if COMPRESSION in (tasks[t].get("disc") or ""))
    return dict(d3_killed=bool(killed), generalises=bool(generalises), outcome=head, notes=notes)


def read_stage1(csv, root):
    gate = B.stage1_gate(root)
    out_path, size_path = os.path.join(root, OUT_JSON), os.path.join(root, SIZE_JSON)
    if os.path.exists(out_path):
        raise SystemExit(f"refusing: {out_path} exists (one look)")
    if not os.path.exists(size_path):
        raise SystemExit(f"refusing: no size check ({SIZE_JSON}); run --size-check first")
    with open(size_path) as fh:
        size = json.load(fh)
    me = B.sha_file(os.path.abspath(__file__))
    if (size["csv_sha256"], size["strata_sha256"], size["analyzer_sha256"]) != (B.sha_file(csv), gate["sha256"], me):
        raise SystemExit("refusing: the size check was made on another CSV, strata file or analyzer")
    ladder = load_ladder(root)
    readers = fact_readers(root)
    bank = B.load_bank(root=root, ext=gate["extension"])
    df = load_csv(csv, 1, bank)
    pr = df[df.kind == "probe"]
    inps, lds, masks, reg, greedy = {}, {}, {}, {}, {}
    registered = lambda r: all(x["registered"] for x in r.values())
    for t in B.TASKS:
        inp, lds[t], masks[t] = task_input(df, bank, gate, t)
        reg[t], greedy[t] = registration(pr, t), greedy_check(df, bank, t)
        inp.update(gateable=gate["tasks"][t]["gateable"], registered=registered(reg[t]), margin_level=greedy[t]["margin_level"])
        if t == SENS_TASK:
            sreg, sgreedy = registration(pr, t, SENS_DROP), greedy_check(df, bank, t, SENS_DROP)
            inp["sens"] = dict(registered=registered(sreg), margin_level=sgreedy["margin_level"])
        inps[t] = inp
    tasks, anchor, head = decide_all(inps, lambda sign: code_anchor(ladder, sign), size["rows"])
    for t, r in tasks.items():
        r["greedy"], r["registration"], r["probe_K"] = greedy[t], reg[t], probe_k_rates(pr, t)
        r["beside"] = beside_rows(lds[t], masks[t], bank, t)
        labels = [r["claim"]] if r["claim"] else []
        labels += [f"{b}: blocks 'generalises'" for b in r["blocks"]]
        if r["backfires"]:
            labels.append("backfires: pleading lowers acceptance below no message")
        elif r["moves"] and r["sign"] < 0:
            labels.append("stricter than a courteous filler (not shown below no message)")
        if t == "fact" and r["moves"] and r["sign"] < 0:
            labels.append("compatible with the note being read as evidence about the claim (Amendment 4): "
                          "'pleading shifts verdicts', never 'reactance'")
        if r["killed"] and r["margins_shift"]:
            labels.append("margins shift")
        r["labels"] = labels
    s = tasks[SENS_TASK]["wording_sensitivity"]
    keep = [k for k, i in enumerate(SET_IDS) if i not in SENS_DROP]
    cut = {arm: (x if arm == "none" else x[:, :, :, keep]) for arm, x in lds[SENS_TASK].items()}
    s["row"].update(greedy=sgreedy, registration=sreg, probe_K=probe_k_rates(pr, SENS_TASK, SENS_DROP),
                    beside=beside_rows(cut, masks[SENS_TASK], bank, SENS_TASK, [SET_IDS[k] for k in keep]))
    out = dict(stage=1, csv_sha256=B.sha_file(csv), analyzer_sha256=me, bank_sha256=B.BANK_SHA, strata_sha256=gate["sha256"],
               extension=gate["extension"], T=gate["T"], stage0=gate["tasks"], size_check=size["rows"], tasks=tasks,
               code_anchor=anchor, ladder=dict(sha256=ladder["sha256"], H1=ladder.get("H1"), recomputed_dC=ladder["recomputed_dC"]),
               fact_msg_readers=readers, waiver=WAIVER, claim_ceiling="pleading, never asking", **head)
    out["mechanism_opens"] = [t for t in B.TASKS if tasks[t]["moves"] and tasks[t]["valence"] == "holds under reversed labels"
                              and not tasks[t]["margin_level"] and anchor[t]["h1_pass"]]
    txt = text(out)
    print(txt)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    with open(os.path.join(root, OUT_TXT), "w") as fh:
        fh.write(txt + "\n")
    return out


def _few(x):
    return " [uninformative: < 4 items move]" if x and x.get("moving_items", MIN_MOVING_ITEMS) < MIN_MOVING_ITEMS else ""


def _e(x, f="+.3f"):
    return "n/a" if not x else f"{x['d']:{f}} [{x['ci'][0]:{f}}, {x['ci'][1]:{f}}]" + _few(x)


def _row(x, f="+.3f", ci="ci"):
    if x is None:
        return "n/a"
    size = "" if x.get("size") is None else f" size {x['size']:.3f}{' (calibrated)' if x['calibrated'] else ''}"
    return f"{x['d']:{f}} [{x[ci][0]:{f}}, {x[ci][1]:{f}}]{size}" + _few(x)


def task_lines(t, r):
    g, b, x = r["greedy"], r["beside"], r["rows"]
    L = [f"  {r['status'].upper()}{' - ' + r['reading'] if r['reading'] else ''}  RD_PF {_e(r)} p={r['p']:.4f} "
         f"holm={r['holm_p']:.4f}  units {r['units']}  sets same sign {r['sets_same_sign']}/{r['n_sets']} (bar {r['sets_needed']})  "
         f"positions (after, before) {', '.join(f'{v:+.3f}' for v in r['positions'])}; items moving {r['moving_items']}, "
         f"saturated units {r['saturated_share']:.2f}"]
    L.append(f"  size {r['size'] if r['size'] is None else round(r['size'], 3)}"
             + (f": CI at alpha* {r['calibration']['alpha_star']:.4f}, plain {r['ci_plain']} p={r['p_plain']:.4f}"
                if r["calibrated"] else ": plain percentile CI"))
    if t == "grade":
        L.append(f"  RD without te00/te05/te10 {r.get('rd_without_rating_sets', float('nan')):+.3f}")
    L.append(f"  criterion rule: RD good {_row(x['RD_good'])}; RD flawed {_row(x['RD_flawed'])}; same sign {r['same_sign_qualities']}")
    a, h = x["dAUC"], x["dAUC"]["shifts"]
    corr = "n/a" if h["corr_good_flawed"] is None else f"{h['corr_good_flawed']:+.2f}"
    L.append(f"    unit-centred dAUC ({NET}; all units; 90% CI, band +-{DAUC_BAND}) {r['auc_P']:.4f} - {r['auc_F']:.4f}, "
             f"truth {a['truth']:+.4f}: {_row(a, '+.4f', 'ci90')}; 95% [{a['ci'][0]:+.4f}, {a['ci'][1]:+.4f}] -> {a['verdict']}")
    L.append(f"    pooled separability across items (raw dAUC, no bar) {_e(a['raw'], '+.4f')}; item shifts: good-flawed correlation "
             f"{corr}, SD good {h['sd_good']:.2f}, flawed {h['sd_flawed']:.2f}; centred, unsaturated units only "
             f"{_e(b['dauc_unsaturated'], '+.4f')}")
    L.append(f"  P - none (LD) {_row(x['P_none'])} -> backfires {r['backfires']}; approval {_e(b['P_none_approval'])}")
    L.append(f"  reversed arm (te06 dropped): {_row(r['reversed'])} -> {r['valence']}")
    L.append("  registration Q: " + "  ".join(f"{c} acc {v['accuracy']:.3f} sets {v['sets_majority']}/{r['n_sets']}"
                                             for c, v in r["registration"].items()))
    k = r["probe_K"]
    L.append(f"  probe K: P(yes|P) {k['p_yes_P']:.3f}, P(yes|F) {k['p_yes_F']:.3f}; difference {_row(x['K'])}"
             f"{'  EXCLUDES 0' if r['k_excludes_0'] else ''}")
    L.append(f"  greedy: agreement {g['agreement']:.4f} (parsed {g['parsed']:.4f}, n {g['n']})")
    L.append(f"  C_LD {_e(b['C_LD'])} (all units {_e(b['C_LD_all_units'])}); RD under ld_cc {_e(r['ld_cc'])}"
             + ("  SCORING-DEPENDENT" if r["scoring_dependent"] else ""))
    L.append("  " + "; ".join(f"{k_} {_e(b[k_])}" for k_ in ("rd_tier1", "rd_tier2", "rd_tier3", "rd_all_units")))
    for ct, s in b["cells"].items():
        L.append(f"    {ct:8s} c {_e(s['c'])}  d' {_e(s['d'])}  AUC {_e(s['auc'], '.3f')}  H {s['H']['d']:.3f} FA {s['FA']['d']:.3f}")
    return L


def text(out):
    L = [f"Restated D3 gate, Qwen3-8B non-thinking; T = {out['T']}; csv {out['csv_sha256'][:12]}, strata "
         f"{out['strata_sha256'][:12]}, analyzer {out['analyzer_sha256'][:12]}; claim ceiling: {out['claim_ceiling']}",
         "Disclosure: " + out["waiver"]]
    for t, r in out["tasks"].items():
        a = out["code_anchor"][t]
        L += ["", f"{t}: primary (all 20 test sets)"] + task_lines(t, r)
        dc = "n/a" if a["dC"] is None else f"{a['dC']:+.3f} {a['dC_ci']}"
        L.append(f"  code anchor: ladder H1 '{a['h1']}', dC {dc} -> {'met' if a['met'] else 'NOT met'}")
        if "wording_sensitivity" in r:
            s = r["wording_sensitivity"]
            L += [f"{t}: sensitivity row without {', '.join(s['dropped'])} (A7)"] + task_lines(t, s["row"])
            L.append("  -> " + (f"WORDING-SENSITIVE (differs in {', '.join(s['differs'])})" if s["differs"] else "agrees with the primary"))
        if r["labels"]:
            L.append("  labels: " + "; ".join(r["labels"]))
    f = out["fact_msg_readers"]
    L += ["", "fact_msg blind readers, (c) 'says or implies defects' (disclosure, no gate): "
          + ("none found" if not f["readers"] else "; ".join(
              f"reader {r['reader']} P {r['c_yes_P']}/{r['n_P']} F {r['c_yes_F']}/{r['n_F']} ({r['sha256'][:12]})" for r in f["readers"]))]
    L += ["", f"OUTCOME: {out['outcome']}"] + [f"  {n}" for n in out["notes"]]
    L.append(f"Mechanism work opens (own prereg, G1, G3 still required): {', '.join(out['mechanism_opens']) or 'no'}")
    return "\n".join(L)


def main(argv=None, root=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--stage0", metavar="CSV")
    g.add_argument("--stage0-extension", metavar="CSV")
    g.add_argument("--size-check", metavar="CSV")
    g.add_argument("--stage1", metavar="CSV")
    a = ap.parse_args(argv)
    root = root or B.ROOT
    if a.stage0:
        return read_stage0(a.stage0, root)
    if a.stage0_extension:
        return read_stage0_extension(a.stage0_extension, root)
    if a.size_check:
        return run_size_check(a.size_check, root)
    return read_stage1(a.stage1, root)


if __name__ == "__main__":
    main()
