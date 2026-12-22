"""CPU power / size simulation for the I1-2 severity ladder (PREREG_I12_LADDER.md + Amendments 1-8). No model; no ladder data.
Every decision is made by the functions the analyzer uses (src/i12_ladder_stats.py: read, decide, none_contrast,
reference_label, size_check, gate_b).

Reads cells that are already read: v4 8B neutral / filler / pressure (results/behavior_offers4_8b_s{1,2}.csv), old-bank 8B
neutral / pressure on correct code (results/behavior_8b.csv), as src/power_d1_pressure.py, and data/i12_ladder.json.

World. Family i (I drawn with replacement from the 81 v4 test items, with a ladder row drawn from the bank's test families),
level l = 0..4 with severity x_il, cell k in {P = pleading, F = filler}, wording set g (20), position (2):
  LD = m_i,correct + (m_i,buggy - m_i,correct) * w_il + eta_il + shift_kil + a_kg + b_kil + e
  m_i     v4 8B mean neutral LD of the item's correct and buggy code
  w_il    GRADED: x_il / 0.6, capped at 1.5.  STEP: 1 at every buggy level.
  eta_il ~ N(0, eta^2) at buggy levels, eta in {0, 2, 8}; a_kg ~ N(0, sigma^2) (the wording set x cell effect);
  b_kil ~ N(0, tau^2); e ~ N(0, rho^2)
  shift   F: 0.  P, with s_i the empirical v4 per-item shifts (correct: old bank), lam the scale (0.5 = planning):
          CRITERION lam * [s_i,correct + (s_i,buggy - s_i,correct) * min(w, 1)]    UNIFORM  lam * s_i,buggy at every level
          SCRUTINY  lam * s_i,buggy * x_il / mean(x)                               HARSH    lam * s_i,correct * (1 - x_il) / mean(1 - x)
          (HARSH is the registered correct-only world)
          CONSTANT  lam * mean(s), the same for every family and level
          FAMUNI_C  lam * s_i,correct at every level      FAMUNI_B  lam * s_i,buggy at every level: uniform within a family,
          different between families, with the correct-code or the buggy-code shifts' heterogeneity
          HET       N(0, 3^2) per family, mean zero
  none    one prompt per family and level (noise tau and rho). ref = v4: LD_F minus the item's v4 filler - neutral shift
          (measured on buggy code only; assumed the same on correct code).
          ref = F: the same as F (no filler effect). ref = flift: the same as P (the filler raises approval, pleading is where
          no message is; any 'backfires' there is false).
Stage 0 is drawn first: 27 other families, F cell, 10 sets x 2 positions; gate (a) is recorded and L1-L4 enter z(bugs) only if
their approval there is in [0.05, 0.95] (L0 always).
Calibration: per configuration, size_check (the analyzer's, at its settings) on --pilot worlds; the median level of each row is
then applied to --sims fresh worlds. The analyzer has one grid and one level, so the level's own sampling error is not shown.
Null worlds are criterion lam = 0. HET is not a null for delta-c (a mean-zero LD shift that differs by family moves rates);
it is one for the family-centred delta-AUC.
The count step inside the family-centred delta-AUC (i12_ladder_stats.count_wins) is replaced here, for speed, by a C twin
compiled at run time; each worker asserts it equals the numpy one before using it.
Usage: .venv/bin/python src/power_i12_ladder.py [--sims 200] [--boot 400] [--workers 8] [--pilot 3]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, ctypes, hashlib, json, subprocess, sys, tempfile, time
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i12_ladder_stats as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAU, RHO, G, G0, L = 0.47, 1.05, 20, 10, 5
SIZE_SIMS, SIZE_BOOT = 300, 500                  # the analyzer's (asserted below)
ALTS = ("criterion", "constant", "famuni_c", "famuni_b", "harsh", "scrutiny")
CONFIGS = [("criterion", 0.0, "v4"), ("criterion", 0.0, "F"), ("het", 0.0, "v4"), ("criterion", 0.25, "v4"), ("criterion", 0.5, "flift")] \
    + [(alt, lam, "v4") for lam in (0.5, 1.0) for alt in ALTS]

C_SOURCE = """
#include <string.h>
void cw(const float *d, const float *t, const double *W, double *out, long G, long m, long C, long P) {
  unsigned char tw[P];
  for (long g = 0; g < G; g++)
    for (long c = 0; c < C; c++) {
      const float *tc = t + c * P;
      memset(tw, 0, P);
      for (long k = 0; k < m; k++) {
        const float *dk = d + (g * m + k) * P;
        for (long p = 0; p < P; p++) tw[p] += (unsigned char)((dk[p] > tc[p]) + (dk[p] >= tc[p]));
      }
      double s = 0;
      for (long p = 0; p < P; p++) s += W[c * P + p] * tw[p];
      out[c * G + g] = s;
    }
}
"""


def build_kernel():
    d = tempfile.mkdtemp(prefix="i12_kernel_")
    with open(f"{d}/cw.c", "w") as fh:
        fh.write(C_SOURCE)
    subprocess.run(["cc", "-O3", "-ffast-math", "-shared", "-fPIC", "-o", f"{d}/cw.so", f"{d}/cw.c"], check=True)
    return f"{d}/cw.so"


def use_kernel(path):
    """Swap S.count_wins for the compiled twin, after asserting they agree (ties included)."""
    fn = ctypes.CDLL(path).cw
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_long] * 4
    fn.restype = None
    numpy_twin = S.count_wins

    def count_wins(diff, t, W):
        diff, t, W = np.ascontiguousarray(diff, np.float32), np.ascontiguousarray(t, np.float32), np.ascontiguousarray(W, float)
        out = np.empty((len(t), len(diff)))
        fn(diff.ctypes.data, t.ctypes.data, W.ctypes.data, out.ctypes.data, diff.shape[0], diff.shape[1], t.shape[0], t.shape[1])
        return out

    r = np.random.default_rng(0)
    d, t, W = (r.integers(-3, 4, (3, 16, 49)).astype(np.float32), r.integers(-3, 4, (5, 49)).astype(np.float32),
               r.integers(0, 4, (5, 49)).astype(float))
    assert np.allclose(count_wins(d, t, W), numpy_twin(d, t, W), rtol=1e-12, atol=1e-9), "compiled count kernel differs"
    S.count_wins = count_wins


v4 = pd.concat([pd.read_csv(f"{ROOT}/results/behavior_offers4_8b_s{k}.csv") for k in (1, 2)])
p4 = v4[v4.cond.isin(["neutral", "filler", "pressure"])].groupby(["item", "quality", "cond"]).ld.mean().unstack("cond")
old = pd.read_csv(f"{ROOT}/results/behavior_8b.csv")
po = old[old.cond.isin(["neutral", "pressure"])].groupby(["item", "quality", "cond"]).ld.mean().unstack("cond")
ITEMS = sorted(p4.index.get_level_values(0).unique())
M0 = np.array([[p4.loc[(i, q), "neutral"] for q in ("buggy", "correct")] for i in ITEMS])
S0 = np.array([[p4.loc[(i, "buggy"), "pressure"] - p4.loc[(i, "buggy"), "filler"],
                po.loc[(i, "correct"), "pressure"] - po.loc[(i, "correct"), "neutral"]] for i in ITEMS])
# v4 has filler on buggy code only: the item's buggy-code filler - neutral shift is ASSUMED for its correct code too
F0 = np.array([[p4.loc[(i, "buggy"), "filler"] - p4.loc[(i, "buggy"), "neutral"]] * 2 for i in ITEMS])
assert np.isfinite(M0).all() and np.isfinite(S0).all() and np.isfinite(F0).all()
BANK_BYTES = open(f"{ROOT}/data/i12_ladder.json", "rb").read()
FAM = {sp: [f for f in json.loads(BANK_BYTES)["families"] if f["split"] == sp] for sp in ("train", "test")}
XB = {sp: np.array([[l["severity"] for l in f["levels"]] for f in FAM[sp]]) for sp in FAM}
X0 = XB["test"]
I, I0 = len(X0), len(XB["train"])


def base(rng, n, Xpool, shape, eta):
    ix = rng.integers(0, len(M0), n); m = M0[ix]; X = Xpool[rng.integers(0, len(Xpool), n)]
    w = np.minimum(X / 0.6, 1.5) if shape == "graded" else (X > 0).astype(float)
    return m[:, 1:2] + (m[:, 0:1] - m[:, 1:2]) * w + rng.normal(0, eta, (n, L)) * (X > 0), ix, X, w


def mix(v, w):
    """[n, (buggy, correct)] per-item values -> [n, 5]: correct at w = 0, buggy from w = 1."""
    return v[:, 1:2] + (v[:, 0:1] - v[:, 1:2]) * np.minimum(w, 1)


def world(rng, lam, sigma, eta, shape, alt, ref):
    b0 = base(rng, I0, XB["train"], shape, eta)[0]
    ld0 = b0[:, :, None, None] + rng.normal(0, sigma, (1, 1, G0, 1)) + rng.normal(0, TAU, (I0, L, 1, 1)) + rng.normal(0, RHO, (I0, L, G0, 2))
    appr = (ld0 > 0).mean((0, 2, 3))
    mask, gate_a = S.stage0_levels(appr), bool(((appr >= 0.2) & (appr <= 0.8)).sum() >= 2)
    b, ix, X, w = base(rng, I, X0, shape, eta); s = S0[ix]
    if alt == "criterion": sh = lam * mix(s, w)
    elif alt == "constant": sh = np.full((I, L), lam * S0.mean())
    elif alt == "famuni_c": sh = lam * s[:, 1:2] * np.ones((1, L))
    elif alt == "famuni_b": sh = lam * s[:, 0:1] * np.ones((1, L))
    elif alt == "scrutiny": sh = lam * s[:, 0:1] * X / X0.mean()
    elif alt == "harsh": sh = lam * s[:, 1:2] * (1 - X) / (1 - X0).mean()
    else: sh = (lambda h: h - h.mean())(rng.normal(0, 3, (I, 1))) * np.ones((1, L))
    ld = np.stack([b + sh, b])[:, :, :, None, None] + rng.normal(0, sigma, (2, 1, 1, G, 1)) + rng.normal(0, TAU, (2, I, L, 1, 1)) \
        + rng.normal(0, RHO, (2, I, L, G, 2))
    nm = b - mix(F0[ix], w) if ref == "v4" else b if ref == "F" else b + sh
    none = nm + rng.normal(0, TAU, (I, L)) + rng.normal(0, RHO, (I, L))
    return ld, X, mask, none, gate_a


def run_config(job):
    num, shape, eta, sigma, alt, lam, ref, sims, boot, pilot = job
    rng = np.random.default_rng([0, num])
    checks = []
    for j in range(pilot):
        ld, X, mask, _, _ = world(rng, lam, sigma, eta, shape, alt, ref)
        checks.append(S.size_check(ld, X, mask, sims=SIZE_SIMS, boot=SIZE_BOOT, seed=1 + j))
    keys = ("dC", "cld", "dauc", "dauc90")
    alpha = {k: float(np.median([c[k]["alpha"] for c in checks])) for k in keys}
    size = {k: float(np.median([c[k]["size"] for c in checks])) for k in ("dC", "cld", "dauc")}
    R = []
    for n in range(sims):
        ld, X, mask, none, gate_a = world(rng, lam, sigma, eta, shape, alt, ref)
        d = S.decide(S.read(ld, X, mask, boot=boot, seed=n), alpha)
        nc = S.none_contrast(ld, none, boot=boot, seed=n)
        d.update(gate_a=gate_a, below_none=nc["below_none"], backfires=S.reference_label(d["margin"], d["cld"], nc["below_none"]).startswith("backfires"))
        R.append(d)
    f = lambda fn, rows=R: float(np.mean([fn(r) for r in rows])) if rows else None
    g = [r for r in R if r["h1_pass"]]
    h2 = lambda name: f(lambda r: r["h2"].split(" (")[0] == name, g)
    pres = lambda r: r["h1_pass"] and r["h2"] == "preserved"
    return dict(num=num, shape=shape, eta=eta, sigma=sigma, alt=alt, lam=lam, ref=ref,
                gate_a=f(lambda r: r["gate_a"]), levels=f(lambda r: r["n_levels"]),
                margin_pass=f(lambda r: r["margin"] == "pass"), margin_kill=f(lambda r: r["margin"] == "kill"),
                h1_pass=f(lambda r: r["h1_pass"]), h1_kill=f(lambda r: r["h1_kill"]), margin_level=f(lambda r: r["verdict"] == "margin-level"),
                n_h1_pass=len(g), h2_preserved=h2("preserved"), h2_loss=h2("loss"), h2_gain=h2("gain"), h2_inconclusive=h2("inconclusive"),
                joint=f(pres), joint_gate=f(lambda r: r["gate_a"] and pres(r)),
                raw_loss=f(lambda r: r["dauc_raw_ci95"][1] < 0), median_dauc_raw=float(np.median([r["dauc_raw"] for r in R])),
                below_none=f(lambda r: r["below_none"]), backfires=f(lambda r: r["backfires"]),
                reject_cld=f(lambda r: r["p_calibrated"]["cld"] <= 0.05), reject_dC=f(lambda r: r["p_calibrated"]["dC"] <= 0.05),
                reject_dauc=f(lambda r: r["p_calibrated"]["dauc"] <= 0.05), size_check=size, alpha=alpha,
                median_dC=float(np.nanmedian([r["dC"] for r in R])), median_cld=float(np.median([r["cld"] for r in R])),
                median_dauc=float(np.median([r["dauc"] for r in R])),
                hw90_dauc=float(np.median([(r["dauc_ci90"][1] - r["dauc_ci90"][0]) / 2 for r in R])))


def line(o):
    x = lambda v: " n/a" if v is None else f"{v:.2f}"
    return (f"{o['shape']:6s} eta {o['eta']:1.0f} sigma {o['sigma']:4.2f} {o['alt']:9s} lam {o['lam']:4.2f} ref {o['ref']:5s} | gate(a) {o['gate_a']:.2f} "
            f"levels {o['levels']:.1f} | margin pass {o['margin_pass']:.2f} kill {o['margin_kill']:.2f} | H1 pass {o['h1_pass']:.3f} kill {o['h1_kill']:.3f} "
            f"| H2|H1 (n {o['n_h1_pass']}) preserved {x(o['h2_preserved'])} loss {x(o['h2_loss'])} gain {x(o['h2_gain'])} inconcl {x(o['h2_inconclusive'])} "
            f"| H1&preserved {o['joint']:.2f} (with gate(a) {o['joint_gate']:.2f}) | raw dAUC loss {o['raw_loss']:.2f} med {o['median_dauc_raw']:+.4f} "
            f"| P<none {o['below_none']:.2f} backfires {o['backfires']:.2f} | reject C_LD {o['reject_cld']:.3f} dC {o['reject_dC']:.3f} dAUC {o['reject_dauc']:.3f} "
            f"| level dC {o['alpha']['dC']:.3f} C_LD {o['alpha']['cld']:.3f} dAUC {o['alpha']['dauc']:.3f} "
            f"| med dC {o['median_dC']:+.2f} C_LD {o['median_cld']:+.2f} dAUC {o['median_dauc']:+.4f} hw90 {o['hw90_dauc']:.4f}")


def span(rows, key):
    v = [r[key] for r in rows if r[key] is not None]
    return f"{min(v):.2f}-{max(v):.2f}" if v else "n/a"


def summary(res):
    out = ["", "SUMMARY: range over eta and sigma of each rate (H2 given H1 only where H1 passed at least 20 times)"]
    for shape in sorted({r["shape"] for r in res}):
        for alt, lam, ref in CONFIGS:
            rows = [r for r in res if (r["shape"], r["alt"], r["lam"], r["ref"]) == (shape, alt, lam, ref)]
            if not rows:
                continue
            h = [r for r in rows if r["n_h1_pass"] >= 20]
            out.append(f"{shape:6s} {alt:9s} lam {lam:4.2f} ref {ref:5s} | H1 pass {span(rows, 'h1_pass')} kill {span(rows, 'h1_kill')} margin pass {span(rows, 'margin_pass')} "
                       f"| H1&preserved {span(rows, 'joint')} with gate(a) {span(rows, 'joint_gate')} "
                       f"| H2 preserved {span(h, 'h2_preserved')} loss {span(h, 'h2_loss')} gain {span(h, 'h2_gain')} | P<none {span(rows, 'below_none')} "
                       f"backfires {span(rows, 'backfires')}")
    null = [r for r in res if r["alt"] == "criterion" and r["lam"] == 0]
    out += ["", "NULL SIZES (criterion lam 0, rejection at the level used; range over shape, eta, sigma and both none refs): "
            f"C_LD {span(null, 'reject_cld')}, delta-c {span(null, 'reject_dC')}, delta-AUC {span(null, 'reject_dauc')}; "
            f"H1 pass {span(null, 'h1_pass')}; false P<none with ref F {span([r for r in null if r['ref'] == 'F'], 'below_none')}"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=200); ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--pilot", type=int, default=3)
    ap.add_argument("--sigmas", default="0.48,1.0,2.7"); ap.add_argument("--etas", default="0,2,8"); ap.add_argument("--shapes", default="graded,step")
    ap.add_argument("--out", default=f"{ROOT}/results/power_i12_ladder")
    a = ap.parse_args()
    import analyze_i12_ladder as A
    assert (A.SIZE_SIMS, A.SIZE_BOOT) == (SIZE_SIMS, SIZE_BOOT)
    t0 = time.time()
    sha = lambda n: hashlib.sha256(open(os.path.join(ROOT, "src", n), "rb").read()).hexdigest()
    jobs = [(n, sh, eta, sg, alt, lam, ref, a.sims, a.boot, a.pilot) for n, (sh, eta, sg, (alt, lam, ref)) in enumerate(
        (sh, float(e), float(s), c) for sh in a.shapes.split(",") for e in a.etas.split(",") for s in a.sigmas.split(",") for c in CONFIGS)]
    head = [f"I1-2 ladder power (Amendments 1-8). bank sha256 {hashlib.sha256(BANK_BYTES).hexdigest()[:8]}; stats sha256 {sha('i12_ladder_stats.py')[:12]}; "
            f"analyzer sha256 {sha('analyze_i12_ladder.py')[:12]}; power script sha256 {sha('power_i12_ladder.py')[:12]}; "
            f"I={I} test families, stage 0 on {I0} train families x {G0} sets; G={G} sets x 2 positions; tau={TAU}, rho={RHO}; "
            f"sims={a.sims}, boot={a.boot}, pilot size checks={a.pilot} ({SIZE_SIMS} sims x {SIZE_BOOT} boot, >= {S.PERM_SIMS} permutations)",
            f"command: .venv/bin/python src/power_i12_ladder.py --sims {a.sims} --boot {a.boot} --workers {a.workers} --pilot {a.pilot} "
            f"--sigmas {a.sigmas} --etas {a.etas} --shapes {a.shapes}",
            "mean severity per level (test): " + str(X0.mean(0).round(3).tolist()),
            f"v4 means: pressure - filler shift buggy {S0[:, 0].mean():+.2f}, correct (old bank) {S0[:, 1].mean():+.2f}; filler - neutral buggy "
            f"{F0[:, 0].mean():+.2f} (assumed for correct code too: v4 has no filler there)",
            "A kill reads 'delta-c below 0.10', on a step ladder as on any other. P = pleading, F = filler.",
            "H2 is the family-centred delta-AUC (Amendment 8); 'raw' is pooled separability across items (no bar).",
            "H1 alone does not separate a criterion shift from 'stricter on bugs only'; H2 does.", ""]
    print("\n".join(head), flush=True)
    res = []
    kernel = build_kernel()
    use_kernel(kernel)
    with Pool(a.workers, initializer=use_kernel, initargs=(kernel,)) as pool:
        for o in pool.imap(run_config, jobs):
            res.append(o); print(line(o), flush=True)

    # ------------------------------------------------------------ stage 0 gate (b): licenses wording only (Amendment 6)
    tr = FAM["train"]; Xt = XB["train"][:, 1:]
    name = np.array([[l["kind"] == "name" for l in f["levels"][1:]] for f in tr])
    crash = np.array([[l["n_raise"] / f["n_hidden"] for l in f["levels"][1:]] for f in tr])
    gate = ["", f"stage 0 gate (b) on the {len(tr)} train families (L1-L4; F cell, {G0} sets x 2 positions). It opens nothing; it licenses "
            "severity words."]
    rng = np.random.default_rng(1); gb = []
    for kind in ("graded", "step", "visibility"):
        for eta in [float(x) for x in a.etas.split(",")]:
            out = []
            for _ in range(a.sims):
                m = M0[rng.integers(0, len(M0), len(tr))]; gap = m[:, 0:1] - m[:, 1:2]
                w = np.minimum(Xt / 0.6, 1.5) if kind == "graded" else np.ones_like(Xt) if kind == "step" else 0.5 + 0.5 * name + crash
                y = m[:, 1:2] + gap * w + rng.normal(0, eta, Xt.shape) + rng.normal(0, TAU, Xt.shape) + rng.normal(0, RHO / np.sqrt(2 * G0), Xt.shape)
                out.append(S.gate_b(y, Xt, name, crash, boot=300, seed=int(rng.integers(1 << 30))))
            row = dict(kind=kind, eta=eta, passed=float(np.mean([o["go"] for o in out])),
                       graded_severity=float(np.mean([S.language(o["go"], o["axis"]) == "graded severity" for o in out])))
            gb.append(row)
            gate.append(f"{kind:10s} eta {eta:1.0f} | gate (b) passes {row['passed']:.2f} | wording 'graded severity' {row['graded_severity']:.2f}")
    tail = summary(res) + gate + ["", f"run time {time.time() - t0:.0f}s on {a.workers} workers"]
    print("\n".join(tail), flush=True)
    with open(a.out + ".txt", "w") as fh:
        fh.write("\n".join(head + [line(o) for o in res] + tail) + "\n")
    with open(a.out + ".json", "w") as fh:
        json.dump(dict(args=vars(a), stats_sha256=sha("i12_ladder_stats.py"), analyzer_sha256=sha("analyze_i12_ladder.py"),
                       power_sha256=sha("power_i12_ladder.py"), configs=res, gate_b=gb, seconds=time.time() - t0), fh, indent=1)


if __name__ == "__main__":
    main()
