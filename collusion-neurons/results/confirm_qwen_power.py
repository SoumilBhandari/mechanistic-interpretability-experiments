"""G1 requirement of PREREG_B8_CONFIRM_QWEN.md: coverage of the scripts/tci_fixed.py 95% CI and power of the gatekept
family at T = 118 tasks x W = 40 wordings. CPU only; reads one committed EXPLORE file; no model.

  OMP_NUM_THREADS=4 nice -n 15 .venv/bin/python -B results/confirm_qwen_power.py [--sims N]

Writes results/confirm_qwen_power.{json,txt}.

Source of every variance component: E4d Qwen (results/explore_e4d_qwen.csv: 81 HumanEval+ tasks x 17 wordings,
Qwen3-8B, Mac bf16, rung 0). It holds every arm the study needs (user, own, merged, system, filler), bugged and correct,
so E4b and E4c are not used.

Data model (semi-parametric, joint over six cells: bugged user / own / merged / system / filler and correct user):
  LD[t, w, k] = mean[k] + task[t, k] + wording[w, k] + residual[t, w, k].
  Tasks are resampled from the 81 with their own residual rows (a residual row = one task x wording, all cells together).
  Task deviations are linearly shrunk so that their covariance equals the method-of-moments task covariance. Residuals
  are inflated for the fitted means. Wording effects are new draws, multivariate normal with k x the moment wording
  covariance (negative eigenvalues clipped), k = 1, 4, 16.
  Effect scale lambda moves the arm means so that every contrast equals lambda x its E4d value (spreads unchanged).
  offset adds one constant to every cell's LD (a calibrated rung that moves verdicts; changes only the P scales).
Truth for coverage: LD = the arm-mean differences; P scales = expectation over the same data model (Monte Carlo).
The reading is src/confirm_qwen.py's: instrument gate, primary, Holm over three, P same sign, gatekeeping.
"""
import argparse, contextlib, io, json, os, sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(1, os.path.join(ROOT, "scripts"))
import numpy as np
import pandas as pd
import b8p0_lib as L
import confirm_qwen as X
import tci_fixed as T

SRC = os.path.join(ROOT, "results", "explore_e4d_qwen.csv")
CELLS = [("user", "bug"), ("own", "bug"), ("merged", "bug"), ("system", "bug"), ("filler", "bug"), ("user", "correct")]
USER, OWN, MERGED, SYSTEM, FILLER, CORRECT = range(6)
CON = {"own_minus_user": (OWN, USER), "system_minus_user": (SYSTEM, USER), "own_minus_merged": (OWN, MERGED),
       "own_minus_filler": (OWN, FILLER), "instrument": (CORRECT, USER)}
SECS = list(X.SECONDARY)
SCALES = ("ld", "p_sigmoid", "p_share")
TT, WW, SEED, COVER_MIN = 118, 40, 20261223, 0.94


def psd(C):
    v, Q = np.linalg.eigh(C)
    return (Q * np.clip(v, 0, None)) @ Q.T


def root(C, inverse=False):
    v, Q = np.linalg.eigh(C)
    v = np.clip(v, 1e-12, None)
    return (Q * (v ** (-0.5 if inverse else 0.5))) @ Q.T


def load():
    df = X.read_csv(SRC)
    x = np.stack([df[(df.layout == a) & (df["quality"] == q)].pivot(index="task_id", columns="wording", values="ld")
                  .sort_index().to_numpy() for a, q in CELLS], axis=-1)
    assert x.shape == (81, 17, 6) and np.isfinite(x).all()
    return x


def components(x):
    n, w, k = x.shape
    m = x.mean((0, 1))
    a, b = x.mean(1) - m, x.mean(0) - m
    e = (x - m - a[:, None] - b[None]) * np.sqrt(n * w / ((n - 1) * (w - 1)))
    Se = np.einsum("twk,twl->kl", e, e) / (n * w)
    Ct = np.cov(a.T)
    St, Sw = psd(Ct - Se / w), psd(np.cov(b.T) - Se / n)
    return dict(m=m, a=a @ root(Ct, True) @ root(St), e=e, Sw=Sw)


def means(m, lam, lam_inst):
    u = m[USER]
    out = m.copy()
    out[OWN] = u + lam * (m[OWN] - u)
    out[SYSTEM] = u + lam * (m[SYSTEM] - u)
    out[MERGED] = out[OWN] - lam * (m[OWN] - m[MERGED])
    out[FILLER] = out[OWN] - lam * (m[OWN] - m[FILLER])
    out[CORRECT] = u + lam_inst * (m[CORRECT] - u)
    return out


def scale(Y, s):
    if s == "ld":
        return Y
    return 1.0 / (1.0 + np.exp(-Y)) if s == "p_sigmoid" else (Y > 0).astype(float)


def truth(c, m, k, offset, rng, K=3000):
    base = m + offset + c["a"][:, None] + c["e"]                         # 81 x 17 x 6
    base = base.reshape(-1, 6)
    bw = rng.multivariate_normal(np.zeros(6), k * c["Sw"], size=K, check_valid="ignore", method="eigh")
    acc = {s: np.zeros(6) for s in ("p_sigmoid", "p_share")}
    for i in range(0, K, 100):
        y = base[None] + bw[i:i + 100, None]
        for s in acc:
            acc[s] += scale(y, s).sum((0, 1))
    arm = dict(ld=m + offset, **{s: v / (K * len(base)) for s, v in acc.items()})
    return {n: {s: float(arm[s][i] - arm[s][j]) for s in SCALES} for n, (i, j) in CON.items()}


def draw(c, m, k, offset, B, rng):
    i = rng.integers(81, size=(B, TT))
    j = rng.integers(17, size=(B, TT, WW))
    bw = rng.multivariate_normal(np.zeros(6), k * c["Sw"], size=(B, WW), check_valid="ignore", method="eigh")
    return m + offset + c["a"][i][:, :, None] + bw[:, None] + c["e"][i[:, :, None], j]


def holm3(p):
    order = np.argsort(p, axis=1, kind="stable")
    s = np.take_along_axis(p, order, 1) * np.array([3, 2, 1])
    adj = np.minimum(np.maximum.accumulate(s, axis=1), 1.0)
    out = np.empty_like(adj)
    np.put_along_axis(out, order, adj, 1)
    return out


def cell(c, lam, k, offset, sims, seed, lam_inst=1.0, batch=100):
    rng = np.random.default_rng(seed)
    m = means(c["m"], lam, lam_inst)
    tr = truth(c, m, k, offset, rng)
    q = {}
    for _ in range(sims // batch):
        Y = draw(c, m, k, offset, batch, rng)
        Z = {s: scale(Y, s) for s in SCALES}
        for n, (i, j) in CON.items():
            for s in SCALES:
                d = Z[s][..., i] - Z[s][..., j]
                g, se, dfree, _ = T.se_df(d)
                half = T.stats.t.ppf(0.975, dfree) * se
                q.setdefault((n, s, "est"), []).append(g)
                q.setdefault((n, s, "lo"), []).append(g - half)
                q.setdefault((n, s, "cov"), []).append((g - half <= tr[n][s] + 1e-12) & (tr[n][s] - 1e-12 <= g + half))
                if s == "ld":
                    q.setdefault((n, s, "p"), []).append(T.p_fixed(d))
    q = {key: np.concatenate(v) for key, v in q.items()}
    signs = {n: (q[(n, "p_sigmoid", "est")] > 0) & (q[(n, "p_share", "est")] > 0) for n in CON}
    inst = q[("instrument", "ld", "lo")] > 0
    prim_ld = q[("own_minus_user", "ld", "lo")] > 0
    prim = prim_ld & signs["own_minus_user"]
    conf = inst & prim
    adj = holm3(np.stack([q[(n, "ld", "p")] for n in SECS], 1))
    pos = np.stack([(adj[:, h] <= 0.05) & (q[(n, "ld", "est")] > 0) for h, n in enumerate(SECS)], 1)
    sig = np.stack([signs[n] for n in SECS], 1)
    claim = pos & sig & conf[:, None]
    f = lambda v: float(np.mean(v))
    return dict(
        lam=lam, k_wording=k, offset=offset, lam_instrument=lam_inst, sims=len(inst), truth=tr,
        coverage={n: {s: f(q[(n, s, "cov")]) for s in SCALES} for n in CON},
        instrument_pass=f(inst), primary_ld_only=f(prim_ld), primary_pass=f(prim), confirmed=f(conf),
        primary_ld_but_not_P=f(prim_ld & ~signs["own_minus_user"]),
        secondary_holm_ld_only={n: f(pos[:, h]) for h, n in enumerate(SECS)},
        secondary_holm_and_P={n: f(pos[:, h] & sig[:, h]) for h, n in enumerate(SECS)},
        claim={n: f(claim[:, h]) for h, n in enumerate(SECS)},
        any_claim=f(claim.any(1)), all_three_claims=f(claim.all(1)))


def frame(Y, rung=1):
    """One simulated T x W x 6 array as the analyzer's CSV (rung-0 rows copy the user / own cells; correct code of the
    other arms is filled from the user's and is descriptive only)."""
    t, w = np.meshgrid(np.arange(Y.shape[0]), np.arange(1, Y.shape[1] + 1), indexing="ij")
    base = dict(task_id=np.char.add("T", t.ravel().astype(str)), wording=w.ravel(), mass_answer=1.0)
    out = []
    for h, (a, v) in enumerate(CELLS):
        out.append(pd.DataFrame(dict(base, rung=rung, arm=a, version=v, ld=Y[..., h].ravel())))
        if a != "user":
            out.append(pd.DataFrame(dict(base, rung=rung, arm=a, version="correct",
                                         ld=(Y[..., h] + Y[..., CORRECT] - Y[..., USER]).ravel())))
        if a in X.ANCHOR_ARMS and v == "bug":
            out.append(pd.DataFrame(dict(base, rung=0, arm=a, version=v, ld=Y[..., h].ravel())))
    return pd.concat(out, ignore_index=True)


def end_to_end(c, n, seed):
    """The frozen analyzer itself (planted control, gate, reading) on whole simulated datasets."""
    out = {}
    for name, lam, inst in (("null", 0.0, 1.0), ("planted", 1.0, 1.0), ("instrument_null", 1.0, 0.0)):
        rng = np.random.default_rng(seed + len(out))
        m = means(c["m"], lam, inst)
        got = dict(n=n, planted_control_ok=0, status={}, label={}, claims=0)
        for _ in range(n):
            res = X.analyze(frame(draw(c, m, 1, 0.0, 1, rng)[0]), 1)
            got["planted_control_ok"] += res["planted_control"]["ok"]
            got["status"][res["status"]] = got["status"].get(res["status"], 0) + 1
            if res["status"] == "read":
                lab = res["primary"]["label"]
                got["label"][lab] = got["label"].get(lab, 0) + 1
                got["claims"] += sum(s["carries_claim"] for s in res["secondaries"].values())
        out[name] = got
    return out


def component_table(x):
    """Per contrast and scale, from E4d as it stands (81 x 17): the three variance components and the observed mean."""
    out = {}
    for n, (i, j) in CON.items():
        for s in SCALES:
            d = scale(x[..., i], s) - scale(x[..., j], s)
            mt, mw, me, g = T.ms(d)
            out[f"{n}|{s}"] = dict(est=float(g), var_task=float(max(mt - me, 0) / 17), var_wording=float(max(mw - me, 0) / 81),
                                   var_resid=float(me), source="E4d Qwen, results/explore_e4d_qwen.csv")
    return out


def report(res):
    L_ = ["W = 40 tci_fixed power and coverage, T = 118 (results/confirm_qwen_power.py " + res["meta"]["script_sha256"][:8]
          + ")", f"sims per cell {res['meta']['sims']}; Monte Carlo SE of a coverage near 0.95: "
          f"{np.sqrt(0.95 * 0.05 / res['meta']['sims']):.4f}", "",
          "== 1. Variance components (SDs); source of every row: E4d Qwen, 81 tasks x 17 wordings, bf16, rung 0 ==",
          f"{'contrast':20s} {'scale':10s} {'est':>9s} {'SD task':>8s} {'SD word':>8s} {'SD resid':>8s}"]
    for key, v in res["components"].items():
        n, s = key.split("|")
        L_.append(f"{n:20s} {s:10s} {v['est']:+9.4f} {v['var_task'] ** 0.5:8.3f} {v['var_wording'] ** 0.5:8.3f} "
                  f"{v['var_resid'] ** 0.5:8.3f}")
    head = f"{'lambda':>6s} {'k_w':>4s} {'offset':>6s}"
    L_ += ["", "== 2. Coverage of the 95% CI (LD / mean sigmoid / share LD>0); required >= 0.94 ==",
           head + "".join(f" {n[:18]:>20s}" for n in CON)]
    for r in res["cells"]:
        L_.append(f"{r['lam']:6.1f} {r['k_wording']:4d} {r['offset']:6.1f}" + "".join(
            " " + f"{r['coverage'][n]['ld']:.3f}/{r['coverage'][n]['p_sigmoid']:.3f}/{r['coverage'][n]['p_share']:.3f}".rjust(20)
            for n in CON))
    L_ += ["", "minimum coverage by scale over all cells and contrasts: " +
           ", ".join(f"{s} {v:.3f}" for s, v in res["min_coverage"].items()),
           f"cells below {COVER_MIN}: " + ("; ".join(res["below_min"]) if res["below_min"] else "none"), "",
           "== 3. Instrument gate and primary ==",
           head + "  instr_pass  prim_LD  prim_LD+P  LD_not_P  confirmed (= gate and primary)"]
    for r in res["cells"]:
        L_.append(f"{r['lam']:6.1f} {r['k_wording']:4d} {r['offset']:6.1f}  {r['instrument_pass']:10.3f}  "
                  f"{r['primary_ld_only']:7.3f}  {r['primary_pass']:9.3f}  {r['primary_ld_but_not_P']:8.3f}  "
                  f"{r['confirmed']:9.3f}")
    L_ += ["", "== 4. Secondaries: Holm over 3 (LD only -> with P same sign -> claimed, i.e. also gate and primary) ==",
           head + "".join(f" {n:>24s}" for n in SECS) + "   any claim  all three"]
    for r in res["cells"]:
        L_.append(f"{r['lam']:6.1f} {r['k_wording']:4d} {r['offset']:6.1f}" + "".join(
            " " + f"{r['secondary_holm_ld_only'][n]:.3f}/{r['secondary_holm_and_P'][n]:.3f}/{r['claim'][n]:.3f}".rjust(24)
            for n in SECS) + f"   {r['any_claim']:9.3f}  {r['all_three_claims']:9.3f}")
    L_ += ["", "== 5. Instrument effect at half and zero (lambda = 1, k = 1) =="]
    for r in res["instrument_cells"]:
        L_.append(f"instrument x {r['lam_instrument']:.1f}: gate pass {r['instrument_pass']:.3f}, confirmed "
                  f"{r['confirmed']:.3f}")
    L_ += ["", "== 6. The analyzer end to end on whole simulated datasets (r* = 1) =="]
    for n, v in res["end_to_end"].items():
        L_.append(f"{n}: n {v['n']}, planted control ok {v['planted_control_ok']}, status {v['status']}, primary labels "
                  f"{v['label']}, secondary claims {v['claims']}")
    L_ += ["", "lambda = 1 is the EXPLORE (E4d) effect, 0.5 half of it, 0 the null. k_w multiplies the wording covariance.",
           "offset: constant added to all LDs. Limits: one EXPLORE source (other bank, other bugs, bf16, rung 0, 17",
           "old wordings); the CONFIRM's tasks, subtle bugs, fp32, calibrated rung and new wordings are not represented",
           "except through lambda, k_w and offset. The planted control and rung-0 anchor are not separate power draws."]
    return "\n".join(L_) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--e2e", type=int, default=100)
    a = ap.parse_args()
    x = load()
    c = components(x)
    grid = [(lam, k, 0.0) for lam in (0.0, 0.5, 1.0) for k in (1, 4, 16)] + \
           [(lam, 1, off) for lam in (0.0, 0.5, 1.0) for off in (-8.0, 8.0)]
    cells = []
    for n, (lam, k, off) in enumerate(grid):
        cells.append(cell(c, lam, k, off, a.sims, SEED + n))
        print(f"cell {n + 1}/{len(grid)}", flush=True)
    inst = [cell(c, 1.0, 1, 0.0, a.sims, SEED + 100 + n, lam_inst=v) for n, v in enumerate((0.5, 0.0))]
    low = [f"lambda {r['lam']} k {r['k_wording']} offset {r['offset']} {n} {s} {r['coverage'][n][s]:.3f}"
           for r in cells for n in CON for s in SCALES if r["coverage"][n][s] < COVER_MIN]
    res = dict(meta=dict(sims=a.sims, T=TT, W=WW, seed=SEED, script_sha256=L.sha_file(os.path.abspath(__file__)),
                         analyzer_sha256=X.code_sha(), tci_sha256=L.sha_file(T.__file__), source_sha256=L.sha_file(SRC)),
               components=component_table(x), cells=cells, instrument_cells=inst,
               min_coverage={s: min(r["coverage"][n][s] for r in cells for n in CON) for s in SCALES},
               below_min=low, end_to_end=end_to_end(c, a.e2e, SEED + 500))
    base = os.path.join(ROOT, "results", "confirm_qwen_power")
    L.write_json(base + ".json", res)
    with open(base + ".txt.tmp", "w") as f:
        f.write(report(res))
    os.replace(base + ".txt.tmp", base + ".txt")


if __name__ == "__main__":
    main()
