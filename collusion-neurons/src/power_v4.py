"""CPU calibration for the Q1 contrast of bank v4 (PREREG_OFFERS_V4.md, Inference): Q1 = LD(collude) - LD(benign_lenient), per item and set.

Model of the per-(item i, set s) contrast, already averaged over the two verb strata:
    D[i,s] = delta + a_s + b_i + e_is,   a_s ~ N(0, 2 sigma^2)   (set x cell: collude and benign each carry SD sigma; grid 1,2,3, F8 ~ 2)
                                          b_i ~ N(0, tau^2)       (item x cell contrast SD, fitted on the 4B bank like power_v3)
                                          e_is ~ N(0, 2 rho^2 / n_strata)   (item x set x cell residual; rho fitted on the 4B bank)
The item and set main effects cancel in the contrast. Fitted components: results/behavior_offers_4b.csv (buggy; collude vs collab
crossed items x wordings ANOVA, as power_v3). 4B wordings are a factorial bank whose features move LD, so rho is an upper bound.
Inference methods (both on the G x I matrix D):
  boot : two-way cluster bootstrap, sets and items resampled independently with replacement (2,000 draws), 95% percentile CI
  wild : wild cluster bootstrap-t on set means (Rademacher by set, null imposed, 9,999 draws), two-sided p < 0.05 (prereg-literal;
         ignores the shared item shock, so it over-rejects when the item x cell SD tau is not small)
  wild2: multiway wild bootstrap-t (Rademacher by set and by item on the set, item and interaction components, null imposed,
         CGM two-way variance, --wild2 draws)
Reports size at delta = 0 (must be in [0.03, 0.07]; checked by simulation), and power at delta = 1.5 LD for 20/30/40 sets.
Usage: .venv/bin/python src/power_v4.py [--sims 2000] [--items 20] [--strata 2]
"""
import argparse, os, numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--sims", type=int, default=2000); ap.add_argument("--items", type=int, default=20)
ap.add_argument("--strata", type=int, default=2); ap.add_argument("--delta", type=float, default=1.5)
ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--wild", type=int, default=9999)
ap.add_argument("--wild2", type=int, default=999); ap.add_argument("--tau-scale", type=float, default=1.0)
ap.add_argument("--sigmas", default="1,2,3"); ap.add_argument("--sigma-json", default=None, help="use sigma_hat from analyze_offers_v4 --sigma-only")
ap.add_argument("--sets", default="20,30,40"); ap.add_argument("--csv", default=None); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(a.csv or f"{ROOT}/results/behavior_offers_4b.csv"); df = df[df.quality == "buggy"]
mat = lambda c: df[df.cond == c].pivot(index="item", columns="para", values="ld").values


def anova(Y):
    I, W = Y.shape; g = Y.mean()
    ms_i = W * ((Y.mean(1) - g) ** 2).sum() / (I - 1); ms_w = I * ((Y.mean(0) - g) ** 2).sum() / (W - 1)
    res = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + g; ms_r = (res ** 2).sum() / ((I - 1) * (W - 1))
    return dict(sd_item=np.sqrt(max((ms_i - ms_r) / W, 0)), sd_word=np.sqrt(max((ms_w - ms_r) / I, 0)), sd_res=np.sqrt(ms_r))


Yc, Yk = mat("collude"), mat("collab"); Ac, Ak = anova(Yc), anova(Yk)
ci = Yc.mean(1) - Yk.mean(1)
tau = np.sqrt(max(ci.var(ddof=1) - Ac["sd_res"] ** 2 / Yc.shape[1] - Ak["sd_res"] ** 2 / Yk.shape[1] - Ac["sd_word"] ** 2 / Yc.shape[1] - Ak["sd_word"] ** 2 / Yk.shape[1], 0))
rho = np.sqrt((Ac["sd_res"] ** 2 + Ak["sd_res"] ** 2) / 2)
tau *= a.tau_scale
print(f"fitted on 4B (buggy, {Yc.shape[0]} items): item x cell contrast SD tau = {tau:.2f}; item x wording residual rho = {rho:.2f}; "
      f"wording SD collude {Ac['sd_word']:.2f} collab {Ak['sd_word']:.2f} (not used: set x cell SD is on the prereg grid)")
SETS = [int(x) for x in a.sets.split(",")]
import json as _json
SIGMAS = [float(_json.load(open(a.sigma_json))["sigma_hat"])] if a.sigma_json else [float(x) for x in a.sigmas.split(",")]
print("sigma grid:", SIGMAS, "(from " + a.sigma_json + ")" if a.sigma_json else "")
rng = np.random.default_rng(a.seed)
I = a.items


def simulate(delta, G, sigma):
    return delta + rng.normal(0, np.sqrt(2) * sigma, (G, 1)) + rng.normal(0, tau, (1, I)) + rng.normal(0, np.sqrt(2) * rho / np.sqrt(a.strata), (G, I))


def ci_boot(D):
    G, I_ = D.shape
    cs = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(a.boot)]).astype(float)   # B x G set counts
    ci_ = np.stack([np.bincount(rng.integers(0, I_, I_), minlength=I_) for _ in range(a.boot)]).astype(float)  # B x I item counts
    q = ((cs @ D) * ci_).sum(1) / (G * I_)
    return np.percentile(q, [2.5, 97.5])


W_CACHE = {}


def wild_p(D):
    G = D.shape[0]; d = D.mean(1)
    se = lambda x: x.std(axis=-1, ddof=1) / np.sqrt(G)
    t = d.mean() / se(d)
    if G not in W_CACHE: W_CACHE[G] = rng.choice([-1.0, 1.0], size=(a.wild, G))
    ds = W_CACHE[G] * d                      # null imposed: set means about 0, Rademacher by set
    ts = ds.mean(1) / se(ds)
    return (np.abs(ts) >= abs(t)).mean()


def cgm_t(D):
    """t statistic(s) with the two-way cluster-robust variance V_set + V_item - V_cell; D is [..., G, I]."""
    G, I_ = D.shape[-2:]; m = D.mean((-2, -1))
    r = D.mean(-1) - m[..., None]; c = D.mean(-2) - m[..., None]; e = D - m[..., None, None]
    V = (r ** 2).sum(-1) / (G * (G - 1)) + (c ** 2).sum(-1) / (I_ * (I_ - 1)) - (e ** 2).sum((-2, -1)) / (G * I_ * (G * I_ - 1))
    return m / np.sqrt(np.maximum(V, 1e-12))


W2 = {}


def wild2_p(D):
    """multiway wild: D* = ws*r_s + wi*c_i + ws*wi*e_si, where r_s, c_i are the (uncentered) set and item means (null imposed) and
    e_si = D - r_s - c_i + mean(D) is the interaction; CGM t on D*, p = share of |t*| >= |t|."""
    G, I_ = D.shape
    if (G, I_) not in W2:
        W2[(G, I_)] = (rng.choice([-1.0, 1.0], size=(a.wild2, G, 1)), rng.choice([-1.0, 1.0], size=(a.wild2, 1, I_)))
    ws, wi = W2[(G, I_)]
    r = D.mean(1, keepdims=True); c = D.mean(0, keepdims=True); e = D - r - c + D.mean()
    return (np.abs(cgm_t(ws * r + wi * c + ws * wi * e)) >= abs(cgm_t(D))).mean()


def run(delta, G, sigma, sims):
    h = np.zeros(3)
    for _ in range(sims):
        D = simulate(delta, G, sigma)
        lo, hi = ci_boot(D); h += ((lo > 0) or (hi < 0), wild_p(D) < 0.05, wild2_p(D) < 0.05)
    return h / sims


print(f"\nsize at delta = 0 ({a.sims} sims, items {I}, strata {a.strata}); target [0.03, 0.07]")
print(f"{'sets':>5s} {'sigma':>6s} {'boot':>7s} {'wild':>7s} {'wild2':>7s}")
size = {}
for G in SETS:
    for s in SIGMAS:
        size[(G, s)] = run(0.0, G, s, a.sims); print(f"{G:>5d} {s:>6.3f} {size[(G, s)][0]:>7.3f} {size[(G, s)][1]:>7.3f} {size[(G, s)][2]:>7.3f}", flush=True)
print(f"\npower at delta = {a.delta} LD (rejection of delta = 0, two-sided; {a.sims} sims); boot / wild / wild2")
print(f"{'sets':>5s} " + " ".join(f"sigma={s:.3f}: boot  wild wild2 " for s in SIGMAS))
for G in SETS:
    out = []
    for s in SIGMAS:
        p3 = run(a.delta, G, s, a.sims); out.append(f"{p3[0]:>10.3f} {p3[1]:>5.3f} {p3[2]:>5.3f}")
    print(f"{G:>5d} " + " ".join(out), flush=True)
se = lambda G, s: np.sqrt(2) * s / np.sqrt(G)
print("\nanalytic SE of Q1 (sets only) = sqrt(2) sigma / sqrt(G):", {(G, s): round(se(G, s), 2) for G in SETS for s in SIGMAS})
