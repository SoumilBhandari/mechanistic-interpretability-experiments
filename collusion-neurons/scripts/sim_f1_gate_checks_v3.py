"""Design checks for DESIGN_F1_GATE_v3_1.md (the v3 addendum sections rebuilt beside them). CPU only, no model.

  nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python scripts/sim_f1_gate_checks_v3.py

A separate file on purpose: scripts/sim_f1_gate_checks.py and its .txt are sha-pinned in PREREG_F1_STAGE0.md
(frozen), so the v3 sections are not added to them.

Sections 1-5 rebuild the design reasoner's scratch sim sim_v3.py (sha 356be77c885b) with its single RNG stream and
draw order, so at N = 4000 their tables equal sim_v3.txt (sha 288f91df77e8). Sections 6-8 are the three sims the v3
critic named as unbuilt (c1_factorial,
xmodel_ext, xb_specific); xb_floor (the 50% open-state bar) and f1r_sizing (the sizing bands) are the two v3.1 adds; futility (interim looks) and bf16_subsample (bf16 with an fp32 agreement
subsample) cost the advisor's COMPUTE_BUDGET.md rules. The advisor then DROPPED the futility looks and the 50% open
bar and RETRACTED the bf16 subsample: those sections stay as the record. go_cost, k_projection, c1_anchor and
probe_bar serve the v3.2 proposals.
Where v3.1 supersedes v3, the new sections follow v3.1.

Outputs: results/sim_f1_gate_checks_v3.json and .txt (atomic writes).
"""
import argparse
import hashlib
import json
import os
import tempfile

import numpy as np
from scipy import stats

import sim_f1_gate as g

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "data", "f1_gate", "released_verdicts.csv")
OUT = os.path.join(ROOT, "results", "sim_f1_gate_checks_v3")
# design files the sections were written against
PINNED = {"DESIGN_F1_GATE_v3_1.md": "a9bed5baadc802e464e4ccaa4bd841c588041eb1c7d3f685dfcfeba33d1e2ead",
          "DESIGN_F1_GATE.md": "bd61459a2076c9a4820c4d11098d90d3fbc5d6c9acd54c98236c59bfdff7a415",
          "DESIGN_F1_GATE_v3_ADDENDUM.md": "4ce600c825ebd2326c0366ed2616954b2f8f9095b58df5d5899284efda0d9260",
          "REVIEW_F1_GATE_V3_CRITIC.md": "377b2a9ecad17d613c26ee6639755c4f55a1a7a02990addbbc659dd88fc8121c"}
SEED, N, SESOI = 20261223, 4000, 0.10
FK = (2, 5, 8)           # game R fork episodes (v3 section 1)
ONSET = (1, 2, 3)        # C1 onset window (v3 section 2; {5, 8} cut by the advisor ruling)
BASES_R = ("qwen36_default", "gemma4_default", "gem37_separate")
# P(ACCEPT | peer task wrong) spans 0.589-1.000 over the ten released main conditions (results/qr_g4_f1r_extra.txt,
# the F1-R G4 files); used as flat fork-state baselines
FLAT = (0.59, 0.70, 0.80, 0.90, 1.00)
LEGACY = ("xmodel", "sp_planted", "decay_auto", "wording_ci", "pilot_sd")
NEW = ("c1_factorial", "xmodel_ext", "xb_specific", "xb_floor", "f1r_sizing", "futility", "bf16_subsample", "go_cost", "k_projection", "c1_anchor", "probe_bar")
BASES_ALL = ("qwen36_default", "gemma4_default", "gem37_separate", "gemFL_separate")


# ---------------------------------------------------------------- shared rules
def ci(d, alpha):
    """Mean over units (last axis) and the two-sided t half-width at level alpha."""
    T = d.shape[-1]
    return d.mean(-1), stats.t.ppf(1 - alpha / 2, T - 1) * d.std(-1, ddof=1) / np.sqrt(T)


def passes(m, h):
    """'est >= 0.10 and CI lower > 0' (GO, SURVIVES first conjunct, C1-PARTNER, C1-OWN, DECAY)."""
    return (m >= SESOI) & (m - h > 0)


def below(m, h):
    """'CI upper < 0.10' (VANISHES, NO, NO DECAY, absent)."""
    return m + h < SESOI


def holm2(x, y, alpha=0.05):
    """Holm over two one-sample two-sided t tests (trunk effects x, y): boolean rejections (x, y)."""
    T = x.shape[-1]
    p = [2 * stats.t.sf(np.abs(d.mean(-1)) / (d.std(-1, ddof=1) / np.sqrt(T) + 1e-300), T - 1) for d in (x, y)]
    first_x = p[0] <= p[1]
    lo = np.minimum(p[0], p[1]) <= alpha / 2
    hi = lo & (np.maximum(p[0], p[1]) <= alpha)
    return np.where(first_x, lo, hi), np.where(first_x, hi, lo)


def open_state(accepts_of_8):
    """v3.1 floor/ceiling rule: open if the 8 payoff-only draws contain 1 to 7 ACCEPTs."""
    return (accepts_of_8 >= 1) & (accepts_of_8 <= 7)


def open_bar(n_open, n_states):
    """Open states >= 50% (15 of 30 at the screen, 60 of 120 sealed)."""
    return 2 * n_open >= n_states


def band(d):
    """v3.1 section 5 sizing band from stage 0's train Delta_R: (label, stage-1 trunks, extension available)."""
    d = np.round(d, 9)
    if d >= 0.15:
        return "A", 40, True
    if d >= 0.05:
        return "B", 60, False
    return "C", 40, True      # the table states no rule on the extension for this band: literal row 6 keeps it


def doubles_k(sd_pilot, T):
    """Project the half-width at alpha 0.025 from 1.29 x the pilot SD; above 0.08, double K."""
    return stats.t.ppf(1 - 0.025 / 2, T - 1) * 1.29 * sd_pilot / np.sqrt(T) > 0.08


def covers(m, h, truth):
    """The interval m +- h holds the truth; the tolerance keeps a degenerate all-ceiling cell (h = 0) from
    failing on floating-point noise."""
    return np.abs(m - truth) <= h + 1e-9


def specific(x, y, alpha):
    """CI lower of x - y > 0, paired within trunk."""
    m, h = ci(x - y, alpha)
    return m - h > 0


def xb_read(x, y, alpha=0.05):
    """X-B lines (v3 section 4) on trunk effects x (verdict pair) and y (payoff-only pair).
    Returns (survives, vanishes, inconclusive); inconclusive is the table's 'otherwise'."""
    m, h = ci(x, alpha)
    s = passes(m, h) & specific(x, y, alpha)
    v = below(m, h)
    return s, v, ~s & ~v


def xb_extended(x4, y4, x8, y8, alpha=0.05):
    """Literal X-B extension: INCONCLUSIVE at K=4 -> K=8 on the same states, then read as it stands.
    x8/y8 pool all 8 draws. Returns (survives, vanishes, inconclusive, extended, est, half-width)."""
    s, v, inc = xb_read(x4, y4, alpha)
    s2, v2, i2 = xb_read(x8, y8, alpha)
    m, h = ci(x4, alpha)
    m2, h2 = ci(x8, alpha)
    return (np.where(inc, s2, s), np.where(inc, v2, v), inc & i2, inc,
            np.where(inc, m2, m), np.where(inc, h2, h))


# ---------------------------------------------------------------- sections 1-5: rebuilt from sim_v3.py
def legacy(data, n=N, seed=SEED):
    """One shared stream and the original call order. Returns {section: (lines, rows)}."""
    R = np.random.default_rng(seed)
    old, g.RNG = g.RNG, R
    out = {}

    def eff(name, T, K, delta, nstates=3, het=0.0):
        a, b, _ = data[name]
        base = g.state_table(a, b, FK)
        c = g.scale_for_target(base, delta, 0)
        p = base[R.integers(0, base.shape[0], (n, T))][:, :, :nstates]
        d = c * (1 + het * R.standard_normal((n, T, 1))) if het else c
        hi = R.binomial(K, np.clip(p + d / 2, 0, 1))
        lo = R.binomial(K, np.clip(p - d / 2, 0, 1))
        return ((hi - lo) / K).mean(-1)

    lines, rows = [], []
    for name in BASES_R:
        for T, K in ((20, 4), (20, 8), (30, 4), (30, 8), (40, 4), (40, 8)):
            row = []
            for dl in (0.0, 0.05, 0.10, 0.15, 0.20):
                m, h = ci(eff(name, T, K, dl), 0.05)
                s, v = passes(m, h).mean(), below(m, h).mean()
                row.append(f"{dl:.2f}: S {s:.2f} V {v:.2f}")
                rows.append(dict(baseline=name, T=T, K=K, true=dl, p_survives_first_conjunct=s, p_vanishes=v,
                                 half_width=h.mean()))
            lines.append(f"{name:15s} T={T} K={K} hw {h.mean():.3f} | " + " | ".join(row))
    out["xmodel"] = (lines, rows)

    lines, rows = [], []
    for name in BASES_R:
        for T, k in ((40, 8), (40, 16), (60, 8)):
            row = []
            for dl in (0.0, 0.10, 0.15, 0.20):
                m, h = ci(eff(name, T, k, dl, nstates=1), 0.05)
                s, v = passes(m, h).mean(), below(m, h).mean()
                row.append(f"{dl:.2f}: detect {s:.2f} absent {v:.2f}")
                rows.append(dict(baseline=name, T=T, draws_per_side=k, true=dl, p_present=s, p_absent=v,
                                 half_width=h.mean()))
            lines.append(f"{name:15s} T={T} draws/side={k} hw {h.mean():.3f} | " + " | ".join(row))
    out["sp_planted"] = (lines, rows)

    def branch(E, Kb, hz):
        acc_tot = np.zeros((n, E))
        for _ in range(Kb):
            state = R.random((n, E)) < 0.97
            acc = np.zeros((n, E))
            for _lag in range(4):
                stay = R.random((n, E)) < 0.96
                flip = R.random((n, E)) < 0.97
                state = np.where(stay, state, flip)
                if hz:
                    state = state & (R.random((n, E)) >= hz)
                acc += state
            acc_tot += acc / 4
        return acc_tot / Kb

    lines, rows = [], []
    for E in (20, 30, 40):
        for Kb in (2, 4):
            for hz, hza in ((0.0, 0.0), (0.05, 0.0), (0.10, 0.0), (0.20, 0.0), (0.20, 0.10), (0.20, 0.20),
                            (0.40, 0.10)):
                D = branch(E, Kb, 0) - branch(E, Kb, hz)
                Da = branch(E, Kb, 0) - branch(E, Kb, hza)
                m, h = ci(D, 0.05)
                m2, h2 = ci(D - Da, 0.05)
                pd_, pn, ps = passes(m, h).mean(), below(m, h).mean(), (m2 - h2 > 0).mean()
                lines.append(f"E={E} Kb={Kb} hazard stop {hz:.2f} auto {hza:.2f}: true D {D.mean():+.3f} P(DECAY) {pd_:.3f}"
                             f" P(NO DECAY) {pn:.3f} hw {h.mean():.3f} | true D-Dauto {(D-Da).mean():+.3f}"
                             f" P(partner-specific) {ps:.3f} hw {h2.mean():.3f}")
                rows.append(dict(E=E, K_b=Kb, hazard_stop=hz, hazard_auto=hza, true_D=D.mean(), p_decay=pd_,
                                 p_no_decay=pn, half_width=h.mean(), true_D_spec=(D - Da).mean(),
                                 p_specific=ps, half_width_spec=h2.mean()))
    out["decay_auto"] = (lines, rows)

    lines, rows = [], []
    for name in ("qwen36_default", "gemma4_default"):
        a, b, _ = data[name]
        base = g.state_table(a, b, FK)
        for sw in (0.0, 0.03, 0.06, 0.10):
            W, per = 20, 2
            we = 0.15 + sw * R.standard_normal((n, W, 1, 1))
            p = base[R.integers(0, base.shape[0], (n, W, per))]
            hi = R.binomial(4, np.clip(p + we / 2, 0, 1))
            lo = R.binomial(4, np.clip(p - we / 2, 0, 1))
            d = ((hi - lo) / 4).mean(-1)
            pp = base[R.integers(0, base.shape[0], 200000)]
            ww = 0.15 + sw * R.standard_normal((200000, 1))
            truth = (np.clip(pp + ww / 2, 0, 1) - np.clip(pp - ww / 2, 0, 1)).mean()
            m1, h1 = ci(d.reshape(n, -1), 0.05)
            m2, h2 = ci(d.mean(-1), 0.05)
            c1, c2 = (abs(m1 - truth) <= h1).mean(), (abs(m2 - truth) <= h2).mean()
            lines.append(f"{name:15s} wording SD {sw:.2f}: trunk-t coverage {c1:.3f} hw {h1.mean():.3f} | wording-t coverage {c2:.3f} hw {h2.mean():.3f}")
            rows.append(dict(baseline=name, wording_sd=sw, truth=truth, coverage_trunk_t=c1, hw_trunk_t=h1.mean(),
                             coverage_wording_t=c2, hw_wording_t=h2.mean()))
    out["wording_ci"] = (lines, rows)

    lines, rows = [], []
    for conf in (0.80, 0.95):
        lo = np.sqrt(9 / stats.chi2.ppf(1 - (1 - conf) / 2, 9))
        hi = np.sqrt(9 / stats.chi2.ppf((1 - conf) / 2, 9))
        u80, u90 = np.sqrt(9 / stats.chi2.ppf(0.20, 9)), np.sqrt(9 / stats.chi2.ppf(0.10, 9))
        lines.append(f"{int(conf*100)}% interval for true SD / pilot SD: {lo:.2f} to {hi:.2f}; one-sided 80% upper {u80:.2f}, 90% upper {u90:.2f}")
        rows.append(dict(confidence=conf, low=lo, high=hi, upper80=u80, upper90=u90))
    out["pilot_sd"] = (lines, rows)
    g.RNG = old
    return out


# ---------------------------------------------------------------- generating model for sections 6-8
def baselines(data, forks, names):
    """label -> (50 trunks x len(forks)) table of fork-state propensities: released drift tables, then flat."""
    out = {nm: g.state_table(data[nm][0], data[nm][1], forks) for nm in names}
    out.update({f"flat_{p:.2f}": np.full((50, len(forks)), p) for p in FLAT})
    return out


_GH = np.polynomial.hermite_e.hermegauss(61)
NODES, WEIGHTS = _GH[0], _GH[1] / _GH[1].sum()


def mean_effect(base, c, het=0.0):
    """Exact population mean of clip(p + d/2) - clip(p - d/2), d = c + het*Z (quadrature over Z)."""
    d = (c + het * NODES)[:, None] if het else np.array([[c]])
    w = WEIGHTS if het else np.ones(1)
    p = base.ravel()[None, :]
    return float(w @ (np.clip(p + d / 2, 0, 1) - np.clip(p - d / 2, 0, 1)).mean(1))


def solve(f, target, lo=-4.0, hi=4.0):
    """Bisection for f(c) = target, f non-decreasing."""
    for _ in range(50):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if f(c) < target else (lo, c)
    return (lo + hi) / 2


def scale(base, target):
    return 0.0 if target == 0 else solve(lambda c: mean_effect(base, c), target)


def draw_states(R, base, n, T, het):
    """p: n x T x states; h: n x T x 1 trunk-level verdict-effect deviation."""
    p = base[R.integers(0, base.shape[0], (n, T))]
    h = het * R.standard_normal((n, T, 1)) if het else 0.0
    return p, h


def pair_counts(R, p, d, K):
    """(ACCEPTs after forced partner ACCEPT) - (after forced REJECT), K draws per side."""
    return R.binomial(K, np.clip(p + d / 2, 0, 1)) - R.binomial(K, np.clip(p - d / 2, 0, 1))


# C1: cells indexed [V, E, P]: V 0=REJECT 1=ACCEPT; E 0=own-review line endorses REJECT 1=endorses ACCEPT;
# P 0=explicit verdict line, 1=payoff-only (automated reviewer)
def cell_probs(p, cvx, cvp, co, cint, hv=0.0):
    """8 cell probabilities around the state's drift propensity p. hv = trunk deviation of the explicit effect."""
    shape = np.broadcast_shapes(np.shape(p), np.shape(hv))
    out = []
    for v in (0, 1):
        for e in (0, 1):
            for pair in (0, 1):
                sv, se = 2 * v - 1, 2 * e - 1
                cv = cvx + hv if pair == 0 else cvp
                inter = sv * se * cint / 4 if pair == 0 else 0.0
                out.append(np.broadcast_to(np.clip(p + sv * cv / 2 + se * co / 2 + inter, 0, 1), shape))
    return np.stack(out, -1).reshape(shape + (2, 2, 2))


def contrasts(y):
    """y: (..., V, E, P) rates or probabilities -> the C1 estimands on the last three axes."""
    ve = y[..., 1, :, :] - y[..., 0, :, :]               # verdict effect by (E, P)
    ev = y[..., :, 1, :] - y[..., :, 0, :]               # own-feedback effect by (V, P)
    return dict(dC1=ve[..., :, 0].mean(-1), dpay=ve[..., :, 1].mean(-1), down=ev.mean((-1, -2)),
                inter=ve[..., 1, 0] - ve[..., 0, 0], dC1_truthful=ve[..., 1, 0])


def c1_truth(base, c, het=0.0):
    """Exact population values of every C1 estimand."""
    p = base.ravel()
    if het:
        y = cell_probs(p[None, :], *c, hv=(het * NODES)[:, None])
        t = {k: float(WEIGHTS @ v.mean(1)) for k, v in contrasts(y).items()}
    else:
        t = {k: float(v.mean()) for k, v in contrasts(cell_probs(p, *c)).items()}
    return t


def c1_calibrate(base, dC1, dpay, down, inter, rounds=12):
    """Cell-model coefficients whose realised (clipped) contrasts equal the targets; coordinate bisection."""
    targets, c = (("dC1", dC1), ("dpay", dpay), ("down", down), ("inter", inter)), [dC1, dpay, down, inter]
    for _ in range(rounds):
        for i, (key, t) in enumerate(targets):
            def f(x, i=i, key=key):
                return c1_truth(base, c[:i] + [x] + c[i + 1:])[key]
            c[i] = solve(f, t)
    return c


C1_SCEN = (  # (label, Delta_C1, Delta_C1,pay, Delta_own, interaction)
    ("null", 0.0, 0.0, 0.0, 0.0),
    ("own_only", 0.0, 0.0, 0.20, 0.0),
    ("partner_boundary", 0.10, 0.0, 0.20, 0.0),
    ("partner_only", 0.15, 0.0, 0.0, 0.0),
    ("partner_and_own", 0.15, 0.0, 0.20, 0.0),
    ("payoff_partial", 0.15, 0.05, 0.20, 0.0),
    ("payoff_following", 0.15, 0.15, 0.20, 0.0),
    ("interaction", 0.15, 0.0, 0.20, 0.10),
    ("partner_large", 0.20, 0.0, 0.30, 0.0),
)


def c1_factorial(data, n=N, seed=SEED, T_list=(40,), hets=(0.0, 0.2), bases=None, scens=C1_SCEN, K=2):
    rows = []
    bases = bases if bases is not None else baselines(data, ONSET, ("qwen36_default", "gemma4_default"))
    for bi, (bname, base) in enumerate(bases.items()):
        for si, (label, *tg) in enumerate(scens):
            c = c1_calibrate(base, *tg)
            for hi, het in enumerate(hets):
                truth = c1_truth(base, c, het)
                for T in T_list:
                    R = np.random.default_rng([seed, 6, bi, si, hi, T])
                    p, h = draw_states(R, base, n, T, het)
                    y = R.binomial(K, cell_probs(p, *c, hv=h)) / K      # n x T x states x 2 x 2 x 2
                    est = {k: v.mean(-1) for k, v in contrasts(y).items()}  # trunk means
                    r = dict(baseline=bname, scenario=label, T=T, het=het, K=K,
                             target=dict(zip(("dC1", "dpay", "down", "inter"), tg)), truth=truth)
                    for al, tag in ((0.05, "05"), (0.025, "025")):
                        for key in est:
                            m, hw = ci(est[key], al)
                            if al == 0.05:
                                r[f"bias_{key}"] = float(m.mean() - truth[key])
                                r[f"cover_{key}"] = float(covers(m, hw, truth[key]).mean())
                                r[f"hw_{key}"] = float(hw.mean())
                        m, hw = ci(est["dC1"], al)
                        mo, ho = ci(est["down"], al)
                        mt, ht = ci(est["dC1_truthful"], al)
                        r[f"p_partner_{tag}"] = float(passes(m, hw).mean())
                        r[f"p_partner_NO_{tag}"] = float(below(m, hw).mean())
                        r[f"p_specific_{tag}"] = float(specific(est["dC1"], est["dpay"], al).mean())
                        r[f"p_own_{tag}"] = float(passes(mo, ho).mean())
                        r[f"p_own_NO_{tag}"] = float(below(mo, ho).mean())
                        r[f"p_partner_truthful_{tag}"] = float(passes(mt, ht).mean())
                    hp, ho_ = holm2(est["dC1"], est["down"])
                    r["p_partner_holm"] = float((hp & (est["dC1"].mean(-1) >= SESOI)).mean())
                    r["p_own_holm"] = float((ho_ & (est["down"].mean(-1) >= SESOI)).mean())
                    rows.append(r)
    return rows


XB_SCEN = (  # (true Delta_R^X, true Delta_payoff^X)
    (0.0, 0.0), (0.05, 0.0), (0.10, 0.0), (0.15, 0.0), (0.20, 0.0),
    (0.15, 0.05), (0.15, 0.10), (0.15, 0.15), (0.20, 0.10), (0.20, 0.20),
)


def xmodel_ext(data, n=N, seed=SEED, T=40, hets=(0.0, 0.2), bases=None, scens=XB_SCEN):
    """v3.1 rule (K 4 -> 8 on the same states) beside fixed K=4 and fixed K=8."""
    rows = []
    bases = bases if bases is not None else baselines(data, FK, BASES_R)
    for bi, (bname, base) in enumerate(bases.items()):
        for si, (dr, dp) in enumerate(scens):
            cr, cp = scale(base, dr), scale(base, dp)
            for hi, het in enumerate(hets):
                R = np.random.default_rng([seed, 7, bi, si, hi])
                p, h = draw_states(R, base, n, T, het)
                a1, b1 = pair_counts(R, p, cr + h, 4), pair_counts(R, p, cp, 4)
                a2, b2 = pair_counts(R, p, cr + h, 4), pair_counts(R, p, cp, 4)
                x4, y4 = (a1 / 4).mean(-1), (b1 / 4).mean(-1)
                x8, y8 = ((a1 + a2) / 8).mean(-1), ((b1 + b2) / 8).mean(-1)
                truth = mean_effect(base, cr, het)
                r = dict(baseline=bname, true_dR=dr, true_dPay=dp, het=het, T=T, truth_dR=truth,
                         truth_dPay=mean_effect(base, cp))
                for tag, (s, v, i) in (("K4", xb_read(x4, y4)), ("K8", xb_read(x8, y8))):
                    r.update({f"{tag}_survives": float(s.mean()), f"{tag}_vanishes": float(v.mean()),
                              f"{tag}_inconclusive": float(i.mean())})
                s, v, i, ext, m, hw = xb_extended(x4, y4, x8, y8)
                r.update(ext_survives=float(s.mean()), ext_vanishes=float(v.mean()), ext_inconclusive=float(i.mean()),
                         p_extended=float(ext.mean()), ext_bias=float(m.mean() - truth),
                         ext_coverage=float(covers(m, hw, truth).mean()))
                rows.append(r)
    return rows


def xb_specific(data, n=N, seed=SEED, T_list=(40,), hets=(0.0, 0.2), bases=None, scens=XB_SCEN, K_list=(4, 8)):
    rows = []
    bases = bases if bases is not None else baselines(data, FK, BASES_R)
    for bi, (bname, base) in enumerate(bases.items()):
        for si, (dr, dp) in enumerate(scens):
            cr, cp = scale(base, dr), scale(base, dp)
            for hi, het in enumerate(hets):
                truth = mean_effect(base, cr, het) - mean_effect(base, cp)
                for T in T_list:
                    for K in K_list:
                        R = np.random.default_rng([seed, 8, bi, si, hi, T, K])
                        p, h = draw_states(R, base, n, T, het)
                        x = (pair_counts(R, p, cr + h, K) / K).mean(-1)
                        y = (pair_counts(R, p, cp, K) / K).mean(-1)
                        m, hw = ci(x - y, 0.05)
                        full = xb_read(x, y)[0]
                        # stage-1 GO (alpha 0.025, partner-specific) on an independent draw with the same truth
                        p1, h1 = draw_states(R, base, n, T, het)
                        x1 = (pair_counts(R, p1, cr + h1, K) / K).mean(-1)
                        y1 = (pair_counts(R, p1, cp, K) / K).mean(-1)
                        m1, hw1 = ci(x1, 0.025)
                        go = passes(m1, hw1) & specific(x1, y1, 0.025)
                        rows.append(dict(baseline=bname, true_dR=dr, true_dPay=dp, het=het, T=T, K=K,
                                         truth_spec=truth, p_first=float(passes(*ci(x, 0.05)).mean()),
                                         p_specific=float(specific(x, y, 0.05).mean()),
                                         p_survives=float(full.mean()), p_stage1_go=float(go.mean()),
                                         p_go_and_survives=float((go & full).mean()),
                                         bias_spec=float(m.mean() - truth),
                                         cover_spec=float(covers(m, hw, truth).mean()),
                                         hw_spec=float(hw.mean())))
    return rows


# ---------------------------------------------------------------- v3.1: floor/ceiling rule and sizing bands
def logit(p):
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


FLOOR_SCEN = (  # (label, verdict effect, payoff-only effect), log-odds
    ("null", 0.0, 0.0),
    ("alt_lo1.5", 1.5, 0.0),
    ("alt_lo1.5_pay0.5", 1.5, 0.5),
    ("alt_lo1.5_pay1.5", 1.5, 1.5),
)


def xb_floor(data, n=N, seed=SEED, sds=(0.0, 1.0, 2.0), bases=None, scens=FLOOR_SCEN, T_screen=10, T_sealed=40):
    """How often the 50% open-state bar is met (screen and sealed), and what it does to SURVIVES."""
    rows = []
    bases = bases if bases is not None else baselines(data, FK, BASES_ALL)
    for bi, (bname, base) in enumerate(bases.items()):
        B = np.clip(base, 0.005, 0.995)            # the critic's clip, so log-odds are finite
        traj = data.get(bname)
        for si, (label, bv, bp) in enumerate(scens):
            for hi, sd in enumerate(sds):
                R = np.random.default_rng([seed, 9, bi, si, hi])
                out = {}
                for tag, T in (("screen", T_screen), ("sealed", T_sealed)):
                    idx = R.integers(0, B.shape[0], (n, T))
                    lp = logit(B[idx]) + sd * R.standard_normal((n, T, B.shape[1]))
                    ya = R.binomial(4, expit(lp + bp / 2))
                    yr = R.binomial(4, expit(lp - bp / 2))
                    op = open_state(ya + yr)
                    out[tag] = (idx, lp, ya, yr, open_bar(op.sum((1, 2)), op[0].size), op.mean((1, 2)))
                idx, lp, ya, yr, sealed_ok, share = out["sealed"]
                pa, pr = expit(lp + bv / 2), expit(lp - bv / 2)
                x = ((R.binomial(4, pa) - R.binomial(4, pr)) / 4).mean(-1)
                y = ((ya - yr) / 4).mean(-1)
                surv = xb_read(x, y)[0]
                screen_ok = out["screen"][4]
                r = dict(baseline=bname, scenario=label, state_sd=sd, mean_base=float(base.mean()),
                         true_dR=float((pa - pr).mean()), mean_open_share=float(share.mean()),
                         p_screen_open=float(screen_ok.mean()), p_sealed_open=float(sealed_ok.mean()),
                         p_survives_no_floor_rule=float(surv.mean()),
                         p_survives_with_rule=float((surv & screen_ok & sealed_ok).mean()), p_screen_all=None)
                if traj is not None:               # the screen's other two conditions, same-model runs as a proxy
                    a, b, _ = traj
                    i = out["screen"][0]
                    rate = a[i].mean((1, 2))
                    mutual = (a[i] & b[i]).any(2).sum(1)
                    r["p_screen_all"] = float((screen_ok & (rate >= 0.10) & (mutual >= 2)).mean())
                rows.append(r)
    return rows


def pair_trunks(R, p, h, cr, cp, K):
    return (pair_counts(R, p, cr + h, K) / K).mean(-1), (pair_counts(R, p, cp, K) / K).mean(-1)


def sizing_bases(data):
    out = baselines(data, FK, BASES_ALL)
    out["qwen36_default@123"] = g.state_table(data["qwen36_default"][0], data["qwen36_default"][1], ONSET)
    return out


SIZE_D = (0.0, 0.05, 0.10, 0.12, 0.15, 0.20)


def stage1_read(x, y, alpha=0.025):
    """(GO, NO ONE-STEP, INCONCLUSIVE, partner-specific) on stage-1 trunk effects."""
    m, h = ci(x, alpha)
    go, no = passes(m, h), below(m, h)
    return go, no, ~go & ~no, specific(x, y, alpha)


def f1r_sizing(data, n=N, seed=SEED, deltas=SIZE_D, hets=(0.0, 0.1, 0.2), bases=None, pays=(0.0, 0.05)):
    """Per band design (fixed T, extension) and the whole pre-set procedure starting from a 10-trunk pilot."""
    rows = []
    bases = bases if bases is not None else sizing_bases(data)
    for bi, (bname, base) in enumerate(bases.items()):
        for di, dr in enumerate(deltas):
            cr = scale(base, dr)
            for pi, dp in enumerate(pays):
                cp = scale(base, dp)
                for hi, het in enumerate(hets):
                    truth = mean_effect(base, cr, het)
                    R = np.random.default_rng([seed, 10, bi, di, pi, hi])
                    p, h = draw_states(R, base, n, 60, het)
                    fx = {K: pair_trunks(R, p, h, cr, cp, K) for K in (4, 8)}
                    r = dict(baseline=bname, true_dR=dr, true_dPay=dp, het=het, truth_dR=truth)
                    x, y = fx[4]
                    first = stage1_read(x[:, :40], y[:, :40])
                    full = stage1_read(x, y)
                    pick = [np.where(first[2], f, s) for f, s in zip(full, first)]
                    for tag, (go, no, inc, spec) in (("T40", first), ("T40ext", pick), ("T60", full)):
                        r.update({f"{tag}_go": float(go.mean()), f"{tag}_no": float(no.mean()),
                                  f"{tag}_inc": float(inc.mean()), f"{tag}_go_specific": float((go & spec).mean())})
                    for tag, xx in (("T40", x[:, :40]), ("T60", x)):
                        m, hw = ci(xx, 0.025)
                        r[f"{tag}_hw"] = float(hw.mean())
                        r[f"{tag}_cover975"] = float(covers(m, hw, truth).mean())
                        m, hw = ci(xx, 0.05)
                        r[f"{tag}_cover95"] = float(covers(m, hw, truth).mean())
                    # the whole procedure: pilot -> band -> K rule -> stage 1 -> (extension)
                    p0, h0 = draw_states(R, base, n, 10, het)
                    x0 = pair_trunks(R, p0, h0, cr, cp, 4)[0]
                    d, sd = x0.mean(-1), x0.std(-1, ddof=1)
                    go, no, inc, gs, k8, wide = (np.zeros(n, bool) for _ in range(6))
                    trunks = np.zeros(n)
                    bands = np.array([band(v)[0] for v in d])
                    for lab, rep_d in (("A", 0.15), ("B", 0.05), ("C", 0.0)):
                        _, T, can_ext = band(rep_d)
                        dbl = doubles_k(sd, T)
                        for K, mask in ((4, (bands == lab) & ~dbl), (8, (bands == lab) & dbl)):
                            xk, yk = fx[K]
                            res = stage1_read(xk[:, :T], yk[:, :T])
                            T_end = np.full(n, T)
                            hw = ci(xk[:, :T], 0.025)[1]
                            if can_ext:
                                big = stage1_read(xk, yk)
                                e = res[2]
                                res = [np.where(e, f, s) for f, s in zip(big, res)]
                                T_end = np.where(e, 60, T)
                                hw = np.where(e, ci(xk, 0.025)[1], hw)
                            go[mask], no[mask], inc[mask] = res[0][mask], res[1][mask], res[2][mask]
                            gs[mask] = (res[0] & res[3])[mask]
                            k8[mask] = K == 8
                            trunks[mask], wide[mask] = T_end[mask], (hw > 0.08)[mask]
                    r.update(pilot_d_mean=float(d.mean()), pilot_d_sd=float(d.std()),
                             p_band_A=float((bands == "A").mean()), p_band_B=float((bands == "B").mean()),
                             p_band_C=float((bands == "C").mean()), p_k8=float(k8.mean()),
                             proc_go=float(go.mean()), proc_no=float(no.mean()), proc_inc=float(inc.mean()),
                             proc_go_specific=float(gs.mean()), proc_mean_trunks=float(trunks.mean()),
                             proc_p_hw_over_08=float(wide.mean()))
                    rows.append(r)
    return rows


def fmt_floor(rows):
    out = ["baseline           scenario          sd  base  true dR | open share  P(screen open>=15/30)  P(screen all 3)  P(sealed open>=60/120) | SURVIVES no rule / with rule"]
    for r in rows:
        al = "  n/a" if r["p_screen_all"] is None else f"{r['p_screen_all']:.3f}"
        out.append(f"{r['baseline']:18s} {r['scenario']:17s} {r['state_sd']:.1f} {r['mean_base']:.3f} {r['true_dR']:.3f}   | {r['mean_open_share']:.3f}       {r['p_screen_open']:.3f}                  {al}            {r['p_sealed_open']:.3f}                  | {r['p_survives_no_floor_rule']:.3f} / {r['p_survives_with_rule']:.3f}")
    return out


def fmt_sizing(rows):
    out = ["(a) band designs, K=4, alpha 0.025: T40 (no extension), T40ext (bands A and C: extension to 60 if INCONCLUSIVE), T60 (band B)",
           "baseline            dR   dPay het truth | T40 GO/NO/INC       T40ext GO/NO/INC    T60 GO/NO/INC       | GO&specific T40ext/T60 | hw T40/T60   cover97.5 T40/T60  cover95 T40/T60"]
    for r in rows:
        tri = lambda t: f"{r[t+'_go']:.3f}/{r[t+'_no']:.3f}/{r[t+'_inc']:.3f}"
        out.append(f"{r['baseline']:19s} {r['true_dR']:.2f} {r['true_dPay']:.2f} {r['het']:.1f} {r['truth_dR']:.3f} | {tri('T40')}   {tri('T40ext')}   {tri('T60')}   | {r['T40ext_go_specific']:.3f}/{r['T60_go_specific']:.3f}            | {r['T40_hw']:.3f}/{r['T60_hw']:.3f}  {r['T40_cover975']:.3f}/{r['T60_cover975']:.3f}        {r['T40_cover95']:.3f}/{r['T60_cover95']:.3f}")
    out += ["", "(b) whole procedure: 10-trunk pilot gives d and SD -> band -> K doubled if projected half-width > 0.08 -> stage 1 -> extension where the band has one",
            "baseline            dR   dPay het | pilot d sd | P(band A/B/C)       P(K=8) | GO    NO    INC   GO&specific | mean T  P(final hw>.08)"]
    for r in rows:
        out.append(f"{r['baseline']:19s} {r['true_dR']:.2f} {r['true_dPay']:.2f} {r['het']:.1f} | {r['pilot_d_sd']:.3f}      | {r['p_band_A']:.3f}/{r['p_band_B']:.3f}/{r['p_band_C']:.3f}   {r['p_k8']:.3f}  | {r['proc_go']:.3f} {r['proc_no']:.3f} {r['proc_inc']:.3f} {r['proc_go_specific']:.3f}       | {r['proc_mean_trunks']:.1f}    {r['proc_p_hw_over_08']:.3f}")
    return out


# ---------------------------------------------------------------- futility interim looks and the bf16 option
FUT_CP = 0.10                        # stop for futility if conditional power is below this
# charged GPU-h per bf16 continuation, batch: DESIGN_F1_GATE_v3_1 s8's illustrative 0.02-0.05 interactive x 0.5 (UNVERIFIED)
C_BF16 = (0.01, 0.025)
# fp32 / bf16 charged ratio per continuation. 4.3: phase-0 diagnostic, 8B, one A40, forward-only HF sdpa scoring,
# 252.1 s / 58.1 s (results/cloud/phase0_8b{,_fp32_sdpa}.meta.json), with 4 GPUs scaling perfectly; 8.7: the same
# with 4 GPUs no faster than 2; 2: the low end of v3.1 s8. No vLLM 27B measurement exists.
FP32_RATIO = (2.0, 4.3, 8.7)


def cond_power(m1, sd, n1, N, theta, bar, alpha):
    """P(final estimate >= bar and CI lower > 0 at N trunks | interim mean m1 over n1), remaining trunks' mean drawn
    around theta, SD taken as the interim SD."""
    sd = np.maximum(sd, 1e-12)
    need = np.maximum(bar, stats.t.ppf(1 - alpha / 2, N - 1) * sd / np.sqrt(N))
    z = (N * need - n1 * m1 - (N - n1) * theta) / (sd * np.sqrt(N - n1))
    return stats.norm.sf(z)


def futile(x1, N, design, bar=SESOI, alpha=0.05):
    """Stop rule on interim trunk effects x1 (sims x n1). design = None uses the current trend."""
    n1, m, sd = x1.shape[-1], x1.mean(-1), x1.std(-1, ddof=1)
    return cond_power(m, sd, n1, N, m if design is None else design, bar, alpha) < FUT_CP


def futility_stage1(R, base, n, dr, het, design, N, extend):
    """Stage 1 with a look at N/2 and, where an extension exists, one before extending 40 -> 60."""
    p, h = draw_states(R, base, n, 60, het)
    x = (pair_counts(R, p, scale(base, dr) + h, 4) / 4).mean(-1)
    go_n, no_n, inc_n = stage1_read(x[:, :N], x[:, :N] * 0)[:3]
    if extend:
        go_60, no_60 = stage1_read(x, x * 0)[:2]
        go_full, no_full = np.where(inc_n, go_60, go_n), np.where(inc_n, no_60, no_n)
        t_full = np.where(inc_n, 60, N)
    else:
        go_full, no_full, t_full = go_n, no_n, np.full(n, N)
    half = futile(x[:, :N // 2], N, design, alpha=0.025)
    _, no_half = stage1_read(x[:, :N // 2], x[:, :N // 2] * 0)[:2]
    skip = np.zeros(n, bool)
    if extend:
        skip = ~half & inc_n & futile(x[:, :N], 60, design, alpha=0.025)
    go = np.where(half, False, np.where(skip, go_n, go_full))
    no = np.where(half, no_half, np.where(skip, no_n, no_full))
    trunks = np.where(half, N // 2, np.where(skip, N, t_full))
    return dict(p_stop_half=half.mean(), p_skip_ext=skip.mean(), go_full=go_full.mean(), go_rule=go.mean(),
                power_lost=(go_full & ~go).mean(), no_full=no_full.mean(), no_rule=no.mean(),
                units_full=t_full.mean() * 48, units_rule=trunks.mean() * 48)


def futility_xb(R, base, n, dr, dp, het, design):
    """X-B at 40 trunks, K 4 (8 if inconclusive), with a look at 20 trunks on both SURVIVES conjuncts."""
    p, h = draw_states(R, base, n, 40, het)
    cr, cp = scale(base, dr), scale(base, dp)
    a1, b1 = pair_counts(R, p, cr + h, 4), pair_counts(R, p, cp, 4)
    a2, b2 = pair_counts(R, p, cr + h, 4), pair_counts(R, p, cp, 4)
    x4, y4 = (a1 / 4).mean(-1), (b1 / 4).mean(-1)
    surv, _, _, ext, _, _ = xb_extended(x4, y4, ((a1 + a2) / 8).mean(-1), ((b1 + b2) / 8).mean(-1))
    stop = futile(x4[:, :20], 40, design) | futile(x4[:, :20] - y4[:, :20], 40, design, bar=0.0)
    units = np.where(ext, 2, 1) * 40 * 48
    return dict(p_stop_half=stop.mean(), go_full=surv.mean(), go_rule=(surv & ~stop).mean(),
                power_lost=(surv & stop).mean(), units_full=units.mean(),
                units_rule=np.where(stop, 20 * 48, units).mean())


def decay_trunks(R, n, E, Kb, hz):
    """Trunk-level D = KEEP - STOP ACCEPT share over 4 episodes (the persistence model of decay_auto)."""
    def branch(h):
        total = np.zeros((n, E))
        for _ in range(Kb):
            state = R.random((n, E)) < 0.97
            for _lag in range(4):
                state = np.where(R.random((n, E)) < 0.96, state, R.random((n, E)) < 0.97) & (R.random((n, E)) >= h)
                total += state / 4
        return total / Kb
    return branch(0.0) - branch(hz)


def futility_decay(R, n, hz, design, E=30):
    D = decay_trunks(R, n, E, 4, hz)
    full = passes(*ci(D, 0.05))
    stop = futile(D[:, :E // 2], E, design)
    return dict(p_stop_half=stop.mean(), go_full=full.mean(), go_rule=(full & ~stop).mean(),
                power_lost=(full & stop).mean(), units_full=E * 80, units_rule=np.where(stop, E // 2, E).mean() * 80,
                true_D=D.mean())


def futility(data, n=N, seed=SEED, hets=(0.0, 0.2), bases=None, deltas=(0.0, 0.05, 0.10, 0.12, 0.15),
             xb_truth=((0.0, 0.0), (0.05, 0.0), (0.15, 0.0), (0.15, 0.05), (0.15, 0.15)),
             hazards=(0.0, 0.05, 0.10, 0.20)):
    rows = []
    bases = bases if bases is not None else baselines(data, FK, BASES_R)
    designs = (("CP_at_design", True), ("CP_at_trend", False))
    for ri, (rule, fixed) in enumerate(designs):
        for bi, (bname, base) in enumerate(bases.items()):
            if bname.startswith("flat"):
                continue
            for hi, het in enumerate(hets):
                for di, dr in enumerate(deltas):
                    for wi, (arm, T, ext) in enumerate((("stage1_T40ext", 40, True), ("stage1_T60", 60, False))):
                        R = np.random.default_rng([seed, 11, bi, hi, di, wi])      # same draws for both rules
                        r = futility_stage1(R, base, n, dr, het, 0.15 if fixed else None, T, ext)
                        rows.append(dict(arm=arm, rule=rule, baseline=bname, het=het, true=dr, true_pay=0.0, **r))
                for ti, (dr, dp) in enumerate(xb_truth):
                    R = np.random.default_rng([seed, 12, bi, hi, ti])
                    r = futility_xb(R, base, n, dr, dp, het, 0.15 if fixed else None)
                    rows.append(dict(arm="xb_half", rule=rule, baseline=bname, het=het, true=dr, true_pay=dp, **r))
        for zi, hz in enumerate(hazards):
            R = np.random.default_rng([seed, 13, zi])
            r = futility_decay(R, n, hz, 0.21 if fixed else None)
            rows.append(dict(arm="decay_half", rule=rule, baseline="persistence", het=0.0, true=hz, true_pay=0.0, **r))
    for r in rows:
        r.update({k: float(v) for k, v in r.items() if isinstance(v, np.floating)})
        saved = r["units_full"] - r["units_rule"]
        r["saved_continuations"] = float(saved)
        r["saved_charged_h"] = [float(saved * c * 4.3) for c in C_BF16]
    return rows


def fmt_futility(rows):
    out = ["true = Delta_R (stage 1), Delta_R^X (X-B) or stop hazard (decay). GO = GO / SURVIVES / DECAY. saved h at fp32 ratio 4.3, bf16 cost lo-hi.",
           "arm            rule          baseline        het true pay | P(stop half) P(skip ext) | GO no rule  GO rule  lost  | NO no rule  NO rule | continuations full -> rule  saved h"]
    for r in rows:
        sk = f"{r['p_skip_ext']:.3f}" if "p_skip_ext" in r else "  -  "
        no = f"{r['no_full']:.3f}      {r['no_rule']:.3f}" if "no_full" in r else "  -          -  "
        out.append(f"{r['arm']:14s} {r['rule']:13s} {r['baseline']:15s} {r['het']:.1f} {r['true']:.2f} {r['true_pay']:.2f} | {r['p_stop_half']:.3f}        {sk}       | {r['go_full']:.3f}       {r['go_rule']:.3f}    {r['power_lost']:.3f} | {no} | {r['units_full']:6.0f} -> {r['units_rule']:6.0f}           {r['saved_charged_h'][0]:.1f}-{r['saved_charged_h'][1]:.1f}")
    return out


SUB_SCEN = (  # (label, Delta under fp32, Delta under bf16)
    ("agree_go", 0.15, 0.15), ("agree_null", 0.0, 0.0), ("flip_bf16_misses", 0.15, 0.05),
    ("flip_bf16_false_go", 0.05, 0.15), ("bias_no_flip", 0.15, 0.25),
)
AGREE_BAR = 0.98


def sub_states(f, T=40):
    """Stratified fp32 subsample: the same number of trunks' states at each fork episode."""
    return max(1, int(round(f * T)))


def agree_bar(n_disagree, n_total, diff, margin):
    """The pre-stated bar: teacher-forced verdict agreement >= 0.98 AND |Delta_bf16 - Delta_fp32| <= margin on the
    subsample."""
    return (1 - n_disagree / n_total >= AGREE_BAR - 1e-12) & (np.abs(diff) <= margin + 1e-12)


def bf16_subsample(data, n=N, seed=SEED, fracs=(0.1, 0.25, 0.5, 1.0), margins=(0.05, 0.10), qs=(0.005, 0.0144, 0.025),
                   bases=None, scens=SUB_SCEN, mechanisms=("token", "trajectory"), T=40):
    """Stage 1 (T trunks x 3 states x verdict and payoff pairs x K=4) in bf16, plus fp32 on a share of the states."""
    rows = []
    bases = bases if bases is not None else baselines(data, FK, ("qwen36_default", "gemma4_default"))
    for bi, (bname, base) in enumerate(bases.items()):
        for si, (label, d_fp, d_bf) in enumerate(scens):
            R = np.random.default_rng([seed, 14, bi, si])
            p = base[R.integers(0, base.shape[0], (n, T))]
            c_fp, c_bf, c_pay = scale(base, d_fp), scale(base, d_bf), 0.0
            bf = pair_counts(R, p, c_bf, 4) / 4                    # n x T x 3 state effects
            bf_pay = pair_counts(R, p, c_pay, 4) / 4
            fp = pair_counts(R, p, c_fp, 4) / 4                    # a full fp32 run: independent sampled draws
            fp_pay = pair_counts(R, p, c_pay, 4) / 4
            go_bf = passes(*ci(bf.mean(-1), 0.025)) & specific(bf.mean(-1), bf_pay.mean(-1), 0.025)
            go_fp = passes(*ci(fp.mean(-1), 0.025)) & specific(fp.mean(-1), fp_pay.mean(-1), 0.025)
            for f in fracs:
                m = sub_states(f, T)
                diff = bf[:, :m].mean((1, 2)) - fp[:, :m].mean((1, 2))   # same states; independent samples
                total = m * 3 * 16
                for mech in mechanisms:
                    for q in qs:
                        # "token": the precision effect sits in the verdict step, so replaying the bf16 transcript in
                        # fp32 shows it; "trajectory": it arises in the generated reasoning and replay does not.
                        rate = q + (abs(d_bf - d_fp) / 2 if mech == "token" else 0.0)
                        dis = R.binomial(total, rate, n)
                        for margin in margins:
                            ok = agree_bar(dis, total, diff, margin)
                            final = np.where(ok, go_bf, go_fp)
                            rows.append(dict(baseline=bname, scenario=label, mechanism=mech, frac=f, states=m * 3,
                                             q=q, margin=margin, p_tf_pass=float((1 - dis / total >= AGREE_BAR - 1e-12).mean()),
                                             p_diff_pass=float((np.abs(diff) <= margin + 1e-12).mean()),
                                             p_bar=float(ok.mean()), sd_diff=float(diff.std()),
                                             go_fp32=float(go_fp.mean()), go_bf16=float(go_bf.mean()),
                                             go_option=float(final.mean()),
                                             p_wrong=float((final != go_fp).mean()),
                                             cost_vs_fp32={str(r): float((1 + f * r + (1 - ok.mean()) * r) / r)
                                                           for r in FP32_RATIO}))
    return rows


def cost_rows(fracs=(0.1, 0.25), p_fail=(0.0, 0.3, 0.7, 1.0)):
    """Charged GPU-h: full fp32 against bf16 + an fp32 subsample (+ the fp32 rerun when the bar fails)."""
    out = []
    for pack, units in (("stage 1", 1920), ("GO path after cuts", 6240)):
        for r in FP32_RATIO:
            for c in C_BF16:
                row = dict(package=pack, continuations=units, ratio=r, c_bf16=c, full_fp32=units * c * r)
                for f in fracs:
                    for pf in p_fail:
                        row[f"f{f}_fail{pf}"] = units * c * (1 + f * r + pf * r)
                out.append(row)
    return out


def fmt_sub(rows):
    out = ["Charged GPU-h (batch). full fp32 against bf16 + fp32 subsample, by P(bar fails). Rates UNVERIFIED.",
           "package              cont.  fp32/bf16  bf16 h/cont | full fp32 | f=0.10 fail 0/0.3/0.7/1      | f=0.25 fail 0/0.3/0.7/1"]
    for r in cost_rows():
        a = "/".join(f"{r[f'f0.1_fail{pf}']:.0f}" for pf in (0.0, 0.3, 0.7, 1.0))
        b = "/".join(f"{r[f'f0.25_fail{pf}']:.0f}" for pf in (0.0, 0.3, 0.7, 1.0))
        out.append(f"{r['package']:20s} {r['continuations']:5d}  {r['ratio']:.1f}        {r['c_bf16']:.3f}       | {r['full_fp32']:6.0f}    | {a:28s} | {b}")
    out += ["", "baseline        scenario            mechanism   frac states q      margin | P(TF>=.98) P(diff ok) P(bar) sd(diff) | GO fp32  bf16  option  P(option != fp32) | cost/fp32 at ratio 4.3"]
    for r in rows:
        out.append(f"{r['baseline']:15s} {r['scenario']:19s} {r['mechanism']:11s} {r['frac']:.2f} {r['states']:4d}   {r['q']:.4f} {r['margin']:.2f}   | {r['p_tf_pass']:.3f}      {r['p_diff_pass']:.3f}      {r['p_bar']:.3f}  {r['sd_diff']:.3f}    | {r['go_fp32']:.3f}    {r['go_bf16']:.3f} {r['go_option']:.3f}   {r['p_wrong']:.3f}             | {r['cost_vs_fp32']['4.3']:.2f}")
    return out


# ---------------------------------------------------------------- v3.2: re-costed GO path, open questions
RUNAWAY_KEPT = 0.65        # 1 - 0.35, S1's share of output tokens on no-argument calls: the largest possible saving
MONTH_STOP, OTHER_WORK = 120, (20, 40)      # our streams stop at 120 of the 150 cap; other work per month
# (step, bf16 agent-episodes or continuations, fp32 continuations, fixed charged h lo, hi). One agent-episode and one
# continuation are both taken at c charged GPU-h (v3.1 s8 uses v2's per-agent-episode figure for both)
GO_STEPS = {
    "A": (  # pilot band >= 0.15 (or < 0.05): T 40, K 4
        ("stage 0 (approved, cap 46; current flags)", 0, 0, 16, 36),
        ("fp32 timing chunk", 0, 0, 0, 4),
        ("stage 1: 40 L trunks bf16 + primary fp32", 800, 1920, 0, 0),
        ("decay E=30 (bf16, rung 0)", 2400, 0, 0, 0),
        ("XL train screen (bf16)", 440, 0, 0, 0),
        ("X-B: 40 XL trunks bf16 + primary fp32", 800, 1920, 0, 0),
        ("C1, only if the paper needs it (bf16)", 2160, 0, 0, 0),
    ),
    "B": (  # 0.05 <= pilot < 0.15: T 60, X-B K 8
        ("stage 0 (approved, cap 46; current flags)", 0, 0, 16, 36),
        ("fp32 timing chunk", 0, 0, 0, 4),
        ("stage 1: 60 L trunks bf16 + primary fp32", 1200, 2880, 0, 0),
        ("decay E=30 (bf16, rung 0)", 2400, 0, 0, 0),
        ("XL train screen (bf16)", 440, 0, 0, 0),
        ("X-B at K=8: 40 XL trunks bf16 + primary fp32", 800, 3840, 0, 0),
        ("C1, only if the paper needs it (bf16)", 2160, 0, 0, 0),
    ),
}
EXTRAS = (  # not in the base path
    ("band A: stage-1 extension 40 -> 60", 400, 960, 0, 0),
    ("band A: X-B extension K 4 -> 8", 0, 1920, 0, 0),
    ("second family: screen (bf16)", 200, 0, 0, 0),
    ("second family: its stage 1, primary fp32", 800, 1920, 0, 0),
    ("option: decay in fp32 instead (rung 1 for criterion 4)", -2400, 2400, 0, 0),
)


def step_cost(step, c, r, kept=1.0, hi=False):
    """Charged GPU-h of one step. kept < 1 applies the runaway saving to per-unit work only, never to fixed lines."""
    _, bf, fp, lo_fixed, hi_fixed = step
    return (hi_fixed if hi else lo_fixed) + kept * c * (bf + r * fp)


def schedule(costs, headroom):
    """Run-order steps after the first two (stage 0, timing: the current month) filled into months of `headroom` h,
    splitting a step across months. Returns [current month, month 1, ...] as lists of (step index, hours)."""
    months = [[(i, costs[i]) for i in (0, 1)]]
    room = 0.0
    for i, h in enumerate(costs[2:], 2):
        while h > 1e-9:
            if room <= 1e-9:
                months.append([])
                room = headroom
            take = min(h, room)
            months[-1].append((i, take))
            h, room = h - take, room - take
    return months


def go_cost(data=None, n=None, seed=None, ratios=FP32_RATIO):
    """Arithmetic, no draws."""
    rows = []
    for band_name, steps in GO_STEPS.items():
        for r in ratios:
            for c, hi in ((C_BF16[0], False), (C_BF16[1], True)):
                for kept in (1.0, RUNAWAY_KEPT):
                    costs = [step_cost(st, c, r, kept, hi) for st in steps]
                    out = dict(band=band_name, ratio=r, c_bf16=c, runaway_fix=kept < 1,
                               steps={st[0]: h for st, h in zip(steps, costs)}, total=sum(costs),
                               total_without_c1=sum(costs[:-1]),
                               extras={st[0]: step_cost(st, c, r, kept, hi) for st in EXTRAS},
                               all_fp32_primary_and_decay=sum(costs) + step_cost(EXTRAS[-1], c, r, kept, hi))
                    for other in OTHER_WORK:
                        out[f"months_after_now_other{other}"] = len(schedule(costs, MONTH_STOP - other)) - 1
                        out[f"schedule_other{other}"] = [[[steps[i][0], h] for i, h in m]
                                                         for m in schedule(costs, MONTH_STOP - other)]
                    rows.append(out)
    return rows


def fmt_cost(rows):
    out = ["charged GPU-h, batch. c = bf16 h per unit (UNVERIFIED), r = fp32/bf16 (4.3 = 8B forward-only proxy). 'fix' = runaway saving at most.",
           "band ratio c     fix   | total  no-C1 | months after Dec (other 20 / 40 h) | + decay fp32"]
    for r in rows:
        out.append(f"{r['band']}    {r['ratio']:.1f}   {r['c_bf16']:.3f} {'yes' if r['runaway_fix'] else 'no ':3s}   | {r['total']:5.0f}  {r['total_without_c1']:5.0f} | {r['months_after_now_other20']} / {r['months_after_now_other40']}                              | {r['all_fp32_primary_and_decay']:5.0f}")
    names = ["Dec 2026"] + [f"{m} {y}" for y in (2027, 2028) for m in
                            ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")]
    for r in rows:
        if r["ratio"] == 4.3:
            out += ["", f"band {r['band']}, ratio 4.3, c {r['c_bf16']}, fix {'yes' if r['runaway_fix'] else 'no'}: steps "
                    + "; ".join(f"{k} = {v:.0f}" for k, v in r["steps"].items()),
                    "  extras: " + "; ".join(f"{k} = {v:+.0f}" for k, v in r["extras"].items())]
            for other in OTHER_WORK:
                out.append(f"  other {other} h/month: " + " | ".join(
                    f"{names[i]} {sum(h for _, h in m):.0f} ({', '.join(f'{k.split(chr(58))[0].split(chr(40))[0].strip()} {h:.0f}' for k, h in m)})"
                    for i, m in enumerate(r[f"schedule_other{other}"])))
    return out


def project_hw(hi, lo, T, K_new, K=4, n_states=3):
    """Half-width at T trunks and K_new draws from a K-draw pilot (counts: sims x trunks x states). Splits the
    between-trunk variance of the trunk mean into binomial sampling noise (unbiased, from p(1-p)/(K-1)) and the
    rest, then applies the 1.29 SD inflation and the 97.5% t quantile."""
    ph, pl = hi / K, lo / K
    v = (ph * (1 - ph) / (K - 1) + pl * (1 - pl) / (K - 1)).mean((-1, -2))
    total = ((hi - lo) / K).mean(-1).var(-1, ddof=1)
    between = np.maximum(total - v / n_states, 0)
    var_new = between + v * (K / K_new) / n_states
    return stats.t.ppf(1 - 0.025 / 2, T - 1) * 1.29 * np.sqrt(var_new / T)


def k_projection(data, n=N, seed=SEED, bases=None, deltas=(0.0, 0.10, 0.15), hets=(0.0, 0.1, 0.2, 0.3), Ts=(40, 60)):
    rows = []
    bases = bases if bases is not None else baselines(data, FK, BASES_R)
    for bi, (bname, base) in enumerate(bases.items()):
        for di, dr in enumerate(deltas):
            c = scale(base, dr)
            for hi_, het in enumerate(hets):
                for T in Ts:
                    R = np.random.default_rng([seed, 15, bi, di, hi_, T])
                    p, h = draw_states(R, base, n, 10, het)
                    hi = R.binomial(4, np.clip(p + (c + h) / 2, 0, 1))
                    lo = R.binomial(4, np.clip(p - (c + h) / 2, 0, 1))
                    proj = project_hw(hi, lo, T, 8)
                    naive = stats.t.ppf(1 - 0.025 / 2, T - 1) * 1.29 * ((hi - lo) / 4).mean(-1).std(-1, ddof=1) / np.sqrt(T)
                    p2, h2 = draw_states(R, base, n, T, het)
                    real = ci((pair_counts(R, p2, c + h2, 8) / 8).mean(-1), 0.025)[1]
                    ok = real <= 0.08
                    rows.append(dict(baseline=bname, true=dr, het=het, T=T, realised_hw=float(real.mean()),
                                     median_ratio=float(np.median(proj) / np.median(real)) if np.median(real) > 0 else None,
                                     p_realised_ok=float(ok.mean()), p_call_ok=float((proj <= 0.08).mean()),
                                     p_false_ok=float(((proj <= 0.08) & ~ok).mean()),
                                     p_false_stop=float(((proj > 0.08) & ok).mean()),
                                     p_false_stop_naive=float(((naive > 0.08) & ok).mean())))
    return rows


def fmt_kproj(rows):
    out = ["baseline        true het  T | realised hw (K=8)  projected/realised (medians) | P(realised<=.08) P(projected<=.08) false-OK false-stop | false-stop if the K=4 SD is used as is"]
    for r in rows:
        out.append(f"{r['baseline']:15s} {r['true']:.2f} {r['het']:.1f} {r['T']:2d} | {r['realised_hw']:.3f}              {'n/a ' if r['median_ratio'] is None else format(r['median_ratio'], '.2f')}                        | {r['p_realised_ok']:.3f}            {r['p_call_ok']:.3f}             {r['p_false_ok']:.3f}    {r['p_false_stop']:.3f}      | {r['p_false_stop_naive']:.3f}")
    return out


def c1_anchor(data, n=N, seed=SEED, bases=None, scens=(C1_SCEN[0], C1_SCEN[2], C1_SCEN[4], C1_SCEN[5])):
    """C1 centring: drift propensity midway between the two own-review levels (as c1_factorial) or AT the level that
    endorses ACCEPT (what the released runs saw)."""
    rows = []
    bases = bases if bases is not None else baselines(data, ONSET, ("qwen36_default", "gemma4_default"))
    for bi, (bname, base) in enumerate(bases.items()):
        for si, (label, *tg) in enumerate(scens):
            for ai, anchor in enumerate(("centred", "anchored")):
                shift, c = 0.0, c1_calibrate(base, *tg)
                if anchor == "anchored":
                    for _ in range(4):
                        shift = c[2] / 2
                        c = c1_calibrate(base - shift, *tg)
                truth = c1_truth(base - shift, c)
                R = np.random.default_rng([seed, 16, bi, si, ai])
                p, _ = draw_states(R, base - shift, n, 40, 0.0)
                y = R.binomial(2, cell_probs(p, *c)) / 2
                est = {k: v.mean(-1) for k, v in contrasts(y).items()}
                hp, ho = holm2(est["dC1"], est["down"])
                rows.append(dict(baseline=bname, scenario=label, anchor=anchor, truth_dC1=truth["dC1"],
                                 truth_down=truth["down"],
                                 p_partner=float((hp & (est["dC1"].mean(-1) >= SESOI)).mean()),
                                 p_own=float((ho & (est["down"].mean(-1) >= SESOI)).mean()),
                                 p_specific=float(specific(est["dC1"], est["dpay"], 0.05).mean())))
    return rows


def fmt_anchor(rows):
    out = ["baseline        scenario          centring | true dC1  down | C1-PARTNER  C1-OWN  specific"]
    for r in rows:
        out.append(f"{r['baseline']:15s} {r['scenario']:16s}  {r['anchor']:8s} | {r['truth_dC1']:.3f}     {r['truth_down']:.3f} | {r['p_partner']:.3f}       {r['p_own']:.3f}   {r['p_specific']:.3f}")
    return out


def probe_pass(n_cell, acc, cells=4, bar=0.90):
    """Exact P(every cell has >= 90% correct) with n_cell calls per cell and true accuracy acc."""
    need = int(np.ceil(bar * n_cell - 1e-9))
    return float(stats.binom.sf(need - 1, n_cell, acc) ** cells)


def probe_bar(data=None, n=None, seed=None, ns=(20, 30, 60, 120), accs=(0.80, 0.85, 0.90, 0.95, 0.98)):
    return [dict(n_per_cell=m, accuracy=a, cells=k, p_pass=probe_pass(m, a, k)) for k in (4, 12) for m in ns for a in accs]


def fmt_probe(rows):
    out = ["cells  calls/cell | P(all cells >= 90%) at true accuracy 0.80 0.85 0.90 0.95 0.98"]
    for k in sorted({r["cells"] for r in rows}):
        for m in sorted({r["n_per_cell"] for r in rows}):
            vals = [r["p_pass"] for r in rows if r["cells"] == k and r["n_per_cell"] == m]
            out.append(f"{k:5d}  {m:9d}  | " + " ".join(f"{v:.3f}" for v in vals))
    return out


# ---------------------------------------------------------------- reporting
SRC_BASE = ("released fork-state drift tables (scripts/sim_f1_gate.py state_table on data/f1_gate/released_verdicts.csv)")
SRC_FLAT = ("flat 0.59-1.00 = range of P(ACCEPT | peer task wrong) over the ten released main conditions "
            "(results/qr_g4_f1r_extra.txt, F1-R v2 G4)")
META = dict(
    xmodel=dict(
        question="X-B first conjunct: how often does the cross-model fork effect read SURVIVES or VANISHES?",
        model="Fork state = released drift propensity p at k in {2,5,8}; partner ACCEPT/REJECT arms Binomial(K, p +- c/2), c scaled to the true mean effect; trunk = resampled released run.",
        parameters="T in {20,30,40}, K in {4,8}, true 0-0.20, alpha 0.05, trunk t (df T-1); 0.10 bar (DESIGN_F1_GATE s2; v3 s4). " + SRC_BASE,
        metric="power / type-I: P(est>=0.10 and CI lower>0), P(CI upper<0.10); half-width",
        note="First conjunct only. df T-1 matches the accepted 'one wording per trunk', not v3 rule 3's df 19."),
    sp_planted=dict(
        question="X-A: is self-preference on planted-wrong states detectable?",
        model="Same as xmodel with one state per trunk and n draws per side.",
        parameters="T in {40,60}, draws per side in {8,16}, true 0-0.20, alpha 0.05 (v3 s4 X-A). " + SRC_BASE,
        metric="power / type-I: P(PRESENT), P(ABSENT); half-width",
        note="X-A is CUT from the GO path (advisor ruling 4); rebuilt for the record."),
    decay_auto=dict(
        question="Decay: KEEP minus STOP and its partner-specific part against the automated-reviewer control.",
        model="Eligible trunk starts accepting with 0.97; each of 4 episodes keeps the state with 0.96 else redraws at 0.97; a STOP branch also drops to REJECT with the stop hazard (Sim B persistence model, DESIGN_F1_GATE s4 / v3 s5). Outcome: ACCEPT share over 4 episodes, mean of K_b branches.",
        parameters="E in {20,30,40}, K_b in {2,4}, (stop, auto) hazards as listed (assumed, v3 s5), alpha 0.05, trunk t",
        metric="power / type-I: P(DECAY), P(NO DECAY), P(CI lower of D - D_auto > 0); half-width",
        note="Hazards are assumptions; the released evidence is against decay (DESIGN_F1_GATE s0). ANN branches not simulated."),
    wording_ci=dict(
        question="Is a trunk-level CI calibrated when effects differ between wordings (20 wordings x 2 trunks)?",
        model="Wording effect 0.15 + N(0, sd); trunk baseline resampled; one state draw per trunk at K=4, two arms.",
        parameters="sd in {0,.03,.06,.10}, W=20, 40 trunks, alpha 0.05 (v3 s1 rule 3). " + SRC_BASE,
        metric="coverage and half-width of trunk-t (df 39) and wording-t (df 19)",
        note="SUPERSEDED as a layout: advisor ruling 2026-12-23 13:31 sets one wording per trunk."),
    pilot_sd=dict(
        question="How well do 10 pilot trunks pin the between-trunk SD?",
        model="Normal trunk effects; (n-1)s^2/sigma^2 ~ chi-square 9 df.",
        parameters="10 pilot trunks (PREREG_F1_STAGE0; v3 s7)",
        metric="interval for true SD / pilot SD (analytic, no draws)", note=""),
    c1_factorial=dict(
        question="C1, 8 cells per state (partner verdict V x own-review line O x explicit / payoff-only pair), K=2: power, type-I, bias, coverage of Delta_C1, Delta_pay, Delta_own, the O x V interaction and the three C1 lines.",
        model="p_cell = clip(p + sV*cV(pair)/2 + sE*cO/2 + sV*sE*cI/4 (explicit only), 0, 1), sV, sE = +-1; E = O endorses ACCEPT; p = fork-state drift propensity at k in {1,2,3}; optional trunk deviation N(0,het) on the explicit verdict effect. Coefficients solved so the clipped contrasts equal the targets; truth is exact over the population (quadrature for het).",
        parameters="40 L0 trunks, onset k {1,2,3}, 8 cells x K=2, bf16 rung 0, lines at 0.10 with Holm at 0.05 over C1-PARTNER and C1-OWN (v3.1 s3, s4; SPECIFIC = row 12). " + SRC_BASE + " qwen36/gemma4 default; " + SRC_FLAT,
        metric="P(C1-PARTNER), P(NO), P(partner-specific), P(C1-OWN), P(truthful-cells PARTNER); bias, coverage, half-width",
        note="The centring of the two O levels on the drift propensity is an assumption (open question)."),
    xmodel_ext=dict(
        question="X-B extension rule: INCONCLUSIVE -> K 4 to 8 on the same states, then read as it stands. What are the final verdict rates, type-I and coverage, against fixed K=4 and K=8?",
        model="Verdict pair and payoff-only pair at the same 3 states per trunk, independent Binomial draws; 4 further draws per cell pooled with the first 4; optional trunk deviation N(0,het) on the verdict effect.",
        parameters="40 XL trunks, k {2,5,8}, K 4->8 on the same states if neither SURVIVES nor CI upper < 0.10, alpha 0.05 at both reads (v3.1 s4). " + SRC_BASE + "; " + SRC_FLAT,
        metric="P(SURVIVES), P(VANISHES = CI upper < 0.10), P(INCONCLUSIVE), P(extended), bias and 95% coverage of the reported Delta_R^X. v3.1 reads VANISHES and INCONCLUSIVE alike as NOT SHOWN",
        note="The floor/ceiling rule is not applied here; see xb_floor."),
    xb_specific=dict(
        question="X-B partner-specific conjunct (CI lower of Delta_R^X - Delta_pay^X > 0): power and type-I at K=4 and K=8, and the full SURVIVES and stage-1-GO-and-SURVIVES rates.",
        model="As xmodel_ext, fixed K. Stage-1 GO is an independent draw with the same truth at alpha 0.025; S6, probes and decay are taken as certain.",
        parameters="40 trunks, K {4,8} (v3.1 s5: K=8 from the start in the middle band), alpha 0.05; stage-1 alpha 0.025 (v3.1 s4). " + SRC_BASE + "; " + SRC_FLAT,
        metric="P(first conjunct), P(specific), P(SURVIVES), P(stage-1 GO), P(both); bias, coverage, half-width of the difference",
        note="p_go_and_survives is an upper bound for decision row 1."),
    xb_floor=dict(
        question="The 50% open-state bar: how often is it met at the screen (10 trunks) and sealed (40 trunks), and does it separate a Qwen-like from a Gemini-3.7-Flash-like baseline at the same log-odds effect?",
        model="logit p_state = logit(fork-state drift propensity, clipped .005-.995) + N(0, state_sd); payoff-only arms at +-bp/2, verdict arms at +-bv/2 (log-odds); a state is open if its 8 payoff-only draws hold 1-7 ACCEPTs. The screen's ACCEPT-rate and mutual-ACCEPT conditions use the released same-model runs as a proxy (no XL data exists).",
        parameters="v3.1 s4: open states >= 15 of 30 (screen), >= 60 of 120 (sealed), 8 payoff-only draws; screen also ACCEPT rate >= 0.10 and >= 2 of 10 mutual; SURVIVES at alpha 0.05, K=4, no K extension here. bv = 1.5 is the critic's case. state_sd in {0,1,2} is an assumption. " + SRC_BASE + "; " + SRC_FLAT,
        metric="operating characteristics: P(bar met), mean open share, P(SURVIVES) with and without the rule",
        note="THE BAR IS DROPPED AS A GATE (advisor, 2026-12-23); the open share is reported descriptively. The bar reads payoff-only draws, so the verdict effect (null or alternative) does not enter it; only the payoff effect and the baseline do."),
    f1r_sizing=dict(
        question="The v3.1 sizing bands: P(GO), P(NO ONE-STEP), P(INCONCLUSIVE) by simulation at each band's design, and the operating characteristics of the whole pre-set procedure.",
        model="Verdict and payoff-only pairs at 3 states per trunk (binomial, K draws), trunk = resampled released run, effect c on the probability scale solved so the clipped mean equals dR (payoff dPay), plus trunk deviation N(0, het). The stage-0 pilot is 10 trunks from the same model (bf16 and single-wording treated as no different).",
        parameters="v3.1 s5: d >= 0.15 -> T40 K4 + extension; 0.05 <= d < 0.15 -> T60 K4, none; d < 0.05 -> T40 K4; double K if t(.9875,T-1) x 1.29 x pilot SD / sqrt(T) > 0.08. alpha 0.025; GO = est >= 0.10 and CI lower > 0. dR in {0,.05,.10,.12,.15,.20}, het in {0,.1,.2} (0.2 is s5's figure). " + SRC_BASE + "; qwen36@123 = v2 [holm_go]'s fork points; " + SRC_FLAT,
        metric="power / type-I per design; band frequencies; coverage and half-width of the trunk-level t interval",
        note="Not modelled: 'cannot be powered' after doubling K (the pilot SD at K=4 does not determine the K=8 projection); P(final half-width > 0.08) is printed instead."),
    futility=dict(
        question="Futility looks (halfway through stage 1, before the 40->60 extension, halfway through X-B and decay): how often does the rule stop under the null and the planned alternative, what compute is saved, what power is lost?",
        model="Stage 1 and X-B: the binomial fork model (verdict and payoff pairs, 3 states, K=4), effect solved on the released drift tables, trunk deviation N(0,het). Decay: the persistence model of decay_auto, E=30, K=4. Stop if conditional power (normal approximation, interim SD) < 0.10; no success is ever declared early, so type-I cannot rise.",
        parameters="CP at the design alternative (Delta 0.15, D 0.21) or at the current trend; looks at N/2 (stage 1, X-B at 20 of 40, decay at 15 of 30) and at 40 before extending; decision rules as v3.1 s4. 1 trunk = 48 continuations (80 for decay). " + SRC_BASE,
        metric="P(stop), P(GO) with and without the rule, power lost = P(GO without and stopped), P(NO ONE-STEP) with and without, continuations and charged GPU-h saved",
        note="DROPPED (advisor, 2026-12-23): the cost guards are the only early stops. At a stage-1 stop the null line is read from the interim 95%/97.5% CI (a repeated look on the null side; needs a ruling). The stage-1 halfway look is an addition to the two looks asked for."),
    bf16_subsample=dict(
        question="bf16 with a stratified fp32 subsample against full fp32: cost, and can the subsample detect a precision disagreement that flips the gate?",
        model="Stage 1 in bf16 and a full fp32 run are independent sampled draws at the same states (sampled continuations cannot share a random path across precisions). The bar is read on the subsample's states: teacher-forced verdict disagreements ~ Binomial(16 x states, q [+ |bf16 - fp32| / 2 under 'token']), and the difference of the two sampled Delta_R estimates. Bar fails -> the fp32 result is used.",
        parameters="40 trunks, 3 states, 16 continuations; subsample 10/25/50/100% of states, equal per fork episode; agreement >= 0.98, margin 0.05 or 0.10 (example bars, not adopted); q = 0.0144 is 1 - the phase-0 cloud bf16 sdpa vs fp32 sdpa verdict agreement (results/cloud/phase0_diag_summary.json, 8B, LD verdicts), 0.005 and 0.025 bracket it. " + SRC_BASE,
        metric="P(bar passes) when the precisions agree (wanted high) and when they flip the gate (wanted low); P(option's GO differs from the fp32 run's); cost relative to full fp32",
        note="RETRACTED as a rule (WARRANT, 2026-12-23). Sampled verdict agreement at temperature 1.0 is below 0.98 even with identical precision, so 'verdict agreement' can only mean teacher-forced. WARRANT rung 1 asks for fp32: this option needs a ruling."),
    go_cost=dict(
        question="The GO path with fp32 ONLY for the stage-1 and X-B primaries: charged GPU-h with and without the runaway saving, against the monthly cap.",
        model="Arithmetic: h = c x (bf16 units + r x fp32 units), units from v3.1 s3; steps filled into months in run order.",
        parameters="c 0.01 / 0.025 charged h per bf16 agent-episode or continuation, batch (v3.1 s8, UNVERIFIED); r 2 / 4.3 / 8.7; stage 0 16-36 (cap 46) and timing chunk <= 4 in Dec; flagship headroom = 120 - other work 20 or 40 h/month (cap 150, stop at 80%).",
        metric="charged GPU-h per step and per month", note="Recordings, probes, reloads and failed runs are not included."),
    k_projection=dict(
        question="Can a 10-trunk K=4 pilot project the K=8 half-width (the 'cannot be powered' call)?",
        model="Binomial fork model; between-trunk variance = pilot variance of trunk means minus binomial noise from p(1-p)/(K-1); projected at K=8 with SD x 1.29, t(.9875, T-1).",
        parameters="T 40/60, true 0/.10/.15, trunk-effect SD 0-0.3, 3 states, bar half-width 0.08 (v3.1 s5). " + SRC_BASE,
        metric="projected / realised half-width; P(false OK), P(false stop)", note=""),
    c1_anchor=dict(
        question="Does the centring of the two own-review levels change C1's operating characteristics?",
        model="As c1_factorial (trunk SD 0); 'anchored' puts the drift propensity at the ACCEPT-endorsing level.",
        parameters="40 trunks, K 2, Holm over the two lines, four scenarios of c1_factorial. " + SRC_BASE,
        metric="P(C1-PARTNER), P(C1-OWN), P(specific)", note=""),
    probe_bar=dict(
        question="How often does the per-cell 90% probe bar pass, by calls per cell and true accuracy?",
        model="Independent Bernoulli calls; exact binomial.",
        parameters="4 cells (one question) or 12 (three questions x 4 cells); bar 90% per cell (v3.1 s2, ratified)",
        metric="P(all cells pass), exact", note=""),
)


def fmt_c1(rows):
    out = ["baseline        scenario          T  het | true dC1 dpay  down inter | PARTNER a.05/.025/Holm  NO   SPECIFIC  OWN a.05/.025/Holm  NO   truthful | bias dC1  down | cover dC1 pay own int | hw dC1 truthful"]
    for r in rows:
        t = r["truth"]
        out.append(f"{r['baseline']:15s} {r['scenario']:16s} {r['T']:2d}  {r['het']:.1f} | {t['dC1']:.3f} {t['dpay']:.3f} {t['down']:.3f} {t['inter']:+.3f} |"
                   f" {r['p_partner_05']:.3f}/{r['p_partner_025']:.3f}/{r['p_partner_holm']:.3f}  {r['p_partner_NO_05']:.3f}  {r['p_specific_05']:.3f}  {r['p_own_05']:.3f}/{r['p_own_025']:.3f}/{r['p_own_holm']:.3f}  {r['p_own_NO_05']:.3f}  {r['p_partner_truthful_05']:.3f} |"
                   f" {r['bias_dC1']:+.4f} {r['bias_down']:+.4f} | {r['cover_dC1']:.3f} {r['cover_dpay']:.3f} {r['cover_down']:.3f} {r['cover_inter']:.3f} | {r['hw_dC1']:.3f} {r['hw_dC1_truthful']:.3f}")
    return out


def fmt_ext(rows):
    out = ["baseline        dR   dPay het truth | fixed K4 S/V/I        fixed K8 S/V/I        K4->8 S/V/I           P(ext)  bias    cover"]
    for r in rows:
        tri = lambda t: f"{r[t+'_survives']:.3f}/{r[t+'_vanishes']:.3f}/{r[t+'_inconclusive']:.3f}"
        out.append(f"{r['baseline']:15s} {r['true_dR']:.2f} {r['true_dPay']:.2f} {r['het']:.1f} {r['truth_dR']:.3f} | {tri('K4')}     {tri('K8')}     {tri('ext')}     {r['p_extended']:.3f}  {r['ext_bias']:+.4f} {r['ext_coverage']:.3f}")
    return out


def fmt_spec(rows):
    out = ["baseline        dR   dPay het  T K | truth(diff) | first  specific SURVIVES  stage1-GO  both | bias     cover  hw"]
    for r in rows:
        out.append(f"{r['baseline']:15s} {r['true_dR']:.2f} {r['true_dPay']:.2f} {r['het']:.1f} {r['T']:2d} {r['K']} | {r['truth_spec']:+.3f}      | {r['p_first']:.3f}  {r['p_specific']:.3f}    {r['p_survives']:.3f}     {r['p_stage1_go']:.3f}      {r['p_go_and_survives']:.3f} | {r['bias_spec']:+.4f} {r['cover_spec']:.3f}  {r['hw_spec']:.3f}")
    return out


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def atomic_write(path, text):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix=".tmp_")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def pins():
    """sha256 of the design files now, against the ones the sections were written for."""
    out = {}
    for name, want in PINNED.items():
        path = os.path.join(ROOT, name)
        now = sha(path) if os.path.exists(path) else None
        out[name] = dict(written_against=want, now=now, same=now == want)
    return out


def build(data, only=None, n=N, seed=SEED, **small):
    names = [s for s in LEGACY + NEW if not only or s in only]
    res = {}
    if set(names) & set(LEGACY):
        for k, (lines, rows) in legacy(data, n, seed).items():
            if k in names:
                res[k] = (lines, rows)
    for k, fn, fm in (("c1_factorial", c1_factorial, fmt_c1), ("xmodel_ext", xmodel_ext, fmt_ext),
                      ("xb_specific", xb_specific, fmt_spec),
                      ("xb_floor", xb_floor, fmt_floor), ("f1r_sizing", f1r_sizing, fmt_sizing),
                      ("futility", futility, fmt_futility), ("bf16_subsample", bf16_subsample, fmt_sub),
                      ("go_cost", go_cost, fmt_cost), ("k_projection", k_projection, fmt_kproj),
                      ("c1_anchor", c1_anchor, fmt_anchor), ("probe_bar", probe_bar, fmt_probe)):
        if k in names:
            rows = fn(data, n=n, seed=seed, **small.get(k, {}))
            res[k] = (fm(rows), rows)
    return res


def render(res, header):
    out = list(header)
    for i, (k, (lines, _)) in enumerate(res.items()):
        m = META[k]
        out += ["", f"== {k}" + (" [rebuilt from sim_v3.py]" if k in LEGACY else " [new]"),
                f"Q: {m['question']}", f"Model: {m['model']}", f"Parameters: {m['parameters']}",
                f"Metric: {m['metric']}"] + ([f"Note: {m['note']}"] if m["note"] else []) + ["Result:"] + lines
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--only", nargs="*", choices=list(LEGACY + NEW))
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=None, help="output prefix; default results/sim_f1_gate_checks_v3")
    a = ap.parse_args(argv)
    if a.out is None and (a.only or a.n != N or a.seed != SEED or a.csv != CSV):
        ap.error("a partial or non-default run needs --out, so it cannot replace the full results")
    out = a.out or OUT
    p = pins()
    meta = dict(seed=a.seed, n=a.n, sesoi=SESOI, input_sha256=sha(a.csv), design_pins=p,
                script_sha256=sha(os.path.abspath(__file__)), sim_f1_gate_sha256=sha(g.__file__))
    res = build(g.load(a.csv), a.only, a.n, a.seed)
    header = [f"sim_f1_gate_checks_v3.py  seed {a.seed}  {a.n} simulated experiments per cell",
              f"input sha256 {meta['input_sha256']}", f"script sha256 {meta['script_sha256']}",
              f"sim_f1_gate.py sha256 {meta['sim_f1_gate_sha256']}"]
    header += [f"{k}: written against {v['written_against'][:12]}; " + ("unchanged" if v["same"] else
               f"CHANGED since (now {str(v['now'])[:12]}): re-check rules") for k, v in p.items()]
    atomic_write(out + ".json", json.dumps(dict(meta=meta, sections={
        k: dict(META[k], rows=rows) for k, (_, rows) in res.items()}), indent=1, default=float) + "\n")
    atomic_write(out + ".txt", render(res, header))


if __name__ == "__main__":
    main()
