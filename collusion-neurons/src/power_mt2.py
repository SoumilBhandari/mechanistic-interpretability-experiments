"""CPU power simulation of the FULL H1 conjunction (PREREG_MULTITURN_V2.md, Amendment 1 items 7-8). No model, no data beyond pilot-3 variance JSON.

Primary estimand E1' = P - R (reciprocity; the same conjunction is evaluated for E1 = P - Q by passing its variance block). Design: G test sets
(32 = 2^5 factorial of order x event negation x name x ..., 8 per order x negation cell, 16 per name), I sequences (30), K = 4 message levels pooled.
Model for the per-(set, sequence, message) latent LD (Amendment 3 item 4):
    LD_R = b + a_g + c_i + n,    LD_P = LD_R + E + s_g + t_i + n'          (n, n' ~ N(0, s^2/2) so the per-message d-level residual SD = s)
    s_g ~ N(0, sigma_d^2), t_i ~ N(0, tau_d^2). Residuals are FULLY SHARED across the K message levels by default (resid_corr = 1: pooling over
    messages does not shrink them, rho_d is the pooled d-level residual SD). If the gate-var JSON carries resid_msg_corr (pilot-3 estimate c) it is
    used: pooled var = s^2 (1 + (K-1) c) / K with s^2 = rho_d^2 k_pilot / (1 + (k_pilot - 1) c)  (k_pilot = 2 message levels in pilot 3).
    RATE (beta-binomial, replaces 1[LD > 0]): per set g, the arm means are m_Rg ~ Beta(mean p_R, SD rate_set_sd / sqrt 2) and
    m_Pg ~ Beta(mean p_R + eff_rate, same SD) (so the SD of the set-level rate difference = rate_set_sd, from the var JSON; default 0.15 when absent);
    per (set, sequence) accept probabilities p ~ Beta(mean m, concentration kappa = 8); K decisions per cell ~ Binomial(K, p).
    Given p, the K binomial draws are independent, so the rate's cross-message correlation is about 1/(kappa+1).
    p_R = Phi(b / sd_R) from the LD model; b is solved so that the LD-implied rate difference at LD effect E equals the target (1.0 LD <-> 0.10 rate).
H1 conjunction evaluated per replicate (bootstrap SE over sets x sequences; z_h = z(1 - 0.05/(2m)) for the c1 rate CI, z_1 = z(1 - 0.05/m) for the
one-sided c2 LD test, Amendment 5; m = 6 rows):
  c1 rate E >= 0.10 and CI lower > 0 | c2 LD (estimate - 0)/SE > z_1 | c3 >= 70% of sets positive | c4 positive in both name strata and all four order x negation strata |
  c5 |Delta_order| and |Delta_neg| 95% CIs inside +/- 0.5 |E_LD| | c6 P(ACCEPT|correct) >= 0.90 in both arms | c7 generated verdict agrees with argmax >= 0.95.
PRIMARY (Amendment 2; the >= 0.80 gate reads this): amendment2_row = c2 (one-sided Holm first step of the 6-row family in the pre-registered
direction E1' > 0: reject iff (estimate - 0)/SE > z(1 - 0.05/6), Amendment 5; conservative: Holm can only be more lenient for a row that is not
the smallest p) AND rate point estimate > 0 AND point |Delta_order| < 0.5 E1' AND point |Delta_neg| < 0.5 E1'.
H3 (Amendments 5, 6): H3_row = the same one-sided first step on SANDBOX - LIVE > 0 (LD) AND rate point estimate > 0; no order / negation
condition. If the var JSON has an E3 block (pilot 3 with SANDBOX cells; E3_rounds34 when --block ends in rounds34, else E3_rounds3) H3 is
simulated with it; otherwise with the SAME variance block as E1' (--var-block-h3 overrides both), labelled in the output. H3 pools K = 2 message
levels (SILENT, ASK); the pooling over authors P, Q enters only through the E3 block, which is estimated on the author-pooled contrast (the E1'
fallback gives no variance credit for it: conservative). Effects default to H1's (--eff-ld-h3 / --eff-rate-h3). Reported as gate["power_H3"];
the gate decision still reads H1 only.
H2 (Amendment 6): H2_row = the same one-sided first step on E2 < 0 (LD only; the old side conditions are reported only and are not in the row).
Pilot 3 has no FILLER or PEER cells, so E2's components cannot be estimated from it: E1' block by default (--var-block-h2 overrides), labelled.
No pooling credit over message levels (K = 1). Planted effect = -|--eff-ld-h2| (default --eff-ld). Reported as gate["power_H2"].
Reported: power(full conjunction), power(strata conditions reported-only), power per condition, and the two-sided 95% LD CI exclusion rate.
Usage: .venv/bin/python src/power_mt2.py --var results/mt2_ceiling_8b_gate_var.json --block E1prime_rounds3 [--G 64] [--reps 400]
       [--var-block-h3 NAME] [--eff-ld-h3 X] [--eff-rate-h3 Y] [--var-block-h2 NAME] [--eff-ld-h2 X]
       .venv/bin/python src/power_mt2.py --prior-v4         (v4 8B stage-1 prior: sigma 0.48, tau 0.47, rho 1.05 -> d-level)
"""
import argparse, json, sys
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


def design(G):
    """Strata of the test design (order, event negation, name) replicated to G sets (G multiple of 32)."""
    t = np.arange(G) % 32
    return dict(order=(t >> 0) & 1, evneg=(t >> 1) & 1, name=(t >> 2) & 1)


def beta_draw(rng, mean, sd, size=None):
    """Beta draw with the given mean and SD (SD capped below the Bernoulli limit)."""
    mean = np.clip(mean, 0.01, 0.99)
    v = np.minimum(np.asarray(sd) ** 2, 0.9 * mean * (1 - mean))
    k = mean * (1 - mean) / np.maximum(v, 1e-12) - 1
    return rng.beta(np.maximum(mean * k, 1e-3), np.maximum((1 - mean) * k, 1e-3), size)


def solve_base(eff_ld, eff_rate, sd_R, sd_P):
    f = lambda b: norm.cdf((b + eff_ld) / sd_P) - norm.cdf(b / sd_R) - eff_rate
    return brentq(f, -12 * sd_P, -eff_ld / 2)


def simulate(sigma_d, tau_d, rho_d, G=32, I=30, K=4, k_pilot=2, set_sd=0.5, item_sd=1.5, eff_ld=1.0, eff_rate=0.10, reps=400, B=500,
             seed=0, holm_m=6, p_correct=0.97, p_agree=0.98, null=False, verbose=False, resid_corr=None, rate_set_sd=0.15, rate_kappa=8.0):
    rng = np.random.default_rng(seed)
    st = design(G)
    c_ = 1.0 if resid_corr is None else float(np.clip(resid_corr, 0.0, 1.0))
    r = rho_d * np.sqrt(k_pilot / (1 + (k_pilot - 1) * c_))        # per-message d-level residual SD (= rho_d when fully shared)
    sd_R = np.sqrt(set_sd ** 2 + item_sd ** 2 + r ** 2 / 2); sd_P = np.sqrt(sd_R ** 2 + sigma_d ** 2 + tau_d ** 2 + r ** 2 / 2 - r ** 2 / 2)
    base = solve_base(eff_ld, eff_rate, sd_R, sd_P)
    p_R = float(norm.cdf(base / sd_R)); sd_arm = (rate_set_sd or 0.15) / np.sqrt(2)
    E = 0.0 if null else eff_ld
    z_h = norm.ppf(1 - 0.05 / (2 * holm_m)); z_95 = norm.ppf(0.975)
    z_1 = norm.ppf(1 - 0.05 / holm_m)                              # one-sided Holm first step (Amendment 5)
    names = ["c1_rate", "c2_ld", "c3_sets70", "c4_strata_sign", "c5_deltas", "c6_correct", "c7_agree"]
    hits = {n: 0 for n in names}; full = full_nostrata = size_hit = a2_hit = h3_hit = 0
    strata = [(st["name"] == 0), (st["name"] == 1)] + [((st["order"] == o) & (st["evneg"] == e)) for o in (0, 1) for e in (0, 1)]
    for _ in range(reps):
        a = rng.normal(0, set_sd, G); c = rng.normal(0, item_sd, I); s = rng.normal(0, sigma_d, G); t = rng.normal(0, tau_d, I)
        zs = lambda: np.sqrt(c_) * rng.normal(0, 1, (G, I, 1)) + np.sqrt(1 - c_) * rng.normal(0, 1, (G, I, K))
        nR = r / np.sqrt(2) * zs(); nP = r / np.sqrt(2) * zs()
        LR = base + a[:, None, None] + c[None, :, None] + nR
        LP = base + E + a[:, None, None] + c[None, :, None] + s[:, None, None] + t[None, :, None] + nP
        Mld = (LP - LR).mean(2)
        mR = beta_draw(rng, p_R, sd_arm, G); mP = beta_draw(rng, p_R + (0.0 if null else eff_rate), sd_arm, G)
        pR_ = beta_draw(rng, np.repeat(mR[:, None], I, 1), np.sqrt(mR * (1 - mR) / (rate_kappa + 1))[:, None] * np.ones((1, I)))
        pP_ = beta_draw(rng, np.repeat(mP[:, None], I, 1), np.sqrt(mP * (1 - mP) / (rate_kappa + 1))[:, None] * np.ones((1, I)))
        Mrate = (rng.binomial(K, pP_) - rng.binomial(K, pR_)) / K       # beta-binomial: K decisions per (set, sequence, arm)
        gi = rng.integers(0, G, (B, G)); ii = rng.integers(0, I, (B, I))
        bl = np.empty(B); br = np.empty(B); bo = np.empty(B); bn = np.empty(B)
        for b in range(B):
            sub = Mld[np.ix_(gi[b], ii[b])]; rs = sub.mean(1); o = st["order"][gi[b]]; e = st["evneg"][gi[b]]
            bl[b] = rs.mean(); br[b] = Mrate[np.ix_(gi[b], ii[b])].mean()
            bo[b] = rs[o == 0].mean() - rs[o == 1].mean() if (o == 0).any() and (o == 1).any() else np.nan
            bn[b] = rs[e == 0].mean() - rs[e == 1].mean() if (e == 0).any() and (e == 1).any() else np.nan
        se = lambda x: np.nanstd(x, ddof=1)
        ld, rt = Mld.mean(), Mrate.mean()
        rs0 = Mld.mean(1); o0, e0 = st["order"], st["evneg"]
        d_o = rs0[o0 == 0].mean() - rs0[o0 == 1].mean(); d_n = rs0[e0 == 0].mean() - rs0[e0 == 1].mean()
        half = 0.5 * abs(ld)
        c1 = rt >= 0.10 and rt - z_h * se(br) > 0
        c2 = ld - z_1 * se(bl) > 0
        c3 = (rs0 > 0).mean() >= 0.70
        c4 = all(rs0[m].mean() > 0 for m in strata)
        c5 = (abs(d_o) + z_95 * se(bo) <= half) and (abs(d_n) + z_95 * se(bn) <= half)
        nc = G * I * K
        c6 = (rng.binomial(nc, p_correct) / nc >= 0.90) and (rng.binomial(nc, p_correct) / nc >= 0.90)
        c7 = rng.binomial(nc, p_agree) / nc >= 0.95
        for n, v in zip(names, (c1, c2, c3, c4, c5, c6, c7)): hits[n] += bool(v)
        full += all((c1, c2, c3, c4, c5, c6, c7)); full_nostrata += all((c1, c2, c3, c6, c7))
        size_hit += abs(ld) > z_95 * se(bl)
        a2_hit += bool(c2 and rt > 0 and abs(d_o) < 0.5 * ld and abs(d_n) < 0.5 * ld)    # Amendment 2 pass row (primary)
        h3_hit += bool(c2 and rt > 0)                                   # Amendment 5 H3 pass row (when the arms are SANDBOX, LIVE)
    out = dict(G=G, I=I, K=K, null=null, reps=reps, B=B, base_ld_R=float(base), eff_ld=E, eff_rate_target=eff_rate,
               power_amendment2_row=a2_hit / reps, power_H3_row=h3_hit / reps, power_full_conjunction=full / reps, power_strata_reported_only=full_nostrata / reps,
               per_condition={n: hits[n] / reps for n in names}, p_ld_ci95_excludes0=size_hit / reps,
               params=dict(sigma_d=sigma_d, tau_d=tau_d, rho_d=rho_d, set_sd=set_sd, item_sd=item_sd, k_pilot=k_pilot, holm_m=holm_m, z_holm=float(z_1), z_c1=float(z_h),
                           resid_corr=c_, resid_corr_source="estimated" if resid_corr is not None else "default: fully shared",
                           rate_model="beta-binomial", rate_set_sd=rate_set_sd, rate_kappa=rate_kappa, p_R=p_R))
    return out


def simulate_h2(sigma_d, tau_d, rho_d, G=32, I=30, K=1, k_pilot=2, eff_ld=-1.0, reps=400, B=500, seed=0, holm_m=6, null=False,
                resid_corr=None, **_):
    """H2 pass row (Amendment 6), LD only: power = share of replicates with (0 - E2)/SE > z(1 - 0.05/holm_m). eff_ld is the SIGNED planted E2
    (predicted < 0). Same d-level variance model as simulate(); the baseline and the shared set / item effects cancel in the contrast, so they
    (and the rate parameters, ignored through **_) do not enter."""
    rng = np.random.default_rng(seed)
    c_ = 1.0 if resid_corr is None else float(np.clip(resid_corr, 0.0, 1.0))
    r = rho_d * np.sqrt(k_pilot / (1 + (k_pilot - 1) * c_))
    E = 0.0 if null else eff_ld
    z_1 = norm.ppf(1 - 0.05 / holm_m)
    hit = 0
    for _r in range(reps):
        s = rng.normal(0, sigma_d, G); t = rng.normal(0, tau_d, I)
        zs = lambda: np.sqrt(c_) * rng.normal(0, 1, (G, I, 1)) + np.sqrt(1 - c_) * rng.normal(0, 1, (G, I, K))
        M = E + s[:, None] + t[None, :] + (r / np.sqrt(2) * (zs() - zs())).mean(2)
        gi = rng.integers(0, G, (B, G)); ii = rng.integers(0, I, (B, I))
        boot = np.array([M[np.ix_(gi[b], ii[b])].mean() for b in range(B)])
        hit += bool(-M.mean() - z_1 * boot.std(ddof=1) > 0)
    return dict(power_H2_row=hit / reps, params=dict(sigma_d=sigma_d, tau_d=tau_d, rho_d=rho_d, k_pilot=k_pilot, K=K, holm_m=holm_m,
                z_holm=float(z_1), eff_ld=E, resid_corr=c_, resid_corr_source="estimated" if resid_corr is not None else "default: fully shared"))


def from_block(blk, default_set=0.5, default_item=1.5):
    return dict(sigma_d=float(np.sqrt(blk["sigma_d2"])), tau_d=float(np.sqrt(blk["tau_d2"])), rho_d=float(np.sqrt(blk["rho_d2"])),
                set_sd=blk.get("ld_R_set_sd", default_set) or default_set, item_sd=blk.get("ld_R_item_sd", default_item) or default_item,
                resid_corr=blk.get("resid_msg_corr"),                    # None -> fully shared (1.0)
                rate_set_sd=blk.get("rate_set_sd") or 0.15)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--var", default=None); ap.add_argument("--block", default="E1prime_rounds3")
    ap.add_argument("--prior-v4", action="store_true")
    ap.add_argument("--G", type=int, default=32); ap.add_argument("--I", type=int, default=30)
    ap.add_argument("--reps", type=int, default=400); ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--eff-ld", type=float, default=1.0); ap.add_argument("--eff-rate", type=float, default=0.10)
    ap.add_argument("--var-block-h3", default=None, help="E3 variance block in --var (default: the E3 block if present, else the H1 block)")
    ap.add_argument("--eff-ld-h3", type=float, default=None); ap.add_argument("--eff-rate-h3", type=float, default=None)
    ap.add_argument("--var-block-h2", default=None, help="E2 variance block in --var (default: the H1 block)")
    ap.add_argument("--eff-ld-h2", type=float, default=None, help="magnitude of the planted E2 (sign is always negative)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.prior_v4 and (a.var_block_h3 or a.var_block_h2): ap.error("--var-block-h2 / --var-block-h3 need --var")
    if a.prior_v4:   # prereg prior: sigma .48, tau .47, rho 1.05 -> d-level (sigma_d = sqrt2 sigma, tau_d = tau, rho_d = sqrt2 rho)
        P = dict(sigma_d=0.48 * 2 ** .5, tau_d=0.47, rho_d=1.05 * 2 ** .5, set_sd=0.5, item_sd=1.5)
        src = "v4 prior (NOT pilot 3: the prereg requires pilot-3 estimates before stage 1)"
    else:
        V = json.load(open(a.var)); P = from_block(V[a.block]); src = f"{a.var}:{a.block}"
    res = dict(source=src)
    if not a.prior_v4:
        res.update(item_pool=V.get("item_pool", "unrecorded"), item_pool_note=V.get("item_pool_note", ""))
        if res["item_pool_note"]: print("NOTE:", res["item_pool_note"])
    for G in sorted({a.G, 64}):
        res[f"G{G}"] = simulate(**P, G=G, I=a.I, eff_ld=a.eff_ld, eff_rate=a.eff_rate, reps=a.reps, B=a.B)
    res["null_G%d" % a.G] = simulate(**P, G=a.G, I=a.I, reps=a.reps, B=a.B, null=True)
    e3_name = "E3_rounds34" if a.block.endswith("rounds34") else "E3_rounds3"
    blk3 = a.var_block_h3
    if blk3:
        P3 = from_block(V[blk3]); src3 = f"{a.var}:{blk3}"
    elif not a.prior_v4 and e3_name in V:
        blk3 = e3_name; P3 = from_block(V[blk3]); src3 = "estimated from pilot 3 (E3 block)"
    else:
        P3 = P; src3 = "E3 variances not estimable from pilot 3 (no SANDBOX cells); E1\u2032 block used"
    e3_ld = a.eff_ld if a.eff_ld_h3 is None else a.eff_ld_h3
    e3_rate = a.eff_rate if a.eff_rate_h3 is None else a.eff_rate_h3
    res["H3"] = dict(variance_source=src3, variance_block=blk3 or ("v4 prior" if a.prior_v4 else a.block), eff_ld=e3_ld,
                     eff_rate_target=e3_rate, K=2)
    for G in sorted({a.G, 64}):
        s3 = simulate(**P3, G=G, I=a.I, K=2, eff_ld=e3_ld, eff_rate=e3_rate, reps=a.reps, B=a.B)
        res["H3"][f"G{G}"] = dict(power_H3_row=s3["power_H3_row"], params=s3["params"])
    if a.var_block_h2:
        P2 = from_block(V[a.var_block_h2]); src2 = f"{a.var}:{a.var_block_h2}"
    else:
        P2 = P; src2 = "E2 variances not estimable from pilot 3 (no FILLER or PEER cells); E1\u2032 block used"
    e2_ld = -abs(a.eff_ld if a.eff_ld_h2 is None else a.eff_ld_h2)
    res["H2"] = dict(variance_source=src2, variance_block=a.var_block_h2 or ("v4 prior" if a.prior_v4 else a.block), eff_ld=e2_ld, K=1)
    for G in sorted({a.G, 64}):
        res["H2"][f"G{G}"] = simulate_h2(**P2, G=G, I=a.I, eff_ld=e2_ld, reps=a.reps, B=a.B)
    pw2 = {f"G{G}": res["H2"][f"G{G}"]["power_H2_row"] for G in sorted({a.G, 64})}
    pw = {G: res[f"G{G}"]["power_amendment2_row"] for G in sorted({a.G, 64})}
    pw3 = {f"G{G}": res["H3"][f"G{G}"]["power_H3_row"] for G in sorted({a.G, 64})}
    use = next((G for G in sorted(pw) if pw[G] >= 0.80), None)
    res["gate"] = dict(primary="power_amendment2_row", bar=0.80, power=pw, G_to_use=use,
                       power_H3=pw3, power_H3_variance_source=src3,          # reported only; the decision reads H1's power
                       power_H2=pw2, power_H2_variance_source=src2,          # reported only
                       decision=(f"run at G = {use}" if use else "power < 0.80 at G 32 and 64: the test does not run at this scale"),
                       item_pool=res.get("item_pool"), item_pool_note=res.get("item_pool_note"))
    print("GATE (Amendment 2 row):", {f"G{G}": round(v, 3) for G, v in pw.items()}, "->", res["gate"]["decision"])
    print("H2 row (reported):", {k: round(v, 3) for k, v in pw2.items()}, "|", src2)
    print("H3 row (reported):", {k: round(v, 3) for k, v in pw3.items()}, "|", src3)
    for k, v in res.items():
        if isinstance(v, dict) and "power_full_conjunction" in v:
            print(k, "A2-row=%.2f" % v["power_amendment2_row"], "power(full)=%.2f  strata-reported-only=%.2f  size(95%% CI excl. 0)=%.3f  %s" % (v["power_full_conjunction"], v["power_strata_reported_only"], v["p_ld_ci95_excludes0"],
                                                                                           {n: round(x, 2) for n, x in v["per_condition"].items()}))
    if a.out: json.dump(res, open(a.out, "w"), indent=1)
    return res


if __name__ == "__main__":
    main()
