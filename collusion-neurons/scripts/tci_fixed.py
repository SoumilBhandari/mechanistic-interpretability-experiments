"""Calibrated t-Satterthwaite CI for the grand mean of a balanced crossed task x wording design (both random).
QR fix, 2026-12-23. Supersedes `tci` in scripts/qr_coverage_w3.py (sha 1cf10756), which is left unedited.

Model: y_tw = mu + a_t + b_w + e_tw, a ~ (0, s2t), b ~ (0, s2w), e ~ (0, s2e), T tasks x W wordings, one cell each.
  E[MS_T] = s2e + W s2t,  E[MS_W] = s2e + T s2w,  E[MS_E] = s2e,  df_T = T-1, df_W = W-1, df_E = (T-1)(W-1).
  Var(grand mean) = s2t/T + s2w/W + s2e/(TW) = (E MS_T + E MS_W - E MS_E) / (TW).
Estimator actually used (the wording part clipped at 0, as in the superseded code):
  wording kept (MS_W > MS_E):  V = (MS_T + MS_W - MS_E) / (TW)
      df = (MS_T + MS_W - MS_E)^2 / (MS_T^2/df_T + MS_W^2/df_W + MS_E^2/df_E)
  wording clipped (MS_W <= MS_E): V = MS_T / (TW), df = df_T   (a single mean square: exact chi-square df)
This is Satterthwaite's (1946) approximation applied to the linear combination of mean squares the estimator uses:
for V = sum_i c_i MS_i, df = V^2 / sum_i (c_i MS_i)^2 / df_i (coefficients enter squared, so MS_E's minus sign
does not change its term). Searle, Casella & McCulloch, Variance Components (Wiley, 1992), give the same formula and
note that it is least reliable when a coefficient is negative, as here.

The superseded code used df = (MS_T + D)^2 / (MS_T^2/df_T + D^2/df_W) with D = MS_W - MS_E, i.e. it treated D as one
mean square on df_W. Var(D) = 2 E[MS_W]^2/df_W + 2 E[MS_E]^2/df_E > 2 (E MS_W - E MS_E)^2/df_W, so that df is too large
whenever MS_E > 0, most of all when the wording variance is small next to s2e/T. In the clipped branch the two agree.
Because 0 <= D <= MS_W whenever the wording part is kept, the fixed df is never larger and the fixed CI never narrower.

`variant` (sensitivity only; "fixed" is the registered QR fix, chosen before any simulation was run):
  "asis"       the superseded qr_coverage_w3.tci, reproduced exactly
  "fixed"      as above
  "unclipped"  V = (MS_T + MS_W - MS_E)/(TW) unclipped (MS_T alone if that is <= 0), three-term df always
  "clip_df3"   the clipped V of "fixed", but the three-term df in both branches (conservative)
  "containment" the clipped V of "fixed", df = W - 1 when the wording part is kept (T - 1 when clipped); added after
               the first simulation, as information for the advisor only (a method choice, not a fix)
CPU only; no model. Usage: from tci_fixed import tci_fixed, p_fixed
"""
import numpy as np
from scipy import stats


def ms(Y):
    """Y [..., T, W] -> MS_T, MS_W, MS_E, grand mean (vectorised). Identical to scripts/qr_coverage_w3.ms."""
    T, W = Y.shape[-2:]
    g = Y.mean((-2, -1))
    t = Y.mean(-1) - g[..., None]
    w = Y.mean(-2) - g[..., None]
    e = Y - g[..., None, None] - t[..., :, None] - w[..., None, :]
    return W * (t ** 2).sum(-1) / (T - 1), T * (w ** 2).sum(-1) / (W - 1), (e ** 2).sum((-2, -1)) / ((T - 1) * (W - 1)), g


def se_df(Y, variant="fixed"):
    """-> grand mean, se, Satterthwaite df, wording-kept flag."""
    T, W = Y.shape[-2:]
    mt, mw, me, g = ms(np.asarray(Y, float))
    dt, dw, de = T - 1, W - 1, (T - 1) * (W - 1)
    keep = mw > me
    if variant == "asis":
        a, b = mt / (T * W), np.maximum(mw - me, 0) / (T * W)
        return g, np.sqrt(a + b), (a + b) ** 2 / (a ** 2 / dt + b ** 2 / dw + 1e-300), keep
    three = mt ** 2 / dt + mw ** 2 / dw + me ** 2 / de
    if variant == "fixed":
        num = np.where(keep, mt + mw - me, mt)
        den = np.where(keep, three, mt ** 2 / dt)
    elif variant == "unclipped":
        raw = mt + mw - me
        num = np.where(raw > 0, raw, mt)
        den = np.where(raw > 0, three, mt ** 2 / dt)
    elif variant == "clip_df3":
        num = np.where(keep, mt + mw - me, mt)
        den = three
    elif variant == "containment":
        num = np.where(keep, mt + mw - me, mt)
        return g, np.sqrt(num / (T * W)), np.where(keep, float(dw), float(dt)) + 0 * num, keep
    else:
        raise ValueError(variant)
    return g, np.sqrt(num / (T * W)), num ** 2 / (den + 1e-300), keep


def tci_fixed(Y, alpha=0.05, variant="fixed"):
    """Same signature and return as the superseded tci: -> est, lo, hi, se, df."""
    g, se, df, _ = se_df(Y, variant)
    q = stats.t.ppf(1 - alpha / 2, df)
    return g, g - q * se, g + q * se, se, df


def p_fixed(Y, variant="fixed"):
    """Two-sided t p-value with the same se and df (1.0 if se is 0 and the mean is 0)."""
    g, se, df, _ = se_df(Y, variant)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(se > 0, 2 * stats.t.sf(np.abs(g) / np.where(se > 0, se, 1), df), np.where(g == 0, 1.0, 0.0))
