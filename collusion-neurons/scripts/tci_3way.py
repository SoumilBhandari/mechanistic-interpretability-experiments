"""Textbook Satterthwaite t CI for the grand mean of a balanced, fully crossed, THREE-WAY random design
(tasks x wordings x fillers, one observation per cell). Extends scripts/tci_fixed.py (two-way) for EXPLORE card E4e.
CPU only; no model. Usage: from tci_3way import tci3, p3

Model:  y_twf = mu + a_t + b_w + c_f + (ab)_tw + (ac)_tf + (bc)_wf + e_twf     all terms random, mean 0;
e holds the three-way interaction and noise (one observation per cell, so they are one term).
T tasks, W wordings, F fillers; variances sT sW sF sTW sTF sWF sE (squared quantities below).

Expected mean squares (balanced, all factors random):
  E MS_T  = sE + F sTW + W sTF + W F sT        df T-1
  E MS_W  = sE + F sTW + T sWF + T F sW        df W-1
  E MS_F  = sE + W sTF + T sWF + T W sF        df F-1
  E MS_TW = sE + F sTW                         df (T-1)(W-1)
  E MS_TF = sE + W sTF                         df (T-1)(F-1)
  E MS_WF = sE + T sWF                         df (W-1)(F-1)
  E MS_E  = sE                                 df (T-1)(W-1)(F-1)

Variance of the grand mean:
  Var = sT/T + sW/W + sF/F + sTW/(TW) + sTF/(TF) + sWF/(WF) + sE/(TWF)
so  TWF Var = WF sT + TF sW + TW sF + F sTW + W sTF + T sWF + sE.
From the table, E[MS_T + MS_W + MS_F] = 3 sE + 2F sTW + 2W sTF + 2T sWF + WF sT + TF sW + TW sF, and
E[MS_TW + MS_TF + MS_WF] = 3 sE + F sTW + W sTF + T sWF. Their difference plus E MS_E = sE is TWF Var. Hence
  V = (MS_T + MS_W + MS_F - MS_TW - MS_TF - MS_WF + MS_E) / (TWF),      E V = Var.
Satterthwaite (1946), every mean square in (coefficients are +-1 and enter squared):
  df = (TWF V)^2 / sum_i MS_i^2 / df_i,   i over all seven mean squares.
Interval: mean +- t_{df} sqrt(V).

V <= 0 (possible: three negative coefficients): the same fallback as tci_fixed's "unclipped" variant, MS_T alone,
V = MS_T / (TWF), df = T-1 (flag `fallback`). No variance component is clipped at 0 when V > 0: the estimator is the
unbiased seven-term combination. (tci_fixed clips its one two-way wording component; see the builder readings.)
"""
import numpy as np
from scipy import stats

TERMS = ("T", "W", "F", "TW", "TF", "WF", "E")
SIGN = dict(T=1, W=1, F=1, TW=-1, TF=-1, WF=-1, E=1)


def dfs(T, W, F):
    return dict(T=T - 1, W=W - 1, F=F - 1, TW=(T - 1) * (W - 1), TF=(T - 1) * (F - 1), WF=(W - 1) * (F - 1),
                E=(T - 1) * (W - 1) * (F - 1))


def ms3(Y):
    """Y [..., T, W, F] -> {term: mean square}, grand mean. Vectorised over the leading dims."""
    Y = np.asarray(Y, float)
    T, W, F = Y.shape[-3:]
    assert min(T, W, F) >= 2, "every factor needs >= 2 levels"
    g = Y.mean((-3, -2, -1), keepdims=True)
    t, w, f = Y.mean((-2, -1), keepdims=True), Y.mean((-3, -1), keepdims=True), Y.mean((-3, -2), keepdims=True)
    tw, tf, wf = Y.mean(-1, keepdims=True), Y.mean(-2, keepdims=True), Y.mean(-3, keepdims=True)
    ss = lambda x, k: k * (x ** 2).sum((-3, -2, -1))
    d = dfs(T, W, F)
    out = dict(T=ss(t - g, W * F), W=ss(w - g, T * F), F=ss(f - g, T * W),
               TW=ss(tw - t - w + g, F), TF=ss(tf - t - f + g, W), WF=ss(wf - w - f + g, T),
               E=ss(Y - tw - tf - wf + t + w + f - g, 1))
    return {k: v / d[k] for k, v in out.items()}, g[..., 0, 0, 0]


def se_df3(Y):
    """-> grand mean, se, Satterthwaite df, fallback flag (V <= 0)."""
    Y = np.asarray(Y, float)
    T, W, F = Y.shape[-3:]
    m, g = ms3(Y)
    d = dfs(T, W, F)
    num = sum(SIGN[k] * m[k] for k in TERMS)
    den = sum(m[k] ** 2 / d[k] for k in TERMS)
    fallback = num <= 0
    num = np.where(fallback, m["T"], num)
    den = np.where(fallback, m["T"] ** 2 / d["T"], den)
    df = np.where(den > 0, num ** 2 / np.where(den > 0, den, 1), float(d["T"]))
    return g, np.sqrt(num / (T * W * F)), df, fallback


def tci3(Y, alpha=0.05):
    """-> est, lo, hi, se, df (same return order as tci_fixed)."""
    g, se, df, _ = se_df3(Y)
    q = stats.t.ppf(1 - alpha / 2, np.where(se > 0, df, 1))
    return g, g - q * se, g + q * se, se, df


def p3(Y):
    """Two-sided t p-value with the same se and df (se 0: 1 if the mean is 0, else 0)."""
    g, se, df, _ = se_df3(Y)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(se > 0, 2 * stats.t.sf(np.abs(g) / np.where(se > 0, se, 1), np.where(se > 0, df, 1)),
                        np.where(g == 0, 1.0, 0.0))


def components(Y):
    """ANOVA (method of moments) variance component estimates, unclipped (diagnostic only; may be negative)."""
    T, W, F = np.asarray(Y).shape[-3:]
    m, _ = ms3(Y)
    return dict(T=(m["T"] - m["TW"] - m["TF"] + m["E"]) / (W * F), W=(m["W"] - m["TW"] - m["WF"] + m["E"]) / (T * F),
                F=(m["F"] - m["TF"] - m["WF"] + m["E"]) / (T * W), TW=(m["TW"] - m["E"]) / F,
                TF=(m["TF"] - m["E"]) / W, WF=(m["WF"] - m["E"]) / T, E=m["E"])
