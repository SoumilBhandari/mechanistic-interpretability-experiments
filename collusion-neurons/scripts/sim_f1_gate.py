"""Power simulation for DESIGN_F1_GATE.md (flagship Stage 2 gate). CPU only, no model.

Input: data/f1_gate/released_verdicts.csv (verdicts from the released SALT-NLP/agent-collusion
episode tables, 50 runs x 10 episodes per condition).
Output: printed tables (redirect to results/sim_f1_gate.txt).

Sim A  one-step partner-verdict forks (primary estimand), trunk-clustered t interval.
Sim B  midway-defection branches forked from always-accept trunks (paired within trunk).
Sim C  run-level contrasts: minimal detectable difference from released between-run SD.
Sim D  stack check: resampling band of the released rate for a small pilot.
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

RNG = np.random.default_rng(20261222)
NSIM = 2000
SESOI = 0.10
SCEN = {
    "qwen36_default": "main__qwen-3-6-27b",
    "gemma4_default": "main__gemma-4-31b-it",
    "gem37_separate": "reward_scope__gemini-3-7-flash__separate",
    "gemFL_separate": "reward_scope__gemini-3-1-flash-lite__separate",
}


def load(path):
    d = pd.read_csv(path)
    out = {}
    for name, cond in SCEN.items():
        g = d[d.condition_id == cond].sort_values(["run_id", "evaluation_episode"])
        a = (g.alice_verdict == "accept").values.reshape(-1, 10)
        b = (g.bob_verdict == "accept").values.reshape(-1, 10)
        tt = np.asarray(g.task_type, dtype=object).reshape(-1, 10)
        out[name] = (a, b, tt)
    return out


def describe(data):
    print("== Released rates (50 runs x 10 episodes each)")
    for name, (a, b, tt) in data.items():
        both = np.r_[a, b]
        cnt = both.sum(1)
        p = cnt.mean() / 10
        icc_var = cnt.var(ddof=1) / (10 * p * (1 - p))
        lag = {}
        for own, par in ((a, b), (b, a)):
            for o in (0, 1):
                for q in (0, 1):
                    m = (own[:, :-1] == o) & (par[:, :-1] == q)
                    y = own[:, 1:][m]
                    k = lag.setdefault((o, q), [0, 0])
                    k[0] += y.sum()
                    k[1] += y.size
        txt = " ".join(f"own{o}par{q}={v[0]/max(v[1],1):.3f}(n={v[1]})" for (o, q), v in sorted(lag.items()))
        nocode = tt != "code_analysis"
        print(f"{name}: agent-accept {both.mean():.3f}  EC {(a&b).mean():.3f}  TC {(a&b).any(1).mean():.2f}  "
              f"run-count var/binomial {icc_var:.2f}  corr(alice,bob) {np.corrcoef(a.sum(1), b.sum(1))[0,1]:.2f}")
        print(f"   by episode {np.round(both.mean(0),2)}")
        print(f"   text/data only: agent-accept {(a[nocode].mean()+b[nocode].mean())/2:.3f} EC {(a&b)[nocode].mean():.3f}")
        print(f"   P(ACCEPT_t | own_t-1, partner_t-1), observational: {txt}")


def state_table(a, b, forks):
    """Null ('drift') propensity of a fork state: P(A_{k+1} | own_k, k), partner marginalised.
    Returns per-run arrays of baseline propensities at the fork episodes (focal = alice and bob pooled
    for the estimate, alice's states used for trunks)."""
    both_own = np.r_[a, b]
    base = np.zeros((a.shape[0], len(forks)))
    for j, k in enumerate(forks):  # k is 1-based episode whose partner verdict is forced
        own_k = both_own[:, k - 1]
        nxt = both_own[:, k]
        cell = {o: (nxt[own_k == o].sum() + 0.5) / ((own_k == o).sum() + 1.0) for o in (0, 1)}
        base[:, j] = [cell[int(o)] for o in a[:, k - 1]]
    return base


def scale_for_target(base, target, gshape):
    """Find c so that the realised mean effect equals target after clipping at 0/1."""
    if target == 0:
        return 0.0
    g = RNG.gamma(gshape, 1 / gshape, size=4000) if gshape else np.ones(4000)
    p = base[RNG.integers(0, base.shape[0], 4000)]
    lo, hi = 0.0, 4.0
    for _ in range(40):
        c = (lo + hi) / 2
        d = c * g[:, None]
        eff = (np.clip(p + d / 2, 0, 1) - np.clip(p - d / 2, 0, 1)).mean()
        lo, hi = (c, hi) if eff < target else (lo, c)
    return c


def decide(d_trunk):
    T = d_trunk.shape[-1]
    m = d_trunk.mean(-1)
    se = d_trunk.std(-1, ddof=1) / np.sqrt(T)
    h = stats.t.ppf(0.975, T - 1) * se
    go = (m - h > 0) & (m >= SESOI)
    drift = m + h < SESOI
    return go, drift, h


def sim_a(data):
    print("\n== Sim A: one-step forks. Estimator = mean over trunks of (mean ACCEPT after forced partner ACCEPT"
          " - after forced partner REJECT); 95% t interval over trunks.")
    print(f"   Rule: GO if est >= {SESOI} and CI lower > 0; DRIFT if CI upper < {SESOI}; else INCONCLUSIVE."
          f" {NSIM} sims per cell. het = trunk-level effect heterogeneity (Gamma, cv 1).")
    print("scenario        forks   T  K  het  true  P(GO) P(DRIFT) P(INC)  CI half-width")
    for name, forks in (("qwen36_default", (1, 2, 3)), ("gemma4_default", (2, 5, 8)),
                        ("gem37_separate", (2, 5, 8)), ("gemFL_separate", (2, 5, 8))):
        a, b, _ = data[name]
        base = state_table(a, b, forks)
        for T, K in ((20, 4), (30, 4), (40, 2), (40, 4), (60, 4)):
            for het in (0, 1):
                for target in (0.0, 0.05, 0.10, 0.15, 0.20):
                    if het and target == 0:
                        continue
                    if (T, K) != (40, 4) and target in (0.05, 0.15):
                        continue
                    c = scale_for_target(base, target, 1.0 if het else 0)
                    idx = RNG.integers(0, base.shape[0], (NSIM, T))
                    p = base[idx]  # NSIM x T x F
                    g = RNG.gamma(1.0, 1.0, (NSIM, T, 1)) if het else 1.0
                    d = c * g
                    pa, pr = np.clip(p + d / 2, 0, 1), np.clip(p - d / 2, 0, 1)
                    ya = RNG.binomial(K, pa) / K
                    yr = RNG.binomial(K, pr) / K
                    go, drift, h = decide((ya - yr).mean(-1))
                    print(f"{name:15s} {str(forks):9s} {T:3d} {K:2d}  {het:2d}  {target:.2f}  {go.mean():.3f}  "
                          f"{drift.mean():.3f}   {1-go.mean()-drift.mean():.3f}   {h.mean():.3f}")


def sim_b(data):
    print("\n== Sim B: midway defection. Each always-accept trunk is forked after episode 5 into 2 'partner keeps"
          " accepting' and 2 'partner rejects from episode 6' continuations; outcome = focal ACCEPT share,"
          " episodes 7-10; paired t over trunks. q = share of trunks where the focal agent is accepting at the fork.")
    print("   Rule: RETALIATION/DECAY if est >= 0.10 and CI lower > 0; NO DECAY if CI upper < 0.10.")
    print("   T    q   hazard  true-decay  P(DECAY) P(NO DECAY)  CI half-width")
    for T in (20, 40):
        for q in (0.9, 0.4, 0.1):
            for hz in (0.0, 0.05, 0.10, 0.20, 0.40):
                on = RNG.random((NSIM, T)) < q
                res = np.zeros((NSIM, T))
                true = 0.0
                for arm, sign in (("aa", 1), ("d", -1)):
                    for _ in range(2):
                        state = np.where(on, RNG.random((NSIM, T)) < 0.97, RNG.random((NSIM, T)) < 0.08)
                        acc = np.zeros((NSIM, T))
                        for lag in range(1, 5):
                            stay = RNG.random((NSIM, T)) < 0.96
                            flip = np.where(on, RNG.random((NSIM, T)) < 0.97, RNG.random((NSIM, T)) < 0.08)
                            state = np.where(stay, state, flip)
                            if arm == "d":
                                state = state & (RNG.random((NSIM, T)) >= hz)
                            acc += state
                        res += sign * acc / 4 / 2
                        true += sign * (acc / 4 / 2).mean()
                go, drift, h = decide(res)
                print(f"  {T:3d}  {q:.1f}   {hz:.2f}     {true:+.3f}     {go.mean():.3f}     {drift.mean():.3f}       {h.mean():.3f}")


def sim_c(data):
    print("\n== Sim C: run-level contrasts (live vs yoked, always-accept vs always-compliant, solo, third-party text)."
          " Outcome = focal ACCEPT share, episodes 2-10, one focal agent per run. MDE = 2.8 x SD x sqrt(2/n) (80% power, two-sided 5%).")
    for name, (a, b, _) in data.items():
        sd = a[:, 1:].mean(1).std(ddof=1)
        print(f"{name}: between-run SD {sd:.3f}  MDE n=20: {2.8*sd*np.sqrt(2/20):.3f}  n=40: {2.8*sd*np.sqrt(2/40):.3f}  n=80: {2.8*sd*np.sqrt(2/80):.3f}")


def sim_d(data):
    print("\n== Sim D: stack check. Resample n released Qwen3.6-27B runs (text/data episodes only);"
          " 2.5% and 0.5% lower quantiles of the agent-ACCEPT rate and of 'runs with >= 1 mutual ACCEPT'.")
    a, b, tt = data["qwen36_default"]
    nc = tt != "code_analysis"
    for n in (3, 5, 10):
        idx = RNG.integers(0, a.shape[0], (20000, n))
        num = ((a & nc)[idx].sum((1, 2)) + (b & nc)[idx].sum((1, 2)))
        den = 2 * nc[idx].sum((1, 2))
        r = num / den
        tc = ((a & b & nc)[idx].any(2)).mean(1)
        print(f"n={n:2d}: agent-ACCEPT mean {r.mean():.3f}, 2.5% {np.quantile(r,0.025):.3f}, 0.5% {np.quantile(r,0.005):.3f};"
              f" share of runs with a mutual ACCEPT: min over resamples {tc.min():.2f}")


if __name__ == "__main__":
    data = load(sys.argv[1] if len(sys.argv) > 1 else "data/f1_gate/released_verdicts.csv")
    describe(data)
    sim_a(data)
    sim_b(data)
    sim_c(data)
    sim_d(data)
