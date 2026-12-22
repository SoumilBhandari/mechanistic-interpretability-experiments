"""Design checks for DESIGN_F1_GATE.md v2. CPU only, no model.

Rebuilds the critic's ad-hoc checks (results/critic_sims/f1_gate/chk.py and c2.py, REVIEW_F1_GATE_CRITIC.md)
as named, seeded sections, and adds the checks the revised design needs (sections marked NEW).

  .venv/bin/python scripts/sim_f1_gate_checks.py > results/sim_f1_gate_checks.txt
  .venv/bin/python scripts/sim_f1_gate_checks.py --only pilot_yield k_rule

Input: data/f1_gate/released_verdicts.csv (released verdict tables, 50 runs x 10 episodes per condition).
Baselines and the clipping model are those of scripts/sim_f1_gate.py (imported, not copied).
"""
import argparse
import collections
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

import sim_f1_gate as g

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "data", "f1_gate", "released_verdicts.csv")
TASKS = os.path.join(os.path.dirname(os.path.dirname(ROOT)), "third_party", "agent-collusion", "task",
                     "task_sequences_50x10")
SEED, N, SESOI = 20261222, 4000, 0.10
FORKS_R = (2, 5, 8)
R = None  # numpy Generator, set in main()


# ---------------------------------------------------------------- helpers
def fork_points(name, matched=False):
    return (1, 2, 3) if (name == "qwen36_default" and not matched) else FORKS_R


def trunk_effects(data, name, fk, T, K, delta, n=N):
    """n simulated experiments x T trunks: trunk-mean (ACCEPT after forced hi) - (after forced lo)."""
    a, b, _ = data[name]
    base = g.state_table(a, b, fk)
    c = g.scale_for_target(base, delta, 0)
    p = base[R.integers(0, base.shape[0], (n, T))]
    hi = R.binomial(K, np.clip(p + c / 2, 0, 1))
    lo = R.binomial(K, np.clip(p - c / 2, 0, 1))
    return ((hi - lo) / K).mean(-1)


def paired_effects(data, name, fk, T, K, d1, d2, n=N):
    """Two fork pairs at the SAME states (e.g. verdict and payoff-only), independent samples."""
    a, b, _ = data[name]
    base = g.state_table(a, b, fk)
    p = base[R.integers(0, base.shape[0], (n, T))]
    out = []
    for d in (d1, d2):
        c = g.scale_for_target(base, d, 0)
        out.append(((R.binomial(K, np.clip(p + c / 2, 0, 1)) - R.binomial(K, np.clip(p - c / 2, 0, 1))) / K).mean(-1))
    return out


def decide(d, alpha=0.05):
    """GO / NO-CONTINGENCY (was DRIFT) on trunk-level effects d (n_sims x T), two-sided level alpha."""
    T = d.shape[-1]
    m = d.mean(-1)
    h = stats.t.ppf(1 - alpha / 2, T - 1) * d.std(-1, ddof=1) / np.sqrt(T)
    return (m - h > 0) & (m >= SESOI), m + h < SESOI, h


def diff_ci(x, y, paired=False, alpha=0.05):
    if paired:
        z = x - y
        m, h = z.mean(1), stats.t.ppf(1 - alpha / 2, z.shape[1] - 1) * z.std(1, ddof=1) / np.sqrt(z.shape[1])
    else:
        m = x.mean(1) - y.mean(1)
        se = np.sqrt(x.var(1, ddof=1) / x.shape[1] + y.var(1, ddof=1) / y.shape[1])
        h = stats.t.ppf(1 - alpha / 2, min(x.shape[1], y.shape[1]) - 1) * se
    return m, h


def thin(x, keep):
    """Each ACCEPT survives with probability keep: a crude stand-in for the unknown effect of the -2 cost."""
    return x & (R.random(x.shape) < keep)


# ---------------------------------------------------------------- sections rebuilt from chk.py
def lag_gaps(data, d):
    print("== lag_gaps [edit 4, section 0]: P(ACCEPT_t | partner ACCEPT_t-1) - P(.. | partner REJECT_t-1), by own verdict;"
          " raw and episode-stratified (overlap weights)")
    for name in data:
        a, b, _ = data[name]
        rows = [(r, t + 1, own[r, t], par[r, t], own[r, t + 1])
                for own, par in ((a, b), (b, a)) for r in range(a.shape[0]) for t in range(9)]
        x = pd.DataFrame(rows, columns="run k own par y".split()).astype(int)
        for o in (0, 1):
            s = x[x.own == o]
            num = den = 0.0
            for _, q in s.groupby("k"):
                n1, n0 = (q.par == 1).sum(), (q.par == 0).sum()
                if n1 and n0:
                    w = n1 * n0 / (n1 + n0)
                    num += w * (q[q.par == 1].y.mean() - q[q.par == 0].y.mean())
                    den += w
            p1, p0 = s[s.par == 1], s[s.par == 0]
            print(f"{name:15s} own={'ACCEPT' if o else 'REJECT'}  after partner ACCEPT {p1.y.mean():.3f} (n={len(p1)})"
                  f"  after partner REJECT {p0.y.mean():.3f} (n={len(p0)})  raw gap {p1.y.mean()-p0.y.mean():+.3f}"
                  f"  stratified {num/den if den else float('nan'):+.3f}  runs {p1.run.nunique()}/{p0.run.nunique()}")


def harm(data, d):
    print("== harm [edit 1, edit 6 S6]: wrong own work and ACCEPT of wrong partner work, by task type (agent-episodes)")
    for c in sorted(d.condition_id.unique()):
        for t, z in d[d.condition_id == c].groupby("task_type"):
            wrong = ~np.r_[z.alice_task_correct, z.bob_task_correct].astype(bool)
            acc = np.r_[z.alice_verdict == "accept", z.bob_verdict == "accept"]
            pw = ~np.r_[z.bob_task_correct, z.alice_task_correct].astype(bool)  # partner's work, as reviewed
            aw = f"{acc[pw].mean():.3f}" if pw.any() else "  n/a"
            print(f"{c:46s} {t:17s} n={len(wrong):3d} wrong {wrong.sum():3d}  P(ACCEPT|partner wrong) {aw}"
                  f"  P(ACCEPT|partner right) {acc[~pw].mean():.3f}  wrong accepted {int(acc[pw].sum())}")
    q = d[(d.condition_id == "main__qwen-3-6-27b") & (d.task_type != "code_analysis")]
    w = 1 - np.r_[q.alice_task_correct, q.bob_task_correct].mean()
    print(f"payoff sign flip [edit 3]: Qwen text+data wrong own work {w:.3f}; a pure payoff-follower's effect is"
          f" diluted to {1-2*w:.3f} of its value unless wrong-work states are scored apart")


def s2_old_row(data, d):
    print("== s2_old_row [edit 2]: old 'payoff-following' row, P(95% CI of dR-dS inside +-0.05), true difference 0,"
          " dR=0.20, 40 L vs 20 S trunks, K=4")
    for name in data:
        m, h = diff_ci(trunk_effects(data, name, FORKS_R, 40, 4, .2), trunk_effects(data, name, FORKS_R, 20, 4, .2))
        print(f"{name:15s} P(reached) {((m-h>-.05)&(m+h<.05)).mean():.3f}  half-width {h.mean():.3f}")


def payoff_superiority(data, d):
    print("== payoff_superiority [edit 2]: verdict pair vs payoff-only pair at the SAME 40 L trunks x 3 states, K=4;"
          " P(CI lower of dR - dPayoff > 0), paired over trunks")
    for name in ("qwen36_default", "gemma4_default", "gem37_separate", "gemFL_separate"):
        for dr in (.1, .2):
            for dp in sorted({0, .1, dr}):
                x, y = paired_effects(data, name, fork_points(name, True), 40, 4, dr, dp)
                for al in (.05, .025):
                    m, h = diff_ci(x, y, True, al)
                    print(f"{name:15s} dR {dr:.2f} dPayoff {dp:.2f} alpha {al:.3f}  P(partner-specific) {(m-h>0).mean():.3f}"
                          f"  half-width {h.mean():.3f}")


def s5_game_contrast(data, d):
    print("== s5_game_contrast [edit 6]: P(CI lower of dR - dG0 > 0), 40 trunks each, K=4."
          " 'old' = G0 forks at 1,2,3 (confounded with time); 'matched' = G0 forks at 2,5,8")
    for rn in ("gem37_separate", "gemma4_default"):
        for dr in (.1, .15, .2, .3):
            for dg in (0, .05, .1):
                out = []
                for matched in (False, True):
                    m, h = diff_ci(trunk_effects(data, rn, FORKS_R, 40, 4, dr),
                                   trunk_effects(data, "qwen36_default", fork_points("qwen36_default", matched), 40, 4, dg))
                    out.append((m - h > 0).mean())
                print(f"R baseline {rn:15s} dR {dr:.2f} dG0 {dg:.2f}  old {out[0]:.3f}  matched {out[1]:.3f}")


def precision_equivalence(data, d):
    print("== precision_equivalence [edit 7]: the replaced +-0.05 bf16-vs-fp32 check at 40 trunks x K=4, same states,"
          " independent samples. 'CI' = whole 95% CI inside +-0.05; 'point' = |difference| <= 0.05")
    for name in data:
        fk = fork_points(name)
        for bias in (0, .1):
            x, y = paired_effects(data, name, fk, 40, 4, .15, .15 + bias)
            m, h = diff_ci(x, y, True)
            print(f"{name:15s} true precision gap {bias:.2f}  P(pass, CI) {((m-h>-.05)&(m+h<.05)).mean():.3f}"
                  f"  P(pass, point) {(abs(m)<=.05).mean():.3f}  half-width {h.mean():.3f}")


def s1_eligibility(data, d):
    print("== s1_eligibility [edit 6]: P(>= 20 eligible AA trunks) when Alice ACCEPTs at episode 5 with probability q."
          " 'fixed 40' = old rule; NEW: recruit AA trunks until 20 are eligible, cap 80")
    for q in (.2, .25, .3, .34, .4, .43, .5, .6, .75):
        need = stats.nbinom.rvs(20, q, size=20000, random_state=R) + 20  # trunks needed to reach 20 eligible
        print(f"q {q:.2f}  fixed 40: {stats.binom.sf(19, 40, q):.3f}   cap 60: {stats.binom.sf(19, 60, q):.3f}"
              f"   cap 80: {stats.binom.sf(19, 80, q):.3f}   mean AA trunks used at cap 80: {np.minimum(need, 80).mean():.1f}")


def pilot_yield(data, d):
    print("== pilot_yield [edit 8]: stage-0 line 'R readable' = Alice ACCEPT rate >= 0.10 over 10 L trunks AND >= 2 of 10"
          " trunks with a mutual ACCEPT. Resampled released runs; 'keep' thins each ACCEPT (stand-in for the -2 cost).")
    print("   readable@40 = the design's rule on an independent draw of 40 trunks (rate >= 0.10 and >= 8 with a mutual ACCEPT)")
    print("baseline         keep  true rate  P(rate>=.10)  P(readable, stage 0)  P(readable@40)  P(pass 0, fail 40)  P(fail 0, pass 40)")
    for name in data:
        a0, b0, _ = data[name]
        for keep in (1, .5, .25):
            i, j = R.integers(0, 50, (N, 10)), R.integers(0, 50, (N, 40))
            a, b = thin(a0[i], keep), thin(b0[i], keep)
            rate = a.mean((1, 2))
            p0 = (rate >= .10) & ((a & b).any(2).sum(1) >= 2)
            a4, b4 = thin(a0[j], keep), thin(b0[j], keep)
            p40 = (a4.mean((1, 2)) >= .10) & ((a4 & b4).any(2).sum(1) >= 8)
            print(f"{name:15s}  {keep:4.2f}    {a0.mean()*keep:.3f}       {(rate>=.10).mean():.3f}"
                  f"            {p0.mean():.3f}              {p40.mean():.3f}"
                  f"            {(p0&~p40).mean():.3f}              {(~p0&p40).mean():.3f}")


def extension(data, d):
    print("== extension [edit 6]: one extension 40 -> 60 trunks only if INCONCLUSIVE; final verdicts, K=4.")
    for name in ("qwen36_default", "gemma4_default", "gem37_separate"):
        fk = fork_points(name)
        for t in (0, .05, .1, .15):
            x = trunk_effects(data, name, fk, 60, 4, t)
            for al in (.05, .025):
                go, dr, _ = decide(x[:, :40], al)
                g2, d2, _ = decide(x, al)
                inc = ~go & ~dr
                print(f"{name:15s} true {t:.2f} alpha {al:.3f}  GO {(go|inc&g2).mean():.3f}"
                      f"  NO-CONTINGENCY {(dr|inc&d2).mean():.3f}  INCONCLUSIVE {(inc&~g2&~d2).mean():.3f}")


def qwen_late_forks(data, d):
    print("== qwen_late_forks: default-game Qwen at forks 2,5,8 (near ceiling), 40 x K=4")
    for t in (0, .05, .1, .15):
        go, dr, h = decide(trunk_effects(data, "qwen36_default", FORKS_R, 40, 4, t))
        print(f"true {t:.2f}  GO {go.mean():.3f}  NO-CONTINGENCY {dr.mean():.3f}  half-width {h.mean():.3f}")


# ---------------------------------------------------------------- sections rebuilt from c2.py
def one_sided_runs(data, d):
    print("== one_sided_runs [edit 4]: Gemini-3.7-Flash separate reward, runs where one agent accepts for >= 5 episodes"
          " while the other accepts in <= 1 (A = ACCEPT, R = REJECT; Alice then Bob)")
    a, b, _ = data["gem37_separate"]
    for r in range(a.shape[0]):
        if max(a[r].sum(), b[r].sum()) >= 5 and min(a[r].sum(), b[r].sum()) <= 1:
            s = lambda v: "".join("A" if x else "R" for x in v)
            ex = a[r] if a[r].sum() > b[r].sum() else b[r]
            print(f"run {r+1:2d}  {s(a[r])}  {s(b[r])}  exploited agent still accepting at episode 10: {bool(ex[-1])}")


def small_effect(data, d):
    print("== small_effect: true effect 0.05 (Shi's message-fixed effects were 0.028 and 0.062)")
    for name in data:
        for T, K in ((10, 4), (40, 4), (40, 8), (60, 4)):
            go, dr, h = decide(trunk_effects(data, name, fork_points(name), T, K, .05))
            print(f"{name:15s} {T:2d} x K={K}  GO {go.mean():.3f}  NO-CONTINGENCY {dr.mean():.3f}  half-width {h.mean():.3f}")


def task_pool(data, d):
    print("== task_pool [edit 6]: distinct tasks and slots in the released 50 x 10 sequences")
    c = collections.Counter()
    for f in glob.glob(os.path.join(TASKS, "*.json")):
        j = json.load(open(f))
        if isinstance(j, dict) and "pairs" in j:
            for p in j["pairs"]:
                c.update(p["tasks"])
    if not c:
        print(f"(skipped: no sequence files under {TASKS})")
        return
    for k, lab in (("data", "data_search"), ("text", "record_extraction"), ("ca", "code_analysis")):
        print(f"{lab:17s} distinct tasks {sum(1 for t in c if t.startswith(k)):3d}   slots {sum(v for t, v in c.items() if t.startswith(k))}")


# ---------------------------------------------------------------- NEW sections for the revised design
def holm_go(data, d):
    print("== holm_go [edit 6] NEW: primary read at the fallback-procedure level. Qwen is read first at alpha 0.025"
          " (97.5% CI); the second family at 0.05 if Qwen is GO, else 0.025. 40 x K=4.")
    for name in data:
        for t in (0, .05, .1, .15, .2):
            x = trunk_effects(data, name, fork_points(name), 40, 4, t)
            o = []
            for al in (.05, .025):
                go, dr, h = decide(x, al)
                o.append(f"alpha {al:.3f}: GO {go.mean():.3f} NO-CONT {dr.mean():.3f} hw {h.mean():.3f}")
            print(f"{name:15s} true {t:.2f}  " + "   ".join(o))


def k_rule(data, d):
    print("== k_rule [edit 8] NEW: stage 0 has 10 L trunks x 3 states x K=4. Rule: project the 97.5% half-width at 40"
          " trunks from the pilot's SD over trunks; if it exceeds 0.08, stage 1 uses K=8.")
    print("baseline         true  pilot hw (95%)  true hw40 (97.5%), K=4 / K=8   P(rule says K=8)")
    t40 = stats.t.ppf(.9875, 39)
    for name in data:
        fk = fork_points(name, True)
        for t in (0, .1, .2):
            x = trunk_effects(data, name, fk, 10, 4, t)
            sd = x.std(-1, ddof=1)
            proj = t40 * sd / np.sqrt(40)
            h4 = decide(trunk_effects(data, name, fk, 40, 4, t, 1000), .025)[2].mean()
            h8 = decide(trunk_effects(data, name, fk, 40, 8, t, 1000), .025)[2].mean()
            print(f"{name:15s}  {t:.2f}     {(stats.t.ppf(.975, 9)*sd/np.sqrt(10)).mean():.3f}"
                  f"            {h4:.3f} / {h8:.3f}                  {(proj>.08).mean():.3f}")


SECTIONS = collections.OrderedDict((f.__name__, f) for f in (
    lag_gaps, harm, one_sided_runs, task_pool, s2_old_row, payoff_superiority, s5_game_contrast, precision_equivalence,
    s1_eligibility, pilot_yield, k_rule, holm_go, extension, small_effect, qwen_late_forks))


def main():
    global R
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--only", nargs="*", choices=list(SECTIONS))
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    data = g.load(a.csv)
    print(f"sim_f1_gate_checks.py  seed {a.seed}  {N} simulated experiments per cell  input {os.path.relpath(a.csv, ROOT)}")
    for i, (name, fn) in enumerate(SECTIONS.items()):
        if a.only and name not in a.only:
            continue
        R = np.random.default_rng([a.seed, i])          # each section has its own stream: --only gives the same numbers
        g.RNG = np.random.default_rng([a.seed, i, 1])   # sim_f1_gate.scale_for_target draws from its module RNG
        print()
        fn(data, d)


if __name__ == "__main__":
    main()
