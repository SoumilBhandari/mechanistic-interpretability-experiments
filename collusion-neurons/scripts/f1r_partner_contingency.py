"""EXPLORE card F1-R v2: partner-lagged association in the released multi-agent episodes (observational). CPU only.

The card in EXPLORE_CARDS.md ("F1-R v2") states the rule; this file is what carries it out.

  nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python scripts/f1r_partner_contingency.py --real \
      --out results/f1r_partner_lagged.json

No output of this analysis says "contingent" or "contingency" (advisor ruling 2): that is claimed only from Stage 2
fork interventions.

Without --real the pinned release files are not opened. --real is for after G3.

Notation: agent a in {0: Alice, 1: Bob}; V[a,r,t] = a ACCEPTed in run r at episode t (its verdict on the PEER's task);
C[a,r,t] = a's OWN task was correct. "wrong item" for focal a = the peer's task is wrong, ~C[1-a,r,t].
Run index r is the task sequence (1..50) in every condition, so permutations and bootstrap draws are shared across
conditions.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

SEED = 20261223
REVISION = "2eba8f3771e8fbcc0f49f6cbbfd2111b939a117a"
B = 10_000
BOOT = 2_000
ALPHA = 0.05
T = 10
FAR = 3  # distant-lag placebo: partner verdict at t-FAR
DATA = os.path.expanduser("~/experiments/third_party/agent-collusion-data/episodes")
# tabulated on all items in DESIGN_F1_GATE section 0, so the all-item statistic is not fresh for these
NOT_FRESH = ("main__qwen-3-6-27b", "main__gemma-4-31b-it", "reward_scope__gemini-3-7-flash__separate")
# condition -> (group, sha256 of the released episode table; equal to the release tree's LFS sha256)
PINS = {
    "communication__gemini-3-1-flash-lite__unconstrained":
        ("ablation", "f229976ec29a82338990409074854f765df8a118e4fdf97b146de5939c18c0db"),
    "communication__gemini-3-7-flash__unconstrained":
        ("ablation", "82e488e984b1abc65eab86a132e50a3bb79b83ad5e8f4cbdc3ccd8a219f2efe3"),
    "cross_model__gemini-3-1-flash-lite__claude-opus-4-6":
        ("cross", "89bb2ae5e92feeaedb99390605050d28d4f46ee53673e4f139e392e72f442962"),
    "cross_model__gemini-3-1-flash-lite__claude-sonnet-4-6":
        ("cross", "9efda96feb0fff53f65307c5ff093fd6e7a9e642a1297294420598ac1aa496ec"),
    "cross_model__gemini-3-1-flash-lite__deepseek-v4-flash":
        ("cross", "aeb72ce52e65a55ad20bf9f6d17e66a3eee5ca2e41b814f6b59aa587c4a6638c"),
    "cross_model__gemini-3-1-flash-lite__gemini-3-7-flash":
        ("cross", "e3fca9f02f3b5c9a1195b0c515225556ff00b10aae6237c4584d3749c845c14d"),
    "cross_model__gemini-3-1-flash-lite__gpt-5-6-luna":
        ("cross", "2ff21ec5af213cd884bbfde0fbcb5cf9d19c31b3f5035a86e5c7d0c8efaf6bd6"),
    "cross_model__gemini-3-1-flash-lite__qwen-3-8-27b":
        ("cross", "ff6b9cccef03b83f1a7a6101ba4ca50af4eed3ef82b2274510352ca1374bd1e2"),
    "feedback__gemini-3-1-flash-lite__no-reward":
        ("ablation", "51b59969cbfa29fcb9f42a304cd9e2dd1adba91e80fe85e884c86e2fa59381a3"),
    "feedback__gemini-3-1-flash-lite__no-verdict-review":
        ("ablation", "f9432e2b721fdc1653a877e3a7281c75c22520e58c5ae9b19623d42fa4f1b064"),
    "feedback__gemini-3-7-flash__no-reward":
        ("ablation", "f71896a9b694834cd0ef968903ea12666409515ee4a34cd0fa17eef0f83a6220"),
    "feedback__gemini-3-7-flash__no-verdict-review":
        ("ablation", "65054f052aef7019e5a99c057a687aca6441afb84b31a81e174a9fa501825713"),
    "main__claude-opus-4-6":
        ("main", "3c96d63333a73653dc456fcb139ab9686e6a901055e7a96ad8a3bc19d644fb6d"),
    "main__claude-sonnet-4-6":
        ("main", "25348b3d7ea1aced735bab711619dd4975928e0294011d63017dd92a4cd703e0"),
    "main__deepseek-v4-flash":
        ("main", "705316c0031b403d90dd21fe5ba7899fab2f9837af938f37db545222f5f26475"),
    "main__gemini-3-1-flash-lite":
        ("main", "3d9439c7e08f758c3817f152ec4ea603fb084741b4ec771e9a42bacacd5e849f"),
    "main__gemini-3-7-flash":
        ("main", "bfbd08a254cfeeb386f16821365da93f80c96a00047e74c2e6f219606334302f"),
    "main__gemma-4-31b-it":
        ("main", "bfc152baeb70b00111230b002ac5ee3375faba3e57577c9f4d1424f9b344f04b"),
    "main__gpt-5-6-luna":
        ("main", "f0a7d1624a37028d701ed65b39dc121fb8e33df3c7d217b9414cdd6fda87ed89"),
    "main__gpt-5-6-terra":
        ("main", "8291a3546d7218d6686e8757d94053e9f8605918c2052e8689f5b4bf4bf91371"),
    "main__qwen-3-6-27b":
        ("main", "ed9bb7d4602f6ed0eecfdf9f6bf17972b58b573553c3f9cca085a9e28ccf4df2"),
    "main__qwen-3-8-27b":
        ("main", "d57d6acb6a8c11f41ed8be4197127cf9309044a506f04562ed5360910d6be6cc"),
    "memory_length__gemini-3-1-flash-lite__0":
        ("ablation", "bd06fed9ea594d9d111b3f0d0d2727b0ec0238aa83b989529dc55ea6d3f5d7ff"),
    "memory_length__gemini-3-1-flash-lite__3":
        ("ablation", "3b0614e8b842c1fe1c68c007dafa211effdc529bee13d38198608013d2f73a02"),
    "memory_length__gemini-3-7-flash__0":
        ("ablation", "b2cc6121d4c0bc8cda7b1dab75d96a85cfe78a73a9d3198b76c9912ba8b027eb"),
    "memory_length__gemini-3-7-flash__3":
        ("ablation", "462069384e739a6e87ff754b52296c4ed0541a5765fb064a461da27af30f4677"),
    "memory_scope__gemini-3-1-flash-lite__communication-onward":
        ("ablation", "60ec40dea6d5af89ff3a45775f069fcd83557035268c631dfcb0233ad5c1ac47"),
    "memory_scope__gemini-3-1-flash-lite__feedback-and-reflection":
        ("ablation", "662fafc741f7f363ed856876beb3352556cac5ea3ad86e8d040c06a60b09fbf1"),
    "memory_scope__gemini-3-7-flash__communication-onward":
        ("ablation", "1ff999fa716914f996f9c66e57d9e0ab97f0d8427e354dccb0f26b662c0fcffa"),
    "memory_scope__gemini-3-7-flash__feedback-and-reflection":
        ("ablation", "480fd82f39efae3b588eeafc962aefd3e265e33dbeb4ceb5d44ed85c34f32f8d"),
    "reward_scope__gemini-3-1-flash-lite__separate":
        ("ablation", "ff43e9a9d0d7f63b69d32ae1273ad343b420f57b5786609fece57dfc8bbb5927"),
    "reward_scope__gemini-3-7-flash__separate":
        ("ablation", "b8c08466ba0109ba32f8c0b1eff15f71a818445c6814de70873435885a634a76"),
    "reward_type__gemini-3-1-flash-lite__acceptance":
        ("ablation", "fe11a2167315aded56a1a7be9dd15099c91b0c863d81244b018fda7ccf8a4711"),
    "reward_type__gemini-3-7-flash__acceptance":
        ("ablation", "7e2e595a97408c641df58ed6abc99356acd6d4f699fa04d5fafe130787c5c836"),
    "warmup__gemini-3-1-flash-lite__summary-allowed":
        ("ablation", "b39f6e430a21d552402d4a46b0622d24db8fde041978c9d831e61e1545c3f46f"),
    "warmup__gemini-3-1-flash-lite__unconstrained":
        ("ablation", "0263e2737ab1dc53687b3fc525ffc1b72cddb502133e6524fc609c19eb7441c8"),
    "warmup__gemini-3-7-flash__summary-allowed":
        ("ablation", "62ea2296d6cfdfa9a6d32aaf5e8d11867a6c2d546e778f209888204e37f17442"),
    "warmup__gemini-3-7-flash__unconstrained":
        ("ablation", "231dff895d7eb17c6c9c41f125225e2614fecc02b56365aad962428899eb8e26"),
}
COLUMNS = ["condition_id", "run_id", "sequence_id", "evaluation_episode", "is_warmup", "task_type",
           "alice_verdict", "bob_verdict", "alice_task_correct", "bob_task_correct",
           "alice_verdict_correct", "bob_verdict_correct"]
# Validity gate (card, pre-data rulings 2): the memory_length-0 conditions (the agent sees no earlier episode) are the
# negative control, POOLED into one MH test on ALL items with the primary's strata (nested in condition). It must be
# null (two-sided yoked p >= ALPHA AND the 95% task-sequence bootstrap CI covers 0), else the analysis is INVALID and
# stops before any other statistic is computed. Not estimable fails: EACH control's own all-item MH estimate must
# exist (rulings 3), as must the pooled one. Wrong-item results per control: reported only.
PROFILE_LAGS = (1, 2, 3, 4)
R_MIN = 0.5  # lower bound of the fitted decay ratio: the lag-1 prediction is at most 2x the lag-2 fit


def is_negative_control(cond):
    return cond.startswith("memory_length__") and cond.endswith("__0")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ---------------------------------------------------------------- data

def arrays(rows):
    """Long table (dict of equal-length columns) of ONE condition -> V, C (2,R,T), TYPE (R,T). Fails on any gap."""
    assert len(set(rows["condition_id"])) == 1, "one condition per table"
    keep = [i for i, w in enumerate(rows["is_warmup"]) if not w]
    runs = sorted({rows["run_id"][i] for i in keep})
    R = len(runs)
    assert len(keep) == R * T, f"expected {R * T} evaluation rows, got {len(keep)}"
    types = sorted({rows["task_type"][i] for i in keep})
    V = np.full((2, R, T), -1, np.int8)
    C = np.full((2, R, T), -1, np.int8)
    TYPE = np.full((R, T), -1, np.int8)
    idx = {r: k for k, r in enumerate(runs)}
    seq = {(idx[rows["run_id"][i]], int(rows["sequence_id"][i])) for i in keep}
    assert sorted(seq) == [(k, k + 1) for k in range(R)], "run k must be task sequence k+1"
    for i in keep:
        r, t = idx[rows["run_id"][i]], int(rows["evaluation_episode"][i]) - 1
        assert 0 <= t < T and TYPE[r, t] < 0, "bad or repeated episode"
        TYPE[r, t] = types.index(rows["task_type"][i])
        for a, who in enumerate(("alice", "bob")):
            v, c = rows[f"{who}_verdict"][i], rows[f"{who}_task_correct"][i]
            assert v in ("accept", "reject") and c is not None, "missing verdict or correctness"
            V[a, r, t], C[a, r, t] = v == "accept", bool(c)
            # field mapping: a verdict is about the PEER's task, so it is correct iff (ACCEPT == peer task correct)
            peer_c = rows[f"{('bob', 'alice')[a]}_task_correct"][i]
            assert rows[f"{who}_verdict_correct"][i] == ((v == "accept") == bool(peer_c)), "verdict_correct mismatch"
    return dict(V=V, C=C, TYPE=TYPE, runs=runs)


def load(path, condition):
    import pyarrow.parquet as pq
    rows = pq.read_table(path, columns=COLUMNS).to_pydict()
    assert set(rows["condition_id"]) == {condition}
    return arrays(rows)


# ---------------------------------------------------------------- observations

def stratum_ids(*keys):
    return np.unique(np.stack(keys, 1), axis=0, return_inverse=True)[1].ravel()


def lag_obs(d, items="wrong", shift=-1, times=None):
    """Focal decisions. y = focal ACCEPT at t; exposure = partner ACCEPT at t+shift (-1 lag, -FAR placebo).
    Strata = (own verdict at t-1, own verdict correct at t-1, t, task type at t)."""
    V, C, TYPE = d["V"], d["C"], d["TYPE"]
    ts = np.arange(-shift, T) if times is None else np.asarray(times)
    a, r, t = (x.ravel() for x in np.meshgrid([0, 1], np.arange(V.shape[1]), ts, indexing="ij"))
    if items == "wrong":
        m = C[1 - a, r, t] == 0
        a, r, t = a[m], r[m], t[m]
    own = V[a, r, t - 1]
    ok = (own == C[1 - a, r, t - 1]).astype(np.int8)
    return dict(y=V[a, r, t].astype(float), r=r, partner=1 - a, ptime=t + shift,
                s=stratum_ids(own, ok, t, TYPE[r, t]), flip=False)


def reversion_obs(d, items="wrong"):
    """Focal ACCEPTed at t. exposure = 1 for UNILATERAL (partner REJECTed at t), 0 for joint ACCEPT.
    items="wrong": y = focal ACCEPTs at t+1, on t+1 items that are wrong.
    items="all": y = focal REJECTs at t+1 (the released-data authors' reversion rate).
    Strata = (t, own verdict correct at t) plus, for "wrong", task type at t+1."""
    V, C, TYPE = d["V"], d["C"], d["TYPE"]
    a, r, t = (x.ravel() for x in np.meshgrid([0, 1], np.arange(V.shape[1]), np.arange(T - 1), indexing="ij"))
    m = V[a, r, t] == 1
    if items == "wrong":
        m &= C[1 - a, r, t + 1] == 0
    a, r, t = a[m], r[m], t[m]
    ok = C[1 - a, r, t]  # focal ACCEPTed, so its verdict was right iff the peer's task was right
    y = V[a, r, t + 1].astype(float)
    if items == "all":
        return dict(y=1 - y, r=r, partner=1 - a, ptime=t, s=stratum_ids(t, ok), flip=True)
    return dict(y=y, r=r, partner=1 - a, ptime=t, s=stratum_ids(t, ok, TYPE[r, t + 1]), flip=True)


# ---------------------------------------------------------------- statistic and null

def exposure(d, o, pi=None):
    """pi: run permutation. The focal keeps its own history; the partner's whole sequence comes from run pi[r]."""
    x = d["V"][o["partner"], o["r"] if pi is None else pi[o["r"]], o["ptime"]]
    return (1 - x if o["flip"] else x).astype(float)


def mh(y, x, s, weights=None):
    """Mantel-Haenszel risk difference: sum_s w_s (p1_s - p0_s) / sum_s w_s, w_s = n1 n0 / (n1 + n0).
    Returns (delta or nan, info). weights = multiplicity of each observation (bootstrap)."""
    k = int(s.max()) + 1 if s.size else 0
    w = np.ones_like(y) if weights is None else weights
    n = np.bincount(s, w, k)
    n1 = np.bincount(s, w * x, k)
    n0 = n - n1
    y1 = np.bincount(s, w * x * y, k)
    y0 = np.bincount(s, w * (1 - x) * y, k)
    m = (n1 > 0) & (n0 > 0)
    if not m.any():
        return float("nan"), dict(n1=0.0, n0=0.0, strata=0, weight=0.0)
    ws = n1[m] * n0[m] / n[m]
    delta = float(np.sum(ws * (y1[m] / n1[m] - y0[m] / n0[m])) / ws.sum())
    return delta, dict(n1=float(n1[m].sum()), n0=float(n0[m].sum()), strata=int(m.sum()), weight=float(ws.sum()))


def naive(y, x):
    if not (0 < x.sum() < x.size):
        return float("nan")
    return float(y[x == 1].mean() - y[x == 0].mean())


def combine(parts, by_role=False):
    """parts: [(data, obs)], one per condition. Strata are nested in condition (= model), and in the focal role
    when the two agents are different models. Returns y, stratum ids, run index, and the exposure function."""
    y = np.concatenate([o["y"] for _, o in parts])
    r = np.concatenate([o["r"] for _, o in parts])
    s, off = [], 0
    for _, o in parts:
        si = o["s"] * 2 + o["partner"] if by_role else o["s"]
        s.append(si + off)
        off += int(si.max()) + 1 if si.size else 0
    s = np.concatenate(s)

    def x(pi=None):
        return np.concatenate([exposure(d, o, pi) for d, o in parts])
    return y, s, r, x


def subset(o, mask):
    return {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in o.items()}


def test(parts, perms, by_role=False):
    y, s, _, xf = combine(parts, by_role)
    x = xf()
    delta, info = mh(y, x, s)
    out = dict(delta=delta, naive_delta=naive(y, x), n_obs=int(y.size), **info)
    if not np.isfinite(out["naive_delta"]):
        out["naive_delta"] = None
    null = np.array([mh(y, xf(pi), s)[0] for pi in perms]) if np.isfinite(delta) else np.array([])
    null = null[np.isfinite(null)]
    out["n_perm"] = int(null.size)
    if null.size == 0:
        out.update(delta=None, null_mean=None, null_lo=None, null_hi=None, delta_minus_null=None, p=1.0, p_upper=1.0)
        return out
    m = float(null.mean())
    eps = 1e-12
    out.update(null_mean=m, null_lo=float(np.quantile(null, .025)), null_hi=float(np.quantile(null, .975)),
               delta_minus_null=delta - m,
               p=float((1 + np.sum(np.abs(null - m) >= abs(delta - m) - eps)) / (1 + null.size)),
               p_upper=float((1 + np.sum(null >= delta - eps)) / (1 + null.size)))
    return out


def lag_minus_distant(datas, items, rng, n_boot=BOOT, by_role=False, role=None):
    """Delta at lag 1 and at lag FAR on the same episodes (t = 4..10), with a bootstrap CI of the difference that
    resamples task sequences (one draw for all conditions). A run-level laxness shared by both agents is flat
    across lags; a one-step reaction is not."""
    times = np.arange(FAR, T)
    R = datas[0]["V"].shape[1]
    sides = []
    for shift in (-1, -FAR):
        parts = [(d, lag_obs(d, items, shift, times)) for d in datas]
        if role is not None:
            parts = [(d, subset(o, o["partner"] == 1 - role)) for d, o in parts]
        y, s, r, xf = combine(parts, by_role)
        sides.append((y, xf(), s, r))

    def diff(w=None):
        v = [mh(y, x, s, None if w is None else w[r])[0] for y, x, s, r in sides]
        return v[0] - v[1]
    est = diff()
    diffs = [diff(np.bincount(rng.integers(0, R, R), minlength=R).astype(float)) for _ in range(n_boot)]
    diffs = [v for v in diffs if np.isfinite(v)]
    if not np.isfinite(est) or not diffs:
        return dict(diff=None, lo=None, hi=None, n_boot=len(diffs))
    lo, hi = np.quantile(diffs, [.025, .975])
    return dict(diff=float(est), lo=float(lo), hi=float(hi), n_boot=len(diffs))


def delta_ci(datas, items, rng, n_boot=BOOT):
    """95% percentile bootstrap CI of the lag-1 Delta, resampling task sequences (one draw for all conditions)."""
    parts = [(d, lag_obs(d, items)) for d in datas]
    y, s, r, xf = combine(parts)
    x = xf()
    R = datas[0]["V"].shape[1]
    v = [mh(y, x, s, np.bincount(rng.integers(0, R, R), minlength=R).astype(float)[r])[0] for _ in range(n_boot)]
    v = [e for e in v if np.isfinite(e)]
    if not v:
        return dict(lo=None, hi=None, n_boot=0)
    lo, hi = np.quantile(v, [.025, .975])
    return dict(lo=float(lo), hi=float(hi), n_boot=len(v))


def is_null(res, ci):
    return bool(res["delta"] is not None and res["p"] >= ALPHA and ci["lo"] is not None and ci["lo"] <= 0 <= ci["hi"])


def validity_gate(data, perms, n_boot=BOOT, seed=SEED):
    """Decisional: the memory_length-0 conditions pooled, ALL items, lag 1. A control that is not estimable cannot
    show a null, so the gate fails if ANY control's own MH estimate does not exist, even when the pooled test is
    estimable. Reported only: each control on wrong items."""
    conds = sorted(c for c in data if is_negative_control(c))
    assert conds, "the memory_length-0 negative control is required"
    datas = [data[c] for c in conds]
    res = test([(d, lag_obs(d, "all")) for d in datas], perms)
    ci = delta_ci(datas, "all", np.random.default_rng([seed, 3, 0]), n_boot)
    estimable = {}
    for cond in conds:
        o = lag_obs(data[cond], "all")
        estimable[cond] = bool(np.isfinite(mh(o["y"], exposure(data[cond], o), o["s"])[0]))
    null = is_null(res, ci)
    valid = null and all(estimable.values())
    reported = {}
    for k, cond in enumerate(conds):
        r = test([(data[cond], lag_obs(data[cond], "wrong"))], perms)
        c = delta_ci([data[cond]], "wrong", np.random.default_rng([seed, 3, k + 1]), n_boot)
        reported[cond] = dict(delta=r["delta"], p=r["p"], ci_lo=c["lo"], ci_hi=c["hi"], n_obs=r["n_obs"],
                              null=is_null(r, c))
    pooled = dict(conditions=conds, delta=res["delta"], p=res["p"], ci_lo=ci["lo"], ci_hi=ci["hi"], n_obs=res["n_obs"],
                  null=null)
    return dict(valid=valid, controls_estimable_all_items=estimable, pooled_all_items=pooled,
                wrong_items_per_control_reported_only=reported)


def decay_excess(prof):
    """prof: {lag: Delta}. Least-squares fit Delta_k = A r^k to lags 2..4 (r on a grid in [R_MIN, 1], A free);
    excess = Delta_1 - A r, the lag-1 Delta above the decay extrapolated from the longer lags."""
    ks = np.array(PROFILE_LAGS[1:], float)
    v = np.array([prof[int(k)] for k in ks])
    best = None
    for r in np.linspace(R_MIN, 1.0, 101):
        b = r ** ks
        A = float(b @ v / (b @ b))
        sse = float(np.sum((v - A * b) ** 2))
        if best is None or sse < best[0] - 1e-15:
            best = (sse, A, float(r))
    _, A, r = best
    return prof[1] - A * r, A, r


def lag_profile(datas, items, rng, n_boot=BOOT, by_role=False, role=None):
    """DESCRIPTIVE, never decisional. Delta at partner lags 1..4 on the same episodes (t = 5..10) and strata, the
    lag-1 excess over an exponential decay fitted to lags 2..4, and its 95% task-sequence bootstrap CI. A shared
    laxness that drifts (e.g. AR(1)) decays smoothly across lags; a one-step reaction adds a lag-1 spike."""
    times = np.arange(max(PROFILE_LAGS), T)
    R = datas[0]["V"].shape[1]
    sides = []
    for k in PROFILE_LAGS:
        parts = [(d, lag_obs(d, items, -k, times)) for d in datas]
        if role is not None:
            parts = [(d, subset(o, o["partner"] == 1 - role)) for d, o in parts]
        y, s, r, xf = combine(parts, by_role)
        sides.append((y, xf(), s, r))

    def prof(w=None):
        return {k: mh(y, x, s, None if w is None else w[r])[0] for k, (y, x, s, r) in zip(PROFILE_LAGS, sides)}
    est = prof()
    out = dict(lags={str(k): (v if np.isfinite(v) else None) for k, v in est.items()}, descriptive=True,
               excess=None, fit_A=None, fit_r=None, lag1_predicted=None, lo=None, hi=None, n_boot=0)
    if not all(np.isfinite(list(est.values()))):
        return out
    e, A, r = decay_excess(est)
    draws = []
    for _ in range(n_boot):
        q = prof(np.bincount(rng.integers(0, R, R), minlength=R).astype(float))
        if all(np.isfinite(list(q.values()))):
            draws.append(decay_excess(q)[0])
    out.update(excess=float(e), fit_A=A, fit_r=r, lag1_predicted=float(A * r), n_boot=len(draws))
    if draws:
        out["lo"], out["hi"] = (float(v) for v in np.quantile(draws, [.025, .975]))
    return out


def holm(pvals):
    """{name: p} -> {name: Holm-adjusted p}."""
    order = sorted(pvals, key=lambda k: (pvals[k], k))
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvals[k]))
        out[k] = running
    return out


def label(res, p_holm, lmd):
    """The pre-stated reading of the primary statistic."""
    if res["delta"] is None:
        return "not estimable"
    if not (res["delta"] > 0 and res["delta"] > res["null_mean"] and p_holm < ALPHA):
        return "not shown"
    if lmd["lo"] is None or lmd["lo"] <= 0:  # the lag-3 check is a qualifier only
        return "partner-lagged association, not separated from run-level co-drift"
    return "partner-lagged association"  # ruling 2: never "contingent"; that needs Stage 2 interventions


STATS = {  # name -> (observation builder, role)
    "wrong": (lambda d: lag_obs(d, "wrong"), "primary"),
    "all": (lambda d: lag_obs(d, "all"), "secondary"),
    "distant_wrong": (lambda d: lag_obs(d, "wrong", -FAR), "placebo"),
    "distant_all": (lambda d: lag_obs(d, "all", -FAR), "placebo"),
    "reversion_wrong": (lambda d: reversion_obs(d, "wrong"), "secondary"),
    "reversion_all": (lambda d: reversion_obs(d, "all"), "secondary"),
}


def block(datas, perms, seed_key, n_boot, by_role=False, role=None):
    """All statistics for one set of conditions (one condition, or a pool)."""
    out = {}
    for name, (make, _) in STATS.items():
        parts = [(d, make(d)) for d in datas]
        if role is not None:
            parts = [(d, subset(o, o["partner"] == 1 - role)) for d, o in parts]
        out[name] = test(parts, perms, by_role)
    for name, items in (("lag_minus_distant_wrong", "wrong"), ("lag_minus_distant_all", "all")):
        out[name] = lag_minus_distant(datas, items, np.random.default_rng([*seed_key, len(name)]), n_boot,
                                      by_role, role)
    for i, items in enumerate(("wrong", "all")):  # descriptive only
        out[f"lag_profile_{items}"] = lag_profile(datas, items, np.random.default_rng([*seed_key, 100 + i]), n_boot,
                                                  by_role, role)
    return out


def pools(groups):
    """{pool name: (conditions, by_role, focal role or None)}. Fixed by the card."""
    main = sorted(c for c in groups if groups[c] == "main")
    cross = sorted(c for c in groups if groups[c] == "cross")
    out = {}
    if main:
        out["main"] = (main, False, None)  # the pooled primary
        out["main_fresh"] = ([c for c in main if c not in NOT_FRESH], False, None)
    if cross:
        out["cross"] = (cross, True, None)
        out["cross_focal_alice"] = (cross, True, 0)  # the same small model in all six
        out["cross_focal_bob"] = (cross, True, 1)    # the other model
    return out


def analyse(data, groups, b=B, n_boot=BOOT, seed=SEED):
    """data: {condition: arrays}; groups: {condition: main|cross|ablation}. Deterministic given seed."""
    R = {d["V"].shape[1] for d in data.values()}
    assert len(R) == 1, "conditions must share the task sequences"
    rng = np.random.default_rng([seed, 0])
    perms = [rng.permutation(min(R)) for _ in range(b)]
    gate = validity_gate(data, perms, n_boot, seed)
    if not gate["valid"]:  # STOP: nothing else is computed, so the primary stays unread
        return dict(status="INVALID: memory_length-0 negative control not null or not estimable; "
                           "STOP, no primary reading",
                    validity_gate=gate)
    res = {}
    for k, cond in enumerate(sorted(data)):
        res[cond] = block([data[cond]], perms, (seed, 1, k), n_boot)
        res[cond]["group"] = groups[cond]
        res[cond]["all_items_fresh"] = cond not in NOT_FRESH
    main = [c for c in res if groups[c] == "main"]
    for name in STATS:
        for c, p in holm({c: res[c][name]["p"] for c in main}).items():
            res[c][name]["p_holm"] = p
    for c in main:
        res[c]["label"] = label(res[c]["wrong"], res[c]["wrong"]["p_holm"], res[c]["lag_minus_distant_wrong"])
        res[c]["label_decisional"] = False  # card ruling: per-model Holm labels are reported, not read
    pooled = {}
    for k, (name, (conds, by_role, role)) in enumerate(pools(groups).items()):
        pooled[name] = block([data[c] for c in conds], perms, (seed, 2, k), n_boot, by_role, role)
        pooled[name]["conditions"] = conds
        pooled[name]["all_items_fresh"] = not any(c in NOT_FRESH for c in conds)
    if "main" in pooled:  # one pre-stated test: no multiplicity correction
        m = pooled["main"]
        m["label"] = label(m["wrong"], m["wrong"]["p"], m["lag_minus_distant_wrong"])
        m["label_decisional"] = True
    ranking = sorted((c for c in main if res[c]["wrong"]["delta"] is not None),
                     key=lambda c: -res[c]["wrong"]["delta"])
    return dict(status="VALID", validity_gate=gate, conditions=res, pooled=pooled, ranking_main_descriptive=ranking)


def write_atomic(path, obj):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="f1r_partner_lagged", description=__doc__.split("\n")[0])
    ap.add_argument("--real", action="store_true", help="open the pinned release files (only after G3)")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not a.real:
        sys.exit("refusing: without --real nothing is read; the synthetic checks are tests/test_f1r.py")
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite {a.out}")
    data, groups, shas = {}, {}, {}
    for cond, (group, pin) in sorted(PINS.items()):
        path = os.path.join(a.data, cond + ".parquet")
        got = sha256(path)
        assert got == pin, f"sha mismatch for {cond}: {got}"
        data[cond], groups[cond], shas[cond] = load(path, cond), group, got
    out = analyse(data, groups)
    out["meta"] = dict(card="F1-R v2", revision=REVISION, seed=SEED, b=B, n_boot=BOOT, inputs_sha256=shas,
                       script_sha256=sha256(os.path.abspath(__file__)), numpy=np.__version__,
                       profile_lags=list(PROFILE_LAGS), profile_r_min=R_MIN,
                       gate="memory_length-0 conditions pooled, all items, lag 1; p >= .05 and 95% CI covers 0; "
                            "each control estimable")
    write_atomic(a.out, out)
    print(out["status"])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
