"""QR G4 independent recomputation of F1-R v2 (does not import the analysis script). CPU only."""
import hashlib, json, os, sys, itertools
import numpy as np
import pandas as pd

DATA = os.path.expanduser("~/experiments/third_party/agent-collusion-data/episodes")
SEED = 20261223
T = 10


def load(cond):
    df = pd.read_parquet(os.path.join(DATA, cond + ".parquet"))
    df = df[~df.is_warmup]
    assert len(df) == 500 and df.condition_id.nunique() == 1
    R = df.sequence_id.nunique()
    acc = np.zeros((2, R, T), int)
    vok = np.zeros((2, R, T), int)   # released verdict_correct column (not re-derived)
    tc = np.zeros((2, R, T), int)    # own task correct
    typ = np.empty((R, T), object)
    for row in df.itertuples():
        r, t = int(row.sequence_id) - 1, int(row.evaluation_episode) - 1
        acc[0, r, t] = row.alice_verdict == "accept"; acc[1, r, t] = row.bob_verdict == "accept"
        vok[0, r, t] = row.alice_verdict_correct; vok[1, r, t] = row.bob_verdict_correct
        tc[0, r, t] = row.alice_task_correct; tc[1, r, t] = row.bob_task_correct
        typ[r, t] = row.task_type
    return dict(acc=acc, vok=vok, tc=tc, typ=typ, cond=cond)


def obs(d, items="wrong", lag=1, tmin=None):
    """Long table: focal a, run r, episode t (0-based)."""
    tmin = lag if tmin is None else tmin
    rows = []
    for a in (0, 1):
        for r in range(50):
            for t in range(tmin, T):
                wrong = d["tc"][1 - a, r, t] == 0
                if items == "wrong" and not wrong:
                    continue
                rows.append((d["cond"], a, r, t, d["acc"][a, r, t], d["acc"][a, r, t - 1], d["vok"][a, r, t - 1],
                             d["typ"][r, t], t - lag))
    return pd.DataFrame(rows, columns=["cond", "a", "r", "t", "y", "own", "ok", "type", "pt"])


def mh_df(df, x, keys):
    g = df.assign(x=x).groupby(keys if keys else (lambda i: 0))
    num = den = 0.0
    k = 0
    for _, s in g:
        n1 = (s.x == 1).sum(); n0 = (s.x == 0).sum()
        if n1 == 0 or n0 == 0:
            continue
        w = n1 * n0 / (n1 + n0)
        num += w * (s.y[s.x == 1].mean() - s.y[s.x == 0].mean()); den += w; k += 1
    return (num / den if den else np.nan), k


class Fast:
    """Vectorised MH for permutation / bootstrap, built from the df."""
    def __init__(self, df, datas, keys):
        self.y = df.y.to_numpy(float)
        self.s = df.groupby(keys).ngroup().to_numpy() if keys else np.zeros(len(df), int)
        self.K = self.s.max() + 1
        ci = {d["cond"]: i for i, d in enumerate(datas)}
        self.c = df.cond.map(ci).to_numpy(); self.p = 1 - df.a.to_numpy(); self.r = df.r.to_numpy()
        self.pt = df.pt.to_numpy()
        self.A = np.stack([d["acc"] for d in datas])  # (C,2,R,T)

    def x(self, pi=None):
        rr = self.r if pi is None else pi[self.r]
        return self.A[self.c, self.p, rr, self.pt].astype(float)

    def mh(self, x, w=None):
        w = np.ones_like(self.y) if w is None else w
        n1 = np.bincount(self.s, w * x, self.K); n0 = np.bincount(self.s, w * (1 - x), self.K)
        y1 = np.bincount(self.s, w * x * self.y, self.K); y0 = np.bincount(self.s, w * (1 - x) * self.y, self.K)
        m = (n1 > 0) & (n0 > 0)
        if not m.any():
            return np.nan
        ws = n1[m] * n0[m] / (n1[m] + n0[m])
        return float((ws * (y1[m] / n1[m] - y0[m] / n0[m])).sum() / ws.sum())


def perm_test(f, perms):
    x = f.x(); d = f.mh(x)
    null = np.array([f.mh(f.x(pi)) for pi in perms]); null = null[np.isfinite(null)]
    m = null.mean()
    p = (1 + np.sum(np.abs(null - m) >= abs(d - m) - 1e-12)) / (1 + len(null))
    return dict(delta=d, null_mean=m, lo=np.quantile(null, .025), hi=np.quantile(null, .975), p=p, n=len(null))


def boot_ci(f, rng, nb=2000):
    v = []
    for _ in range(nb):
        w = np.bincount(rng.integers(0, 50, 50), minlength=50).astype(float)[f.r]
        e = f.mh(f.x(), w)
        if np.isfinite(e):
            v.append(e)
    return np.quantile(v, [.025, .975]), np.array(v)


if __name__ == "__main__":
    out = {}
    pins = {}
    src = open(sys.argv[1]).read()  # script path, to read PINS text only
    import re
    for cond, sha in re.findall(r'"([a-z_0-9.\-]+__[a-z0-9.\-_]+)":\s*\n\s*\("\w+", "([0-9a-f]{64})"\)', src):
        pins[cond] = sha
    files = sorted(f[:-8] for f in os.listdir(DATA) if f.endswith(".parquet"))
    got = {c: hashlib.sha256(open(os.path.join(DATA, c + ".parquet"), "rb").read()).hexdigest() for c in files}
    print("pins parsed", len(pins), "files", len(files), "all match", all(got[c] == s for c, s in pins.items()),
          "pins==files", set(pins) == set(files))
    main = sorted(c for c in files if c.startswith("main__"))
    ctrl = ["memory_length__gemini-3-1-flash-lite__0", "memory_length__gemini-3-7-flash__0"]
    D = {c: load(c) for c in files}
    keys = ["cond", "own", "ok", "t", "type"]
    rng = np.random.default_rng([SEED, 0]); perms = [rng.permutation(50) for _ in range(10_000)]
    alt = [np.random.default_rng([7, i]).permutation(50) for i in range(10_000)]  # independent stream

    # counts
    dm = pd.concat([obs(D[c], "wrong") for c in main]); da = pd.concat([obs(D[c], "all") for c in main])
    print("main wrong obs", len(dm), "all obs", len(da))
    print("per-model wrong", dm.groupby("cond").size().to_dict())
    print("per-model wrong rec", dm[dm.type == "record_extraction"].groupby("cond").size().to_dict())

    # gate
    dg = pd.concat([obs(D[c], "all") for c in ctrl])
    print("gate: n", len(dg), "accepts", int(dg.y.sum()), "by cond", dg.groupby("cond").y.sum().to_dict())
    fg = Fast(dg, [D[c] for c in ctrl], keys)
    print("gate MH (pandas)", mh_df(dg, fg.x(), keys))
    for nm, P in (("same perms", perms), ("alt perms", alt)):
        print("gate", nm, perm_test(fg, P))
    (lo, hi), v = boot_ci(fg, np.random.default_rng([SEED, 3, 0]))
    print("gate CI same rng", lo, hi, "frac draws >0", np.mean(v > 0), "==0", np.mean(v == 0), "<0", np.mean(v < 0))
    for s in (1, 2, 3):
        (lo2, hi2), v2 = boot_ci(fg, np.random.default_rng([99, s]))
        print("gate CI alt rng", s, lo2, hi2, "frac>0", np.mean(v2 > 0), "==0", np.mean(v2 == 0))
    for c in ctrl:
        o = obs(D[c], "all"); ff = Fast(o, [D[c]], keys)
        print("control", c, "estimable MH", ff.mh(ff.x()), "accepts", int(o.y.sum()))
        # stratum detail of informative strata
        dd = o.assign(x=ff.x())
        inf = dd.groupby(keys).filter(lambda s: s.x.nunique() == 2)
        print("  informative obs", len(inf), "accepts in them", int(inf.y.sum()))

    # primary
    fm = Fast(dm, [D[c] for c in main], keys)
    x = fm.x()
    print("primary MH pandas", mh_df(dm, x, keys))
    print("naive", dm.y[x == 1].mean() - dm.y[x == 0].mean(), "n1 all", int(x.sum()), "n0 all", int((1 - x).sum()))
    print("primary same perms", perm_test(fm, perms))
    print("primary alt perms", perm_test(fm, alt))
    dd = dm.assign(x=x)
    inf = dd.groupby(keys).filter(lambda s: s.x.nunique() == 2)
    print("informative strata", inf.groupby(keys).ngroups, "n1", int(inf.x.sum()), "n0", int((1 - inf.x).sum()))

    # decomposition: MH with each subset of stratifiers
    print("\nDECOMPOSITION (wrong items, main pooled): MH over subsets of {cond, own, ok, t, type}")
    base = ["cond", "own", "ok", "t", "type"]
    rows = []
    for k in range(0, 6):
        for sub in itertools.combinations(base, k):
            v, n = mh_df(dm, x, list(sub))
            rows.append((sub, v, n))
    for sub, v, n in rows:
        print(f"  {'+'.join(sub) or '(none)':28s} {v:+.4f}  strata {n}")
    # the raw rates
    print("rates: P(y|x) by own", dd.groupby(["own", "x"]).y.agg(["mean", "size"]).to_string())
    print("P(own=1 | x)", dd.groupby("x").own.mean().to_dict())
    print("P(y | own)", dd.groupby("own").y.mean().to_dict())
    json.dump({}, open(os.devnull, "w"))
