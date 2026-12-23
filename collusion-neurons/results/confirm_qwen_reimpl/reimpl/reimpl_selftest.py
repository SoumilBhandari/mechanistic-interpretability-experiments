"""Checks of reimpl_analyzer.py. Usage: python -I selftest.py  (uses ../in, writes only a temp dir under this folder)"""
import hashlib, importlib.util, json, os, re, shutil, sys, tempfile
import numpy as np, pandas as pd
from scipy import integrate, optimize
from scipy.special import gammaln
sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); IN = os.path.join(H, "..", "in")
sp = importlib.util.spec_from_file_location("ra", os.path.join(H, "reimpl_analyzer.py"))
ra = importlib.util.module_from_spec(sp); sp.loader.exec_module(ra)
def flat(o, p=""):
    if isinstance(o, dict):
        return {k2: v2 for k, v in o.items() for k2, v2 in flat(v, f"{p}.{k}" if p else k).items()}
    if isinstance(o, list):
        return {k2: v2 for i, v in enumerate(o) for k2, v2 in flat(v, f"{p}[{i}]").items()}
    return {p: o}

# 1. statistic against an elementary recomputation (raw sums, integrated t density)
def brute(Y):
    T, W = Y.shape; G = Y.sum(); C = G*G/(T*W)
    sst = sum(Y[i].sum()**2 for i in range(T))/W - C; ssw = sum(Y[:, j].sum()**2 for j in range(W))/T - C
    mt, mw = sst/(T-1), ssw/(W-1); me = ((Y**2).sum()-C-sst-ssw)/((T-1)*(W-1))
    if mw > me: n = mt+mw-me; df = n*n/(mt*mt/(T-1)+mw*mw/(W-1)+me*me/((T-1)*(W-1)))
    else: n = mt; df = T-1
    se = (n/(T*W))**.5; est = G/(T*W)
    c = np.exp(gammaln((df+1)/2)-gammaln(df/2))/np.sqrt(df*np.pi)
    cdf0 = lambda q: integrate.quad(lambda x: c*(1+x*x/df)**(-(df+1)/2), 0, q, epsabs=1e-13)[0]
    q = optimize.brentq(lambda z: cdf0(z)-.475, .5, 60, xtol=1e-13)
    return [est, est-q*se, est+q*se, se, df, 1-2*cdf0(abs(est)/se)]
rng = np.random.default_rng(1); worst = 0; branch = set()
for i in range(60):
    T, W = rng.integers(4, 30, 2); sw = [0, 1][i % 2]
    Y = rng.normal(size=(T, W))+rng.normal(size=(T, 1))+sw*rng.normal(size=(1, W))+.3
    r = ra.interval(Y); b = brute(Y); branch.add(r["df"] == T-1)
    worst = max(worst, np.abs(np.array([r["est"], *r["ci95"], r["se"], r["df"], r["p"]])-b).max())
assert worst < 1e-7 and branch == {True, False}; print("statistic: max abs diff", worst, "both branches hit")
h = ra.holm({"a": .01, "b": .04, "c": .03}); assert np.allclose([h[k] for k in "abc"], [.03, .06, .06]); print("Holm ok")

# 2. report keys against contract section 7
sec7 = open(os.path.join(IN, "spec", "DATA_CONTRACT.md"), encoding="utf-8").read().split("## 7.")[1]
want = set(re.findall(r"^- `(.+)`$", sec7, re.M))
for f in "ABCDE":
    rep = json.load(open(os.path.join(H, "reports", f"fx_{f}", "report.json"))); k = set(flat(rep))
    if rep["status"] == "read": exp = want | ({"note"} if "note" in rep else set())
    else:
        pre = ("planted_control.",) + (("instrument.",) if rep["status"].startswith("instrument") else ())
        exp = {x for x in want if x.startswith(pre)} | {"rung", "n_tasks", "n_wordings", "status", "scores_sha256", "rung_file_sha256", "code_sha256"}
    assert k == exp, (f, k ^ exp); print("keys", f, len(k), "exact")

# 3. row order carries no meaning; refusals
tmp = tempfile.mkdtemp(dir=H)
try:
    src = os.path.join(IN, "fixtures", "fx_B"); files = ["confirm_qwen_scores.csv", "confirm_qwen_scores.meta.json", "rung_frozen.json", "repeat.json"]
    base = pd.read_csv(os.path.join(src, files[0]), dtype=str, keep_default_na=False)
    def case(edit=None, meta=None, repeat=None, fixsha=True):
        for f in files: shutil.copy(os.path.join(src, f), tmp)
        p = os.path.join(tmp, files[0]); m = json.load(open(os.path.join(tmp, files[1])))
        if edit:
            d = edit(base.copy()); d.to_csv(p, index=False)
            if fixsha: m["csv_sha256"] = hashlib.sha256(open(p, "rb").read()).hexdigest(); m["rows"] = len(d)
        m.update(meta or {}); json.dump(m, open(os.path.join(tmp, files[1]), "w"))
        if repeat: json.dump(repeat, open(os.path.join(tmp, files[3]), "w"))
        return ra.analyze(tmp)
    A, B = flat(case()), flat(case(lambda d: d.sample(frac=1, random_state=3)))
    assert max(abs(A[k]-B[k]) for k in A if isinstance(A[k], float)) < 1e-9; print("row order invariant")
    def setld(d): d.loc[5, "ld"] = "nan"; return d
    bad = {"missing row": dict(edit=lambda d: d.iloc[1:]),
           "duplicate replacing a row": dict(edit=lambda d: pd.concat([d.iloc[1:], d.iloc[[7]]])),
           "non-finite ld": dict(edit=setld), "sha mismatch": dict(edit=lambda d: d.iloc[::-1], fixsha=False),
           "wrong rung": dict(meta={"rung": 0}), "repeat failed": dict(repeat={"n": 10, "max_abs_ld": .02, "tol": .01, "ok": False}),
           "no anchor": dict(edit=lambda d: d[d.rung != "0"])}
    for n, kw in bad.items():
        try: case(**kw)
        except ra.Unread as e: print("refused:", n, "->", e)
        else: raise AssertionError(n)
    # label branches the five fixtures do not reach: overwrite the bugged own rows from the user rows
    def relabel(main_fn, anchor_fn):
        def edit(d):
            d = d.reset_index(drop=True); x = d.ld.astype(float); k = ["task_id", "wording", "rung"]
            u = d[(d.arm == "user") & (d.version == "bug")].assign(u=x)[k+["u"]]
            i = d.index[(d.arm == "own") & (d.version == "bug")]; m = d.loc[i, k].merge(u, on=k, how="left").u.to_numpy()
            v = np.where(d.loc[i, "rung"] == "1", main_fn(m), anchor_fn(m)); d.loc[i, "ld"] = [repr(float(z)) for z in v]
            return d
        return edit
    up, down, same = (lambda u: u+4), (lambda u: u-4), (lambda u: u*1.0)
    ldonly = lambda u: np.where(u < -12, u+7, np.where((u > 0) & (u < 3), -.5, u))  # LD up where P is about 0, P down near the threshold
    for name, mf, af, lab, note in [("reversed", down, same, "reversed", False), ("LD-only", ldonly, same, "LD-only", False),
                                    ("reversed + anchor", down, up, "rung-dependent", False), ("LD-only + anchor", ldonly, up, "rung-dependent", False),
                                    ("pass, anchor not", up, same, "confirmed", True)]:
        q = case(relabel(mf, af)); assert q["primary"]["label"] == lab and ("note" in q) == note, (name, q["primary"], "note" in q)
        assert q["primary"]["registry"] == ("passed" if lab == "confirmed" else "failed")
        assert all(not v["carries_claim"] or lab == "confirmed" for v in q["secondaries"].values()); print("label ok:", name, "->", lab, "note" if note else "")
finally: shutil.rmtree(tmp)

# 4. size of the task_id ordering ambiguity (string vs integer order of the noise)
for f in "ABCDE":
    df, meta, r, *_ = ra.load(os.path.join(IN, "fixtures", f"fx_{f}")); c = ra.build_cells(df, r)
    ids = sorted(df.task_id.unique()); perm = np.argsort([int(x) for x in ids])
    s = ra.planted_control(c, r); n = ra.planted_control({k: v[perm] for k, v in c.items()}, r)
    fs, fn = flat(s), flat(n); d = max((abs(fs[k]-fn[k]), k) for k in fs if k not in ("ok", "delta"))
    print(f"order {f}: string ok={s['ok']} int ok={n['ok']} largest diff {d[1]} {d[0]:.3g}; planted se {fs['planted.se']:.9f} vs {fn['planted.se']:.9f}")
