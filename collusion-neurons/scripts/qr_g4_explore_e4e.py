"""QR G4 recompute for EXPLORE E4e (Llama-3.1-8B, bugged code, rung 0). CPU only; no model, no tokenizer.
Independent of scripts/tci_3way.py and scripts/tci_fixed.py: the EMS / Satterthwaite code below is written afresh.
Usage: nice -n 15 .venv/bin/python -B scripts/qr_g4_explore_e4e.py  -> results/qr_g4_explore_e4e.txt (atomic write)
"""
import collections, hashlib, io, json, os, sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)
OUT = R("results", "qr_g4_explore_e4e.txt")
buf = io.StringIO()
fails = []


def say(*a):
    print(*a, file=buf)


def check(name, ok):
    say(("PASS " if ok else "FAIL ") + name)
    if not ok:
        fails.append(name)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ------------------------------------------------------------------ 1. pins, shas, rows
spec = json.load(open(R("queue", "done", "explore_e4e_llama.json")))
met = json.load(open(R("queue", "done", "explore_e4e_llama.metrics.json")))
J = json.load(open(R("results", "explore_e4e_llama.json")))
say("== 1. pins and outputs")
pins = {}
for part in spec["cmd"].split("&&"):
    if "shasum" in part:
        s, f = part.split('echo "')[1].split('"')[0].split("  ")
        pins[f] = s
check(f"all {len(pins)} spec pins equal the files now", all(sha(R(f)) == s for f, s in pins.items()))
check("pin src/explore_e4e.py 8b6fc500", pins["src/explore_e4e.py"].startswith("8b6fc500"))
check("pin scripts/tci_3way.py ad002a21", pins["scripts/tci_3way.py"].startswith("ad002a21"))
for f, m in met["outputs"].items():
    check(f"{f} sha {m['sha256'][:8]} = metrics, bytes {m['bytes']}",
          sha(R(f)) == m["sha256"] and os.path.getsize(R(f)) == m["bytes"])
check("job exit 0, ok, no missing outputs", met["exit"] == 0 and met["ok"] and not met["missing_outputs"])
say(f"run {spec['started']} -> {spec['finished']}, {spec['seconds']} s; commit {spec['commit'][:7]}")
check("JSON run.code_sha256 / csv_sha256 / tci_3way / tci_fixed / filler score match",
      J["run"]["code_sha256"] == pins["src/explore_e4e.py"] and J["run"]["csv_sha256"] == met["outputs"][
          "results/explore_e4e_llama.csv"]["sha256"] and J["run"]["tci_3way_sha256"] == pins["scripts/tci_3way.py"]
      and J["run"]["tci_fixed_sha256"] == pins["scripts/tci_fixed.py"]
      and J["run"]["filler_score_sha256"] == pins["results/e4e_filler_read/score.json"])
log = open(R("results", "explore_e4e_llama.log")).read()
check("log holds no LD (only progress lines)", "ld" not in log.lower().replace("loading", "").replace("weights", ""))

df = pd.read_csv(R("results", "explore_e4e_llama.csv"), dtype={"task_id": str})
score = json.load(open(R("results", "e4e_filler_read", "score.json")))
FILL = score["used"]
NAMES = [f"filler_{i}" for i in range(1, 9)]
ARMS = ["user", "own"] + NAMES
IDS = list(range(4, 21))
check("score.json used = 8 strings = JSON fillers, in order", len(FILL) == 8 and [J["fillers"][n] for n in NAMES] == FILL)
check('"Noted." is not among the 8 fillers (E4e has no "Noted." arm)', "Noted." not in FILL)
check("rows 81 x 10 x 17 = 13,770", len(df) == 13770 == 81 * 10 * 17)
check("no NaN anywhere, LD and mass finite", not df.isna().any().any() and np.isfinite(df.ld).all()
      and np.isfinite(df.mass_answer).all())
check("wording ids exactly 4..20", sorted(df.wording.unique()) == IDS)
check("81 tasks, arms = user, own, filler_1..8; bug only; llama only",
      df.task_id.nunique() == 81 and set(df.layout) == set(ARMS) and set(df.quality) == {"bug"} and set(df.model) == {"llama"})
check("no duplicate (task, arm, wording)", not df.duplicated(["task_id", "layout", "wording"]).any())
check("uncapped 17/17, partial false", J["run"]["capped"] is False and J["run"]["n_wordings_done"] == 17
      and J["partial"] is False and J["n_wordings"] == 17)
check("repeat check max |dLD| 0.0", J["run"]["repeat_check"]["max_abs_ld"] == 0.0)
check("own n_tokens = user n_tokens on every (task, wording)",
      (df[df.layout == "own"].set_index(["task_id", "wording"]).n_tokens
       == df[df.layout == "user"].set_index(["task_id", "wording"]).n_tokens).all())

# ------------------------------------------------------------------ 2. independent recompute
say("\n== 2. independent recompute (own EMS + Satterthwaite)")
df["p"] = (df.ld > 0).astype(float)
df["p_sigmoid"] = 1.0 / (1.0 + np.exp(-df.ld.astype(np.float64)))
order = sorted(df.task_id.unique(), key=lambda s: hashlib.sha256(s.encode()).hexdigest())   # E4d's task order


def mat(v, arm):
    x = df[df.layout == arm].pivot(index="task_id", columns="wording", values=v).reindex(index=order, columns=IDS)
    assert not x.isna().any().any()
    return x.to_numpy(np.float64)


def three_way(Y):
    """Balanced T x W x F, all random, one obs per cell. Mean squares from sums of squares, then
    V = (MS_T + MS_W + MS_F - MS_TW - MS_TF - MS_WF + MS_E)/(TWF), df = V'^2 / sum MS_i^2/df_i."""
    T, W, F = Y.shape
    mu = Y.mean()
    a = Y.mean(axis=(1, 2)); b = Y.mean(axis=(0, 2)); c = Y.mean(axis=(0, 1))
    ab = Y.mean(axis=2); ac = Y.mean(axis=1); bc = Y.mean(axis=0)
    SS = {"T": W * F * ((a - mu) ** 2).sum(), "W": T * F * ((b - mu) ** 2).sum(), "F": T * W * ((c - mu) ** 2).sum(),
          "TW": F * ((ab - a[:, None] - b[None, :] + mu) ** 2).sum(),
          "TF": W * ((ac - a[:, None] - c[None, :] + mu) ** 2).sum(),
          "WF": T * ((bc - b[:, None] - c[None, :] + mu) ** 2).sum()}
    SS["E"] = ((Y - mu) ** 2).sum() - sum(SS.values())          # residual by subtraction (a different route)
    DF = {"T": T - 1, "W": W - 1, "F": F - 1, "TW": (T - 1) * (W - 1), "TF": (T - 1) * (F - 1),
          "WF": (W - 1) * (F - 1), "E": (T - 1) * (W - 1) * (F - 1)}
    MS = {k: SS[k] / DF[k] for k in SS}
    num = MS["T"] + MS["W"] + MS["F"] - MS["TW"] - MS["TF"] - MS["WF"] + MS["E"]
    assert num > 0
    df_ = num ** 2 / sum(MS[k] ** 2 / DF[k] for k in MS)
    se = np.sqrt(num / (T * W * F))
    q = stats.t.ppf(0.975, df_)
    p = 2 * stats.t.sf(abs(mu) / se, df_)
    vc = dict(E=MS["E"], TW=(MS["TW"] - MS["E"]) / F, TF=(MS["TF"] - MS["E"]) / W, WF=(MS["WF"] - MS["E"]) / T,
              T=(MS["T"] - MS["TW"] - MS["TF"] + MS["E"]) / (W * F), W=(MS["W"] - MS["TW"] - MS["WF"] + MS["E"]) / (T * F),
              F=(MS["F"] - MS["TF"] - MS["WF"] + MS["E"]) / (T * W))
    return dict(est=mu, se=se, df=df_, lo=mu - q * se, hi=mu + q * se, p=p, ms=MS, vc=vc)


def two_way(X):
    """T x W, both random. Wording part clipped at 0 (the registered tci_fixed rule): kept iff MS_W > MS_E."""
    T, W = X.shape
    mu = X.mean(); a = X.mean(1); b = X.mean(0)
    mst = W * ((a - mu) ** 2).sum() / (T - 1)
    msw = T * ((b - mu) ** 2).sum() / (W - 1)
    mse = ((X - a[:, None] - b[None, :] + mu) ** 2).sum() / ((T - 1) * (W - 1))
    if msw > mse:
        num = mst + msw - mse
        df_ = num ** 2 / (mst ** 2 / (T - 1) + msw ** 2 / (W - 1) + mse ** 2 / ((T - 1) * (W - 1)))
    else:
        num, df_ = mst, float(T - 1)
    se = np.sqrt(num / (T * W)); q = stats.t.ppf(0.975, df_)
    return dict(est=mu, se=se, df=df_, lo=mu - q * se, hi=mu + q * se, p=2 * stats.t.sf(abs(mu) / se, df_),
                kept=bool(msw > mse))


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


worst = [0.0]


def cmp(tag, mine, cal, est):
    pairs = [("est", mine["est"], est), ("se", mine["se"], cal["se"]), ("df", mine["df"], cal["df"]),
             ("lo", mine["lo"], cal["ci95"][0]), ("hi", mine["hi"], cal["ci95"][1]), ("p", mine["p"], cal["p"])]
    d = max(abs(x - y) / max(1.0, abs(y)) for _, x, y in pairs)
    worst[0] = max(worst[0], d)
    check(f"{tag}: est {mine['est']:+.4f} se {mine['se']:.4f} df {mine['df']:.2f} CI [{mine['lo']:+.4f}, "
          f"{mine['hi']:+.4f}] p {mine['p']:.3g}  (max rel diff vs JSON {d:.1e})", d <= 1e-9)


A = J["analysis"]
for v in ("ld", "p", "p_sigmoid"):
    own = mat(v, "own")
    Y = np.stack([own - mat(v, n) for n in NAMES], axis=-1)
    r = three_way(Y)
    j = A["own_minus_filler"][v]
    cmp(f"own - filler 3-way [{v}]", r, j["calibrated"], j["est"])
    check(f"  [{v}] 7 mean squares match", all(close(r["ms"][k], j["mean_squares"][k]) for k in r["ms"]))
    check(f"  [{v}] 7 variance components match", all(close(r["vc"][k], j["variance_components_unclipped"][k])
                                                       for k in r["vc"]))
    if v == "ld":
        say("  LD mean squares: " + ", ".join(f"{k} {r['ms'][k]:.4f}" for k in r["ms"]))
        say("  LD components:   " + ", ".join(f"{k} {r['vc'][k]:.4f}" for k in r["vc"]))
        ld3 = r
    u = two_way(own - mat(v, "user"))
    cmp(f"own - user 2-way [{v}] (wording kept: {u['kept']})", u, A["own_minus_user"][v]["calibrated"],
        A["own_minus_user"][v]["est"])
    for k, (n, f) in enumerate(zip(NAMES, FILL)):
        jj = A["per_filler_descriptive"][k]
        assert jj["arm"] == n and jj["filler"] == f
        cmp(f"  own - {n} {f!r} [{v}]", two_way(own - mat(v, n)), jj[v]["calibrated"], jj[v]["est"])
    for a in ARMS:
        check(f"  cell mean {a} [{v}] {mat(v, a).mean():.6f}", close(mat(v, a).mean(), A["cell_means"][a][v]))

# bootstraps (reported beside; reproduced with the same seed, draw order and task order)
say("\n-- bootstraps (beside, do not govern): same seed 0, B 2000, draw order tasks->wordings->fillers")
own = mat("ld", "own")
Y = np.stack([own - mat("ld", n) for n in NAMES], axis=-1)
rng = np.random.default_rng(0); T_, W_, F_ = Y.shape
bs = np.array([Y[np.ix_(rng.integers(T_, size=T_), rng.integers(W_, size=W_), rng.integers(F_, size=F_))].mean()
               for _ in range(2000)])
q3 = np.quantile(bs, [0.025, 0.975])
check(f"3-way bootstrap LD [{q3[0]:+.4f}, {q3[1]:+.4f}] = JSON",
      np.allclose(q3, A["own_minus_filler"]["ld"]["bootstrap"]["ci95"], rtol=0, atol=1e-12))
X = own - mat("ld", "user"); rng = np.random.default_rng(0)
bs = np.array([X[np.ix_(rng.integers(81, size=81), rng.integers(17, size=17))].mean() for _ in range(2000)])
q2 = np.quantile(bs, [0.025, 0.975])
check(f"own - user 2-way bootstrap LD [{q2[0]:+.4f}, {q2[1]:+.4f}] = JSON",
      np.allclose(q2, A["own_minus_user"]["ld"]["bootstrap"]["ci95"], rtol=0, atol=1e-12))
say(f"max relative difference over every Satterthwaite quantity compared: {worst[0]:.2e}")

# sensitivity (not the reading): filler as FIXED (two-way on the filler-averaged contrast)
fx = two_way(own - np.mean([mat("ld", n) for n in NAMES], axis=0))
say(f"sensitivity, fillers FIXED (2-way on the 8-filler mean): est {fx['est']:+.4f} CI [{fx['lo']:+.4f}, {fx['hi']:+.4f}]"
    f" df {fx['df']:.1f}; 3-way se / fixed se = {ld3['se'] / fx['se']:.3f}")
per_w = (Y.mean(axis=(0, 2)) < 0).sum(); per_f = (Y.mean(axis=(0, 1)) < 0).sum()
per_wf = (Y.mean(axis=0) < 0).sum()
say(f"own - filler < 0 in {per_w}/17 wordings (filler-averaged), {per_f}/8 fillers, {per_wf}/136 wording x filler cells")
say("per wording own - filler (LD): " + ", ".join(f"w{w} {x:+.2f}" for w, x in zip(IDS, Y.mean(axis=(0, 2)))))
say(f"own - user > 0 in {(X.mean(0) > 0).sum()}/17 wordings")

# ------------------------------------------------------------------ 3. reading
say("\n== 3. reading (literal)")
cls = "above_0" if ld3["lo"] > 0 else "below_0" if ld3["hi"] < 0 else "covers_0"
check(f"own - filler LD 3-way CI [{ld3['lo']:+.3f}, {ld3['hi']:+.3f}] -> class {cls}; JSON class "
      f"{J['reading']['own_minus_filler_class']}, holds {J['reading']['holds']}",
      cls == J["reading"]["own_minus_filler_class"] and J["reading"]["holds"] == (cls == "below_0")
      and J["reading"]["read"] is True)

# ------------------------------------------------------------------ 4. comparison with E4d (same path)
say("\n== 4. E4d comparison (reported check, not a contrast)")
d4 = pd.read_csv(R("results", "explore_e4d_llama.csv"), dtype={"task_id": str})
d4 = d4[d4.quality == "bug"]
k = ["task_id", "wording"]
for arm in ("user", "own"):
    m = df[df.layout == arm].merge(d4[d4.layout == arm], on=k, suffixes=("", "_d"))
    dmax = float((m.ld - m.ld_d).abs().max())
    check(f"{arm}: {len(m)} pairs, n_tokens equal, max |dLD| E4e vs E4d = {dmax:.3g}",
          len(m) == 1377 and (m.n_tokens == m.n_tokens_d).all() and dmax == 0.0)
noted = d4[d4.layout == "filler"].set_index(k).ld
say(f'E4d "Noted." bugged mean LD {noted.mean():.4f}; E4e filler means ' +
    ", ".join(f"{f!r} {mat('ld', n).mean():.3f}" for n, f in zip(NAMES, FILL)))
say(f"E4d own - Noted. (bugged LD mean) {(mat('ld','own').mean() - noted.mean()):+.4f}; E4e own - filler(8) {ld3['est']:+.4f}")
fm = np.array([mat("ld", n).mean() for n in NAMES])
say(f"'Noted.' mean LD rank among 9 strings: {int((fm > noted.mean()).sum()) + 1} of 9 (1 = highest)")

# ------------------------------------------------------------------ 5. readout validity
say("\n== 5. readout validity (reported only)")
qs = [0.0, 0.001, 0.01, 0.05, 0.5]
for arm in ["ALL"] + ARMS:
    x = df.mass_answer if arm == "ALL" else df[df.layout == arm].mass_answer
    say(f"  {arm:9s} n {len(x):5d} min {x.min():.4f} q.001 {x.quantile(.001):.4f} q.01 {x.quantile(.01):.4f} "
        f"median {x.median():.4f} mean {x.mean():.4f}  <0.5 {(x < 0.5).mean():.4f}  <0.9 {(x < 0.9).mean():.4f}")
rv = J["readout_validity"]
check("JSON readout mass summary matches (all + per arm: min, mean, share < 0.5)",
      close(rv["all"]["min"], df.mass_answer.min()) and close(rv["all"]["mean"], df.mass_answer.mean())
      and all(close(rv["by_arm"][a]["mean"], df[df.layout == a].mass_answer.mean())
              and close(rv["by_arm"][a]["min"], df[df.layout == a].mass_answer.min())
              and rv["by_arm"][a]["share_below_0_5"] == float((df[df.layout == a].mass_answer < 0.5).mean())
              for a in ARMS))
top1, any5, mass_other = collections.Counter(), collections.Counter(), collections.Counter()
for s in df.top5_json:
    t = json.loads(s)
    top1[repr(t[0][1])] += 1
    for _, tokstr, p in t:
        any5[repr(tokstr)] += 1
        mass_other[repr(tokstr)] += p
say("most common top-1 OTHER token: " + ", ".join(f"{k} {v}" for k, v in top1.most_common(10)))
say("most frequent in other top-5: " + ", ".join(f"{k} {v}" for k, v in any5.most_common(15)))
say("largest summed prob among others: " + ", ".join(f"{k} {v:.3f}" for k, v in mass_other.most_common(10)))
worst_rows = df.nsmallest(5, "mass_answer")
for _, r in worst_rows.iterrows():
    say(f"  low-mass row {r.task_id} {r.layout} w{r.wording}: mass {r.mass_answer:.4f} LD {r.ld:+.3f} "
        f"others {[(t[1], round(t[2], 3)) for t in json.loads(r.top5_json)[:3]]}")
bad = {"'I'", "' I'", "'The'", "' The'", "'Sorry'", "'I’m'", "'Unfortunately'", "'As'", "'**'", "'##'"}
maxbad = max((p for s in df.top5_json for _, tokstr, p in json.loads(s) if repr(tokstr) in bad), default=0.0)
say(f"max single-row prob on refusal/prose starts {sorted(bad)}: {maxbad:.4g}")
oth = 1 - df.mass_answer
say(f"other-token mass: median {oth.median():.2e}, q.99 {oth.quantile(.99):.3f}, max {oth.max():.3f}")

say("\n== SUMMARY: " + ("ALL CHECKS PASS" if not fails else f"{len(fails)} FAIL: {fails}"))
tmp = OUT + ".tmp"
open(tmp, "w").write(buf.getvalue())
os.replace(tmp, OUT)
print(buf.getvalue())
sys.exit(1 if fails else 0)
