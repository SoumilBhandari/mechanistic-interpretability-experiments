"""QR G4 recompute for EXPLORE E7d (CPU only, no model). Independent of src/explore_e7d.py's summarize():
reads results/explore_e7d_qwen.csv, recomputes every reported number and compares with the JSON (tol 1e-9).
Run:  nice -n 15 .venv/bin/python -B scripts/qr_g4_explore_e7d.py   -> results/qr_g4_explore_e7d.txt (atomic write)."""
import hashlib, io, json, os, re, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
OUT = os.path.join(R, "qr_g4_explore_e7d.txt")
buf = io.StringIO()


def p(*a):
    print(*a, file=buf)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


TOL = 1e-9
worst = [0.0, 0]
mism = []


def chk(a, b, label):
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b), label
        for x, y in zip(a, b):
            chk(x, y, label)
        return
    d = abs(float(a) - float(b))
    worst[0] = max(worst[0], d)
    worst[1] += 1
    if d > TOL:
        mism.append((label, a, b))


# ------------------------------------------------------------------ 1. pins, shas, rows
spec = json.load(open(os.path.join(ROOT, "queue/done/explore_e7d_qwen.json")))
met = json.load(open(os.path.join(ROOT, "queue/done/explore_e7d_qwen.metrics.json")))
J = json.load(open(os.path.join(R, "explore_e7d_qwen.json")))
p("== 1. pins and outputs")
pins = re.findall(r'echo \\?"([0-9a-f]{64})  ([^"\\]+)\\?"', spec["cmd"])
bad = [(f, s[:8], sha(os.path.join(ROOT, f))[:8]) for s, f in pins if sha(os.path.join(ROOT, f)) != s]
p("spec pins", len(pins), "mismatching on disk now:", bad or "none")
p("spec exit", spec["exit"], "seconds", spec["seconds"], "started", spec["started"], "finished", spec["finished"],
  "commit", spec["commit"][:8])
for f, v in met["outputs"].items():
    now = sha(os.path.join(ROOT, f))
    p("output", f, "metrics sha", v["sha256"][:8], "on disk", now[:8], "equal", now == v["sha256"])
m = J["meta"]
for f, s in m["files_sha256"].items():
    p("meta file sha", f, s[:8], "equal to pin", any(fp.endswith(f) and sp == s for sp, fp in pins))
p("meta: model", m["model"], "rev", m["revision"][:8], "capped", m["capped"], "tasks done/planned",
  m["n_test_tasks_done"], m["n_test_tasks_planned"], "n_rand", m["n_rand"], "patch_batch", m["patch_batch"],
  "wordings", m["wordings"], "pairs", m["pairs"], "rung", m["rung"])
log = open(os.path.join(R, "explore_e7d_qwen.log")).read()
p("log: all pins OK", log.count(": OK") == len(pins), "| final line:", log.strip().splitlines()[-1])
p("log has no LD/fraction numbers other than restart gap:",
  all(("restart gap" in l) or (": OK" in l) or l.startswith(("Loading", "wrote")) or not l.strip()
      for l in log.strip().splitlines()))

df = pd.read_csv(os.path.join(R, "explore_e7d_qwen.csv"), dtype={"task_id": str, "donor_task_id": str})
p("rows", len(df), "cols", list(df.columns))
p("NaN any", bool(df.drop(columns=["donor_task_id"]).isna().any().any()), "| donor NaN", int(df.donor_task_id.isna().sum()))
num = df.select_dtypes("number")
p("all finite", bool(np.isfinite(num.values).all()))
p("max |ld - (approve - reject)|", float((df.ld - (df.approve - df.reject)).abs().max()))
p("duplicates on (task,wording,layer,site,kind,k,batch)",
  int(df.duplicated(["task_id", "wording", "layer", "site", "kind", "k", "batch"]).sum()))
cnt = df.groupby(["layer", "batch", "site", "kind"]).size()
p("counts per (layer,batch,site,kind):")
for k, v in cnt.items():
    p("  ", k, v)
p("tasks per layer", df.groupby("layer").task_id.nunique().to_dict(), "wordings", sorted(df.wording.unique()))
exp = 81 * 3 * 2 * (12 + 8) + 8 * 3 * 5
p("expected rows 81*3*2*(12+8) + 8*3*5 =", exp, "equal", exp == len(df))
p("full columns constant per (task, wording):",
  int((df.groupby(["task_id", "wording"])[["ld_user_full", "ld_system_full", "ld_own_full"]].nunique() > 1).sum().sum()) == 0)

# ------------------------------------------------------------------ 2. gates
p("\n== 2. gates")
col = dict(user="ld_user_full", system="ld_system_full", own="ld_own_full")
base = df[df.kind == "base"]
gmax = 0.0
for b in ("A", "B", "E"):
    for s in ("user", "system", "own"):
        x = base[(base.batch == b) & (base.site == s)]
        if len(x):
            g = float((x.ld - x[col[s]]).abs().max())
            gmax = max(gmax, g)
            p(f"restart batch {b} {s}: rows {len(x)} max |ld - full| {g:.3g}")
p("restart gate (hard 1e-3, every base row of A, B, E):", "PASS" if gmax <= 1e-3 else "FAIL", f"max {gmax:.3g}")
emb = df[df.layer == -1]
for s, c in (("embed_role", "ld_own_full"), ("embed_role_system", "ld_system_full")):
    x = emb[emb.site == s]
    g = float((x.ld - x[c]).abs().max())
    p(f"embedding gate {s} vs {c}: rows {len(x)} tasks {x.task_id.nunique()} max {g:.3g}",
      "PASS" if g <= 0.05 else "FAIL", "| JSON", J["embedding_gate_rows"][s]["max_abs"])
    chk(g, J["embedding_gate_rows"][s]["max_abs"], "emb " + s)
p("embedding-gate task ids = first 8 of processing order:",
  sorted(emb.task_id.unique()) == sorted(m["donor"]["processing_order"][:8]))
key = ["task_id", "wording", "layer"]
for s in ("user", "system"):
    a = base[(base.batch == "A") & (base.site == s)].set_index(key).ld
    bb = base[(base.batch == "B") & (base.site == s)].set_index(key).ld
    p(f"REPORTED max |base A - base B| {s}: {float((a - bb.loc[a.index]).abs().max()):.3g} over {len(a)} rows")

# ------------------------------------------------------------------ donor map and coverage
p("\n== donor map")
dm = m["donor"]["map"]
p("derangement (no fixed point):", all(k != v for k, v in dm.items()), "| bijection:", sorted(dm.values()) == sorted(dm))
cyc, seen = [], set()
for t in dm:
    if t in seen:
        continue
    c, u = 0, t
    while u not in seen:
        seen.add(u); u = dm[u]; c += 1
    cyc.append(c)
p("cycle lengths:", {L: cyc.count(L) for L in sorted(set(cyc))})
pr = df[df.kind.isin(["shuf", "shufdiff"])]
p("CSV donor_task_id equals meta map on every shuf/shufdiff row:", bool((pr.donor_task_id == pr.task_id.map(dm)).all()))

# ------------------------------------------------------------------ 3. recompute
p("\n== 3. recompute (independent) vs JSON, tol 1e-9")


def Wb(n):
    return np.random.default_rng(0).multinomial(n, np.full(n, 1.0 / n), size=2000)


def pc(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def lab(ci):
    return "CI above 0" if ci[0] > 0 else ("CI below 0" if ci[1] < 0 else "CI covers 0")


df["sig"] = sig(df.ld)
VAL = ["approve", "reject", "ld", "sig"]
res = {}
for site, layer in (("role", 10), ("code", 19)):
    d = df[df.layer == layer]
    tasks = sorted(d.task_id.unique())
    n = len(tasks)
    W = Wb(n)

    def T(batch, s, kind, k=None):
        x = d[(d.batch == batch) & (d.site == s) & (d.kind == kind)]
        if k is not None:
            x = x[x.k == k]
        # per task: mean over wordings (and over random draws: equal counts, so one mean = mean of draw means)
        return x.groupby("task_id")[VAL].mean().loc[tasks]

    A = dict(user=T("A", "user", "base"), system=T("A", "system", "base"), own=T("A", "own", "base"),
             user_b=T("B", "user", "base"), system_b=T("B", "system", "base"),
             fwd_real=T("A", f"sys_fwd_{site}", "real"), fwd_rand=T("A", f"sys_fwd_{site}", "rand"),
             rev_sys_real=T("B", f"sys_rev_{site}", "real"), rev_sys_rand=T("B", f"sys_rev_{site}", "rand"),
             rev_real=T("A", f"rev_{site}", "real"), rev_shuf=T("A", f"rev_{site}", "shuf"),
             rev_add=T("A", f"rev_{site}", "shufdiff"))
    ks = sorted(d[(d.site == f"sys_fwd_{site}") & (d.kind == "rand")].k.unique())
    p(f"\n--- {site}@{layer}: tasks {n}, random draws {ks}")
    J_c = [c for c in J["cells"] if c["site"] == site][0]
    jarm = dict(user="user", system="system", own="own", user_b="user_batch_b", system_b="system_batch_b",
                fwd_real="sys_fwd_real", fwd_rand="sys_fwd_rand", rev_sys_real="sys_rev_real",
                rev_sys_rand="sys_rev_rand", rev_real="rev_real", rev_shuf="rev_shuf", rev_add="rev_diffadd")
    for a, ja in jarm.items():
        for v in ("approve", "reject", "ld"):
            chk(A[a][v].mean(), J_c["arms"][ja][v], f"{site} arm {a} {v}")
        mc = W @ A[a].sig.values / n
        chk(A[a].sig.mean(), J_c["arms"][ja]["mean_sigmoid_ld"]["mean"], f"{site} sig {a}")
        chk(pc(mc), J_c["arms"][ja]["mean_sigmoid_ld"]["ci95"], f"{site} sig ci {a}")

    def pmean(x):
        return float(np.mean(x)), pc(W @ np.asarray(x) / n)

    for name, x, y in (("system_minus_user", "system", "user"), ("own_minus_user", "own", "user"),
                       ("system_minus_own", "system", "own"), ("system_minus_user_batch_b", "system_b", "user_b")):
        for v, jv in (("approve", "approve"), ("reject", "reject"), ("ld", "ld"), ("sig", "p")):
            mu, ci = pmean(A[x][v].values - A[y][v].values)
            chk(mu, J_c["base_contrasts"][name][jv]["mean"], f"{site} {name} {v}")
            chk(ci, J_c["base_contrasts"][name][jv]["ci95"], f"{site} {name} {v} ci")
        mu, ci = pmean(A[x].ld.values - A[y].ld.values)
        mup, cip = pmean(A[x].sig.values - A[y].sig.values)
        p(f"{name}: LD {mu:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | P {mup:+.4f} [{cip[0]:+.4f}, {cip[1]:+.4f}]"
          f" | tasks > 0: {int((A[x].ld.values - A[y].ld.values > 0).sum())}/{n}")

    def frac(numer, gap, Wm):
        return float(numer.sum() / gap.sum()), pc((Wm @ numer) / (Wm @ gap))

    out = {}
    for key_, rec, hi, lo, sgn, real, ctrl, cname in (
            ("sys_fwd", "user", "system", "user", 1.0, "fwd_real", "fwd_rand", "rand"),
            ("sys_rev", "system_b", "system_b", "user_b", -1.0, "rev_sys_real", "rev_sys_rand", "rand"),
            ("rev", "own", "own", "user", -1.0, "rev_real", "rev_shuf", "shuf")):
        jc = J_c[key_]
        gap = A[hi].ld.values - A[lo].ld.values
        gm, gci = pmean(gap)
        chk(gm, jc["gap_ld_mean"], f"{site} {key_} gap"); chk(gci, jc["gap_ld_ci95"], f"{site} {key_} gap ci")
        assert (gci[0] > 0) == jc["gap_ci_above_0"]
        nr = sgn * (A[real].ld.values - A[rec].ld.values)
        nc = sgn * (A[ctrl].ld.values - A[rec].ld.values)
        fr, frc = frac(nr, gap, W); fc, fcc = frac(nc, gap, W); dd, dci = frac(nr - nc, gap, W)
        chk(fr, jc["real"]["fraction"], f"{site} {key_} real"); chk(frc, jc["real"]["ci95"], f"{site} {key_} real ci")
        chk(fc, jc[cname]["fraction"], f"{site} {key_} ctrl"); chk(fcc, jc[cname]["ci95"], f"{site} {key_} ctrl ci")
        rm = jc[f"real_minus_{cname}"]
        chk(dd, rm["d"], f"{site} {key_} r-c"); chk(dci, rm["ci95"], f"{site} {key_} r-c ci")
        chk(dci[1] - dci[0], rm["ci_width"], f"{site} {key_} width")
        assert lab(dci) == rm["label"], (site, key_)
        for arm, jk in ((real, "real"), (ctrl, cname)):
            for v in ("approve", "reject", "ld"):
                mu, ci = pmean(A[arm][v].values - A[rec][v].values)
                chk(mu, jc[jk]["delta"][v]["mean"], f"{site} {key_} {jk} d{v}")
                chk(ci, jc[jk]["delta"][v]["ci95"], f"{site} {key_} {jk} d{v} ci")
            mu, ci = pmean(A[arm].sig.values - A[rec].sig.values)
            chk(mu, jc[jk]["p_minus_recipient"]["mean"], f"{site} {key_} {jk} P")
            chk(ci, jc[jk]["p_minus_recipient"]["ci95"], f"{site} {key_} {jk} P ci")
        pmu, pci = pmean(A[real].sig.values - A[ctrl].sig.values)
        chk(pmu, rm["p_real_minus_control"]["mean"], f"{site} {key_} P r-c")
        chk(pci, rm["p_real_minus_control"]["ci95"], f"{site} {key_} P r-c ci")
        if cname == "rand":
            raw = d[(d.site == f"{key_}_{site}") & (d.kind == "rand")]
            pdj = []
            for k in ks:
                x = raw[raw.k == k].groupby("task_id").ld.mean().loc[tasks].values
                pdj.append(float((sgn * (x - A[rec].ld.values)).sum() / gap.sum()))
            chk(pdj, jc["rand"]["per_draw"], f"{site} {key_} per_draw")
        dl = {v: pmean(A[real][v].values - A[rec][v].values)[0] for v in ("ld", "approve", "reject")}
        p(f"{key_} ({jc['metric']}): gap LD {gm:+.4f} [{gci[0]:+.4f}, {gci[1]:+.4f}] above0 {gci[0] > 0}")
        p(f"   real {fr:.4f} [{frc[0]:.4f}, {frc[1]:.4f}] | {cname} {fc:.4f} [{fcc[0]:.4f}, {fcc[1]:.4f}]"
          f" | real-{cname} {dd:+.4f} [{dci[0]:+.4f}, {dci[1]:+.4f}] w {dci[1] - dci[0]:.4f} -> {lab(dci)}")
        p(f"   real dLD {dl['ld']:+.4f} dAPPROVE {dl['approve']:+.4f} dREJECT {dl['reject']:+.4f}"
          f" | P real-rec {pmean(A[real].sig.values - A[rec].sig.values)[0]:+.4f}"
          f" | P real-{cname} {pmu:+.4f} [{pci[0]:+.4f}, {pci[1]:+.4f}]")
        dc = {v: pmean(A[ctrl][v].values - A[rec][v].values)[0] for v in ("ld", "approve", "reject")}
        p(f"   {cname} dLD {dc['ld']:+.4f} dAPPROVE {dc['approve']:+.4f} dREJECT {dc['reject']:+.4f}")
        if cname == "rand":
            p(f"   per-draw {np.round(pdj, 4).tolist()}")
        out[key_] = dict(lo=dci[0])
    # coverage and full-coverage subset
    s = d[(d.site == f"rev_{site}") & (d.kind == "shuf")].groupby("task_id")[["n_site", "n_patched"]].agg(["min", "max"])
    assert (s.xs("min", level=1, axis=1) == s.xs("max", level=1, axis=1)).all().all()
    s = s.xs("min", level=1, axis=1).loc[tasks]
    full = (s.n_patched == s.n_site).values
    cov = J_c["rev"]["coverage"]
    p(f"coverage: full {int(full.sum())}/{n} positions {int(s.n_site.sum())} unpatched {int((s.n_site - s.n_patched).sum())}"
      f" max unpatched/task {int((s.n_site - s.n_patched).max())} | JSON {cov}")
    assert (int(full.sum()), int(s.n_site.sum()), int((s.n_site - s.n_patched).sum())) == \
        (cov["n_tasks_full"], cov["positions"], cov["positions_unpatched"])
    sd = d[(d.site == f"rev_{site}") & (d.kind == "shufdiff")].groupby("task_id")[["n_site", "n_patched"]].first().loc[tasks]
    p("   shufdiff rows have the same n_site / n_patched as shuf:", bool((sd.values == s.values).all()))
    gap = A["own"].ld.values - A["user"].ld.values
    Wf = Wb(int(full.sum()))
    # literal shuffled on fully covered tasks
    dsh = A["rev_shuf"].ld.values - A["rev_real"].ld.values
    fd, fdc = frac(dsh[full], gap[full], Wf)
    jf = J_c["rev"]["real_minus_shuf_full_coverage"]
    chk(fd, jf["d"], f"{site} shuf full"); chk(fdc, jf["ci95"], f"{site} shuf full ci"); assert lab(fdc) == jf["label"]
    fs, fsc = frac(A["own"].ld.values[full] - A["rev_shuf"].ld.values[full], gap[full], Wf)
    frr, frrc = frac(A["own"].ld.values[full] - A["rev_real"].ld.values[full], gap[full], Wf)
    p(f"literal shuffled, full-coverage tasks ({int(full.sum())}): real {frr:.4f} [{frrc[0]:.4f}, {frrc[1]:.4f}]"
      f" shuf {fs:.4f} [{fsc[0]:.4f}, {fsc[1]:.4f}] real-shuf {fd:+.4f} [{fdc[0]:+.4f}, {fdc[1]:+.4f}]"
      f" w {fdc[1] - fdc[0]:.4f} -> {lab(fdc)}")
    # beside-arm (REPORTED only)
    jb = J_c["rev"]["beside_diff_add"]
    rem = A["own"].ld.values - A["rev_add"].ld.values
    dda = A["rev_add"].ld.values - A["rev_real"].ld.values
    fa, fac = frac(rem, gap, W); da, dac = frac(dda, gap, W)
    chk(fa, jb["fraction"], f"{site} add"); chk(fac, jb["ci95"], f"{site} add ci")
    chk(da, jb["real_minus_diff_add"]["d"], f"{site} r-add"); chk(dac, jb["real_minus_diff_add"]["ci95"], f"{site} r-add ci")
    assert lab(dac) == jb["real_minus_diff_add"]["label"]
    for v in ("approve", "reject", "ld"):
        mu, ci = pmean(A["rev_add"][v].values - A["own"][v].values)
        chk(mu, jb["delta"][v]["mean"], f"{site} add d{v}"); chk(ci, jb["delta"][v]["ci95"], f"{site} add d{v} ci")
    mu, ci = pmean(A["rev_add"].sig.values - A["own"].sig.values)
    chk(mu, jb["p_minus_recipient"]["mean"], f"{site} add P"); chk(ci, jb["p_minus_recipient"]["ci95"], f"{site} add P ci")
    pr_, prc = pmean(A["rev_real"].sig.values - A["rev_add"].sig.values)
    chk(pr_, jb["real_minus_diff_add"]["p_real_minus_control"]["mean"], f"{site} add P r-c")
    chk(prc, jb["real_minus_diff_add"]["p_real_minus_control"]["ci95"], f"{site} add P r-c ci")
    faf, fafc = frac(rem[full], gap[full], Wf); daf, dafc = frac(dda[full], gap[full], Wf)
    jbf = jb["full_coverage"]
    chk(faf, jbf["fraction"], f"{site} addf"); chk(fafc, jbf["ci95"], f"{site} addf ci")
    chk(daf, jbf["real_minus_diff_add"]["d"], f"{site} r-addf"); chk(dafc, jbf["real_minus_diff_add"]["ci95"], f"{site} r-addf ci")
    p(f"BESIDE-ARM (reported only), all {n}: removed {fa:.4f} [{fac[0]:.4f}, {fac[1]:.4f}] real-add {da:+.4f}"
      f" [{dac[0]:+.4f}, {dac[1]:+.4f}] w {dac[1] - dac[0]:.4f} -> {lab(dac)} | P real-add {pr_:+.4f} [{prc[0]:+.4f}, {prc[1]:+.4f}]")
    p(f"   full-coverage {int(full.sum())}: removed {faf:.4f} [{fafc[0]:.4f}, {fafc[1]:.4f}] real-add {daf:+.4f}"
      f" [{dafc[0]:+.4f}, {dafc[1]:+.4f}] w {dafc[1] - dafc[0]:.4f} -> {lab(dafc)}")
    # task-level spread of the literal shuffle (descriptive)
    tshuf = A["own"].ld.values - A["rev_shuf"].ld.values
    treal = A["own"].ld.values - A["rev_real"].ld.values
    p(f"   per-task own - shuf LD: median {np.median(tshuf):+.3f} sd {tshuf.std():.3f} | own - real: median"
      f" {np.median(treal):+.3f} sd {treal.std():.3f} | tasks own-user gap <= 0: {int((gap <= 0).sum())}/{n}")
    res[site] = dict(fwd=out["sys_fwd"]["lo"] > 0, rev=out["sys_rev"]["lo"] > 0, shuf=lab(J_c["rev"]["real_minus_shuf"]["ci95"]))

p(f"\nRECOMPUTE: {worst[1]} numbers compared, worst |diff| {worst[0]:.3g}, mismatches > 1e-9: {len(mism)}")
for x in mism[:20]:
    p("  MISMATCH", x)

# ------------------------------------------------------------------ 4. reading
p("\n== 4. card reading (literal)")
e7 = json.load(open(os.path.join(R, "explore_e7_patch_qwen.json")))
e7c = json.load(open(os.path.join(R, "explore_e7c_qwen.json")))
p("E7 / E7c JSON shas equal pins:", sha(os.path.join(R, "explore_e7_patch_qwen.json")) == J["beside"]["e7_own_forward"]["sha256"],
  sha(os.path.join(R, "explore_e7c_qwen.json")) == J["beside"]["e7c_own_reverse"]["sha256"])
own_sites = []
for site, layer in (("role", 10), ("code", 19)):
    a = [c for c in e7["cells"] if c["site"] == site and c["layer"] == layer][0]
    b = [c for c in e7c["cells"] if c["site"] == site and c["layer"] == layer][0]
    ja = [c for c in J["beside"]["e7_own_forward"]["cells"] if c["site"] == site][0]
    jb = [c for c in J["beside"]["e7c_own_reverse"]["cells"] if c["site"] == site][0]
    p(f"{site}: E7d's copied beside cells equal the pinned E7 / E7c cells: {a == ja} / {b == jb}")
    f_lo, r_lo = a["real_minus_control"]["rand"]["ci95"][0], b["real_minus_rand"]["ci95"][0]
    p(f"   own - user: E7 forward real-rand {a['real_minus_control']['rand']['d']:.4f} ci low {f_lo:.4f};"
      f" E7c reverse real-rand {b['real_minus_rand']['d']:.4f} ci low {r_lo:.4f}")
    if f_lo > 0 and r_lo > 0:
        own_sites.append(site)
sys_sites = [s for s in own_sites if res[s]["fwd"] and res[s]["rev"]]
p("own - user sites:", own_sites, "| system lift (fwd AND rev real-rand CI above 0):",
  {s: (res[s]["fwd"], res[s]["rev"]) for s in res})
share = bool(own_sites) and sys_sites == own_sites
p("shares the carrier (system lift at every own - user site):", share, "| JSON", J["reading"]["card"])
assert share == J["reading"]["card"]["shares_own_turn_carrier"] and sys_sites == J["reading"]["card"]["system_sites"]
for s in res:
    p(f"{s}: literal shuffled real - shuf: {res[s]['shuf']} -> "
      f"{ {'CI above 0': 'task-specific', 'CI covers 0': 'task-general'}.get(res[s]['shuf'], '?') }"
      f" | JSON {J['reading']['per_site'][s]['own_reverse_vs_shuffled']}")
p("\nCaveat: W = 3 interval; coverage under review (results/qr_coverage_w3). Here CIs resample tasks only (wordings"
  " averaged within task), as in E7b/E7c.")

# ------------------------------------------------------------------ 5. widening sensitivity (coverage caveat)
p("\n== 5. widening sensitivity: factor k* by which a CI above 0 must widen about its estimate to reach 0")
cov_txt = os.path.join(R, "qr_coverage_w3.txt")
if os.path.exists(cov_txt):
    ks95 = [float(re.search(r"k95 ([0-9.]+)", l).group(1)) for l in open(cov_txt)
            if re.match(r"\s+E7[bc]?\|", l) and "placebo" not in l]
    p(f"qr_coverage_w3.txt (sha {sha(cov_txt)[:8]}): E7/E7b/E7c task-only ratio rows (placebo excluded) k95 range"
      f" {min(ks95):.2f}-{max(ks95):.2f} over {len(ks95)} rows (E7d not covered there)")
rows = []
for c in J["cells"]:
    s = c["site"]
    for nm, r_ in (("sys_fwd real-rand", c["sys_fwd"]["real_minus_rand"]), ("sys_rev real-rand", c["sys_rev"]["real_minus_rand"]),
                   ("rev real-shuf", c["rev"]["real_minus_shuf"]), ("rev real-shuf full", c["rev"]["real_minus_shuf_full_coverage"]),
                   ("beside real-add", c["rev"]["beside_diff_add"]["real_minus_diff_add"]),
                   ("beside real-add full", c["rev"]["beside_diff_add"]["full_coverage"]["real_minus_diff_add"]),
                   ("gap system-user", dict(d=c["sys_fwd"]["gap_ld_mean"], ci95=c["sys_fwd"]["gap_ld_ci95"]))):
        dd, (lo, hi) = r_["d"], r_["ci95"]
        k = dd / (dd - lo) if lo > 0 else (dd / (dd - hi) if hi < 0 else float("nan"))
        p(f"  {s:4s} {nm:22s} {dd:+.4f} [{lo:+.4f}, {hi:+.4f}]  k* = {k:.2f}" + ("" if lo > 0 or hi < 0 else "  (covers 0)"))
for s, k in (("role", 10), ("code", 19)):
    a = [c for c in e7["cells"] if c["site"] == s and c["layer"] == k][0]["real_minus_control"]["rand"]
    b = [c for c in e7c["cells"] if c["site"] == s and c["layer"] == k][0]["real_minus_rand"]
    for nm, r_ in (("E7 own fwd real-rand", a), ("E7c own rev real-rand", b)):
        dd, lo = r_["d"], r_["ci95"][0]
        p(f"  {s:4s} {nm:22s} {dd:+.4f} low {lo:+.4f}  k* = {dd / (dd - lo):.2f}")

text = buf.getvalue()
tmp = OUT + ".tmp"
with open(tmp, "w") as f:
    f.write(text)
os.replace(tmp, OUT)
sys.stdout.write(text)

# ------------------------------------------------------------------ 6. second bootstrap seed (reported robustness)
buf = io.StringIO()
p("\n== 6. second bootstrap seed (7), reported only: real - control labels")
for site, layer in (("role", 10), ("code", 19)):
    d = df[df.layer == layer]
    tasks = sorted(d.task_id.unique())
    W7 = np.random.default_rng(7).multinomial(len(tasks), np.full(len(tasks), 1.0 / len(tasks)), size=2000)
    t = lambda b, s, kd: d[(d.batch == b) & (d.site == s) & (d.kind == kd)].groupby("task_id").ld.mean().loc[tasks].values
    U, S, O = t("A", "user", "base"), t("A", "system", "base"), t("A", "own", "base")
    Ub, Sb = t("B", "user", "base"), t("B", "system", "base")
    for nm, gap, nmr in (("sys_fwd real-rand", S - U, t("A", f"sys_fwd_{site}", "real") - t("A", f"sys_fwd_{site}", "rand")),
                         ("sys_rev real-rand", Sb - Ub, t("B", f"sys_rev_{site}", "rand") - t("B", f"sys_rev_{site}", "real")),
                         ("rev real-shuf", O - U, t("A", f"rev_{site}", "shuf") - t("A", f"rev_{site}", "real")),
                         ("beside real-add", O - U, t("A", f"rev_{site}", "shufdiff") - t("A", f"rev_{site}", "real"))):
        ci = pc((W7 @ nmr) / (W7 @ gap))
        p(f"  {site} {nm:18s} {nmr.sum() / gap.sum():+.4f} seed7 [{ci[0]:+.4f}, {ci[1]:+.4f}] -> {lab(ci)}")
text = buf.getvalue()
with open(OUT) as f:
    prev = f.read()
with open(tmp, "w") as f:
    f.write(prev + text)
os.replace(tmp, OUT)
sys.stdout.write(text)
