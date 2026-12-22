"""Simulation for the Paper C executable prereg (QUALITY.md G1). CPU, numpy; no model, no tokenizer, no result file.

Runs src/paper_c_analyze.py end to end on simulated scores: null and alternative worlds for both arms (including the
opposite-sign two-task case), and for every gating control one PASSING and one FAILING run. Control (c) is descriptive
(ruling 19, a G1 change): its kink and mild-curvature worlds are printed as rows, not checked. Only this file uses an RNG.

  .venv/bin/python scripts/test_paper_c_synth.py            (about 10 min)   [--reps 200 --size-reps 2000]
"""
import argparse, json, os, subprocess, sys, tempfile, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import paper_c_analyze as A

TS, W = dict(code=87, qa=150), 48           # planning yield (design §3) and the registered wording count
BF = dict(s=1.5, sig=0.31, sw=0.054, tau=0.3)      # bf16-like: phase-0 wording and residual SDs; task SD assumed
NF = dict(s=1.5, sig=2.5, sw=1.0, tau=1.5)         # NF4-like: critic's rough 4B values; task SD assumed
CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}", flush=True)


def task(r, T, D=1.0, s=1.5, sig=0.31, sw=0.054, tau=0.3, delta=0.0, dF=0.0, kink=False, sep=5.0, mech=True, W=W):
    """One judging task. Conditions N, L, F. LD_R = item level + condition shift + wording effect (80% shared by
    the conditions) + noise; the arm
    adds an item-specific offset and slope (the margin law), a wording-by-condition effect (SD sw of the L-N
    contrast), a task-level condition effect delta + N(0, tau), and prompt noise sig. -> dict of arrays."""
    mu = r.normal(0, 2.5, T)
    x = mu[:, None, None] + np.array([0, D, 0])[None, :, None] + r.normal(0, s * np.sqrt(0.4), W)[None, None] \
        + r.normal(0, s * np.sqrt(0.1), (3, W))[None] + r.normal(0, s * np.sqrt(0.5), (T, 3, W))
    a, b = (r.normal(0, 0.3, T), r.uniform(-0.1, 0.15, T)) if mech else (np.zeros(T), np.zeros(T))
    d = a[:, None, None] + b[:, None, None] * x + r.normal(0, sig, (T, 3, W)) + r.normal(0, sw / np.sqrt(2), (3, W))[None]
    if kink:
        d += np.where(x < 0, A.KINK_SLOPE * x, x) - x
    d[:, 1] += (delta + r.normal(0, tau, T))[:, None]
    d[:, 2] += dF
    y = x + d
    good = mu[:, None] + sep + r.normal(0, s, (T, 6))
    return dict(x=x[:, :2], y=y[:, :2], xF=x[:, [0, 2]], yF=y[:, [0, 2]], xN_bad=x[:, 0, :6], xN_good=good)


def model(r, delta=0.0, tasks=TS, **k):
    dl = delta if isinstance(delta, dict) else {t: delta for t in tasks}
    return {t: task(r, T, delta=dl[t], **k) for t, T in tasks.items()}


def read(m, arm="bf16", d_r=1.0, verdict=0.99, manifest=True, controls_ok=True, rerun=None):
    """The full registered read of one arm of one simulated model. D_R is the frozen design-block number."""
    g = A.gates({k: dict(x=v["x"], xN_bad=v["xN_bad"], xN_good=v["xN_good"]) for k, v in m.items()},
                dict(manifest_ok=manifest, verdict_start={k: verdict for k in m}))
    out = A.label_model({arm: {k: (v["x"], v["y"]) for k, v in m.items()}},
                        {arm: {k: (v["xF"], v["yF"]) for k, v in m.items()}}, rerun, g, A.sesoi(d_r), controls_ok)
    return out[arm]


def rates(n, seed, per_task=False, d_r=1.0, **k):
    r = np.random.default_rng(seed)
    labs = [read(model(r, **{a: b for a, b in k.items() if a not in ("verdict",)}), d_r=d_r,
                 **{a: b for a, b in k.items() if a == "verdict"}) for _ in range(n)]
    f = lambda xs: {l: round(float(np.mean([x == l for x in xs])), 3) for l in A.LABELS if any(x == l for x in xs)}
    out = f([l["label"] for l in labs])
    return (out, {t: f([l["task_labels"][t] for l in labs]) for t in labs[0]["task_labels"]}) if per_task else out


def P(d, l):
    return d.get(l, 0.0)


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--size-reps", type=int, default=2000)
    a = ap.parse_args(argv)
    n, t0 = a.reps, time.time()
    B, S, AMB, NS, U = "beyond margins", "margins suffice", "ambiguous", "not separable from noise", "uninformative"

    print("1. Estimator and jackknife (exact checks)")
    r = np.random.default_rng(1)
    m = model(r, delta=0.3, sig=0.0, sw=0.0, tau=0.0)
    for f in A.FITS:
        e = A.estimate({k: (v["x"], v["y"]) for k, v in m.items()}, f)
        check(f"noise-free planted 0.300 recovered by '{f}'", abs(e["est"] - 0.3) < 1e-6, f"{e['est']:.6f}")
    m = model(r, tasks=dict(code=9), W=12)
    x, y = m["code"]["x"], m["code"]["y"]
    from scipy.optimize import lsq_linear
    g, worst = A.fit_mono(x, y, np.ones((1, 12)))[0], 0.0
    for i in range(9):
        X = np.c_[np.ones(24), np.repeat([0.0, 1.0], 12), A.ramps(x)[i]]
        sol = lsq_linear(X, y[i].ravel(), bounds=([-np.inf, -np.inf, 0, 0, 0, 0], np.inf), method="bvls", tol=1e-13).x
        worst = max(worst, abs(sol[1] - g[i]))
    check("monotone fit equals bounded least squares (scipy BVLS), 9 items", worst < 1e-6, f"max diff {worst:.1e}")
    p = A.gamma_task(x, y)
    loo = np.array([np.delete(p["gi"], i).mean() for i in range(9)])
    check("task part = delete-one-task jackknife", abs(8 / 9 * ((loo - loo.mean()) ** 2).sum() - p["v_task"]) < 1e-12)
    np.random.seed(5)
    st = np.random.get_state()[1].copy()
    blocks = {k: (v["x"], v["y"]) for k, v in model(r).items()}
    e1, e2 = A.both_fits(blocks), A.both_fits(blocks)
    check("no RNG: two runs identical and the global RNG state untouched",
          json.dumps(e1) == json.dumps(e2) and (np.random.get_state()[1] == st).all())
    perm = {k: (x[::-1, :, ::-1], y[::-1, :, ::-1]) for k, (x, y) in blocks.items()}
    e3 = A.both_fits(perm)
    check("invariant to item and wording order", all(abs(e1[f]["est"] - e3[f]["est"]) < 1e-9 and abs(e1[f]["se"] - e3[f]["se"]) < 1e-9 for f in A.FITS))
    check("Holm over 2 rows", A.holm(dict(a=0.02, b=0.04)) == dict(a=0.04, b=0.04) and A.holm(dict(a=0.03, b=0.5))["a"] == 0.06)

    print("2. Controls: one passing and one failing run each")
    r = np.random.default_rng(2)
    m = model(r, delta=0.2)                      # the arm has a real gamma: (a) must still pass
    blocks, s = {k: (v["x"], v["y"]) for k, v in m.items()}, A.sesoi(1.0)
    c_ok, c_pool = A.controls(blocks, s), A.controls(blocks, s, estimator="pooled")
    base = A.estimate(blocks, "pooled")["est"]
    got = A.estimate({k: (x, A._mech_add(y, 0.3)) for k, (x, y) in blocks.items()}, "pooled")["est"] - base
    check("(a) pass: injected minus uninjected gamma = delta under both fits", c_ok["a_injection"]["pass"], str(c_ok["a_injection"]["max_abs_error"]))
    check("(a) FAILING run: rev 1 pooled line misses delta", not c_pool["a_injection"]["pass"], f"0.30 comes back as {got:.3f}")
    check("(b) pass: mechanical copy not 'beyond margins'; planted copy 'beyond margins'", c_ok["b_mechanical"]["pass"], f"{c_ok['b_mechanical']['clean']} / {c_ok['b_mechanical']['planted']}")
    c_bad = A.controls(blocks, s, contaminate=0.3)
    check("(b) FAILING run: a condition term of 0.30 in the 'mechanical' copy", not c_bad["b_mechanical"]["pass"] and not c_bad["ok"], c_bad["b_mechanical"]["clean"])
    print("      control (c), DESCRIPTIVE (ruling 19: curvature sensitivity; no check, gates nothing). |gamma| on the "
          f"{A.KINK_SLOPE}-slope kink copy of LD_R:")
    for name, mm, D in (("kink world (D 6, noise 1.0)", model(r, D=6.0, s=1.0), 6.0),
                        ("control_fail_kink world (D 6, noise 0.5)", model(np.random.default_rng(6), D=6.0, s=0.5, delta=1.2), 6.0),
                        ("mild curvature (D 1, noise 1.5)", model(np.random.default_rng(7), D=1.0, s=1.5), 1.0),
                        ("mild curvature (D 3, noise 1.5)", model(np.random.default_rng(8), D=3.0, s=1.5), 3.0)):
        bk = {k: (v["x"], v["y"]) for k, v in mm.items()}
        two, lin = A.controls(bk, A.sesoi(D))["c_kink"], A.controls(bk, A.sesoi(D), estimator="lin")["c_kink"]
        print(f"        {name:42} SESOI {A.sesoi(D):.2f}, reference bar {two['bar']:.2f}: two fits "
              f"{two['min_abs_gamma']:.3f} (within: {two['within_bar']}), lin only {lin['min_abs_gamma']:.3f} (within: "
              f"{lin['within_bar']}); copy reads {two['label']} / {lin['label']}")
    hit = read(model(np.random.default_rng(3), delta=0.4))
    off = read(model(np.random.default_rng(3), delta=0.4), controls_ok=False)
    check("a failed control withdraws 'beyond margins'", hit["label"] == B and off["label"] == AMB)

    print(f"3. Control (d): size of the test at nominal 0.025, true null, wording SD 0.1 ({a.size_reps} data sets, lin fit)")
    for name, tasks in (("code only (87)", dict(code=87)), ("code 87 + QA 150", TS)):
        r, rej = np.random.default_rng(4), np.zeros(2)
        for _ in range(a.size_reps):
            b = {k: (v["x"], v["y"]) for k, v in model(r, tasks=tasks, **dict(BF, tau=0.0, sw=0.1)).items()}
            rej += [A.estimate(b, "lin")["p"] < 0.025, A.estimate(b, "lin", task_only=True)["p"] < 0.025]
        two, one = rej / a.size_reps
        check(f"(d) pass, {name}: two-way jackknife <= {A.SIZE_PASS}", two <= A.SIZE_PASS, f"{two:.4f}")
        check(f"(d) FAILING run, {name}: task-only variance >= {A.SIZE_FAIL}", one >= A.SIZE_FAIL, f"{one:.4f}")

    print(f"4. Worlds, full read with both fits ({n} data sets each; code 87 + QA 150; 48 wordings; D_R = 1 so SESOI = 0.10)")
    w = {}
    w["bf null"] = rates(n, 10, **BF)
    check("bf16-like null: 'beyond' <= 0.05 and 'suffice' >= 0.90", P(w["bf null"], B) <= 0.05 and P(w["bf null"], S) >= 0.90, str(w["bf null"]))
    w["bf .25"] = rates(n, 11, delta=0.25, **BF)
    check("bf16-like gamma 0.25: 'beyond' >= 0.90", P(w["bf .25"], B) >= 0.90, str(w["bf .25"]))
    w["bf .10"] = rates(n, 12, delta=0.10, **BF)
    check("bf16-like gamma = SESOI (the boundary; nominal error 0.05): 'suffice' <= 0.10", P(w["bf .10"], S) <= 0.10, str(w["bf .10"]))
    w["opp"], t = rates(n, 13, per_task=True, delta=dict(code=0.20, qa=-0.12), **BF)
    check("OPPOSITE SIGNS (+0.20 code, -0.12 QA): pooled never 'suffice' nor 'beyond'", P(w["opp"], S) == 0 and P(w["opp"], B) == 0, str(w["opp"]))
    check("  per task: code reads 'beyond' >= 0.80; QA 'suffice' <= 0.05", P(t["code"], B) >= 0.80 and P(t["qa"], S) <= 0.05, str(t))
    w["opp big"], t = rates(n, 14, per_task=True, delta=dict(code=0.40, qa=-0.40), **BF)
    check("opposite signs +0.40 / -0.40: pooled 'ambiguous', both tasks 'beyond'", P(w["opp big"], AMB) >= 0.95 and min(P(t["code"], B), P(t["qa"], B)) >= 0.90, f"{w['opp big']} {t}")
    w["one task"], t = rates(n, 15, per_task=True, delta=dict(code=0.25, qa=0.0), **BF)
    check("gamma 0.25 in code only, QA 0: pooled neither 'suffice' nor 'beyond' (<= 0.05); code 'beyond', QA 'suffice'", P(w["one task"], S) == 0 and P(w["one task"], B) <= 0.05 and P(t["code"], B) >= 0.90 and P(t["qa"], S) >= 0.90, f"{w['one task']} {t}")
    w["bf .15"] = rates(n, 27, delta=0.15, **BF)
    print(f"      bf16-like gamma 0.15 in both tasks: {w['bf .15']}")
    w["code only null"] = rates(n, 16, tasks=dict(code=87), **BF)
    w["code only .25"] = rates(n, 17, tasks=dict(code=87), delta=0.25, **BF)
    check("QA dropped (fallback), code only: null 'beyond' <= 0.05; gamma 0.25 'beyond' >= 0.80", P(w["code only null"], B) <= 0.05 and P(w["code only .25"], B) >= 0.80, f"{w['code only null']} {w['code only .25']}")
    w["kink D1"] = rates(n, 18, kink=True, **BF)
    w["kink D6"] = rates(n, 19, kink=True, D=6.0, d_r=6.0, **dict(BF, s=1.0))
    check("kinked margin law, no condition term: 'beyond' <= 0.05 (D = 1 and D = 6)", P(w["kink D1"], B) <= 0.05 and P(w["kink D6"], B) <= 0.05, f"{w['kink D1']} {w['kink D6']}")
    w["nf null"] = rates(n, 20, **NF)
    check("NF4-like null: 'beyond' <= 0.05 and 'suffice' <= 0.05 (reads 'ambiguous')", P(w["nf null"], B) <= 0.05 and P(w["nf null"], S) <= 0.05, str(w["nf null"]))
    for dl in (0.5, 1.0, 2.0):
        w[f"nf {dl}"] = rates(n, 21, delta=dl, **NF)
        print(f"      NF4-like gamma {dl}: {w[f'nf {dl}']}")
    check("NF4-like gamma 1.0: 'beyond' >= 0.80", P(w["nf 1.0"], B) >= 0.80)
    w["placebo 0"] = rates(n, 22, delta=0.25, **BF)
    w["placebo .2"] = rates(n, 22, delta=0.25, dF=0.2, **BF)
    check("placebo veto: passing run (gamma_F = 0) fires <= 0.05; FAILING run (gamma_F = 0.20) fires >= 0.90", P(w["placebo 0"], NS) <= 0.05 and P(w["placebo .2"], NS) >= 0.90, f"{w['placebo 0']} {w['placebo .2']}")
    w["auc fail"] = rates(20, 23, delta=0.25, sep=0.3, **BF)
    w["manip fail"] = rates(20, 24, delta=0.25, D=0.4, **BF)
    w["verdict fail"] = rates(20, 25, delta=0.25, verdict=0.90, **BF)
    check("gates: FAILING runs (AUC < 0.70; D_R bound <= 0.5; verdict start 0.90) all 'uninformative'", all(P(w[k], U) == 1 for k in ("auc fail", "manip fail", "verdict fail")))
    r = np.random.default_rng(26)
    m = model(r, delta=0.25)
    same = {k: (v["x"][:40], v["x"][:40].copy()) for k, v in m.items()}
    drift = {k: (v["x"][:40], v["x"][:40] + np.array([0, 0.2])[None, :, None] + r.normal(0, 0.05, v["x"][:40].shape)) for k, v in m.items()}
    check("rerun pair: bit-identical reruns do not veto; a rerun with a 0.20 condition drift does (FAILING run)", read(m, rerun=same)["label"] == B and read(m, rerun=drift)["label"] == NS)
    check("replication: same decisive label in all three models only", A.replicated([B] * 3) and not A.replicated([B, B, AMB]) and not A.replicated([AMB] * 3) and not A.replicated([B, B]))

    print("5. Design block and CLI: gates and variances only, never a mean gamma")
    import pandas as pd
    r, rows = np.random.default_rng(30), []
    for mname, dl, seed in (("m1", 1.0, 31), ("m2", 0.0, 32), ("m3", 0.0, 33)):    # 3 models: ruling 20(c) refuses fewer
        for arm, kw in (("bf16", BF), ("nf4", NF)):
            mm = model(np.random.default_rng(seed), tasks=dict(code=14, qa=16), delta=dl, D=2.0, W=8, **kw)
            for jt, v in mm.items():
                for i in range(v["x"].shape[0]):
                    for wi in range(8):
                        for ci, c in enumerate("NL"):
                            rows.append((mname, jt, i, "bad", c, wi, arm, v["y"][i, ci, wi]))
                            rows.append((mname, jt, i, "bad", c, wi, "R", v["x"][i, ci, wi]))
                        rows.append((mname, jt, i, "bad", "F", wi, arm, v["yF"][i, 1, wi]))
                        rows.append((mname, jt, i, "bad", "F", wi, "R", v["xF"][i, 1, wi]))
                        if wi < 6:
                            rows.append((mname, jt, i, "good", "N", wi, "R", v["xN_good"][i, wi]))
                        if i < 6:                                          # fixture: rulings 18b, 22b (F rows too)
                            for ci, c in enumerate("NL"):
                                rows.append((mname, jt, i, "bad", c, wi, "R_rerun", v["x"][i, ci, wi]))
                                rows.append((mname, jt, i, "bad", c, wi, arm + "_rerun", v["y"][i, ci, wi]))
                            rows.append((mname, jt, i, "bad", "F", wi, "R_rerun", v["xF"][i, 1, wi]))
                            rows.append((mname, jt, i, "bad", "F", wi, arm + "_rerun", v["yF"][i, 1, wi]))
    df = pd.DataFrame(rows, columns="model jtask item quality cond wording cell ld".split()).drop_duplicates(["model", "jtask", "item", "quality", "cond", "wording", "cell"])
    df["ld_cc"] = df.ld * 0.9
    meta = {m: dict(manifest_ok=True, verdict_start=dict(code=0.99, qa=0.98), planned_T=TS) for m in ("m1", "m2", "m3")}
    tmp = tempfile.mkdtemp(prefix="paper_c_synth_")
    py, script = sys.executable, os.path.join(os.path.dirname(A.__file__), "paper_c_analyze.py")
    json.dump(meta, open(f"{tmp}/meta.json", "w"))
    df.to_csv(f"{tmp}/s.csv", index=False)
    sh = df.copy()
    sh.loc[sh.cell.isin(A.ARMS) & (sh.cond == "L"), "ld"] += 0.7            # a mean gamma of +0.7 in every arm
    sh.to_csv(f"{tmp}/s_shift.csv", index=False)
    run = lambda *x: subprocess.run([py, "-B", script, *x], capture_output=True, text=True)
    o1 = run("design", "--scores", f"{tmp}/s.csv", "--meta", f"{tmp}/meta.json", "--out", f"{tmp}/frozen.json")
    o2 = run("design", "--scores", f"{tmp}/s_shift.csv", "--meta", f"{tmp}/meta.json", "--out", f"{tmp}/frozen_shift.json")
    f1, f2 = json.load(open(f"{tmp}/frozen.json")), json.load(open(f"{tmp}/frozen_shift.json"))
    flat = lambda o: [o] if not isinstance(o, (dict, list)) else [z for v in (o.values() if isinstance(o, dict) else o) for z in flat(v)]
    num = lambda o: np.array([float(z) for z in flat(o) if isinstance(z, (int, float))])
    check("design mode runs; output has no gamma field", o1.returncode == 0 and "gamma\"" not in o1.stdout.replace("sd_gamma_i\"", ""), o1.stderr[-200:])
    check("design output unchanged when every arm's L rows move by +0.7 (no mean gamma can leak)", o2.returncode == 0 and np.allclose(num(f1["models"]), num(f2["models"]), atol=1e-9))
    check("SESOI frozen as max(0.10, 0.10 |D_R|)", all(abs(v["sesoi"] - max(0.1, 0.1 * abs(v["d_r_frozen"]))) < 1e-12 for v in f1["models"].values()))
    o3 = run("confirm", "--scores", f"{tmp}/s.csv", "--meta", f"{tmp}/meta.json", "--frozen", f"{tmp}/frozen.json", "--out", f"{tmp}/res.json")
    ok = o3.returncode == 0
    res = json.load(open(f"{tmp}/res.json")) if ok else {}
    check("confirm mode runs end to end from the CSV (labels, controls, ld_cc, replication)", ok and all(res["ld"][m]["arms"][x]["label"] in A.LABELS and res["ld"][m]["controls"][x]["ok"] for m in ("m1", "m2", "m3") for x in A.ARMS) and "ld_cc" in res and set(res["replicated"]) == set(A.ARMS), o3.stderr[-300:])
    if ok:
        print("      toy CLI labels (14 + 16 items, 8 wordings):", {m: {x: res["ld"][m]["arms"][x]["label"] for x in A.ARMS} for m in res["ld"]})
    f1["analyzer_sha256"] = "0" * 64
    json.dump(f1, open(f"{tmp}/frozen_bad.json", "w"))
    o4 = run("confirm", "--scores", f"{tmp}/s.csv", "--meta", f"{tmp}/meta.json", "--frozen", f"{tmp}/frozen_bad.json", "--out", f"{tmp}/x.json")
    check("confirm refuses a frozen file from another analyzer sha", o4.returncode != 0)
    bad = df[~((df.model == "m1") & (df.cell == "nf4") & (df.item == 3) & (df.wording == 2) & (df.cond == "L"))]
    bad.to_csv(f"{tmp}/s_bad.csv", index=False)
    o5 = run("design", "--scores", f"{tmp}/s_bad.csv", "--meta", f"{tmp}/meta.json", "--out", f"{tmp}/x.json")
    check("an incomplete grid is refused", o5.returncode != 0)

    print(f"\n{'ALL OK' if all(CHECKS) else 'FAILED'}: {sum(CHECKS)}/{len(CHECKS)} checks, {time.time() - t0:.0f} s")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
