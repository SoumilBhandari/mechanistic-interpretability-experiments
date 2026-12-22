"""Tests of the analyzer revision for advisor ruling 16 (PREREG_PAPER_C.md): per-model refusal, the QA drop in >= 2
models, the arm-rerun vetoes, the fixed monotone knots and control (c)'s relative bar, plus "everything else unchanged"
against the pre-revision analyzer read from git. CPU; no model. Scores come from the fresh-coder comparison's generator.

  OMP_NUM_THREADS=2 nice -n 15 .venv/bin/python -B scripts/test_paper_c_rulings.py
"""
import contextlib, hashlib, importlib.util, io, json, os, subprocess, sys, tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "src", "indep"), os.path.join(ROOT, "scripts")]
import numpy as np
import pandas as pd
import paper_c_analyze as A
import paper_c_confirm as G
import paper_c_reimpl as P
import test_paper_c_fresh_coder as F
import test_paper_c_synth as S

BASE = "e91c2d8"                              # commit holding the pre-revision analyzer (9b42a63c) and blind build
CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}", flush=True)


def old_module(tmp, path, sha, name):
    src = subprocess.run(["git", "-C", ROOT, "show", f"{BASE}:./{path}"], capture_output=True, check=True).stdout
    assert hashlib.sha256(src).hexdigest().startswith(sha), f"{path}@{BASE} is not {sha}"
    p = os.path.join(tmp, name + ".py")
    open(p, "wb").write(src)
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def data(wd, seed=11):
    """{block: {jtask: df}} for one world."""
    return {b: {k: F.scores(wd, seed, k, b) for k in ("code", "qa")} for b in ("design", "confirm")}


def both(d):
    return pd.concat([d["code"], d["qa"]], ignore_index=True)


def freeze(an, df, meta):
    fd = {}
    for m in sorted(set(df.model)):
        R, arms = an.load(df, m)
        fd[m] = dict(R=R, arms=arms)
    return json.loads(json.dumps(an._clean(an.design(fd, meta))))


def refused(f, *a):
    try:
        f(*a)
    except AssertionError:
        return True
    return False


def labels(res, m):
    return {a: res[m]["arms"][a]["label"] for a in A.ARMS}


def same_numbers(a, b, tol=0.0):
    """Recursive equality of the keys BOTH hold; returns the paths that differ."""
    if isinstance(a, dict):
        return [f"{k}.{x}" for k in a if k in b for x in same_numbers(a[k], b[k], tol)]
    if isinstance(a, list):
        return [f"{i}.{x}" for i, (u, v) in enumerate(zip(a, b)) for x in same_numbers(u, v, tol)]
    if isinstance(a, float):
        return [] if abs(a - b) <= tol else [""]
    return [] if a == b else [""]


def main():
    tmp = tempfile.mkdtemp(prefix="paper_c_rulings_")
    small = dict(T=dict(code=30, qa=30), delta=dict(code=0.3, qa=0.3))
    models = list(F.MODELS)

    print("1. per-model design-gate refusal (ruling 16a)")
    wd = F.world(**small, vs_design={("llama", "qa"): 0.90})
    d, md, mc = data(wd), F.meta(wd, "design"), F.meta(wd, "confirm")
    fc, fq, fb = (freeze(A, x, md) for x in (d["design"]["code"], d["design"]["qa"], both(d["design"])))
    qa_dropped, drops = A.design_drops(fb)
    check("QA fails in 1 model: not dropped globally; only llama's QA is", not qa_dropped
          and {m: list(v) for m, v in drops.items() if v} == {"llama": ["qa"]})
    rc, rq, rb = (A.confirm(df, mc, fr) for df, fr in ((d["confirm"]["code"], fc), (d["confirm"]["qa"], fq),
                                                       (both(d["confirm"]), fb)))
    check("  QA file: llama 'uninformative' with no numbers; qwen and mistral read", set(labels(rq, "llama").values()) == {"uninformative"}
          and rq["llama"]["gates"] is None and "gamma" not in rq["llama"]["arms"]["bf16"]
          and all("gamma" in rq[m]["arms"]["bf16"] for m in ("qwen", "mistral")))
    check("  two-domain file: llama pooled = code (same label, SESOI, gamma, controls)",
          all(rb["llama"]["arms"][a][k] == rc["llama"]["arms"][a][k] for a in A.ARMS for k in ("label", "sesoi", "gamma", "holm_p", "task_labels"))
          and rb["llama"]["controls"] == rc["llama"]["controls"] and list(rb["llama"]["dropped"]) == ["qa"])
    check("  two-domain file: the other models keep both tasks",
          all(set(rb[m]["arms"]["bf16"]["task_labels"]) == {"code", "qa"} and "dropped" not in rb[m] for m in ("qwen", "mistral")))
    check("  llama rows are unchanged when the confirm job skipped its QA",
          A.confirm(both(d["confirm"]).query("not (model == 'llama' and jtask == 'qa')"), mc, fb)["llama"]["arms"]
          .keys() == rb["llama"]["arms"].keys())
    meta_p, csv_p, frz_p = (os.path.join(tmp, n) for n in ("meta.json", "s.csv", "f.json"))
    sha = hashlib.sha256(open(A.__file__, "rb").read()).hexdigest()
    json.dump(mc, open(meta_p, "w"))
    both(d["confirm"]).to_csv(csv_p, index=False)
    json.dump(dict(analyzer_sha256=sha, models=fb), open(frz_p, "w"))
    dom = []
    for k, fr in (("code", fc), ("qa", fq)):
        dom.append(dict(analyzer_sha256=sha, models=fr))
    check("  wrapper accepts the two-domain file (no whole-file refusal)",
          not refused(G.check, both(d["confirm"]), json.load(open(frz_p)), dom))
    check("  wrapper still refuses when the domain freezes are missing", refused(G.check, both(d["confirm"]), json.load(open(frz_p)), dom[:1]))

    wd = F.world(**small, vs_design={("llama", "code"): 0.90})
    d, md, mc = data(wd), F.meta(wd, "design"), F.meta(wd, "confirm")
    fc, fb = freeze(A, d["design"]["code"], md), freeze(A, both(d["design"]), md)
    rc, rb = A.confirm(d["confirm"]["code"], mc, fc), A.confirm(both(d["confirm"]), mc, fb)
    check("code fails in 1 model: the same per-model logic (llama code not read, its pooled = QA)",
          set(labels(rc, "llama").values()) == {"uninformative"} and set(rb["llama"]["arms"]["nf4"]["task_labels"]) == {"qa"}
          and set(labels(rc, "qwen").values()) != {"uninformative"})
    one = d["confirm"]["code"].query("model == 'llama'")
    check("  FAILING run: a file with no readable model is refused", refused(A.confirm, one, mc, fc))

    print("2. QA fails in >= 2 models: dropped entirely, pooled = code")
    wd = F.world(**small, vs_design={("qwen", "qa"): 0.90, ("llama", "qa"): 0.90})
    d, md, mc = data(wd), F.meta(wd, "design"), F.meta(wd, "confirm")
    fc, fq, fb = (freeze(A, x, md) for x in (d["design"]["code"], d["design"]["qa"], both(d["design"])))
    qa_dropped, drops = A.design_drops(fb)
    check("QA dropped in all three, mistral included", qa_dropped and all("qa" in drops[m] for m in models))
    rc, rb = A.confirm(d["confirm"]["code"], mc, fc), A.confirm(both(d["confirm"]), mc, fb)
    check("  pooled = the code result in every model", all(rb[m]["arms"][a][k] == rc[m]["arms"][a][k] for m in models
          for a in A.ARMS for k in ("label", "sesoi", "gamma", "task_labels")))
    check("  the QA file is refused", refused(A.confirm, d["confirm"]["qa"], mc, fq))
    json.dump(dict(analyzer_sha256=sha, models=fb), open(frz_p, "w"))
    json.dump(mc, open(meta_p, "w"))
    both(d["confirm"]).to_csv(csv_p, index=False)
    out = os.path.join(tmp, "res.json")
    with contextlib.redirect_stdout(io.StringIO()):
        A.main(["confirm", "--scores", csv_p, "--meta", meta_p, "--frozen", frz_p, "--out", out])
    res = json.load(open(out))
    check("  output says title 'code review'", res.get("qa_dropped") is True and res.get("title_scope") == "code review")

    print("3. each arm's rerun vetoes its own arm (ruling 16b)")
    old = old_module(tmp, "src/paper_c_analyze.py", "9b42a63c", "paper_c_analyze_old")
    wd0 = F.world(**small)
    d0, md0, mc0 = data(wd0), F.meta(wd0, "design"), F.meta(wd0, "confirm")
    fc0 = freeze(A, d0["design"]["code"], md0)
    clean = A.confirm(d0["confirm"]["code"], mc0, fc0)
    for arm, other in (("bf16", "nf4"), ("nf4", "bf16")):
        wd = F.world(**small, drift={arm: 0.30})
        d = data(wd)
        r = A.confirm(d["confirm"]["code"], mc0, fc0)
        o = old.confirm(d["confirm"]["code"], mc0, fc0)
        check(f"{arm}_rerun drift 0.30: {arm} reads 'not separable' (pooled and per task), {other} unchanged",
              all(r[m]["arms"][arm]["label"] == "not separable from noise" and r[m]["arms"][arm]["task_labels"]["code"] == "not separable from noise"
                  and r[m]["arms"][other]["label"] == clean[m]["arms"][other]["label"] for m in models))
        check(f"  FAILING run: the pre-revision analyzer ignores {arm}_rerun",
              all(o[m]["arms"][arm]["label"] != "not separable from noise" for m in models),
              str({m: o[m]["arms"][arm]["label"] for m in models}))
    check("identical arm reruns do not veto", all("not separable from noise" not in labels(clean, m).values()
          and clean[m]["arms"][a]["gamma_arm_rerun"]["est"] == 0 for m in models for a in A.ARMS))
    no = A.confirm(d0["confirm"]["code"].query("cell not in ['bf16_rerun', 'nf4_rerun']"), mc0, fc0)
    check("without arm-rerun rows there is no arm veto (as for R_rerun)", all(no[m]["arms"][a]["gamma_arm_rerun"] is None for m in models for a in A.ARMS))
    d = data(F.world(**small, drift={"R": 0.30}))
    r = A.confirm(d["confirm"]["code"], mc0, fc0)
    check("R_rerun drift still vetoes both arms", all(set(labels(r, m).values()) == {"not separable from noise"} for m in models))

    print("4. fixed knots in the monotone-fit jackknife (ruling 16c)")
    from scipy.optimize import lsq_linear
    v = S.task(np.random.default_rng(99), 8, D=6.0, delta=1.2, W=12, **dict(S.BF, s=0.5))
    x, y = v["x"], v["y"]
    g = A.fit_mono(x, y, A._jack_weights(12))[1:].T
    full_knots, worst, moved = A.ramps(x), 0.0, 0.0
    for i in range(8):
        for w in range(12):
            keep = np.ones(24, bool)
            keep[[w, 12 + w]] = False
            cond = np.repeat([0.0, 1.0], 12)
            for fixed in (True, False):
                Z = full_knots[i][keep] if fixed else A.ramps(x[i][:, np.arange(12) != w][None])[0]
                X = np.c_[np.ones(22), cond[keep], Z]
                sol = lsq_linear(X, y[i].ravel()[keep], bounds=([-np.inf, -np.inf, 0, 0, 0, 0], np.inf), method="bvls", tol=1e-13).x
                if fixed:
                    worst = max(worst, abs(sol[1] - g[i, w]))
                else:
                    moved = max(moved, abs(sol[1] - g[i, w]))
    check("analyzer delete-one gammas = bounded LS with the full item's knots", worst < 1e-6, f"max diff {worst:.1e}")
    check("  FAILING run: knots recomputed per refit give other numbers", moved > 1e-3, f"max diff {moved:.3f}")
    old_p = old_module(tmp, "src/indep/paper_c_reimpl.py", "a6325919", "paper_c_reimpl_old")
    full_new, loo_new = P.fit_monotone(x, y)
    full_old, loo_old = old_p.fit_monotone(x, y)
    check("reimpl delete-one gammas now equal the analyzer's", np.abs(loo_new - g).max() < 1e-6, f"max diff {np.abs(loo_new - g).max():.1e}")
    check("  FAILING run: the blind build's recomputed knots do not", np.abs(loo_old - g).max() > 1e-3, f"max diff {np.abs(loo_old - g).max():.3f}")
    check("  reimpl full-data gammas are untouched by the edit", np.array_equal(full_new, full_old))

    print("5. control (c): bar = 0.5 x SESOI (ruling 16d)")
    m6 = S.model(np.random.default_rng(2), D=6.0, s=1.0, tasks=dict(code=87))
    b6 = {k: (v["x"], v["y"]) for k, v in m6.items()}
    for s in (0.10, 0.30, 0.60):
        c = A.controls(b6, s, estimator="lin")["c_kink"]
        kg = c["min_abs_gamma"]
        check(f"SESOI {s:.2f}: bar {c['bar']:.3f}; lin-only kink gamma {kg:.3f} -> pass = {c['pass']}",
              c["bar"] == 0.5 * s and c["pass"] == (kg <= 0.5 * s and c["label"] != "beyond margins"))
    check("  the bar moves the verdict: fails at SESOI 0.10, passes at 0.60",
          not A.controls(b6, 0.10, estimator="lin")["c_kink"]["pass"] and A.controls(b6, 0.60, estimator="lin")["c_kink"]["pass"])
    check("  at the SESOI floor the bar is the old 0.05", A.KINK_FRAC * A.SESOI_FLOOR == 0.05 == old.KINK_MAX == A.KINK_MAX)

    print("6. everything else unchanged (no drop, exact reruns) against the pre-revision analyzer")
    for k in ("code", "both"):
        df = d0["design"][k] if k != "both" else both(d0["design"])
        dc = d0["confirm"][k] if k != "both" else both(d0["confirm"])
        fn, fo = freeze(A, df, md0), freeze(old, df, md0)
        check(f"{k}: design output identical", fn == fo)
        rn, ro = A.confirm(dc, mc0, fn), old.confirm(dc, mc0, fo)
        rn, ro = (json.loads(json.dumps(A._clean(z))) for z in (rn, ro))
        diff = same_numbers(ro, rn)
        extra = sorted({key for m in models for a in A.ARMS for key in set(rn[m]["arms"][a]) - set(ro[m]["arms"][a])}
                       | {key for m in models for a in A.ARMS for key in set(rn[m]["controls"][a]["c_kink"]) - set(ro[m]["controls"][a]["c_kink"])})
        check(f"{k}: every pre-existing confirm field identical; new fields only", not diff and set(rn) == set(ro)
              and extra == ["bar", "gamma_arm_rerun"], f"differs: {diff[:4]}; new: {extra}")

    print(f"\n{'ALL OK' if all(CHECKS) else 'FAILED'}: {sum(CHECKS)}/{len(CHECKS)} checks")
    return 0 if all(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
