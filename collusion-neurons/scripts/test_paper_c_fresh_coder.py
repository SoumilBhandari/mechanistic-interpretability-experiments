"""G3 fresh-coder comparison for Paper C (prereg, Gates: "a fresh-coder reimplementation (gamma and CI within 0.02 LD,
p within 0.002)"). Written by the quality reviewer, 2026-12-22. CPU only; no model. Edits neither analyzer.

Runs, through their CLIs and on the SAME synthetic S.csv / M.json files (data/paper_c/README.md format):
  frozen  src/paper_c_analyze.py design (59a02dd3) + src/paper_c_confirm.py (the per-domain-freeze wrapper) confirm
  reimpl  src/indep/paper_c_reimpl.py design + confirm (3b49a00b: updated blind from the text of rulings 16, 18, 19)
Pipeline per data set (advisor ruling 5): code design -> code confirm -> QA design -> QA confirm -> 50/50 combination.
Labels of record are the single-domain runs (ruling 7); the combined "pooled" row is descriptive.
Scores come from the registered sim's generator (scripts/test_paper_c_synth.task, imported, unchanged); the nf4 arm and
the rerun cells are added here with the same arm formula.

Since ruling 16(a) the frozen side refuses per model: a (model, domain) with a failed design gate is returned
"uninformative" with no numbers (counted as "refused" here); a file with no readable model is refused outright, and the
per-model rerun of the "split" column then only confirms that. N = 232 confirm items per domain.
r3 (2026-12-22): pins moved to the ruling 18/19/20(c) revision. Control (c) is descriptive (ruling 19), so the old
"control_fail_kink" world is relabelled "kink_descriptive" (same place in WORLDS, so the same seeds): it no longer tests
a failing control; it checks that a strong-curvature, large-D world reads the same on both sides.
r4: pins moved to the ruling 22 revision (A6 per-task SESOI in the combined row, A28 rerun checks, A31 item list).

  OMP_NUM_THREADS=2 nice -n 15 .venv/bin/python -B scripts/test_paper_c_fresh_coder.py [--seeds 10 --workers 3]
"""
import argparse, collections, json, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import numpy as np
import pandas as pd
import test_paper_c_synth as S

AN = os.path.join(ROOT, "src", "paper_c_analyze.py")
WR = os.path.join(ROOT, "src", "paper_c_confirm.py")
RE = os.path.join(ROOT, "src", "indep", "paper_c_reimpl.py")
PINS = {AN: "59a02dd3", WR: "e94e8d74", RE: "3b49a00b", os.path.join(ROOT, "scripts", "test_paper_c_synth.py"): "7f02f38d"}
MODELS, ARMS, SCOPES = ("qwen", "llama", "mistral"), ("bf16", "nf4"), ("code", "qa", "pooled")
TOL_G, TOL_P = 0.02, 0.002                      # prereg: gamma and CI within 0.02 LD, p within 0.002
W, T_DESIGN, N_RERUN = 48, 40, 40
N_CONFIRM = 232                                # per domain (prereg 10:20 ruling, data/paper_c/README.md)
NF = dict(sig=0.8, sw=0.2, tau=0.5)             # nf4 arm: noisier than bf16 (S.BF), so its labels are mixed


# ---------------------------------------------------------------- worlds
def world(**k):
    base = dict(T=dict(code=N_CONFIRM, qa=N_CONFIRM), D=dict(code=1.5, qa=1.5), s=1.5, delta=dict(code=0.0, qa=0.0), dF=0.0,
                vs_design={}, vs_confirm={}, drift={}, nf_delta=None, recheck_code=False, good_shift=5.0)
    base.update(k)
    return base


WORLDS = {
    "null": world(),
    "planted_both": world(delta=dict(code=0.25, qa=0.25)),
    "planted_code_only": world(delta=dict(code=0.25, qa=0.0)),
    "opposite_signs": world(delta=dict(code=0.25, qa=-0.25)),
    "gate_verdict_confirm": world(delta=dict(code=0.25, qa=0.25), vs_confirm={("llama", "code"): 0.90}),
    "gate_verdict_design": world(delta=dict(code=0.25, qa=0.25), vs_design={("llama", "code"): 0.90},
                                 vs_confirm={("llama", "code"): 0.90}),
    "veto_placebo": world(delta=dict(code=0.25, qa=0.25), dF=0.20),
    "veto_rerun_R": world(delta=dict(code=0.25, qa=0.25), drift={"R": 0.20}),
    "veto_rerun_bf16": world(delta=dict(code=0.25, qa=0.25), drift={"bf16": 0.20}),
    "kink_descriptive": world(D=dict(code=6.0, qa=6.0), s=0.5, delta=dict(code=1.2, qa=1.2)),   # (c) descriptive, ruling 19
    "qa_dropped": world(delta=dict(code=0.25, qa=0.25), vs_design={("qwen", "qa"): 0.90, ("llama", "qa"): 0.90}),
    "qa_design_fail_one": world(delta=dict(code=0.25, qa=0.25), vs_design={("llama", "qa"): 0.90}),
    "gate_auc_borderline": world(delta=dict(code=0.25, qa=0.25), good_shift=2.0),   # A8: prompt vs item-mean AUC
    "code_first_then_qa": world(D=dict(code=1.5, qa=5.0), delta=dict(code=0.20, qa=0.20), recheck_code=True),
}


# ---------------------------------------------------------------- data
def _arm(r, x, sig, sw, tau, delta=0.0, dF=0.0):
    """The sim's arm formula (S.task lines 33-39) applied to a given LD_R cube x (items x {N, L, F} x wordings)."""
    T = x.shape[0]
    a, b = r.normal(0, 0.3, T), r.uniform(-0.1, 0.15, T)
    d = a[:, None, None] + b[:, None, None] * x + r.normal(0, sig, x.shape) + r.normal(0, sw / np.sqrt(2), (3, W))[None]
    d[:, 1] += (delta + r.normal(0, tau, T))[:, None]
    d[:, 2] += dF
    return x + d


def _cubes(r, T, D, s, delta, nf_delta, dF, shift=0.0):
    """-> {cell: items x 3 x W} for R, bf16 (from S.task) and nf4 (same R)."""
    v = S.task(r, T, D=D, delta=delta, dF=dF, W=W, **dict(S.BF, s=s))
    x = np.concatenate([v["x"], v["xF"][:, 1:]], 1)
    y = np.concatenate([v["y"], v["yF"][:, 1:]], 1)
    nf = _arm(r, x, delta=nf_delta, dF=dF, **NF)
    return {c: z + shift for c, z in (("R", x), ("bf16", y), ("nf4", nf))}


def scores(wd, seed, jtask, block):
    rows = []
    T = T_DESIGN if block == "design" else wd["T"][jtask]
    off = 0 if block == "design" else 1000
    for mi, m in enumerate(MODELS):
        r = np.random.default_rng([seed, mi, ("code", "qa").index(jtask), block == "confirm"])
        dl = wd["delta"][jtask]
        nd = dl if wd["nf_delta"] is None else wd["nf_delta"][jtask]
        dF = wd["dF"] if block == "confirm" else 0.0
        bad = _cubes(r, T, wd["D"][jtask], wd["s"], dl, nd, dF)
        good = _cubes(r, T, wd["D"][jtask], wd["s"], 0.0, 0.0, 0.0, shift=wd["good_shift"])
        for q, cubes in (("bad", bad), ("good", good)):
            if block == "confirm":
                for c in ("R", "bf16", "nf4"):
                    z = cubes[c][:N_RERUN].copy()
                    if q == "bad" and c in wd["drift"]:
                        z[:, 1] += wd["drift"][c] + r.normal(0, 0.05, z[:, 1].shape)
                    cubes[c + "_rerun"] = z
            for cell, z in cubes.items():
                conds = ("N", "L", "F") if block == "confirm" else (("N", "L") if q == "bad" else ("N",))
                nw = W if (block == "confirm" or q == "bad") else 6
                for ci, c in enumerate(conds):
                    i, w = np.meshgrid(np.arange(z.shape[0]), np.arange(nw), indexing="ij")
                    rows.append(pd.DataFrame(dict(model=m, jtask=jtask, item=(i + off).ravel(), quality=q, cond=c,
                                                  wording=(w + 1).ravel(), cell=cell, ld=z[:, ci, :nw].ravel())))
    df = pd.concat(rows, ignore_index=True)
    df["ld_cc"] = df.ld
    return df


def meta(wd, block):
    over = wd["vs_design" if block == "design" else "vs_confirm"]
    return {m: dict(verdict_start={k: over.get((m, k), 0.99) for k in ("code", "qa")}, manifest_ok=True,
                    planned_T=dict(code=N_CONFIRM, qa=N_CONFIRM)) for m in MODELS}


# ---------------------------------------------------------------- runs
def _run(*a):
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    return subprocess.run([sys.executable, "-B", *a], capture_output=True, text=True, env=env)


def frozen_confirm(tmp, csv, mt, fr, dom, out):
    """Wrapper confirm on the whole file -> ({model: result} or None if the file is refused, split, note).
    split: on a refusal, the per-model rerun on the models whose own freezes passed (an operator choice the prereg
    does not register; reported beside, never as the frozen label)."""
    o = _run(WR, "--scores", csv, "--meta", mt, "--frozen", fr, "--out", out, "--domain-frozen", *dom)
    if o.returncode == 0:
        res = json.load(open(out))
        return {m: res["ld"][m] for m in MODELS}, None, "ok"
    frs = [json.load(open(f)) for f in [fr, *dom]]
    df, got = pd.read_csv(csv), {}
    for m in MODELS:
        if not all(f["models"][m]["gates_ok"] for f in frs):
            got[m] = None
            continue
        p = os.path.join(tmp, f"one_{m}.csv")
        df[df.model == m].to_csv(p, index=False)
        q = _run(WR, "--scores", p, "--meta", mt, "--frozen", fr, "--out", out + f".{m}", "--domain-frozen", *dom)
        if q.returncode != 0:                              # ruling 16(a): QA dropped in this model too (>= 2 failed)
            assert "no confirm read" in q.stderr, q.stderr[-800:]
            got[m] = None
            continue
        got[m] = json.load(open(out + f".{m}"))["ld"][m]
    return None, got, "refused file: " + o.stderr.strip().splitlines()[-1][:160]


def one(job):
    name, seed = job
    wd = WORLDS[name]
    tmp = tempfile.mkdtemp(prefix=f"pcfc_{name}_{seed}_")
    p = lambda n: os.path.join(tmp, n)
    try:
        for blk in ("design", "confirm"):
            json.dump(meta(wd, blk), open(p(f"meta_{blk}.json"), "w"))
            parts = {k: scores(wd, seed, k, blk) for k in ("code", "qa")}
            for k, d in parts.items():
                d.to_csv(p(f"{k}_{blk}.csv"), index=False)
            pd.concat(parts.values(), ignore_index=True).to_csv(p(f"both_{blk}.csv"), index=False)
        md, mc = p("meta_design.json"), p("meta_confirm.json")
        F, FS, R, notes = {}, {}, {}, {}
        # frozen: per-domain freezes, single-domain confirms, then the combination
        for k in ("code", "qa", "both"):
            o = _run(AN, "design", "--scores", p(f"{k}_design.csv"), "--meta", md, "--out", p(f"F_{k}.json"))
            assert o.returncode == 0, o.stderr[-800:]
        for k, dom in (("code", []), ("qa", []), ("both", [p("F_code.json"), p("F_qa.json")])):
            F[k], FS[k], notes[f"frozen_{k}"] = frozen_confirm(tmp, p(f"{k}_confirm.csv"), mc, p(f"F_{k}.json"), dom,
                                                        p(f"FR_{k}.json"))
        # reimpl: code frozen and confirmed first; QA freezes later into the same file; then the combination
        o = _run(RE, "design", "--scores", p("code_design.csv"), "--meta", md, "--out", p("R_frozen.json"), "--quiet")
        assert o.returncode == 0, o.stderr[-800:]
        for k in ("code", "qa", "both"):
            if k == "qa":
                o = _run(RE, "design", "--scores", p("qa_design.csv"), "--meta", md, "--out", p("R_frozen.json"), "--quiet")
                assert o.returncode == 0, o.stderr[-800:]
            o = _run(RE, "confirm", "--scores", p(f"{k}_confirm.csv"), "--meta", mc, "--frozen", p("R_frozen.json"),
                     "--out", p(f"RR_{k}.json"), "--quiet")
            R[k] = json.load(open(p(f"RR_{k}.json")))["models"] if o.returncode == 0 else None
            notes[f"reimpl_{k}"] = "ok" if o.returncode == 0 else o.stderr.strip()[-200:]
            if k == "both" and o.returncode == 0:
                notes["reimpl_qa_dropped"] = json.load(open(p("RR_both.json")))["qa_dropped"]
        recheck = {}
        if wd["recheck_code"]:          # code labels must not move once QA is frozen (both analyzers)
            g, _, _ = frozen_confirm(tmp, p("code_confirm.csv"), mc, p("F_code.json"), [], p("FR_code2.json"))
            o = _run(RE, "confirm", "--scores", p("code_confirm.csv"), "--meta", mc, "--frozen", p("R_frozen.json"),
                     "--out", p("RR_code2.json"), "--quiet")
            r2 = json.load(open(p("RR_code2.json")))["models"]
            recheck = dict(frozen=all(g[m]["arms"][a]["label"] == F["code"][m]["arms"][a]["label"] and
                                      g[m]["arms"][a]["gamma"] == F["code"][m]["arms"][a]["gamma"] for m in MODELS for a in ARMS),
                           reimpl=all(r2[m]["scopes"]["code"][a]["label"] == R["code"][m]["scopes"]["code"][a]["label"] and
                                      r2[m]["scopes"]["code"][a]["fits"] == R["code"][m]["scopes"]["code"][a]["fits"]
                                      for m in MODELS for a in ARMS))
        return dict(world=name, seed=seed, rows=compare(F, FS, R), notes=notes, recheck=recheck)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- comparison
def _f_row(F, scope, m, a):
    run = F["both" if scope == "pooled" else scope] if F else None
    if run is None or run.get(m) is None:
        return None
    if run[m]["gates"] is None or scope in run[m].get("dropped", {}):
        return None                                            # ruling 16(a): no read for this model and domain
    row, ctl = run[m]["arms"][a], run[m]["controls"][a]
    s = row["sesoi"]
    ve = lambda r: r is not None and (r["ci95"][0] > 0 or r["ci95"][1] < 0) and abs(r["est"]) > s / 2
    g = row["gamma"]
    return dict(label=row["label"], sesoi=s, holm=row["holm_p"], controls=all(run[m]["controls"][b]["ok"] for b in ARMS),
                ctl=ctl, gates=run[m]["gates"], veto_F=ve(row["gamma_F"]), veto_R=ve(row["gamma_rerun"]), veto_arm=ve(row["gamma_arm_rerun"]),
                lin=dict(g=g["lin"]["est"], ci=g["lin"]["ci95"], p=g["lin"]["p"]),
                mono=dict(g=g["mono"]["est"], ci=g["mono"]["ci95"], p=g["mono"]["p"]),
                tasks=sorted(row["task_labels"]))


def _r_row(R, scope, m, a):
    run = R["both" if scope == "pooled" else scope]
    if run is None or m not in run or scope not in run[m]["scopes"]:
        return None
    c = run[m]["scopes"][scope][a]
    fl, fm = c["fits"]["linear"], c["fits"]["monotone"]
    return dict(label=c["label"], sesoi=c["SESOI"], holm=(c["p_holm"], c["p_holm_monotone"]), controls=c["controls_pass_all_arms"],
                ctl=c["controls"]["checks"], gates=c["gates_pass"], veto_F=c["vetoes"]["placebo"]["fires"],
                veto_R=c["vetoes"]["rerun_R"]["fires"], veto_arm=c["vetoes"]["rerun_arm"]["fires"],
                lin=dict(g=fl["gamma"], ci=fl["ci95"], p=fl["p"]), mono=dict(g=fm["gamma"], ci=fm["ci95"], p=fm["p"]),
                status=c["status"], tasks=sorted(c["tasks"]),
                task_sesoi={t: run[m]["scopes"][t][a]["SESOI"] for t in c["tasks"] if t in run[m]["scopes"]})


def compare(F, FS, R):
    out = []
    for m in MODELS:
        for sc in SCOPES:
            for a in ARMS:
                k = "both" if sc == "pooled" else sc
                f, r = _f_row(F, sc, m, a), _r_row(R, sc, m, a)
                fs = _f_row(FS, sc, m, a) if F[k] is None else f
                row = dict(model=m, scope=sc, arm=a, f=f["label"] if f else "refused", r=r["label"] if r else "absent",
                           f_split=fs["label"] if fs else "refused", r_tasks=r and r["tasks"], f_tasks=f and f["tasks"])
                if f and r and f["tasks"] == r["tasks"]:
                    row["num"] = {fit: dict(dg=abs(f[fit]["g"] - r[fit]["g"]),
                                            dci=max(abs(x - y) for x, y in zip(f[fit]["ci"], r[fit]["ci"])),
                                            dp=abs(f[fit]["p"] - r[fit]["p"])) for fit in ("lin", "mono")}
                    row["why"] = dict(sesoi=(f["sesoi"], r["sesoi"]), holm=(f["holm"], r["holm"]),
                                      controls=(f["controls"], r["controls"]), veto_F=(f["veto_F"], r["veto_F"]),
                                      veto_R=(f["veto_R"], r["veto_R"]), veto_arm=(f["veto_arm"], r["veto_arm"]),
                                      gates=(f["gates"] if isinstance(f["gates"], bool) else None, r["gates"]),
                                      ctl=(f["ctl"], r["ctl"]),
                                      task_sesoi=r["task_sesoi"],
                                      g=((f["lin"]["g"], f["mono"]["g"]), (r["lin"]["g"], r["mono"]["g"])),
                                      p=((f["lin"]["p"], f["mono"]["p"]), (r["lin"]["p"], r["mono"]["p"])))
                out.append(row)
    return out


NOREAD = ("refused", "absent", "uninformative")


def agree(row, key="f"):
    """Exact label match, or both sides give no read (frozen refused / reimpl uninformative or absent)."""
    return row[key] == row["r"] or (row[key] in NOREAD and row["r"] in NOREAD)


def cause(row):
    """Best-effort attribution of a label disagreement to an entry of src/indep/PAPER_C_AMBIGUITIES.md."""
    if row["f"] == "refused" and row["scope"] == "pooled" and row["r_tasks"] == ["code"]:
        return "A9/A22 (QA dropped: reimpl's pooled row = code; frozen refuses the combination)"
    if row["f"] == "refused":
        return ("A7 (frozen refuses the whole confirm file when any model's design gate failed; reimpl gates the label "
                "on the confirm block)" if row["r"] != "absent" else "")
    if row["r"] == "absent":
        return "A9/A22 (reimpl dropped QA; frozen read it)"
    if row["f_tasks"] != row["r_tasks"]:
        return f"A9/A22 (pooled holds {row['f_tasks']} in frozen, {row['r_tasks']} in reimpl)"
    w = row["why"]
    tags = []
    if w["veto_arm"][1] and not w["veto_F"][1] and not w["veto_R"][1]:
        tags.append("A11 (arm-vs-arm_rerun veto: reimpl only)")
    if w["veto_F"][0] != w["veto_F"][1] or w["veto_R"][0] != w["veto_R"][1]:
        tags.append("A10/A11 (veto differs)")
    if w["controls"][0] != w["controls"][1]:
        tags.append("A12/A14 (gating controls (a), (b) differ; (c) gates neither side)")
    if abs(w["sesoi"][0] - w["sesoi"][1]) > 1e-9:
        tags.append("A6 (pooled SESOI)")
    if row["scope"] == "pooled" and any(abs(v - w["sesoi"][0]) > 1e-9 for v in w["task_sesoi"].values()):
        tags.append("A6 (per-task SESOI inside the pooled row: frozen applies the combined SESOI, reimpl each task's own)")
    if not tags and "beyond margins" in (row["f"], row["r"]):
        tags.append("A5 (Holm: frozen max-p over fits, reimpl Holm per fit)")
    if row["num"]["mono"]["dci"] > TOL_G or row["num"]["mono"]["dp"] > TOL_P:
        tags.append("A2 (monotone-fit jackknife)")
    return "; ".join(tags) or "unexplained"


def a2_probe():
    """Isolates A2: frozen fit_mono (knots fixed from the full item) vs the reimpl's per-item fit, with its knots
    recomputed in each delete-one-wording refit (as shipped) and with them held at the full-item quartiles."""
    import paper_c_analyze as A
    sys.path.insert(0, os.path.join(ROOT, "src", "indep"))
    import paper_c_reimpl as P
    from scipy.optimize import nnls

    def fixed(x, y, c, knots):          # P._mono_one with the knots passed in (copied here, P is unchanged)
        cols = [np.minimum(x - knots[0], 0.0)] + [np.clip(x - lo, 0.0, hi - lo) for lo, hi in zip(knots[:-1], knots[1:])]
        B = np.column_stack(cols + [np.maximum(x - knots[-1], 0.0)])
        B = B[:, np.ptp(B, axis=0) > 0]
        F = np.column_stack([np.ones_like(x), c])
        Fp = np.linalg.pinv(F)
        if B.shape[1]:
            sl, _ = nnls(B - F @ (Fp @ B), y - F @ (Fp @ y), maxiter=1000)
            y = y - B @ sl
        return (Fp @ y)[1]

    v = S.task(np.random.default_rng(99), 12, D=6.0, delta=1.2, W=W, **dict(S.BF, s=0.5))
    x, y = v["x"], v["y"]
    gf = A.fit_mono(x, y, A._jack_weights(W))[1:].T                  # items x W delete-one gammas
    _, gr = P.fit_monotone(x, y)
    c = np.r_[np.zeros(W), np.ones(W)]
    gx = np.empty_like(gr)
    for i in range(x.shape[0]):
        xx, yy = x[i].ravel(), y[i].ravel()
        kn = np.unique(np.quantile(xx, [0.25, 0.5, 0.75]))
        for w in range(W):
            keep = np.ones(2 * W, bool)
            keep[[w, W + w]] = False
            gx[i, w] = fixed(xx[keep], yy[keep], c[keep], kn)
    return float(np.abs(gf - gr).max()), float(np.abs(gf - gx).max())


def short(c):
    ab = {"beyond margins": "beyond", "margins suffice": "suffice", "ambiguous": "ambig",
          "not separable from noise": "notsep", "uninformative": "uninf"}
    return ", ".join(f"{ab.get(k, k)}:{v}" for k, v in sorted(c.items()))


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--worlds", nargs="*", default=list(WORLDS))
    ap.add_argument("--json", default=os.path.join(ROOT, "results", "paper_c_fresh_coder_r4.json"))
    a = ap.parse_args(argv)
    t0 = time.time()
    import hashlib
    for f, h in PINS.items():
        got = hashlib.sha256(open(f, "rb").read()).hexdigest()
        assert got.startswith(h), f"{f}: sha {got[:8]} != pinned {h}"
    jobs = [(w, 7000 + 100 * list(WORLDS).index(w) + s) for w in a.worlds for s in range(a.seeds)]   # seed fixed per world
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, jobs))
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    print(f"Paper C fresh-coder comparison: {len(a.worlds)} worlds x {a.seeds} seeds, 3 models x 3 scopes x 2 arms; "
          f"tolerance gamma/CI {TOL_G} LD, p {TOL_P}\n")
    print("Labels per scope, counted over 3 models x 2 arms x seeds. 'agree' = same label, or neither side reads (frozen")
    print("refused / reimpl uninformative or absent). 'split' = agreement if the frozen file were split per model.")
    print("Labels: beyond / suffice (margins suffice) / ambig / notsep (not separable) / uninf / refused / absent.\n")
    print(f"{'world':22} {'scope':6} {'agree':>9} {'split':>7}  frozen | reimpl")
    worst = collections.defaultdict(float)
    dis = collections.Counter()
    for w in a.worlds:
        rs = [x for x in res if x["world"] == w]
        for sc in SCOPES:
            rows = [r for x in rs for r in x["rows"] if r["scope"] == sc]
            ag, sp = sum(agree(r) for r in rows), sum(agree(r, "f_split") for r in rows)
            cf = collections.Counter(r["f"] for r in rows)
            cr = collections.Counter(r["r"] for r in rows)
            print(f"{w:22} {sc:6} {ag:>4}/{len(rows):<4} {sp:>3}/{len(rows):<3}  {short(cf)} | {short(cr)}")
            for r in rows:
                if not agree(r):
                    dis[(w, sc, r["f"], r["r"], cause(r))] += 1
                if "num" in r and sc != "pooled":
                    for fit in ("lin", "mono"):
                        for k in ("dg", "dci", "dp"):
                            worst[(fit, k)] = max(worst[(fit, k)], r["num"][fit][k])
                if "num" in r and sc == "pooled":
                    for fit in ("lin", "mono"):
                        for k in ("dg", "dci", "dp"):
                            worst[("pooled " + fit, k)] = max(worst[("pooled " + fit, k)], r["num"][fit][k])
        rr = [r for x in rs for r in x["rows"] if "why" in r and r["scope"] != "pooled"]
        cnt = lambda k, side: sum(bool(r["why"][k][side]) for r in rr)
        print(f"{'':22} of {len(rr)} single-domain rows: controls fail F/R {sum(not r['why']['controls'][0] for r in rr)}/"
              f"{sum(not r['why']['controls'][1] for r in rr)}; placebo veto {cnt('veto_F', 0)}/{cnt('veto_F', 1)}; "
              f"R-rerun veto {cnt('veto_R', 0)}/{cnt('veto_R', 1)}; arm-rerun veto {cnt('veto_arm', 0)}/{cnt('veto_arm', 1)}; "
              f"(c) descriptive, within its bar {sum(bool(r['why']['ctl'][0]['c_kink']['within_bar']) for r in rr)}/"
              f"{sum(bool(r['why']['ctl'][1]['kink']) for r in rr)}")
        notes = collections.Counter(v for x in rs for k, v in x["notes"].items() if v != "ok" and v is not True and v is not False)
        for v, n in notes.items():
            print(f"{'':22} note x{n}: {v}")
        qd = collections.Counter(x["notes"].get("reimpl_qa_dropped") for x in rs)
        if any(qd):
            print(f"{'':22} reimpl qa_dropped: {dict(qd)}")
        if any(x["recheck"] for x in rs):
            print(f"{'':22} code result unchanged after the QA freeze: frozen {all(x['recheck']['frozen'] for x in rs)}, "
                  f"reimpl {all(x['recheck']['reimpl'] for x in rs)}")
    print("\nDisagreements (world, scope, frozen -> reimpl, traced cause): count")
    print("  (QA-drop and refusal rows where neither side reads count as agreement and are not listed)")
    for k, n in sorted(dis.items()):
        print(f"  {k[0]:22} {k[1]:6} {k[2]!r:28} -> {k[3]!r:28} {k[4]}: {n}")
    print("\nLargest numeric differences where both produced a row (labels of record = code, qa; pooled separate):")
    for (fit, k), v in sorted(worst.items()):
        tol = TOL_P if k == "dp" else TOL_G
        print(f"  {fit:12} {k:4} {v:.2e}  {'within' if v <= tol else 'OUTSIDE'} tolerance {tol}")
    d_ship, d_fixed = a2_probe()
    print(f"\nA2 isolation (12 items, D = 6, s = 0.5; delete-one-wording monotone gammas): frozen vs reimpl (ruling 16c edit) "
          f"max |diff| {d_ship:.2e}; vs a copy of its refit with knots held at the full-item quartiles {d_fixed:.2e}")
    print(f"\n{time.time() - t0:.0f} s; per-row detail in {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
