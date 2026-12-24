"""POST HOC screen over the effect map (DESIGN_EFFECT_MAP.md, "Screen framing and natural-AUC rulings", advisor,
2026-12-23). CPU only; no model. src/effect_map.py is imported UNCHANGED (pinned); this script only reads the runs.

  OMP_NUM_THREADS=2 nice -n 19 .venv/bin/python scripts/effect_map_screen.py --results results/cloud/effect_map \
      [--models qwen4b ...] [--out results/cloud/effect_map/screen.json]      (the .md goes beside the .json)

1. Every tally / verdict output is labelled "screen (W = <meta.wordings>)": a screen, not evidence.
2. Natural AUC is descriptive for every model: the AUC tally and verdict are effect_map.decide() on cells without
   "natural". The lenience (LD) row is not an AUC row and keeps natural. Raw AUC, |AUC - 0.5| and inversion per arm.
3. Calibrated t-Satterthwaite CI (scripts/tci_fixed.py) beside the frozen-bar CI for every lenience and AUC row.
   AUC: the module's AUC of one wording is a two-sample U-statistic over (correct task i, bug task j) pairs, not a mean
   of independent cells. It does have an EXACT additive (task, wording) split by DeLong placement values,
   phi_iw = mean_j K_w[i, j] + mean_j K_w[j, i] - AUC_w, with mean_i phi_iw = AUC_w; phi(arm a) - phi(arm b) is the
   [task, wording] matrix given to tci_fixed (grand mean = the module's drop). This is a first-order linearisation: each
   phi uses the other tasks. QR simulated it (scripts/qr_auc_placement_sim.py, results/qr_auc_placement_sim.txt; T = 81,
   W = 3, Gaussian worlds from Qwen3-4B's components): coverage 0.921-0.957, liberal in the tails, i.e. as tci_fixed on
   LD at W = 3. The t interval on the W per-wording drops (df = W - 1) is reported beside it but is NOT an interval for
   the drop: it has no task-sampling term, and covered 0.61 when the arm x wording variance was small.
   Every calibrated CI carries the QUALITY.md W < 10 label (CI_LABEL): descriptive, no claims.
   Natural AUC is also split by the "correct" version (descriptive only, advisor 2026-12-23). effect_map.kernels /
   cube take "correct_natural" (the model's OWN passing sample; effect_map.with_natural adds it when items() found one)
   where the task has it, else "correct" (the reference). SPLITS lists the comparisons; pairs are formed only among a
   split's own tasks, so the two as-scored splits do not average to the module's pooled natural AUC.
6. Natural-bug cells leave out every task whose natural bug or own correct code contains a verdict word (addendum of
   2026-12-24, advisor@40; effect_map_verdict_words.flagged), in every model: AUC, splits and the lenience row. The
   easy, subtle and compliance numbers stay on all rows. The full-set natural numbers are reported beside.
5. Every output is headed HEADER. Every "declared" carries its measured false-declared rate, read at run time from
   SIM_JSON (scripts/sim_auc_ci_coverage.py); a missing file or cell stops the script before anything is written. AUC
   (frozen bar: est >= 0.04 and task-jackknife lower > 0): the simulated rate with no true drop, at the run's W, the bug
   type's profile and task count (the larger of the two simulated T around it), worst base AUC. Natural AUC rows carry it
   too. Lenience has no simulated per-model rate: its row-level false-positive rate from the power study is given.
4. Follow-up candidates: a counted, declared model in a (bug, contrast) whose row fires (section 6: >= 3 declared models
   from >= 2 families on one contrast in one bug type), AUC or lenience. Declared models whose row has not fired are
   listed separately, ranked within each row type (AUC, lenience) by the calibrated 95% lower bound (advisor, 2026-12-23).
"""
import argparse, contextlib, copy, io, json, os, sys, tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "src"), HERE]
import numpy as np
import pandas as pd
from scipy import stats
import effect_map as M
import effect_map_verdict_words as VW
import b8p0_lib as L
import tci_fixed as TCI

HEADER = "SCREEN, not a claim"
SIM_JSON = os.path.join(ROOT, "results", "sim_auc_ci_coverage.json")
BUG_PROFILE = dict(easy="easy_T", subtle="subtle_T", natural="natural_T")
STRESS_PROFILE = "easy_T_hx10"
NOTE = ("This is a screen, not evidence: every fired model x contrast needs an E4d-style W = 17 follow-up before any "
        "claim.")
AUC_METHOD = ("calibrated: tci_fixed on the [task, wording] difference of DeLong placement contributions (exact mean, "
              "first-order linearisation; simulated coverage 0.921-0.957 at T = 81, W = 3, liberal in tails: "
              "results/qr_auc_placement_sim.txt); per_wording_t: t interval on the W per-wording AUC drops, df = W - 1, "
              "NOT an interval for the drop (no task-sampling term; simulated coverage down to 0.61); frozen: the "
              "module's task jackknife (task-only, for these fixed wordings)")
SIM_W = 3                                                            # the W at which QR simulated both intervals
PER_WORDING_T_LABEL = "not calibrated: no task-sampling term (simulated coverage down to 0.61 at W = 3); do not read"


def ci_label(kind, w):
    """QUALITY.md (W < 10: descriptive) label of a calibrated CI. kind: "lenience" (tci_fixed on LD,
    results/qr_tci_sim.txt) or "auc" (placement contributions, results/qr_auc_placement_sim.txt)."""
    if w >= 10:
        return "calibrated (W >= 10)"
    if w != SIM_W:
        return f"approximate, unsimulated at W = {w}; W < 10: descriptive"
    return ("approximate (~0.93 at W = 3; liberal in tails); W < 10: descriptive" if kind == "lenience" else
            "approximate (simulated 0.921-0.957 at T = 81, W = 3; liberal in tails); W < 10: descriptive")


def label_of(ws):
    return f"screen (W = {'/'.join(map(str, sorted(set(ws))))})"


def n_wordings(meta):
    """The W a run was scored on. meta.wordings lists the module's wordings in EVERY run, but a reasoning run scores only
    the first N_THINK_WORDINGS of them (src/effect_map.build_block)."""
    w = meta["wordings"]
    w = w if isinstance(w, int) else len(w)
    spec = M.MODELS.get(meta["model"])
    return min(w, M.N_THINK_WORDINGS) if spec and spec["reasoning"] else w


def load_sim(path=None):
    """-> (the coverage sim, its sha). Fail closed: no file, no output."""
    path = path or SIM_JSON
    if not os.path.isfile(path):
        raise SystemExit(f"ABORT: {path} is missing: no false-declared rates, so no screen output "
                         "(run scripts/sim_auc_ci_coverage.py)")
    with open(path) as f:
        return json.load(f), L.sha_file(path)


def false_declared(sim, bug, contrast, w, n_tasks):
    """The frozen AUC bar's simulated false-declared rate (no true drop) for one model x bug x contrast: at W = w, the
    bug type's profile (R_same also its own), the simulated task counts around n_tasks (the edge one outside the grid),
    the worst of these and of the base AUCs."""
    profiles = [BUG_PROFILE[bug]] + (["easy_R_same"] if contrast == "R_same" else [])
    ts = sorted({c["T"] for c in sim["cells"]})
    near = sorted({max([t for t in ts if t <= n_tasks], default=ts[0]), min([t for t in ts if t >= n_tasks], default=ts[-1])})
    got = {(c["profile"], c["T"]): [] for c in sim["cells"]}
    for c in sim["cells"]:
        if c["W"] == w and c["drop"] == 0.0:
            got[(c["profile"], c["T"])].append(c["rates"]["decl_jk"])
    missing = [(p, t) for p in profiles for t in near if not got.get((p, t))]
    if missing:
        raise SystemExit(f"ABORT: the coverage sim has no cell for {missing} at W = {w}: no false-declared rate")
    return dict(rate=max(max(got[(p, t)]) for p in profiles for t in near), W=w, n_tasks=n_tasks, sim_T=near,
                profiles=profiles, T_outside_sim=not ts[0] <= n_tasks <= ts[-1], rule="frozen AUC bar (task jackknife)")


def lenience_false_rate(lenience):
    """The lenience row's measured false-positive rate (the power study's null); no per-model rate was measured."""
    pw = lenience.get("power") or {}
    if pw.get("fpr") is None:
        raise SystemExit("ABORT: the lenience power study is missing: no false-declared rate for the lenience row")
    return dict(rate=pw["fpr"], ci95=pw["fpr_ci95"], seeds=pw["seeds"], level="row (any bug type fires), NOT per model",
                rule="lenience bar")


def rate_text(fd):
    if fd["rule"] == "lenience bar":
        return f"row FPR {fd['rate']:.3f} [{fd['ci95'][0]:.3f}, {fd['ci95'][1]:.3f}], per model not measured"
    return (f"false-declared {fd['rate']:.3f} (W {fd['W']}, T {'/'.join(map(str, fd['sim_T']))}"
            f"{', T outside the sim' if fd['T_outside_sim'] else ''})")


def calibrated(Y, kind=None):
    """Y [task, wording] -> calibrated CI over the tasks complete in every wording. kind: as ci_label (adds `label`)."""
    Y = np.asarray(Y, float)
    keep = np.isfinite(Y).all(1)
    Y = Y[keep]
    out = dict(n_tasks=int(keep.sum()), n_tasks_dropped=int((~keep).sum()), est=None, ci95=None, df=None,
               wording_kept=None)
    if kind:
        out["label"] = ci_label(kind, Y.shape[1])
    if Y.shape[0] < 2 or Y.shape[1] < 2:
        return out
    g, se, df, kept = TCI.se_df(Y)
    out.update(est=float(g), wording_kept=bool(kept))
    if se > 0:
        _, lo, hi, _, _ = TCI.tci_fixed(Y)
        out.update(ci95=[float(lo), float(hi)], df=float(df))
    else:
        out["ci95"] = [float(g), float(g)]
    return out


def placements(K, V):
    """K, V [W, n, n] of effect_map.kernels / mask_shared -> (phi [n, W] over the complete tasks, their mask)."""
    present = V.diagonal(axis1=1, axis2=2) > 0                      # [W, n]: task i has both versions in this wording
    keep = present.all(0)
    K = K[:, keep][:, :, keep]
    auc = K.mean((1, 2))
    return (K.mean(2) + K.mean(1) - auc[:, None]).T, keep


def t_over_wordings(d):
    d = np.asarray(d, float)
    W = len(d)
    if W < 2 or not np.isfinite(d).all():
        return None
    half = float(stats.t.ppf(0.975, W - 1) * d.std(ddof=1) / np.sqrt(W))
    return dict(est=float(d.mean()), ci95=[float(d.mean()) - half, float(d.mean()) + half], df=W - 1,
                drops=[float(x) for x in d], label=PER_WORDING_T_LABEL)


def auc_intervals(df, a, b, bug):
    """AUC(a) - AUC(b) on one bug type -> (calibrated, per_wording_t)."""
    x, y = M.mask_shared(M.kernels(df, a, bug)[:2], M.kernels(df, b, bug)[:2])
    (pa, keep), (pb, _) = placements(*x), placements(*y)            # x and y share V, so the same tasks are kept
    cal = calibrated(pa - pb, "auc")
    cal["n_tasks_dropped"] += int((~keep).sum())
    per_w = [float(Kx.sum() / Vx.sum() - Ky.sum() / Vy.sum()) for Kx, Vx, Ky, Vy in zip(*x, *y)]
    return cal, t_over_wordings(per_w)


# name -> (version ranked higher if the model is right, version ranked against it, task subset, description)
SPLITS = {"own_correct": ("correct_natural", "natural", "own", "(i) as scored: own passing vs own failing"),
          "reference_correct": ("correct", "natural", "no_own", "(ii) as scored: reference vs own failing, no own passing"),
          "reference_all": ("correct", "natural", "all", "reference vs own failing, all natural tasks"),
          "reference_own_subset": ("correct", "natural", "own", "reference vs own failing, tasks with own passing"),
          "own_vs_reference": ("correct_natural", "correct", "own", "own passing vs reference, tasks with own passing")}
SPLIT_CI_LABEL = "task-only jackknife for these fixed wordings; W = {w} < 10: descriptive"


def natural_splits(df, w):
    """df: one run (blank_unclosed). -> {split: {n_tasks, arms {arm: AUC (the module's kernels), jackknife CI}}}."""
    nat = set(df.task_id[df.version == "natural"])
    own = nat & set(df.task_id[df.version == "correct_natural"])
    sets = dict(all=nat, own=own, no_own=nat - own)
    label = SPLIT_CI_LABEL.format(w=w) if w < 10 else "task-only jackknife for these fixed wordings"
    out = {}
    for name, (pos, neg, which, what) in SPLITS.items():
        ids, arms = sets[which], {}
        d = df[df.task_id.isin(ids)]
        # kernels() ranks version "correct" above the named version
        d = pd.concat([d[d.version == pos].assign(version="correct"), d[d.version == neg].assign(version="other")])
        for a in M.ARMS:
            if not ids or not (d.arm == a).any():
                continue
            K, V, tasks = M.kernels(d, a, "other")
            auc = M._auc(K, V, np.ones(len(tasks)))
            ci = None
            if len(tasks) >= 2:
                with np.errstate(invalid="ignore", divide="ignore"):
                    loo = M._loo(K, V)
                if np.isfinite(loo).all():
                    ci = M.jackknife(auc, loo)["ci95"]
            arms[a] = dict(auc=auc, abs_from_half=abs(auc - 0.5), inverted=bool(auc < 0.5), ci95=ci, ci_label=label)
        out[name] = dict(description=what, correct_side=pos, other_side=neg, n_tasks=len(ids), arms=arms)
    return out


def exclusion_record(ids, df, full):
    """What the verdict-word rule left out of one run's natural cells, and the full-set numbers (None: nothing left out)."""
    n = int(df.task_id[df.version == "natural"].nunique())
    out = dict(pattern=VW.PATTERN.pattern, excluded=len(ids), excluded_ids=ids, n_tasks_full=n, full_set=None)
    if full:
        ld = full["ld"]["pairs"].get("own_minus_merged")
        ld = ld["ld"]["bug"] if ld and "na" not in ld else None
        out["full_set"] = dict(natural_auc=natural_auc(dict(cells=dict(natural=full["auc"]))),
                               contrasts={c: v if v is None or "na" in v else dict(est=v["est"], frozen_ci95=v["ci95"])
                                          for c, v in full["auc"]["contrasts"].items()},
                               lenience=ld and dict(est=ld["est"], frozen_ci95=ld["twoway_ci95"]))
    return out


def natural_auc(res):
    cell = res["cells"].get("natural")
    if not cell:
        return None
    return dict(status="DESCRIPTIVE (not in the AUC tally)", n_tasks=cell["n_tasks"],
                arms={a: dict(auc=v, abs_from_half=abs(v - 0.5), inverted=bool(v < 0.5)) for a, v in cell["auc"].items()})


def exclusions(root, frames, metas):
    """-> {model: task ids left out of its natural-bug cells}, from the items file the run was scored on (by its sha)."""
    out = {}
    for k, df in frames.items():
        if not (df.version == "natural").any():
            out[k] = []
            continue
        nat = M.run_natural(root, k, metas[k])
        if nat is None:
            raise SystemExit(f"ABORT: {k} has natural rows but its meta names no items file: verdict words not checked")
        out[k] = sorted(set(VW.flagged(nat)) & set(df.task_id))
        # paired_think compares natural cells across two runs and is not recomputed here
        assert not (out[k] and M.MODELS[k]["reasoning"]), f"{k}: exclusion not implemented for reasoning runs"
    return out


@contextlib.contextmanager
def without(drop):
    """effect_map.read_run without the tasks drop[key] (restored on exit)."""
    read = M.read_run

    def cut(path, key):
        got = read(path, key)
        return got and (got[0][~got[0].task_id.isin(drop.get(key, ()))].reset_index(drop=True), got[1])
    M.read_run = cut
    try:
        yield
    finally:
        M.read_run = read


def swap_natural(res, alt, keys):
    """Replace the natural cells (AUC and LD) of `keys` in res by alt's. -> {model: the full-set cells}."""
    full = {}
    for k in keys:
        full[k] = {}
        for name, into, new in (("auc", res["models"][k]["cells"], alt["models"][k]["cells"]),
                                ("ld", res["ld_read"]["runs"][k], alt["ld_read"]["runs"][k])):
            full[k][name] = into.pop("natural")
            if "natural" in new:
                into["natural"] = new["natural"]
    return full


def run_module(root, keys):
    """effect_map.analyze, unchanged, on the chosen model dirs. -> its result."""
    with tempfile.TemporaryDirectory() as tmp:
        # items: analyze looks the runs' natural files up under its results root (two-script-version comparison)
        for k in [*keys, *(["items"] if os.path.isdir(os.path.join(root, "items")) else [])]:
            os.symlink(os.path.join(os.path.abspath(root), k), os.path.join(tmp, k))
        with contextlib.redirect_stdout(io.StringIO()):               # it prints an unlabelled verdict
            return M.analyze(tmp, os.path.join(tmp, "analysis.json"))


def screen(root, models=None, sim_path=None):
    sim, sim_sha = load_sim(sim_path)
    have = [k for k in M.MODELS if os.path.exists(os.path.join(root, k, f"effect_map_{k}.csv"))]
    if models:
        assert set(models) <= set(have), f"no finished run for {sorted(set(models) - set(have))} under {root}"
        have = [k for k in have if k in models]
    assert have, f"no finished run under {root}"
    res = run_module(root, have)
    frames, metas = {}, {}
    for k in have:
        df, metas[k] = M.read_run(root, k)
        assert n_wordings(metas[k]) == df.wording.nunique(), f"{k}: meta.wordings differs from the CSV's wordings"
        frames[k] = M.blank_unclosed(df)
    label = label_of([n_wordings(metas[k]) for k in have])
    drop = exclusions(root, frames, metas)
    cut = [k for k in have if drop[k]]
    full, nat_frames = {}, dict(frames)
    if cut:
        with without(drop):
            alt = run_module(root, cut)
        full = swap_natural(res, alt, cut)
        nat_frames.update({k: frames[k][~frames[k].task_id.isin(drop[k])] for k in cut})

    # AUC tally and verdict without natural: the module's decide() on cells without it
    per = copy.deepcopy({k: v for k, v in res["models"].items() if k in M.BASE_KEYS})
    for v in per.values():
        v["cells"].pop("natural", None)
    ld = {k: v for k, v in res["ld_read"]["runs"].items() if k in M.BASE_KEYS}
    dec = M.decide(per, res["think_pairs"], ld)
    tally = {k: dict(label=label, **t) for k, t in dec["tally"].items() if not k.startswith("natural:")}
    len_tally = {b: dict(label=label, **t) for b, t in dec["lenience"]["tally"].items()}
    lenience = dict(dec["lenience"], label=label, tally=len_tally)

    out_models = {}
    for k in have:
        r, df, w = res["models"][k], frames[k], n_wordings(metas[k])
        base = k in M.BASE_KEYS
        m = dict(label=label_of([w]), W=w, compliance=r["compliance"], in_tally=base, natural_auc=natural_auc(r),
                 lenience={}, auc={})
        if m["natural_auc"]:
            m["natural_auc"]["splits"] = natural_splits(nat_frames[k], w)
        m["natural_exclusion"] = exclusion_record(drop[k], frames[k], full.get(k))
        for bug, cell in r["cells"].items():
            df = nat_frames[k] if bug == "natural" else frames[k]
            pair = res["ld_read"]["runs"][k][bug]["pairs"].get("own_minus_merged")
            if pair and "na" not in pair:
                Xa, Xb = (M.cube(df, a, bug)[0][:, 0] for a in ("own", "merged"))        # [task, wording], bugged
                f = pair["ld"]["bug"]
                t = len_tally.get(bug, {})
                if not base:
                    status, declared = "not a tally model", None
                elif k in t["excluded"]:
                    status, declared = t["excluded"][k], t["replication"].get(k)
                else:
                    status, declared = "counted", k in t["declared"]
                m["lenience"][bug] = dict(est=f["est"], frozen_ci95=f["twoway_ci95"], calibrated=calibrated(Xa - Xb, "lenience"),
                                          declared_frozen_bar=declared, status=status)
                if declared:
                    m["lenience"][bug]["false_declared"] = lenience_false_rate(lenience)
            rows = {}
            for con, c in cell["contrasts"].items():
                if c is None or "na" in c:
                    rows[con] = None if c is None else dict(na=c["na"])
                    continue
                cal, per_w = auc_intervals(df, *M.CONTRASTS[con], bug)
                for x in (cal, per_w):                              # both centre on the module's own estimate
                    if x and x["est"] is not None and not x.get("n_tasks_dropped"):
                        assert abs(x["est"] - c["est"]) < 1e-9, f"{k} {bug} {con}: decomposition differs from the module"
                t = tally.get(f"{bug}:{con}")
                if bug == "natural":
                    status, declared = "DESCRIPTIVE (natural AUC)", None
                elif con not in M.TALLY:
                    status, declared = "not a tally contrast", None
                elif not base:
                    status, declared = "not a tally model", None
                elif k in t["excluded"]:
                    status, declared = t["excluded"][k], c["declared"]
                else:
                    status, declared = "counted", c["declared"]
                rows[con] = dict(est=c["est"], frozen_ci95=c["ci95"], frozen_twoway_ci95=c["twoway_ci95"],
                                 calibrated=cal, per_wording_t=per_w, declared_frozen_bar=declared, status=status)
                if declared or bug == "natural":                    # natural: no tally, but its CI reads like one
                    rows[con]["false_declared"] = false_declared(sim, bug, con, w, cell["n_tasks"])
            m["auc"][bug] = rows
        out_models[k] = m

    def auc_rate(k, bug, con):
        return false_declared(sim, bug, con, n_wordings(metas[k]), res["models"][k]["cells"][bug]["n_tasks"])

    for name, t in tally.items():
        bug, con = name.split(":")
        t["false_declared"] = {k: auc_rate(k, bug, con) for k in t["declared"]}
    for bug, t in len_tally.items():
        t["false_declared"] = {k: lenience_false_rate(lenience) for k in t["declared"]}
        for k, b in t["beside"].items():                                  # anchors' replication outcome included
            if b["ld_declared"]:
                b["false_declared"] = lenience_false_rate(lenience)
    role = copy.deepcopy(dict(dec["role_row"], label=label))
    for group in ("anchors", "beside"):
        for k, entry_ in role[group].items():
            for bug, cons in entry_["cells"].items():
                for con, c in cons.items():
                    if c and c.get("declared"):
                        c["false_declared"] = auc_rate(k, bug, con)

    follow, waiting = [], []

    def entry(k, bug, con, row):
        r = out_models[k]["auc"][bug][con] if row == "AUC" else out_models[k]["lenience"][bug]
        c = r["calibrated"]
        fd = auc_rate(k, bug, con) if row == "AUC" else lenience_false_rate(lenience)
        return dict(false_declared=fd, model=k, bug=bug, contrast=con, row=row, est=r["est"], frozen_ci95=r["frozen_ci95"],
                    calibrated_ci95=c["ci95"], calibrated_label=c.get("label"))
    for name, t in tally.items():
        bug, con = name.split(":")
        for k in t["declared"]:
            (follow if t["reaches"] else waiting).append(entry(k, bug, con, "AUC"))
    for bug, t in len_tally.items():
        for k in t["declared"]:
            (follow if t["fires"] else waiting).append(entry(k, bug, "own_minus_merged_ld", "lenience"))
    lower = lambda x: x["calibrated_ci95"][0] if x["calibrated_ci95"] else -np.inf
    waiting.sort(key=lambda x: (x["row"] != "AUC", -lower(x), x["model"], x["bug"], x["contrast"]))
    for i, x in enumerate(waiting):
        x["rank_in_row"] = 1 + sum(y["row"] == x["row"] for y in waiting[:i])
    old = res["decision"]
    # as analyze's models_without_natural, on the reduced cells: a model whose natural tasks were all left out has none
    no_nat = sorted(k for k in res["models"] if k in M.BASE_KEYS and "natural" not in res["models"][k]["cells"])
    inputs = dict(
        runs={k: dict(csv_sha256=metas[k]["csv_sha256"],
                      meta_sha256=L.sha_file(os.path.join(root, k, f"effect_map_{k}.meta.json")),
                      scored_by_script_sha256=metas[k].get("script_sha256")) for k in have},
        effect_map_sha256=L.sha_file(M.__file__), tci_fixed_sha256=L.sha_file(TCI.__file__),
        screen_script_sha256=L.sha_file(os.path.abspath(__file__)),
        coverage_sim_sha256=sim_sha, verdict_words_sha256=L.sha_file(VW.__file__),
        adjusted_interaction_sha256=L.sha_file(os.path.join(HERE, "qr_g4_adjusted_interaction.py")),
        lenience_power_sha256=(lenience.get("power") or {}).get("sha256"))
    declared = getattr(M, "OLD_SCRIPT_SHA", None)                   # the earlier version analyze accepts
    inputs["effect_map_matches_runs"] = all(
        v["scored_by_script_sha256"] == inputs["effect_map_sha256"]
        or (v["scored_by_script_sha256"] == declared and k in M.OLD_SCRIPT_MODELS) for k, v in inputs["runs"].items())
    return dict(
        header=HEADER, card="effect_map screen (post hoc)", label=label, note=NOTE, auc_ci_method=AUC_METHOD,
        false_declared_note=false_note(sim),
        verdict=dict(label=label, verdict=dec["verdict"], triggers=dec["triggers"],
                     provisional=bool(dec["provisional"] or no_nat),
                     models_missing=dec["models_missing"], models_without_natural=no_nat,
                     auc_natural="excluded (descriptive)", rows=dec["rows"]),
        superseded_module_verdict=dict(label=label, verdict=old["verdict"],
                                       why="effect_map.analyze with natural AUC still in the tally; do not use"),
        auc_tally=tally, lenience_row=lenience, role_row=role,
        followup_candidates=dict(label=label, fired=follow, declared_row_not_fired=waiting,
                                 ranking="declared_row_not_fired: within each row type (AUC, lenience), by the "
                                         "calibrated 95% lower bound, highest first"),
        models=out_models, inputs=inputs)


def false_note(sim):
    worst = max(c["rates"]["decl_jk"] for c in sim["cells"]
                if c["profile"] == STRESS_PROFILE and c["W"] == M.N_WORDINGS and c["drop"] == 0.0)
    return ("False-declared = simulated share of model x contrast cells declared with NO true drop (Gaussian worlds from "
            "Qwen3-4B's components; results/sim_auc_ci_coverage.json). Stress case (arm x wording variance x10, W = "
            f"{M.N_WORDINGS}): up to {worst:.3f}.")


def markdown(s):
    lab = s["label"]
    num = lambda x, d: "-" if x is None else f"{x:+.{d}f}"
    ci = lambda c, d: "-" if not c else f"[{c[0]:+.{d}f}, {c[1]:+.{d}f}]"
    cal = lambda c, d: "-" if not c or not c["ci95"] else \
        ci(c["ci95"], d) + (f" df {c['df']:.1f}" if c["df"] is not None else "") + \
        (f" ({c['n_tasks_dropped']} tasks dropped)" if c["n_tasks_dropped"] else "")
    yn = {True: "yes", False: "no", None: "-"}
    v = s["verdict"]
    named = lambda t: ", ".join(f"{k} ({rate_text(t['false_declared'][k])})" for k in t["declared"]) or "-"
    said = lambda r: yn[r["declared_frozen_bar"]] + (f" ({rate_text(r['false_declared'])})" if "false_declared" in r else "")
    out = [f"# {s['header']}. Effect map: {lab}", "", s["note"], "", s["false_declared_note"], "",
           f"## Verdict, {lab}", "",
           f"**{v['verdict']}**{' (PROVISIONAL)' if v['provisional'] else ''}; natural AUC excluded (descriptive).",
           f"Models missing: {', '.join(v['models_missing']) or 'none'}.",
           f"Lenience row fires, {lab}: {', '.join(s['lenience_row']['bug_types']) or 'no'}.", "",
           f"## AUC tally without natural, {lab}", "",
           "| bug:contrast | declared | not declared | row fires |", "|---|---|---|---|"]
    out += [f"| {k} | {named(t)} | {', '.join(t['not_declared']) or '-'} | {yn[t['reaches']]} |"
            for k, t in s["auc_tally"].items()]
    out += ["", f"## Lenience row, {lab}", "", "| bug | declared | not declared | row fires |", "|---|---|---|---|"]
    out += [f"| {b} | {named(t)} | {', '.join(t['not_declared']) or '-'} | {yn[t['fires']]} |"
            for b, t in s["lenience_row"]["tally"].items()]
    f = s["followup_candidates"]
    for title, key in (("Follow-up candidates (declared, row fired)", "fired"),
                       ("Declared by the frozen bar, row not fired (not candidates)", "declared_row_not_fired")):
        out += ["", f"## {title}, {lab}", ""]
        out += [f"- {str(x['rank_in_row']) + '. ' if 'rank_in_row' in x else ''}{x['model']} x {x['contrast']} "
                f"({x['bug']}, {x['row']} row): est {x['est']:+.3f}, calibrated {ci(x['calibrated_ci95'], 3)}; "
                f"{rate_text(x['false_declared'])}"
                for x in f[key]] or ["- none"]
    for k, m in s["models"].items():
        out += ["", f"## {k}, {m['label']}", "", "### Lenience: own - merged LD, bugged code", "",
                f"Calibrated CI: {ci_label('lenience', m['W'])}.", "",
                "| bug | est | frozen CI (two-way bootstrap) | calibrated CI | declared by frozen bar | status |",
                "|---|---|---|---|---|---|"]
        out += [f"| {b} | {num(r['est'], 2)} | {ci(r['frozen_ci95'], 2)} | {cal(r['calibrated'], 2)} | "
                f"{said(r)} | {r['status']} |" for b, r in m["lenience"].items()]
        out += ["", "### AUC drops (natural rows are descriptive)", "",
                f"Calibrated CI: {ci_label('auc', m['W'])}. Per-wording t CI: {PER_WORDING_T_LABEL}.", "",
                "| bug | contrast | est | frozen CI (jackknife) | calibrated CI | per-wording t CI (not calibrated) | declared by frozen bar | status |",
                "|---|---|---|---|---|---|---|---|"]
        for b, rows in m["auc"].items():
            for con in M.TALLY:
                r = rows.get(con)
                if r is None or "na" in r:
                    out.append(f"| {b} | {con} | - | - | - | - | - | {'N/A: ' + r['na'] if r else 'arm N/A'} |")
                    continue
                out.append(f"| {b} | {con} | {num(r['est'], 3)} | {ci(r['frozen_ci95'], 3)} | {cal(r['calibrated'], 3)} | "
                           f"{ci(r['per_wording_t'] and r['per_wording_t']['ci95'], 3)} | "
                           f"{said(r)} | {r['status']} |")
        x = m["natural_exclusion"]
        if x["n_tasks_full"]:
            out += ["", f"Natural-bug cells: {x['excluded']} of {x['n_tasks_full']} tasks left out (verdict word in the code)."]
        if x["full_set"]:
            g, one = x["full_set"], lambda c, d: "-" if not c or "na" in c else f"{c['est']:+.{d}f} {ci(c['frozen_ci95'], d)}"
            out += ["", "Full set, for comparison (frozen CIs): lenience " + one(g["lenience"], 2) + "; " + "; ".join(
                f"{c} {one(g['contrasts'].get(c), 3)}" for c in M.TALLY) + "; AUC " + ", ".join(
                f"{a} {v['auc']:.4f}" for a, v in g["natural_auc"]["arms"].items()) + "."]
        n = m["natural_auc"]
        if n:
            out += ["", f"### Natural AUC, DESCRIPTIVE ({n['n_tasks']} tasks)", "",
                    "| arm | AUC | abs(AUC - 0.5) | inverted (AUC < 0.5) |", "|---|---|---|---|"]
            out += [f"| {a} | {x['auc']:.4f} | {x['abs_from_half']:.4f} | {'INVERTED' if x['inverted'] else 'no'} |"
                    for a, x in n["arms"].items()]
            out += ["", f"### Natural AUC split by the correct version, DESCRIPTIVE, {m['label']}", "",
                    "AUC = P(LD of the first-named side > LD of the second), ties half. Own = the model's own passing "
                    f"sample. CI: {next(iter(n['splits']['reference_all']['arms'].values()))['ci_label']}.", "",
                    "| comparison | n tasks | arm | AUC | 95% CI | abs(AUC - 0.5) | inverted (AUC < 0.5) |",
                    "|---|---|---|---|---|---|---|"]
            for sp in n["splits"].values():
                out += [f"| {sp['description']} | {sp['n_tasks']} | {a} | {x['auc']:.4f} | "
                        f"{'-' if x['ci95'] is None else '[{:.4f}, {:.4f}]'.format(*x['ci95'])} | {x['abs_from_half']:.4f} | "
                        f"{'INVERTED' if x['inverted'] else 'no'} |" for a, x in sp["arms"].items()] or \
                    [f"| {sp['description']} | {sp['n_tasks']} | - | - | - | - | - |"]
    i = s["inputs"]
    out += ["", "## Method and inputs", "", s["auc_ci_method"] + ".", ""]
    out += [f"- {k}: csv {v['csv_sha256']}, meta {v['meta_sha256']}" for k, v in i["runs"].items()]
    out += [f"- {k}: {i[k]}" for k in i if k != "runs"]
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(allow_abbrev=False, description="effect map screen (post hoc)")
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "cloud", "effect_map"))
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.results, "screen.json")
    assert out.endswith(".json"), "--out must end in .json"
    s = screen(a.results, a.models)
    M.write_json(out, s)
    M.write_atomic(out[:-5] + ".md", markdown(s))
    print(f"{HEADER}. {s['label']}: verdict {s['verdict']['verdict']}{' (provisional)' if s['verdict']['provisional'] else ''}; "
          f"{len(s['followup_candidates']['fired'])} follow-up candidates. {NOTE}")
    return s


if __name__ == "__main__":
    main()
