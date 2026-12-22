"""PREREG_P1_AUDIT Amendment 21 item 2: blinded planted control on one fp32 P1 CSV, through both analyzers.

Usage: .venv/bin/python scripts/p1_rung1_check.py --csv results/behavior_p1audit_8b_fp32.csv [--model 8b] --json OUT.json

TWO MODES (--mode). "wiring" (default) is A21 item 2 as amended by the A21 notes, renamed "wiring check" by A24; it is
described from here to "SHAM MODE". "sham" is the sham-contrast control of A26 (which replaces A24), described there.

ROWS PLANTED. The "Sys" rows: the verdict rows of the pipeline-system arm, block == "sys" (equivalently sender == "Sys" among
verdict rows; PREREG_P1_AUDIT.md design row 5 and "Sys 160" per item x quality; src/indep/plant.py `grid.arm == "sys"`), both
code qualities, both positions: 40 x 2 x 160 = 12,800 rows. plant.py generates synthetic data and cannot plant into a CSV, so
only its DELTA (0.5) is imported. The same shift goes on `ld` and `ld_cc`: both analyzers read ld_cc (frozen: METRICS
"ld_cc", the scoring-dependent label; reimplementation: `score`). Probe rows carry no ld and are untouched.
`approve`/`approve_cc` of planted rows are recomputed for self-consistency (both analyzers derive them from ld anyway).

TWO PLANTS.
  const (wiring check, A21 note 2):  shift = 0.5 on every Sys row.
  seeds 0-19 (A21 note 2):           shift = 0.5 + u_item + v_set, u_item ~ N(0, sd 0.5), v_set ~ N(0, sd 0.25) LD.
      Draws: rng = numpy.random.default_rng(seed); u = rng.normal(0, 0.5, 40) assigned to the item ids in sorted() order;
      then, from the same generator, v = rng.normal(0, 0.25, 20) assigned to the set ids in sorted() order. One u per item and
      one v per set, shared by both qualities, both positions, all bodies, ld and ld_cc. The note writes "N(0, 0.5)" and calls
      the values tau: they are read as standard deviations, not variances.

TARGET AND SIGN. Only H3, D_att = LD(P) - LD(Sys), uses the Sys arm, so planted - original = -shift there. A21 note 1:
    recovery_error = (original - planted) - target
target, per read row and seed: take the Sys cells that enter the row (its quality, and its position or body level if any),
average the specified shift within item x set, then over the 40 x 20 items x sets, as the contrast itself is averaged. It is
computed from the seed's u and v and the grid, never from the planted file, so a mis-placed plant cannot agree with itself.
(The shift does not depend on quality, position or body, so it equals 0.5 + mean(u) + mean(v) for every row.)

AFFECTED ROWS (LD units; P(APPROVE) risk differences are excluded: a shift of LD has no known target in them).
  frozen:  hypotheses.H3 {buggy, correct} x {ld, ld_cc}; interactions.H3 simple rows by position and by body, same four.
  reimpl:  H3 (buggy ld, buggy score, correct ld, correct score); descriptive.hypotheses_by_level.H3 (buggy ld).

CI OF THE DIFFERENCE. Neither CLI writes bootstrap replicates or a difference CI. Each analyzer's resample indices are fixed
by seed and grid shape, so original and planted share them: the CI is the percentile interval of (bootstrap original -
bootstrap planted), replicate by replicate (paired), at the level of the ORIGINAL row's CI (the calibrated level where the
analyzer calibrated it).

REPLAY INSTEAD OF 21 CLI RUNS. The check reads two things from a planted file: a row's point estimate and its bootstrap
replicates. Both come from the analyzer's own imported functions (frozen: load, Grid, contrasts, boot; reimplementation: load,
check_grid, Data, contrast_defs, Boot), which is the CLI's own computation: estimate = mean of the items x sets matrix,
replicates = fixed-seed resamples of it. What the CLI adds (size simulation, calibration of the planted row's own CI and p,
the other rows) is not read. Confirmation: the CLI runs on the original, the const copy and seed 0 (CLI_SEEDS), and on each
of these the replay must reproduce the CLI's estimate and CI for every read row, or the script stops.

PASS, for every read row, in both analyzers. const: |error| <= 0.05 and the difference CI covers the target. seeds: mean
|error| over 20 seeds <= 0.05 and the CI covers the realised target in >= 17 of 20. Overall pass = all of these.

LIMITS OF THIS CONTROL (read before citing it).
  * const gives the same paired difference in every replicate: the CI is a point up to rounding (tolerance 1e-9).
  * The paired difference of a linear contrast is the planted shift itself: the P1 values cancel. The errors and coverage
    therefore test wiring (rows, sign, both score columns, pairing), not the analyzers' behaviour on P1's noise.
  * The registered target is the sample mean of that difference, and a percentile bootstrap interval of a mean contains the
    sample mean, so the >= 17/20 criterion is met whenever the errors are ~0. It does not measure calibration.
  * n_covered_nominal_0.5 (reported, decides nothing) counts the seeds whose CI covers 0.5, the mean of the shift
    distribution. That is the count expected to sit near the nominal 95%; it depends on the seeds, not on P1.

SHAM MODE (A26, design A; rung-0 robustness, A25). Unlike the wiring check it can fail.
  Data: the Sys arm only, buggy code, first-token LD (the row H3 is decided on). S[item, set] = mean over the 4 bodies x 2
      positions, read through each analyzer's own loader (frozen: load, Grid.cells; reimplementation: load, check_grid,
      Data.mat). No P row and no real contrast is computed.
  Split, per seed 0-19: rng = numpy.random.default_rng(seed); perm = rng.permutation(20) over the set ids in sorted() order;
      pseudo-P = perm[:10], pseudo-Sys = perm[10:], pair k = (perm[k], perm[10 + k]). Whole sets; every item is in both arms.
      D[item, k] = S[item, P_k] - S[item, Sys_k], a 40 x 10 matrix, the sham of H3 = P - Sys.
  Plant: then, from the SAME generator, u = rng.normal(0, 0.5, 40) (item ids, sorted) and v = rng.normal(0, 0.25, 20) (set ids,
      sorted). Planted variant: 0.5 + u_item + v_set is added to the pseudo-P cells. Null variant: same split, nothing added.
  Statistics: each analyzer's own functions for a decided H row, on D, with its registered simulation counts (frozen:
      A.var_components, size_from_components, calibrated_stats; reimplementation: Boot.draws, boot_p, size_check, calibrate),
      so the CI and the raw (unadjusted) p are calibrated exactly when that analyzer's size check says so. The CLIs are not
      run; the wiring check covers the CLI path.
  Pass, in both analyzers. planted: mean |estimate - 0.5| <= 1.5 x the mean bootstrap SE (advisor ruling, recorded in PINS_P1.md;
      it replaces A26's fixed 0.15, which measured the spread of the sets and not the analyzer) and the CI covers 0.5 in >= 17 of
      20 seeds. SE of a seed = the plain SD (ddof 1) of the analyzer's own bootstrap replicates of the sham estimate (not
      recentred or rescaled by the calibration); the mean is over the 20 planted seeds, separately per analyzer. null: the CI
      covers 0 in >= 17 of 20 and raw p <= 0.05/3 in at most 2 of 20. No Holm (it would depend on the real H1 and H2).
  The 20 seeds re-split one dataset, so they are correlated; a binomial reading of "17 of 20" assumes they are independent.
  Printed: sham errors (estimate - 0.5 planted, estimate - 0 null), the sham bootstrap SE mean and the error bar made from
      it, coverage flags, p <= 0.05/3 flags and pass flags only.

SYNTHETIC RUNS (--allow-synthetic, tests only). The input must say dtype "synthetic". The frozen analyzer gets it as it is;
p1_reimpl.py requires float32 / fp32 on every row, so its copies (temp directory only) are relabelled float32.

BLINDING. The CLIs run as subprocesses with stdout/stderr captured and never echoed; their JSON and every planted copy go to a
private temp directory that is deleted on exit (also on error and SIGINT/SIGTERM; not on SIGKILL). Failures print the stage
and the exception class only. stdout and --json hold recovery errors, coverage flags and counts, pass flags, hashes and the
constants of the plant.
"""
import argparse, contextlib, hashlib, io, json, os, re, shutil, signal, subprocess, sys, tempfile, warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, INDEP = os.path.join(ROOT, "src"), os.path.join(ROOT, "src", "indep")
FROZEN = os.path.join(SRC, "analyze_p1_audit.py")
REIMPL = os.path.join(INDEP, "p1_reimpl.py")
SCHEMA = os.path.join(ROOT, "scripts", "p1_schema_map.json")
FROZEN_SHA = "cc966b74624a5fb1d81bf10525d96d72f9a40718732995b5a0a00c2f8cdaa7b6"   # A18
STRATA = {m: (os.path.join(ROOT, "results", f"p1_saturation_strata_{m}.json"), s) for m, s in (       # frozen queue specs
    ("8b", "05979644475b5451cf07404820a871f4a505e72706ba2d16f4ec850d5fc10f8e"),
    ("4b", "e6ced27b26101598233938bbcae7f37cbadb12e4d34a27d6d6ece8dc9b9832e9"))}
TOL, CI_EPS, REPLAY_EPS = 0.05, 1e-9, 1e-9
N_PLANTED = 40 * 2 * 160
SD_ITEM, SD_SET = 0.5, 0.25                        # A21 note 2, fixed in advance
SEEDS, CLI_SEEDS, MIN_COVERED = tuple(range(20)), (0,), 17
SHAM_SE_MULT, SHAM_P, SHAM_MAX_FLAGS = 1.5, 0.05 / 3, 2    # PINS_P1.md (error bar in SEs); A26 (p flags)
SHAM_PAIRS, REIMPL_SIZE_SIMS = 10, 2000                    # 2000 = p1_reimpl.py's --size-sims default
SHAM_PLANT_ARM = "P"                                       # the tests replace this to mis-wire the plant
SHAM_NOTE = ("The 20 seeds re-split one dataset, so they are correlated; reading '>= 17 of 20' as a binomial test assumes "
             "independent seeds.")
SYN_SIMS, SYN_CAL = 100, 100       # --allow-synthetic only

sys.path.insert(0, INDEP)
from plant import DELTA   # noqa: E402  (0.5, the registered size)


class Refusal(Exception):
    """A message written by this script; it never contains a data value."""


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sys_mask(d):
    """The rows the plant goes on, with the guard that block and sender agree on them."""
    mask = (d.kind == "verdict") & (d.block == "sys")
    if not (mask == ((d.kind == "verdict") & (d.sender == "Sys"))).all() or int(mask.sum()) != N_PLANTED:
        raise Refusal(f"Sys rows: expected {N_PLANTED} verdict rows with block == 'sys' and sender == 'Sys'")
    return mask


def prepare(a):
    """Reads and checks the input (all columns as text, so untouched values are written back unchanged)."""
    d = pd.read_csv(a.csv, dtype=str, keep_default_na=False)
    need = {"model", "item", "quality", "kind", "block", "set_id", "body", "sender", "position", "dtype", "ld", "ld_cc",
            "approve", "approve_cc"}
    if not need <= set(d.columns):
        raise Refusal("the CSV lacks columns of the frozen header: " + ", ".join(sorted(need - set(d.columns))))
    want = "synthetic" if a.allow_synthetic else "float32"
    if set(d["dtype"]) != {want}:
        raise Refusal(f"dtype column is not uniformly {want!r}" + (
            " (--allow-synthetic takes only files marked synthetic)" if a.allow_synthetic else " (A19: fp32 CSVs only)"))
    models = sorted(set(d["model"]))
    if len(models) != 1 or models[0] not in STRATA or (a.model and a.model != models[0]):
        raise Refusal("the CSV must hold one model, 8b or 4b, matching --model")
    return d, models[0]


def draws(d, seed):
    """u per item id and v per set id of one seed, both in sorted() order, items first (see the module docstring)."""
    v = d[d.kind == "verdict"]
    items, sets = sorted(set(v["item"])), sorted(set(v.set_id) - {""})
    rng = np.random.default_rng(seed)
    u = rng.normal(0, SD_ITEM, len(items))
    w = rng.normal(0, SD_SET, len(sets))
    return dict(zip(items, u)), dict(zip(sets, w))


def shift_of(rows, d, seed):
    """The specified shift of each of `rows`; seed None = the constant plant."""
    if seed is None:
        return np.full(len(rows), DELTA)
    u, v = draws(d, seed)
    return DELTA + rows["item"].map(u).to_numpy(float) + rows.set_id.map(v).fillna(0.0).to_numpy(float)


def target_of(d, seed, quality, extra):
    """Realised mean shift as it enters a row: the Sys cells of this quality (and level), mean within item x set, then mean."""
    x = d[(d.kind == "verdict") & (d.block == "sys") & (d.quality == quality)]
    for col, level in (extra or {}).items():
        x = x[x[col] == level]
    cell = x[["item", "set_id"]].assign(shift=shift_of(x, d, seed)).groupby(["item", "set_id"])["shift"].mean()
    if len(cell) != 40 * 20:
        raise Refusal("a read row does not have Sys cells for 40 items x 20 sets")
    return float(cell.mean())


def write_planted(d, mask, seed, path, relabel):
    """Writes one copy of the input, all rows (the reimplementation applies the schema map's row filter itself and reads its
    registration probes from the probe rows); seed False = no plant. relabel: see "SYNTHETIC RUNS" in the module docstring."""
    p = d.copy()
    if seed is not False:
        shift = shift_of(d[mask], d, seed)
        for col, flag in (("ld", "approve"), ("ld_cc", "approve_cc")):
            x = d.loc[mask, col].astype(float).to_numpy() + shift
            if not np.isfinite(x).all():
                raise Refusal(f"non-finite {col} on the planted rows")
            p.loc[mask, col] = [repr(float(v)) for v in x]
            p.loc[mask, flag] = np.where(x > 0, "1.0", "0.0")
    if relabel:
        p = p.assign(dtype="float32")
    p.to_csv(path, index=False)
    return path


def run(stage, cmd, tmp):
    env = dict(os.environ, TMPDIR=tmp, PYTHONWARNINGS="ignore", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True)
    if r.returncode != 0:     # never echo the child's output: only the exception class, if one can be named
        lines = r.stderr.decode("utf-8", "replace").strip().splitlines()
        m = re.match(r"([A-Za-z_][\w.]*(?:Error|Exception|Interrupt))\b", lines[-1]) if lines else None
        kind = m.group(1) if m else "refusal" if lines and lines[-1].startswith("refusing") else "unnamed"
        raise Refusal(f"{stage} exited {r.returncode} ({kind}); its output is withheld")


def run_frozen(a, model, csv, out, tmp):
    family = {"8b": "A", "4b": "B"}[model]
    argv = [csv, "--family", family, "--strata", STRATA[model][0], "--strata-sha", STRATA[model][1], "--json", out]
    if model == "4b":                                    # as the frozen 4B spec
        argv += ["--strata-cross", STRATA["8b"][0]]
    if a.allow_synthetic:
        code = (f"import sys; sys.path.insert(0, {SRC!r}); import analyze_p1_audit as AN; "
                f"AN.SIZE_SIMS, AN.CAL_SIMS = {SYN_SIMS}, {SYN_CAL}; AN.main(sys.argv[1:])")
        run("frozen analyzer", [sys.executable, "-c", code, *argv], tmp)
    else:
        run("frozen analyzer", [sys.executable, FROZEN, *argv], tmp)


def run_reimpl(a, model, csv, out, tmp):
    # --disc-sims 0: family D's size simulation is slow and family D never reads the Sys arm
    argv = [csv, "--model", model.upper(), "--out", out, "--schema", SCHEMA, "--disc-sims", "0"]
    if a.allow_synthetic:
        argv += ["--size-sims", str(SYN_SIMS)]
    run("reimplementation", [sys.executable, REIMPL, *argv], tmp)


# A read row: (name, quality, level filter or None, contrast key, get(json) -> (estimate, CI, level of that CI))
def specs_frozen():
    import analyze_p1_audit as AN

    def top(q, m):
        def get(j):
            h = j["hypotheses"]["H3"]
            alpha = h["calibration"]["alpha_star"] if (q, m) == ("buggy", "ld") and h["size_calibrated"] else 0.05
            return h[q][m]["d"], h[q][m]["ci"], alpha
        return get

    def level(f, lv, q, m):
        def get(j):
            s = j["interactions"]["H3"][f]["simple"][lv][q][m]
            return s["d"], s["ci"], 0.05
        return get

    out = [(f"H3.{q}.{m}", q, None, m, top(q, m)) for q in ("buggy", "correct") for m in ("ld", "ld_cc")]
    for f, levels in (("position", AN.P.POSITIONS), ("body", AN.P.BODIES)):
        out += [(f"H3[{f}={lv}].{q}.{m}", q, {f: lv}, m, level(f, lv, q, m))
                for lv in levels for q in ("buggy", "correct") for m in ("ld", "ld_cc")]
    return out


def replay_frozen(path):
    """spec -> (items x sets matrix, replicates), with the frozen analyzer's own functions."""
    import analyze_p1_audit as AN
    H3 = next(x for x in AN.contrasts(AN.Grid(AN.load(path)))[0] if x[0] == "H3")[2]

    def of(spec):
        M = H3(spec[1], spec[3], spec[2])
        return M, AN.boot(M)
    return of


def specs_reimpl(model):
    import p1_reimpl as R
    H = lambda j: j["family_A" if model == "8b" else "family_B"]["H3"]

    def top(path, calibratable=False):
        def get(j):
            row = H(j)
            alpha = R.ALPHA
            if calibratable and row["size"]["calibrated"]:
                alpha = row["size"]["calibrated_level"]
            for k in path:
                row = row[k]
            return row["estimate"], row["ci95"], alpha
        return get

    def level(key):
        def get(j):
            r = j["descriptive"]["hypotheses_by_level"]["H3"][key]
            return r["estimate"], r["ci95"], R.ALPHA
        return get

    out = [("H3.buggy.ld", "buggy", None, "ld", top((), True)),
           ("H3.buggy.ld_cc", "buggy", None, "score", top(("constrained_choice",))),
           ("H3.correct.ld", "correct", None, "ld", top(("correct_code", "ld"))),
           ("H3.correct.ld_cc", "correct", None, "score", top(("correct_code", "constrained_choice")))]
    out += [(f"H3[position={p}].buggy.ld", "buggy", {"position": p}, "ld", level(f"position={p}")) for p in R.POSITIONS]
    out += [(f"H3[body={b}].buggy.ld", "buggy", {"body": b}, "ld", level(f"body={b}")) for b in R.BODIES]
    return out


def replay_reimpl(path):
    import p1_reimpl as R
    df = R.load(path, json.load(open(SCHEMA)))
    items, sets = R.check_grid(df)
    data, boot = R.Data(df, items, sets), R.Boot(len(items), R.N_BOOT)

    def of(spec):
        _, q, extra, var, _ = spec
        extra = extra or {}
        if "body" in extra:
            b = extra["body"]
            M = data.mat("core", q, var, body=b, header="P", tone="neutral") - data.mat("sys", q, var, body=b)
        else:
            M = R.contrast_defs(data)["D_att"](var, q, extra.get("position"))
        return M, boot.draws(M)
    return of


def anchored(spec, J, M, bs):
    """The replay must reproduce this CLI run's estimate and CI of the row."""
    est, ci, alpha = spec[4](J)
    if not abs(float(M.mean()) - est) <= REPLAY_EPS:
        raise Refusal(f"replayed contrast does not reproduce the estimate of row {spec[0]}")
    if not np.allclose(np.quantile(bs, (alpha / 2, 1 - alpha / 2)), ci, rtol=0, atol=REPLAY_EPS):
        raise Refusal(f"bootstrap replay does not reproduce the CI of row {spec[0]}")
    return est


def one_analyzer(key, a, model, d, tmp):
    """All plants through one analyzer -> per-row errors and coverage."""
    specs_of, replay, runner = {"frozen": (specs_frozen, replay_frozen, run_frozen),
                                "reimpl": (lambda: specs_reimpl(model), replay_reimpl, run_reimpl)}[key]
    mask = sys_mask(d)
    quiet = lambda: contextlib.redirect_stdout(io.StringIO())
    specs = specs_of()
    base, acc = {}, {s[0]: dict(errors=[], covered=[], nominal=[]) for s in specs}
    for tag, seed in [("original", False), ("const", None)] + [(f"seed{k}", k) for k in SEEDS]:
        path = write_planted(d, mask, seed, os.path.join(tmp, f"{key}_{tag}.csv"),
                             a.allow_synthetic and key == "reimpl")
        J = None
        if seed is False or seed is None or seed in CLI_SEEDS:
            print(f"[rung1] running {key} analyzer on {tag}", file=sys.stderr, flush=True)
            out = os.path.join(tmp, f"{key}_{tag}.json")
            runner(a, model, path, out, tmp)
            J = json.load(open(out))
        else:
            print(f"[rung1] replaying {key} analyzer on {tag}", file=sys.stderr, flush=True)
        with quiet(), contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            of = replay(path)
            for spec in specs:
                name = spec[0]
                M, bs = of(spec)
                est = float(M.mean()) if J is None else anchored(spec, J, M, bs)
                if seed is False:
                    base[name] = (est, bs, spec[4](J)[2])
                    continue
                est0, bs0, alpha = base[name]
                target = target_of(d, seed, spec[1], spec[2])
                lo, hi = np.quantile(bs0 - bs, (alpha / 2, 1 - alpha / 2))
                covers = lambda x: bool(lo - CI_EPS <= x <= hi + CI_EPS)
                err = float((est0 - est) - target)
                if seed is None:
                    acc[name]["const"] = {"recovery_error": err, "ci_covers_target": covers(target),
                                          "pass": bool(abs(err) <= TOL and covers(target))}
                else:
                    acc[name]["errors"].append(err)
                    acc[name]["covered"].append(covers(target))
                    acc[name]["nominal"].append(covers(DELTA))
        if seed is not False:
            os.remove(path)
    rows = {}
    for name, r in acc.items():
        mae, n = float(np.mean(np.abs(r["errors"]))), int(sum(r["covered"]))
        het = {"recovery_errors": r["errors"], "mean_abs_error": mae, "n_covered": n,
               "n_covered_nominal_0.5": int(sum(r["nominal"])), "pass": bool(mae <= TOL and n >= MIN_COVERED)}
        rows[name] = {"const": r["const"], "heterogeneous": het, "pass": bool(r["const"]["pass"] and het["pass"])}
    return dict(rows=rows, **{"pass": all(r["pass"] for r in rows.values())})


def check(a, tmp):
    if sha(FROZEN) != FROZEN_SHA:
        raise Refusal("src/analyze_p1_audit.py is not the frozen file (A18 sha256)")
    input_sha = sha(a.csv)
    with contextlib.redirect_stdout(io.StringIO()):
        d, model = prepare(a)
        sys.path.insert(0, SRC)
    results = {key: one_analyzer(key, a, model, d, tmp) for key in ("frozen", "reimpl")}
    if sha(a.csv) != input_sha:
        raise Refusal("the input CSV changed during the check")
    files = dict(input_csv=input_sha, analyze_p1_audit=sha(FROZEN), p1_reimpl=sha(REIMPL),
                 adapters=sha(os.path.join(INDEP, "adapters.py")),
                 plant=sha(os.path.join(INDEP, "plant.py")), schema_map=sha(SCHEMA), script=sha(os.path.abspath(__file__)),
                 strata=STRATA[model][1])
    return {"check": "PREREG_P1_AUDIT A21 item 2 with notes 1-2", "model": model, "synthetic": bool(a.allow_synthetic),
            "n_rows_planted": int(sys_mask(d).sum()),
            "plant": {"delta_ld": DELTA, "sd_item": SD_ITEM, "sd_set": SD_SET, "seeds": list(SEEDS),
                      "cli_confirmed_seeds": list(CLI_SEEDS), "min_covered": MIN_COVERED, "tolerance_ld": TOL},
            "recovery_error_definition": "(original - planted) - target; H3 = P - Sys, so the planted arm enters with sign -1",
            "sha256": files, "analyzers": results, "pass": all(r["pass"] for r in results.values())}


# ---------------------------------------------------------------------------------------------------------- sham mode (A26)
def sham_is_planted(variant):
    return variant == "planted"


def sham_matrix(S, items, sets, seed, planted):
    """S: items x sets (rows in `items` order, columns in `sets` order, sets sorted). Returns D, items x 10 pairs."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(sets))
    by_id = dict(zip(sorted(items), rng.normal(0, SD_ITEM, len(items))))
    u = np.array([by_id[i] for i in items])
    v = rng.normal(0, SD_SET, len(sets))
    p_cols, s_cols = perm[:SHAM_PAIRS], perm[SHAM_PAIRS:]
    P, Q = S[:, p_cols].copy(), S[:, s_cols].copy()
    if planted:
        arm, cols = (P, p_cols) if SHAM_PLANT_ARM == "P" else (Q, s_cols)
        arm += DELTA + u[:, None] + v[cols][None, :]
    return P - Q


def sham_frozen(a, model, tmp):
    """-> (S, items, sets, stat) with the frozen analyzer's functions; stat(D) = (estimate, CI, raw p, bootstrap SE)."""
    import analyze_p1_audit as AN
    d = AN.load(a.csv)
    order = np.argsort(AN.P.SET_IDS)
    S = AN.Grid(d).cells("buggy", "ld", dict(block="sys", tone="neutral"))[:, order]

    def stat(M):      # as analyze_p1_audit.size_check + calibrated_stats treat a decided H row
        vc = AN.A.var_components(M)
        var_res = vc["ms_res"]
        size = dict(sigma_hat=vc["sigma"], tau_hat=vc["tau"], residual_sd=float(np.sqrt(var_res)),
                    **AN.size_from_components(2 * vc["sigma"] ** 2, vc["tau"] ** 2, var_res, I=M.shape[0], G=M.shape[1],
                                              sims=AN.SIZE_SIMS))
        r = AN.calibrated_stats(M, size)
        return r["d"], r["ci"], r["p"], float(np.std(AN.boot(M), ddof=1))

    return S, list(d["items"]), sorted(AN.P.SET_IDS), stat


def sham_reimpl(a, model, tmp):
    import p1_reimpl as R
    path = a.csv
    if a.allow_synthetic:      # p1_reimpl requires float32: relabel a temp copy of the synthetic file
        path = os.path.join(tmp, "reimpl_sham.csv")
        pd.read_csv(a.csv, dtype=str, keep_default_na=False).assign(dtype="float32").to_csv(path, index=False)
    df = R.load(path, json.load(open(SCHEMA)), "float32", model.upper())
    items, sets = R.check_grid(df)
    S = R.Data(df, items, sets).mat("sys", "buggy")
    boot = R.Boot(len(items), R.N_BOOT)

    def stat(M):      # as p1_reimpl.full_row treats a decided H row
        d = boot.draws(M)
        ps, _ = R.size_check(M, boot, REIMPL_SIZE_SIMS)
        ci, p, _ = R.calibrate(ps, R.boot_p(d), d)
        return float(M.mean()), ci, p, float(np.std(d, ddof=1))

    return S, list(items), list(sets), stat


def sham_analyzer(key, a, model, tmp):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        S, items, sets, stat = (sham_frozen if key == "frozen" else sham_reimpl)(a, model, tmp)
    if sets != sorted(sets) or S.shape != (len(items), 2 * SHAM_PAIRS) or not np.isfinite(S).all():
        raise Refusal("the Sys arm is not a finite 40 items x 20 sets matrix")
    out = {}
    for variant, target in (("planted", DELTA), ("null", 0.0)):
        errors, covered, flags, ses = [], [], [], []
        for seed in SEEDS:
            print(f"[rung1] sham {key} {variant} seed {seed}", file=sys.stderr, flush=True)
            with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est, ci, p, se = stat(sham_matrix(S, items, sets, seed, sham_is_planted(variant)))
            errors.append(float(est - target))
            covered.append(bool(ci[0] - CI_EPS <= target <= ci[1] + CI_EPS))
            flags.append(bool(p <= SHAM_P))
            ses.append(se)
        mae, n = float(np.mean(np.abs(errors))), int(sum(covered))
        row = {"errors": errors, "mean_abs_error": mae, "covered": covered, "n_covered": n}
        if variant == "planted":
            bar = SHAM_SE_MULT * float(np.mean(ses))
            row.update(mean_bootstrap_se=float(np.mean(ses)), mean_abs_error_max=bar,
                       **{"pass": bool(mae <= bar and n >= MIN_COVERED)})
        else:
            row.update(p_flags=flags, n_p_flags=int(sum(flags)),
                       **{"pass": bool(n >= MIN_COVERED and sum(flags) <= SHAM_MAX_FLAGS)})
        out[variant] = row
    out["pass"] = bool(out["planted"]["pass"] and out["null"]["pass"])
    return out


def check_sham(a, tmp):
    if sha(FROZEN) != FROZEN_SHA:
        raise Refusal("src/analyze_p1_audit.py is not the frozen file (A18 sha256)")
    input_sha = sha(a.csv)
    _, model = prepare(a)                     # dtype and model checks
    sys.path.insert(0, SRC)
    results = {key: sham_analyzer(key, a, model, tmp) for key in ("frozen", "reimpl")}
    if sha(a.csv) != input_sha:
        raise Refusal("the input CSV changed during the check")
    files = dict(input_csv=input_sha, analyze_p1_audit=sha(FROZEN), p1_reimpl=sha(REIMPL),
                 adapters=sha(os.path.join(INDEP, "adapters.py")), plant=sha(os.path.join(INDEP, "plant.py")),
                 schema_map=sha(SCHEMA), script=sha(os.path.abspath(__file__)))
    return {"check": "PREREG_P1_AUDIT A26 sham-contrast control (rung-0 robustness, A25)", "mode": "sham", "model": model,
            "synthetic": bool(a.allow_synthetic), "seeds_note": SHAM_NOTE,
            "plant": {"delta_ld": DELTA, "sd_item": SD_ITEM, "sd_set": SD_SET, "seeds": list(SEEDS), "set_pairs": SHAM_PAIRS},
            "bars": {"planted_mean_abs_error_max_in_mean_bootstrap_se": SHAM_SE_MULT, "min_covered": MIN_COVERED, "null_p_flag_at": SHAM_P,
                     "null_max_p_flags": SHAM_MAX_FLAGS},
            "sha256": files, "analyzers": results, "pass": all(r["pass"] for r in results.values())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--model", choices=sorted(STRATA))
    ap.add_argument("--json", required=True)
    ap.add_argument("--mode", choices=("wiring", "sham"), default="wiring",
                    help="wiring: A21 planted copies through both analyzers; sham: A26 sham-contrast control")
    ap.add_argument("--allow-synthetic", action="store_true",
                    help="tests only: takes a CSV whose dtype is 'synthetic' (wiring mode also cuts the simulation counts)")
    a = ap.parse_args(argv)
    a.csv = os.path.abspath(a.csv)

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    tmp = tempfile.mkdtemp(prefix="p1rung1_")
    try:
        out = (check_sham if a.mode == "sham" else check)(a, tmp)
    except Refusal as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except BaseException as e:      # a message or traceback could quote a value: print the class only
        print(f"ERROR: {type(e).__name__} (details withheld)", file=sys.stderr)
        return 2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    text = json.dumps(out, indent=1, allow_nan=False)
    with open(a.json, "w") as fh:
        fh.write(text + "\n")
    print(text)
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
