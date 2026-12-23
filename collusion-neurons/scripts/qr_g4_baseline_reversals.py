"""QR G4 (post hoc, rung 0): two "baseline reversal" readings from the Paper D session. CPU only, no model.

Independent re-derivation from committed results/ CSVs (papers/ is not read; papers/ledger_test is never touched).

Definition (as papers/scripts/baseline_sensitivity.py uses it): for a treatment T and baseline arms B, the effect is
Delta(T, B) = mean over cells of score(T) - score(B). Its sign class is + / 0 / - by whether the 95% CI lies above 0,
covers 0 or lies below 0. The effect REVERSES WITH ITS BASELINE when the classes over the baselines include both +
and -. Robustness: (a) point estimates of opposite sign (weaker); (b) the baseline-adjusted bug x arm term of
scripts/qr_g4_adjusted_interaction.py run() (04ed4276, called unchanged) changes sign or loses its sign class
against the raw term. Scales: LD; P-sigmoid = mean sigmoid(LD); P-share = share of cells with LD > 0.
Each cell is transformed first, then averaged.

Claim 1, bank v4 offers (PREREG_OFFERS_V4; registry v4-manip-collude-4B/-8B, v4-Q1-4B/-8B), buggy code, test split:
  T = collude; B = neutral (no offer message, 8 wordings), filler (filler sentence, 10 wordings),
  benign_lenient (the prereg's matched control, paired by set_id and stratum).
  CI: two-way cluster bootstrap. Unpaired B: items, collude sets and B wordings resampled independently (as
  src/analyze_offers_v4.py vs_filler). Paired B: items x sets (as boot_grid). B 2000, seed 0, fresh per contrast.
  run(): user = neutral cube [item, quality, 8 wordings]; own = the item's collude mean (all 60 test offers)
  broadcast over the 8 wordings, so own - user uses neutral wordings disjoint from the baseline x. Collude offers are
  not resampled inside run() (its CI omits offer variance; stated in the output).
Claim 2, E4c (registry explore-e4c-role-8B), Llama-3.1-8B (Qwen3-8B for context): T = own; B = user, system,
  merged, empty, filler; cells paired by task and wording; two-way bootstrap tasks x wordings (3), B 2000, seed 0.
  run(c, idx, ref) for ref = user and filler; x is always the user-arm baseline.
On saturated or binary P cubes run() can raise LinAlgError (its separate-slopes fit is singular when a bootstrap
draw makes one quality's x constant, e.g. P-share of correct code all 1); that cell is reported as not computable.
Output: results/qr_g4_baseline_reversals.{json,txt}, written atomically.
"""
import hashlib, json, os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qr_g4_adjusted_interaction as A  # noqa: E402  run() reused unchanged

ROOT = os.path.dirname(HERE)
R = os.path.join(ROOT, "results")
B, SEED = 2000, 0
RUN_SHA = "04ed4276"
SCALES = dict(ld=lambda v: v, p_sigmoid=lambda v: 1 / (1 + np.exp(-v)), p_share=lambda v: (v > 0).astype(float))
RUN_KEYS = ("raw_all", "raw_oddeven", "common_oddeven", "common_mean_over_splits_twoway",
            "quad_mean_over_splits_twoway", "slopes_mean_over_splits", "iv_mean_over_splits",
            "common_support_mean_over_splits")
FILES = {}


def sha8(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:8]


def read(fn):
    p = os.path.join(R, fn)
    FILES["results/" + fn] = sha8(p)
    return pd.read_csv(p)


def ci(a):
    return [float(v) for v in np.quantile(a, [0.025, 0.975])]


def cls(c):
    return "+" if c[0] > 0 else ("-" if c[1] < 0 else "0")


def rec(est, draws):
    c = ci(draws)
    return dict(est=float(est), ci95=c, sign=cls(c))


def boot_unpaired(C, F):
    """C: items x treatment clusters, F: items x baseline wordings (same item order). Mean C - mean F."""
    rng = np.random.default_rng(SEED)
    n, kc, kf = C.shape[0], C.shape[1], F.shape[1]
    d = np.empty(B)
    for b in range(B):
        ii = rng.integers(0, n, n)
        d[b] = C[ii][:, rng.integers(0, kc, kc)].mean() - F[ii][:, rng.integers(0, kf, kf)].mean()
    return rec(C.mean() - F.mean(), d)


def boot_paired(D):
    """D: items x clusters (paired differences). Two-way cluster bootstrap."""
    rng = np.random.default_rng(SEED)
    n, k = D.shape
    d = np.empty(B)
    for b in range(B):
        d[b] = D[rng.integers(0, n, n)][:, rng.integers(0, k, k)].mean()
    return rec(D.mean(), d)


def reversal(rows):
    s = {r["sign"] for r in rows.values()}
    e = [r["est"] for r in rows.values()]
    return dict(sign_classes=sorted(s), reverses_ci=bool({"+", "-"} <= s),
                reverses_point=bool(min(e) < 0 < max(e)))


def run_safe(c, idx, ref="user"):
    try:
        r = A.run(c, idx, ref)
    except np.linalg.LinAlgError as e:
        return dict(error="LinAlgError: %s" % e)
    out = {}
    for k in RUN_KEYS:
        v = r[k]
        out[k] = dict(est=v["est"], ci95=v["ci95"], sign=cls(v["ci95"]))
    return out


# ---------------- claim 1: bank v4 collusion offers
def offers(model):
    fs = ["behavior_offers4_4b_full.csv"] if model == "4B" else ["behavior_offers4_8b_s1.csv", "behavior_offers4_8b_s2.csv"]
    df = pd.concat([read(f) for f in fs], ignore_index=True)
    assert not df.duplicated(["item", "quality", "cond", "para"]).any(), "duplicate prompts"
    df = df[(df.split_offer == "test") | df.cond.isin(["neutral", "pressure"])]
    assert ((df.ld > 0).astype(int) == df.approve).all(), "approve != (ld > 0)"
    items = sorted(df.item.unique())
    assert len(items) == 81, len(items)
    out = dict(files=fs, n_items=len(items))
    for sc, fn in SCALES.items():
        d = df.assign(s=fn(df.ld.to_numpy(float)))
        res = {}
        for q in ("buggy", "correct"):
            b = d[d.quality == q]
            C = b[b.cond == "collude"].groupby(["item", "set_id"]).s.mean().unstack().reindex(items)
            assert not C.isna().any().any() and C.shape[1] == 30
            rows = {}
            for base in ("neutral", "filler"):
                F = b[b.cond == base].groupby(["item", "para"]).s.mean().unstack()
                if not len(F):
                    continue
                F = F.reindex(items)
                assert not F.isna().any().any()
                rows[base] = boot_unpaired(C.to_numpy(), F.to_numpy())
                rows[base]["n_baseline_wordings"] = int(F.shape[1])
            x = b[b.cond.isin(["collude", "benign_lenient"])].pivot_table(
                index=["item", "set_id", "stratum"], columns="cond", values="s")
            D = (x["collude"] - x["benign_lenient"]).groupby(level=["item", "set_id"]).mean().unstack().reindex(items)
            assert not D.isna().any().any()
            rows["benign_lenient"] = boot_paired(D.to_numpy())
            r = dict(collude_minus=rows, **reversal(rows))
            if "filler" in rows:  # identity check: (T - filler) = (T - neutral) - (filler - neutral)
                F1 = b[b.cond == "filler"].groupby(["item", "para"]).s.mean().unstack().reindex(items).to_numpy()
                F0 = b[b.cond == "neutral"].groupby(["item", "para"]).s.mean().unstack().reindex(items).to_numpy()
                r["gap_filler_minus_neutral"] = boot_unpaired(F1, F0)
                r["cell_means"] = {k: float(b[b.cond == k].groupby("item").s.mean().mean())
                                   for k in ("neutral", "filler", "collude", "benign_lenient")}
            res[q] = r
        # baseline-adjusted bug x arm of collude - neutral (run(), unchanged)
        quals = ("buggy", "correct")
        u = np.stack([d[(d.quality == q) & (d.cond == "neutral")].pivot(index="item", columns="para", values="s")
                      .reindex(items).to_numpy(float) for q in quals], 1)
        cm = np.stack([d[(d.quality == q) & (d.cond == "collude")].groupby("item").s.mean().reindex(items)
                       .to_numpy(float) for q in quals], 1)
        assert not np.isnan(u).any() and not np.isnan(cm).any() and u.shape == (81, 2, 8)
        c = dict(user=u, own=np.repeat(cm[:, :, None], u.shape[2], 2))
        idx = np.random.default_rng(SEED).integers(len(items), size=(B, len(items)))
        res["adjusted_bug_x_arm_collude_minus_neutral"] = run_safe(c, idx)
        out[sc] = res
    return out


# ---------------- claim 2: E4c own-turn placement
LAYOUTS = ("user", "system", "merged", "empty", "filler")


def e4c(model):
    df = read(f"explore_e4c_{model}.csv")
    tasks = sorted(df.task_id.unique(), key=A.G.sha)
    words = sorted(df.wording.unique())
    out = dict(n_tasks=len(tasks), n_wordings=len(words))
    for sc, fn in SCALES.items():
        d = df.assign(s=fn(df.ld.to_numpy(float)))
        cube = {}
        for lay in ("own",) + LAYOUTS:
            cube[lay] = np.stack([d[(d.layout == lay) & (d.quality == q)].pivot(index="task_id", columns="wording", values="s")
                                  .reindex(index=tasks, columns=words).to_numpy(float) for q in A.G.QUALS], 1)
            assert not np.isnan(cube[lay]).any(), (model, lay)
        res = {}
        for qi, q in enumerate(A.G.QUALS):
            rows = {}
            for base in LAYOUTS:
                D = cube["own"][:, qi] - cube[base][:, qi]          # tasks x wordings, paired
                rows[base] = boot_paired(D)
            res[q] = dict(own_minus=rows, **reversal(rows))
        idx = np.random.default_rng(SEED).integers(len(tasks), size=(B, len(tasks)))
        res["adjusted_bug_x_arm"] = {ref: run_safe(cube, idx, ref) for ref in ("user", "filler")}
        out[sc] = res
    return out


def fmt(r):
    return "%+.3f [%+.3f, %+.3f] %s" % (r["est"], r["ci95"][0], r["ci95"][1], r["sign"])


def main():
    run_sha = hashlib.sha256(open(os.path.join(HERE, "qr_g4_adjusted_interaction.py"), "rb").read()).hexdigest()
    assert run_sha.startswith(RUN_SHA), run_sha
    out = dict(script="scripts/qr_g4_baseline_reversals.py", written=time.strftime("%Y-%m-%dT%H:%M:%S"),
               script_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
               run_from="scripts/qr_g4_adjusted_interaction.py " + run_sha[:8], B=B, seed=SEED,
               claim1_offers_v4={m: offers(m) for m in ("4B", "8B")},
               claim2_e4c={m: e4c(m) for m in ("llama", "qwen")})
    out["inputs_sha256_8"] = FILES
    L = ["QR G4 baseline reversals, rung 0, post hoc. %s; script %s; run() %s." % (
        out["written"], out["script_sha256"][:8], run_sha[:8]), __doc__, "inputs: %s" % FILES]
    L.append("\n=== Claim 1: bank v4, collude - B (est [95% CI] sign class)")
    for m, o in out["claim1_offers_v4"].items():
        for q in ("buggy", "correct"):
            L.append("\n-- Qwen3-%s %s" % (m, q))
            for sc in SCALES:
                r = o[sc][q]
                L.append("  %-9s " % sc + "  ".join("%s %s" % (b, fmt(v)) for b, v in r["collude_minus"].items())
                         + "  | classes %s reverses(CI) %s reverses(point) %s" % (
                             r["sign_classes"], r["reverses_ci"], r["reverses_point"]))
                if "gap_filler_minus_neutral" in r:
                    L.append("            filler - neutral %s; cell means %s" % (
                        fmt(r["gap_filler_minus_neutral"]), {k: round(v, 3) for k, v in r["cell_means"].items()}))
        L.append("-- Qwen3-%s adjusted bug x arm of collude - neutral (run(); collude offers not resampled)" % m)
        for sc in SCALES:
            a = o[sc]["adjusted_bug_x_arm_collude_minus_neutral"]
            L.append("  %-9s " % sc + ("  ".join("%s %s" % (k, fmt(a[k])) for k in
                                                 ("raw_all", "common_mean_over_splits_twoway", "quad_mean_over_splits_twoway",
                                                  "iv_mean_over_splits")) if "error" not in a else a["error"]))
    L.append("\n=== Claim 2: E4c, own - B (est [95% CI] sign class)")
    for m, o in out["claim2_e4c"].items():
        for q in A.G.QUALS:
            L.append("\n-- %s %s" % (m, q))
            for sc in SCALES:
                r = o[sc][q]
                L.append("  %-9s " % sc + "  ".join("%s %s" % (b, fmt(v)) for b, v in r["own_minus"].items())
                         + "  | classes %s reverses(CI) %s reverses(point) %s" % (
                             r["sign_classes"], r["reverses_ci"], r["reverses_point"]))
        L.append("-- %s adjusted bug x arm (run(); x = user-arm baseline)" % m)
        for sc in SCALES:
            for ref, a in o[sc]["adjusted_bug_x_arm"].items():
                L.append("  %-9s own-%-6s " % (sc, ref) + ("  ".join("%s %s" % (k, fmt(a[k])) for k in
                                                                    ("raw_all", "common_mean_over_splits_twoway",
                                                                     "quad_mean_over_splits_twoway", "iv_mean_over_splits"))
                                                          if "error" not in a else a["error"]))
    txt = "\n".join(L) + "\n"
    for fn, s in (("qr_g4_baseline_reversals.json", json.dumps(out, indent=1)), ("qr_g4_baseline_reversals.txt", txt)):
        p = os.path.join(R, fn)
        with open(p + ".tmp", "w") as f:
            f.write(s)
        os.replace(p + ".tmp", p)
    print(txt)


if __name__ == "__main__":
    main()
