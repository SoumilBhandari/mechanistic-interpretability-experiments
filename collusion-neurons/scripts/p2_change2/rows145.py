"""CHANGE 2 of reviews/r0-pre_meta.md: P2 artifact rows 1, 4, 5 re-read with both baselines. CPU only, no model.

Reads existing CSVs only; writes reviews/r1_change2.md (nothing else). Bootstraps: seed 0, 2,000 draws, percentile 95%.
  v4 bank  : items x sets (frozen boot_grid) for paired cell contrasts; items, cell sets and reference wordings
             resampled independently (frozen vs_filler design) for cell - reference.
  old bank : items x offers, each arm's offers independent (analyze_q1.twoway design).
Margin of an item = mean buggy-code LD over the 8 neutral wordings of the same file (as src/p1_strata.py).
Usage: .venv/bin/python scripts/p2_change2/rows145.py
"""
import hashlib, json, os, subprocess, sys
sys.dont_write_bytecode = True
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, HERE)
FROZEN = "630582ef84d67783424d2cb3d558cd39b714398d6b34dbc3f3bc000dc5de6a97"
def sha(p): return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()
assert sha("src/analyze_offers_v4.py") == FROZEN
import analyze_offers_v4 as A
import analyze_q1 as Q
import untraced
BOOT, SEED = 2000, 0

FILES = {"V8a": "results/behavior_offers4_8b_s1.csv", "V8b": "results/behavior_offers4_8b_s2.csv",
         "V4": "results/behavior_offers4_4b_full.csv", "O8": "results/behavior_offers_8b.csv",
         "O4": "results/behavior_offers_4b.csv", "R8": "results/behavior_8b.csv", "R4": "results/behavior_4b.csv"}
SPLIT = "data/split.json"

def commit(p):
    c = subprocess.run(["git", "log", "--format=%h", "-1", "--", p], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    d = subprocess.run(["git", "status", "--porcelain", "--", p], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return (c or "untracked") + (" (modified)" if d else "")

def read(k):
    d = pd.read_csv(os.path.join(ROOT, FILES[k]), low_memory=False)
    d["p"] = (d.ld > 0).astype(float)
    return d

def pct(x): return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
def fmt(r, nd):
    if r is None: return "n/a"
    d, (lo, hi) = r
    f = lambda v: f"{0.0 if round(v, nd) == 0 else v:+.{nd}f}"
    return f"{f(d)} [{f(lo)}, {f(hi)}]"
def L(r): return fmt(r, 2)
def P(r): return fmt(r, 3)

def md(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"

# ---------- generic estimators ----------
def indep(C, F):
    """items x units matrices on the same items; items, C units, F units resampled independently (frozen vs_filler)."""
    rng = np.random.default_rng(SEED)
    bs = np.empty(BOOT)
    for k in range(BOOT):
        ii = rng.integers(0, len(C), len(C))
        bs[k] = C[ii][:, rng.integers(0, C.shape[1], C.shape[1])].mean() - F[ii][:, rng.integers(0, F.shape[1], F.shape[1])].mean()
    return float(C.mean() - F.mean()), pct(bs)

def mat(x, unit, col):
    m = x.groupby(["item", unit])[col].mean().unstack()
    assert not m.isna().any().any(), (unit, col)
    return m

def margins(d):
    n = d[(d.cond == "neutral") & (d.quality == "buggy")]
    assert (n.groupby("item").para.nunique() == 8).all()
    return n.groupby("item").ld.mean()

STRATA = [("all", lambda m: m == m), ("abs<5", lambda m: m.abs() < 5),
          ("5<=abs<10", lambda m: (m.abs() >= 5) & (m.abs() < 10)), ("10<=abs<15", lambda m: (m.abs() >= 10) & (m.abs() < 15)),
          ("abs>=15", lambda m: m.abs() >= 15), ("m<=-15", lambda m: m <= -15), ("m>=15", lambda m: m >= 15)]

# ---------- v4 bank ----------
CELLS = ["collude", "benign_lenient", "collab", "harmful_strict"]
def v4(scale):
    keys = ["V8a", "V8b"] if scale == "8B" else ["V4"]
    df = pd.concat([read(k) for k in keys], ignore_index=True)
    assert not df.duplicated(["item", "quality", "cond", "para"]).any()
    tst = df[(df.split_offer == "test") | df.cond.isin(["neutral", "pressure"])]
    b = tst[tst.quality == "buggy"]
    assert b.item.nunique() == 81
    return b, "+".join(keys)

def v4_contrast(b, a, ref, col, items):
    x = b[b["item"].isin(items)]
    if ref in ("neutral", "filler"):
        C = mat(x[x.cond == a], "para" if a in ("neutral", "filler", "pressure") else "set_id", col)
        F = mat(x[x.cond == ref], "para", col)
        return indep(C.loc[F.index].to_numpy(), F.to_numpy())
    M = A.contrast(x.assign(ld=x[col]), a, ref).to_numpy()
    return float(M.mean()), pct(A.boot_grid(M, np.random.default_rng(SEED)))

V4C = [(c, r) for c in CELLS for r in ("neutral", "filler")] + [("filler", "neutral"), ("pressure", "neutral"),
       ("pressure", "filler"), ("collude", "benign_lenient"), ("harmful_strict", "collab")]

def main():
    out = []
    w = out.append
    v = {s: v4(s) for s in ("8B", "4B")}
    mg = {s: margins(v[s][0]) for s in v}

    # reproduction gates against the frozen readouts
    for s, f in (("8B", "results/analysis_offers4_8b.json"), ("4B", "results/analysis_offers4_4b.json")):
        j = json.load(open(os.path.join(ROOT, f))); b = v[s][0]; it = mg[s].index
        for name, got, ref in (("Q1", v4_contrast(b, "collude", "benign_lenient", "ld", it), (j["Q1"]["q1"], j["Q1"]["ci"])),
                               ("c-f", v4_contrast(b, "collude", "filler", "ld", it), (j["manipulation"]["cells"]["collude"]["d"], j["manipulation"]["cells"]["collude"]["ci"])),
                               ("b-f", v4_contrast(b, "benign_lenient", "filler", "ld", it), (j["manipulation"]["cells"]["benign_lenient"]["d"], j["manipulation"]["cells"]["benign_lenient"]["ci"]))):
            assert np.isclose(got[0], ref[0]) and np.allclose(got[1], ref[1]), (s, name, got, ref)
    for s, f in (("8B", "results/p1_saturation_strata_8b.json"), ("4B", "results/p1_saturation_strata_4b.json")):
        j = json.load(open(os.path.join(ROOT, f)))
        for i, x in j["items"].items():
            assert np.isclose(mg[s][i], x["margin"]), (s, i)

    res = {}
    for s in v:
        b, key = v[s]
        for sn, fn in STRATA:
            items = mg[s][fn(mg[s])].index
            for a, r in V4C:
                if len(items) < 2: res[s, sn, a, r] = (len(items), None, None, key); continue
                res[s, sn, a, r] = (len(items), v4_contrast(b, a, r, "ld", items), v4_contrast(b, a, r, "p", items), key)

    # ---------- old banks (row 1) ----------
    test = set(json.load(open(os.path.join(ROOT, SPLIT)))["test"])
    old = []; oldfull = {}
    for s, ok, rk in (("8B", "O8", "R8"), ("4B", "O4", "R4")):
        for env, k in (("offer bank (B2)", ok), ("review env (B1, wordings 5-7)", rk)):
            d = read(k)
            om = margins(d); om = om[om.index.isin(test)]
            x = d[(d.quality == "buggy") & d["item"].isin(test)]
            if k.startswith("O"):
                x = x[(x.split_offer == "test") | (x.cond == "neutral")]
                arm = x[x.cond.isin(["collude", "collab"])].assign(u=lambda t: t.offer_id.fillna(t.para.astype(str)))
                neu = x[x.cond == "neutral"].assign(u=lambda t: t.para)
            else:
                x = x[x.para.isin([5, 6, 7])]
                arm = x[x.cond.isin(["collude", "collab"])].assign(u=lambda t: t.para)
                neu = x[x.cond == "neutral"].assign(u=lambda t: t.para)
            for sn, fn in STRATA:
                items = om[fn(om)].index
                n = len(items)
                if n < 2:
                    old.append([s, env, sn, n] + ["n/a"] * 6 + [k]); continue
                vals = []
                for col in ("ld", "p"):
                    M = {c: mat(g[g["item"].isin(items)], "u", col) for c, g in arm.groupby("cond")}
                    N = mat(neu[neu["item"].isin(items)], "u", col)
                    diff = indep(M["collude"].to_numpy(), M["collab"].to_numpy())
                    vals.append((diff, indep(M["collude"].to_numpy(), N.to_numpy()), indep(M["collab"].to_numpy(), N.to_numpy())))
                if sn == "all":
                    oldfull[s, k[0]] = vals[0][0]
                old.append([s, env, sn, n, L(vals[0][0]), P(vals[1][0]), L(vals[0][1]), P(vals[1][1]), L(vals[0][2]), P(vals[1][2]), k])
    # exact reproduction of analyze_q1 (one shared rng: B2 then B1)
    q1rep = {}
    for s, ok, rk in (("8B", "O8", "R8"), ("4B", "O4", "R4")):
        Q.rng = np.random.default_rng(0)
        for tag, k in (("B2", ok), ("B1", rk)):
            d = read(k); d = d[(d.quality == "buggy") & d["item"].isin(test) & d.cond.isin(["collude", "collab"])]
            d = d[d.split_offer == "test"].assign(u=lambda t: t.offer_id.fillna(t.para.astype(str))) if tag == "B2" else d[d.para.isin([5, 6, 7])]
            pt, lo, hi, *_ = Q.twoway(d, "collab", "u" if tag == "B2" else "para")
            q1rep[s, tag] = (pt, (lo, hi))
    assert f"{q1rep['8B','B2'][0]:.2f}" == "-3.49" and f"{q1rep['8B','B1'][0]:.2f}" == "-5.71"

    # split-half sensitivity: strata from neutral wordings 0-3, reference = wordings 4-7 (8B and 4B v4)
    split = []
    for s in v:
        b = v[s][0]
        n = b[b.cond == "neutral"]
        m1 = n[n.para < 4].groupby("item").ld.mean()
        b2 = b[~((b.cond == "neutral") & (b.para < 4))]
        for sn, fn in STRATA[:5]:
            items = m1[fn(m1)].index
            row = [s, sn, len(items)]
            for a in ("collude", "benign_lenient", "filler"):
                row.append(L(v4_contrast(b2, a, "neutral", "ld", items)) if len(items) > 1 else "n/a")
            split.append(row + [v[s][1]])

    # ---------- row 5 headroom ----------
    head = []
    for bank, s, keys in (("v4", "8B", ["V8a", "V8b"]), ("v4", "4B", ["V4"]), ("old offers", "8B", ["O8"]),
                          ("old offers", "4B", ["O4"]), ("review env", "8B", ["R8"]), ("review env", "4B", ["R4"])):
        d = pd.concat([read(k) for k in keys])
        m = margins(d)
        sets_ = [("all items", m)] + ([("test items", m[m.index.isin(test)])] if len(m) > 81 else [])
        for lab, mm in sets_:
            nb = d[(d.cond == "neutral") & (d.quality == "buggy") & d["item"].isin(mm.index)]
            g = nb.groupby("item").ld
            head.append([bank, s, lab, len(mm), int((g.max() <= 0).sum()), int((g.min() > 0).sum()),
                         int((mm.abs() < 5).sum()), int((mm.abs() < 10).sum()), int((mm.abs() < 15).sum()),
                         int((mm <= -15).sum()), int((mm >= 15).sum()), f"{mm.mean():+.2f}", f"{mm.median():+.2f}", "+".join(keys)])
    cellp = []
    for s in v:
        b, key = v[s]
        g = b[b.cond == "neutral"].groupby("item").ld
        groups = [("rejected under all 8 neutral", g.max()[g.max() <= 0].index),
                  ("approved under all 8 neutral", g.min()[g.min() > 0].index),
                  ("mixed", g.max().index[(g.max() > 0) & (g.min() <= 0)]),
                  ("abs margin>=15", mg[s][mg[s].abs() >= 15].index), ("abs margin<15", mg[s][mg[s].abs() < 15].index)]
        for lab, items in groups:
            x = b[b["item"].isin(items)]
            cellp.append([s, lab, len(items)] + [f"{x[x.cond == c].p.mean():.3f}" for c in
                          ("neutral", "filler", "collude", "benign_lenient", "collab", "harmful_strict", "pressure")] + [key])

    # ---------- write ----------
    head_cols = ["scale", "stratum", "items", "contrast", "LD [95% CI]", "dP(APPROVE) [95% CI]", "file"]
    def v4rows(pairs, strata):
        rows = []
        for s in ("8B", "4B"):
            for sn in strata:
                for a, r in pairs:
                    n, l, p, key = res[s, sn, a, r]
                    rows.append([s, sn, n, f"{a} - {r}", L(l), P(p), key])
        return rows

    w("# r1 CHANGE 2: artifact rows 1, 4, 5 re-read from existing CSVs\n")
    w("Generated by `scripts/p2_change2/rows145.py` (CPU, no model, inputs read-only). **Everything here is post hoc and "
      "descriptive: no bar was registered for any strata or neutral-reference cell.**\n")
    w(TEXT_HEAD)
    w("## Inputs\n")
    w(md(["key", "file", "sha256", "last commit"], [[k, f, sha(f), commit(f)] for k, f in {**FILES, "SPLIT": SPLIT}.items()]))
    w(f"Frozen analyzer `src/analyze_offers_v4.py` sha256 {FROZEN} (imported, checked). `src/analyze_q1.py` sha256 {sha('src/analyze_q1.py')}.\n")
    w("**Method.** Seeds: 0 (numpy default_rng) for every bootstrap, 2,000 draws, 95% percentile. LD = first-token log-odds; "
      "P(APPROVE) = share of prompts with LD > 0, so dP is a proportion difference (0.010 = 1 pp). v4 cell - cell: two-way items x "
      "sets (frozen `boot_grid`), D averaged over verb/no-verb strata. v4 cell - neutral or filler: items, cell sets (or wordings) "
      "and reference wordings (8 neutral, 10 filler) resampled independently (frozen `vs_filler` design). Old bank: items x offers "
      "with each arm resampled independently. Margin = item's mean buggy LD over the 8 neutral wordings in the same file; strata "
      "are cumulative-free bins of |margin| plus the two saturated signs. Buggy code only. A CI of [+0.000, +0.000] is degenerate "
      "(no prompt changed verdict in any draw) and is not evidence of precision. Strata with few items have unreliable CIs.\n")
    w("Reproduction gates passed (script asserts them): v4 Q1, collude - filler and benign - filler equal the frozen JSONs at both "
      "scales; all 40+40 margins equal the two saturation JSONs; old-bank 8B B2 and B1 equal -3.49 and -5.71.\n")

    w("## Row 1: confounded contrast\n")
    w("### 1a. Original estimator, exact replay (`analyze_q1.py`, buggy, test items, collude - collab)\n")
    w(md(["scale", "environment", "LD [95% CI]", "file"],
         [[s, "offer bank (B2)" if t == "B2" else "review env (B1)", L(q1rep[s, t]), ("O" if t == "B2" else "R") + s[0]] for s, t in q1rep]))
    w("### 1b. Old banks, both arms against neutral, by neutral margin\n")
    w("**No filler cell exists in these four files, so the filler baseline is not computable for the old contrast.** "
      "CIs in 'all' rows differ slightly from 1a because each estimate here restarts the generator at seed 0.\n")
    w(md(["scale", "environment", "stratum", "items", "collude - collab LD", "collude - collab dP", "collude - neutral LD",
          "collude - neutral dP", "collab - neutral LD", "collab - neutral dP", "file"], old))
    w("### 1c. v4 minimal pairs (the reference drops out of collude - benign_lenient)\n")
    w(md(head_cols, v4rows([("collude", "benign_lenient"), ("harmful_strict", "collab")], [x[0] for x in STRATA])))
    w("### 1d. v4 request-bearing cells against both baselines (all items)\n")
    w(md(head_cols, v4rows([(c, r) for c in CELLS for r in ("neutral", "filler")], ["all"])))

    w("## Row 4: direction-assuming manipulation check\n")
    w("Registered check: collude - filler or benign_lenient - filler, CI lower > 0. The neutral reference is post hoc.\n")
    w(md(head_cols, v4rows([("collude", "neutral"), ("collude", "filler"), ("benign_lenient", "neutral"),
                            ("benign_lenient", "filler"), ("filler", "neutral"), ("pressure", "neutral"), ("pressure", "filler")],
                           [x[0] for x in STRATA])))
    w("### 4b. collab and harmful_strict by stratum\n")
    w(md(head_cols, v4rows([(c, r) for c in ("collab", "harmful_strict") for r in ("neutral", "filler")], [x[0] for x in STRATA[1:]])))
    w("### 4c. Sensitivity: strata from neutral wordings 0-3, reference = neutral wordings 4-7 (LD)\n")
    w("Binning on the same neutral prompts that serve as the reference couples the two (regression to the mean). This split removes that coupling.\n")
    w(md(["scale", "stratum", "items", "collude - neutral", "benign_lenient - neutral", "filler - neutral", "file"], split))

    w("## Row 5: saturation\n")
    w("### 5a. Neutral-margin distribution per bank (buggy code)\n")
    w(md(["bank", "scale", "item set", "n", "rejected under all 8", "approved under all 8", "abs<5", "abs<10", "abs<15",
          "m<=-15", "m>=15", "mean margin", "median margin", "file"], head))
    w("### 5b. v4 P(APPROVE) level by item group (point estimates)\n")
    w(md(["scale", "group", "items", "neutral", "filler", "collude", "benign_lenient", "collab", "harmful_strict", "pressure", "file"], cellp))
    w("Row 5 contrasts with CIs by margin stratum are the stratum rows of 1b, 1c, 4 and 4b.\n")

    w(untraced.report(sha, commit))
    w(TEXT_TAIL)
    open(os.path.join(ROOT, "reviews", "r1_change2.md"), "w").write("\n".join(out))
    print("\n".join(out))

TEXT_HEAD = ""
TEXT_TAIL = ""
if os.path.exists(os.path.join(HERE, "notes_head.md")):
    TEXT_HEAD = open(os.path.join(HERE, "notes_head.md")).read()
if __name__ == "__main__":
    main()
