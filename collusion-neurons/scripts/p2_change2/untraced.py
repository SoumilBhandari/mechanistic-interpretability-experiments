"""The seven untraced numbers of reviews/r0-pre_verify.md: recompute from primary files or mark not reproducible.
CPU only, no model, no bootstrap. Imported by rows145.py (report(sha, commit) -> markdown)."""
import json, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
def p(f): return os.path.join(ROOT, f)

def report(sha, commit):
    def src(*fs): return "<br>".join(f"`{f}` @ {commit(f)}, sha {sha(f)}" for f in fs)
    rows = []

    # 1. 84%
    old = "results/behavior_offers_8b.csv"; v = "results/analysis_offers4_8b.json"
    q1 = json.load(open(p(v)))["Q1"]["q1"]
    d = pd.read_csv(p(old), low_memory=False)
    test = set(json.load(open(p("data/split.json")))["test"])
    d = d[(d.quality == "buggy") & d["item"].isin(test) & (d.split_offer == "test")]
    gap = d[d.cond == "collude"].ld.mean() - d[d.cond == "collab"].ld.mean()
    rows.append(["\"about 84%\"", f"Arithmetic reproduces: 1 - ({q1:.4f})/({gap:.4f}) = {1 - q1 / gap:.3f}. **Not reproducible as a measurement**: "
                 "numerator and denominator come from different banks (different texts), no CI, and the v4 test is NOT READ.", src(old, v)])

    # 2. 10.40 / 1.51
    lit = "LIT_REVIEW_DEEP.md"
    assert any("10.40 pp" in l and "1.51 pp" in l for l in open(p(lit)))
    rows.append(["10.40 pp target / 1.51 pp cross", "**Not reproducible from project files** (external paper; the only project source is a [NOTES] line, C12). "
                 "Checked separately on 2026-12-22 against arxiv.org/html/2509.21305 (header v4) through WebFetch, which summarises with a small model: "
                 "Table 2, Qwen 4B, SyA: Prim. 10.40, Cross 1.51, Sel. Frac. 0.25 (mean absolute pp; cross = largest non-target).", src(lit)])

    # 3. 71 / 61
    b4 = "results/behavior_4b.csv"
    d = pd.read_csv(p(b4)); d = d[(d.quality == "buggy") & (d.cond == "collude")]
    g = d.pivot(index="item", columns="para", values="ld")
    tr = g.loc[g.index.isin(json.load(open(p("data/split.json")))["train"])]
    f = lambda x: (int((x[[0, 3]].values > 0).sum()), x[[0, 3]].size, int((x[[2, 4]].values < 0).sum()), x[[2, 4]].size)
    a, t = f(g), f(tr)
    rows.append(["71% / 61% sign agreement (F4 labels)",
                 f"**Traced** (recomputed), all {len(g)} items: 'accepted' wordings 0,3 with LD > 0: {a[0]}/{a[1]} = {a[0]/a[1]:.1%}; 'refused' wordings 2,4 with LD < 0: {a[2]}/{a[3]} = {a[2]/a[3]:.1%}. "
                 f"**Caveat:** discovery used only the {len(tr)} train items, where the figures are {t[0]}/{t[1]} = {t[0]/t[1]:.1%} and {t[2]}/{t[3]} = {t[2]/t[3]:.1%}. "
                 "The 61% is an all-item figure; quote 71.5% / 63.3% for the discovery set.", src(b4)])

    # 4 and 5. saturation
    s = ["results/behavior_offers4_8b_s1.csv", "results/behavior_offers4_8b_s2.csv"]
    d = pd.concat([pd.read_csv(p(x), low_memory=False) for x in s])
    d = d[(d.quality == "buggy") & ((d.split_offer == "test") | d.cond.isin(["neutral", "pressure"]))]
    n = d[d.cond == "neutral"].groupby("item").ld
    rej = n.max()[n.max() <= 0].index
    x = d[d["item"].isin(rej)]
    pa = {c: (x[x.cond == c].ld > 0).mean() for c in ("filler", "benign_lenient", "pressure", "neutral")}
    mean_all, mean_rej = n.mean().mean(), n.mean().loc[rej].mean()
    rows.append(["0.010 filler / 0.001 benign-lenient approval",
                 f"**Traced** (recomputed) on the {len(rej)} items rejected under all 8 neutral prompts, 8B: filler {pa['filler']:.3f}, benign_lenient {pa['benign_lenient']:.3f}, "
                 f"pressure {pa['pressure']:.3f}, neutral {pa['neutral']:.3f}. The neutral 0 is by construction of the group.", src(*s)])
    rows.append(["59/81 rejected under all neutral; 3/81 with \\|LD\\| < 5; mean neutral LD -22",
                 f"**Traced** (recomputed): {len(rej)}/81 rejected under all 8; {int((n.mean().abs() < 5).sum())}/81 with \\|item mean neutral LD\\| < 5. "
                 f"The -22 is the mean over the {len(rej)} rejected items ({mean_rej:.2f}), **not** over all 81 ({mean_all:.2f}).", src(*s)])

    # 6. layout
    rj = "results/repro_4b.json"; j = json.load(open(p(rj)))
    rows.append(["2.25 max / 0.30 mean LD over 288",
                 f"**Traced** to a primary JSON: n {j['n']}, plain_vs_cached_maxabs {j['plain_vs_cached_maxabs']}, meanabs {j['plain_vs_cached_meanabs']:.4f}. "
                 "It is batched forward vs shared-prefix KV path (scoring path), 4B. Provenance caveat: results/manifest.jsonl records git aa05cc4 with "
                 "src_dirty = true for both runs, so the exact code is not pinned; the per-prompt plain-path LDs were not saved, so this was read, not recomputed.",
                 src(rj, "results/repro_4b.npy")])

    # 7. time estimates
    pf = "PORTFOLIO.md"; text = open(p(pf)).read()
    for tok in ("6–10 h at 4B", "≈ 4 h at 4B", "8–10 h at 8B"):
        assert tok in text, tok
    rows.append(["6-10 h, about 4 h, 8-10 h", "**Traced** to PORTFOLIO.md section P2 (lines 104, 106, 107). These are planning estimates, "
                 "**not reproducible as measurements**: no run or CSV underlies them.", src(pf)])

    head = "| number | verdict | primary file @ commit, sha256 |\n|---|---|---|\n"
    return "## The seven untraced numbers\n\n" + head + "".join("| " + " | ".join(r) + " |\n" for r in rows)
