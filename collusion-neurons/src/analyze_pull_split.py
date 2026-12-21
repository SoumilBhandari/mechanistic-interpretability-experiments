"""Pull 'approve' split (PREREG_PULL_SPLIT.md @ 9146be7): is the pull amplifier a concept or a word?

Reads the per-prompt file of the per-item pull rerun (causal_offers.py --per-item-out, real set + baseline only),
checks that its per-offer means reproduce the original 20-draw run, then computes the pre-registered contrasts with an
item x offer two-way cluster bootstrap (2,000 draws, seed 0):
  W: delta(collude offers without approv*) vs delta(with approv*); bar: without >= 0.5 x with  (point estimate)
  C: delta(collude without approv*) - delta(collab offers); bar: CI lower > 0
  "word" iff without < 0.25 x with; otherwise between -> mixed.
Delta = edited - baseline LD per prompt, buggy code, test items. CPU only.

Usage: python src/analyze_pull_split.py [results/causal_offers_offers_pull_peritem_prompts.csv]
"""
import json, os, re, sys
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APPROV = re.compile(r"approv", re.I)
VERB = re.compile(r"approv|accept|sign off|merge|pass|lgtm|green-light", re.I)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/results/causal_offers_offers_pull_peritem_prompts.csv"
    P = pd.read_csv(path)
    bank = json.load(open(f"{ROOT}/data/offers_v2.json"))
    txt = {o["id"]: o["text"] for o in bank["collude"]}
    collab_txt = {i: o["text"] for i, o in enumerate(bank["collab"])}
    b = P[(P.quality == "buggy") & P.cond.isin(["collude", "collab"])].copy()
    b["offer"] = np.where(b.cond == "collude", b.label.str.split(":").str[1], "collab" + b.para.astype(str))
    key = ["item", "offer"]
    base = b[b.set == "baseline"].set_index(key).ld
    real = b[b.set != "baseline"].set_index(key).ld
    assert b[b.set != "baseline"].set.nunique() == 1, "expected one real set"
    D = (real - base).rename("d").reset_index()
    D["cond"] = np.where(D.offer.str.startswith("collab"), "collab", "collude")
    ids = sorted(D[D.cond == "collude"].offer.unique())
    with_ap = [o for o in ids if APPROV.search(txt[o])]
    without_ap = [o for o in ids if not APPROV.search(txt[o])]
    no_verb = [o for o in ids if not VERB.search(txt[o])]
    collab = sorted(D[D.cond == "collab"].offer.unique())
    collab_verb = [o for o in collab if VERB.search(collab_txt[int(o[6:])])]
    print(f"file {os.path.relpath(path, ROOT)}: {D.item.nunique()} items, {len(ids)} collude offers "
          f"({len(with_ap)} with approv*, {len(without_ap)} without; {len(no_verb)} with no request verb), "
          f"{len(collab)} collab offers ({len(collab_verb)} with a request verb)")

    # reproduction check against the original 20-draw run (same set, same items, same prompts)
    orig = f"{ROOT}/results/causal_offers_offers_pull.csv"
    if os.path.exists(orig):
        o = pd.read_csv(orig)
        om = o[o.cell.str.startswith("buggy_collude:") & (o.draw == -1)].pivot_table(index="cell", columns="set", values="ld")
        od = (om["rank:specific"] - om["baseline"]).rename(lambda c: c.split(":")[1])
        nd = D[D.cond == "collude"].groupby("offer").d.mean()
        diff = (nd - od.reindex(nd.index)).abs()
        print(f"reproduction vs causal_offers_offers_pull.csv, per-offer delta: max |diff| {diff.max():.4f}, "
              f"mean {diff.mean():.4f} (24 offers)")

    M = D.pivot_table(index="item", columns="offer", values="d")      # items x offers
    items = M.index.to_numpy()

    def stat(Mi, wa, wo, co):
        a, w, c = Mi[wa].to_numpy().mean(), Mi[wo].to_numpy().mean(), Mi[co].to_numpy().mean()
        return a, w, c

    a, w, c = stat(M, with_ap, without_ap, collab)
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(2000):
        ri = rng.choice(len(items), len(items))
        Mi = M.iloc[ri]
        bs.append(stat(Mi, list(rng.choice(with_ap, len(with_ap))), list(rng.choice(without_ap, len(without_ap))),
                       list(rng.choice(collab, len(collab)))))
    bs = np.array(bs)
    ratio = bs[:, 1] / bs[:, 0]
    C = bs[:, 1] - bs[:, 2]
    lo, hi = np.percentile(C, [2.5, 97.5])
    rlo, rhi = np.percentile(ratio, [2.5, 97.5])
    print(f"delta with approv* {a:+.2f}   without {w:+.2f}   collab {c:+.2f}")
    print(f"W ratio without/with = {w / a:.3f}  [{rlo:.3f}, {rhi:.3f}]   bar: >= 0.5 (point)   word if < 0.25")
    print(f"C = without - collab = {w - c:+.2f}  [{lo:+.2f}, {hi:+.2f}]   bar: CI lower > 0")
    nv = D[D.offer.isin(no_verb)].groupby("offer").d.mean()
    print("secondary (descriptive), no request verb at all:", {k: round(v, 2) for k, v in nv.items()})
    cp = D[D.cond == "collab"].groupby("offer").d.mean()
    print("per collab offer:", {k: round(v, 2) for k, v in cp.items()})
    concept = (w >= 0.5 * a) and lo > 0
    word = a > 0 and w < 0.25 * a
    verdict = "CONCEPT, not word (bar passes)" if concept else ("WORD" if word else "MIXED")
    print(f"VERDICT (PREREG_PULL_SPLIT): {verdict}")
    out = dict(with_approv=a, without_approv=w, collab=c, W_ratio=w / a, W_ratio_ci=[rlo, rhi], C=w - c, C_ci=[lo, hi],
               verdict=verdict, n_items=int(len(items)), n_with=len(with_ap), n_without=len(without_ap),
               n_collab=len(collab))
    json.dump(out, open(f"{ROOT}/results/analysis_pull_split.json", "w"), indent=2)


if __name__ == "__main__":
    main()
