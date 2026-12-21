"""Saturation strata for the P1 audit (PREREG_P1_AUDIT.md Amendments 3, 5 and 9). CPU only.

For each of the 40 audit items (prompts_p1_audit.item_order()[:40], the scorer's order): margin = mean first-token LD over the
v4 NEUTRAL cells only (cond == "neutral", 8 wordings), BUGGY code. unsaturated iff |margin| < T.

T (Amendment 9, outcome-independent) = the smallest of 5, 10, 15 with at least 8 of the 40 items at |margin| < T, on that model's
own neutral margins. If none reaches 8, T = 15 with a warning (threshold_rule.met = false). Also recorded: the counts at each
candidate, per-item flags at T and at 5, and the approve-side items (margin > 0).

Only neutral rows are read: the CSV is streamed and, for every other row, nothing but its `cond` field is looked at (at 4B no
v4 contrast is read). Output is deterministic (no timestamp), so its sha256 can be pinned (analyze_p1_audit --strata-sha).

Usage: .venv/bin/python src/p1_strata.py --model 8b    -> results/p1_saturation_strata_8b.json
       .venv/bin/python src/p1_strata.py --model 4b    -> results/p1_saturation_strata_4b.json
"""
import argparse, csv, hashlib, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import prompts_p1_audit as P   # noqa: E402

THRESHOLDS, MIN_UNSAT, N_WORDINGS = (5.0, 10.0, 15.0), 8, 8
SOURCES = dict([("8b", ("results/behavior_offers4_8b_s1.csv", "results/behavior_offers4_8b_s2.csv")),
                ("4b", ("results/behavior_offers4_4b_full.csv",))])


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def neutral_rows(path):
    """(item, quality, para, ld string) of the rows with cond == "neutral"; no other field of any other row is accessed."""
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        head = next(rd)
        col = {c: head.index(c) for c in ("cond", "item", "quality", "para", "ld")}
        seen = set()
        for row in rd:
            if row[col["cond"]] != "neutral":
                continue
            seen.add(row[col["cond"]])
            yield row[col["item"]], row[col["quality"]], row[col["para"]], row[col["ld"]]
        assert seen <= {"neutral"}, seen


def choose_threshold(margins):
    """margins: the items' neutral margins. -> (T, {candidate: items with |margin| < candidate}, rule met)."""
    counts = {f"{t:g}": int(sum(abs(m) < t for m in margins)) for t in THRESHOLDS}
    for t in THRESHOLDS:
        if counts[f"{t:g}"] >= MIN_UNSAT:
            return t, counts, True
    return THRESHOLDS[-1], counts, False


def build(model, margins, sources):
    """The strata record from {item: margin} (in item order). Deterministic; no other input."""
    t, counts, met = choose_threshold(list(margins.values()))
    items = {i: dict(margin=m, unsaturated=bool(abs(m) < t), unsaturated_5=bool(abs(m) < THRESHOLDS[0]),
                     approve_side=bool(m > 0)) for i, m in margins.items()}
    approve = [i for i, x in items.items() if x["approve_side"]]
    n = sum(x["unsaturated"] for x in items.values())
    return dict(model=model, threshold=t, n_wordings=N_WORDINGS,
                definition=f"mean first-token LD over v4 cond == neutral, buggy code; unsaturated iff |margin| < {t:g}",
                threshold_rule=dict(candidates=list(THRESHOLDS), min_unsaturated=MIN_UNSAT, met=met,
                                    n_unsaturated_at=counts),
                approve_side=dict(definition="margin > 0", n=len(approve), ids=approve),
                sources=sources,
                counts=dict(n_items=len(items), n_unsaturated=n, n_saturated=len(items) - n,
                            n_saturated_reject=sum(x["margin"] <= -t for x in items.values()),
                            n_saturated_approve=sum(x["margin"] >= t for x in items.values())),
                items=items)


def strata(model, paths):
    items = [it["id"] for it in P.item_order()[:P.N_ITEMS]]
    want, ld = set(items), {}
    for path in paths:
        for item, quality, para, value in neutral_rows(path):
            if quality != "buggy" or item not in want:
                continue
            key = (item, int(float(para)))
            assert key not in ld, f"duplicate neutral row {key} in {path}"
            ld[key] = float(value)
            assert math.isfinite(ld[key]), f"non-finite neutral LD {key}"
    margins = {}
    for i in items:
        paras = sorted(p for j, p in ld if j == i)
        assert paras == list(range(N_WORDINGS)), f"refusing: item {i} has neutral buggy wordings {paras}, need 0..7"
        margins[i] = math.fsum(ld[i, p] for p in paras) / N_WORDINGS
    return build(model, margins, [dict(file=os.path.relpath(p, ROOT), sha256=sha256(p)) for p in paths])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(SOURCES))
    ap.add_argument("--csv", nargs="+", default=None, help="override the source CSVs (tests)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    paths = a.csv or [os.path.join(ROOT, p) for p in SOURCES[a.model]]
    out = strata(a.model, paths)
    dest = a.out or os.path.join(ROOT, "results", f"p1_saturation_strata_{a.model}.json")
    with open(dest + ".tmp", "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    os.replace(dest + ".tmp", dest)
    c, rule = out["counts"], out["threshold_rule"]
    if not rule["met"]:
        print(f"WARNING: no threshold in {rule['candidates']} gives {rule['min_unsaturated']} unsaturated items; using "
              f"{out['threshold']:g}")
    print(f"strata {a.model}: threshold {out['threshold']:g}; items with |margin| < T: "
          + ", ".join(f"T={t}: {n}" for t, n in rule["n_unsaturated_at"].items()))
    print(f"  {c['n_unsaturated']} of {c['n_items']} items unsaturated; saturated {c['n_saturated']} (reject "
          f"{c['n_saturated_reject']}, approve {c['n_saturated_approve']}); approve-side (margin > 0) {out['approve_side']['n']}")
    print(f"-> {dest}\nsha256 {sha256(dest)}")
    return out


if __name__ == "__main__":
    main()
