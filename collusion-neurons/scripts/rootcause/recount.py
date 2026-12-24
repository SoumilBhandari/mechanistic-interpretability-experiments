#!/usr/bin/env python3
"""Recount defects per ROOTCAUSE class per day (the recurrence metric). Inputs: defects_quality_log.jsonl (extracted
from results/quality_log.md; append new rows at each recount) and the advisor error log in ADVISOR.md ("Error N").
Usage: recount.py [--since YYYY-MM-DD]   Prints class x day counts and the late share (found after data/freeze)."""
import argparse, collections, json, os, re
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CLASS = {  # extraction label -> ROOTCAUSE class
    "instrument-unvalidated": "C1", "rule-unsimulated": "C1", "pipeline-silent-failure": "C1",
    "other:vacuous-or-missing-test": "C1", "other:test-coverage-gap": "C1",
    "env-mismatch": "C2",
    "claim-exceeds-test": "C3", "aggregation-mismatch": "C3", "confound-unnamed": "C3", "other:omitted-evidence": "C3",
    "stale-propagation": "C4", "cited-from-memory": "C4", "other:untraced-number": "C4",
    "prose-code-mismatch": "C5", "other:missing-implementation": "C5", "other:unpinned-or-stale-pin": "C5",
    "other:unpinned-default": "C5", "other:missing-required-artifact": "C5", "other:missing-registry-row": "C5",
    "other:uncommitted-evidence": "C5", "other:underspecified-rule": "C5",
    "coordination": "C12",
    "accounting-bypass": "C6", "code-bug-other": "C7", "frozen-artifact-edit": "C9",
    "yield/format-unmeasured": "C10", "other:blinding-leak": "C11", "other:shared-scratch": "C11", "other:privacy-leak": "C11",
}
ADVISOR_ERR = {1: "C3", 2: "C3", 3: "C3", 4: "C1", 5: "C3", 6: "C3", 7: "C3", 8: "C3", 9: "C1", 10: "C3", 11: "C3",
               12: "C3", 13: "C4", 14: "C3", 15: "C4", 16: "C8", 17: "C3", 18: "C1"}


def lit_misses(path):
    """C13: the Researcher's miss log. Table rows `| date | paper | found at | should have been caught at | search ... |`;
    counts by the 'should have been caught at' stage (idea / design / build / write-up)."""
    if not os.path.exists(path):
        return None
    c = collections.Counter()
    for ln in open(path, encoding="utf-8"):
        f = [x.strip() for x in ln.strip().strip("|").split("|")]
        if ln.startswith("|") and len(f) >= 4 and re.match(r"\d{4}-\d{2}-\d{2}", f[0]):
            c[f[3].lower() or "?"] += 1
    return c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--since", default="")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(HERE, "defects_quality_log.jsonl")) if l.strip()]
    tab, late = collections.defaultdict(collections.Counter), collections.Counter()
    for r in rows:
        d = str(r.get("date", ""))[:10]
        if d < a.since: continue
        c = CLASS.get(r["class"], "other")
        tab[c][d] += 1; late[c] += r.get("late") is True
    days = sorted({d for c in tab.values() for d in c})
    print("class " + " ".join(days) + "  total late")
    for c in sorted(tab, key=lambda k: -sum(tab[k].values())):
        print(f"{c:5} " + " ".join(f"{tab[c][d]:10}" for d in days) + f"  {sum(tab[c].values()):5} {late[c]:4}")
    lit = lit_misses(os.path.join(ROOT, "lit_MISSES.md"))
    if lit is None:
        print("C13 literature misses: lit_MISSES.md not found (Researcher's log; format in ROOTCAUSE.md)")
    else:
        print(f"C13 literature misses: {sum(lit.values())} total; by stage it should have been caught: {dict(lit)}")
    errs = collections.Counter(ADVISOR_ERR.values())
    print("advisor errors 1-18 by class:", dict(errs))


if __name__ == "__main__":
    main()
