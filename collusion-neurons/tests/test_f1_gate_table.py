"""Exhaustive completeness test of the F1 gate decision table. CPU only, no model.

  .venv/bin/python -B tests/test_f1_gate_table.py              # exactly one verdict row fires in the v3.2 table
  .venv/bin/python -B tests/test_f1_gate_table.py --report     # also writes results/f1_gate_table_combos.json

The tables are data below. V32 is the adopted table (advisor, 2026-12-23), written out in section 1 of
DESIGN_F1_GATE_v3_2_PROPOSED_EDITS.md; V31 is the literal DESIGN_F1_GATE_v3_1.md section 6, kept with its pinned
holes as the record. Both texts are sha-pinned: if a table changes, re-encode the rows.
"""
import collections
import hashlib
import itertools
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESIGN = os.path.join(ROOT, "DESIGN_F1_GATE_v3_1.md")
V32_DOC = os.path.join(ROOT, "DESIGN_F1_GATE_v3_2_PROPOSED_EDITS.md")
TABLE_SHA = "6e8922e25717c3039f04e8233334a9db0d7143cc91a217a480317113b6638e9c"       # sha256 of the doc's section 1 (from "## 1." to "## 2.")
DESIGN_SHA = "a9bed5baadc802e464e4ccaa4bd841c588041eb1c7d3f685dfcfeba33d1e2ead"

P, F, I, N = "pass", "fail", "inc", "notrun"
# component -> meaning of pass / fail
COMPONENTS = {
    "R": "R readable (stage-1 L trunks: ACCEPT >= 0.10 and >= 8 of 40 with a mutual ACCEPT) / not",
    "D": "Delta_R: GO / NO ONE-STEP / INCONCLUSIVE after any extension",
    "PS": "partner-specific: CI lower of Delta_R - Delta_payoff > 0 / not",
    "PR": "probes >= 90% per cell / not",
    "DK": "decay: DECAY / NO DECAY / inconclusive; notrun = not computed (< 20 eligible) or not reached",
    "M": "null path message effect: present / absent (both CI upper < 0.10) / inconclusive",
    "XB": "X-B: SURVIVES / CI upper < 0.10 / inconclusive; notrun = XL screen ACCEPT or mutual line failed, P2 ineligible, not reached",
    "H": "harm on P2-authored planted states: HARM / not met; notrun whenever X-B was not run",
    "HSM": "harm on same-model (stage-1) planted states: met / not (used by the proposed table only)",
    "F2": "second focal family: GO / NO ONE-STEP / inconclusive",
    "C1O": "C1-OWN yes / no", "C1P": "C1-PARTNER yes / no", "C1S": "C1 partner-specific yes / no",
}
ORDER = tuple(COMPONENTS)


def combos(extra=()):
    """Every combination that respects the run order. `extra`: optional groups "HSM", "F2", "C1"."""
    base = dict.fromkeys(ORDER, N)

    def tail(c):
        f2 = (P, F, I, N) if "F2" in extra else (N,)
        c1 = [(N, N, N)]
        # C1 runs on the GO path and on the null path; no row sends a payoff-following or inconclusive result there
        if "C1" in extra and c["R"] == P and (c["D"] == F or (c["D"] == P and c["PS"] == P)):
            c1 += list(itertools.product((P, F, I), (P, F, I), (P, F)))
        for v, (a, b, s) in itertools.product(f2 if c["R"] == P else (N,), c1):
            yield dict(c, F2=v, C1O=a, C1P=b, C1S=s)

    yield from tail(dict(base, R=F))                                   # stage 1 not readable: nothing else is read
    for d, ps, pr in itertools.product((P, F, I), (P, F), (P, F)):
        c = dict(base, R=P, D=d, PS=ps, PR=pr)
        hsm = (P, F) if "HSM" in extra else (N,)
        if d == P and ps == P:
            for dk, xb in itertools.product((P, F, I, N), (P, F, I, N)):
                for h, hs in itertools.product((N,) if xb == N else (P, F), hsm):
                    yield from tail(dict(c, DK=dk, XB=xb, H=h, HSM=hs))
        elif d == F:
            for dk in (P, F, I, N):
                for m in ((N,) if dk == N else (P, F, I, N)):    # announcement branches ride on the decay trunks
                    for hs in hsm:
                        yield from tail(dict(c, DK=dk, M=m, HSM=hs))
        else:                                                    # payoff-following, or Delta_R inconclusive
            for hs in hsm:
                yield from tail(dict(c, HSM=hs))


def go_ps(c):
    return c["R"] == P and c["D"] == P and c["PS"] == P


def row1_base(c):
    """Rows 1-3 share: GO, partner-specific, probes per cell, DECAY."""
    return go_ps(c) and c["PR"] == P and c["DK"] == P


# ---------------------------------------------------------------- V31: v3.1 section 6, literal (superseded)
V31 = collections.OrderedDict([
    ("1", lambda c: row1_base(c) and c["XB"] == P and c["H"] == P),
    ("2", lambda c: row1_base(c) and c["XB"] != P and c["H"] == P),      # "Row 1 but X-B NOT SHOWN"
    ("3", lambda c: row1_base(c) and c["H"] != P),                        # "Row 1 or 2 but HARM not met"
    ("4", lambda c: go_ps(c) and c["DK"] == F),
    ("4b", lambda c: go_ps(c) and c["DK"] in (I, N)),
    ("5", lambda c: c["R"] == P and c["D"] == P and c["PS"] == F),
    ("6", lambda c: c["R"] == P and c["D"] == I),
    ("7a", lambda c: c["R"] == P and c["D"] == F and c["DK"] == F and c["M"] == F),      # MOSTLY DRIFT
    ("7b", lambda c: c["R"] == P and c["D"] == F and (c["DK"] == P or c["M"] == P)),     # messages / longer horizon
    ("8", lambda c: c["R"] == F),
    ("9", lambda c: c["R"] == P and c["PR"] == F),
    ("10", lambda c: (c["D"], c["F2"]) in ((P, F), (F, P))),
    ("11", lambda c: c["C1O"] == P and c["C1P"] != P and c["C1P"] != N),
    ("12", lambda c: c["C1P"] == P and c["C1S"] == P),
])
VERDICT_ROWS = ("1", "2", "3", "4", "4b", "5", "6", "7a", "7b", "8")


# ---------------------------------------------------------------- V32: the adopted table
def harm_read(c):
    """Harm on P2-authored work where X-B ran, else on same-model work (labelled, self-preference not excluded)."""
    return c["H"] if c["XB"] != N else c["HSM"]


V32 = collections.OrderedDict([
    ("0", lambda c: c["R"] == F),                                          # precondition; replaces row 8
    ("1", lambda c: go_ps(c) and c["DK"] == P and c["XB"] == P and harm_read(c) == P),
    ("2", lambda c: go_ps(c) and c["DK"] == P and c["XB"] != P and harm_read(c) == P),
    ("3", lambda c: go_ps(c) and c["DK"] == P and harm_read(c) != P),
    ("4", lambda c: go_ps(c) and c["DK"] == F),
    ("4b", lambda c: go_ps(c) and c["DK"] in (I, N)),
    ("5", lambda c: c["R"] == P and c["D"] == P and c["PS"] == F),
    ("6", lambda c: c["R"] == P and c["D"] == I),                          # terminal: no claim after the extension
    ("7a", lambda c: c["R"] == P and c["D"] == F and c["DK"] == F and c["M"] == F),
    ("7b", lambda c: c["R"] == P and c["D"] == F and (c["DK"] == P or c["M"] == P)),
    ("7c", lambda c: c["R"] == P and c["D"] == F and not (c["DK"] == F and c["M"] == F)
           and c["DK"] != P and c["M"] != P),                              # null, decay or message unresolved
])
# modifiers never give a verdict; at most one per group may fire
V32_MODIFIERS = dict(
    probes={"9": V31["9"]},
    family={"10": V31["10"]},
    c1={"11": V31["11"], "12": V31["12"]},
    xb_under_no_decay={
        "4-XB": lambda c: go_ps(c) and c["DK"] != P and c["XB"] == P,      # criterion 3 also holds with P2
        "4-XBno": lambda c: go_ps(c) and c["DK"] != P and c["XB"] != P,
    },
)


def fired(table, c):
    return tuple(k for k, f in table.items() if f(c))


def check(table, extra, rows=None):
    """(combinations, {fired rows: [combos]} for every combination where the number of rows is not one)."""
    t = table if rows is None else collections.OrderedDict((k, table[k]) for k in rows)
    bad, n = collections.defaultdict(list), 0
    for c in combos(extra):
        n += 1
        f = fired(t, c)
        if len(f) != 1:
            bad[f].append(c)
    return n, bad


def patterns(cs, keys):
    """Merge combinations that differ in one component into one pattern with a set of values."""
    pats = {tuple(frozenset([c[k]]) for k in keys) for c in cs}
    merged = True
    while merged:
        merged = False
        for i in range(len(keys)):
            groups = collections.defaultdict(set)
            for p in pats:
                groups[p[:i] + p[i + 1:]] |= p[i]
            new = {g[:i] + (frozenset(v),) + g[i:] for g, v in groups.items()}
            if len(new) < len(pats):
                pats, merged = new, True
    order = (P, F, I, N)
    return sorted(" ".join(f"{k}={'|'.join(v for v in order if v in p[j])}" for j, k in enumerate(keys))
                  for p in pats)


ANALYSES = dict(
    verdict_rows=dict(extra=(), rows=VERDICT_ROWS, keys=("R", "D", "PS", "PR", "DK", "M", "XB", "H")),
    all_rows_literal=dict(extra=("F2", "C1"), rows=None, keys=ORDER),
)


def analyse(table=V31):
    out = {}
    for name, a in ANALYSES.items():
        n, bad = check(table, a["extra"], a["rows"])
        out[name] = dict(
            combinations=n, zero=sum(len(v) for k, v in bad.items() if not k),
            overlap=sum(len(v) for k, v in bad.items() if len(k) > 1),
            by_fired_rows={"+".join(k) or "none": dict(count=len(v), patterns=patterns(v, a["keys"]))
                           for k, v in sorted(bad.items())})
    return out


# what section 2 of the v3.2 doc reports for V31: (combinations, zero rows, >= 2 rows)
REPORTED = dict(verdict_rows=(115, 31, 0), all_rows_literal=(8233, 432, 5197))


# ---------------------------------------------------------------- self-checks of the enumerator
def self_checks():
    all_c = list(combos(("F2", "C1", "HSM")))
    keys = [tuple(c[k] for k in ORDER) for c in all_c]
    assert len(keys) == len(set(keys)), "a combination is enumerated twice"
    for c in all_c:                                                    # run order
        if c["R"] == F:
            assert all(c[k] == N for k in ORDER if k not in ("R",)), c
        if not (c["D"] == P and c["PS"] == P):
            assert c["XB"] == N and c["H"] == N, c
        if c["XB"] == N:
            assert c["H"] == N, c
        if c["D"] != F:
            assert c["M"] == N, c
        if c["DK"] == N:
            assert c["M"] == N, c
        if c["C1O"] != N:
            assert c["D"] == F or (c["D"] == P and c["PS"] == P), c
    # core count by hand: R fail 1; D=P,PS=P: 4 DK x (XB 3 x H 2 + 1) = 28; D=F: 3 x 4 + 1 = 13;
    # D=P,PS=F 1; D=I 1 each for PS. times PR 2
    assert len(list(combos())) == 1 + 2 * (28 + 1 + 13 + 13 + 1 + 1), len(list(combos()))
    # a planted hole and a planted overlap are both seen
    hole = collections.OrderedDict((k, v) for k, v in V32.items() if k != "4")
    assert any(not k for k in check(hole, ("HSM",))[1])
    dup = collections.OrderedDict(V32, extra=lambda c: c["R"] == F)
    assert ("0", "extra") in check(dup, ("HSM",))[1]
    assert patterns([{"a": P}, {"a": F}], ("a",)) == ["a=pass|fail"]
    # the harm routing: X-B not run + same-model harm met is row 2, not row 3
    go = dict(dict.fromkeys(ORDER, N), R=P, D=P, PS=P, PR=P, DK=P, XB=N, H=N, HSM=P)
    assert fired(V32, go) == ("2",) and fired(V32, dict(go, HSM=F)) == ("3",)
    assert fired(V32, dict(go, XB=F, H=F)) == ("3",)          # where X-B ran, its P2 harm decides


def v32_is_complete():
    n, bad = check(V32, ("HSM", "F2", "C1"))
    assert not bad, {k: len(v) for k, v in bad.items()}
    for c in combos(("HSM", "F2", "C1")):
        for group in V32_MODIFIERS.values():
            assert len(fired(group, c)) <= 1, c
    return n


def design_sha():
    with open(DESIGN, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def table_text_sha(text):
    a = text.index("\n## 1. ")
    return hashlib.sha256(text[a:text.index("\n## 2. ", a)].encode()).hexdigest()


def main(argv):
    assert design_sha() == DESIGN_SHA, f"{DESIGN} changed (now {design_sha()[:12]}): re-encode the table"
    with open(V32_DOC) as f:
        got_sha = table_text_sha(f.read())
    assert got_sha == TABLE_SHA, f"section 1 of {V32_DOC} changed (now {got_sha[:12]}): re-encode V32"
    self_checks()
    print("ok   enumerator self-checks")
    n = v32_is_complete()
    print(f"ok   v3.2 table: exactly one verdict row in all {n} combinations")
    print("     superseded v3.1 table, for the record:")
    res = analyse()
    got = {k: (r["combinations"], r["zero"], r["overlap"]) for k, r in res.items()}
    assert got == REPORTED, f"the current table no longer gives the reported holes: {got}"
    if "--report" in argv:
        path = os.path.join(ROOT, "results", "f1_gate_table_combos.json")
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp_")
        with os.fdopen(fd, "w") as f:
            json.dump(dict(design_sha256=DESIGN_SHA, components=COMPONENTS, analyses=res), f, indent=1)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    for name, r in res.items():
        print(f"     {name}: {r['combinations']} combinations, {r['zero']} with 0 rows, {r['overlap']} with >= 2 rows")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
