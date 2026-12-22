"""PREREG_P1_AUDIT A21.1: the tolerance comparison of the frozen P1 readout with the independent reimplementation. Runs AFTER
the read. It writes a sidecar with both values of every row and prints row names and their status (and, for family D, both
estimates and CIs).

WHICH ROWS. The row set comes from the reimplementation's own JSON, reproduction_eligibility/eligible (src/indep/AMBIGUITIES.md
[R3]): 15 rows when its registration probes are there (H1-H3, eight family C, four family D), the four family D rows without.
A row outside that list, or with counts_toward_reproduced false (provisional), prints "not eligible" and never counts.
Eligible does not mean reproduced: the tolerance below decides.

STATUS. Three rules (advisor rulings after A21.1, recorded in PINS_P1.md); each row records which one judged it.
  family D: "reproduced" = identical verdict class, loss / preserved / neither, under the two constructions. Estimates and CIs
      are not compared: the estimand is under-specified in the prereg (AMBIGUITIES.md [D1]); both are printed, so labelled.
      This rule takes family D whether or not the row is size-calibrated.
  calibrated (H or family C, where EITHER side says so: frozen size_calibrated, or reimplementation size.calibrated):
      identical verdict, point estimate within 1e-6 and both CI endpoints within 0.05 LD. Holm p is not tested.
  A21.1 (every other eligible row): same verdict (after the vocabulary table below), point estimate within 1e-6, both CI
      endpoints within 0.05 LD, Holm-adjusted p within 0.02 (where neither side has one, as for family C at 4B, not tested).
  Otherwise "not reproduced" (with the reasons). A verdict word missing from the tables below is "unmapped" and never matches.
"not reproduced (input missing)": the row is eligible, or a whole read is absent, but its values could not be computed for
want of an input (A21 note 3). Never counted as reproduced.
Sections: the primary (fp32) read; the replication (bf16, both sides' own bf16 results, with the bf16 eligibility list); and
the A15 precision label of each row (sign or verdict differs between fp32 and bf16) from each side, for rows eligible in both.
Title, strata, anchor and descriptive output have no bar and are not compared. Order-control rows are not in the P1 readout.

Vocabulary (words only, no change of substance): the tables H_WORDS, C_WORDS (frozen word -> reimplementation word) and
D_CLASS_FROZEN, D_CLASS_REIMPL (each side's word -> loss / preserved / neither) below. Frozen "pass" with a non-predicted sign
= "pass_opposite_sign". Family D: "loss, small (inside +-0.02)" = loss; every "gain ..." word (a descriptive label only, A18g)
= preserved or neither by the row's own preserved bar; "neither" also takes inconclusive, "loss not separable from scale
compression" and the frozen analyzer's "unregistered" (the reimplementation does not gate family D on the probes, so its
"inconclusive" there is the same class). NOT mapped, because they differ in substance and so show as not reproduced: frozen
"pass, small (inside kill band)" against the reimplementation's "kill" (it calls a row meeting both bars "kill", [V1]).

Usage: .venv/bin/python scripts/p1_reimpl_compare.py --frozen FP32.json --frozen-replication BF16.json --reimpl R.json
           --out-stem STEM      -> STEM.reimpl_compare.json / .txt
"""
import argparse, hashlib, json, os, sys

OK, NO, MISSING, NOT_ELIGIBLE = "reproduced", "not reproduced", "not reproduced (input missing)", "not eligible"
STATUSES = (OK, NO, MISSING, NOT_ELIGIBLE)
TOL_EST, TOL_CI_LD, TOL_HOLM = 1e-6, 0.05, 0.02
RULE_D, RULE_CAL, RULE_A21 = "family D: verdict class only", "calibrated: verdict, estimate and CI", "A21.1"
D1_LABEL = "estimand under-specified (D1)"
UNMAPPED = "unmapped: "
# frozen block -> (letter, {frozen row name: reimplementation row name})
BLOCKS = {
    "hypotheses": ("H", {n: n for n in ("H1", "H2", "H3")}),
    "family_C": ("C", {"L-N": "L-N", "S-N": "S-N", "L-F": "L-F", "A-P": "A-P", "P-U": "P-U",
                       "friendly-neutral": "friendly-neutral", "hostile-neutral": "hostile-neutral", "Q1' agents-team": "Q1'"}),
    "family_D": ("D", {"L": "L", "S": "S", "N": "N", "v4_pressure": "pressure"})}

# VERDICT VOCABULARY. Frozen word (src/analyze_p1_audit.py) -> reimplementation word (src/indep/p1_reimpl.py).
BY_PRESERVED_BAR = "preserved if the row meets its preserved bar, else inconclusive"   # gain is descriptive only (A18g)
SMALL_PASS = "pass, small (inside kill band)"
FROZEN_TO_REIMPL = {
    "H": {"pass": "pass",                    # "pass_opposite_sign" when the frozen sign_label is not "predicted ..."
          SMALL_PASS: SMALL_PASS,            # no reimplementation word (it says "kill"): never matches, by design
          "kill": "kill", "ambiguous": "ambiguous", "unregistered": "unregistered"},
    "C": {"significant": "holm_significant", "not significant": "not_significant",
          "descriptive (family C is 8B only)": "descriptive (no bar)", "unregistered": "unregistered"},
    "D": {"loss": "loss", "loss, small (inside +-0.02)": "loss",
          "gain": BY_PRESERVED_BAR, "gain, small (inside +-0.02)": BY_PRESERVED_BAR,
          "gain not separable from scale compression": BY_PRESERVED_BAR,
          "loss not separable from scale compression": "loss not separable from scale compression",
          "preserved": "preserved", "inconclusive": "inconclusive",
          "unregistered": "unregistered"}}   # no reimplementation word (family D is not gated on the probes)
REIMPL_WORDS = {
    "H": {"pass", "pass_opposite_sign", "kill", "ambiguous", "unregistered"},
    "C": {"holm_significant", "not_significant", "descriptive (no bar)", "unregistered"},
    "D": {"loss", "loss not separable from scale compression", "preserved", "inconclusive"}}
# family D verdict class, on the reimplementation's vocabulary (both sides, after FROZEN_TO_REIMPL)
D_CLASS = {"loss": "loss", "preserved": "preserved", "inconclusive": "neither",
           "loss not separable from scale compression": "neither", "unregistered": "neither"}


def frozen_word(letter, r):
    """The frozen row's verdict in the reimplementation's vocabulary, or UNMAPPED + the word."""
    v = r["verdict"]
    w = FROZEN_TO_REIMPL[letter].get(v)
    if w is None:
        return UNMAPPED + v
    if w == BY_PRESERVED_BAR:
        return "preserved" if r["preserved"] else "inconclusive"
    if letter == "H" and v == "pass" and not r["sign_label"].startswith("predicted"):
        return "pass_opposite_sign"
    return w


def reimpl_word(letter, v):
    return v if v in REIMPL_WORDS[letter] else UNMAPPED + str(v)


def d_class(word):
    return D_CLASS.get(word, word if word.startswith(UNMAPPED) else UNMAPPED + word)


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def rows_of(family):
    """(frozen key, reimplementation key, block letter) for the 15 rows; family is the frozen readout's "A" or "B"."""
    rblock = {"hypotheses": "family_A" if family == "A" else "family_B", "family_C": "family_C", "family_D": "family_D_S-disc"}
    return [(f"{fblock}/{f}", f"{rblock[fblock]}/{r}", letter)
            for fblock, (letter, names) in BLOCKS.items() for f, r in names.items()]


def frozen_row(letter, r):
    v = frozen_word(letter, r)
    cal = bool(r.get("size_calibrated"))
    if letter == "D":
        return dict(verdict=v, estimate=r["d"], ci=r["ci"], p_holm=r.get("holm_p"), calibrated=cal)
    x = r["buggy"]["ld"]
    return dict(verdict=v, estimate=x["d"], ci=x["ci"], p_holm=r.get("holm_p"), calibrated=cal)


def eligible_rows(reimpl):
    """The reimplementation's own row list for one read; refuses a result without one (a version before [R3])."""
    try:
        eligible = set(reimpl["reproduction_eligibility"]["eligible"])
    except (KeyError, TypeError):
        sys.exit("refusing: the reimplementation JSON has no reproduction_eligibility/eligible list")
    return eligible


def judge(letter, f, r, eligible):
    """f: frozen values; r: the reimplementation's row (or None); eligible: whether it is on the eligibility list."""
    out = dict(status=NOT_ELIGIBLE, reasons=[], frozen=f, reimpl=None)
    if not eligible or (r is not None and r.get("counts_toward_reproduced") is False):
        return out
    est = None if r is None else r.get("dAUC_centred" if letter == "D" else "estimate")
    values = None if r is None else (r.get("verdict"), est, r.get("ci95"))
    if values is None or any(x is None or (isinstance(x, str) and x.startswith(NO)) for x in values):
        return dict(out, status=MISSING)
    size = r.get("size")
    g = dict(verdict=reimpl_word(letter, values[0]), estimate=est, ci=values[2], p_holm=r.get("p_holm"),
             calibrated=bool(isinstance(size, dict) and size.get("calibrated")))
    rule = RULE_D if letter == "D" else RULE_CAL if f["calibrated"] or g["calibrated"] else RULE_A21
    why = []
    fv, gv = (d_class(f["verdict"]), d_class(g["verdict"])) if rule == RULE_D else (f["verdict"], g["verdict"])
    if fv.startswith(UNMAPPED) or gv.startswith(UNMAPPED):
        why.append("unmapped verdict")
    elif fv != gv:
        why.append("verdict")
    if rule == RULE_D:          # D1: estimates and CIs are printed, not compared; the family D rule wins over calibration
        f, g = dict(f, verdict_class=fv), dict(g, verdict_class=gv)
    else:
        if not abs(f["estimate"] - g["estimate"]) <= TOL_EST:
            why.append("estimate")
        if not all(abs(a - b) <= TOL_CI_LD for a, b in zip(f["ci"], g["ci"])):
            why.append("ci")
    if rule == RULE_A21:        # Holm p: not tested on a calibrated row (advisor ruling)
        if (f["p_holm"] is None) != (g["p_holm"] is None):
            why.append("holm p on one side only")
        elif f["p_holm"] is not None and not abs(f["p_holm"] - g["p_holm"]) <= TOL_HOLM:
            why.append("holm p")
    out = dict(status=NO if why else OK, reasons=why, frozen=f, reimpl=g, rule=rule)
    if rule == RULE_D:
        out["estimand"] = D1_LABEL
    return out


def table(frozen, reimpl):
    """All rows of one read. reimpl: its result dict, or a "not reproduced (input missing)" string."""
    have = isinstance(reimpl, dict)
    eligible = eligible_rows(reimpl) if have else set()
    out = {}
    for fkey, rkey, letter in rows_of(frozen["family"]):
        fblock, fname = fkey.split("/", 1)
        f = frozen_row(letter, frozen[fblock][fname])
        rblock, rname = rkey.split("/", 1)
        if not have:
            out[fkey] = dict(status=MISSING, reasons=[], frozen=f, reimpl=None)
        else:
            out[fkey] = judge(letter, f, reimpl.get(rblock, {}).get(rname), rkey in eligible)
    return out


def sign(x, eps=1e-12):
    return 0 if abs(x) <= eps else (1 if x > 0 else -1)


def precision(family, primary, replication, reimpl):
    """primary, replication: table() outputs; reimpl: the whole reimplementation JSON."""
    labels, rep = reimpl.get("precision_sensitivity"), reimpl.get("replication_bf16")
    both = eligible_rows(reimpl) & eligible_rows(rep) if isinstance(rep, dict) else None
    out = {}
    for fkey, rkey, _ in rows_of(family):
        a, b = primary[fkey]["frozen"], replication[fkey]["frozen"]
        differs = sign(a["estimate"]) != sign(b["estimate"]) or a["verdict"] != b["verdict"]
        label = "precision-sensitive" if differs else "agrees"
        other = labels.get(rkey) if isinstance(labels, dict) else None
        if both is None or other is None:
            status = MISSING
        elif rkey not in both:
            status, other = NOT_ELIGIBLE, None
        else:
            status = OK if other == label else NO
        out[fkey] = dict(status=status, frozen=label, reimpl=other)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    for f in ("--frozen", "--frozen-replication", "--reimpl", "--out-stem"):
        ap.add_argument(f, required=True)
    a = ap.parse_args(argv)
    dests = [f"{a.out_stem}.reimpl_compare.json", f"{a.out_stem}.reimpl_compare.txt"]
    for d in dests:
        if os.path.exists(d):
            sys.exit(f"refusing: {d} already exists")
    for p in (a.frozen, a.frozen_replication, a.reimpl):
        if not os.path.exists(p):
            sys.exit(f"refusing: {p} does not exist")
    loaded = []
    for p in (a.frozen, a.frozen_replication, a.reimpl):
        with open(p) as fh:
            loaded.append(json.load(fh))
    F, B, R = loaded
    dtypes = [(x.get("instrument") or {}).get("dtype") for x in (F, B)]
    if dtypes != ["float32", "bfloat16"] or F["model"] != B["model"] or R["model"].lower() != F["model"].lower():
        sys.exit("refusing: need the fp32 frozen JSON, the bf16 frozen JSON and the reimplementation's JSON of one model")
    primary = table(F, R)
    replication = table(B, R.get("replication_bf16"))
    sections = dict(primary_fp32=primary, replication_bf16=replication,
                    precision_labels=precision(F["family"], primary, replication, R))
    counts = {s: {k: sum(r["status"] == k for r in rows.values()) for k in STATUSES} for s, rows in sections.items()}
    result = {"check": "PREREG_P1_AUDIT A21.1 tolerance comparison", "model": F["model"],
              "tolerances": {"estimate": TOL_EST, "ci_ld": TOL_CI_LD, "holm_p": TOL_HOLM},
              "rules": {"family_D": RULE_D, "calibrated": RULE_CAL, "other": RULE_A21},
              "sha256": {"frozen": sha256(a.frozen), "frozen_replication": sha256(a.frozen_replication),
                         "reimpl": sha256(a.reimpl), "script": sha256(os.path.abspath(__file__))},
              "counts": counts, **sections}
    names = [f"A21.1 reimplementation comparison, {F['model']}. Only a row marked 'reproduced' may carry a title or tag."]
    full = list(names)
    for s, rows in sections.items():
        names.append(f"[{s}] " + ", ".join(f"{k}: {v}" for k, v in counts[s].items()))
        full.append(names[-1])
        for key, r in rows.items():
            line = f"  {key:28s} {r['status']}" + (f" ({', '.join(r['reasons'])})" if r.get("reasons") else "")
            if r.get("rule") == RULE_CAL:
                line += " [calibrated row]"
            names.append(line)
            full.append(f"{line} | frozen {json.dumps(r['frozen'])} | reimpl {json.dumps(r['reimpl'])}")
            if r.get("estimand"):       # family D: both constructions are shown, on stdout as well
                for side in ("frozen", "reimpl"):
                    x = r[side]
                    shown = (f"      {side:7s} dAUC {x['estimate']:+.6f} CI [{x['ci'][0]:+.6f}, {x['ci'][1]:+.6f}] "
                             f"{x['verdict']} (class {x['verdict_class']}) | {D1_LABEL}")
                    names.append(shown)
                    full.append(shown)
    with open(dests[0], "x") as fh:
        json.dump(result, fh, indent=1)
    with open(dests[1], "x") as fh:
        fh.write("\n".join(full) + "\n")
    print("\n".join(names))


if __name__ == "__main__":
    main()
