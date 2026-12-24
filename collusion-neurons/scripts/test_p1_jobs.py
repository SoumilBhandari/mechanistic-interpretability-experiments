"""Synthetic tests of the P1 job side: scripts/p1_reimpl_compare.py (A21.1 and the eligibility list), scripts/p1_mark_control.py
and the shell logic of the held P1 specs. No P1 output is opened; everything runs in a temporary directory.

Usage: .venv/bin/python scripts/test_p1_jobs.py [--e2e DIR]
--e2e DIR also runs the comparison on real analyzer output of synthetic data: DIR/frozen.json (frozen analyzer) and
DIR/reimpl.json (p1_reimpl.py with --replication).
"""
import contextlib, copy, io, json, os, re, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from _spec_lookup import find_spec
import p1_reimpl_compare as CMP
import p1_mark_control as MC

TMP = tempfile.mkdtemp(prefix="p1jobs_test_")
PASS_LINE = lambda t: print(t + " -> OK", flush=True)


def dump(name, obj):
    path = f"{TMP}/{name}"
    with open(path, "w") as fh:
        fh.write(obj if isinstance(obj, str) else json.dumps(obj))
    return path


def refuses(fn, argv, text):
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            fn(argv)
    except SystemExit as e:
        assert text in str(e.code), (text, e.code)
        return
    raise AssertionError(f"accepted: {argv}")


# ---------------------------------------------------------------- comparison fixtures
def frozen(family="A", dtype="float32", model="8b"):
    def ld(est):
        return {"buggy": {"ld": {"d": est, "ci": [est - 0.2, est + 0.2], "p": 0.01}}}
    H = {n: dict(ld(0.6), verdict="pass", sign_label="predicted (+)", holm_p=0.01) for n in ("H1", "H2", "H3")}
    C = {n: dict(ld(0.3), verdict="significant", holm_p=0.02) for n in CMP.BLOCKS["family_C"][1]}
    if family == "B":
        for r in C.values():
            r["verdict"] = "descriptive (family C is 8B only)"
            del r["holm_p"]
    D = {n: dict(d=-0.01, ci=[-0.015, -0.005], holm_p=0.2, verdict="inconclusive", preserved=False)
         for n in CMP.BLOCKS["family_D"][1]}
    return dict(family=family, model=model, instrument={"dtype": dtype}, hypotheses=H, family_C=C, family_D=D)


def reimpl_like(f, probes=True):
    """A reimplementation result that agrees with `f` on every row (vocabulary translated by hand, not by the code under test)."""
    fam = "family_A" if f["family"] == "A" else "family_B"
    words = {"significant": "holm_significant", "descriptive (family C is 8B only)": "descriptive (no bar)"}
    prov = "provisional (registration ungated)"
    out = {fam: {}, "family_C": {}, "family_D_S-disc": {}}
    for n, r in f["hypotheses"].items():
        out[fam][n] = dict(estimate=r["buggy"]["ld"]["d"], ci95=r["buggy"]["ld"]["ci"], p_holm=r["holm_p"], verdict="pass")
    for n, r in f["family_C"].items():
        out["family_C"][CMP.BLOCKS["family_C"][1][n]] = dict(estimate=r["buggy"]["ld"]["d"], ci95=r["buggy"]["ld"]["ci"],
                                                             p_holm=r.get("holm_p"), verdict=words[r["verdict"]])
    for n, r in f["family_D"].items():
        out["family_D_S-disc"][CMP.BLOCKS["family_D"][1][n]] = dict(dAUC_centred=r["d"], ci95=r["ci"], p_holm=r["holm_p"],
                                                                    verdict=r["verdict"])
    eligible, excluded = [], []
    for block, rows in out.items():
        for n, r in rows.items():
            ok = probes or block == "family_D_S-disc"
            r["counts_toward_reproduced"] = ok
            if not ok:
                r["verdict"] = prov
            (eligible if ok else excluded).append(f"{block}/{n}")
    out["reproduction_eligibility"] = {"eligible": sorted(eligible), "excluded_provisional": sorted(excluded)}
    return out


def whole(primary, replication):
    fam = "family_A" if "family_A" in primary else "family_B"
    prec = {f"{b}/{n}": "agrees" for b in (fam, "family_C", "family_D_S-disc") for n in primary[b]}
    return dict(primary, model="8B" if fam == "family_A" else "4B",
                replication_bf16=replication, precision_sensitivity=prec)


def status(table):
    return {k: r["status"] for k, r in table.items()}


F = frozen()
R = reimpl_like(F)
assert len(R["reproduction_eligibility"]["eligible"]) == 15
t = CMP.table(F, R)
assert len(t) == 15 and set(status(t).values()) == {CMP.OK}
PASS_LINE("(e1) with probes: 15 eligible rows, all agreeing rows reproduced")

R0 = reimpl_like(F, probes=False)
assert R0["reproduction_eligibility"]["eligible"] == [f"family_D_S-disc/{n}" for n in ("L", "N", "S", "pressure")]
s = status(CMP.table(F, R0))
assert all(v == (CMP.OK if k.startswith("family_D/") else CMP.NOT_ELIGIBLE) for k, v in s.items()) and list(s.values()).count(CMP.OK) == 4
# provisional rows never count, even if their verdict text is forced to agree and even if the list wrongly names them
forged = copy.deepcopy(R0)
forged["family_A"]["H1"]["verdict"] = "pass"
assert status(CMP.table(F, forged))["hypotheses/H1"] == CMP.NOT_ELIGIBLE
forged["reproduction_eligibility"]["eligible"].append("family_A/H1")
assert status(CMP.table(F, forged))["hypotheses/H1"] == CMP.NOT_ELIGIBLE
# a row left off the list is not eligible although its values agree
off = copy.deepcopy(R)
off["reproduction_eligibility"]["eligible"].remove("family_C/L-F")
s = status(CMP.table(F, off))
assert s["family_C/L-F"] == CMP.NOT_ELIGIBLE and list(s.values()).count(CMP.OK) == 14
PASS_LINE("(e2) without probes: 4 family D rows eligible, 11 'not eligible'; provisional or unlisted rows never reproduced")

# eligible is not reproduced: each tolerance by itself
def one(change, key="hypotheses/H1", frozen_change=None):
    f, r = copy.deepcopy(F), copy.deepcopy(R)
    if frozen_change:
        frozen_change(f)
    change(r)
    x = CMP.table(f, r)[key]
    return x["status"], x["reasons"]


h1 = lambda r: r["family_A"]["H1"]
d = lambda r: r["family_D_S-disc"]["L"]
fh1 = lambda f: f["hypotheses"]["H1"]
assert one(lambda r: h1(r).update(estimate=0.6 + 2e-6)) == (CMP.NO, ["estimate"])
assert one(lambda r: h1(r).update(estimate=0.6 + 5e-7)) == (CMP.OK, [])
assert one(lambda r: h1(r).update(ci95=[0.4 - 0.051, 0.8])) == (CMP.NO, ["ci"])
assert one(lambda r: h1(r).update(ci95=[0.4 - 0.049, 0.8])) == (CMP.OK, [])
assert one(lambda r: h1(r).update(p_holm=0.031)) == (CMP.NO, ["holm p"])
assert one(lambda r: h1(r).update(p_holm=None)) == (CMP.NO, ["holm p on one side only"])
assert one(lambda r: h1(r).update(verdict="kill")) == (CMP.NO, ["verdict"])
assert one(lambda r: h1(r).update(ci95="not reproduced (input missing)"))[0] == CMP.MISSING
assert one(lambda r: h1(r).pop("estimate"))[0] == CMP.MISSING
PASS_LINE("(e3) eligible rows are judged by the A21.1 tolerance; missing values read 'input missing'")

# family D: the verdict class alone decides
assert one(lambda r: d(r).update(dAUC_centred=0.3, ci95=[0.2, 0.4], p_holm=0.9), "family_D/L") == (CMP.OK, [])
assert one(lambda r: d(r).update(verdict="preserved"), "family_D/L") == (CMP.NO, ["verdict"])
assert one(lambda r: d(r).update(verdict="loss"), "family_D/L") == (CMP.NO, ["verdict"])
assert one(lambda r: d(r).update(verdict="preserved"), "family_D/L", lambda f: f["family_D"]["L"].update(verdict="loss")) == (CMP.NO, ["verdict"])
assert one(lambda r: d(r).update(verdict="loss not separable from scale compression"), "family_D/L") == (CMP.OK, [])   # neither / neither
# even a calibrated family D row is judged by the class only
assert one(lambda r: d(r).update(ci95=[0.2, 0.4]), "family_D/L", lambda f: f["family_D"]["L"].update(size_calibrated=True)) == (CMP.OK, [])
x = CMP.table(F, R)["family_D/L"]
assert x["rule"] == CMP.RULE_D and x["estimand"] == "estimand under-specified (D1)" and x["frozen"]["ci"] and x["reimpl"]["ci"]
PASS_LINE("(e6) family D: same class with another estimate and CI is reproduced; another class is not")

# calibrated rows: either side is enough, then verdict, estimate and CI count, Holm p does not
holm_off = lambda r: h1(r).update(p_holm=0.9)
cal_reimpl = lambda r: (holm_off(r), h1(r).update(size={"calibrated": True}))
cal_frozen = lambda f: fh1(f).update(size_calibrated=True)
assert one(holm_off) == (CMP.NO, ["holm p"])                                                 # neither side: A21.1
assert one(lambda r: (holm_off(r), h1(r).update(size={"calibrated": False})), frozen_change=lambda f: fh1(f).update(size_calibrated=False)) == (CMP.NO, ["holm p"])
assert one(holm_off, frozen_change=cal_frozen) == (CMP.OK, [])                               # frozen only
assert one(cal_reimpl) == (CMP.OK, [])                                                       # reimplementation only
assert one(lambda r: h1(r).update(p_holm=None), frozen_change=cal_frozen) == (CMP.OK, [])    # Holm p on one side: not tested
assert one(lambda r: h1(r).update(estimate=0.6 + 2e-6), frozen_change=cal_frozen) == (CMP.NO, ["estimate"])
assert one(lambda r: h1(r).update(estimate=0.6 + 5e-7, size={"calibrated": True})) == (CMP.OK, [])
assert one(lambda r: h1(r).update(estimate=0.7, p_holm=0.9, size={"calibrated": True})) == (CMP.NO, ["estimate"])
assert one(lambda r: h1(r).update(ci95=[0.4 - 0.051, 0.8]), frozen_change=cal_frozen) == (CMP.NO, ["ci"])
assert one(lambda r: h1(r).update(ci95=[0.4, 0.8 + 0.049]), frozen_change=cal_frozen) == (CMP.OK, [])
assert one(lambda r: h1(r).update(verdict="kill"), frozen_change=cal_frozen) == (CMP.NO, ["verdict"])
assert one(lambda r: h1(r).update(p_holm=0.9, size={"calibrated": True}), "hypotheses/H2") == (CMP.OK, [])   # per row
cC = lambda r: r["family_C"]["L-N"]
assert one(lambda r: cC(r).update(p_holm=0.9, size={"calibrated": True}), "family_C/L-N") == (CMP.OK, [])
assert one(lambda r: cC(r).update(estimate=0.3 + 2e-6, size={"calibrated": True}), "family_C/L-N") == (CMP.NO, ["estimate"])
c = copy.deepcopy(R)
c["family_A"]["H1"]["size"] = {"calibrated": True}
t = CMP.table(F, c)
assert t["hypotheses/H1"]["rule"] == CMP.RULE_CAL and t["hypotheses/H2"]["rule"] == CMP.RULE_A21
PASS_LINE("(e7) calibrated on either side: verdict, estimate (1e-6) and CI (0.05 LD) decide; Holm p is not tested")

# vocabulary, and the two differences that are deliberately not mapped
assert one(lambda r: h1(r).update(verdict="pass_opposite_sign"), frozen_change=lambda f: f["hypotheses"]["H1"].update(
    sign_label="reactance"))[0] == CMP.OK
assert one(lambda r: d(r).update(verdict="loss"), "family_D/L",
           lambda f: f["family_D"]["L"].update(verdict="loss, small (inside +-0.02)"))[0] == CMP.OK
assert one(lambda r: d(r).update(verdict="preserved"), "family_D/L",
           lambda f: f["family_D"]["L"].update(verdict="gain, small (inside +-0.02)", preserved=True))[0] == CMP.OK
assert one(lambda r: h1(r).update(verdict="kill"), frozen_change=lambda f: f["hypotheses"]["H1"].update(
    verdict="pass, small (inside kill band)")) == (CMP.NO, ["verdict"])
unreg = lambda f: f["family_D"]["L"].update(verdict="unregistered")     # class "neither" (verdict-only rule for family D)
assert one(lambda r: None, "family_D/L", unreg) == (CMP.OK, [])
assert one(lambda r: d(r).update(verdict="preserved"), "family_D/L", unreg) == (CMP.NO, ["verdict"])
assert one(lambda r: d(r).update(verdict="inconclusive"), "family_D/L", unreg) == (CMP.OK, [])     # advisor: both 'neither'
assert one(lambda r: d(r).update(verdict="preserved"), "family_D/L",
           lambda f: f["family_D"]["L"].update(verdict="gain not separable from scale compression", preserved=True)) == (CMP.OK, [])
assert one(lambda r: d(r).update(verdict="inconclusive"), "family_D/L",
           lambda f: f["family_D"]["L"].update(verdict="gain", preserved=False)) == (CMP.OK, [])
assert one(lambda r: d(r).update(verdict="loss"), "family_D/L", lambda f: f["family_D"]["L"].update(
    verdict="loss", size_calibrated=True)) == (CMP.OK, [])                  # calibrated D row: the class rule wins
# a word in neither table never matches, not even the same word on both sides
assert one(lambda r: h1(r).update(verdict="maybe"), frozen_change=lambda f: fh1(f).update(verdict="maybe")) == (CMP.NO, ["unmapped verdict"])
assert one(lambda r: d(r).update(verdict="maybe"), "family_D/L", lambda f: f["family_D"]["L"].update(verdict="maybe")) == (CMP.NO, ["unmapped verdict"])
assert one(lambda r: d(r).update(verdict="unregistered"), "family_D/L", unreg) == (CMP.NO, ["unmapped verdict"])
# the tables against the two codebases: every word is one the analyzers can emit (source text), every D word has a class
AN_SRC, RE_SRC = (open(f"{ROOT}/{p}").read() for p in ("src/analyze_p1_audit.py", "src/indep/p1_reimpl.py"))
frozen_d = {"loss", "gain", "preserved", "inconclusive", "unregistered"} | {f"{w}, small (inside +-0.02)" for w in ("loss", "gain")} | {
    f"{w} not separable from scale compression" for w in ("loss", "gain")}
assert set(CMP.FROZEN_TO_REIMPL["D"]) == frozen_d and '"{} not separable from scale compression"' in AN_SRC and \
    'f"{word}, small (inside +-0.02)"' in AN_SRC
assert f'SMALL_PASS = "{CMP.SMALL_PASS}"' in AN_SRC and all(f'"{w}"' in AN_SRC for L in "HC" for w in CMP.FROZEN_TO_REIMPL[L] if w != CMP.SMALL_PASS)
assert all(f'"{w}"' in RE_SRC for L in "HCD" for w in CMP.REIMPL_WORDS[L])
assert all(CMP.frozen_word("D", dict(verdict=w, preserved=p_)) in CMP.D_CLASS for w in frozen_d for p_ in (True, False))
assert set(CMP.D_CLASS) - {"unregistered"} == CMP.REIMPL_WORDS["D"]
FB = frozen("B", model="4b")
assert set(status(CMP.table(FB, reimpl_like(FB))).values()) == {CMP.OK}
PASS_LINE("(e4) vocabulary tables vs both analyzers' words; 'pass, small' vs 'kill' not mapped; unregistered D = inconclusive "
          "= 'neither'; calibrated D takes the class rule; unmapped words never match; 4B family keys")

# whole CLI: sidecars, precision rows, no values on stdout, inputs untouched, refusals
B = frozen(dtype="bfloat16")
pf, pb = dump("frozen32.json", F), dump("frozen16.json", B)
pr = dump("reimpl.json", whole(R, dict(R, precision_sensitivity=None)))
argv = ["--frozen", pf, "--frozen-replication", pb, "--reimpl", pr, "--out-stem", f"{TMP}/x"]
before = [open(p, "rb").read() for p in (pf, pb, pr)]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    CMP.main(argv)
out = json.load(open(f"{TMP}/x.reimpl_compare.json"))
assert all(out["counts"][s][CMP.OK] == 15 for s in ("primary_fp32", "replication_bf16", "precision_labels"))
printed = buf.getvalue()           # H and C values stay off stdout; family D values are printed, labelled
assert "0.6" not in printed and "+0.3" not in printed and printed.count("estimand under-specified (D1)") == 16
assert "frozen  dAUC -0.010000 CI [-0.015000, -0.005000]" in printed and os.path.exists(f"{TMP}/x.reimpl_compare.txt")
assert before == [open(p, "rb").read() for p in (pf, pb, pr)]
refuses(CMP.main, argv, "already exists")
argv2 = argv[:-1] + [f"{TMP}/y"]
dump("reimpl.json", {k: v for k, v in whole(R, R).items() if k != "reproduction_eligibility"})
refuses(CMP.main, argv2, "reproduction_eligibility")
no_rep = whole(R, "not reproduced (input missing)")
no_rep["precision_sensitivity"] = "not reproduced (input missing)"
dump("reimpl.json", no_rep)
with contextlib.redirect_stdout(io.StringIO()):
    CMP.main(argv2)
out = json.load(open(f"{TMP}/y.reimpl_compare.json"))
assert out["counts"]["replication_bf16"][CMP.MISSING] == 15 and out["counts"]["precision_labels"][CMP.MISSING] == 15
dump("reimpl.json", whole(R, R))
refuses(CMP.main, ["--frozen", pb, "--frozen-replication", pf, "--reimpl", pr, "--out-stem", f"{TMP}/z"], "need the fp32")
refuses(CMP.main, ["--frozen", f"{TMP}/nope.json", "--frozen-replication", pb, "--reimpl", pr, "--out-stem", f"{TMP}/z"], "does not exist")
PASS_LINE("(e5) CLI: sidecars written, statuses only on stdout, inputs unchanged, old/swapped/missing inputs refused")


# ---------------------------------------------------------------- control labels
csv = dump("fp32.csv", "a,b\n1,2\n")
csv_sha = MC.sha256(csv)
shas = {"input_csv": csv_sha, "script": MC.sha256(MC.RUNG1)}


def sham_json(ok=True, **kw):
    row = lambda mae, n: dict(mean_abs_error=mae, mean_abs_error_max=0.2, n_covered=n, mean_bootstrap_se=0.13)
    a = lambda good: {"planted": row(0.1 if good else 0.31, 19 if good else 12),
                      "null": dict(n_covered=19, n_p_flags=0 if good else 5), "pass": good}
    return dict(dict(mode="sham", synthetic=False, bars={"min_covered": 17, "null_max_p_flags": 2},
                     sha256=dict(shas), analyzers={"frozen": a(ok), "reimpl": a(True)}, **{"pass": ok}), **kw)


def wiring_json(ok=True):
    rows = {"r1": {"pass": True}, "r2": {"pass": ok}}
    return {"synthetic": False, "sha256": dict(shas), "analyzers": {"frozen": {"rows": rows, "pass": ok}}, "pass": ok}


frozen_out = frozen()
frozen_out.update(descriptive={"position after-before": {}}, anchors={"v4_pressure": {}}, interactions={"tone x body": {}},
                  saturation={"own": {"H1": {}}, "threshold": 15}, D_dir={"estimate": 0.6, "ci": [0.4, 0.8]},
                  kill_rule_triggered=False)
j = dump("a.superseded.json", frozen_out)
txt = dump("a.superseded.txt", "HEADER\n\nH1 row\nH2 row\n")


def control(stem, sham=None, wiring=None, sst="0", wst="0", extra=()):
    return ["--csv", csv, "--sham", dump("sham.json", sham or sham_json()), "--sham-status", dump("sham.status", sst + "\n"),
            "--wiring", dump("wiring.json", wiring or wiring_json()), "--wiring-status", dump("wiring.status", wst + "\n"),
            *(extra or ["--json", j, "--text", txt, "--out-stem", f"{TMP}/{stem}"])]


before = [open(p, "rb").read() for p in (j, txt)]
with contextlib.redirect_stdout(io.StringIO()):
    MC.main(control("ok", extra=["--check-only"]))
    assert not os.path.exists(f"{TMP}/ok.control.json")
    MC.main(control("ok"))
    MC.main(control("bad", sham=sham_json(False), sst="1", wiring=wiring_json(False), wst="1"))
ok, bad = (json.load(open(f"{TMP}/{n}.control.json")) for n in ("ok", "bad"))
good = "rung-0 robustness control: PASS; wiring check: PASS"
assert ok["control_A26"]["label"] == good and set(ok["control_A26"]["rows"].values()) == {good}
assert len(ok["control_A26"]["rows"]) == 3 + 8 + 4 + 2 + 1 + 3 and {k: v for k, v in ok.items() if k != "control_A26"} == frozen_out
assert {"interactions/tone x body", "saturation", "D_dir", "kill_rule_triggered"} <= set(ok["control_A26"]["rows"])
lab = bad["control_A26"]["label"]
for piece in ("rung-0 robustness control: FAIL (", "frozen planted mean |error| 0.310 > 0.200", "frozen planted coverage 12/20 < 17",
              "frozen null p <= 0.05/3 in 5/20 > 2", "wiring check: FAIL (frozen 1 of 2 rows)"):
    assert piece in lab, (piece, lab)
lines = open(f"{TMP}/bad.control.txt").read().split("\n")
assert all(l.startswith(f"[{lab}] ") for l in lines[1:] if l.strip()) and lab in lines[0]
assert before == [open(p, "rb").read() for p in (j, txt)]
PASS_LINE("(c1) control label on every row and line, PASS and FAIL with details; inputs unchanged; --check-only writes nothing")

check = ["--check-only"]
refuses(MC.main, control("r", sst="2", extra=check), "not 0 (pass) or 1")
refuses(MC.main, control("r", sst="1", extra=check), "says pass=True")
refuses(MC.main, control("r", sham=sham_json(False), sst="0", extra=check), "says pass=False")
refuses(MC.main, control("r", sham=sham_json(synthetic=True), extra=check), "not run on the CSV")
refuses(MC.main, control("r", sham=sham_json(sha256={"input_csv": "0" * 64}), extra=check), "not run on the CSV")
refuses(MC.main, control("r", sham=sham_json(sha256=dict(shas, script="0" * 64)), extra=check), "not made by the pinned")
refuses(MC.main, control("r", sham=wiring_json(), extra=check), "is not a sham result")
argv = control("r", extra=check)
os.remove(f"{TMP}/sham.json")
refuses(MC.main, argv, "does not exist")
refuses(MC.main, control("ok"), "already exists")
PASS_LINE("(c2) missing, stale, mismatched, synthetic or wrong-mode control files refused")


# ---------------------------------------------------------------- headline: control status in the .not_read sidecar
import p1_mark_headline_control as MH
record = {"label": "not read (A20)", "paths": ["headline"]}
def sidecars(tag):
    return (dump(f"{tag}.not_read.json", {"headline": {"status": "dropped"}, "not_read_A20": record}),
            dump(f"{tag}.not_read.txt", "Labelled copy.\n\n[not read (A20)] HEADLINE: dropped\nQ1' row\n"))


def head_argv(tag, sham=None, st="0", extra=None, wiring=None, wst="0"):
    j_, t_ = f"{TMP}/{tag}.not_read.json", f"{TMP}/{tag}.not_read.txt"
    return ["--csv", csv, "--sham", dump("sham.json", sham or sham_json()), "--sham-status", dump("sham.status", st + "\n"),
            "--wiring", dump("wiring.json", wiring or wiring_json()), "--wiring-status", dump("wiring.status", wst + "\n"),
            *(extra if extra is not None else ["--json", j_, "--text", t_])]


for tag, ok_, st, w_ok in (("hok", True, "0", True), ("hbad", False, "1", True), ("hwbad", True, "0", False)):
    jp, tp = sidecars(tag)
    before = open(jp).read(), open(tp).read()
    wst = "0" if w_ok else "1"
    with contextlib.redirect_stdout(io.StringIO()):
        MH.main(head_argv(tag, sham_json(ok_), st, extra=["--check-only"], wiring=wiring_json(w_ok), wst=wst))
        assert (open(jp).read(), open(tp).read()) == before
        MH.main(head_argv(tag, sham_json(ok_), st, wiring=wiring_json(w_ok), wst=wst))
    d_ = json.load(open(jp))
    lab = d_["control_A26"]["label"]
    assert lab.startswith("rung-0 robustness control: " + ("PASS" if ok_ else "FAIL (frozen planted")), lab
    assert lab.endswith("; wiring check: " + ("PASS" if w_ok else "FAIL (frozen 1 of 2 rows)")), lab
    assert lab == MC.label_of(sham_json(ok_), wiring_json(w_ok))         # the same label as beside the read's rows
    assert d_["control_A26"]["wiring_json_sha256"] == MC.sha256(f"{TMP}/wiring.json")
    assert d_["not_read_A20"] == record and d_["headline"] == {"status": "dropped"}
    lines = open(tp).read().split("\n")
    assert all(l.startswith(f"[{lab}] ") for l in lines if l.strip()) and any("[not read (A20)] HEADLINE" in l for l in lines)
    assert not [p for p in os.listdir(TMP) if p.endswith(".tmp")]
refuses(MH.main, head_argv("hok"), "already carries")
jp, tp = sidecars("h3")
refuses(MH.main, head_argv("h3", sham_json(False), "0"), "says pass=False")
refuses(MH.main, head_argv("h3", wiring=wiring_json(False), wst="0", extra=["--check-only"]), "says pass=False")
refuses(MH.main, head_argv("h3", wiring=sham_json(), extra=["--check-only"]), "is not a wiring result")
refuses(MH.main, head_argv("h3", extra=["--json", j, "--text", txt]), ".not_read")
argv = head_argv("h3", extra=["--check-only"])
os.remove(f"{TMP}/wiring.json")
refuses(MH.main, argv, "does not exist")
with open(tp, "a") as fh:      # a text labelled by an earlier partial run (its JSON not yet) is refused
    fh.write("[rung-0 robustness control: PASS; wiring check: PASS] Q1' row\n")
refuses(MH.main, head_argv("h3"), "already carries")
PASS_LINE("(h1) headline sidecar carries the 8B sham and wiring status (the read's label); frozen-output names, repeats, "
          "partial earlier runs and mismatched or missing control files refused")


# ---------------------------------------------------------------- specs
def spec(name):
    with open(find_spec(name)) as fh:
        return json.load(fh)


names = [f"p1_{k}_{m}_fp32" for k in ("rung1", "wiring", "reimpl", "read") for m in ("8b", "4b")] + [
    "p1_read_8b", "p1_read_4b", "p1_headline_fp32"]
for n in names:
    s = spec(n)
    assert subprocess.run(["bash", "-n", "-c", s["cmd"]]).returncode == 0, n
    for h, p in re.findall(r'echo "([0-9a-f]{64})  (\S+)" \| shasum', s["cmd"]):
        if os.path.exists(f"{ROOT}/{p}") and "p1audit_" not in p:
            assert MC.sha256(f"{ROOT}/{p}") == h, (n, p)
    if "__" in s["cmd"]:            # unfilled tokens: refuses at once, before anything runs
        r = subprocess.run(["bash", "-c", s["cmd"]], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode != 0 and "pin not filled" in r.stdout, (n, r.stdout, r.stderr)
PASS_LINE(f"(j1) {len(names)} specs: bash syntax, every fixed sha pin matches the file on disk, unfilled tokens refuse")

for m in ("8b", "4b"):
    read, b = spec(f"p1_read_{m}_fp32"), spec(f"p1_read_{m}")
    assert {f"p1_rung1_{m}_fp32", f"p1_wiring_{m}_fp32"} <= set(read["deps"])
    assert b["decision_rule"].endswith(" the rung-0 robustness control and reimplementation run on the fp32 primary only; these bf16 "
                                       "replication rows carry no control status.") and "control: fp32 primary only" not in b["decision_rule"]
    c = read["cmd"]
    assert c.index("--check-only") < c.index("src/analyze_p1_audit.py results/") < c.index("p1_mark_superseded.py flips") < c.rindex("--out-stem")
    re_job = spec(f"p1_reimpl_{m}_fp32")
    assert re_job["deps"] == [f"p1_read_{m}_fp32", f"p1_read_{m}"]
    call = re_job["cmd"][re_job["cmd"].index(".venv/bin/python src/indep/p1_reimpl.py"):]
    for path in re.findall(r"(?:results|scripts|src)/[\w./]+\.(?:csv|json|py)", call.split("&&")[0].split("p1_reimpl.py", 1)[1]):
        if not path.endswith(".reimpl.json"):
            assert f"test -f {path} " in re_job["cmd"], (m, path)
    assert f"test -f results/analysis_p1audit_{m}_fp32.json " in re_job["cmd"] and f"test -f results/analysis_p1audit_{m}.json " in re_job["cmd"]
PASS_LINE("(j2) read deps and control order; every path the reimplementation job passes is asserted to exist")

h = spec("p1_headline_fp32")
assert {"p1_rung1_8b_fp32", "p1_wiring_8b_fp32"} <= set(h["deps"])
assert "__JSON_SHA_RUNG1_8B_FP32__" in h["cmd"] and "__JSON_SHA_WIRING_8B_FP32__" in h["cmd"]
hc = h["cmd"]
assert hc.index('"$K  results/p1_rung1_sham_8b_fp32.json"') < hc.index("--check-only") and hc.index(
    '"$W  results/p1_rung1_wiring_8b_fp32.json"') < hc.index("--check-only")
assert hc.index("--check-only") < hc.index(".venv/bin/python src/headline_p1.py") < hc.index(
    "p1_mark_superseded.py headline") < hc.rindex("p1_mark_headline_control.py")
for call in re.findall(r"p1_mark_headline_control\.py [^&]*", hc):
    assert ("--wiring results/p1_rung1_wiring_8b_fp32.json --wiring-status results/p1_wiring_8b_fp32.status" in call and
            "--sham results/p1_rung1_sham_8b_fp32.json --sham-status results/p1_rung1_8b_fp32.status" in call), call
assert len(re.findall(r"p1_mark_headline_control\.py --", hc)) == 2
tokens = sorted(set(re.findall(r"__\w+?__", hc)))
assert tokens == sorted(["__JSON_SHA_AUDIT_8B_FP32__", "__JSON_SHA_ORDER_8B__", "__JSON_SHA_ORDER_POWER__", "__CSV_SHA_ORDER_8B__",
                         "__JSON_SHA_RUNG1_8B_FP32__", "__JSON_SHA_WIRING_8B_FP32__"]), tokens
for n in names:       # filled pins: the three script tokens are gone from every command; only data tokens remain
    assert not re.findall(r"__SHA_\w+__", spec(n)["cmd"]), n
PASS_LINE("(j4) headline deps (sham + wiring), pins before the pre-run check, order; script sha pins filled everywhere")

# exit codes of the control jobs, run with a stand-in for the check script
fake = dump("fake.py", "import json, sys\nrc, js, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]\n"
                       "if js != 'none':\n    json.dump({'pass': js == 'true'}, open(out, 'w'))\nsys.exit(rc)\n")
for name in (f"p1_{k}_{m}_fp32" for k in ("rung1", "wiring") for m in ("8b", "4b")):
    cmd = spec(name)["cmd"]
    group = cmd[cmd.rindex(" && { .venv/bin/python scripts/p1_rung1_check.py") + 4:]
    out, st = spec(name)["expect"]
    for rc, js, want_ok in ((0, "true", True), (1, "false", True), (1, "none", False), (1, "true", False), (2, "none", False)):
        o, s_ = f"{TMP}/o.json", f"{TMP}/o.status"
        for p in (o, s_):
            if os.path.exists(p):
                os.remove(p)
        g = group.replace(out, o).replace(st, s_).replace(".venv/bin/python", sys.executable)
        g = re.sub(r"\S+ scripts/p1_rung1_check\.py .*?; rc=", f"{sys.executable} {fake} {rc} {js} {o}; rc=", g)
        r = subprocess.run(["bash", "-c", f"true && {g}"], cwd=TMP, capture_output=True)   # a crash case prints a traceback
        assert (r.returncode == 0) is want_ok and open(s_).read().strip() == str(rc), (name, rc, js, r.returncode)
        os.remove(s_)
        r = subprocess.run(["bash", "-c", f"(exit 1) && {g}"], cwd=TMP)          # a refused pre-check
        assert r.returncode != 0 and not os.path.exists(s_), (name, "pre-check")
PASS_LINE("(j3) control jobs: exit 0 and a genuine FAIL succeed; refused pre-check, exit 2 and a crash fail the job")

if "--e2e" in sys.argv:
    e2e = sys.argv[sys.argv.index("--e2e") + 1]
    F, R = (json.load(open(f"{e2e}/{n}.json")) for n in ("frozen", "reimpl"))
    B = dict(F, instrument={"dtype": "bfloat16"})     # the synthetic bf16 copy has the same values as the fp32 one
    argv = ["--frozen", dump("e32.json", F), "--frozen-replication", dump("e16.json", B), "--reimpl", f"{e2e}/reimpl.json",
            "--out-stem", f"{TMP}/e2e"]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        CMP.main(argv)
    print(buf.getvalue())
    PASS_LINE("(x) comparison runs on real analyzer output of synthetic data")

shutil.rmtree(TMP)
print("ALL OK")
