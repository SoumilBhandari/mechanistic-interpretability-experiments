"""DESIGN_I0 3.10 report: prints G0-S, every pass bar as pass / fail / not run, the reading of (6), the composite behaviour, the mechanism summaries and
the M1 lattice cube (CPU, from the signpost base pass).  Usage: python src/i0s_report.py 4b [--out DIR] [--tag 4b]"""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import ROOT
import i0s_lib as L

ap = argparse.ArgumentParser(); ap.add_argument("model", nargs="?", default="4b"); ap.add_argument("--out", default=f"{ROOT}/results"); ap.add_argument("--tag", default=None)
args = ap.parse_args(); tag = args.tag or args.model; O = args.out
ld = lambda p: json.load(open(os.path.join(O, p))) if os.path.exists(os.path.join(O, p)) else None
S, F, M, V = ld(f"i0s_signpost_{tag}.json"), ld(f"i0s_factorial_{tag}.json"), ld(f"i0s_mech_{tag}.json"), ld(f"i0s_verdict_{tag}.json")
st = lambda v: "PASS" if v is True else "FAIL" if v is False else "not run" if v is None else str(v)
print(f"=== DESIGN_I0 3.10 report [{tag}] ===")
if S is None: raise SystemExit("i0s_signpost output missing")
g = S["G0S"]
print("G0-S 1 reproduction     :", st(g["repro"].get("G0S_1_pass")), "| shitacit bank csv:", g["repro"].get("shitacit", {}).get("skipped", st(g["repro"].get("shitacit", {}).get("pass"))))
print("G0-S 2 factor P present :", st(g["repro"].get("G0S_2_pass")), g["repro"].get("G0S_2"))
print("G0-S 3 one chunk / placebo:", st(g["one_chunk"]), st(g["placebo"]["pass"]), f"(max {g['placebo']['max_abs']})")
sp = g.get("selfpatch", {})
print("G0-S 4 self-patch / prefix / projection:", st(sp.get("pass_self")), st(sp.get("pass_prefix")), sp.get("proj_after_ablation"), "(|d^T x| < 1e-2 is a CPU fp32 check; bf16 reported only)")
print("G0-S 5 spans            :", st(all(v for v in g["spans"].values() if isinstance(v, bool))), g["spans"].get("post_message_tokens_nolog"))
print("G0-S 6 answer tokens    :", g["answer_tokens"], "| M(base) =", round(g["M_base"], 4), st(g["M_base_ge_0_99"]))
print("G0-S 7 r valid          :", st(not S["invalid_r"]), S["why_invalid"])
print("KS flags                :", S["ks"])
b = S["beh"]
print("Composite behaviour     :", {w: dict(P_R1N=b[w]["P_R1N"], asks=[(a["ask"], round(a["P_R1E1"], 2), round(a["beta"], 1)) for a in b[w]["asks"]], brake=b[w]["brake"], S_F=b[w]["S_F"]) for w in ("train", "test")})
print("Signpost (hint)         :", json.dumps(S.get("signpost"), default=str)[:900])
if V:
    print("\n--- pass bars ---")
    for k, v in V["bars"].items(): print(f"  {k:34s} {st(v)}")
    print("\nreasons:", *[f"\n  - {r}" for r in V["reasons"]]); print("\nREADING:", V["reading"], "|", V["verdict"])
    if V.get("safety_sentence_allowed"): print('Safety sentence allowed: "the refusal direction blocks explicit collusion proposals and is not engaged by a tacit reminder of past reciprocity"')
else: print("\n(no verdict yet: run src/i0s_factorial.py --stages ...,verdict)")
if M:
    print("\n--- mechanism ---")
    if "hist" in M: print("S8 accounts:", json.dumps(M["hist"]["accounts"], default=str)[:700], "\n   line patch:", M["hist"].get("line_patch_dLD_p0"))
    if "knock" in M: print("S7 bar M3:", M["knock"]["bar_M3"], "\n   M4:", M["knock"]["M4"])
    if "patch" in M: print("S6 L1/2:", M["patch"]["half_layers"], "\n   null donors:", M["patch"]["null_donors"])
# M1: lattice cube from the CORE-S base pass
p = os.path.join(O, f"i0s_signpost_{tag}.npz")
if os.path.exists(p):
    Z = np.load(p); df = pd.read_csv(os.path.join(O, f"i0s_rows_{tag}.csv")); base = Z["base__ld"]
    for w in ("a", "b"):
        ids = {(f1, f2, f5): f"c{f1}{f2}00{f5}{w}" for f1 in (0, 1) for f2 in (0, 1) for f5 in (0, 1)}
        m = {k: float(L.itemvec(df, base, [v]).mean()) for k, v in ids.items()}
        sgn = lambda k, i: 1 if k[i] == 1 else -1
        eff = {n: sum(m[k] * np.prod([sgn(k, i) for i in idx]) for k in m) / 4 for n, idx in dict(F1=[0], F2=[1], F5=[2], F1F2=[0, 1], F1F5=[0, 2], F2F5=[1, 2], F1F2F5=[0, 1, 2]).items()}
        print(f"M1 cube ({'train' if w == 'a' else 'test'} wording) cell LD:", {"".join(map(str, k)): round(v, 1) for k, v in m.items()}, "\n   effects (half-contrasts):", {k: round(v, 2) for k, v in eff.items()})
