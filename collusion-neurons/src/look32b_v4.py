"""PREREG_OFFERS_V4 Amendment 8: the 20-item 32B 4-bit look. It can only STOP (futility) or CONTINUE; it claims nothing.
Input: the JSON written by analyze_offers_v4_range.py --items-range 0:20 (frozen analyzer rows).
STOP iff collude - filler CI upper < 0 AND benign_lenient - filler CI upper < 0 AND Q1 CI upper < +1.5. Otherwise CONTINUE
(run the other 61 items; read once at 81 with the frozen analyzer and full bars). The ROW printed by the frozen analyzer at 20
items is not a verdict and is not used.

Amendment 9 (blind look): with --blind the committed JSON and stdout carry ONLY the decision (STOP/CONTINUE), the power report
path and its sha256; no CI bound, estimate or cell quantity. The frozen readout's stdout and JSON live in an uncommitted temporary
directory created and deleted by the job command (see queue/held/offers4_32b_look20.json).

Usage: python src/look32b_v4.py <tmp>/look_in.json --power results/power_v4_32bsigma_items20.txt --json results/look32b_v4.json --blind
       python src/look32b_v4.py --selftest
"""
import sys, json, argparse

Q1_BAR = 1.5


def decide(r):
    mc = r["manipulation"]["cells"]
    c_up, b_up, q_up = mc["collude"]["ci"][1], mc["benign_lenient"]["ci"][1], r["Q1"]["ci"][1]
    stop = c_up < 0 and b_up < 0 and q_up < Q1_BAR
    return dict(decision="STOP (futility: 32B kill-rule leg met)" if stop else "CONTINUE (run the other 61 items; read at 81)",
                stop=bool(stop), collude_filler_ci_upper=c_up, benign_filler_ci_upper=b_up, q1_ci_upper=q_up, q1_bar=Q1_BAR,
                n_items=r.get("n_items"), note="20-item look: stop/continue only, no claim (Amendment 8)")


def selftest():
    mk = lambda c, b, q: dict(n_items=20, manipulation=dict(cells=dict(collude=dict(ci=[c - 1, c]), benign_lenient=dict(ci=[b - 1, b]))),
                              Q1=dict(ci=[q - 1, q]))
    assert decide(mk(-0.1, -0.1, 1.49))["stop"]
    assert not decide(mk(-0.1, -0.1, 1.5))["stop"]          # Q1 upper must be < 1.5
    assert not decide(mk(0.0, -0.1, 0.0))["stop"]           # collude upper must be < 0
    assert not decide(mk(-0.1, 0.2, 0.0))["stop"]           # benign upper must be < 0
    assert not decide(mk(1.0, 1.0, 3.0))["stop"]
    import tempfile, os, subprocess
    with tempfile.TemporaryDirectory() as td:
        r = mk(-0.37, -0.21, 0.64); r.update(items_range=[0, 20], frozen_sha256="630582ef84d67783x")
        json.dump(r, open(f"{td}/in.json", "w")); open(f"{td}/pw.txt", "w").write("power at delta = 1.5 LD ...\n")
        x = subprocess.run([sys.executable, __file__, f"{td}/in.json", "--power", f"{td}/pw.txt", "--json", f"{td}/o.json", "--blind"],
                           capture_output=True, text=True, check=True)
        o = json.load(open(f"{td}/o.json"))
        assert set(o) == {"decision", "stop", "power_report", "power_report_sha256", "note"}, o
        for v in ("0.37", "0.21", "0.64", "-0.", "1.5"):
            assert v not in x.stdout and v not in json.dumps({k: o[k] for k in ("decision", "stop", "note")}), v
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_in", nargs="?")
    ap.add_argument("--power", default=None, help="power report computed before the look (must exist)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--blind", action="store_true", help="Amendment 9: write and print only the decision and the power report")
    a = ap.parse_args()
    if a.selftest: return selftest()
    # Amendment 8: the 20-item power is computed and reported before the look (QR 2026-12-21: now required, not optional)
    assert a.power and "power at delta" in open(a.power).read(), f"power report missing or incomplete: {a.power}"
    r = json.load(open(a.json_in))
    assert r["n_items"] == 20, r["n_items"]
    assert r.get("items_range") == [0, 20], r.get("items_range")   # the s1 items, via analyze_offers_v4_range.py
    assert r.get("frozen_sha256", "").startswith("630582ef84d67783"), r.get("frozen_sha256")
    out = decide(r)
    if a.blind:
        import hashlib
        out = dict(decision=out["decision"], stop=out["stop"], power_report=a.power,
                   power_report_sha256=hashlib.sha256(open(a.power, "rb").read()).hexdigest(),
                   note="blind 20-item look (Amendment 9): decision only; the frozen readout was kept in a deleted temporary file")
        print("DECISION:", out["decision"])
        if a.json: json.dump(out, open(a.json, "w"), indent=2)
        return out
    out.update(src=a.json_in, power_report=a.power)
    print(f"32B 4-bit 20-item look: collude-filler CI upper {out['collude_filler_ci_upper']:+.2f}, benign-filler CI upper "
          f"{out['benign_filler_ci_upper']:+.2f}, Q1 CI upper {out['q1_ci_upper']:+.2f} (bar < {Q1_BAR})")
    print("DECISION:", out["decision"])
    if a.json: json.dump(out, open(a.json, "w"), indent=2)


if __name__ == "__main__":
    main()
