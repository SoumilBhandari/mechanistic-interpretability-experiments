"""EXTENSION of the Paper C sim (advisor ruling 5): code freezes first, QA freezes later, each before its own confirm.
Uses the registered sim's generator (scripts/test_paper_c_synth.py, imported, unchanged) and the registered analyzer
through its CLI (unchanged). CPU; no model. Only this file and the sim's generator use an RNG.

  nice -n 15 .venv/bin/python -B scripts/test_paper_c_domain_freeze.py
"""
import json, os, subprocess, sys, tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import numpy as np
import pandas as pd
import paper_c_analyze as A
import paper_c_confirm as G
import paper_c_lib as C
import test_paper_c_synth as S

CHECKS = []
KEY = "model jtask item quality cond wording cell ld".split()


def check(name, ok, detail=""):
    CHECKS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}", flush=True)


def scores(jtask, block, seed, T, D, delta, W=48, models=("m1", "m2", "m3")):
    """Scorer-format rows for one domain and block from the sim's task(). Design and confirm use different items.
    Three models (ruling 20c refuses a frozen file with fewer); the checks read m1, whose rows are unchanged."""
    rows = []
    for mi, m in enumerate(models):
        v = S.task(np.random.default_rng(seed + mi), T, D=D, delta=delta, W=W, **{k: x for k, x in S.BF.items()})
        arm = {a: S.task(np.random.default_rng(seed + mi), T, D=D, delta=delta, W=W, **S.BF) for a in ("bf16", "nf4")}
        for i in range(T):
            for w in range(W):
                for cell in ("R", "bf16", "nf4"):
                    src = v if cell == "R" else arm[cell]
                    two, pl = ("x", "xF") if cell == "R" else ("y", "yF")
                    for ci, c in enumerate("NL"):
                        rows.append((m, jtask, i, "bad", c, w + 1, cell, src[two][i, ci, w]))
                    if block == "confirm":
                        rows.append((m, jtask, i, "bad", "F", w + 1, cell, src[pl][i, 1, w]))
                if w < 6:
                    rows.append((m, jtask, i, "good", "N", w + 1, "R", v["xN_good"][i, w]))
    df = pd.DataFrame(rows, columns=KEY)
    if block == "confirm":                                   # fixture (rulings 18b, 22b): exact reruns of 40 bad items, all cells, F too
        sub = df[(df.quality == "bad") & (df.item < 40)]
        df = pd.concat([df, sub.assign(cell=sub.cell + "_rerun")], ignore_index=True)
    df["ld_cc"] = df.ld
    return df


def main():
    tmp = tempfile.mkdtemp(prefix="paper_c_domain_")
    p = lambda n: os.path.join(tmp, n)
    an = os.path.join(ROOT, "src", "paper_c_analyze.py")
    wr = os.path.join(ROOT, "src", "paper_c_confirm.py")
    run = lambda script, *a: subprocess.run([sys.executable, "-B", script, *a], capture_output=True, text=True)
    load = lambda n: json.load(open(p(n)))
    print("0. registered files unchanged")
    for f, h in (("src/paper_c_analyze.py", "59a02dd3"), ("scripts/test_paper_c_synth.py", "7f02f38d")):
        check(f"{f} sha {h}", C.sha_file(os.path.join(ROOT, f)).startswith(h))

    def meta(name, *ks):
        json.dump({m: dict(manifest_ok=True, verdict_start={k: 0.99 for k in ks}, planned_T=dict(code=87, qa=150))
                   for m in ("m1", "m2", "m3")}, open(p(name), "w"))

    def stage(name, df):
        df.to_csv(p(name), index=False)

    # D_code = 1 -> SESOI 0.10; D_qa = 5 -> SESOI 0.50; combined D_R = 3 -> 0.30. Both domains carry gamma = 0.20.
    print("1. code freezes and is confirmed with no QA data in existence")
    stage("code_design.csv", scores("code", "design", 100, 40, 1.0, 0.2))
    stage("code_confirm.csv", scores("code", "confirm", 200, 87, 1.0, 0.2))
    meta("code_meta.json", "code")
    o = run(an, "design", "--scores", p("code_design.csv"), "--meta", p("code_meta.json"), "--out", p("code_frozen.json"))
    fc = load("code_frozen.json")["models"]["m1"]
    check("design runs on a code-only file and freezes its own D_R and SESOI", o.returncode == 0 and fc["gates_ok"]
          and set(fc["gates"]["task"]) == {"code"}, f"D_R {fc['d_r_frozen']:.3f}, SESOI {fc['sesoi']:.3f}")
    args = ("--scores", p("code_confirm.csv"), "--meta", p("code_meta.json"), "--frozen", p("code_frozen.json"))
    o = run(wr, *args, "--out", p("code_result.json"))
    rc = load("code_result.json")["ld"]["m1"]["arms"]["bf16"]
    check("code confirm runs", o.returncode == 0, f"label {rc['label']}, gamma {rc['gamma']['lin']['est']:.3f}, SESOI {rc['sesoi']:.3f}")
    code_sha = (C.sha_file(p("code_frozen.json")), C.sha_file(p("code_result.json")))

    print("2. QA freezes later, then is confirmed on its own")
    stage("qa_design.csv", scores("qa", "design", 300, 40, 5.0, 0.2))
    stage("qa_confirm.csv", scores("qa", "confirm", 400, 150, 5.0, 0.2))
    meta("qa_meta.json", "qa")
    o = run(an, "design", "--scores", p("qa_design.csv"), "--meta", p("qa_meta.json"), "--out", p("qa_frozen.json"))
    fq = load("qa_frozen.json")["models"]["m1"]
    check("QA design freezes its own D_R and SESOI", o.returncode == 0 and fq["gates_ok"], f"D_R {fq['d_r_frozen']:.3f}, SESOI {fq['sesoi']:.3f}")
    o = run(wr, "--scores", p("qa_confirm.csv"), "--meta", p("qa_meta.json"), "--frozen", p("qa_frozen.json"), "--out", p("qa_result.json"))
    rq = load("qa_result.json")["ld"]["m1"]["arms"]["bf16"]
    check("QA confirm runs", o.returncode == 0, f"label {rq['label']}, gamma {rq['gamma']['lin']['est']:.3f}, SESOI {rq['sesoi']:.3f}")
    o = run(wr, *args, "--out", p("code_result_again.json"))
    check("code is untouched by the later QA freeze: frozen file and result byte-identical",
          code_sha == (C.sha_file(p("code_frozen.json")), C.sha_file(p("code_result_again.json"))))

    print("3. 50/50 combination, only after both freezes")
    for n, parts in (("both_design.csv", ("code_design.csv", "qa_design.csv")), ("both_confirm.csv", ("code_confirm.csv", "qa_confirm.csv"))):
        stage(n, pd.concat([pd.read_csv(p(x)) for x in parts], ignore_index=True))
    meta("both_meta.json", "code", "qa")
    o = run(an, "design", "--scores", p("both_design.csv"), "--meta", p("both_meta.json"), "--out", p("both_frozen.json"))
    fb = load("both_frozen.json")["models"]["m1"]
    check("combined D_R = mean of the two frozen D_R; per-domain D_R unchanged", o.returncode == 0
          and abs(fb["d_r_frozen"] - (fc["d_r_frozen"] + fq["d_r_frozen"]) / 2) < 1e-9
          and all(abs(fb["gates"]["detail"][k]["d_r"] - f["gates"]["detail"][k]["d_r"]) < 1e-9 for k, f in (("code", fc), ("qa", fq))),
          f"D_R {fb['d_r_frozen']:.3f}, SESOI {fb['sesoi']:.3f}")
    both = ("--scores", p("both_confirm.csv"), "--meta", p("both_meta.json"), "--frozen", p("both_frozen.json"))
    o = run(wr, *both, "--domain-frozen", p("code_frozen.json"), p("qa_frozen.json"), "--out", p("both_result.json"))
    rb = load("both_result.json")["ld"]["m1"]["arms"]["bf16"]
    check("combined confirm runs", o.returncode == 0, f"pooled {rb['label']}, per task {rb['task_labels']}, SESOI {rb['sesoi']:.3f}")
    full = load("both_result.json")
    rows = [r for m in full["ld"].values() for r in m["arms"].values()] + [r for m in full["ld_cc"].values() for r in m.values()]
    check("combined output is marked descriptive, top level and every row", full["status"] == G.DESCRIPTIVE
          and all(r["status"] == G.DESCRIPTIVE for r in rows) and G.DESCRIPTIVE in o.stdout)
    one = load("code_result.json")
    check("single-domain output is marked as the label of record", one["status"] == "label of record (code only)"
          and all(r["status"] == one["status"] for r in one["ld"]["m1"]["arms"].values()))
    same = all(abs(rb["gamma"]["lin"]["tasks"][k]["est"] - r["gamma"]["lin"]["est"]) < 1e-9 for k, r in (("code", rc), ("qa", rq)))
    check("per-domain estimates are the same alone and inside the combination", same)
    print(f"      NOTE (combined row is descriptive): code alone '{rc['label']}' at SESOI {rc['sesoi']:.2f}; inside the combined run "
          f"'{rb['task_labels']['code']}' at SESOI {rb['sesoi']:.2f}")

    print("4. failing runs")
    bad = run(an, "confirm", "--scores", p("qa_confirm.csv"), "--meta", p("qa_meta.json"), "--frozen", p("code_frozen.json"), "--out", p("x.json"))
    check("the bare analyzer also refuses QA scores with the code freeze (ruling 22a needs the task's own D_R)",
          bad.returncode != 0 and "not in the frozen file" in bad.stderr)
    o = run(wr, "--scores", p("qa_confirm.csv"), "--meta", p("qa_meta.json"), "--frozen", p("code_frozen.json"), "--out", p("x1.json"))
    check("wrapper refuses it", o.returncode != 0 and not os.path.exists(p("x1.json")))
    o = run(wr, *both, "--domain-frozen", p("code_frozen.json"), "--out", p("x2.json"))
    check("wrapper refuses a combination before the QA freeze exists", o.returncode != 0 and not os.path.exists(p("x2.json")))
    moved = load("qa_frozen.json")
    moved["models"]["m1"]["gates"]["detail"]["qa"]["d_r"] += 0.01
    check("wrapper refuses a combined file whose D_R drifted from a domain freeze",
          _raises(G.check, pd.read_csv(p("both_confirm.csv")), load("both_frozen.json"), [load("code_frozen.json"), moved]))
    stage("qa_bad_design.csv", scores("qa", "design", 300, 40, 0.2, 0.2))
    run(an, "design", "--scores", p("qa_bad_design.csv"), "--meta", p("qa_meta.json"), "--out", p("qa_bad.json"))
    o = run(an, "confirm", "--scores", p("qa_confirm.csv"), "--meta", p("qa_meta.json"), "--frozen", p("qa_bad.json"), "--out", p("x3.json"))
    o2 = run(wr, *args, "--out", p("code_result_third.json"))
    check("a failed QA design gate blocks the QA confirm only; code still confirms", o.returncode != 0 and o2.returncode == 0)

    print("5. label rates for single-domain reads (100 data sets each, D_R = 1)")
    for jt, T in (("code", 87), ("qa", 150)):
        null = S.rates(100, 500, tasks={jt: T}, **S.BF)
        alt = S.rates(100, 501, tasks={jt: T}, delta=0.25, **S.BF)
        check(f"{jt} alone ({T} items): null 'beyond' <= 0.05; gamma 0.25 'beyond' >= 0.80",
              null.get("beyond margins", 0) <= 0.05 and alt.get("beyond margins", 0) >= 0.80, f"null {null}; 0.25 {alt}")

    print(f"\n{'ALL OK' if all(CHECKS) else 'FAILED'}: {sum(CHECKS)}/{len(CHECKS)} checks")
    return 0 if all(CHECKS) else 1


def _raises(f, *a):
    try:
        f(*a)
    except AssertionError:
        return True
    return False


if __name__ == "__main__":
    sys.exit(main())
