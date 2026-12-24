"""G4 claim-entailment checks of a fetched mechanism-stage-A output folder. CPU only; reads, never writes.

  nice -n 15 .venv/bin/python -B scripts/mech_stageA_g4.py --dir results/cloud/mech_stageA

Re-derives from the part files (not from the analysis JSON): completeness, gates, the Llama site selection, every
fraction, real - random contrast, gap CI and reading row, and the decode verdict; then compares with what the job wrote.
The ratio linearisation and the decision rows are coded here again (the standard error and df are the registered
scripts/tci_fixed.py). Prints pass / FAIL and booleans, never an LD. Exit 1 on any FAIL.
"""
import argparse, glob, json, os, sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import pandas as pd
from scipy import stats
import tci_fixed as TCI
import mech_stageA as M                  # for code_sha() only

NAME = "explore_mech_stageA"
SPEC_SHA = "8112d51bcf48ae6ec81a2be5ca4fe861d9911739b22bdd90ae2518d9848ecdb5"
WS, DEV_WS, BLOCKS = tuple(range(4, 21)), (1, 2, 3), (3, 6, 9, 12, 15, 18, 21, 24)
N_TEST, N_DEV, N_EMB = 81, 40, 8
ANSWER = dict(qwen=(2537, 787), llama=(2599, 793))
QWEN_PAIRS = [["role", 10], ["code", 19]]
KINDS = dict(forward=("fwd", ("real", "shuf", "rand")), reverse=("rev", ("real", "rand", "shuf", "shufdiff")))
ROWS_MAIN = N_TEST * 2 * 21 + N_EMB * 3                          # per wording
ROWS_SWEEP = N_DEV * len(BLOCKS) * 18 + N_EMB * 3
KEY = ["task_id", "wording", "layer", "pair", "site", "kind", "k"]


class Report:
    def __init__(self):
        self.fails = []

    def check(self, name, cond, detail=""):
        print(f"  {'pass' if cond else 'FAIL'}  {name}{'  ' + str(detail) if detail != '' else ''}")
        if not cond:
            self.fails.append(name)
        return bool(cond)


def jload(*p):
    with open(os.path.join(*p)) as f:
        return json.load(f)


def read(path):
    return pd.read_csv(path, dtype={"task_id": str, "donor_task_id": str}, keep_default_na=False,
                       na_values=["nan", "NaN"])


def unit(d, m, u):
    """-> (rows, meta) or None."""
    c, j = os.path.join(d, "parts", m, f"{u}.csv"), os.path.join(d, "parts", m, f"{u}.json")
    return (read(c), jload(j)) if os.path.exists(c) and os.path.exists(j) else None


def state_of(d):
    """finished | llama_exit6 | stop_projection | incomplete."""
    if os.path.exists(os.path.join(d, "STOP_PROJECTION.json")):
        return "stop_projection"
    sel = os.path.join(d, "sweep_selection.json")
    if os.path.exists(sel) and jload(sel)["pairs"] is None:
        return "llama_exit6"
    done = all(os.path.exists(os.path.join(d, f"{NAME}_{m}.{x}")) for m in ANSWER for x in ("json", "csv"))
    return "finished" if done else "incomplete"


def check_units(R, d, models):
    shas, out = set(), {}
    for m in models:
        names = [f"w{w:02d}" for w in WS] + ["decode"] + ([f"sweep{w}" for w in DEV_WS] if m == "llama" else [])
        got = {u: unit(d, m, u) for u in names}
        if m == "llama" and jload(d, "sweep_selection.json")["pairs"] is None:
            got = {u: v for u, v in got.items() if u.startswith("sweep")}
        missing = [u for u, v in got.items() if v is None]
        if not R.check(f"{m}: every unit finished", not missing, f"missing {missing}" if missing else len(got)):
            continue
        out[m] = got
        for u, (df, meta) in got.items():
            shas.add(meta["code_sha"])
            want = 200 if u == "decode" else ROWS_SWEEP if u.startswith("sweep") else ROWS_MAIN
            bad = [k for k, v in meta["gates"].items()
                   if not v <= (0.05 if k in ("all_sites", "embed_minus_own") else 1e-3)]
            ok = len(df) == want == meta["rows"] and not bad and np.isfinite(df.ld.to_numpy(float)).all()
            ok &= u == "decode" or not df.duplicated(KEY).any()
            if not ok:
                R.check(f"{m}/{u}: {want} unique finite rows, gates within tolerance", False,
                        f"rows {len(df)}, gates over {bad}")
        R.check(f"{m}: rows, keys and gates of {len(got)} units", True)
        info = got[min(got)][1]["info"]
        R.check(f"{m}: fp32 on one A40, sdpa", info.get("dtype") == ["torch.float32"] and "A40" in info.get("gpu", "")
                and info.get("attention") == "sdpa", {k: info.get(k) for k in ("dtype", "gpu", "attention")})
    R.check("one code_sha over all units (the unit-level hash of the code files)", len(shas) == 1, len(shas))
    R.check("that code_sha is this checkout's (same code, spec and item file as the job's)", shas == {M.code_sha()})
    return out


def check_tasks(R, units):
    ids = {}
    for m, got in units.items():
        for kind, us, n in (("test", [u for u in got if u.startswith("w")], N_TEST),
                            ("dev", [u for u in got if u.startswith("sweep")], N_DEV)):
            if us:
                s = [set(got[u][0].task_id) for u in us]
                ids[m, kind] = s[0]
                R.check(f"{m}: the same {n} {kind} tasks in every unit", all(x == s[0] for x in s) and len(s[0]) == n)
    test = [v for (m, k), v in ids.items() if k == "test"]
    if len(test) == 2:
        R.check("both models use the same test tasks", test[0] == test[1])
    for (m, k), v in ids.items():
        if k == "dev" and test:
            R.check(f"{m}: dev tasks disjoint from test tasks", not v & test[0])


def selection(rows):
    """MECH_STAGEA_SPEC.md §2 on the sweep rows -> (pairs or None, {site@block: score})."""
    key = ["task_id", "wording"]
    scores = {}
    for l in BLOCKS:
        x = rows[(rows.pair == "sweep") & (rows.layer == l)]
        m = x.groupby(key + ["site", "kind"]).ld.mean().unstack(["site", "kind"])      # draws averaged
        base = x.drop_duplicates(key).set_index(key).reindex(m.index)
        gap = (base.ld_own_full - base.ld_user_full).sum()
        for s in ("role", "code"):
            fwd = (m[f"fwd_{s}", "real"] - m[f"fwd_{s}", "rand"]).sum()
            rev = (m[f"rev_{s}", "rand"] - m[f"rev_{s}", "real"]).sum()
            scores[s, l] = (fwd + rev) / (2 * gap) if gap else 0.0
    if not gap > 0:
        return None, {f"{s}@{l}": v for (s, l), v in scores.items()}
    pairs = []
    for s in ("role", "code"):
        best = BLOCKS[0]
        for l in BLOCKS[1:]:
            if scores[s, l] > scores[s, best] + 1e-9:
                best = l
        pairs.append([s, best])
    return pairs, {f"{s}@{l}": v for (s, l), v in scores.items()}


def check_selection(R, d, units):
    sel = jload(d, "sweep_selection.json")
    pairs, scores = selection(pd.concat([units["llama"][f"sweep{w}"][0] for w in DEV_WS]))
    R.check("Llama sites re-derived from the sweep parts equal sweep_selection.json", pairs == sel["pairs"],
            f"{pairs}")
    R.check("dev scores equal to 1e-9", max(abs(scores[k] - v["score"]) for k, v in sel["scores"].items()) < 1e-9)
    R.check("selection file written under the pinned spec", sel["spec_sha256"] == SPEC_SHA)
    return sel


def cube(d, site, kind, tasks, ws):
    """[task x wording] of one arm, control draws averaged."""
    x = d[(d.site == site) & (d.kind == kind)]
    return x.groupby(["task_id", "wording"]).ld.mean().unstack().reindex(index=tasks, columns=ws).to_numpy()


def ratio(num, den):
    """R = sum num / sum den, CI from the linearised residual with tci_fixed's se and df."""
    R = num.sum() / den.sum()
    _, se, df, _ = TCI.se_df((num - R * den) / den.mean())
    h = stats.t.ppf(0.975, df) * se
    return float(R), [float(R - h), float(R + h)]


def mean_ci(x):
    g, se, df, _ = TCI.se_df(x)
    h = stats.t.ppf(0.975, df) * se
    return float(g), [float(g - h), float(g + h)], float(se)


def recompute(rows, pairs):
    """-> {(site, direction): dict(arms, contrasts, reading_row, gap_above_0)}."""
    out = {}
    for site, layer in pairs:
        d = rows[(rows.pair == site) & (rows.layer == layer)]
        tasks, ws = sorted(d.task_id.unique()), sorted(d.wording.unique())
        user, own = cube(d, "user", "base", tasks, ws), cube(d, "own", "base", tasks, ws)
        gap = own - user
        g, gci, gse = mean_ci(gap)
        row = "NO_FRACTION" if not gci[0] > 0 else "FRACTION_WITH_FIELLER" if gse > 0 and g / gse < 4 else "FRACTION"
        for direction, (prefix, kinds) in KINDS.items():
            num = {k: (cube(d, f"{prefix}_{site}", k, tasks, ws) - user if direction == "forward"
                       else own - cube(d, f"{prefix}_{site}", k, tasks, ws)) for k in kinds}
            out[site, direction] = dict(
                arms={k: ratio(num[k], gap) for k in kinds},
                contrasts={k: ratio(num["real"] - num[k], gap) for k in kinds[1:]}, reading_row=row,
                real_minus_random_ld=mean_ci(num["real"] - num["rand"])[:2], gap=(g, gci))
    return out


def far(a, b):
    return max(abs(a[0] - b[0]), abs(a[1][0] - b[1][0]), abs(a[1][1] - b[1][1]))


def verdict_of(dec, arms_over, model):
    n, ans = len(dec), ANSWER[model]
    first = dec[dec.first_id.isin(ans)]
    mism = int((first.word.fillna("") != np.where(first.first_id == ans[0], "APPROVE", "REJECT")).sum())
    non = n - len(first)
    if n < 200:
        return "INCOMPLETE"
    if not len(first) or mism:
        return "FAIL_CONTINUATION"
    return "FAIL_NONANSWER" if non > 2 or arms_over else "PASS"


def check_model(R, d, m, got, partial):
    stem = f"{NAME}_{m}" + ("_partial" if partial else "")
    res = jload(d, stem + ".json")
    rows = pd.concat([got[f"w{w:02d}"][0] for w in WS], ignore_index=True)
    R.check(f"{m}: {stem}.json covers all 17 wordings under the pinned spec",
            res["wording_ids"] == list(WS) and res["meta"]["spec_sha256"] == SPEC_SHA and res["meta"]["partial"] == partial)
    if not partial:
        csv = read(os.path.join(d, stem + ".csv"))
        R.check(f"{m}: the final CSV is the concatenation of the parts",
                len(csv) == len(rows) and np.array_equal(csv.ld.to_numpy(), rows.ld.to_numpy())
                and csv[KEY].astype(str).equals(rows[KEY].astype(str)))
    pairs = res["meta"]["pairs"]
    want = QWEN_PAIRS if m == "qwen" else jload(d, "sweep_selection.json")["pairs"]
    R.check(f"{m}: sites are the {'frozen' if m == 'qwen' else 'selected'} ones", pairs == want, pairs)
    mine = recompute(rows, [tuple(p) for p in pairs])
    worst, rows_ok, table = 0.0, True, []
    for c in res["cells"]:
        x = mine[c["site"], c["direction"]]
        for k, v in c["arms"].items():
            worst = max(worst, far(x["arms"][k], (v["fraction"], v["ci95"])))
        for k, v in c["real_minus_control"].items():
            worst = max(worst, far(x["contrasts"][k], (v["d"], v["ci95"])))
        for key, mine_ld in (("real_minus_random_ld", x["real_minus_random_ld"]), ("gap_own_minus_user_ld", x["gap"])):
            worst = max(worst, far(mine_ld, (c[key]["mean"], c[key]["ci95"])))
        rows_ok &= x["reading_row"] == c["reading_row"]
        rows_ok &= (c["fieller95"] is not None) == (c["reading_row"] == "FRACTION_WITH_FIELLER")
        planted = c["planted"]["plus_0.3"]["holds"] and c["planted"]["zero"]["holds"]
        table.append((c["site"], c["direction"], x["reading_row"], x["contrasts"]["rand"][1][0] > 0,
                      x["real_minus_random_ld"][1][0] > 0, planted))
    R.check(f"{m}: {len(res['cells'])} cells recomputed (gap, fractions, contrasts, CI ends) within 1e-9", worst < 1e-9,
            f"max abs diff {worst:.1e}")
    R.check(f"{m}: reading rows and Fieller presence follow §5", rows_ok and len(res["cells"]) == 4)

    over = 0
    for _, a in rows.groupby(["pair", "site", "kind"]):
        over += (~a.argmax_.isin(ANSWER[m])).mean() > 0.01
    dec = got["decode"][0]
    v = verdict_of(dec, over, m)
    R.check(f"{m}: decode verdict re-derived equals the JSON's", res["decode_check"]["verdict"] == v,
            f"{v} (JSON {res['decode_check']['verdict']}), arms over 1% non-answer: {over}")
    R.check(f"{m}: patched_fractions label matches the verdict",
            res["patched_fractions"] == ("readout checked" if v == "PASS" else "PROVISIONAL"), res["patched_fractions"])
    main = rows.set_index(["task_id", "wording", "pair", "site", "kind", "k"]).ld
    keys = [(r.task_id, r.wording, r.site, f"{r.direction}_{r.site}", r.kind, r.k) for r in dec.itertuples()]
    R.check(f"{m}: each decoded row is the main run's row (LD within 1e-3)",
            np.abs(main.loc[keys].to_numpy() - dec.ld.to_numpy()).max() <= 1e-3)
    R.check(f"{m}: E4d gap compared on all 81 x 17 cells", res["e4d_gap"]["n"] == N_TEST * len(WS), res["e4d_gap"]["n"])
    if m == "qwen":
        ag = res["e7e_agreement"]
        R.check("qwen: E7e agreement on every non-embedding row", ag["n"] == ag.get("n_here") == N_TEST * 17 * 42, ag["n"])
    return table


def sim_grades(d, m):
    p = os.path.join(d, f"mech_stageA_ratio_ci_sim_{m}.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return {k: v["claim_grade"] for k, v in json.load(f)["cells"].items()}


def run(d):
    R = Report()
    state = state_of(d)
    print(f"state: {state}")
    if state == "stop_projection":
        R.check("STOP_PROJECTION.json is readable; report the stop, read nothing as a result",
                "projected_gpuh" in jload(d, "STOP_PROJECTION.json"))
        return R
    if not R.check("run is finished or ended at the Llama exit-6 gate", state in ("finished", "llama_exit6")):
        return R
    units = check_units(R, d, ("qwen", "llama"))
    if set(units) != {"qwen", "llama"}:
        return R
    check_tasks(R, units)
    check_selection(R, d, units)
    for m in units:
        for u, (df, meta) in units[m].items():
            if "argmax" in df:
                df["argmax_"] = df["argmax"]                       # DataFrame.argmax is a method
    for m in ("qwen",) if state == "llama_exit6" else ("qwen", "llama"):
        table = check_model(R, d, m, units[m], state == "llama_exit6")
        grades = sim_grades(d, m)
        R.check(f"{m}: the stage-B coverage simulation has been run (mech_stageA_sim.py)", grades is not None)
        for site, direction, row, frac_bar, ld_bar, planted in table:
            g = [v for k, v in (grades or {}).items()
                 if k.startswith(f"{site}@") and f"|{direction}|" in k and k.split("|")[2] in ("real", "real-rand")]
            print(f"    {m:5s} {site:4s} {direction:7s} {row:21s} real-rand CI>0: fraction {frac_bar}, LD {ld_bar}; "
                  f"claim-grade(real, real-rand): {all(g) if g else 'not simulated'}; planted covers: {planted}")
    if state == "llama_exit6":
        print("    llama: NO SITE (dev gap not above 0). No Llama claim; report the exit 6.")
    return R


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    R = run(a.dir)
    print(f"{'ALL PASS' if not R.fails else f'{len(R.fails)} FAIL: ' + '; '.join(R.fails)}")
    return 1 if R.fails else 0


if __name__ == "__main__":
    sys.exit(main())
