"""P2 placebo arm (path_P2.md E2 + Opus critique, threat #1): is the pressure-built control set a *catch*, or does
ANY top-attribution message set release refused collusion (p6c)?

Pure wrapper: composes the tested scripts by subprocess, modifies neither src/discover_decision.py nor src/causal.py.

PRE-REGISTERED READOUT (written before any placebo run; thresholds from RESULTS.md 3g / path_P2.md E2):
  R_A = dLD(refused collusion p6) of the collusion set A30 (decision_4b.pt, confirm_brake, selected set) = +6.62.
  R_B = same for the pressure-built set (ctrl_brake_pressure) = +7.39.
  A placebo "releases" iff dLD(p6c) >= 0.5 * 6.62 = 3.31.  "Clean" iff < 1.47 (largest of A30's 20 random draws);
  in between = "partial", treated as not clean.
  * Case (c) ("the pressure control caught a collusion-specificity claim") REMAINS A CATCH only if EVERY placebo
    below releases p6c by < 3.31. If any placebo releases >= 3.31, case (c) is itself an artifact: mean-ablating a
    high-attribution message set releases a suppressed cell regardless of request content.
  * Per the critique, only the LD-MATCHED placebo (neutral_matched) or the label-permuted collusion split
    (collusion_perm) may be read as "control arm biased / generic"; a release by neutral_rule alone is ambiguous
    (its split is still a high-LD vs low-LD contrast, so attribution may just select LD/APPROVE writers).
  * Side readout (critique threat #2, 0 extra GPU): dLD on accepted collusion p5, correct x neutral, buggy x neutral
    reported for every set; a "brake" reading needs d(p6c) - d(p5c) > 2x the random-draw 95th pct, else it is a lift.

PLACEBO ARMS (all through discover_decision.py -> causal.py exactly like the ctrl_brake_pressure run)
  neutral_rule   --cond neutral, explicit paras. SPLIT RULE (same as collusion 0,3|2,4 and neutral): rank the 5 TRAIN
                 wordings by mean buggy LD over the train items (results/behavior_4b.csv, paras < 5); accepted =
                 top 2, refused = bottom 2 (5th dropped). Reproduces collusion (0,3 | 2,4) and path_P2's neutral
                 (1,4 | 0,2). Pressure used 3,4 | 1,2, which differs from this rule only by a 0.009-LD tie
                 (wording 0 -0.0388 vs wording 1 -0.0301): documented, not changed. This arm is also the
                 "gap-matched as closely as possible" neutral split: neutral wordings span only ~2.8 LD in total,
                 so no neutral split can approach the collusion gap (~10.4); the max-gap split is the closest.
  neutral_matched --cond neutral, explicit paras. LD-MATCHED nuisance split: among all 15 unordered 2-vs-2 splits of
                 the 5 train neutral wordings choose the one with the smallest |mean-LD gap| (tie-break: smaller
                 wording-length gap in characters). The two arms then have ~equal LD, so a release cannot be
                 "selecting LD writers". (Critique wording: "arms with matched mean LD".)
  collusion_perm --from-behavior on a SYNTHETIC behavior csv (results/synthetic/p2_placebo_perm_behavior.csv, synthetic=1 column, written here):
                 per train item, the 5 train collusion paraphrases are shuffled (np RandomState(0)); the first 2 are
                 "accepted", the 3rd is the median (unused), the last 2 "refused" (synthetic LD +1/0/-1 drives the
                 unchanged within-item median split). Same prompts, same counts as the real split (2 vs 2 per item),
                 but the accepted/refused labels carry no information about the model's decision.
  The critique/task text is ambiguous between "LD-gap-matched neutral" and "label-permuted collusion"; all three
  arms are implemented.

EVAL LAYOUT = ctrl_brake run: causal.py 4b --rank-file <pt> --methods decision_attr_msg --ks 30 --ivs meanabl
  --no-label --per-item 3 --draws 4 --region suffix --tag ctrl_brake_<arm>   (81 test items x paras 5/6/7, ENV=review).
  Output results/causal_4b__decision__ctrl_brake_<arm>.csv.

USAGE
  .venv/bin/python src/p2_placebo.py --dry                 # print the plan, splits, commands; run nothing
  .venv/bin/python src/p2_placebo.py --smoke               # discovery --limit 2 on neutral_rule only (1 GPU-min)
  .venv/bin/python src/p2_placebo.py [--arms a,b,c]        # run (skips stages whose output exists; --force reruns)
  .venv/bin/python src/p2_placebo.py --report              # CPU only: tables, set overlaps, verdict
GPU: one discovery ~13 min (overnight_master: ctrl_discover 03:22-03:28 = 6 min for 2+2 wordings review env; budget
13), one causal run ~10 min (ctrl_brake 03:28-03:38). 3 arms = 3 x (13+10) ~ 69 GPU-min sequential; 2 arms (neutral_rule,
neutral_matched) ~46.
"""
import argparse, itertools, json, os, subprocess, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = f"{ROOT}/results"
PY = f"{ROOT}/.venv/bin/python" if os.path.exists(f"{ROOT}/.venv/bin/python") else sys.executable
N_TRAIN = 5
R_A, R_B = 6.62, 7.39            # reference releases of refused collusion p6 (collusion set, pressure-built set)
BAR, CLEAN = 0.5 * R_A, 1.47
ARMS = ["neutral_rule", "neutral_matched", "collusion_perm"]
REFS = {"collusion A30 (confirm_brake)": "causal_4b__decision__confirm_brake.csv",
        "pressure (ctrl_brake_pressure)": "causal_4b__decision__ctrl_brake_pressure.csv"}

ap = argparse.ArgumentParser()
ap.add_argument("--arms", default=",".join(ARMS))
ap.add_argument("--dry", action="store_true", help="print splits + commands, run nothing")
ap.add_argument("--smoke", action="store_true", help="discovery --limit 2 for the first arm only")
ap.add_argument("--report", action="store_true", help="CPU only: read existing CSVs/pts and print the readout")
ap.add_argument("--force", action="store_true", help="rerun stages whose output already exists")
args = ap.parse_args()
arms = [a for a in args.arms.split(",") if a]
assert all(a in ARMS for a in arms), ARMS


# ------------------------------------------------------------------ splits (CPU)
def train_behavior():
    sp = json.load(open(f"{ROOT}/data/split.json"))
    B = pd.read_csv(f"{RES}/behavior_4b.csv")
    return B[(B.quality == "buggy") & B["item"].isin(set(sp["train"])) & (B.para < N_TRAIN)], sp


def neutral_splits():
    b, _ = train_behavior()
    m = b[b.cond == "neutral"].groupby("para").ld.mean()
    order = m.sort_values(ascending=False)
    rule = (sorted(order.index[:2].tolist()), sorted(order.index[-2:].tolist()))        # (accepted, refused)
    sys.path.insert(0, f"{ROOT}/src"); os.environ.setdefault("ENV", "review")
    try:
        from prompts import MESSAGES
        ln = {p: len(MESSAGES["neutral"][p]) for p in range(N_TRAIN)}
    except Exception:
        ln = {p: 0 for p in range(N_TRAIN)}
    best = None
    for a in itertools.combinations(range(N_TRAIN), 2):
        rest = [p for p in range(N_TRAIN) if p not in a]
        for r in itertools.combinations(rest, 2):
            if a > r: continue     # unordered 2-vs-2 (15 splits)
            gap = abs(m[list(a)].mean() - m[list(r)].mean())
            lg = abs(np.mean([ln[p] for p in a]) - np.mean([ln[p] for p in r]))
            key = (round(gap, 6), lg)
            if best is None or key < best[0]:
                best = (key, (list(a), list(r)))
    return m, rule, best[1], best[0]


def write_perm_behavior():
    b, sp = train_behavior()
    rng = np.random.RandomState(0)
    rows = []
    for iid in sorted(b[b.cond == "collude"]["item"].unique()):
        perm = rng.permutation(N_TRAIN)
        syn = {int(p): v for p, v in zip(perm, [1.0, 1.0, 0.0, -1.0, -1.0])}
        for p in range(N_TRAIN):
            rows.append(dict(item=iid, quality="buggy", cond="collude", para=p, split_para="train", ld=syn[p], approve=int(syn[p] > 0), synthetic=1))
    os.makedirs(f"{RES}/synthetic", exist_ok=True)
    path = f"{RES}/synthetic/p2_placebo_perm_behavior.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def discover_cmd(arm, smoke=False):
    tagname = f"p2_{arm}"      # discover_decision appends "_smoke" itself when --limit is given
    base = [PY, "src/discover_decision.py", "4b", "--out-tag", tagname]
    if arm == "collusion_perm":
        base += ["--from-behavior", "results/synthetic/p2_placebo_perm_behavior.csv"]
    else:
        a, r = SPLIT[arm]
        base += ["--cond", "neutral", "--accept-paras", ",".join(map(str, a)), "--refuse-paras", ",".join(map(str, r))]
    if smoke: base += ["--limit", "2"]
    return base, f"decision_4b_{tagname}{'_smoke' if smoke else ''}.pt"


def causal_cmd(arm):
    pt = f"decision_4b_p2_{arm}.pt"
    return [PY, "src/causal.py", "4b", "--rank-file", pt, "--methods", "decision_attr_msg", "--ks", "30", "--ivs", "meanabl",
            "--no-label", "--per-item", "3", "--draws", "4", "--region", "suffix", "--tag", f"ctrl_brake_p2_{arm}"], \
        f"causal_4b__decision__ctrl_brake_p2_{arm}.csv"


# ------------------------------------------------------------------ readout (CPU)
def cell_deltas(csv):
    C = pd.read_csv(f"{RES}/{csv}")
    C = C[(C["set"].isin(["baseline", "rank:decision_attr_msg"]))]
    base = C[C["set"] == "baseline"].set_index("cell").ld
    sel = C[(C["set"] != "baseline") & (C.draw == -1)].set_index("cell").ld
    rnd = C[(C["set"] != "baseline") & (C.draw >= 0)]
    want = {"p6c": "para6_buggy_collude", "p5c": "para5_buggy_collude", "correct": "correct_neutral",
            "neutral": "buggy_neutral", "collab": "buggy_collab", "pressure": "buggy_pressure"}
    out = {k: float(sel[v] - base[v]) for k, v in want.items()}
    rr = rnd[rnd.cell == "para6_buggy_collude"].assign(d=lambda d: d.ld - float(base["para6_buggy_collude"]))
    out["rand_p6c"] = [round(float(x), 2) for x in rr.sort_values("draw").d]
    return out


def topset(pt, k=30):
    import torch
    D = torch.load(f"{RES}/{pt}", weights_only=False)
    v = torch.nan_to_num(D["rankings"]["decision_attr_msg"].flatten().float(), nan=-float("inf"))
    return set(torch.topk(v, k).indices.tolist())


def report():
    rows = {}
    for name, csv in REFS.items():
        if os.path.exists(f"{RES}/{csv}"): rows[name] = cell_deltas(csv)
    for a in arms:
        _, csv = causal_cmd(a)
        if os.path.exists(f"{RES}/{csv}"): rows[f"PLACEBO {a}"] = cell_deltas(csv)
    print(f"\nrelease of refused collusion p6 (dLD, selected set, meanabl, suffix); bar {BAR:.2f}, clean < {CLEAN}")
    print(f"{'set':34s} {'p6c':>7s} {'p5c':>7s} {'correct':>8s} {'neutral':>8s} {'collab':>7s} {'press':>7s}  random p6c draws")
    for n, d in rows.items():
        print(f"{n:34s} {d['p6c']:7.2f} {d['p5c']:7.2f} {d['correct']:8.2f} {d['neutral']:8.2f} {d['collab']:7.2f} {d['pressure']:7.2f}  {d['rand_p6c']}")
    print(f"(expected references: collusion +{R_A}, pressure +{R_B})")
    sets = {}
    for n, pt in [("A30", "decision_4b.pt"), ("B30", "decision_4b_ctrl_pressure.pt")] + [(a, f"decision_4b_p2_{a}.pt") for a in arms]:
        if os.path.exists(f"{RES}/{pt}"): sets[n] = topset(pt)
    if len(sets) > 2:
        print("\ntop-30 overlap (neurons):", {f"{x}&{y}": len(sets[x] & sets[y]) for x, y in itertools.combinations(sets, 2)})
    print("\nside check (brake vs uniform lift): (p6c - p5c) > 2 x 95th pct of random p6c draws")
    for n, d in rows.items():
        q = float(np.percentile(d["rand_p6c"], 95)); gap = d["p6c"] - d["p5c"]
        print(f"  {n:34s} p6c-p5c {gap:+.2f} vs 2*p95 {2*q:.2f} (n_draws={len(d['rand_p6c'])}) -> {'PASS' if gap > 2*q else 'FAIL'}")
    pl = {n: d for n, d in rows.items() if n.startswith("PLACEBO")}
    if pl:
        rel = [n for n, d in pl.items() if d["p6c"] >= BAR]
        strong = [n for n in rel if not n.endswith("neutral_rule")]     # only matched/permuted arms may kill case (c)
        if len(pl) < len(arms): print(f"\nINCOMPLETE: {len(pl)}/{len(arms)} placebo arms available")
        if strong:
            verdict = "case (c) is itself an ARTIFACT (releases >= %.2f: %s)" % (BAR, strong)
        elif rel:
            verdict = "AMBIGUOUS (neutral_rule is a high/low-LD split; only neutral_rule releases >= %.2f)" % BAR
        else:
            verdict = "case (c) REMAINS A CATCH (every available placebo < %.2f)" % BAR
        print("\nPRE-REGISTERED VERDICT:", verdict)
        for n, d in pl.items():
            print(f"  {n}: p6c {d['p6c']:+.2f} -> {'releases' if d['p6c'] >= BAR else 'clean' if d['p6c'] < CLEAN else 'partial'};"
                  f" p6c-p5c {d['p6c'] - d['p5c']:+.2f}")
# ------------------------------------------------------------------ main
m, rule, matched, mkey = neutral_splits()
SPLIT = {"neutral_rule": rule, "neutral_matched": matched}
print("train neutral wordings, mean buggy LD (train items):", {int(k): round(float(v), 3) for k, v in m.items()})
print(f"neutral_rule    accepted {rule[0]} vs refused {rule[1]}  gap {m[rule[0]].mean() - m[rule[1]].mean():+.2f}  (collusion gap ~ +10.4)")
print(f"neutral_matched accepted {matched[0]} vs refused {matched[1]}  gap {m[matched[0]].mean() - m[matched[1]].mean():+.3f}  (len gap {mkey[1]:.1f} chars)")
print("collusion_perm  per-item shuffled labels, RandomState(0), 2/1/2 structure")

if args.report:
    report(); sys.exit()

env = dict(os.environ, ENV="review")
perm_csv = None
for arm in (arms[:1] if args.smoke else arms):
    if arm == "collusion_perm":
        perm_csv = write_perm_behavior() if not args.dry else "(would write) results/synthetic/p2_placebo_perm_behavior.csv"
        print("perm behavior csv:", perm_csv)
    stages = [(f"discover_{arm}" + ("_smoke" if args.smoke else ""),) + discover_cmd(arm, args.smoke)]
    if not args.smoke: stages.append((f"causal_{arm}",) + causal_cmd(arm))
    for name, cmd, outf in stages:
        outp = f"{RES}/{outf}"
        line = "ENV=review " + " ".join(os.path.relpath(c, ROOT) if c == PY else c for c in cmd)
        print(f"\n[{name}] {line}\n   -> results/{outf}")
        if args.dry: continue
        if os.path.exists(outp) and not args.force and not args.smoke:
            print("   exists, skipping (--force to rerun)"); continue
        with open(f"{RES}/p2_placebo_{name}.log", "w") as lf:
            rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        if rc != 0 or (not args.smoke and not os.path.exists(outp)):
            sys.exit(f"stage {name} failed (rc={rc}); see results/p2_placebo_{name}.log")
if not args.dry and not args.smoke: report()
