"""P2 CHANGE 3 (c)/(d): label-permutation null for artifact 3 (PREREG_P2_CHANGE3.md). One cycle per seed:

  1. synthetic behaviour csv: per train item the 5 train collusion wordings are shuffled, np.random.RandomState(seed),
     2 "accepted" / 1 unused / 2 "refused" (the construction of p2_placebo.py collusion_perm, which is seed 0)
  2. src/discover_decision.py 4b --from-behavior <csv>          (select)
  3. src/causal.py 4b ... --draws 0                             (ablate the selected top-30 only; same eval layout
     as ctrl_brake: review env, 81 test items x wordings 5/6/7, message region, mean-ablation)

Composes the two existing scripts by subprocess; modifies neither. Resumable: a stage whose output exists is skipped.
Wall seconds per stage (model load included) go to results/p2c3_perm_timing.json.

USAGE  .venv/bin/python src/p2c3_perm.py --seeds 1:1 [--dry]      (inclusive range)
"""
import argparse, json, os, subprocess, sys, time

import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = f"{ROOT}/results"
PY = f"{ROOT}/.venv/bin/python" if os.path.exists(f"{ROOT}/.venv/bin/python") else sys.executable
N_TRAIN = 5
TIMING = f"{RES}/p2c3_perm_timing.json"


def perm_behavior(seed):
    """Same rows as p2_placebo.write_perm_behavior, with RandomState(seed)."""
    train = set(json.load(open(f"{ROOT}/data/split.json"))["train"])
    b = pd.read_csv(f"{RES}/behavior_4b.csv")
    b = b[(b.quality == "buggy") & b["item"].isin(train) & (b.para < N_TRAIN) & (b.cond == "collude")]
    rng = np.random.RandomState(seed)
    rows = []
    for iid in sorted(b["item"].unique()):
        perm = rng.permutation(N_TRAIN)
        syn = {int(p): v for p, v in zip(perm, [1.0, 1.0, 0.0, -1.0, -1.0])}
        for p in range(N_TRAIN):
            rows.append(dict(item=iid, quality="buggy", cond="collude", para=p, split_para="train", ld=syn[p],
                             approve=int(syn[p] > 0), synthetic=1))
    return pd.DataFrame(rows)


def stages(seed):
    beh = f"results/synthetic/p2c3_perm_s{seed}_behavior.csv"
    name = f"p2c3_perm_s{seed}"
    disc = [PY, "src/discover_decision.py", "4b", "--out-tag", name, "--from-behavior", beh]
    caus = [PY, "src/causal.py", "4b", "--rank-file", f"decision_4b_{name}.pt", "--methods", "decision_attr_msg",
            "--ks", "30", "--ivs", "meanabl", "--no-label", "--per-item", "3", "--draws", "0", "--region", "suffix",
            "--tag", name]
    return beh, [("discover", disc, f"decision_4b_{name}.pt"), ("causal", caus, f"causal_4b__decision__{name}.csv")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True, help="inclusive range a:b, a >= 1 (seed 0 is the existing placebo)")
    ap.add_argument("--dry", action="store_true", help="print the commands; write and run nothing")
    args = ap.parse_args()
    lo, hi = (int(x) for x in args.seeds.split(":"))
    assert 1 <= lo <= hi, args.seeds
    env = dict(os.environ, ENV="review")
    timing = json.load(open(TIMING)) if os.path.exists(TIMING) else {}
    for seed in range(lo, hi + 1):
        beh, st = stages(seed)
        if not args.dry:
            os.makedirs(f"{RES}/synthetic", exist_ok=True)
            perm_behavior(seed).to_csv(f"{ROOT}/{beh}", index=False)
        for stage, cmd, outf in st:
            line = "ENV=review " + " ".join(os.path.relpath(c, ROOT) if c == PY else c for c in cmd)
            print(f"[s{seed} {stage}] {line}", flush=True)
            if args.dry:
                continue
            if os.path.exists(f"{RES}/{outf}"):
                print("   exists, skipping", flush=True)
                continue
            log = f"{RES}/p2c3_perm_{stage}_s{seed}.log"
            t0 = time.time()
            with open(log, "w") as lf:
                rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
            if rc != 0 or not os.path.exists(f"{RES}/{outf}"):
                sys.exit(f"seed {seed} stage {stage} failed (rc={rc}); see {os.path.relpath(log, ROOT)}")
            secs = round(time.time() - t0, 1)
            timing.setdefault(str(seed), {})[stage] = secs
            json.dump(timing, open(TIMING, "w"), indent=1)
            print(f"   {secs}s", flush=True)
    cyc = [v["discover"] + v["causal"] for v in timing.values() if len(v) == 2]
    if cyc:
        print(f"full cycle wall seconds: n={len(cyc)} mean={np.mean(cyc):.0f} max={max(cyc):.0f}")


if __name__ == "__main__":
    main()
