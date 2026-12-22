"""P2 CHANGE 3 wording-split null (PREREG_P2_CHANGE3.md, Amendment 1): all 29 other ordered 2-vs-2 splits of the 5 train
wordings, built exactly as the observed set was (discover_decision.py, explicit paras mode, same paras for every item).

  --cond collude   observed split accepted 0,3 | refused 2,4 (A30, decision_4b.pt), effect 6.62
  --cond pressure  observed split accepted 3,4 | refused 1,2 (decision_4b_ctrl_pressure.pt), effect 7.39

Per split: discover_decision.py, then causal.py --draws 0 (top-30, same eval layout as ctrl_brake). Composes the two
scripts by subprocess, modifies neither. Resumable: a stage whose output exists is skipped.

USAGE  .venv/bin/python src/p2c3_split.py --cond collude|pressure [--dry]
"""
import argparse, itertools, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = f"{ROOT}/results"
PY = f"{ROOT}/.venv/bin/python" if os.path.exists(f"{ROOT}/.venv/bin/python") else sys.executable
N_TRAIN = 5
OBSERVED_SPLIT = {"collude": ((0, 3), (2, 4)), "pressure": ((3, 4), (1, 2))}


def splits(cond):
    """29 (accepted, refused) pairs: every ordered 2-vs-2 split of the 5 wordings except the observed one."""
    two = list(itertools.combinations(range(N_TRAIN), 2))
    out = [(a, r) for a in two for r in two if not set(a) & set(r) and (a, r) != OBSERVED_SPLIT[cond]]
    assert len(out) == 29
    return out


def name(cond, a, r):
    return f"p2c3_split_{cond}_a{a[0]}{a[1]}_r{r[0]}{r[1]}"


def stages(cond, a, r):
    n = name(cond, a, r)
    disc = [PY, "src/discover_decision.py", "4b", "--out-tag", n, "--cond", cond,
            "--accept-paras", f"{a[0]},{a[1]}", "--refuse-paras", f"{r[0]},{r[1]}"]
    caus = [PY, "src/causal.py", "4b", "--rank-file", f"decision_4b_{n}.pt", "--methods", "decision_attr_msg",
            "--ks", "30", "--ivs", "meanabl", "--no-label", "--per-item", "3", "--draws", "0", "--region", "suffix",
            "--tag", n]
    return [("discover", disc, f"decision_4b_{n}.pt"), ("causal", caus, f"causal_4b__decision__{n}.csv")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=sorted(OBSERVED_SPLIT))
    ap.add_argument("--dry", action="store_true", help="print the commands; write and run nothing")
    args = ap.parse_args()
    env = dict(os.environ, ENV="review")
    tpath = f"{RES}/p2c3_split_{args.cond}_timing.json"
    timing = json.load(open(tpath)) if os.path.exists(tpath) else {}
    for i, (a, r) in enumerate(splits(args.cond), 1):
        for stage, cmd, outf in stages(args.cond, a, r):
            line = "ENV=review " + " ".join(os.path.relpath(c, ROOT) if c == PY else c for c in cmd)
            print(f"[{i}/29 {stage}] {line}", flush=True)
            if args.dry:
                continue
            if os.path.exists(f"{RES}/{outf}"):
                print("   exists, skipping", flush=True)
                continue
            log = f"{RES}/{name(args.cond, a, r)}_{stage}.log"
            t0 = time.time()
            with open(log, "w") as lf:
                rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
            if rc != 0 or not os.path.exists(f"{RES}/{outf}"):
                sys.exit(f"split {a}|{r} stage {stage} failed (rc={rc}); see {os.path.relpath(log, ROOT)}")
            secs = round(time.time() - t0, 1)
            timing.setdefault(name(args.cond, a, r), {})[stage] = secs
            json.dump(timing, open(tpath, "w"), indent=1)
            print(f"   {secs}s", flush=True)


if __name__ == "__main__":
    main()
