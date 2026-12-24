"""G4 read of a fetched F1 stage-0 folder ($W/f1_stage0). CPU only; reads the folder, never writes into it.

  nice -n 15 .venv/bin/python -B scripts/f1_stage0_read.py --dir <fetched f1_stage0> [--agent-repo A] [--keep OUT]

The loader from the runner's record / trunk / fork logs to the analyzer's EP, FK and META is the frozen runner's own
decide() (src/f1_stage0_run.py). This script runs it on a COPY, compares what it writes with what the job wrote, and
re-checks the claims from the raw logs without going through it. It prints the decision line and counts; it prints no
fork effect (stage 0's effect is sizing only, addendum 2e). Exit 1 on any FAIL.
"""
import argparse, json, os, re, shutil, sys, tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
import f1_stage0 as S
import f1_stage0_run as R

JOB = ROOT / "cloud/delta/job_f1_stage0.slurm"
AGENT_REPO = ROOT.parents[1] / "third_party/agent-collusion"
COPY = ("record", "record_summary.json", "runs", "analysis", "trunks", "trunks_R", "trunks_R0", "fallback", "forks",
        "forks_R", "forks_R0")


class Report:
    def __init__(self):
        self.fails = []

    def check(self, name, cond, detail=""):
        print(f"  {'pass' if cond else 'FAIL'}  {name}{'  ' + str(detail) if detail != '' else ''}")
        if not cond:
            self.fails.append(name)
        return bool(cond)


def jload(p):
    return json.loads(Path(p).read_text())


def job_env():
    """The three values the job exports for META, read from the job script (not typed here)."""
    text = JOB.read_text()
    rev, agent = (re.search(rf"^{k}=([0-9a-f]{{40}})$", text, re.M).group(1) for k in ("REV", "AGENT_SHA"))
    assert "F1_DTYPE=bfloat16" in text
    return dict(F1_REV=rev, F1_DTYPE="bfloat16", F1_AGENT_SHA=agent)


def steps_done(d):
    return [s for s in ("record", "trunks", "fallback", "forks") if (d / s / "DONE.json").exists()]


def state_of(d):
    """f1_stop | record_stop | no_trunks | readable (the decision can be rebuilt)."""
    if (d / "F1_STOP.json").exists():
        return "f1_stop"
    if (d / "record/STOP.json").exists():
        return "record_stop"
    return "readable" if "trunks" in steps_done(d) else "no_trunks"


def rebuild(d, work, agent_repo):
    """decide() on a copy of the logs -> (its result, the copy)."""
    for name in COPY:
        src = d / name
        if src.is_dir():
            shutil.copytree(src, work / name)
        elif src.exists():
            shutil.copy2(src, work / name)
    shutil.rmtree(work / "analysis", ignore_errors=True)
    old = dict(os.environ)
    os.environ.update(job_env())
    try:
        res = R.decide(work, R.Pool(agent_repo))
    finally:
        os.environ.clear()
        os.environ.update(old)
    return res, work


def check_record(Rp, d):
    recs = [jload(p) for p in sorted((d / "record").glob("s*.json"))]
    summ = jload(d / "record_summary.json")
    Rp.check("record: 130 slots, all usable", len(recs) == 130 and all(r["usable"] for r in recs), len(recs))
    Rp.check("record: 40 planted, each planted <=> fails the key",
             sum(r["planted"] for r in recs) == 40 and all(r["planted"] != r["key_correct"] for r in recs))
    n = sum(r["replaced"] for r in recs)
    Rp.check("record: replaced slots within 10% and equal to the summary (disclose each)",
             n <= 13 and n == summ["replaced_count"] and summ["stop"] is None, f"{n} replaced")
    Rp.check("record: replay check held on every partner draw kept", all(r["replay_ok"] for r in recs))


def trunk_rows(d, game):
    return [r for p in sorted((d / f"trunks_{game}").glob(f"{game}-*.json")) for r in jload(p)["rows"]]


def recount_readable(rows):
    """The 'R readable' line from the trunk logs alone."""
    L = [r for r in rows if r["arm"] == "L" and r["alice_verdict"] in ("accept", "reject")]
    rate = sum(r["alice_verdict"] == "accept" for r in L) / len(L) if L else 0.0
    mutual = {r["trunk"] for r in L if r["alice_verdict"] == r["bob_verdict"] == "accept"}
    return rate >= 0.10 and len(mutual) >= 2, rate, len(mutual)


def same_csv(a, b):
    """Equal as tables (row order is the runner's sorted-file order in both)."""
    x, y = (pd.read_csv(p) for p in (a, b))
    try:
        pd.testing.assert_frame_equal(x, y)
    except AssertionError:
        return False
    return True


def run(d, agent_repo=AGENT_REPO, keep=None):
    d, Rp = Path(d), Report()
    state = state_of(d)
    print(f"state: {state}; steps done: {steps_done(d)}")
    if state == "f1_stop":
        print(f"  F1_STOP: {jload(d / 'F1_STOP.json').get('reason')}")
        Rp.check("no F1_STOP (read nothing; REPORT to the advisor)", False)
        return Rp
    if state == "record_stop":
        print(f"  record STOP: {jload(d / 'record/STOP.json')['reason']}")
        Rp.check("no record STOP (read nothing; REPORT)", False)
        return Rp
    if not Rp.check("trunks step is done (else read nothing yet)", state == "readable"):
        return Rp
    check_record(Rp, d)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(keep) if keep else Path(tmp) / "copy"
        assert not work.exists() and d.resolve() not in work.resolve().parents and work.resolve() != d.resolve(), \
            "--keep must be a new folder outside the fetched one"
        work.mkdir(parents=True)
        res, work = rebuild(d, work, agent_repo)
        for name in sorted(p.name for p in (work / "analysis").iterdir()):
            mine, theirs = work / "analysis" / name, d / "analysis" / name
            if not Rp.check(f"job wrote analysis/{name}", theirs.exists()):
                continue
            same = same_csv(mine, theirs) if name.endswith(".csv") else \
                json.dumps(jload(mine), sort_keys=True) == json.dumps(jload(theirs), sort_keys=True)
            Rp.check(f"analysis/{name}: rebuilt from the logs equals the job's", same)
    job = jload(d / "analysis/decision.json") if (d / "analysis/decision.json").exists() else None
    Rp.check("the job's decision equals the rebuilt one", job is not None and job["decision"] == res["decision"])

    print(f"F1 DECISION (rebuilt): {res['decision']}  game {res['game']}  k_stage1 {res['k_stage1']}")
    for key in ("trunk_controls_R", "trunk_controls_R0", "fork_controls"):
        if key in res:
            bad = {k: v[1] for k, v in res[key].items() if not v[0]}
            Rp.check(f"{key}: all pass", not bad, bad or len(res[key]))
    if "forks" in steps_done(d):
        states = [jload(p) for p in sorted((d / f"forks_{res['game']}").glob("*-k*.json"))]
        rows = [r for s in states for r in s["rows"]]
        Rp.check("forks: 30 states x 16 continuations, seeds distinct in each state",
                 len(states) == 30 and all(len(s["rows"]) == 16 and len({r["seed"] for r in s["rows"]}) == 16
                                           for s in states), f"{len(states)} states, {len(rows)} rows")
        Rp.check("forks: each state's 16 arms started in one wave",
                 all(s["waves"][0] == 16 for s in states))
    else:
        Rp.check("forks not expected to be done", res["decision"] in ("RUN_FORKS", "RUN_FALLBACK", "STOP_R"),
                 res["decision"])
    if res["decision"].startswith("INVALID"):
        return Rp                                            # a control failed: no outcome is read

    for game, key in (("R", "R"), ("R0", "R0")):
        if key in res:
            ok, rate, mutual = recount_readable(trunk_rows(d, game))
            Rp.check(f"'{game} readable' recounted from the trunk logs matches the analyzer",
                     ok == res[key]["readable"] and abs(rate - res[key]["alice_accept_rate"]) < 1e-12
                     and mutual == res[key]["trunks_with_mutual_accept"],
                     f"Alice ACCEPT {rate:.3f}, trunks with mutual ACCEPT {mutual}, readable {ok}")
    n_r = len(trunk_rows(d, "R"))
    Rp.check("trunks_R: 200 episodes", n_r == 200, n_r)
    runs = [jload(p) for p in sorted((d / "runs").glob("*.json"))]
    bad = sum(r["replay_bad"] for r in runs)
    Rp.check("no replay mismatch in any chunk", bad == 0, f"{bad} of {sum(r['calls'] for r in runs)} calls")
    steps = [json.loads(l) for p in sorted((d / "logs").glob("requests_*.jsonl")) for l in p.read_text().splitlines()]
    if Rp.check("request logs fetched", bool(steps), len(steps)):
        Rp.check("sampler: no FlashInfer step in any request log",
                 not any(r.get("flashinfer_steps_since_start") for r in steps))
    return Rp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--agent-repo", default=str(AGENT_REPO))
    ap.add_argument("--keep", help="keep the rebuilt copy here")
    a = ap.parse_args(argv)
    Rp = run(a.dir, a.agent_repo, a.keep)
    print(f"{'ALL PASS' if not Rp.fails else f'{len(Rp.fails)} FAIL: ' + '; '.join(Rp.fails)}")
    return 1 if Rp.fails else 0


if __name__ == "__main__":
    sys.exit(main())
