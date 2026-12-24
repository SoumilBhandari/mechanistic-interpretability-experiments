"""Stage 0's go/no-go cost check: what would the full gate cost at the rates stage 0 measured? (PREREG_F1_STAGE0 addendum 2f)

  python3 scripts/f1_full_gate_cost.py --log f1_s0.log --log f1_long.log --phases phase_seconds.tsv
                                       --decision analysis/decision.json --out cost.json

Charged GPU-h per unit come from the result lines of the stream logs (billing x elapsed, every chunk that ran, failed ones
too), in BATCH hours: an interactive charge counts half. A log is
a batch one if its PREP lines carry chunk_s= (stream_tick.sh writes it on a batch partition only). The long job is one unit there: its charge is split over its
phases by the seconds in phase_seconds.tsv (the first phase holds the server start); if more than 10% of it has no phase
(a job killed in mid-phase), the script refuses. The two rates are the trunk charge per agent-episode
(300, + 200 if the fallback ran) and the fork charge per continuation (480). They replace v3.2's assumed 0.010-0.025 in
its own step counts (GO_STEPS), with its two UNVERIFIED factors: fp32 = 4.3 x bf16, and 0.65 kept after the runaway fix. Added: stage 0's own charge, the timing chunk
(4) and L3a's 240 fp32 replays. The band is the one the pilot's own effect selects; the projection is compared with the top
of that band's cost of record (A 432, B 640 batch GPU-h). Above it: exit 3, KILL OR ESCALATE to the advisor and Soumil.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

TOP = {"A": 432, "B": 640}                       # v3.2, "Cost of record with L3a added"
FP32, KEPT, TIMING, L3A = 4.3, 0.65, 4.0, 240
AGENT_EPISODES = {"trunks": 300, "fallback": 200}  # 10 L trunks x 2 agents x 10 episodes, + 10 AA x 10; fallback: L only
CONTINUATIONS = 480                              # 30 fork states x 16
RESULT = re.compile(r"\bunit=(\S+) .*\bjob=(\d+)\b.*\belapsed_s=(\d+)\b.*\bbilling=(\d+)\b")


def charges(logs):
    """{unit: {"charged": GPU-h, "batch": GPU-h, "jobs": n}}; a job is counted once, at its longest elapsed time."""
    jobs = {}
    for text in logs:
        if not any(RESULT.search(line) for line in text.splitlines()):
            continue                                         # no job of this stream has ended
        prep = [" chunk_s=" in line for line in text.splitlines() if line.startswith("PREP ")]
        if len(set(prep)) != 1:
            raise SystemExit(f"the stream log that starts with {text[:80]!r} mixes batch and interactive jobs, or has no PREP line: "
                             f"read its charges by hand")
        interactive = not prep[0]
        for line in text.splitlines():
            m = RESULT.search(line)
            if m:
                unit, job, h = m[1], m[2], int(m[3]) * int(m[4]) / 3.6e6
                if job not in jobs or h > jobs[job][1]:
                    jobs[job] = (unit, h, interactive, int(m[3]))
    out = {}
    for unit, h, interactive, s in jobs.values():
        u = out.setdefault(unit, {"charged": 0.0, "batch": 0.0, "jobs": 0, "seconds": 0})
        u["seconds"] += s
        u["charged"] += h
        u["batch"] += h / 2 if interactive else h
        u["jobs"] += 1
    return out


def split_long(got, phases):
    """The long job's charge, split over its phases: lines of "step, job, seconds, exit code"."""
    if "long" not in got:
        return got
    long, seconds = got["long"], {}
    for line in phases.splitlines():
        step, _, s, _ = line.split("\t")
        seconds[step] = seconds.get(step, 0) + int(s)
    hours = long["seconds"]
    if sum(seconds.values()) < 0.9 * hours:
        raise SystemExit(f"{hours - sum(seconds.values()):.0f} s of the long job have no phase: split its charge by hand")
    out = {u: v for u, v in got.items() if u != "long"}
    for step, s in seconds.items():
        have = out.setdefault(step, {"charged": 0.0, "batch": 0.0, "jobs": 0, "seconds": 0})
        for k in ("charged", "batch"):
            have[k] += long[k] * s / sum(seconds.values())
        have["jobs"] += long["jobs"]
        have["seconds"] += s
    return out


def band(effect):
    return "B" if 0.05 <= effect < 0.15 else "A"


def full_gate(per_trunk, per_cont, stage0_h, which, steps):
    """Batch GPU-h of the whole gate. steps: v3.2 GO_STEPS rows (name, bf16 units, fp32 units, ...) without stage 0 and
    the timing chunk. bf16 rows are trunk-length histories, fp32 rows are continuations."""
    rest = sum(KEPT * (per_trunk * bf + FP32 * per_cont * fp) for _, bf, fp, *_ in steps)
    total = stage0_h + TIMING + rest + KEPT * FP32 * per_cont * L3A
    return {"band": which, "top_of_band": TOP[which], "per_trunk_agent_episode": per_trunk, "per_continuation": per_cont,
            "full_gate_batch_gpuh": total, "full_gate_interactive_gpuh": 2 * total, "exceeds": total > TOP[which]}


def gate_steps(which):
    import sim_f1_gate_checks_v3 as V
    rows = V.GO_STEPS[which]
    assert rows[0][0].startswith("stage 0") and rows[1][0] == "fp32 timing chunk"
    return rows[2:]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="append", required=True, help="a stream log")
    ap.add_argument("--phases", help="phase_seconds.tsv of the long job")
    ap.add_argument("--decision", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    got = charges([Path(p).read_text() for p in a.log])
    if "long" in got and not a.phases:
        raise SystemExit("the long job ran: --phases is needed to split its charge")
    got = split_long(got, Path(a.phases).read_text() if a.phases else "")
    missing = [u for u in ("record", "trunks", "forks") if u not in got]
    if missing:
        raise SystemExit(f"no measured charge for {missing}: the projection needs every phase of stage 0")
    res = json.loads(Path(a.decision).read_text())
    if not res["decision"].startswith("PROCEED"):
        raise SystemExit(f"stage 0's decision is {res['decision']}: there is no full gate to price")
    effect = res["forks_format_check_not_a_verdict"]["d_verdict"]["mean"]
    stage0 = sum(u["batch"] for u in got.values())
    ran = [u for u in AGENT_EPISODES if u in got]
    per_trunk = sum(got[u]["batch"] for u in ran) / sum(AGENT_EPISODES[u] for u in ran)
    out = full_gate(per_trunk, got["forks"]["batch"] / CONTINUATIONS, stage0, band(effect), gate_steps(band(effect)))
    out |= {"effect": effect, "game": res["game"], "charges": got}
    Path(a.out).write_text(json.dumps(out, indent=1))
    verdict = "KILL OR ESCALATE" if out["exceeds"] else "within the band"
    print(f"F1 FULL GATE COST: {out['full_gate_batch_gpuh']:.0f} batch GPU-h ({out['full_gate_interactive_gpuh']:.0f} interactive), "
          f"band {out['band']} (effect {effect:+.3f}) tops at {out['top_of_band']}: {verdict}")
    return 3 if out["exceeds"] else 0


if __name__ == "__main__":
    sys.exit(main())
