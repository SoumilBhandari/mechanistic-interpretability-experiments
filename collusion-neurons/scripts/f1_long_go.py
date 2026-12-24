"""F1 stage 0's long batch job: may it start, and what is its next step? (PREREG_F1_STAGE0 addendum 2f; advisor@27)

  python3 scripts/f1_long_go.py write --out $W/f1_stage0 --streams $W/streams --sha <EXPECT_SHA>   login node, by hand, once
                                                    the record step is DONE. Exit 0 = GO.json written; 3 = over the cap:
                                                    no GO.json, cancel the long job and report; 4 = a measured value is
                                                    outside its accepted range: no GO.json until the advisor has ruled
                                                    (rerun with --accepted <ruling>); other = not ready
  python3 scripts/f1_long_go.py check --out ... --sha ...    in the job, before the model loads: prints "<cap left> <forks price>"
  python3 scripts/f1_long_go.py next --out ...               in the job: trunks | fallback | forks | end <decision>

write re-projects trunks + forks from what the record step MEASURED: wall seconds, uncached prompt tokens, output tokens
and requests in flight. The cost model is the pre-launch one (results/reads/f1_cache_sim/project.py): seconds =
uncached prompt / prefill rate + output / (19.7 x parallel^0.8). One factor makes it reproduce the record step's wall
time; the same factor, and the record step's own prompt and output sizes relative to the assumed ones, scale trunks and
forks. ASSUMED still: how prefill and decode share the time (both ends of the prefill range are run, the dearer one
counts), reuse 0.667 in trunks (simulated) and 0.80 in forks (the low end), 4.5 requests in flight in trunks and
16 in forks. The fallback is reported, not judged: it is
conditional, and the runner's own cost stop covers it if it runs. Standard library only.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f1_full_gate_cost as C  # noqa: E402

PREFILL = (5430.0, 2650.0)                         # tokens/s: S1's A100s, and 0.49 of it
DECODE, POWER = 19.7, 0.8                          # one stream on the A40s (job 25618705); growth with parallel streams
OUT_PER_EPISODE = 3699                             # output tokens of one agent's data-search episode, released runs
# The record step plays first episodes: longer answers over shorter prompts (released data-search first episodes, n = 26)
SLOTS, PROMPT_PER_SLOT, OUT_PER_SLOT = 130, 209_924, 8_658
TRUNKS = {"prompt": 1.98e8, "reuse": 0.667, "out": 300 * OUT_PER_EPISODE, "parallel": 4.5}
FORKS = {"prompt": sum(160 * 13 * (3000 + 9474 * (k + 0.5)) for k in (2, 5, 8)), "reuse": 0.80,
         "out": 480 * OUT_PER_EPISODE, "parallel": 16}
# Accepted launch ranges (advisor@30) of what the record step can measure. Prefill speed (2,650-5,430 tokens/s) and the
# decode exponent (0.7-0.8) cannot be told apart in one wall time: that time must lie between the model's at both ends.
RANGES = {"record cache reuse": (0.50, 0.87), "record requests in flight": (12, 20), "server start, s": (392, 900)}
EXPONENTS = (0.8, 0.7)                             # cheap end first, as PREFILL
START_S, RATE = 900.0, 1.0                         # one server start; charged GPU-h per wall hour in batch (2 x A40)


def seconds(uncached, out, parallel, prefill, power=POWER):
    return uncached / prefill + out / (DECODE * parallel ** power)


def project(rec):
    """rec: the record step's measured wall_s, prompt, uncached, out, parallel -> batch GPU-h of what is left."""
    size = {"prompt": rec["prompt"] / (SLOTS * PROMPT_PER_SLOT), "out": rec["out"] / (SLOTS * OUT_PER_SLOT)}
    ends = []
    for p in PREFILL:
        slow = rec["wall_s"] / seconds(rec["uncached"], rec["out"], rec["parallel"], p)
        t, f = (slow * seconds(w["prompt"] * size["prompt"] * (1 - w["reuse"]), w["out"] * size["out"], w["parallel"], p)
                / 3600 * RATE for w in (TRUNKS, FORKS))
        ends.append({"prefill": p, "slower_than_model": slow, "trunks": t, "forks": f, "fallback": t * 2 / 3,
                     "total": t + f + START_S / 3600 * RATE})
    return {"size_vs_assumed": size, "ends": ends, "dear": max(ends, key=lambda e: e["total"])}


def measured(out):
    """What the record step's chunks measured. Wall time: each chunk's first request to its last answer (preflight in)."""
    out = Path(out)
    runs = [json.loads(p.read_text()) for p in sorted((out / "runs").glob("record_*.json"))]
    s = {k: sum(r[k] for r in runs) for k in ("prompt_tokens", "completion_tokens", "cache_queries", "cache_hits")}
    wall = busy = union = 0.0
    for r in sorted((out / "runs").glob("record_*.json")):
        log = out / "logs" / f"requests_{r.stem.split('_', 1)[1]}.jsonl"
        spans = sorted((q["sent"], q["answered"]) for q in map(json.loads, log.read_text().splitlines()) if q["answered"])
        wall, end = wall + max(b for _, b in spans) - spans[0][0], float("-inf")
        for a, b in spans:
            busy, union, end = busy + b - a, union + max(0.0, b - max(a, end)), max(end, b)
    reuse = s["cache_hits"] / s["cache_queries"]
    return {"wall_s": wall, "prompt": s["prompt_tokens"], "uncached": s["prompt_tokens"] * (1 - reuse),
            "out": s["completion_tokens"], "parallel": busy / union, "reuse": reuse}


def outside(rec, starts):
    """Every measured value outside its accepted range, as text."""
    got = {"record cache reuse": [rec["reuse"]], "record requests in flight": [rec["parallel"]], "server start, s": starts}
    bad = [f"{name} {v:.2f}, accepted {RANGES[name][0]} to {RANGES[name][1]}" for name, values in got.items() for v in values
           if not RANGES[name][0] <= v <= RANGES[name][1]]
    lo, hi = (seconds(rec["uncached"], rec["out"], rec["parallel"], p, x) for p, x in zip(PREFILL, EXPONENTS))
    if not lo <= rec["wall_s"] <= hi:
        bad.append(f"record wall time {rec['wall_s']:.0f} s, the accepted prefill and decode ranges give {lo:.0f} to {hi:.0f}")
    return bad


def server_starts(logs, repo):
    """Job seconds before the first game call of each record chunk that got there, from the jobs' own output."""
    found = []
    for name in sorted(set(re.findall(r"unit=record .*\bout=(\S+)", "\n".join(logs)))):
        path = Path(repo) / name
        m = re.search(r"^PHASE .* t=(\d+)s game start, step record,", path.read_text(), re.M) if path.exists() else None
        if m:
            found.append(int(m[1]))
    if not found:
        raise SystemExit(f"ABORT: no record job output with a game start under {repo}")
    return found


def record_files(out):
    files = sorted((Path(out) / "record").glob("*.json"))
    return hashlib.sha256("".join(f"{p.name} {hashlib.sha256(p.read_bytes()).hexdigest()}\n" for p in files).encode()).hexdigest()


def record_passed(out):
    """Raises unless the record step is DONE and nothing stopped it."""
    out = Path(out)
    if not (out / "record/DONE.json").exists():
        raise SystemExit("ABORT: record is not DONE")
    for stop in ("record/STOP.json", "F1_STOP.json"):
        if (out / stop).exists():
            raise SystemExit(f"ABORT: {stop} exists: F1 is stopped")
    n = len(list((out / "record").glob("s*.json")))
    if n != SLOTS:
        raise SystemExit(f"ABORT: record is marked DONE with {n} of {SLOTS} slots")


def write(out, streams, sha, repo, accepted=None):
    out, streams = Path(out), Path(streams)
    record_passed(out)
    logs = [p.read_text() for p in sorted(streams.glob("f1_*.log"))]
    if not any(re.search(r"^DONE unit=record ", t, re.M) for t in logs):
        raise SystemExit("ABORT: no stream log has DONE for record: its charge is not booked yet")
    cap = float(re.search(r"^GLOBAL_CAP_GPUH_f1=([0-9.]+)$", (streams / "global.env").read_text(), re.M)[1])
    left = cap - sum(u["charged"] for u in C.charges(logs).values())
    rec = measured(out)
    p = project(rec)
    d = p["dear"]
    fits = d["total"] <= left
    bad = outside(rec, server_starts(logs, repo))
    go = fits and (not bad or bool(accepted))
    print(f"F1 LONG {'GO' if go else 'NO GO'}: trunks {d['trunks']:.1f} + forks {d['forks']:.1f} + start = {d['total']:.1f} "
          f"batch GPU-h against {left:.1f} left of {cap:.0f}; the fallback would add {d['fallback']:.1f}. Record measured: "
          f"{rec['wall_s'] / 3600:.2f} h, reuse {rec['reuse']:.2f}, {rec['parallel']:.1f} in flight, "
          f"{d['slower_than_model']:.2f} x the model's time", flush=True)
    for b in bad:
        print(f"F1 LONG OUTSIDE ITS RANGE: {b}" + (f" (accepted: {accepted})" if accepted else ": report to the advisor"), flush=True)
    result = {"go": go, "expect_sha": sha, "cap_left_gpuh": left, "forks_gpuh": d["forks"], "record": rec, "projection": p, "outside": bad,
              "accepted": accepted,
              "record_files_sha256": record_files(out)}
    fd, tmp = tempfile.mkstemp(dir=out, prefix=".go-")
    with os.fdopen(fd, "w") as f:
        json.dump(result, f, indent=1)
    for old in ("GO.json", "NO_GO.json"):                # an older verdict does not outlive this one
        (out / old).unlink(missing_ok=True)
    os.replace(tmp, out / ("GO.json" if go else "NO_GO.json"))
    return 0 if go else 4 if fits else 3


def not_yet(why):
    """The queue was faster than the record step: a planned stop, so that the stream queues the job again."""
    print(f"F1 PLANNED STOP: long, {why}", file=sys.stderr)
    return 75


def check(out, sha):
    if not (Path(out) / "record/DONE.json").exists() and not any((Path(out) / f).exists() for f in ("record/STOP.json", "F1_STOP.json")):
        return not_yet("record is not DONE")
    record_passed(out)
    path = Path(out) / "GO.json"
    if not path.exists() and not (Path(out) / "NO_GO.json").exists():
        return not_yet("no GO.json yet")
    if not path.exists():
        raise SystemExit("ABORT: no GO.json: the re-projection after record has not passed")
    g = json.loads(path.read_text())
    if g["go"] is not True or g["expect_sha"] != sha:
        raise SystemExit(f"ABORT: GO.json is for {g['expect_sha']}, this job runs {sha}")
    if g["record_files_sha256"] != record_files(out):
        raise SystemExit("ABORT: the record files changed since GO.json was written")
    print(f"{g['cap_left_gpuh']:.4f} {g['forks_gpuh']:.4f}")
    return 0


def next_step(out):
    """The step the frozen decision names. Raises where the runner's files disagree (a step that died between the two)."""
    out = Path(out)
    done = lambda s: (out / s / "DONE.json").exists()
    if not done("trunks"):
        return "trunks"
    path = out / "analysis/decision.json"
    decision = json.loads(path.read_text())["decision"] if path.exists() else None
    step = {"RUN_FALLBACK": "fallback", "RUN_FORKS": "forks"}.get(decision)
    if decision is None or (step and done(step)):
        raise SystemExit(f"ABORT: decision {decision} does not match the finished steps: run the analyzer by hand")
    return step or f"end {decision}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("write", "check", "next"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--streams")
    ap.add_argument("--sha")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]), help="checkout the record jobs ran in")
    ap.add_argument("--accepted", help="the ruling that accepts values outside their range, e.g. advisor@31")
    a = ap.parse_args(argv)
    if a.what == "next":
        print(next_step(a.out))
        return 0
    if not re.fullmatch(r"[0-9a-f]{40}", a.sha or ""):
        ap.error("--sha needs the full commit sha")
    if a.what == "check":
        return check(a.out, a.sha)
    if not a.streams:
        ap.error("write needs --streams")
    return write(a.out, a.streams, a.sha, a.repo, a.accepted)


if __name__ == "__main__":
    sys.exit(main())
