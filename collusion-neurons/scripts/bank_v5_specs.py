"""Write the HELD runner spec of the bank v5 yield dry run (queue/held/). CPU; re-run after any pinned file changes.

  nice -n 15 .venv/bin/python -B scripts/bank_v5_specs.py

est_min: the larger of two measured rates (explore_runs: 740 padded tok/s + 60 s load per model; E2: 2,608 prompts in
415 s all-in), times 1.25 for the smaller groups and the 5 ladder prefixes, rounded up.
"""
import datetime, hashlib, json, math, os, sys

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import bank_v5_dryrun as V

JID = "bank_v5_dryrun"
PINS = ["src/bank_v5_dryrun.py", "data/bank_v5/dryrun_items.json", "src/explore_runs.py", "src/explore_items.py",
        "data/explore/pool.json", "src/b8p0_lib.py", "src/b8p0_sandbox.py", "src/prompts_b8p0.py",
        "src/task_allocation.py", "src/common.py", "src/gpulock.py"]


def pin(rel):
    with open(os.path.join(ROOT, rel), "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()
    return f'(echo "{h}  {rel}" | shasum -a 256 -c || exit 1)', h


def main():
    est = V.dry()
    d = V.load_items()
    est_min = math.ceil(1.25 * max(est["min_by_tokens"], est["min_by_e2_prompts"]))
    assert est_min <= 30, f"est {est_min} min > 30: lower N_TASKS"
    prompts = sum(est[m]["prompts"] for m in V.L.MODELS)
    py = ".venv/bin/python -B src/bank_v5_dryrun.py"
    out = [f"results/bank_v5_dryrun_{m}.csv" for m in V.L.MODELS] + ["results/analysis_bank_v5_dryrun.json"]
    spec = dict(
        id=JID, priority=55.18, deps=[], log=f"results/{JID}.log", est_min=est_min, gpu=True,
        cmd=" && ".join([pin(p)[0] for p in PINS] + [f"{py} score --model qwen", f"{py} score --model llama",
                                                     f"{py} analyze"]),
        expect=out, outputs=[], metrics_file=out[-1],
        decision_rule="BANK_V5_SPEC.md (EXPLORE, rung 0, no registered bar). Output: registry row and HIGHLIGHTS.md line "
                      "checked against the raw CSVs; chosen rung, yield and filter pass rates size the bank v5 build. No "
                      "CONFIRM claim or gate follows.",
        added=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)",
        notes=[
            "HELD: main moves it to pending/. EXPLORE rung 0: no prereg.",
            f"RUN NOTE: Qwen3-8B b968826d and Llama-3.1-8B 0e9e39f2, MPS bf16 forward, the two answer rows read in fp32. "
            f"EXPLORE_HEP tasks only (train/EXPLORE; no CONFIRM item). {len(V.scored(d['items']))} tasks (first in "
            f"sha256(task_id) order with a subtle bug; halves alternate cal / eval) x versions (correct, recorded, "
            f"{', '.join(V.CLASSES)} where the task has one) x {len(V.LADDER)} ladder rungs x {V.N_WORDINGS} wordings "
            f"(E2's first {V.N_WORDINGS}: 4 broke the cap) x layouts {' + '.join(V.LAYOUTS)} in one batch per (task, rung); "
            f"the rung is calibrated in the {V.CAL_LAYOUT} layout (advisor ruling 2026-12-22).",
            f"ITEM COUNTS: {json.dumps(d['counts'], sort_keys=True)}",
            f"est: {prompts} prompts; {est['min_by_tokens']:.1f} min at 740 padded tok/s + loads, "
            f"{est['min_by_e2_prompts']:.1f} min at E2's prompt rate; x1.25 = {est_min}. The fp32 read-out and the "
            "rate at these group sizes are not measured (UNVERIFIED).",
            "PARTIAL RUN: no checkpoint; a crash loses that model's scores (a finished model's CSV stays, and score "
            "refuses to overwrite it: delete the job's own CSV or drop that command before a re-run).",
            "PAPER_PLAN: B8', EXPLORE (bank v5 sizing)"])
    path = os.path.join(ROOT, "queue", "held", JID + ".json")
    with open(path, "w") as f:
        json.dump(spec, f, indent=1)
        f.write("\n")
    print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in est.items()}, "est_min", est_min)
    for p in PINS:
        print(pin(p)[1][:8], p)
    print(path)


if __name__ == "__main__":
    main()
