"""Write the HELD runner spec of EXPLORE E4e (queue/held/explore_e4e_llama.json). CPU; re-run after any pinned file
changes.

  nice -n 15 .venv/bin/python -B scripts/explore_e4e_specs.py

est_min: E4d's Llama job (results/explore_e4d_llama.json) on the same per-row path: 4,044.4 s scoring for 11,016
prompts (0.367 s/prompt), 62.7 s of load and checks (wall - scoring), plus the repeat of the first unit, plus
0.020 s/prompt for the readout-validity add-on (one full-head matrix-vector product and a softmax). UNVERIFIED on MPS:
the allowance is about twice a CPU timing of that product on a random matrix (0.010 s).
"""
import datetime, hashlib, json, math, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS, TOKENS = 13770, 3465521                  # `explore_e4e.py dry`: 81 tasks x 10 arms x 17 wordings
JID, PRIORITY = "explore_e4e_llama", 55.12
READOUT_S = 0.020                                   # per prompt, UNVERIFIED on MPS
PINS = ["src/explore_e4e.py", "scripts/tci_3way.py", "scripts/tci_fixed.py", "results/e4e_filler_read/score.json",
        "src/explore_e4d.py", "src/explore_e4c.py", "src/explore_e4b.py", "src/explore_e14_lib.py",
        "src/explore_items.py", "src/b8p0_lib.py", "src/b8p0_sandbox.py", "src/prompts_b8p0.py",
        "src/analyze_b8p0.py", "src/b8p0_gate.py", "src/task_allocation.py", "src/gpulock.py",
        "scripts/qr_coverage_w3.py", "data/explore/items_hep.json", "data/explore/pool.json",
        "data/b8p0/wordings_final.json"]


def card_text():
    s = open(os.path.join(ROOT, "EXPLORE_CARDS.md")).read()
    return " ".join(re.search(r"(?ms)^## E4e:.*?(?=^## |\Z)", s).group(0).split())


def sha(rel):
    with open(os.path.join(ROOT, rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def est_min():
    run = json.load(open(os.path.join(ROOT, "results", "explore_e4d_llama.json")))["run"]
    per_prompt = run["seconds"] / (run["n_tasks"] * run["rows_per_task"])          # rows_per_task includes the 17
    load = run["wall_seconds"] - run["seconds"]
    return math.ceil((PROMPTS * (per_prompt + READOUT_S) + load + 10 * (per_prompt + READOUT_S)) / 60), per_prompt


def main():
    for d in ("pending", "running", "done", "failed", "skipped"):
        assert not os.path.exists(os.path.join(ROOT, "queue", d, JID + ".json")), f"{JID} already in queue/{d}"
    est, per_prompt = est_min()
    assert abs(per_prompt - 0.367) < 0.001 and 89 <= est <= 92, (per_prompt, est)
    outputs = [f"results/{JID}.csv", f"results/{JID}.json"]
    spec = dict(
        id=JID, priority=PRIORITY, deps=[], log=f"results/{JID}.log", est_min=est, gpu=True,
        cmd=" && ".join([f'(echo "{sha(p)}  {p}" | shasum -a 256 -c || exit 1)' for p in PINS] +
                        [".venv/bin/python -B src/explore_e4e.py score"]),
        expect=outputs, outputs=[], metrics_file=f"results/{JID}.json",
        decision_rule="EXPLORE (rung 0), not a CONFIRM. EXPLORE_CARDS.md E4e, Llama, bugged code, LD: own - filler < 0 "
                      "holds if its two-sided Satterthwaite CI with tasks x wordings x filler strings random "
                      "(scripts/tci_3way.py) is below 0; otherwise not established (name the class: covers_0 or "
                      "above_0). Per-filler estimates are descriptive; own - user (two-way, tci_fixed) beside. A time "
                      "cap stop is analysed as W = N complete wordings; no reading if N < 12. Correct code: not run. "
                      "Output: registry row and HIGHLIGHTS.md line, checked against the raw files.",
        added=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)",
        notes=[
            "HELD: main moves it to pending/ after G3. One job, one model.",
            "CARD (frozen, with its pre-data rulings bullet): " + card_text(),
            "ARMS: user, own (E4d's rows) and filler_1..filler_8 = the strings of results/e4e_filler_read/score.json "
            "'used' (status ok), in that order, as the assistant turn's content in E4c/E4d's filler rendering. Every "
            "build asserts that the same function with 'Noted.' is byte-equal to E4d's filler arm.",
            "PATH: explore_e4d's own run/score loop: each row its own batch-1, unpadded, no-cache forward; "
            "wording-major (ids 4..20); contrasts are within this run. Cap 150 min of job time from score() entry "
            "(load included), checked between wordings only.",
            f"est: {PROMPTS:,} prompts x {per_prompt:.3f} s/prompt (E4d Llama, measured) + {READOUT_S:.3f} s/prompt readout add-on "
            f"(UNVERIFIED on MPS) + load = {est} min; {TOKENS:,} tokens.",
            "READOUT-VALIDITY (advisor addition; REPORTED only, not part of the reading): per prompt, softmax mass on "
            "Llama's answer first tokens 2599 / 793 (CSV mass_answer) and the top-5 other first tokens (CSV "
            "top5_json), from the full lm_head in fp32 applied to the same forward's final-normed last state; the "
            "JSON carries the mass distribution (readout_validity). LD comes from explore_e4d.score_rows, unedited; "
            "bit-equality with the two-row read of the kept state is asserted on every prompt.",
            "NO OVERWRITE: score refuses if the CSV or JSON exists. If the job dies after the CSV, "
            "`src/explore_e4e.py analyze` (CPU) writes the JSON. The run log holds progress only, no LD."])
    path = os.path.join(ROOT, "queue", "held", JID + ".json")
    with open(path + ".tmp", "w") as f:
        json.dump(spec, f, indent=1)
        f.write("\n")
    os.replace(path + ".tmp", path)
    print(path, "priority", PRIORITY, "est_min", est, "spec_sha256", sha(f"queue/held/{JID}.json"))
    for p in PINS:
        print(sha(p), p)


if __name__ == "__main__":
    main()
