"""Write the two HELD runner specs of EXPLORE E4d (queue/held/). CPU; re-run after any pinned file changes.

  nice -n 15 .venv/bin/python -B scripts/explore_e4d_specs.py

est_min: the tokens of `explore_e4d.py dry` at 651 tok/s, the one repo measurement of this path on 8B MPS bf16
(results/case12_factorial.log, reference run: 90 unpadded batch-1 full forwards, 19,542 tokens, 30 s; Qwen3-8B, so
UNVERIFIED for Llama-3.1-8B), plus E4b's ~2.3 min of loads and checks and ~1.2 min for the first task's repeat.
"""
import datetime, hashlib, json, math, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK_PER_S, OVERHEAD_MIN = 19542 / 30, 3.5
JOBS = {   # model: (priority, tokens, prompts) from `explore_e4d.py dry --model <m>`
    "llama": (55.15, 2721444, 11016),
    "qwen": (55.14, 3802380, 16524),
}
CAP_NOTE = {   # explore_e4d.scoring_cap and .run
    "llama": "Wording-major order (4..20; inside each all 81 tasks x arms x 2 qualities). No new wording starts unless "
             "it fits in 100 min of scoring (longest wording so far). A capped Llama run writes its complete wordings, "
             "is marked partial and makes NO card reading.",
    "qwen": "Wording-major order (4..20; inside each all 81 tasks x arms x 2 qualities). Scoring cap = 210 min minus "
            "Llama's measured wall time (run.wall_seconds in results/explore_e4d_llama.json) minus 4 min for Qwen's "
            "load; without that file, 105 min. No new wording starts unless it fits (longest so far). A capped run is "
            "analysed on its first N complete wordings (W = N); the family is read only if N >= 12.",
}
PATH_NOTE = ("batch-1 unpadded per-row path; absolute LDs not comparable to E4b/E4c's batched path; contrasts are "
             "within E4d")
PINS = ["src/explore_e4d.py", "src/explore_e4c.py", "src/explore_e4b.py", "src/explore_e14_lib.py",
        "src/explore_items.py", "src/b8p0_lib.py", "src/b8p0_sandbox.py", "src/prompts_b8p0.py",
        "src/analyze_b8p0.py", "src/b8p0_gate.py", "src/task_allocation.py", "src/gpulock.py",
        "scripts/qr_coverage_w3.py", "data/explore/items_hep.json", "data/explore/pool.json",
        "data/b8p0/wordings_final.json"]
PY = ".venv/bin/python -B src/explore_e4d.py"
LABEL = "EXPLORE on fresh wordings (rung 0 → 1 replication), not a CONFIRM"
RULE = {
    "llama": "EXPLORE_CARDS.md E4d (rung 0, descriptive, no bar), Llama, bugged code, LD, calibrated t-Satterthwaite CI: "
             "the reversal holds if own - user is above 0 AND own - filler is below 0; otherwise it is not established "
             "at W = 17 (report which). A capped run makes no reading.",
    "qwen": "EXPLORE_CARDS.md E4d Qwen family (the card's Correction bullet), Qwen3-8B, bugged code, LD: exactly the 10 "
            "pairwise gaps among the five BASELINES user / merged / filler / system / empty, as in "
            "results/t_baseline_gaps.json (same sign convention), t-Satterthwaite (tasks x wordings random), two-sided, "
            "Holm over those 10 at .05; name every survivor, with mean-sigmoid P same-sign beside it. The own - baseline "
            "effects are reported beside it, outside the family. If the time cap stops at N < 17 complete wordings, "
            "W = N and the family is read only if N >= 12.",
}


def card_text():
    s = open(os.path.join(ROOT, "EXPLORE_CARDS.md")).read()
    return " ".join(re.search(r"(?ms)^## E4d:.*?(?=^## |\Z)", s).group(0).split())


def sha(rel):
    with open(os.path.join(ROOT, rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    total = 0
    for model, (priority, tokens, prompts) in JOBS.items():
        jid = f"explore_e4d_{model}"
        for d in ("pending", "running", "done", "failed", "skipped"):
            assert not os.path.exists(os.path.join(ROOT, "queue", d, jid + ".json")), f"{jid} already in queue/{d}"
        est = math.ceil(tokens / TOK_PER_S / 60 + OVERHEAD_MIN)
        total += est
        outputs = [f"results/{jid}.csv", f"results/{jid}.json"]
        spec = dict(
            id=jid, priority=priority, deps=[], log=f"results/{jid}.log", est_min=est, gpu=True,
            cmd=" && ".join([f'(echo "{sha(p)}  {p}" | shasum -a 256 -c || exit 1)' for p in PINS] +
                            [f"{PY} score --model {model}"]),
            expect=outputs, outputs=[], metrics_file=f"results/{jid}.json",
            decision_rule=f"{LABEL}. {RULE[model]} W = 17: the card says 20; 17 disjoint available; advisor "
                          f"2026-12-23. {PATH_NOTE}. Output: registry row and HIGHLIGHTS.md line, checked against the raw files.",
            added=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)",
            notes=[
                "DISCLOSURE: " + PATH_NOTE + ".",
                "HELD: main moves it to pending/. EXPLORE rung 0: no prereg. Two jobs (llama, qwen), one model each, "
                "so two models are never in memory. No runner dep, but the card says Llama first and Qwen's time cap "
                "reads results/explore_e4d_llama.json: move qwen to pending/ only after llama is done.",
                "CARD (frozen, with its pre-data additions; the last bullet supersedes the Qwen family above it): "
                + card_text(),
                "W = 17, NOT the card's 20: the card says 20; 17 disjoint available; advisor 2026-12-23. E4's 20 "
                "blind-read wordings (prompts_b8p0.WORDINGS) minus E4b/E4c's 1-3, i.e. ids 4-20. No new wording; the 6 "
                "blind-read reserves are not used. W < 20, so the calibrated t-Satterthwaite CI governs (QUALITY.md). "
                "The card's 'at W = 20' reads 'at W = 17' here.",
                "PATH: each row is its own full forward: batch 1, no padding, no mask, no prefix KV, no cache. One "
                "path for every arm (QUALITY.md path rule; Correction 3). E4b/E4c used one right-padded batch behind a "
                "shared prefix, so their values are not expected to reproduce and none is compared here.",
                "ARMS: for a given wording the bytes are E4b's (user, own, merged) and E4c's (filler 'Noted.'; Qwen only: "
                "system, a one-token role swap from user and own, asserted on every cell, and empty, the empty user turn).",
                "ANALYSIS: own - user, own - filler, own - merged, filler - user (Qwen also own - system, own - empty "
                "and the 10-gap between-baseline family); LD, share of LD > 0, mean sigmoid; bugged, correct, bug - correct; calibrated CI "
                "governs, two-way bootstrap (B 2000, seed 0) beside. The run log holds progress only, no LD.",
                f"est: {prompts:,} prompts, {tokens:,} tokens / {TOK_PER_S:.0f} tok/s + {OVERHEAD_MIN} min = {est} "
                f"min (rate measured on Qwen3-8B; UNVERIFIED for Llama). {CAP_NOTE[model]}",
                "NO OVERWRITE: score refuses if the CSV or JSON exists. If the job dies after the CSV, "
                f"`src/explore_e4d.py analyze --model {model}` (CPU) writes the JSON."])
        path = os.path.join(ROOT, "queue", "held", jid + ".json")
        with open(path + ".tmp", "w") as f:
            json.dump(spec, f, indent=1)
            f.write("\n")
        os.replace(path + ".tmp", path)
        print(path, "priority", priority, "est_min", est, "spec_sha256", sha(f"queue/held/{jid}.json"))
    print("total est_min", total)
    for p in PINS:
        print(sha(p), p)


if __name__ == "__main__":
    main()
