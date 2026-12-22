"""Write the HELD runner spec of the case-12 factorial (queue/held/). CPU; re-run after any pinned file changes.

  nice -n 15 .venv/bin/python -B scripts/case12_factorial_specs.py

est_min: tokens from case12_factorial.dry() (tokenizer only). bf16 rate = E4b's Qwen main pass. fp32 is skipped by the
memory guard on the 36 GiB Mac, so est_min counts bf16 + one load + 1 min for the guard (fp32 rate, if it ever runs,
assumed half of bf16 and not measured).
"""
import datetime, hashlib, json, os, sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)
import case12_factorial as C

JID, PRIORITY = "case12_factorial", 55.0
# read at run time, not imported: the task items, the E4b CSV; gpulock and task_allocation are imported lazily
EXTRA = ["src/gpulock.py", "src/task_allocation.py", "data/explore/items_hep.json", "data/explore/pool.json",
         "results/explore_e4b_qwen.csv"]
PY = ".venv/bin/python -B src/case12_factorial.py"


def pins():
    """Every local src module the job imports, plus EXTRA."""
    mods = {os.path.relpath(f, ROOT) for f in (getattr(m, "__file__", None) for m in list(sys.modules.values()))
            if f and os.path.abspath(f).startswith(SRC + os.sep)}
    return sorted(mods | set(EXTRA))


def sha(rel):
    with open(os.path.join(ROOT, rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def build():
    d = C.dry()                                   # imports every module the prompt build needs
    files = pins()
    out = C.paths(os.path.relpath(C.OUT, ROOT))
    return dict(
        id=JID, priority=PRIORITY, deps=[], log=f"results/{JID}.log", est_min=d["est_min"], gpu=True,
        cmd=" && ".join([f'(echo "{sha(p)}  {p}" | shasum -a 256 -c || exit 1)' for p in files] +
                        [f"nice -n 15 {PY} score", f"nice -n 15 {PY} anchor"]),
        expect=[out["summary"], out["csv"]], outputs=[],          # not the fp32 CSV: the memory guard skips it on this Mac
        decision_rule="Descriptive, rung 0, no bar (card EXPLORE_case12_factorial, private). Stop rule: run-to-run floor "
                      "> 0 -> no cell is run, the job exits 3 (failed/): report it. fp32 anchors run only if "
                      "torch.mps.recommended_max_memory() >= 1.15 x fp32 weights, else skipped (exit 0, recorded in the "
                      "summary).",
        added=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)",
        notes=[
            "HELD: main moves it to pending/. Idle-slot Mac diagnostic.",
            "Qwen3-8B b968826d, MPS; bf16, then a guarded fp32 anchor process (skips on this Mac). 90 prompts. No "
            "metrics_file on purpose: the summary is private and the runner's metrics are committed.",
            "MEMORY GUARD (QR G3 2026-12-22, after the 2026-12-20 swap stall): fp32 weights are "
            f"{C.fp32_weight_bytes() / 1e9:.2f} GB; the anchor step loads nothing unless "
            f"torch.mps.recommended_max_memory() >= {C.FP32_HEADROOM} x that. On this Mac (about "
            f"{C.MAC_RECOMMENDED_MAX / 1e9:.2f} GB) it prints 'fp32 anchors skipped: memory', records the skip in the "
            "summary and exits 0: the card's fp32 precision anchor is NOT run here. bf16 peak at B = 20 on the longest "
            "prompt (QR estimate, math-SDPA worst case): about 18.4 GB with weights.",
            f"est: bf16 {d['bf16_tokens']:,} tokens / {C.BF16_TOK_S:.0f} tok/s (E4b) = {d['bf16_min']:.1f} min; "
            f"{d['load_min']} min load; 1 min guard = {d['est_min']} min (fp32 skipped; if it ran: "
            f"{d['fp32_tokens']:,} tokens / {C.FP32_TOK_S:.0f} tok/s (assumed) = {d['fp32_min_if_run']:.1f} min + a "
            f"load). Cap {C.CAP_S // 60} min over both phases.",
        ]), files, d


def main():
    spec, files, d = build()
    path = os.path.join(ROOT, "queue", "held", JID + ".json")
    with open(path + ".tmp", "w") as f:
        json.dump(spec, f, indent=1)
        f.write("\n")
    os.replace(path + ".tmp", path)
    print(path, "priority", PRIORITY, "est_min", spec["est_min"])
    print(json.dumps(d))
    for p in files:
        print(sha(p), p)


if __name__ == "__main__":
    main()
