"""Write the two HELD runner specs of the case-12 factorial (queue/held/). CPU; re-run after any pinned file changes.

  nice -n 15 .venv/bin/python -B scripts/case12_factorial_specs.py

Card Amendment 1 (2026-12-22 18:52): job A = case12_factorial (padding unpadded / right, 16 cells, then the fp32 guard);
job B = case12_factorial_left (padding left, 8 cells; deps A; re-runs the reference and stops unless it equals A's bit
for bit; writes the merged summary, on A alone if B stops: Amendment 2). Each fits one idle slot.
est_min: tokens from case12_factorial.dry() (tokenizer only). bf16 rate = E4b's Qwen main pass. fp32 is skipped by the
memory guard on the 36 GiB Mac, so A's est_min counts bf16 + one load + 1 min for the guard; B's counts bf16 + one load.
"""
import datetime, hashlib, json, os, sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)
import case12_factorial as C

JID, JID_LEFT, PRIORITY = "case12_factorial", "case12_factorial_left", 55.0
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


def pin_cmd(files, steps):
    return " && ".join([f'(echo "{sha(p)}  {p}" | shasum -a 256 -c || exit 1)' for p in files] +
                       [f"nice -n 15 {PY} {x}" for x in steps])


def build():
    """-> ((spec A, spec B), pinned files, dry())."""
    d = C.dry()                                   # imports every module the prompt build needs
    files = pins()
    out = C.paths(os.path.relpath(C.OUT, ROOT))
    added = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    a, b = d["a"], d["b"]
    rate = f"{C.BF16_TOK_S:.0f} tok/s (E4b)"
    common = ("Qwen3-8B b968826d, MPS bf16. 90 prompts (30 seed-0 E4b tasks x own / user / merged, bugged, wording 1). "
              "No metrics_file on purpose: the summaries are private and the runner's metrics are committed.")
    mem = ("Memory (QR G3 estimate, math-SDPA worst case, B = 20 on the longest prompt): about 18.4 GB (A) and 18.8 GB "
           f"(B, {d['max_left_seq']}-token left-padded sequences) with weights, vs about "
           f"{C.MAC_RECOMMENDED_MAX / 1e9:.2f} GB recommended_max_memory.")
    spec_a = dict(
        id=JID, priority=PRIORITY, deps=[], log=f"results/{JID}.log", est_min=a["est_min"], gpu=True,
        cmd=pin_cmd(files, ["score", "anchor"]),
        expect=[out["summary"], out["csv"]], outputs=[],          # not the fp32 CSV: the memory guard skips it on this Mac
        decision_rule="Descriptive, rung 0, no bar (card EXPLORE_case12_factorial + Amendments 1-5, private). Job A of 2: "
                      "padding {unpadded, right}. Stop rule: run-to-run floor > 0 -> no cell is run, the job exits 3 "
                      "(failed/): report it. fp32 anchor out of scope (A1 (a)); its memory guard stays: fp32 runs only "
                      "if torch.mps.recommended_max_memory() >= 1.15 x fp32 weights, else skipped (exit 0, recorded in "
                      "the summary).",
        added=added, added_by="sonnet (spec); QR (A1 split)",
        notes=[
            "HELD: main moves it to pending/. Idle-slot Mac diagnostic. Job B (case12_factorial_left) depends on it.",
            common,
            f"MEMORY GUARD (QR G3 2026-12-22, after the 2026-12-20 swap stall): fp32 weights are "
            f"{C.fp32_weight_bytes() / 1e9:.2f} GB; the anchor step loads nothing unless recommended_max_memory >= "
            f"{C.FP32_HEADROOM} x that. On this Mac it prints 'fp32 anchors skipped: memory', records the skip in the "
            "summary and exits 0.",
            mem,
            f"est: {a['cells']} cells + reference x 2 = {a['tokens']:,} tokens / {rate} = {a['bf16_min']:.1f} min; "
            f"{d['load_min']} min load; 1 min guard = {a['est_min']} min. Cap {C.CAP_S // 60} min.",
        ])
    spec_b = dict(
        id=JID_LEFT, priority=PRIORITY, deps=[JID], log=f"results/{JID_LEFT}.log", est_min=b["est_min"], gpu=True,
        cmd=pin_cmd(files, ["left"]),
        expect=[out["left_csv"], out["left_summary"], out["merged"]], outputs=[],
        decision_rule="Descriptive, rung 0, no bar (card EXPLORE_case12_factorial + Amendments 1-5, private). Job B of 2: "
                      "padding {left}, after job A. Stop rule: its own reference floor > 0, or either reference run "
                      "not bit-equal to job A's -> no cell is run; a non-finite LD -> stop. On a stop the job exits 3 "
                      "(failed/) and the merged summary reads A alone and records the stop as an MPS reproducibility "
                      "finding (A2). The time cap is a stop too: no merged file, A's reading, partial rows descriptive (A3 (b)). "
                      "Else the merged summary has all 24 cells. prediction.paired decides (A1 (b), A2-A5): factor "
                      "effect = largest pairwise paired contrast change, per contrast. Clause (i) ordering: holds for both "
                      "contrasts, partial for one. Clause (ii): batch sizes 8, 13, 20 equal within the floor for both "
                      "contrasts. Overall: null (checked first) if no factor's effect exceeds the floor in either "
                      "contrast; else holds only if both clauses do, partial if one does or (i) is partial. Left pairs = left padding + attention mask, no padding-only claim.",
        added=added, added_by="QR (A1 (c) left padding)",
        notes=[
            "HELD: main moves it to pending/ (with or after A; deps hold it until A is done). Idle-slot Mac diagnostic.",
            common,
            f"{C.JOB_B_LABEL[0].upper()}{C.JOB_B_LABEL[1:]}: {C.JOB_B_NOTE}.",
            "Left padding as layout_check_8b's padded path (common.encode): pads at the start of the sequence, "
            "before the shared prefix, mask 0, positions clamp(cumsum(mask) - 1, 0); the prefix KV holds pads + "
            f"prefix. left_pad up to {d['max_left_pad']} tokens (task's longest prompt rounded up to a multiple of 64, "
            ">= 1 pad).",
            mem,
            f"est: {b['cells']} cells + reference x 2 = {b['tokens']:,} tokens / {rate} = {b['bf16_min']:.1f} min; "
            f"{d['load_min']} min load = {b['est_min']} min. Cap {C.CAP_S_LEFT // 60} min.",
        ])
    return (spec_a, spec_b), files, d


def main():
    specs, files, d = build()
    for spec in specs:
        path = os.path.join(ROOT, "queue", "held", spec["id"] + ".json")
        with open(path + ".tmp", "w") as f:
            json.dump(spec, f, indent=1)
            f.write("\n")
        os.replace(path + ".tmp", path)
        print(path, "priority", spec["priority"], "est_min", spec["est_min"], "deps", spec["deps"])
    print(json.dumps(d))
    for p in files:
        print(sha(p), p)

if __name__ == "__main__":
    main()
