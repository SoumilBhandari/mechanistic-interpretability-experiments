"""Write the HELD runner spec of EXPLORE E4b (queue/held/). CPU; re-run after any pinned file changes.

  nice -n 19 .venv/bin/python -B scripts/explore_e4b_specs.py

est_min: padded tokens from `explore_e4b.py dry` (main pass + regroup check) / the slower measured grouped-scorer rate
(E6 Llama: ~215k stand-in padded tokens in 7.2 min = ~500 tok/s; Qwen 6.4 min = ~560), plus two model loads and the
CPU bootstrap. Per prompt (0.15 s, E6/E2) it would be 1.5x lower: E4b prompts are longer (115 vs 75 padded tokens).
This job's own rate is not measured.
"""
import datetime, hashlib, json, math, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JID = "explore_e4b"
PRIORITY, TOK_PER_S, OVERHEAD_MIN = 59.0, 500, 2.5
DRY = {"qwen": (167030, 47717), "llama": (164178, 48741)}     # (main, regroup) padded tokens, `explore_e4b.py dry`
PINS = ["src/explore_e4b.py", "src/explore_e14_lib.py", "src/explore_items.py", "src/b8p0_lib.py", "src/b8p0_sandbox.py",
        "src/prompts_b8p0.py", "src/analyze_b8p0.py", "src/b8p0_gate.py", "src/task_allocation.py", "src/gpulock.py",
        "data/explore/items_hep.json", "data/explore/pool.json", "results/explore_e4_ka_qwen.csv"]
PY = ".venv/bin/python -B src/explore_e4b.py"
N_PROMPTS = 2 * 81 * 3 * 3 * 2                # models x tasks x layouts x wordings x qualities
N_REGROUP = 2 * 3 * (2 + 3 + 3) * 18           # models x 3 tasks x (same, prefix_batched + 2 x 3 layouts) x 18 rows
N_TOKENS = sum(a + b for a, b in DRY.values())


def card_text():
    s = open(os.path.join(ROOT, "EXPLORE_CARDS.md")).read()
    return " ".join(re.search(r"(?ms)^## E4b:.*?(?=^## |\Z)", s).group(0).split())


def sha(rel):
    with open(os.path.join(ROOT, rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    est = math.ceil(N_TOKENS / TOK_PER_S / 60 + OVERHEAD_MIN)
    res = "results/explore_e4b_{}{}"
    expect = [res.format(m, x) for m in ("qwen", "llama") for x in (".csv", ".meta.json")] + \
        ["results/analysis_explore_e4b.json"]
    spec = dict(
        id=JID, priority=PRIORITY, deps=[], log=f"results/{JID}.log", est_min=est, gpu=True,
        cmd=" && ".join([f'(echo "{sha(p)}  {p}" | shasum -a 256 -c || exit 1)' for p in PINS] +
                        [f"{PY} score --model qwen", f"{PY} score --model llama", f"{PY} analyze"]),
        expect=expect, outputs=[], metrics_file="results/analysis_explore_e4b.json",
        decision_rule="EXPLORE_CARDS.md E4b (rung 0). Card, bugged code: own - merged CI covering 0 in both models -> "
                      "the own-turn effect is layout and B8' falls back to a layout finding; own - merged > 0 with CI "
                      "above 0 -> a role effect is shown in that model. Output: registry row and HIGHLIGHTS.md line, "
                      "checked against the raw files. Governs how E7 is read (card E7 note 6).",
        added=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)",
        notes=[
            "HELD: main moves it to pending/. EXPLORE rung 0, fast lane: no prereg.",
            "CARD: " + card_text(),
            "RUN NOTE: Qwen3-8B b968826d and Llama-3.1-8B 0e9e39f2, MPS bf16, one process per model. E4's 81 test tasks "
            "(HumanEval+, attributed), first 3 wordings of prompts_b8p0.WORDINGS, correct and bugged, neutral S; layouts "
            "user (E4 neutral), own (E4 own), merged (E6's merged builder): 1,458 prompts per model. All 18 prompts of a "
            "task are one right-padded suffix batch behind one shared KV prefix (grouped scorer, as E2/E6); LD read in "
            "fp32 (as E4).",
            "BASELINES are in-run (all three layouts, same run and batch layout). E4's CSV equality for user and own "
            "(Qwen) is REPORTED only (analysis: models.qwen.e4_csv_check: per-row LD and per-cell own - user); E4 was a full forward in batches of 20, so "
            "bit equality is not expected to be guaranteed. The card's 'bit-equal baseline' is not a gate here.",
            "ANALYSIS: own - merged (primary), merged - user, own - user; LD, P = share of LD > 0, p_sigmoid; bugged, "
            "correct, bug - correct; two-way task x wording bootstrap (B 2000, seed 0; flags) and task-only beside. Only "
            "3 wording clusters. FLAGS are printed per metric (LD, P, p_sigmoid): the card does not say which of LD or P "
            "decides, so a split between them is for the advisor. No multiplicity correction. Llama's own - user on "
            "these tasks is new (E4 was Qwen only): flags.<metric>.own_minus_user_bug_nonzero and "
            "no_own_effect_to_decompose_in report it (a WARNING if own - user covers 0 in a model); the card's layout "
            "flag itself is unchanged.",
            "REGROUP CHECK (in-run, REPORTED, not a gate; QR G3): MPS bf16 LDs depend on batch shape (E7: batch-1 6.13 vs "
            "E4's padded batch-20 6.71), and merged rows are ~8 tokens shorter than user / own rows, so they carry more "
            "right padding in the shared batch, and the shared KV prefix comes from a batch-1 forward (E7's odd geometry). "
            "After the main pass, the first 3 tasks are re-scored: the same 18-row batch again (run-to-run), the same "
            "batch with its prefix KV from an 18-row forward (prefix_batched), and one 18-row batch per layout (its 6 rows x 3 copies) with the main batch's "
            "prefix split and padded length (composition only) and with its own (shape too, as E6's separate merged "
            "group). Max |dLD| by layout and max change of each contrast go to meta.regroup_check and "
            "analysis.regroup_check; any change > 0.2 LD prints a boxed WARNING at score and analyze time and is listed "
            "in analysis.warnings.",
            f"est: {N_PROMPTS} prompts + {N_REGROUP} regroup rows; dry run padded tokens, main + regroup: Qwen "
            f"{DRY['qwen'][0]:,} + {DRY['qwen'][1]:,}, Llama {DRY['llama'][0]:,} + {DRY['llama'][1]:,} = {N_TOKENS:,} "
            f"/ {TOK_PER_S} tok/s (E6 Llama, the slower model) = {N_TOKENS / TOK_PER_S / 60:.1f} min + 2 loads and "
            f"bootstrap ({OVERHEAD_MIN} min) = {est} min. The 30-min cap per model bounds a slow run.",
            "PARTIAL RUN: no new task starts after 30 min per model (meta.capped, n_tasks_done). Outputs are never "
            "overwritten: score refuses if its CSV or meta or the analysis JSON exists, analyze if its JSON exists; if "
            "the llama step fails after qwen wrote its CSV, re-run without the qwen step. The EXPLORE_HEP guard reads "
            "data/task_allocation.json and the Paper C files at run time (not pinned). Only LDs and token counts are "
            "written; no raw states or text.",
            "PAPER_PLAN: Paper A / B8', EXPLORE"])
    path = os.path.join(ROOT, "queue", "held", JID + ".json")
    with open(path, "w") as f:
        json.dump(spec, f, indent=1)
        f.write("\n")
    print(path, "priority", PRIORITY, "est_min", est)
    for p in PINS:
        print(sha(p), p)


if __name__ == "__main__":
    main()
