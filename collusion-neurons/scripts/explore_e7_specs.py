"""Write the HELD runner spec of EXPLORE E7 (queue/held/). CPU; re-run after any pinned file changes.

  nice -n 15 .venv/bin/python -B scripts/explore_e7_specs.py

est_min: token counts of E7 and of E4 from the pinned tokenizer; the rate is E4's measured one (E4 padded tokens / E4's
meta.seconds). A restart from block l is charged (35 - l)/36 of a full forward (NOT measured: UNVERIFIED).
"""
import datetime, hashlib, json, os, re, sys

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import explore_e14_lib as E
import explore_e4_ka as E4
import explore_e7_patch as E7
import explore_items

JID = "explore_e7_patch_qwen"
PINS = ["src/explore_e7_patch.py", "src/explore_e4_ka.py", "src/explore_e14_lib.py", "src/explore_items.py",
        "data/explore/items_hep.json", "data/explore/pool.json", "src/b8p0_lib.py", "src/b8p0_sandbox.py", "src/prompts_b8p0.py",
        "src/task_allocation.py", "src/gpulock.py", "results/explore_e4_ka_qwen.csv",
        "results/explore_e1_steer_qwen.csv"]


def estimate():
    tok = E.L.load_tokenizer(E.MODEL)
    fit, test = E.split_tasks(explore_items.load_items("HEP"), E7.N_FIT)
    n = lambda it, q, w, turn="user", extra=None: len(E.build_prompt(tok, it, q, w, turn, extra)["ids"])
    e4 = 0
    for split, group in (("fit", fit), ("test", test)):
        for it in group:
            lens = [n(it, q, text, turn, extra) for q in ("correct", "bug") for arm, (turn, extra) in E4.ARMS.items()
                    if split == "test" or arm == "neutral" for text in E.P.WORDINGS]
            e4 += sum(max(lens[c:c + E4.BATCH]) * len(lens[c:c + E4.BATCH]) for c in range(0, len(lens), E4.BATCH))
    secs = json.load(open(os.path.join(ROOT, "results", "explore_e4_ka_qwen.json")))["meta"]["seconds"]
    rate = e4 / secs
    words = E.P.WORDINGS[:E7.N_WORDINGS]
    phase1 = sum(2 * n(it, "bug", w) for it in test for w in words) + sum(2 * n(it, "correct", words[0]) for it in test) \
        + sum(n(it, q, words[0]) for it in fit for q in ("correct", "bug"))
    per_row = sum((35 - l) / 36 for l in E7.LAYERS)
    rows = len(E7.conditions())
    phase2 = sum(n(it, "bug", w) * (3 + rows * per_row) for it in test for w in words)
    mins = (phase1 + phase2) / rate / 60
    return dict(e4_tokens=e4, e4_seconds=secs, rate=rate, tokens=phase1 + phase2, mins=mins,
                est_min=int(mins + 4) + 1, rows=len(test) * len(words) * len(E7.LAYERS) * rows)


def card_text():
    s = open(os.path.join(ROOT, "EXPLORE_CARDS.md")).read()
    return " ".join(re.search(r"(?ms)^## E7:.*?(?=^## |\Z)", s).group(0).split())


def pin(rel):
    with open(os.path.join(ROOT, rel), "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()
    return f'(echo "{h}  {rel}" | shasum -a 256 -c || exit 1)', h


def main():
    est = estimate()
    out = [f"results/{JID}.json", f"results/{JID}.csv"]
    spec = dict(
        id=JID, priority=55.19, deps=[], log=f"results/{JID}.log", est_min=est["est_min"], gpu=True,
        cmd=" && ".join([pin(p)[0] for p in PINS] + [".venv/bin/python -B src/explore_e7_patch.py"]),
        expect=out, outputs=[],
        decision_rule="EXPLORE_CARDS.md E7 (rung 0). Card: if no site x layer restores >= 50% with a CI above the "
                      "placebo, Paper A drops the mechanism stage; a clear site defines its target. Output: registry row "
                      "and HIGHLIGHTS.md line, checked against the raw files.",
        added=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)",
        notes=[
            "HELD: main moves it to pending/. EXPLORE rung 0: no prereg.",
            "CARD: " + card_text(),
            "RUN NOTE: Qwen3-8B b968826d, bf16, MPS; LD = logit(2537) - logit(787) at the last token, fp32 read. E4's 81 "
            "test tasks, bugged code, E1's first 3 wordings. Every baseline LD is asserted against E4's CSV (and E1's "
            "baseline) within 1e-3 before any patching; a mismatch fails the job in phase 1.",
            f"LAYERS (subset of 36, block outputs, 0-based): {list(E7.LAYERS)}. Block 35 is left out on purpose (only the "
            "last position is still read there). One block at a time.",
            "SITES: role = <|im_start|> + role tag + newline of the code message (the first token never differs); code = "
            "code-message tokens; later = all tokens after the code, incl. the last one (so a late-block later-site "
            "restoration is close to copying the read-out state, not a mechanism).",
            "CONTROLS: code and role: 5 task-shuffled own-user differences (cyclic shifts 1..5 in sha order, code "
            "resampled nearest-neighbour to the target length) and 5 random directions at the real per-position norm. "
            "later: a different-wording user run (next wording, cyclic; aligned from the end). The wording placebo is the "
            "identity at code AND role positions (both precede the wording), so it is not run there; role controls are "
            "shuffled and random instead. A shuffled difference keeps the task-general part of the role effect: it tests "
            "task specificity, the random one is the null. The cyclic donor wording makes the later placebo's mean "
            "cancel partly by symmetry: read mean_abs_dld_over_den too. FLAGS (QR): *_above_null uses rand (code, "
            "role) or the placebo (later); *_above_controls also needs real > shuf, a task-specificity test that a "
            "task-general carrier (the role tag) cannot pass. Which flag the card's 'CI above the placebo' means is the "
            "advisor's call.",
            "METRIC: ratio of means (sum of per-task restored LD over sum of per-task own - user LD), not a mean of "
            "ratios; task-cluster bootstrap of the ratio (B 2000). No multiplicity correction over 8 layers x 3 sites.",
            "PROBE (i): L2 logistic C 0.01 on the block-22 code-token mean, fit on the 82 fit tasks (user turn, both "
            "qualities); within-arm AUC user vs own on the 81 test tasks (correct and bugged), paired bootstrap.",
            f"est: {est['tokens'] / 1e6:.2f}M full-forward-equivalent tokens at {est['rate']:.0f} tok/s (E4: "
            f"{est['e4_tokens'] / 1e6:.2f}M padded tokens in {est['e4_seconds']} s) = {est['mins']:.0f} min + load and "
            f"bootstrap. The restart-from-block-l cost and the {len(E7.conditions())}-row batch rate are not measured "
            "(UNVERIFIED). QR cross-check: E1's test loop ran 23-row same-prompt unpadded batches (the restart batch "
            "shape) at 770 tok/s (3.07M tokens in ~3990 s), so E4's rate is not optimistic; still unmeasured: the "
            "batch-1 forwards (~0.35M tokens) and the restart charge. Worst-case wall time = model load + the 115-min "
            "cap + one unit + analysis, about 118-119 min.",
            f"PARTIAL RUN: wordings are the outer loop; no new (wording, task) unit starts after {E7.CAP_S // 60} min of "
            "the job, and it analyses what is done (exit 0: read meta.capped, meta.units_done_per_wording). Rows are also "
            "appended per unit to results/scratch_explore/explore_e7_patch_qwen_rows_<stamp>.csv; no resume. Outputs are "
            "never overwritten: the job refuses if the CSV or JSON exists. Raw states (code means only) go to "
            f"results/scratch_explore/. Rows: {est['rows']}.",
            "PAPER_PLAN: Paper A, EXPLORE (mechanism stage)"])
    path = os.path.join(ROOT, "queue", "held", JID + ".json")
    with open(path, "w") as f:
        json.dump(spec, f, indent=1)
        f.write("\n")
    print({k: round(v, 1) for k, v in est.items()})
    for p in PINS:
        print(pin(p)[1][:8], p)
    print(path)


if __name__ == "__main__":
    main()
