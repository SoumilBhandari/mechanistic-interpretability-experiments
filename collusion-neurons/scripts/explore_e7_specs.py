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
    b = E7.PATCH_BATCH
    rows = len(E7.conditions())
    patch_rows = -(-(rows + 2) // b) * b                     # + the two in-run baselines, whole batches
    # every full forward is b rows
    phase1 = b * (sum(n(it, q, words[0]) for it in test for q in ("correct", "bug"))
                  + sum(n(it, q, words[0]) for it in fit for q in ("correct", "bug")))
    per_row = sum((35 - l) / 36 for l in E7.LAYERS)
    per_task = [sum(n(it, "bug", w) * (b + patch_rows * per_row) for w in words) for it in test]
    phase2 = sum(per_task) + sum(n(test[0], "bug", w) * b * per_row for w in words)   # + task 0's all-sites check
    copies = sum(set(E7.LAYOUT_BATCHES) | {b})                                         # QR: layout check, E4 layout
    layout = sum(max(L) * len(L) + L[0] * copies for it in test[:E7.LAYOUT_TASKS] for q in ("correct", "bug")
                 for L in [[n(it, q, t) for t in E.P.WORDINGS]])
    mins = (phase1 + phase2 + layout) / rate / 60
    return dict(e4_tokens=e4, e4_seconds=secs, rate=rate, tokens=phase1 + phase2 + layout, mins=mins,
                layout_min=layout / rate / 60, max_task_min=max(per_task) / rate / 60,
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
                      "placebo, the B8' line drops the mechanism stage; a clear site defines its target. Output: registry row "
                      "and HIGHLIGHTS.md line, checked against the raw files.",
        added=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)",
        notes=[
            "HELD: main moves it to pending/. EXPLORE rung 0: no prereg.",
            "CARD: " + card_text(),
            "RUN NOTE: Qwen3-8B b968826d, bf16, MPS; LD = logit(2537) - logit(787) at the last token, fp32 read. E4's 81 "
            "test tasks, bugged code, E1's first 3 wordings.",
            "RERUN (advisor ruling after the first run stopped in phase 1: batch-1 LD 6.1318 vs E4's 6.7114 at "
            "HumanEval/142 correct neutral w1; the cause, batch-layout dependence of MPS bf16, is a hypothesis until the "
            f"layout check reads): every forward is exactly {E7.PATCH_BATCH} unpadded rows; user and own baselines are "
            "unpatched rows restarted beside the patched rows; HARD gates: restarted user LD = full forward LD in the "
            "same layout (1e-3), all-sites patch = own LD (0.05). E4 / E1 agreement is REPORTED (meta.agreement_with_csv: "
            "n, max, mean, count over 1e-3), not required. At job start, meta.layout_check (also printed and saved to "
            f"scratch) reads {E7.LAYOUT_TASKS} tasks x 2 qualities at 1, 2, {E7.PATCH_BATCH}, 23 copies and in E4's "
            "20-row padded layout. The probe's verdict comparison still uses E4's CSV LDs (another run).",
            f"LAYERS (subset of 36, block outputs, 0-based): {list(E7.LAYERS)}, one at a time. Cut from 4,10,16,19,22,25,28,32 "
            "to pay for the fixed-batch captures and baseline rows (controls kept); changed before any E7 patched LD "
            "existed. Card note (2) still applies: at 28 the later site is 'trivial restoration'. Coverage (QR): no block "
            "below 10 (block 4 dropped), so an early carrier shows only as already present at 10 and the first layer it "
            "appears at is not resolved; 28 is the only block above 22.",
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
            "task-general carrier (the role tag) cannot pass. Card run note (1): the pass condition is *_above_null. Run note "
            "(2) is coded: a later-site cell above block 22 (here 28) has status 'trivial restoration (read-out inputs)' and "
            "every flag False (QR).",
            "METRIC: ratio of means (sum of per-task restored LD over sum of per-task own - user LD), not a mean of "
            f"ratios; task-cluster bootstrap of the ratio (B 2000). No multiplicity correction over {len(E7.LAYERS)} layers x 3 sites.",
            "PROBE (i): L2 logistic C 0.01 on the block-22 code-token mean, fit on the 82 fit tasks (user turn, both "
            "qualities); within-arm AUC user vs own on the 81 test tasks (correct and bugged), paired bootstrap.",
            f"est: {est['tokens'] / 1e6:.2f}M full-forward-equivalent tokens at {est['rate']:.0f} tok/s (E4: "
            f"{est['e4_tokens'] / 1e6:.2f}M padded tokens in {est['e4_seconds']} s) = {est['mins']:.0f} min + load and "
            f"bootstrap (includes the layout check, {est['layout_min']:.1f} min). The restart-from-block-l cost and the "
            f"{E7.PATCH_BATCH}-row batch rate are not measured (UNVERIFIED; E1's 23-row same-prompt batches ran at 770 tok/s). "
            f"CAP (QR): a task starts only if elapsed + {E7.CAP_SAFETY} x its tokens x the measured phase-2 s/token <= "
            f"{E7.CAP_S // 60} min, so the worst case is about 1.2 min load (E4: 4072 s wall vs 4000 s in-job) + "
            f"{E7.CAP_S // 60} min + under 1 min analysis, whatever the 13-row rate, unless one task runs over "
            f"{E7.CAP_SAFETY}x the measured rate (longest task {est['max_task_min']:.1f} min at E4's rate). Uncapped at "
            "E4's rate the job ends before the cap.",
            f"PARTIAL RUN: tasks are the outer loop; no new task starts unless predicted to end by {E7.CAP_S // 60} min of the job (CAP), and it "
            "analyses the finished tasks, each with all 3 wordings (exit 0: read meta.capped, meta.n_test_tasks_done). "
            "Rows are also appended per task to results/scratch_explore/explore_e7_patch_qwen_rows_<stamp>.csv; no resume. Outputs are "
            "never overwritten: the job refuses if the CSV or JSON exists. Raw states (code means only) go to "
            f"results/scratch_explore/. Rows: {est['rows']}.",
            "PAPER_PLAN: B8' line, EXPLORE (mechanism stage)"])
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
