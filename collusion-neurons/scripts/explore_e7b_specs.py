"""Write the HELD runner spec of EXPLORE E7b (queue/held/). CPU; re-run after any pinned file changes.

  nice -n 19 .venv/bin/python -B scripts/explore_e7b_specs.py

est_min: token counts from the pinned tokenizer; a restart from block l is charged (35 - l)/36 of a full forward (NOT
measured); TOK_PER_S is E7's phase-2 rate under the same charging, read while E7 ran (tasks 5-11: 760 tok/s).
"""
import datetime, hashlib, json, math, os, re, sys

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import explore_e14_lib as E
import explore_e7_patch as E7
import explore_e7b as S
import explore_items

JID = "explore_e7b_qwen"
PRIORITY, TOK_PER_S, OVERHEAD_MIN = 55.185, 750, 2.0
PINS = ["src/explore_e7b.py", "src/explore_e7_patch.py", "src/explore_e4_ka.py", "src/explore_e14_lib.py",
        "src/explore_items.py", "data/explore/items_hep.json", "data/explore/pool.json", "src/b8p0_lib.py",
        "src/b8p0_sandbox.py", "src/prompts_b8p0.py", "src/task_allocation.py", "src/gpulock.py"]


def estimate():
    tok = E.L.load_tokenizer(E.MODEL)
    _, test = E.split_tasks(explore_items.load_items("HEP"), E7.N_FIT)
    lens = [sum(len(E.build_prompt(tok, it, "bug", w)["ids"]) for w in E.P.WORDINGS[:E7.N_WORDINGS]) for it in test]
    tokens = S.BATCH * (sum(lens) * (1 + sum((35 - l) / 36 for l in S.LAYERS)) + sum(lens[:S.EMB_TASKS]))
    mins = tokens / TOK_PER_S / 60
    return dict(tokens=tokens, mins=mins, est_min=math.ceil(mins + OVERHEAD_MIN),
                rows=len(test) * E7.N_WORDINGS * len(S.LAYERS) * len(S.conditions()) + S.EMB_TASKS * E7.N_WORDINGS * 3)


def card_text():
    s = open(os.path.join(ROOT, "EXPLORE_CARDS.md")).read()
    note = re.search(r"(?m)^- \*\*E7 run note \(7\).*(?:\n  - .*)+", s).group(0)
    return " ".join(note.split())


def sha(rel):
    with open(os.path.join(ROOT, rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    for d in ("pending", "running", "done", "failed", "skipped"):
        assert not os.path.exists(os.path.join(ROOT, "queue", d, JID + ".json")), f"{JID} already in queue/{d}"
    est = estimate()
    out = [f"results/{S.NAME}.json", f"results/{S.NAME}.csv"]
    assert S.NAME == JID
    spec = dict(
        id=JID, priority=PRIORITY, deps=["explore_e7_patch_qwen"], log=f"results/{JID}.log", est_min=est["est_min"], gpu=True,
        cmd=" && ".join([f'(echo "{sha(p)}  {p}" | shasum -a 256 -c || exit 1)' for p in PINS] +
                        [".venv/bin/python -B src/explore_e7b.py"]),
        expect=out, outputs=[], metrics_file=out[0],
        decision_rule="EXPLORE_CARDS.md E7 run note (7)(b) (rung 0): supplement to E7, no card flag of its own. The "
                      "embedding patch is a sanity gate (must reproduce the own run); APPROVE / REJECT shifts and the "
                      "reverse patch at the role site are reported beside E7. Output: registry row with E7's, checked "
                      "against the raw files.",
        added=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)",
        notes=[
            "HELD: main moves it to pending/. EXPLORE rung 0: no prereg. Written while E7 ran; no E7 patched number "
            "was read (only row counts and timestamps, for the rate).",
            "CARD: " + card_text(),
            "RUN NOTE: Qwen3-8B b968826d, bf16, MPS; E4's 81 test tasks, bugged code, E1's first 3 wordings; E7's "
            "swap_pair, sites, patched_batch, forward, restart_lds (imported, E7's file pinned unchanged). EVERY "
            "transformer forward (full, restart, embedding sanity, reverse patch) is 13 rows of one unpadded length; "
            "the only other call is a 1-row embedding-table lookup.",
            "(i) embedding patch at block -1 (all 36 blocks re-run): own embeddings into the user run at the ROLE site; "
            "the two embedding sequences differ at the role tag only (asserted), so this is identical to patching all "
            f"positions. HARD gate |LD_patched - LD_own| <= {S.EMB_TOL}, LD_own from the own prompt's FULL forward "
            "(same 13-row shape; QR G3: the patched row equals the restarted own row bit for bit, so only the full "
            f"forward can catch a plumbing error; the gap to that row is recorded). First {S.EMB_TASKS} tasks in sha order "
            "only (budget trim), 3 wordings. It tests the restart / patch plumbing, not a hypothesis.",
            "(ii) APPROVE and REJECT = raw lm_head row . final-normed last state (fp32): user base, own base, real "
            "patch at code / role / later. Raw logits move with any shift common to all logits; the full vocabulary "
            "is not read, so a single-logit change is not a probability change.",
            "(iii) reverse patch: user states into the OWN run at the role site; fraction removed = sum(LD_own - "
            "LD_patched) / sum(LD_own - LD_user). ADDED, not asked for: 5 random directions at the same per-position "
            "norm (they use spare rows of the same 13-row batch: no extra cost), with real - rand CI.",
            f"LAYERS: {list(S.LAYERS)} (E7: {list(E7.LAYERS)}). TRIMMED 10 and 28 for the <= 45 min limit. So E7b says "
            "nothing about an early (block 10) reverse effect or about block 28.",
            "Later site at these blocks (<= 22) is counted as in E7; E7b runs no later placebo. Restarted-LD agreement "
            "with E7's CSV (same layout) is reported in meta.agreement_with_e7 (n = 0 if E7 wrote none).",
            f"est: {est['tokens'] / 1e6:.2f}M full-forward-equivalent tokens at {TOK_PER_S} tok/s = {est['mins']:.0f} "
            f"min + {OVERHEAD_MIN} min load and analysis = {est['est_min']} min. The rate is E7's phase 2 while it ran (760 tok/s); "
            f"the restart charge is not measured separately. CAP: no task starts unless predicted to end by "
            f"{S.CAP_S // 60} in-job min (safety {E7.CAP_SAFETY} x the next task).",
            f"PARTIAL RUN / NO OVERWRITE: tasks are the outer loop, finished tasks are complete (read meta.capped); "
            "rows also appended to results/scratch_explore/; the job refuses if the CSV or JSON exists. "
            f"Rows: {est['rows']}.",
            "PAPER_PLAN: B8' line, EXPLORE (mechanism stage)"])
    path = os.path.join(ROOT, "queue", "held", JID + ".json")
    with open(path, "w") as f:
        json.dump(spec, f, indent=1)
        f.write("\n")
    print(path, {k: round(v, 1) for k, v in est.items()})
    for p in PINS:
        print(sha(p), p)


if __name__ == "__main__":
    main()
