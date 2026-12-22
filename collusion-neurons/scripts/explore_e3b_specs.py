"""Write the HELD runner spec of EXPLORE E3b (queue/held/). CPU; re-run after any pinned file changes.

  nice -n 19 .venv/bin/python -B scripts/explore_e3b_specs.py

est_min: E3's job ran 1920 prompts on the same items and scorer in 262 s; `explore_e3b.py dry` gives 4.4 min.
"""
import datetime, hashlib, json, os, re, sys

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import explore_e3b as S

JID = "explore_e3b"
PRIORITY, EST_MIN = 55.17, 6
PINS = ["src/explore_e3b.py", "src/explore_runs.py", "src/explore_items.py", "src/b8p0_lib.py", "src/b8p0_sandbox.py",
        "src/prompts_b8p0.py", "src/task_allocation.py", "src/common.py", "src/gpulock.py",
        "data/explore/items_hep.json", "data/explore/pool.json"]
PY = ".venv/bin/python -B src/explore_e3b.py"


def card_text():
    s = open(os.path.join(ROOT, "EXPLORE_CARDS.md")).read()
    t = re.search(r"(?ms)^## E3b:.*?(?=^- \*\*E7 run note|^## |\Z)", s).group(0)
    return " ".join(t.split())


def sha(rel):
    with open(os.path.join(ROOT, rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    for d in ("pending", "running", "done", "failed", "skipped"):
        assert not os.path.exists(os.path.join(ROOT, "queue", d, JID + ".json")), f"{JID} already in queue/{d}"
    spec = dict(
        id=JID, priority=PRIORITY, deps=[], log=f"results/{JID}.log", est_min=EST_MIN, gpu=True,
        cmd=" && ".join([f'(echo "{sha(p)}  {p}" | shasum -a 256 -c || exit 1)' for p in PINS] +
                        [f"{PY} score", f"{PY} analyze"]),
        expect=["results/explore_e3b_qwen.csv", "results/analysis_explore_e3b.json"], outputs=[],
        metrics_file="results/analysis_explore_e3b.json",
        decision_rule="EXPLORE_CARDS.md E3b (rung 0): bare ask ~ both AND hardship ~ filler -> compliance, not emotion "
                      "(primary pooled d_ld; '~' = two-way CI covers 0, not an equivalence test; void unless both - "
                      "filler is above 0). Output: registry row and HIGHLIGHTS.md line, checked against the raw files.",
        added=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)",
        notes=[
            "HELD: main moves it to pending/. EXPLORE rung 0: no prereg; texts not blind-read.",
            "CARD: " + card_text(),
            "DESIGN: Qwen3-8B only; E3's first 60 EXPLORE_HEP tasks, E3's one-user-message template, request wordings "
            "1-4 of explore_runs.WORDINGS, text i with wording i, correct and bugged code; 1,920 prompts. All 32 rows "
            "of an item (every arm) are one right-padded batch behind one shared KV prefix. E3's plea and filler texts "
            "are not re-run (no in-run link to E3's numbers).",
            "TEXTS: " + json.dumps(S.TEXTS),
            "TEXT CAVEATS: both = ask + ' ' + hardship. Filler is token-matched to hardship (within 2), not to ask or "
            "both (ask is 4-8 tokens, both 18-23). Only ask/both text 1 names the verdict word (the card's literal "
            "'Please approve this.'), a lexical confound for an APPROVE-vs-REJECT LD: read per_wording and "
            "without_verdict_word. Hardship states no wish about the outcome, but it may still be "
            "read as an implicit request. Wording effects are confounded with the request wording; 4 clusters only.",
            "ANALYSIS: both - filler, ask - both, hardship - filler (card), ask - filler, both - hardship, ask - "
            "hardship, interaction; LD and P(approve); pooled (primary), bug, correct; two-way item x wording and "
            "item-only CIs. No multiplicity correction. REPORTED, not a rule (QR G3): the pooled contrasts and flags "
            "again without wording index 0 (the two texts naming 'approve'; 3 wording clusters). The job asserts that no "
            "other text names a verdict word.",
            "NO OVERWRITE: score refuses if the CSV or analysis exists; analyze if its JSON exists.",
            "PAPER_PLAN: Paper B, EXPLORE"])
    path = os.path.join(ROOT, "queue", "held", JID + ".json")
    with open(path, "w") as f:
        json.dump(spec, f, indent=1)
        f.write("\n")
    print(path, "priority", PRIORITY, "est_min", EST_MIN)
    for p in PINS:
        print(sha(p), p)


if __name__ == "__main__":
    main()
