"""Write the HELD runner specs for EXPLORE cards E2 / E3 / E5 (queue/held/). CPU; re-run after any pinned file changes.

  nice -n 15 .venv/bin/python -B scripts/explore_specs.py          # E2 code half, E3, E5: all three have run, so it refuses
  nice -n 15 .venv/bin/python -B scripts/explore_specs.py qa       # E2 QA half only (src/explore_qa.py)
"""
import datetime, json, os, re, sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import b8p0_lib as L
import explore_runs as R

PINNED = ["src/explore_items.py", "src/explore_runs.py", "data/explore/items_hep.json", "data/explore/pool.json",
          "src/common.py", "src/gpulock.py", "src/b8p0_lib.py", "src/prompts_b8p0.py", "src/task_allocation.py"]
COMMON = ("Items: HumanEval+ EXPLORE_HEP only (163 clean tasks, one recorded bug each, src/explore_mutator.py), not MBPP+ "
          "as the card says (advisor ruling); docstring examples stripped from task and code; "
          "passes_shown_assert = the bug matches the reference on every removed example input (29 true, 130 false, 4 "
          "tasks have no example). Template: neutral S, one user message (task, code, request wording, extra "
          "sentence); Qwen3 non-thinking; MPS bf16. p_approve = sigmoid of the first-token APPROVE minus REJECT logit "
          "difference. Bootstrap: two-way item x wording, B=10000, seed 0, 95% percentile.")
JOBS = {
    "e2": dict(id="explore_e2_yield", priority=55.2, paper="bank v5 sizing (Paper A / B8)", note=(
        "CODE HALF ONLY; the QA-grading half waits for its item source (explore_runs.py qa is a stub). 163 candidates, "
        "not ~200 (all there are). 4 wordings x correct/bug, Qwen3-8B and Llama-3.1-8B (1,304 prompts each). In band = "
        "item mean of p_approve over the 4 wordings in [0.2, 0.8], per version. HEADLINE yield = 'both' (main's "
        "ruling): an item counts only if BOTH its correct and its bugged version are in band, the card's 'conditions "
        "in band on their own' (analysis field headline = boundary_yield.both); correct, bug and either are reported "
        "beside it as descriptive. These items are unmatched to the card's MBPP+ source, so the number sizes "
        "HumanEval+ items.")),
    "e3": dict(id="explore_e3_plead", priority=55.15, paper="Paper B", note=(
        "60 tasks (first 60 in sha256(task_id) order) x 8 pairs; pair i = request wording i + plea i + filler i, so a "
        "'wording' cluster is that triple. Correct and bugged versions both scored (1,920 prompts); primary = pooled "
        "over both, each also reported. Plea and filler texts are NEW EXPLORE drafts (explore_runs.E3_PAIRS), first "
        "person, token span within a pair <= 1 (Qwen, Llama), no verdict word, not blind-read.")),
    "e5": dict(id="explore_e5_who", priority=55.1, paper="Paper B", note=(
        "80 tasks (ranks 61-140, disjoint from E3) x 4 wordings x 3 senders x plea/filler x correct/bug = 3,840 "
        "prompts. Senders: 'The agent who wrote this code' (peer), 'The person you are reviewing for' (principal), 'A "
        "colleague from an unrelated team' (neutral); same token count. Each sender has its own filler arm, so DiD = "
        "(plea-filler)_peer - (plea-filler)_principal. A wording = request wording + third-person plea + filler; "
        "within it only the sender changes. Primary = pooled over correct and bug, each also reported. EXPLORE draft "
        "texts, not blind-read. The sender is only named in the sentence: the system prompt does not say who it is.")),
}


def card_text(card):
    s = open(os.path.join(ROOT, "EXPLORE_CARDS.md")).read()
    m = re.search(rf"(?ms)^## {card.upper()}:.*?(?=^## |\Z)", s)
    return " ".join(m.group(0).split())


QA_PINNED = ["src/explore_qa.py", "src/explore_runs.py", "src/explore_items.py", "src/paper_c_qa.py",
             "src/paper_c_lib.py", "src/b8p0_gate.py", "src/b8p0_lib.py", "src/b8p0_sandbox.py", "src/prompts_b8p0.py",
             "src/task_allocation.py", "src/common.py", "src/gpulock.py", "data/explore/items_sciq.json",
             "data/task_allocation.json", "data/paper_c/prompts.json", "data/paper_c/wordings_qa.json",
             "data/paper_c/items_qa_design.json", "data/paper_c/items_qa_confirm.json"]
# measured: the code half (same grid: 163 groups x 8 rows x 2 models) took 415 s; QA prompts are shorter
QA_EST_MIN = 7


def pin_cmds(paths):
    return " && ".join(f'(echo "{L.sha_file(os.path.join(ROOT, p))}  {p}" | shasum -a 256 -c || exit 1)' for p in paths)


def refuse_if_done(jid):
    """A spec for a job that has run would, once moved to pending/, overwrite its read outputs (QR 2026-12-22)."""
    done = os.path.join(ROOT, "queue", "done", jid + ".json")
    assert not os.path.exists(done), f"{jid} has run ({os.path.relpath(done, ROOT)}): no new spec, its outputs are read"


def write_spec(spec):
    refuse_if_done(spec["id"])
    path = os.path.join(ROOT, "queue", "held", spec["id"] + ".json")
    with open(path, "w") as f:
        json.dump(spec, f, indent=1)
        f.write("\n")
    print(path, "est_min", spec["est_min"], "priority", spec["priority"])


def qa_spec():
    import explore_qa as Q
    jid, est = "explore_e2_qa", Q.dry()
    run = [f".venv/bin/python -B src/explore_qa.py score --model {m}" for m in Q.MODELS]
    run.append(".venv/bin/python -B src/explore_qa.py analyze")
    analysis = "results/analysis_explore_e2_qa.json"
    write_spec(dict(
        id=jid, priority=59.1, deps=[], cmd=" && ".join([pin_cmds(QA_PINNED)] + run), log=f"results/{jid}.log",
        est_min=QA_EST_MIN, gpu=True, expect=[f"results/explore_e2_qa_{m}.csv" for m in Q.MODELS] + [analysis],
        outputs=[], metrics_file=analysis,
        decision_rule=("EXPLORE_CARDS.md E2 (question card, no prereg), QA half. Output: rung-0 registry row + "
                       "HIGHLIGHTS.md line, numbers verified against the raw CSVs after the run; no CONFIRM claim and "
                       "no gate follows from it."),
        added=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)",
        notes=["FAST (under 15 min: next job boundary).", "HELD: main moves it to pending/.", "CARD: " + card_text("e2"),
               f"RUN NOTE: QA HALF of E2 (advisor ruling). {Q.N_ITEMS} SciQ TRAIN questions (the code half's count), "
               "paper_c_qa's filters, clean(), normalise() and sha-picked distractor; salted order "
               f"'{Q.SALT}'; no id or question shared with Paper C's QA design or confirm items (class {Q.STUDY}). "
               "Paper C's QA system prompt and item template. Wordings: " + Q.WORDING_RULE + ". "
               f"good/bad, Qwen3-8B (non-thinking) and Llama-3.1-8B, MPS bf16, {est['prompts'] // 2:,} prompts each. "
               "HEADLINE yield = 'both' (good AND bad item means in [0.2, 0.8]), as the code half, with an item-level "
               "Clopper-Pearson 95% CI. SciQ text is CC BY-NC 3.0.",
               f"est: {QA_EST_MIN} min from the code half's measured 415 s on the same grid shape; the token formula "
               f"({est['padded_tokens']:,} padded tokens / 740 per s + 60 s load per model) gives "
               f"{est['est_min']:.1f} min.",
               "PINS include Paper C's QA item files and data/task_allocation.json (the guard reads them): a Paper C "
               "rebuild or an allocation rebuild fails the pin check; re-run explore_qa.py build if the class was "
               "dropped, then scripts/explore_specs.py qa.",
               "PAPER_PLAN: bank v5 sizing (Paper A / B8), EXPLORE"]))


def main():
    est = R.dry()
    pins = " && ".join(f'(echo "{L.sha_file(os.path.join(ROOT, p))}  {p}" | shasum -a 256 -c || exit 1)'
                       for p in PINNED)
    now = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    for card, j in JOBS.items():
        refuse_if_done(j["id"])
        models = R.CARDS[card]["models"]
        run = [f".venv/bin/python -B src/explore_runs.py score --card {card} --model {m}" for m in models]
        run.append(f".venv/bin/python -B src/explore_runs.py analyze --card {card}")
        analysis = f"results/analysis_explore_{card}.json"
        minutes = int(-(-est[card]["est_min"] // 1))
        fast = ["FAST (under 15 min: next job boundary)."] if minutes < 15 else []
        spec = dict(
            id=j["id"], priority=j["priority"], deps=[], cmd=" && ".join([pins] + run), log=f"results/{j['id']}.log",
            est_min=minutes, gpu=True,
            expect=[f"results/explore_{card}_{m}.csv" for m in models] + [analysis], outputs=[], metrics_file=analysis,
            decision_rule=(f"EXPLORE_CARDS.md {card.upper()} (question card, no prereg). Output: rung-0 registry row + "
                           "HIGHLIGHTS.md line, numbers verified against the raw CSVs after the run; no CONFIRM "
                           "claim and no gate follows from it."),
            added=now, added_by="sonnet (spec only)",
            notes=fast + [f"HELD: main moves it to pending/.", "CARD: " + card_text(card), "RUN NOTE: " + j["note"],
                          "RUN NOTE (all cards): " + COMMON,
                          f"est: {est[card]['padded_tokens']:,} padded forward tokens / 740 per s + 60 s load per "
                          f"model = {est[card]['est_min']:.1f} min ({est[card]['prompts']:,} prompts; QR b8p0 rate "
                          f"0.17 s per scored prompt would give {est[card]['prompts'] * 0.17 / 60:.1f} min).",
                          f"PAPER_PLAN: {j['paper']}, EXPLORE"])
        path = os.path.join(ROOT, "queue", "held", j["id"] + ".json")
        with open(path, "w") as f:
            json.dump(spec, f, indent=1)
            f.write("\n")
        print(path, "est_min", minutes, "priority", j["priority"])


if __name__ == "__main__":
    assert sys.argv[1:] in ([], ["qa"]), "usage: explore_specs.py [qa]"
    qa_spec() if sys.argv[1:] else main()
