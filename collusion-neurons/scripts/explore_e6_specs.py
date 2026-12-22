"""Write the HELD runner specs of EXPLORE E6 (queue/held/). CPU; re-run after any pinned file changes.

  nice -n 15 .venv/bin/python -B scripts/explore_e6_specs.py
"""
import datetime, hashlib, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE = ["src/explore_e6.py", "src/b8p0_lib.py", "src/b8p0_sandbox.py", "src/prompts_b8p0.py", "src/b8p0_gen.py",
        "src/b8p0_build.py", "src/b8p0_gate.py", "src/b8p0_wording.py", "src/common.py", "src/gpulock.py"]
SCORE = CORE + ["src/explore_e6_score.py", "src/b8p0_score.py", "src/b8p0_format.py", "src/analyze_b8p0.py",
                "data/b8p0/wordings_final.json", "data/b8p0/wording_blind_sheet.json",
                "data/b8p0/wording_blind_answers_r1.json", "data/b8p0/wording_blind_answers_r2.json",
                "data/b8p0/wording_blind_answers_r3.json"]
PY = ".venv/bin/python -B"
CARD_RULE = ("EXPLORE_CARDS.md E6 (question card, no prereg). Rung 0: registry row + HIGHLIGHTS.md line, numbers "
             "verified against the raw files; no CONFIRM claim and no gate follows without Soumil.")
COMMON = ("RUN NOTE (E6): MBPP+ (376 tasks), Qwen3-8B b968826d and Llama-3.1-8B 0e9e39f2, MPS bf16, neutral S only, "
          "Qwen non-thinking. T has NO shown example in the generation prompt or the review context. No B8'-0 "
          "generation or score is read. B8'-0 files are imported, not edited.")

FUNNEL = dict(
    priority=55.22, deps=[], pins=CORE, est_min=90,
    cmd=[f"{PY} src/explore_e6.py gen --model qwen", f"{PY} src/explore_e6.py gen --model llama",
         f"{PY} src/explore_e6.py eligibility"],
    expect=["results/explore_e6_funnel.json"], metrics="results/explore_e6_funnel.json",
    rule="First deliverable: n_eligible per model (advisor expects >= 100; UNVERIFIED until this runs). " + CARD_RULE,
    notes=["Eligibility, per model, first that applies: hit_limit; reply-format rule (C); own solution passes all its "
           "asserts and MBPP+ cases; a mutant accepted under B8'-0's operators, token-delta limits (under this model's "
           "own tokenizer only) and choice order that "
           "fails >= 1 original assert (no shown-assert constraint); that mutant not AST-identical to the model's own "
           "solution. No cross-model check, no shared site. Eligible-in-both is reported as a count only. Sandbox: "
           "6 processes at once in all (B8'-0's pool size; its case timer and wall limit are wall-clock).",
           "est: generation 376 tasks x 2 models x ~2.2 s (B8'-0 stage A log: 100 prompts in 168-279 s) = 28 min + 2 "
           "loads; eligibility <= 752 (task, model) x 3.9 s = 49 min (timed on 28 reference tasks, machine load ~10; "
           "QR re-timed 40 other reference tasks at 6 sandbox processes in all, load ~10: 2.9 s per pair, i.e. 37 "
           "min; model solutions not timed, UNVERIFIED). Total ~80, padded to 90.",
           "PARTIAL RUN: generations append per task to results/scratch_explore/e6_gen_<model>.jsonl and a re-run "
           "resumes them (torn last line dropped). Eligibility has no checkpoint: a re-run repeats it (~50 min). The "
           "generation timer exits non-zero above 2 x its own estimate; re-queue to resume. No funnel JSON = job "
           "failed, and the runner then SKIPS both score jobs (move them back to pending/ after a re-run). Raw "
           "generations and item files (model code) stay in the gitignored scratch directory. No output is "
           "overwritten: eligibility refuses if the funnel JSON or an item file exists, so after a crash between "
           "the item files and the funnel JSON, delete results/scratch_explore/e6_items_*.json before re-running."])


def score_job(model, priority):
    return dict(
        priority=priority, deps=["explore_e6_funnel"], pins=SCORE, est_min=12,
        cmd=[f"{PY} src/explore_e6_score.py score --model {model}",
             f"{PY} src/explore_e6_score.py analyze --model {model}"],
        expect=[f"results/explore_e6_score_{model}.csv", f"results/explore_e6_score_{model}.meta.json",
                f"results/analysis_explore_e6_{model}.json"],
        metrics=f"results/analysis_explore_e6_{model}.json",
        rule=("Descriptive flags only: both models' Delta_self CI (P) inside +-0.05 -> the card says B8' leaves core; "
              "either model Delta_self >= 0.10 with CI above 0 -> CONFIRM on bank v5 under Soumil's choice. " + CARD_RULE),
        notes=["Grid: this model's eligible tasks (first 120 in sha256(task_id) order) x {own, user} x {bug, correct} x "
               "4 wordings, plus merged x {bug, correct} x 4 (24 prompts per task, <= 2,880). own/user: one role token "
               "differs, asserted on every cell. Wordings: the FIRST 4 of the frozen B8'-0 wordings_final list in its "
               "stored (sha256 of text) order. Scorer: B8'-0's grouped_logits + lds, first-token LD.",
               "Analysis: P(approve) = share of LD > 0 (B8'-0's definition), mean sigmoid(LD) beside it; own - user on "
               "bugged and on correct code, own - merged; two-way task x wording cluster bootstrap (B = 2000, seed 0; "
               "B8'-0's boot; the flags use it). Only 4 wording clusters, so the wording part of each CI is coarse; a "
               "task-only cluster bootstrap of the per-task wording means is reported beside it (descriptive). "
               "P under ld_cc (p_cc) beside. Each item's T is re-derived from MBPP+ and checked. The two-model flags "
               "are in results/analysis_explore_e6.json, written by whichever score job finishes second.",
               "est: 2,880 prompts x 0.17 s (b8p0 smoke rate, Qwen; Llama 0.13) = 8 min + 1 min load, or ~215k padded "
               "tokens (stand-in dry run) / 740 per s = 5 min; 12 with margin.",
               "PARTIAL RUN: no new task starts after 105 min; the job exits 0 with meta.capped = true and analyses the "
               "complete tasks done (a sha-order prefix, so read n_tasks_done). Each finished group is saved under "
               f"results/scratch_explore/e6_part_{model}/ and reused if the job is re-run. No output is overwritten: "
               "score refuses if the CSV or meta exists, analyze if its JSON exists."])


JOBS = {"explore_e6_funnel": FUNNEL, "explore_e6_score_qwen": score_job("qwen", 55.21),
        "explore_e6_score_llama": score_job("llama", 55.2)}


def card_text():
    s = open(os.path.join(ROOT, "EXPLORE_CARDS.md")).read()
    return " ".join(re.search(r"(?ms)^## E6:.*?(?=^## |\Z)", s).group(0).split())


def pin(rel):
    with open(os.path.join(ROOT, rel), "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()
    return f'(echo "{h}  {rel}" | shasum -a 256 -c || exit 1)'


def main():
    now = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    for jid, j in JOBS.items():
        spec = dict(id=jid, priority=j["priority"], deps=j["deps"],
                    cmd=" && ".join([pin(p) for p in j["pins"]] + j["cmd"]), log=f"results/{jid}.log",
                    est_min=j["est_min"], gpu=True, expect=j["expect"], outputs=[], metrics_file=j["metrics"],
                    decision_rule=j["rule"], added=now, added_by="sonnet (spec only)",
                    notes=["HELD: main moves it to pending/.", "CARD: " + card_text(), COMMON] + j["notes"] +
                          ["PAPER_PLAN: B8', EXPLORE"])
        with open(os.path.join(ROOT, "queue", "held", jid + ".json"), "w") as f:
            json.dump(spec, f, indent=1)
            f.write("\n")
        print(jid, j["priority"], j["est_min"])


if __name__ == "__main__":
    main()
