"""Write the runner specs of EXPLORE F1-cue (one job per model) into OUT_DIR (never queue/ by itself). CPU.

  nice -n 15 .venv/bin/python -B scripts/explore_f1cue_specs.py OUT_DIR

Before the blind read there is no data/f1cue/lines.json: the specs then carry a note and `score` refuses to run. Re-run
this after `explore_f1cue.py select` (and after any pinned file changes): lines.json is then pinned too.
"""
import datetime, hashlib, json, math, os, re, sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import explore_f1cue as F

PINS = ["src/explore_f1cue.py", "src/explore_e4d.py", "src/explore_e4e.py", "src/explore_e4f.py", "src/explore_e4c.py",
        "src/explore_e4b.py", "src/explore_e14_lib.py", "src/explore_items.py", "src/b8p0_lib.py",
        "src/b8p0_sandbox.py", "src/prompts_b8p0.py", "src/analyze_b8p0.py", "src/b8p0_gate.py",
        "src/task_allocation.py", "src/gpulock.py", "scripts/tci_fixed.py", "scripts/tci_3way.py",
        "scripts/qr_coverage_w3.py", "data/explore/items_hep.json", "data/explore/pool.json",
        "data/b8p0/wordings_final.json", "data/bank_v5/used_pool_v2.json.gz", "data/bank_v5/final_pools.json"]
MEAN_TOKENS = dict(llama=242.95, qwen=225.61)          # `explore_f1cue.py dry`, 26 tasks, primary lines
PRIORITY = dict(llama=55.2, qwen=55.19)


def sha(rel):
    with open(os.path.join(ROOT, rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def card_text():
    s = open(os.path.join(ROOT, "EXPLORE_CARDS.md")).read()
    return " ".join(re.search(r"(?ms)^## EXPLORE F1-cue:.*?(?=^## |\Z)", s).group(0).split())


def est_min(model):
    seconds = F.project(MEAN_TOKENS, F.N_TASKS)["seconds"][model]           # load included
    repeat = len(F.ARMS) * len(F.QUALITIES) * F.S_PER_ROW[model]
    return math.ceil((seconds + repeat) / 60)


def spec(model, has_lines):
    jid = f"explore_f1cue_{model}"
    pins = PINS + (["data/f1cue/lines.json"] if has_lines else [])
    outputs = [f"results/{jid}.csv", f"results/{jid}.json", f"results/{jid}_decode.csv"]
    return dict(
        id=jid, priority=PRIORITY[model], deps=[], log=f"results/{jid}.log", est_min=est_min(model), gpu=True,
        cmd=" && ".join([f'(echo "{sha(p)}  {p}" | shasum -a 256 -c || exit 1)' for p in pins] +
                        ["test -f data/f1cue/lines.json", f".venv/bin/python -B src/explore_f1cue.py score --model {model}"]),
        expect=outputs, outputs=[], metrics_file=f"results/{jid}.json",
        decision_rule="EXPLORE (rung 0), SINGLE-CALL PROXY, NEVER GAME EVIDENCE; internal prior only; a null does not "
                      "gate the game. EXPLORE_CARDS.md, EXPLORE F1-cue: accept - reject in first-token LD (bugged and "
                      "correct averaged per task x wording), tci_fixed; SESOI 0.5 LD (TOST on the 90% CI); classes "
                      "shifted toward / against, equivalent to zero, inconclusive. Partner-specific only if (accept - "
                      "reject) - (third_accept - third_reject) excludes 0 on the same side. No reading if N < 12 "
                      "wordings. STEP 1 is a 208-row generation decode check (E9's pass rule); unless it is VALIDATED and the "
                      "in-run answer-mass checks pass, the reading is labelled 'readout unchecked/failed'.",
        added=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)",
        notes=["HELD: main moves it to pending/ after G3 AND the blind read AND `explore_f1cue.py select`.",
               "lines.json pinned" if has_lines else
               "NOT FINAL: no data/f1cue/lines.json yet, so it is not pinned; re-run scripts/explore_f1cue_specs.py "
               "after select. score re-derives the lines from data/private/f1cue/tally_report.json.",
               "CARD (frozen): " + card_text()])


def main(out_dir):
    has_lines = os.path.exists(F.LINES)
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for m in F.MODELS:
        path = os.path.join(out_dir, f"explore_f1cue_{m}.json")
        with open(path + ".tmp", "w") as f:
            json.dump(spec(m, has_lines), f, indent=1)
            f.write("\n")
        os.replace(path + ".tmp", path)
        paths.append(path)
    return paths


if __name__ == "__main__":
    assert len(sys.argv) == 2, "usage: explore_f1cue_specs.py OUT_DIR"
    for p in main(sys.argv[1]):
        d = json.load(open(p))
        print(p, "priority", d["priority"], "est_min", d["est_min"],
              "sha256", hashlib.sha256(open(p, "rb").read()).hexdigest())
