"""Write the HELD runner spec of EXPLORE E4c (queue/held/). CPU; re-run after any pinned file changes.

  nice -n 19 .venv/bin/python -B scripts/explore_e4c_specs.py

est_min: padded tokens from `explore_e4c.py dry` (main pass + regroup check) at E4b's measured in-job rate (427,666
padded tokens in 579 s of main + regroup = ~735 tok/s), plus E4b's ~2.3 min outside those (loads, checks, bootstrap).
"""
import datetime, hashlib, json, math, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JID = "explore_e4c"
PRIORITY, TOK_PER_S, OVERHEAD_MIN = 59.0, 735, 2.5
DRY = {"qwen": (334358, 54144), "llama": (325170, 55222)}   # (main, regroup) padded tokens, `explore_e4c.py dry`
PINS = ["src/explore_e4c.py", "src/explore_e4b.py", "src/explore_e14_lib.py", "src/explore_items.py", "src/b8p0_lib.py",
        "src/b8p0_sandbox.py", "src/prompts_b8p0.py", "src/analyze_b8p0.py", "src/b8p0_gate.py",
        "src/task_allocation.py", "src/gpulock.py", "data/explore/items_hep.json", "data/explore/pool.json",
        "results/explore_e4_ka_qwen.csv", "results/explore_e4b_qwen.csv", "results/explore_e4b_llama.csv"]
PY = ".venv/bin/python -B src/explore_e4c.py"


def card_text():
    s = open(os.path.join(ROOT, "EXPLORE_CARDS.md")).read()
    return " ".join(re.search(r"(?ms)^## E4c:.*?(?=^## |\Z)", s).group(0).split())


def sha(rel):
    with open(os.path.join(ROOT, rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    for d in ("pending", "running", "done", "failed", "skipped"):
        assert not os.path.exists(os.path.join(ROOT, "queue", d, JID + ".json")), f"{JID} already in queue/{d}"
    tokens = sum(a + b for a, b in DRY.values())
    est = math.ceil(tokens / TOK_PER_S / 60 + OVERHEAD_MIN)
    expect = [f"results/explore_e4c_{m}{x}" for m in ("qwen", "llama") for x in (".csv", ".meta.json")] + \
        ["results/analysis_explore_e4c.json"]
    spec = dict(
        id=JID, priority=PRIORITY, deps=[], log=f"results/{JID}.log", est_min=est, gpu=True,
        cmd=" && ".join([f'(echo "{sha(p)}  {p}" | shasum -a 256 -c || exit 1)' for p in PINS] +
                        [f"{PY} score --model qwen", f"{PY} score --model llama", f"{PY} analyze"]),
        expect=expect, outputs=[], metrics_file="results/analysis_explore_e4c.json",
        decision_rule="EXPLORE_CARDS.md E4c (rung 0), bugged code, per model: own > system AND own > filler (CIs > 0) "
                      "-> an assistant-role effect; system ~ own (CI covers 0) -> 'non-user role' (authority "
                      "ambiguous); filler ~ own -> turn structure, not role. Read only where own - user CI is above 0. LD "
                      "decides (QUALITY.md; analysis.decides); P and p_sigmoid beside as the practical size. "
                      "Output: registry row and HIGHLIGHTS.md line, checked against the raw files.",
        added=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)",
        notes=[
            "HELD: main moves it to pending/. EXPLORE rung 0, fast lane: no prereg.",
            "CARD: " + card_text(),
            "ARMS: user, own, merged = E4b's bytes. system = S / user task / system code / user request. TOKEN CHECK "
            "(pinned tokenizers, all cells): a ONE-token role swap from user and from own in both models (Qwen 872 or "
            "77091 -> 8948; Llama 882 or 78191 -> 9125); the job asserts it. Llama's date header stays on the first "
            "system message only; neither template's mid-conversation system turn is a typical use (Qwen renders it "
            "explicitly). filler = S / user task / assistant 'Noted.' / user code + request (blank-line join, as "
            "merged; lit_E_RESULTS.md section 5). empty = filler with an EMPTY user turn in place of the assistant turn. FILLER RULE: the text the card and 2611.40519 name. own vs filler "
            "differs in more than one token and in message contents (filler is 4 tokens longer on average): evidence "
            "from several contrasts, not one clean test.",
            "EMPTY-TURN TOKENS (main's addition a; meta.arm_token_diffs): merged -> empty inserts, after the closing "
            "fence, end-of-turn + user header + end-of-turn + user header around no content (the '\\n\\n' join token "
            "goes): Qwen [13874, 19324] -> [73594, 151645, 198, 151644, 872, 198, 151645, 198, 151644, 872, 198]; Llama "
            "[14196, 19884] -> [74694, 128009, 128006, 882, 128007, 271, 128009, 128006, 882, 128007, 271]. empty -> "
            "filler: role token user -> assistant (Qwen 872 -> 77091, Llama 882 -> 78191) plus 'Noted.' (Qwen [2623, "
            "291, 13], Llama [2688, 291, 13]). So filler - empty mixes the role tag with the filler word.",
            "NOT RUN (main's addition b, boundary tokens): own with the code's assistant turn closed and reopened after "
            "the '```python' line. Checked on all 486 cells per model as a pure insertion: Qwen [151645, 198, 151644, "
            "77091, 198], Llama [128009, 128006, 78191, 128007, 271]. Skipped for the time budget (+~3 min).",
            "BUDGET: main asked for <= about 15 min. NOT MET: the five-arm job already came to ~17 min with a 1-task "
            "regroup check; with arm (a) this est is what it is (see est).",
            "BATCH SHAPE (E4b regroup check: Qwen MPS bf16 LD moves up to 1.18 with batch shape, 0.0 with composition): "
            "all 36 rows of a task are one right-padded batch behind one shared KV prefix; every contrast is inside it. "
            "E4b's 18-row values are therefore not expected to reproduce (analysis: e4b_csv_check, reported only). "
            "The regroup check (explore_e4b.regroup_check, first 1 task; E4b used 3; each extra task costs about 2.5 min "
            "over both models, so QR G3 kept 1) is run on the 36-row grid; its WARNING is "
            "expected for Qwen from the shape variants; layout_fixed is the one that should read about 0.",
            "ANALYSIS: own - system and own - filler (card), plus empty - merged, filler - empty, own - empty, system - user, filler - merged, own - merged, merged "
            "- user, own - user; LD, P = share of LD > 0, p_sigmoid; bugged, correct, bug - correct; two-way task x "
            "wording bootstrap (3 wording clusters) and task-only. '~' in the card is coded as 'CI covers 0', which is "
            "not an equivalence test. No multiplicity correction. Flags per metric and model.",
            f"est: 2916 prompts per model; padded tokens main + regroup: {tokens:,} / {TOK_PER_S} tok/s + "
            f"{OVERHEAD_MIN} min = {est} min. 30-min cap per model on the main pass.",
            "PARTIAL RUN / NO OVERWRITE: score refuses if its CSV or meta or the analysis JSON exists; if llama fails "
            "after qwen wrote its CSV, re-run without the qwen step.",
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
