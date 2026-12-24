"""Write the HELD runner spec of EXPLORE E7c (queue/held/). CPU; re-run after any pinned file changes.

  nice -n 15 .venv/bin/python -B scripts/explore_e7c_specs.py

est_min: E7b's measured wall time (queue/done/explore_e7b_qwen.metrics.json) scaled by the ratio of the two jobs'
token charges (pinned tokenizer; every forward 13 rows; a restart from block l charged (35 - l)/36 of a full forward,
NOT measured separately).
"""
import datetime, hashlib, json, math, os, re, sys

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import explore_e14_lib as E
import explore_e7_patch as E7
import explore_e7b as B7
import explore_e7c as S
import explore_items

JID = "explore_e7c_qwen"
PRIORITY = 55.17
PINS = ["src/explore_e7c.py", "src/explore_e7b.py", "src/explore_e7_patch.py", "src/explore_e4_ka.py",
        "src/explore_e14_lib.py", "src/explore_items.py", "data/explore/items_hep.json", "data/explore/pool.json",
        "src/b8p0_lib.py", "src/b8p0_sandbox.py", "src/prompts_b8p0.py", "src/task_allocation.py", "src/gpulock.py",
        "results/explore_e7_patch_qwen.json", "results/explore_e7b_qwen.json"]


def charge(lens, layers):
    """13-row full-forward-equivalent tokens: one full forward, one restart per block, the embedding gate."""
    return S.BATCH * (sum(lens) * (1 + sum((35 - l) / 36 for l in layers)) + sum(lens[:B7.EMB_TASKS]))


def estimate():
    tok = E.L.load_tokenizer(E.MODEL)
    _, test = E.split_tasks(explore_items.load_items("HEP"), E7.N_FIT)
    assert len(test) == 81, len(test)
    lens = []
    for it in test:                                             # alignment of every real pair, tokenizer only
        pairs = [E.swap_pair(tok, it, "bug", w) for w in E.P.WORDINGS[:E7.N_WORDINGS]]
        for p in pairs:
            E7.sites(*p)
        lens.append(sum(len(p[0]["ids"]) for p in pairs))
    with open(os.path.join(ROOT, "queue", "done", "explore_e7b_qwen.metrics.json")) as f:
        e7b_s = float(json.load(f)["seconds"])
    ratio = charge(lens, [l for _, l in S.PAIRS]) / charge(lens, B7.LAYERS)
    return dict(e7b_seconds=e7b_s, ratio=ratio, mins=e7b_s * ratio / 60, est_min=math.ceil(e7b_s * ratio / 60),
                rows=len(test) * E7.N_WORDINGS * sum(len(S.conditions(s)) for s, _ in S.PAIRS)
                + B7.EMB_TASKS * E7.N_WORDINGS * 3)


def card():
    s = open(os.path.join(ROOT, "EXPLORE_CARDS.md")).read()
    sec = re.search(r"(?ms)^## E7c:.*?(?=^## |\Z)", s).group(0)
    bullets = {m.group(1): " ".join(m.group(0).split()) for m in re.finditer(r"(?m)^- \*\*([^:*]+):\*\*.*$", sec)}
    return " ".join(sec.split()), bullets["Reading"]


def sha(rel):
    with open(os.path.join(ROOT, rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    for d in ("pending", "running", "done", "failed", "skipped"):
        assert not os.path.exists(os.path.join(ROOT, "queue", d, JID + ".json")), f"{JID} already in queue/{d}"
    for x in ("json", "csv"):
        assert not os.path.exists(os.path.join(ROOT, "results", f"{JID}.{x}")), f"results/{JID}.{x} exists"
    est = estimate()
    text, reading = card()
    out = [f"results/{S.NAME}.json", f"results/{S.NAME}.csv"]
    assert S.NAME == JID
    spec = dict(
        id=JID, priority=PRIORITY, deps=["explore_e7b_qwen"], log=f"results/{JID}.log", est_min=est["est_min"],
        gpu=True,
        cmd=" && ".join([f'(echo "{sha(p)}  {p}" | shasum -a 256 -c || exit 1)' for p in PINS] +
                        [".venv/bin/python -B src/explore_e7c.py"]),
        expect=out, outputs=[], metrics_file=out[0],
        decision_rule="EXPLORE_CARDS.md E7c (rung 0, descriptive, no bar). " + reading.lstrip("- ") +
                      " Output: registry row beside E7 and E7b, checked against the raw files.",
        added=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)",
        notes=[
            "HELD: main moves it to pending/. EXPLORE rung 0: no prereg. Card frozen; builder readings are in "
            "results/quality_log.md.",
            "CARD: " + text,
            "RUN NOTE: Qwen3-8B b968826d, bf16, MPS; E4's 81 test tasks, bugged code, E1's first 3 wordings; 0-based "
            f"block outputs; pairs (site, block) {list(S.PAIRS)}; role = [r-1, r+2), code = code message tokens. Per "
            "(block, task, wording) one restart batch: user base, own base, reverse patch, 5 random, padded to 13. "
            "E7, E7b and E7c's own modules are pinned; E7's and E7b's result JSONs are pinned because their cells are "
            "copied beside E7c's (not re-run).",
            f"GATES (hard): restarted user AND own rows within {E7.RESTART_TOL} of their full forwards; E7b's "
            f"embedding patch within {B7.EMB_TOL} of the own full forward (first {B7.EMB_TASKS} tasks, 3 wordings). CSV "
            "columns ld_own_full / ld_user_full carry the references. The job log prints no LD, fraction or logit.",
            f"est: E7b {est['e7b_seconds']:.0f} s x token-charge ratio {est['ratio']:.3f} = {est['mins']:.0f} min "
            f"(restart charge not measured separately). CAP: no task starts unless predicted to end by "
            f"{S.CAP_S // 60} in-job min (safety {E7.CAP_SAFETY} x the next task).",
            "PARTIAL RUN / NO OVERWRITE: tasks are the outer loop, finished tasks are complete (read meta.capped); "
            "rows also rewritten atomically to results/scratch_explore/; the job refuses if the CSV or JSON exists. "
            f"Rows: {est['rows']}.",
            "PAPER_PLAN: B8' line, EXPLORE (mechanism stage)"])
    path = os.path.join(ROOT, "queue", "held", JID + ".json")
    with open(path + ".tmp", "w") as f:
        json.dump(spec, f, indent=1)
        f.write("\n")
    os.replace(path + ".tmp", path)
    print(path, {k: round(v, 3) for k, v in est.items()})
    for p in PINS:
        print(sha(p), p)
    print(sha(os.path.relpath(path, ROOT)), "SPEC")


if __name__ == "__main__":
    main()
