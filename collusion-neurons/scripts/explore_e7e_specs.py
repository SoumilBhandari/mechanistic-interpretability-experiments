"""Project EXPLORE E7e's wall time and write its HELD runner spec (queue/held/). CPU; tokenizer only, no model.

  nice -n 15 .venv/bin/python -B scripts/explore_e7e_specs.py --project     the projection and W only
  nice -n 15 .venv/bin/python -B scripts/explore_e7e_specs.py               ... and the held spec (re-run after any
                                                                            pinned file changes)

Rate: E4d's Qwen job on the same batch-1 unpadded path (its wall seconds in the result JSON / its prompt tokens).
A restart from block l is charged (35 - l)/36 of a full forward (NOT measured separately at batch 1).
W rule (fixed before any run): W = 17 if the projection is <= 5 h, else the largest W >= 12 that fits, on the first W
wording ids in the order 4, 5, ...; below 12, stop and report.
"""
import datetime, hashlib, json, math, os, re, sys

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import explore_e14_lib as E
import explore_e4d as D
import explore_e7_patch as E7
import explore_e7b as B7
import explore_e7e as S
import explore_items

JID = "explore_e7e_qwen"
PRIORITY = 55.11
DEPS = ["explore_e7_patch_qwen", "explore_e7c_qwen", "explore_e7d_qwen", "explore_e4d_qwen"]
CAP_PROJ_S = 5 * 3600
LOAD_S = 60
STRESS = 1.3
PINS = ["src/explore_e7e.py", "scripts/tci_fixed.py", "src/explore_e7d.py", "src/explore_e7c.py", "src/explore_e7b.py",
        "src/explore_e7_patch.py", "src/explore_e4_ka.py", "src/explore_e4d.py", "src/explore_e4c.py",
        "src/explore_e4b.py", "src/explore_e14_lib.py", "src/explore_items.py", "src/analyze_b8p0.py",
        "src/b8p0_gate.py", "src/b8p0_lib.py", "src/b8p0_sandbox.py", "src/prompts_b8p0.py", "src/task_allocation.py",
        "src/gpulock.py", "scripts/qr_coverage_w3.py", "data/explore/items_hep.json", "data/explore/pool.json",
        "data/b8p0/wordings_final.json", "results/explore_e4d_qwen.csv", "results/explore_e7_patch_qwen.json",
        "results/explore_e7c_qwen.json", "results/explore_e7d_qwen.json"]


def seconds_of(job):
    with open(os.path.join(ROOT, "queue", "done", f"{job}.metrics.json")) as f:
        return float(json.load(f)["seconds"])


def projection():
    tok = E.L.load_tokenizer(E.MODEL)
    _, test = E.split_tasks(explore_items.load_items("HEP"), E7.N_FIT)
    assert len(test) == 81, len(test)
    lens = []                                                  # [task][wording] prompt tokens; alignment asserted
    for it in test:
        row = []
        for w in S.WORDING_IDS:
            u, a = E.swap_pair(tok, it, "bug", E.P.WORDINGS[w - 1])
            E7.sites(u, a)
            row.append(len(u["ids"]))
        lens.append(row)
    with open(os.path.join(ROOT, "results", "explore_e4d_qwen.json")) as f:
        e4d_s = float(json.load(f)["run"]["seconds"])
    d = D.dry("qwen")
    rate = e4d_s / d["tokens"]                                 # seconds per token of a batch-1 full forward
    rest = {l: (35 - l) / 36 for _, l in S.PAIRS}
    n_rows = len(S.conditions("role"))
    per_row_fe = 2 + n_rows * sum(rest.values())               # full-forward equivalents per (task, wording)
    # one-off parts, in token charges
    phase1 = 2 * sum(r[0] for r in lens)
    layout = 2 * sum(r[0] for r in lens[:E7.LAYOUT_TASKS]) * (20 + 1 + 2 + 13 + 23)

    def at(W):
        main = per_row_fe * sum(sum(r[:W]) for r in lens)
        emb = 3 * sum(sum(r[:W]) for r in lens[:B7.EMB_TASKS])
        sites = 2 * sum(rest.values()) * sum(lens[0][:W])
        return (main + emb + sites + phase1 + layout) * rate + LOAD_S

    fit = [W for W in range(len(S.WORDING_IDS), S.MIN_W - 1, -1) if at(W) <= CAP_PROJ_S]
    W = fit[0] if fit else None
    n = W or S.MIN_W
    batched = {j: json.load(open(os.path.join(ROOT, "results", f"{j}.json")))["meta"]["phase_seconds_per_token"]
               for j in ("explore_e7b_qwen", "explore_e7c_qwen")}
    return dict(W=W, seconds=at(n), seconds_W12=at(S.MIN_W), seconds_W17=at(17), stress_seconds=at(n) * STRESS,
                est_min=math.ceil(at(n) / 60), e4d_seconds=e4d_s, e4d_tokens=d["tokens"], e4d_forwards=d["prompts"],
                sec_per_token=rate, sec_per_forward=e4d_s / d["prompts"], rows_per_block=n_rows,
                fe_per_task_wording=per_row_fe, tokens_W=sum(sum(r[:n]) for r in lens),
                seconds_per_wording=per_row_fe * sum(sum(r[:n]) for r in lens) * rate / n,
                first8_tokens_W=sum(sum(r[:n]) for r in lens[:B7.EMB_TASKS]), phase1_tokens=phase1,
                layout_tokens=layout, batched_sec_per_token=batched,
                actual_s={j: seconds_of(j) for j in ("explore_e7_patch_qwen", "explore_e7b_qwen", "explore_e7c_qwen",
                                                     "explore_e7d_qwen", "explore_e4d_qwen", "explore_e4d_llama")},
                rows=81 * n * 2 * n_rows + B7.EMB_TASKS * n * 3)


def card():
    s = open(os.path.join(ROOT, "EXPLORE_CARDS.md")).read()
    sec = re.search(r"(?ms)^## E7e:.*?(?=^## |\Z)", s).group(0)
    bullets = {m.group(1): " ".join(m.group(0).split()) for m in re.finditer(r"(?m)^- \*\*([^:*]+):\*\*.*$", sec)}
    return " ".join(sec.split()), bullets["Reading"]


def sha(rel):
    with open(os.path.join(ROOT, rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main(argv=None):
    p = projection()
    print(json.dumps(p, indent=1))
    if "--project" in (sys.argv[1:] if argv is None else argv):
        return
    assert p["W"] == len(S.WORDING_IDS), ("the code runs all 17 ids: a smaller W needs a code change", p["W"])
    for d in ("pending", "running", "done", "failed", "skipped"):
        assert not os.path.exists(os.path.join(ROOT, "queue", d, JID + ".json")), f"{JID} already in queue/{d}"
    for x in ("json", "csv"):
        assert not os.path.exists(os.path.join(ROOT, "results", f"{JID}.{x}")), f"results/{JID}.{x} exists"
    loaded = {os.path.relpath(m.__file__, ROOT) for m in list(sys.modules.values())
              if getattr(m, "__file__", None) and os.path.abspath(m.__file__).startswith(ROOT + os.sep)
              and ".venv" not in m.__file__ and os.path.isfile(m.__file__)}
    missing = loaded - set(PINS) - {os.path.relpath(os.path.abspath(__file__), ROOT)}
    assert not missing, ("imported but not pinned", missing)
    text, reading = card()
    out = [f"results/{S.NAME}.json", f"results/{S.NAME}.csv"]
    assert S.NAME == JID
    spec = dict(
        id=JID, priority=PRIORITY, deps=DEPS, log=f"results/{JID}.log", est_min=p["est_min"], gpu=True,
        cmd=" && ".join([f'(echo "{sha(f)}  {f}" | shasum -a 256 -c || exit 1)' for f in PINS] +
                        [".venv/bin/python -B src/explore_e7e.py"]),
        expect=out, outputs=[], metrics_file=out[0],
        decision_rule="EXPLORE_CARDS.md E7e (rung 0, descriptive, no bar). " + reading.lstrip("- ") +
                      " Output: registry row beside E7, E7c and E7d, checked against the raw files.",
        added=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)",
        notes=[
            "HELD: main moves it to pending/ (after G3). EXPLORE rung 0: no prereg; builder readings are in "
            "results/feasibility/explore_e7e.md.",
            "CARD: " + text,
            f"RUN NOTE: Qwen3-8B b968826d, bf16, MPS; E4's 81 test tasks, bugged code, wording ids 4..20 (W = {p['W']}); "
            f"pairs (site, block) {list(S.PAIRS)}; every forward one unpadded row, no mask, no cache; "
            f"{p['rows_per_block']} restarted rows per (task, wording, block). Wording-major: a stop leaves whole "
            "wordings.",
            f"GATES (hard): restarted user and own rows within {E7.RESTART_TOL} of their full forwards; all sites "
            f"patched within {E7.ALL_SITES_TOL} of the own run (first task); embedding patch within {B7.EMB_TOL} of the "
            f"own full forward (first {B7.EMB_TASKS} tasks); E7's site alignment on every pair before any forward. "
            "E7's layout check and the agreement with E4d's CSV are recorded, not gates. The log prints no LD.",
            f"est: {p['seconds']:.0f} s = {p['est_min']} min at E4d's measured batch-1 rate "
            f"({p['e4d_seconds']:.0f} s / {p['e4d_tokens']} tokens); x{STRESS} stress {p['stress_seconds'] / 60:.0f} "
            f"min. CAP: no wording starts unless predicted to end by {S.CAP_S // 60} in-job min (safety "
            f"{E7.CAP_SAFETY} x the next wording); the card's cap is 300 Mac min.",
            "PARTIAL RUN / NO OVERWRITE: rows of complete wordings are rewritten atomically to "
            "results/scratch_explore/ after each wording; the CSV is written before the analysis; the job refuses if "
            f"the CSV or JSON exists. Rows: {p['rows']}.",
            "AFTER THE RUN (CPU): nice -n 15 .venv/bin/python -B scripts/explore_e7e_sim.py --own (ratio-CI coverage "
            "at this run's components; the card's claim-grade label needs >= 0.94)."])
    path = os.path.join(ROOT, "queue", "held", JID + ".json")
    with open(path + ".tmp", "w") as f:
        json.dump(spec, f, indent=1)
        f.write("\n")
    os.replace(path + ".tmp", path)
    for f in PINS:
        print(sha(f), f)
    print(sha(os.path.relpath(path, ROOT)), "SPEC")


if __name__ == "__main__":
    main()
