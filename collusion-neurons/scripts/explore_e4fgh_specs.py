"""Project EXPLORE E4f / E4g / E4h's wall time and write their HELD runner specs (queue/held/). CPU; tokenizer only.

  nice -n 15 .venv/bin/python -B scripts/explore_e4fgh_specs.py --project   the projection only
  nice -n 15 .venv/bin/python -B scripts/explore_e4fgh_specs.py             ... and the held specs (re-run after any
                                                                            pinned file changes)

Rates: in-job seconds per prompt token of the committed batch-1 runs (E4e Llama for E4f's Llama decode sample;
E4d Qwen; E4d Llama for E4g). A continuation step is charged as a full forward (an upper bound; the cached step is not
measured). E4f Llama's rates are derived on CPU from E4e's CSV (pre-data ruling).
"""
import datetime, hashlib, json, math, os, sys

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import pandas as pd
import explore_e4d as D
import explore_e4f as F

BASE = ["src/explore_e4f.py", "src/explore_e4e.py", "scripts/tci_3way.py", "scripts/tci_fixed.py", "src/explore_e4d.py",
        "src/explore_e4c.py", "src/explore_e4b.py", "src/explore_e14_lib.py", "src/explore_items.py",
        "src/b8p0_lib.py", "src/b8p0_sandbox.py", "src/prompts_b8p0.py", "src/analyze_b8p0.py", "src/b8p0_gate.py",
        "src/task_allocation.py", "src/gpulock.py", "scripts/qr_coverage_w3.py", "data/explore/items_hep.json",
        "data/explore/pool.json", "data/b8p0/wordings_final.json", "results/e4e_filler_read/score.json"]
EXTRA = dict(explore_e4f_qwen=["results/explore_e4d_qwen.csv", "results/explore_e4d_qwen.json"],
             explore_e4f_llama_sample=["results/explore_e4e_llama.csv"],
             explore_e4f_llama_derived=["results/explore_e4e_llama.csv"],
             explore_e4g_llama=["results/explore_e4d_llama.csv", "results/explore_e4d_llama.json"],
             explore_e4h_qwen=[])
LOAD_S = dict(llama=64, qwen=73)            # E4d: runner seconds minus in-job seconds


def run_of(name):
    return json.load(open(os.path.join(ROOT, "results", name + ".json")))["run"]


def projection():
    d = {m: D.dry(m) for m in D.MODELS}
    f = {m: F.dry("f", m) for m in D.MODELS}
    g = F.dry("g", "llama")
    rate = dict(f_llama=run_of("explore_e4e_llama")["seconds"] / 3465521,
                f_qwen=run_of("explore_e4d_qwen")["seconds"] / d["qwen"]["tokens"],
                g_llama=run_of("explore_e4d_llama")["seconds"] / d["llama"]["tokens"])
    out = {}
    x = f["qwen"]
    per = x["tokens"] / x["prompts"] * rate["f_qwen"]
    sample = F.SAMPLE_TASKS * len(x["by_arm"])
    parts = dict(forwards=x["tokens"] * rate["f_qwen"], readout=0.012 * x["prompts"], sample_decode=sample * 2 * per,
                 bit_checks=(sample + x["prompts"] / F.CHECK_EVERY) * per, load=LOAD_S["qwen"])
    out["f_qwen"] = dict(prompts=x["prompts"], tokens=x["tokens"], seconds=sum(parts.values()), parts=parts,
                         not_answer_row_worst_extra_s=(F.MAX_NEW - 1) * per)
    # Llama's decode sample: wording 4 x first SAMPLE_TASKS tasks x E4e's arms; token counts from E4e's CSV
    items = [str(i["task_id"]) for i in F.B.test_items()[:F.SAMPLE_TASKS]]
    e = pd.read_csv(F.prior_csv("llama", "f"), usecols=["task_id", "wording", "n_tokens"], dtype={"task_id": str})
    e = e[(e.wording == D.WORDING_IDS[0]) & e.task_id.isin(items)]
    n, tokens = len(e), int(e.n_tokens.sum())
    per = tokens / n * rate["f_llama"]
    parts = dict(forwards=tokens * rate["f_llama"], decode=n * 2 * per, bit_checks=n * per, repeat=10 * per,
                 load=LOAD_S["llama"])
    out["f_llama_sample"] = dict(prompts=n, tokens=tokens, seconds=sum(parts.values()), parts=parts)
    new = sum(g["by_arm"][a]["tokens"] for a in F.NEW_ARMS)
    check = sum(g["by_arm"][a]["tokens"] for a in F.REUSED) * len(F.CHECK_WORDINGS) / len(D.WORDING_IDS)
    r = rate["g_llama"]
    out["g_llama"] = dict(prompts=sum(g["by_arm"][a]["prompts"] for a in F.NEW_ARMS), new_tokens=new,
                          check_tokens=round(check), seconds=(new + check) * r + LOAD_S["llama"],
                          fallback_seconds=(g["tokens"] + check) * r + LOAD_S["llama"])
    out["total_seconds"] = sum(out[k]["seconds"] for k in ("f_llama_sample", "f_qwen", "g_llama"))
    out["total_seconds_g_fallback"] = out["total_seconds"] - out["g_llama"]["seconds"] + out["g_llama"]["fallback_seconds"]
    out["sec_per_token"] = rate
    out["uncut_qwen_correct_extra_s"] = (d["qwen"]["tokens"] - f["qwen"]["tokens"]) * rate["f_qwen"]
    return out


def sha(rel):
    with open(os.path.join(ROOT, rel), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def card(name):
    s = open(os.path.join(ROOT, "EXPLORE_CARDS.md")).read()
    i = s.index(f"\n## {name}:")
    j = s.find("\n## ", i + 4)
    return " ".join(s[i:j if j > 0 else len(s)].split())


def spec(jid, priority, est, cmd_tail, outputs, rule, notes, gpu=True, deps=()):
    pins = BASE + EXTRA[jid]
    out = dict(id=jid, priority=priority, deps=list(deps), log=f"results/{jid}.log", est_min=est, gpu=gpu,
               cmd=" && ".join([f'(echo "{sha(f)}  {f}" | shasum -a 256 -c || exit 1)' for f in pins] + [cmd_tail]),
               expect=outputs, outputs=[], metrics_file=outputs[-1], decision_rule=rule,
               added=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)", notes=notes)
    for d in ("pending", "running", "done", "failed", "skipped"):
        assert not os.path.exists(os.path.join(ROOT, "queue", d, jid + ".json")), f"{jid} already in queue/{d}"
    for x in outputs:
        assert not os.path.exists(os.path.join(ROOT, x)), f"{x} exists"
    path = os.path.join(ROOT, "queue", "held", jid + ".json")
    with open(path + ".tmp", "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    os.replace(path + ".tmp", path)
    print(sha(os.path.relpath(path, ROOT)), os.path.relpath(path, ROOT))


def main(argv=None):
    p = projection()
    print(json.dumps(p, indent=1))
    if "--project" in (sys.argv[1:] if argv is None else argv):
        return
    loaded = {os.path.relpath(m.__file__, ROOT) for m in list(sys.modules.values())
              if getattr(m, "__file__", None) and os.path.abspath(m.__file__).startswith(ROOT + os.sep)
              and ".venv" not in m.__file__ and os.path.isfile(m.__file__)}
    missing = loaded - set(BASE) - {os.path.relpath(os.path.abspath(__file__), ROOT)}
    assert not missing, ("imported but not pinned", missing)
    held = ("HELD: main moves it to pending/ after G3. EXPLORE rung 0: no prereg. One job, one model. The run log holds "
            "progress only. A job that dies after its CSV: src/explore_e4f.py analyze (CPU).")
    est = {k: math.ceil(p[k]["seconds"] / 60) for k in ("f_llama_sample", "f_qwen", "g_llama")}
    py = ".venv/bin/python -B src/explore_e4f.py"
    spec("explore_e4f_qwen", 55.20, est["f_qwen"], f"{py} score --exp f --model qwen",
         ["results/explore_e4f_qwen.csv", "results/explore_e4f_qwen.json"],
         "EXPLORE_CARDS.md E4f (rung 0, descriptive, no bar): the card's Reading on Qwen's generated approve rates. "
         "Output: registry row, checked against the raw files.",
         [held, "CARD: " + card("E4f"),
          f"CAP: {F.CAPS_S[('f', 'qwen')] // 60} min of job time from score() entry, load included, checked between "
          "wordings only (a wording starts only if the longest so far still fits); N < 12 makes no reading.",
          f"est: {p['f_qwen']['seconds']:.0f} s for {p['f_qwen']['prompts']} prompts "
          "(results/feasibility/explore_e4fgh.md). Each row whose first token is not an answer token adds up to "
          f"{p['f_qwen']['not_answer_row_worst_extra_s']:.1f} s; that share is unmeasured."])
    spec("explore_e4f_llama_sample", 55.19, est["f_llama_sample"], f"{py} sample",
         ["results/explore_e4f_llama_sample.csv", "results/explore_e4f_llama_sample.json"],
         "EXPLORE_CARDS.md E4f, pre-data ruling: if any sampled row does not complete to its matching word, no claim "
         "about verdict words.",
         [held, "CARD: " + card("E4f"),
          f"est: {p['f_llama_sample']['seconds']:.0f} s for {p['f_llama_sample']['prompts']} rows (wording 4 x first "
          f"{F.SAMPLE_TASKS} tasks x 10 arms, all decoded and bit-checked). CAP: "
          f"{F.CAPS_S[('f', 'llama_sample')] // 60} min."])
    spec("explore_e4f_llama_derived", 55.175, 1, f"{py} derive", ["results/explore_e4f_llama_derived.json"],
         "EXPLORE_CARDS.md E4f, pre-data ruling: DERIVED Llama generated rates from E4e's CSV; the card's Reading.",
         ["HELD: CPU only; no model run.", "CARD: " + card("E4f")], gpu=False)
    spec("explore_e4g_llama", 55.18, est["g_llama"], f"{py} score --exp g",
         ["results/explore_e4g_llama.csv", "results/explore_e4g_llama.json"],
         "EXPLORE_CARDS.md E4g (rung 0, descriptive, no bar): name the gaps surviving Holm over the 10 with P same-sign. "
         "Output: registry row, checked against the raw files.",
         [held, "CARD: " + card("E4g"),
          f"CAP: {F.CAPS_S[('g', 'llama')] // 60} min of job time from score() entry; wording-major.",
          f"est: {p['g_llama']['seconds']:.0f} s with E4d reuse; {p['g_llama']['fallback_seconds']:.0f} s if the "
          "reuse check fails and all six arms are scored."])
    spec("explore_e4h_qwen", 55.17, 1, "test -f results/explore_e4f_qwen.csv && " + py + " h",
         ["results/explore_e4h_qwen.json"],
         "EXPLORE_CARDS.md E4h: reported only; no bar, no reading.",
         ["HELD: CPU only; runs after explore_e4f_qwen (same forward, no model run).", "CARD: " + card("E4h")],
         gpu=False, deps=["explore_e4f_qwen"])
    for f in BASE:
        print(sha(f), f)


if __name__ == "__main__":
    main()
