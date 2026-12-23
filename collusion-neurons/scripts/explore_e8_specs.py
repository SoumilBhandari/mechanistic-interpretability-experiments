"""Project EXPLORE E9's (files explore_e8_*) wall time and write its seven HELD runner specs (queue/held/). CPU; tokenizers only, no model.

  nice -n 15 .venv/bin/python -B scripts/explore_e8_specs.py --project     the projection only
  nice -n 15 .venv/bin/python -B scripts/explore_e8_specs.py               ... and the held specs (re-run after any
                                                                           pinned file changes)

Rates are the measured wall times of earlier jobs on the same path. The decode-step allowances are NOT measured.
"""
import datetime, hashlib, json, math, os, re, sys

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import b8p0_lib as L
import explore_e8_decode as V

# family, model -> priority (E7e is 55.11; higher runs first)
JOBS = {("e7", "qwen"): 55.10, ("e4bc", "qwen"): 55.099, ("e4bc", "llama"): 55.098, ("e6", "qwen"): 55.097,
        ("e6", "llama"): 55.096, ("e4dc", "qwen"): 55.095, ("e4dc", "llama"): 55.094}
DEPS = dict(e7=["explore_e7d_qwen"], e4bc=["explore_e4b", "explore_e4c"], e6=["explore_e6_score_{m}"],
            e4dc=["explore_e4d_{m}"])
CODE = ["src/explore_e8_decode.py", "src/explore_e4f.py", "src/explore_e4e.py", "src/explore_e4d.py",
        "src/explore_e4c.py", "src/explore_e4b.py", "src/explore_e6.py", "src/explore_e6_score.py",
        "src/explore_e7_patch.py", "src/explore_e7b.py", "src/explore_e7c.py", "src/explore_e7d.py",
        "src/explore_e4_ka.py", "src/explore_e14_lib.py", "src/explore_items.py", "src/common.py", "src/gpulock.py",
        "src/b8p0_lib.py", "src/b8p0_gen.py", "src/b8p0_build.py", "src/b8p0_gate.py", "src/b8p0_wording.py",
        "src/b8p0_score.py", "src/b8p0_format.py", "src/b8p0_sandbox.py", "src/prompts_b8p0.py",
        "src/analyze_b8p0.py", "src/task_allocation.py", "scripts/tci_fixed.py", "scripts/tci_3way.py",
        "scripts/qr_coverage_w3.py"]
DATA = ["data/explore/items_hep.json", "data/explore/pool.json", "data/b8p0/wordings_final.json",
        "data/b8p0/wording_blind_sheet.json", "data/b8p0/wording_blind_answers_r1.json",
        "data/b8p0/wording_blind_answers_r2.json", "data/b8p0/wording_blind_answers_r3.json"]
E6_EXTRA = ["results/explore_e6_funnel.json"]
E4F_SAMPLE_S, E4F_LOAD_S = 230.3, 68          # queue/done/explore_e4f_llama_sample: 200 batch-1 rows, load included
E7_FE = 1 + (25 + 16) / 36                    # E7c's forwards per (task, wording): one full + restarts from 10 and 19


def j(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return json.load(f)


def seconds(family, model, units):
    """-> (projected wall seconds, basis)."""
    rows = V.planned_rows(units)
    if family == "e4dc":
        return rows / 200 * E4F_SAMPLE_S, f"E4f's measured {E4F_SAMPLE_S} s per 200 batch-1 rows"
    if family == "e7":
        m = j("results/explore_e7c_qwen.json")["meta"]
        fwd = m["seconds"] / (m["n_test_tasks_done"] * 3) / E7_FE
        return (E4F_LOAD_S + 2 * len(units) * fwd + len(units) * 1.0,
                f"{2 * len(units)} 13-row forwards at {fwd:.1f} s (E7c's measured job) + 1 s/unit decode (UNVERIFIED)")
    if family == "e4bc":
        b, c = (j(f"results/explore_e4{x}_{model}.meta.json") for x in "bc")
        per_b, per_c = b["seconds"] / b["n_tasks_done"], c["seconds"] / c["n_tasks_done"]
        n_b = sum(len(u["toks"]) == 18 for u in units)
        return (E4F_LOAD_S + 2 * (n_b * per_b + (len(units) - n_b) * per_c) + 2.0 * len(units),
                f"2 scorings per task at E4b's {per_b:.1f} and E4c's {per_c:.1f} s/task + 2 s/unit decode (UNVERIFIED)")
    m = j(f"results/explore_e6_score_{model}.meta.json")
    per = m["minutes"] * 60 / m["n_tasks_done"]
    return (E4F_LOAD_S + 2 * len(units) / 2 * per + 1.0 * len(units),
            f"2 scorings per task at E6's {per:.1f} s/task + 1 s/unit decode (UNVERIFIED)")


def sha(rel):
    with open(os.path.join(ROOT, rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def pins(family, model):
    out = CODE + DATA + [os.path.relpath(p, ROOT) for p in V.prior_files(family, model)]
    if family == "e6":
        out += E6_EXTRA + [os.path.relpath(V.E6.items_path(model), ROOT)]
    return out


def card():
    s = open(os.path.join(ROOT, "EXPLORE_CARDS.md")).read()
    sec = re.search(r"(?ms)^## EXPLORE E9: readout decode-check batch.*?(?=^## |\Z)", s).group(0)
    rule = re.search(r"(?m)^- \*\*Pass rule.*$", sec).group(0)
    return " ".join(sec.split()), " ".join(rule.lstrip("- ").split())


def main(argv=None):
    project = "--project" in (sys.argv[1:] if argv is None else argv)
    text, rule = card()
    proj, specs = {}, []
    for (family, model), priority in JOBS.items():
        tok = L.load_tokenizer(model)
        if family == "e6":
            V.pad_like_e6(tok)
        units = V.build_units(family, model, tok)
        V.check_tokens(units, V.prior_table(family, model))
        s, basis = seconds(family, model, units)
        jid = f"explore_e8_{family}_{model}"
        proj[jid] = dict(rows=V.planned_rows(units), seconds=round(s), est_min=math.ceil(s / 60), basis=basis)
        specs.append((family, model, priority, jid))
    proj["total"] = dict(rows=sum(v["rows"] for v in proj.values()),
                         seconds=sum(v["seconds"] for v in proj.values()),
                         est_min=sum(v["est_min"] for v in proj.values()))
    print(json.dumps(proj, indent=1))
    if project:
        return
    loaded = {os.path.relpath(m.__file__, ROOT) for m in list(sys.modules.values())
              if getattr(m, "__file__", None) and os.path.abspath(m.__file__).startswith(ROOT + os.sep)
              and ".venv" not in m.__file__ and os.path.isfile(m.__file__)}
    missing = loaded - set(CODE) - {os.path.relpath(os.path.abspath(__file__), ROOT)}
    assert not missing, ("imported but not pinned", missing)
    for family, model, priority, jid in specs:
        for d in ("pending", "running", "done", "failed", "skipped"):
            assert not os.path.exists(os.path.join(ROOT, "queue", d, jid + ".json")), f"{jid} already in queue/{d}"
        out = [f"results/{jid}.json", f"results/{jid}.csv"]
        for f in out:
            assert not os.path.exists(os.path.join(ROOT, f)), f"{f} exists"
        deps = [d.format(m=model) for d in DEPS[family]]
        for d in deps:
            assert os.path.exists(os.path.join(ROOT, "queue", "done", d + ".json")), ("dependency not done", d)
        p = proj[jid]
        spec = dict(
            id=jid, priority=priority, deps=deps, log=f"results/{jid}.log", est_min=p["est_min"], gpu=True,
            cmd=" && ".join([f'(echo "{sha(f)}  {f}" | shasum -a 256 -c || exit 1)' for f in pins(family, model)] +
                            [f".venv/bin/python -B src/explore_e8_decode.py score --family {family} --model {model}"]),
            expect=out, outputs=[], metrics_file=out[0],
            decision_rule=f"EXPLORE_CARDS.md 'EXPLORE E9: readout decode-check batch', sample {family} {model}. {rule}",
            added=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)",
            notes=["HELD: main moves it to pending/ after G3. EXPLORE rung 0: no prereg. The log holds progress only.",
                   "CARD: " + text,
                   f"est: {p['seconds']} s = {p['est_min']} min for {p['rows']} rows; {p['basis']}. CAP: no new unit "
                   f"after {V.CAP_S[family] // 60} in-job min.",
                   "A job that stops at a gate writes no CSV. A job that dies after its CSV: src/explore_e8_decode.py "
                   f"analyze --family {family} --model {model} (CPU)."])
        path = os.path.join(ROOT, "queue", "held", jid + ".json")
        with open(path + ".tmp", "w") as f:
            json.dump(spec, f, indent=1)
            f.write("\n")
        os.replace(path + ".tmp", path)
        print(sha(os.path.relpath(path, ROOT)), path)
    for f in ["src/explore_e8_decode.py", "tests/test_explore_e8_decode.py", "scripts/explore_e8_specs.py",
              "EXPLORE_CARDS.md"]:
        print(sha(f), f)


if __name__ == "__main__":
    main()
