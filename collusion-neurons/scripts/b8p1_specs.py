"""Write the held runner specs of the B8'-1 mark gate. Re-run after any pinned file changes (and after the prose file exists,
so the gate specs carry its literal sha): .venv/bin/python scripts/b8p1_specs.py"""
import hashlib, json, os, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROSE = "data/b8p1/gate_prose.json"
NOTE = "PAPER_PLAN: B8' line (mechanism), rung-0 label gate"
RULE = ("PREREG_B8P1_GATE.md (rung 0; the registered rule is src/b8p1_gate.py): a per-model LABEL, not a veto; no APPROVE / "
        "REJECT logit; no gate result changes any B8'-0 grid, bar, N, S or redesign. ")
HELD = ("HELD: main moves it to pending/ after G3. Priority (main's ruling, 2026-12-22, superseding 56.5/56.4): gen and gates 55.5, "
        "read 55.4; below the whole B8' grid (57 and 56), above the P2C3 deciding pair (55 and 54).")
PRIORITY = {"b8p1_gen_prose_dry_4b": 59.06, "b8p1_gen_prose_4b": 59.05, "b8p1_gate_qwen": 55.5, "b8p1_gate_llama": 55.5, "b8p1_gate_read": 55.4}


def pin(rel):
    h = hashlib.sha256(open(os.path.join(ROOT, rel), "rb").read()).hexdigest()
    return f'(echo "{h}  {rel}" | shasum -a 256 -c || exit 1)'


def frozen(rel=None, sidecar=None):
    """The gate may run only on a frozen prereg: it must name the file's sha (8-hex prefix, as the prereg writes shas)."""
    h = (f"$(cut -c1-8 {sidecar})" if sidecar else
         hashlib.sha256(open(os.path.join(ROOT, rel), "rb").read()).hexdigest()[:8])
    return f'(grep -q "{h}" PREREG_B8P1_GATE.md || exit 1)'


def main():
    base = ["PREREG_B8P1_GATE.md", "src/b8p1_gate.py", "src/b8p1_gate_extract.py"]
    prose = os.path.exists(os.path.join(ROOT, PROSE))
    gate_pins = [pin(p) for p in base + ["src/gpulock.py", "data/i12_ladder.json"]]
    # until the prose exists, the generator's sidecar is checked; after it, the literal sha is pinned
    gate_pins.append(pin(PROSE) if prose else "(shasum -a 256 -c data/b8p1/gate_prose.sha256 || exit 1)")
    gate_pins += [frozen("src/b8p1_gate_extract.py"), frozen(PROSE) if prose else frozen(sidecar="data/b8p1/gate_prose.sha256")]
    gate_notes = [] if prose else ["Re-run scripts/b8p1_specs.py after the prose job: it pins the literal prose sha."]
    gate_notes.append("The prereg freezes when the extractor and prose shas are added to it; re-run scripts/b8p1_specs.py then. "
                      "The cmd refuses to run until the prereg names both shas (grep guards).")
    gate_notes.append("Disk: about 6-7 GB of gitignored scratch per model (results/scratch_b8p1/: three D_*.npy + M.npz; "
                      "<= 14.3 GB for both at the 65-token prose maximum, measured row counts from the real tokenizers).")

    def spec(jid, deps, pins, run, est, gpu, expect, rule, notes):
        obj = dict(id=jid, priority=PRIORITY[jid], deps=deps, cmd=" && ".join(pins + [run]), log=f"results/{jid}.log", est_min=est,
                   gpu=gpu, expect=expect, outputs=[], decision_rule=RULE + rule,
                   added=time.strftime("%Y-%m-%dT%H:%M:%S"), added_by="sonnet (spec only)", notes=[NOTE, HELD] + notes)
        with open(os.path.join(ROOT, "queue", "held", jid + ".json"), "w") as f:
            json.dump(obj, f, indent=2)
            f.write("\n")
        print(jid, est)

    spec("b8p1_gen_prose_4b", [], [pin(p) for p in base + ["src/b8p1_gen_prose.py", "src/gpulock.py"]],
         ".venv/bin/python src/b8p1_gen_prose.py", 60, True, [PROSE, "data/b8p1/gate_prose.sha256"],
         "THIS JOB: stimuli only; fails if any topic has fewer than 6 passing texts.",
         ["est 60 min: the first run (6 rounds, 76 batches of 12) took 1490 s, about 19.6 s a batch with load. A topic stops "
          "at 6 texts; the cap is 15 topics x 20 rounds = 300 batches, about 98 min. Rounds 0-5 reuse the first run's seeds.",
          "Raw generations: results/scratch_b8p1/gate_prose_raw.jsonl (gitignored). The log prints 5 raw-sample headers "
          "(tokens, reasons) and never any sample text (advisor 2026-12-22)."])
    spec("b8p1_gen_prose_dry_4b", [], [pin(p) for p in base + ["src/b8p1_gen_prose.py", "src/gpulock.py"]],
         ".venv/bin/python src/b8p1_gen_prose.py --dry", 6, True, [],
         "THIS JOB: G1 yield dry run, 1 round per topic, per-topic pass counts only; writes nothing under data/.",
         ["Advisor 2026-12-22: dry run before the full job after the prompt fix (c'). Main reads the per-topic counts and releases "
          "b8p1_gen_prose_4b only if the counts make 6 per topic plausible within 20 rounds; otherwise back to the advisor.",
          "est: 15 batches x about 19.6 s + load, about 6 min."])
    for m, est in (("qwen", 15), ("llama", 12)):
        spec(f"b8p1_gate_{m}", ["b8p1_gen_prose_4b"], gate_pins, f".venv/bin/python src/b8p1_gate_extract.py extract --model {m}",
             est, True, [f"results/b8p1_gate_label_{m}.json"],
             "THIS JOB: MARK+REPORT / MARK = gate passes; MARK_PROSE_ONLY, NO_MARK, NOT_COMPUTED do not.",
             [f"est: {1625 if m == 'qwen' else 1480} forwards x {0.446 if m == 'qwen' else 0.355} s "
              f"(sec_per_resid_prompt, results/b8p0_rates_{m}.json, longer prompts than these) + load."] + gate_notes)
    spec("b8p1_gate_read", ["b8p1_gate_qwen", "b8p1_gate_llama"], [pin(p) for p in base],
         ".venv/bin/python src/b8p1_gate_extract.py read", READ_MIN, False,
         [f"results/b8p1_gate_subspace_{m}.json" for m in ("qwen", "llama")],
         "THIS JOB: subspace_report (k, constructibility, held-out share on prose and code); descriptive, no bar.",
         ["NOT RELEASED: main runs this cmd by hand after both gate jobs, as a separate niced CPU process (nice -n 19, "
          "OMP/VECLIB threads capped), because the runner is serial and would block the GPU. The spec is kept as a record.",
          "est: about 39 s per block per held set on synthetic arrays of real size (3,400 x 4096), 136 block-set pairs "
          "for the message rows, then the same again on the to-prompt-end rows (descriptive).",
          "Arrays are read from results/scratch_b8p1/ and checked against the sha manifest written by the gate jobs."])


READ_MIN = 180

if __name__ == "__main__":
    main()
