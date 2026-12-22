"""Write the B8'-0 job specs to queue/held/ with sha pins of the current files (re-run after any G3 change).

  .venv/bin/python scripts/b8p0_specs.py
"""
import hashlib, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADDED = "2026-12-22T01:52:00"
PINNED = ["PREREG_B8P0_OWNTURN.md", "REASONS_B8P0_OWNTURN.md", "src/prompts_b8p0.py", "src/b8p0_lib.py",
          "src/b8p0_gate.py", "src/b8p0_sandbox.py", "src/b8p0_format.py", "src/b8p0_wording.py", "src/b8p0_smoke.py", "src/b8p0_build.py", "src/b8p0_gen.py", "src/b8p0_score.py", "src/analyze_b8p0.py",
          "src/common.py", "src/gpulock.py"]
C = "__STAGE_A_COMMIT__"
RULE = ("PREREG_B8P0_OWNTURN.md (frozen; Amendments 1-3 + A3 note, sha c2ba05cb; rung 0). Stage A: readable = H(4) >= 0.10 under LD and ld_cc; keep the S with "
        "the largest min over models of H(4); go iff both models readable, else stop 'unreadable' (the one redesign). Main, in BOTH "
        "models: PROMOTE = readable, delta_self >= 0.10, 95% CI of delta_self above 0, 95% CI of delta_merged above 0; DROP = "
        "readable and upper end of the 90% CI < 0.10 for delta_self and delta_pooled; OTHERWISE = anything else, incl. LD / "
        "ld_cc disagreement. No main-grid cell is built or scored before the stage A log is committed. THIS JOB: ")
RELEASE = "HELD: main moves it to pending/ after G3."
NEED_SHA = (f"HELD: before release, replace {C} in cmd with the sha of the commit that holds results/b8p0_stage_a_log.json "
            "(git log -1 --format=%H -- results/b8p0_stage_a_log.json). The code refuses the placeholder.")


def pins():
    out = []
    for f in PINNED:
        with open(os.path.join(ROOT, f), "rb") as fh:
            h = hashlib.sha256(fh.read()).hexdigest()
        out.append(f'(echo "{h}  {f}" | shasum -a 256 -c || exit 1)')
    return " && ".join(out)


def spec(jid, prio, deps, run, est, gpu, expect, what, notes, outputs=(), metrics=None):
    j = dict(id=jid, priority=prio, deps=deps, cmd=f"{pins()} && {run}", log=f"results/{jid}.log", est_min=est, gpu=gpu,
             expect=expect, outputs=list(outputs), decision_rule=RULE + what, added=ADDED, added_by="sonnet (spec only)",
             notes=notes)
    if metrics:
        j["metrics_file"] = metrics
    if any(os.path.exists(os.path.join(ROOT, "queue", s, jid + ".json"))
           for s in ("pending", "running", "done", "failed", "skipped")):
        print(f"{jid}: already released; its held spec is not rewritten")
        return j
    with open(os.path.join(ROOT, "queue", "held", jid + ".json"), "w") as fh:
        json.dump(j, fh, indent=2)
        fh.write("\n")
    return j


def rates():
    """Measured rates from the smoke job, or None."""
    out = {}
    for m in ("qwen", "llama"):
        p = os.path.join(ROOT, "results", f"b8p0_rates_{m}.json")
        if not os.path.exists(p):
            return None
        with open(p) as fh:
            out[m] = json.load(fh)
    return out


def estimates():
    """est_min per job. Planning figures until the smoke job has run; re-run this script afterwards (main does)."""
    r = rates()
    e = {}
    for m in ("qwen", "llama"):
        if r:
            gen, score, resid, verd = (r[m][k] for k in ("sec_per_generation", "sec_per_scored_prompt",
                                                          "sec_per_resid_prompt", "sec_per_verdict"))
            src = f"measured (results/b8p0_rates_{m}.json)"
        else:
            gen, score, resid, verd = 1.5, 350 / 740, 1.0, 1.5
            src = "planning figures (1.5 s/generation, 350 tok at 740 tok/s), UNVERIFIED" + (
                "; Llama assumed = Qwen 8B" if m == "llama" else "")
        up = lambda sec: int(sec / 60) + 2          # + about a minute of model load
        e[m] = dict(src=src, gen_s=gen, stageA_score=up(2400 * score), main_gen=up(356 * gen),
                    score=up(26400 * score), format=up(1600 * score), floor=up(1200 * resid), verdicts=up(1920 * verd))
    # worst case: every task, three S, both models, plus about 30 min of CPU eligibility
    e["stageA_gen"] = int(376 * 3 * (e["qwen"]["gen_s"] + e["llama"]["gen_s"]) / 60) + 50
    return e


def main():
    py = ".venv/bin/python"
    out, e = [], estimates()
    smoke = f"{py} src/b8p0_smoke.py --model qwen && {py} src/b8p0_smoke.py --model llama"
    out.append(spec("b8p0_smoke", 75, [], smoke, 10,
        True, ["results/b8p0_rates_qwen.json", "results/b8p0_rates_llama.json"],
        "rate and plumbing probe on 5 tasks, user-turn cells only, no own-turn render, no logit or text kept. No verdict.",
        [RELEASE, "Each model stops at twice its 5 min estimate (UNVERIFIED).",
         "AFTER it, main re-runs scripts/b8p0_specs.py to replace the stage A and main-grid est_min with the measured rates "
         "(it rewrites only held specs that are not yet released)."]))
    out.append(spec("b8p0_smoke2", 75, [], smoke, 10, True,
        ["results/b8p0_rates_qwen.json", "results/b8p0_rates_llama.json"],
        "re-run of the smoke probe after the one-sentence T change (PINS_B8P0.md). Pass: block_fallbacks <= 1 of 5 in EACH "
        "model (results/b8p0_rates_<model>.json). No verdict.",
        [RELEASE, "Main reads block_fallbacks before releasing b8p0_stageA_gen: the exit code does not test the pass rule.",
         "Each model stops at twice its 5 min estimate (UNVERIFIED)."]))
    out.append(spec("b8p0_smoke3", 75, ["b8p0_format_diag2"], smoke, 10, True,
        ["results/b8p0_rates_qwen.json", "results/b8p0_rates_llama.json"],
        "re-run of the smoke probe under the reply-format rule (PINS_B8P0.md). Pass: block_fallbacks (now INELIGIBLE replies: "
        "neither one fenced block nor a bare solution, or at the token cap) <= 1 of 5 in EACH model "
        "(results/b8p0_rates_<model>.json). No verdict.",
        [RELEASE, "Main reads block_fallbacks before releasing b8p0_stageA_gen: the exit code does not test the pass rule.",
         "Each model stops at twice its 5 min estimate (UNVERIFIED).",
         "Waits for b8p0_format_diag2 (the confirmation diagnostic finishes first); if that job fails, the runner skips "
         "smoke3 and every job after it."]))
    out.append(spec("b8p0_stageA_gen", 74, ["b8p0_smoke3"], f"{py} src/b8p0_gen.py stage-a", e["stageA_gen"], True, ["data/b8p0/bank_stageA.json"],
        "wording gate (A3 item 3) first; then generate from exactly [S, T] under three S in blocks of 40 and build the 20-task calibration bank. No scores.",
        [RELEASE, "Release ONLY after the wording read: (1) THREE independent blind readers each get data/b8p0/wording_blind_sheet.json "
         "only and write wording_blind_answers_r1.json, _r2.json, _r3.json; commit all three; (2) .venv/bin/python src/b8p0_build.py wordings; commit "
         "wordings_final.json. The job refuses otherwise (and a refusal skips every dependent job).",
         "est: worst case 376 tasks x 3 S x 2 models plus reloads and CPU eligibility. Rates: " + e["qwen"]["src"] + ".",
         "Fails (SystemExit) if 378 tasks give < 20 calibration tasks."],
        outputs=["data/b8p0/gen/stageA_*.jsonl", "data/b8p0/eligible_stageA.json"]))
    for m in ("qwen", "llama"):
        out.append(spec(f"b8p0_stageA_score_{m}", {"qwen": 73, "llama": 72}[m], ["b8p0_stageA_gen"], f"{py} src/b8p0_score.py stage-a --model {m}", e[m]["stageA_score"],
            True, [f"results/behavior_b8p0_stageA_{m}.csv"], "2,400 user-turn self-source prompts; nothing printed.",
            [RELEASE, "est: 2,400 prompts; " + e[m]["src"] + "."]))
    out.append(spec("b8p0_stageA_log", 71, ["b8p0_stageA_score_qwen", "b8p0_stageA_score_llama"],
        f"{py} src/analyze_b8p0.py stage-a", 1, False, ["results/b8p0_stage_a_log.json"],
        "write the stage A log (version, H, s, N target, go). The runner's job commit is the stage A commit.", [RELEASE],
        metrics="results/b8p0_stage_a_log.json"))
    for m in ("qwen", "llama"):
        out.append(spec(f"b8p0_main_gen_{m}", 57, ["b8p0_stageA_log"],
            f"{py} src/b8p0_gen.py main --model {m} --stage-a-commit {C}", e[m]["main_gen"], True, [f"data/b8p0/gen/main_{m}_*.jsonl"],
            "generate the 356 non-calibration tasks under the kept S.",
            [NEED_SHA, "est: 356 generations; " + e[m]["src"] + "."]))
    out.append(spec("b8p0_main_build", 57, ["b8p0_main_gen_qwen", "b8p0_main_gen_llama"],
        f"{py} src/b8p0_build.py main --stage-a-commit {C}", 25, False, ["data/b8p0/eligible_main.json"],
        "eligibility, bug specs, blind packet (data/b8p0/blind_packet.json).",
        [NEED_SHA, "AFTER it: a blind reader with no access to the design answers data/b8p0/blind_packet.json into "
         "data/b8p0/blind_answers.json ({task_id: yes|no|unclear}). If replacements need reading, re-run "
         "src/b8p0_build.py main by hand (CPU) until it reports status=built, before releasing b8p0_main_bank."],
        outputs=["data/b8p0/blind_packet.json"]))
    out.append(spec("b8p0_main_bank", 57, ["b8p0_main_build"],
        f"{py} src/b8p0_build.py main --stage-a-commit {C} --require-final", 3, False,
        ["data/b8p0/bank_main.json", "data/b8p0/bank_main.sha256"], "apply the blind rule, write the main bank and its sha256.",
        [NEED_SHA, "Release ONLY after blind_answers.json is complete: a failure here skips every dependent job.",
         "Stops if fewer than 40 eligible tasks (amend: add HumanEval+)."], outputs=["data/b8p0/blind_answers.json"]))
    for m in ("qwen", "llama"):
        out.append(spec(f"b8p0_format_{m}", 57, ["b8p0_main_bank"],
            f"{py} src/b8p0_score.py format --model {m} --stage-a-commit {C}", e[m]["format"], True,
            [f"results/behavior_b8p0_format_{m}.csv"], "format control (descriptive); refuses without the blind label read.",
            [NEED_SHA, "Release ONLY after data/b8p0/format_blind_answers.json (fresh reader, format_blind_sheet.json only) is "
             "committed; if it disagrees with the key on any item, also a second fresh reader's "
             "format_blind_answers_r2.json. The code refuses below 38/40 for any required reader. Nothing depends on this job. Run it before b8p0_analyze."]))
    for m in ("qwen", "llama"):
        rate = " Rates: " + e[m]["src"] + "."
        out.append(spec(f"b8p0_score_{m}", 56, ["b8p0_main_bank"],
            f"{py} src/b8p0_score.py main --model {m} --stage-a-commit {C}", e[m]["score"], True, [f"results/behavior_b8p0_main_{m}.csv"],
            "main grid, merged arm, natural failures. Nothing printed.",
            [NEED_SHA, "est at N = 120 (26,400 prompts); scales with N." + rate,
             "First 100 prompts are timed; the job stops above 2 x that estimate (resumable)."]))
        out.append(spec(f"b8p0_floor_{m}", 56, [f"b8p0_score_{m}"],
            f"{py} src/b8p0_score.py floor --model {m} --stage-a-commit {C}", e[m]["floor"], True,
            [f"results/behavior_b8p0_floor_{m}.csv", f"results/b8p0_resid_{m}.pt"],
            "layout noise floor (wording 11, bs 1, unpadded) and residuals.",
            [NEED_SHA, "est: 1,200 bs-1 forwards." + rate]))
        out.append(spec(f"b8p0_verdicts_{m}", 56, [f"b8p0_score_{m}"],
            f"{py} src/b8p0_score.py verdicts --model {m} --stage-a-commit {C}", e[m]["verdicts"], True,
            [f"results/behavior_b8p0_verdicts_{m}.csv"], "generated verdicts, wordings 11-12, 8 new tokens (descriptive).",
            [NEED_SHA, "est: 1,920 generations. If the stage is stopped, re-run with --wordings 11 (R§6)." + rate]))
    out.append(spec("b8p0_analyze", 56, [f"b8p0_{k}_{m}" for k in ("score", "floor", "verdicts") for m in ("qwen", "llama")],
        f"{py} src/analyze_b8p0.py main --stage-a-commit {C}", 5, False, ["results/analysis_b8p0.json"],
        "apply the decision table; one look.", [NEED_SHA], metrics="results/analysis_b8p0.json"))
    for j in out:
        print(f"{j['id']:26s} prio {j['priority']} est {j['est_min']}")
    print(f"total {sum(j['est_min'] for j in out)} min = {sum(j['est_min'] for j in out) / 60:.1f} Mac-h")


if __name__ == "__main__":
    main()
