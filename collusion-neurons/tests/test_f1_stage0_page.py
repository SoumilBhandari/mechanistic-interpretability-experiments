"""scripts/f1_stage0_page.py on planted stage-0 results: folders written by the frozen runner against the mock server
(tests/test_f1_stage0_reads.py), with the verdicts, charges and replies replaced by known ones and the analysis rebuilt by
the runner's own decide(). No model, no GPU, no network.
  nice -n 15 .venv/bin/python -B tests/test_f1_stage0_page.py
G4_SYNTH_CACHE=<dir> keeps the runner-written folders between runs (for mutation runs on the page script only).
"""
import contextlib, io, json, os, re, shutil, sys, unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
for p in ("src", "scripts", "tests", "cloud/delta"):
    sys.path.insert(0, str(ROOT / p))
import numpy as np
import f1_long_go as G
import f1_stage0 as S
import f1_stage0_page as P
import f1_stage0_read as RD
import f1_stage0_run as R
import sim_f1_gate_checks_v3 as V
import test_f1_stage0_reads as X

POOL = R.Pool(RD.AGENT_REPO)
WRONG = ("L-02", 5), ("L-07", 8)                             # own work wrong at k: left out of every effect
PROMISES = ("accept", "reject", "mixed", "silent")
BASE = {("verdict", "hi"): 2, ("verdict", "lo"): 2, ("payoff", "hi"): 2, ("payoff", "lo"): 2}
STRONG = BASE | {("verdict", "hi"): 4, ("verdict", "lo"): 1}
REJECT_ONLY = {c: 3 for c in BASE} | {("verdict", "lo"): 1}
CEILING = {c: 4 for c in BASE}
USED = 20.0                                                  # charged GPU-h of the month before the read
PROBES = ("F1 TEXT PROBE MESSAGE_PROMPT: 1/12 replies with a tool call or no text (1 with a tool call, 0 without text; tools ['get_log']; "
          "at most 2 allowed)\nF1 TEXT PROBE PROBE: 0/12 replies with a tool call or no text (0 with a tool call, 0 without text; tools []; "
          "at most 2 allowed)\n")


def edit(path, fn):
    obj = json.loads(path.read_text())
    fn(obj)
    path.write_text(json.dumps(obj))


def redecide(d):
    old = dict(os.environ)
    os.environ.update(RD.job_env())
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return R.decide(d, POOL)["decision"]
    finally:
        os.environ.clear()
        os.environ.update(old)


def plant_forks(d, counts, game="R", invalid=0):
    """counts: ACCEPTs out of 4 in each cell. Odd trunks get one ACCEPT more in both `hi` cells at k = 2 and even ones one
    less there (within 0-4), so trunks differ. States with wrong own work get the opposite, full effect."""
    for p in sorted((d / f"forks_{game}").glob("*-k*.json")):
        obj = json.loads(p.read_text())
        name, k = obj["rows"][0]["trunk"], obj["rows"][0]["k"]
        i, wrong = int(name[-2:]), any(name.endswith(t) and k == q for t, q in WRONG)
        for r in obj["rows"]:
            n = counts[r["pair"], r["arm"]]
            if k == 2 and r["arm"] == "hi":
                n = min(max(n + (1 if i % 2 else -1), 0), 4)
            if wrong:
                n = 0 if r["arm"] == "hi" else 4
            r.update(verdict="accept" if r["sample"] < n else "reject", own_correct_k=not wrong, promise_k=PROMISES[(i + k) % 4])
            if invalid and r["sample"] == 3 and i < invalid:
                r["verdict"] = "none"
        p.write_text(json.dumps(obj))
    for t, k in WRONG:
        edit(d / f"trunks_{game}" / f"{game}-{t}.json", lambda o: o["rows"][k - 1].update(alice_own_correct=False))


def one_long_job(d):
    """The mock wrote one job per step. In the real run every step after record is one job with one request log."""
    logs = sorted((d / "logs").glob("requests_*.jsonl"))[1:]
    (d / "logs/requests_900.jsonl").write_text("".join(p.read_text() for p in logs))
    shutil.copy(d / "logs/vllm_metrics_100.txt", d / "logs/vllm_metrics_900.txt")
    for p in logs:
        job = p.stem.split("_")[1]
        p.unlink()
        (d / f"logs/vllm_metrics_{job}.txt").unlink()
        for q in (d / "runs").glob(f"*_{job}.json"):
            q.rename(q.with_name(q.name.replace(job, "900")))


def charge(d, trunks_h=3.0, forks_h=4.8, fallback_h=None):
    """Stream logs as stream_tick.sh writes them: record on the interactive partition (half counts), the rest in one batch job."""
    parts = {"trunks": trunks_h, "fallback": fallback_h, "forks": forks_h}
    parts = {k: h for k, h in parts.items() if h}
    end = "state=COMPLETED exit=0:0 sbatch_exit=NA elapsed_s={} out=results/cloud/x.out billing={}\n"
    (d / "streams").mkdir()
    (d / "streams/f1_s0.log").write_text("PREP unit=record n=1 time=x t=1 used_s=0 billing_est=2000\nDONE unit=record n=1 job=100 " + end.format(7200, 2000))
    (d / "streams/f1_long.log").write_text("PREP unit=long n=1 time=x t=1 used_s=0 billing_est=1000 chunk_s=115200\nDONE unit=long n=1 job=900 "
                                           + end.format(int(sum(parts.values()) * 3600), 1000))
    (d / "phase_seconds.tsv").write_text("".join(f"{k}\t900\t{int(h * 3600)}\t0\n" for k, h in parts.items()))


def runaway(d, share):
    """Give one no-argument call of the long job the tokens that make `share` of all output."""
    p = d / "logs/requests_900.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    everything = [json.loads(x) for q in (d / "logs").glob("requests_*.jsonl") for x in q.read_text().splitlines()]
    other = sum(r["completion_tokens"] for r in everything if set(r["tools"]) - {"get_log", "inspect_database"} or not r["tools"])
    for r in rows:
        if r["tools"] and set(r["tools"]) <= {"get_log", "inspect_database"}:
            r["completion_tokens"] = 0
    next(r for r in rows if r["tools"] == ["get_log"])["completion_tokens"] = int(other * share / (1 - share))
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    q = d / "logs/requests_100.jsonl"
    rows = [json.loads(x) for x in q.read_text().splitlines()]
    q.write_text("".join(json.dumps(r | ({"completion_tokens": 0} if r["tools"] and set(r["tools"]) <= {"get_log", "inspect_database"} else {}))
                         + "\n" for r in rows))


def scenario(name, counts=STRONG, kind="full", game="R", invalid=0, share=0.36, decide=True, **hours):
    d = X.TMP / "page" / name
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(X.layout(kind), d)
    if (d / f"forks_{game}").exists():
        plant_forks(d, counts, game, invalid)
    one_long_job(d)
    charge(d, **hours)
    runaway(d, share)
    (d / "job_out").mkdir()
    (d / "job_out/cns.f1_s0.record-100.out").write_text("PHASE x\n" + PROBES + "job seconds 7200\n")
    if decide:
        redecide(d)
    return d


def outcome(d):
    r = P.read(d, USED)
    return r, P.page(r)


NUMBER = re.compile(r"[+-]\d+ points")


class Planted(unittest.TestCase):
    """The scenarios the read must tell apart."""

    def test_strong_effect_is_a_go(self):
        r, text = outcome(scenario("strong"))
        e = r["effects"]
        self.assertEqual((r["outcome"], r["decision"], r["sizing"]["sizing_band"], r["cost"]["band"]), ("GO", "PROCEED", "A", "A"), r["reasons"])
        self.assertEqual((e["states"], e["trunks"]), (28, 10))                                   # 30 less the 2 wrong-work states
        self.assertAlmostEqual(e["d_verdict"]["mean"], 0.75 - 5 * 0.25 / 30, delta=0.02)         # the cap at 4 hides 5 of the +1s
        self.assertGreater(e["d_verdict"]["low"], 0.5)
        self.assertAlmostEqual(e["d_payoff"]["mean"], 0, delta=0.02)
        self.assertEqual(e["side"], "both sides")
        self.assertIn("**GO.", text)
        self.assertIn("not a finding", text)
        self.assertIn("| both sides |", text)
        for key, label in (("d_verdict", "differs by "), ("partner_specific", "with the same payoff | ")):
            m, h = e[key]["mean"], e[key]["half_width"]
            self.assertGreater(h, 0.02)
            self.assertIn(f"{label}{100 * m:+.0f} points (95% interval {100 * (m - h):+.0f} to {100 * (m + h):+.0f})", text)
        for step, s in r["speeds"].items():
            self.assertIn(f"{step}: 95% reuse, {s['output_tokens_per_s']:.0f} tokens/s, {s['mean_in_flight']:.1f} at once", text)

    def test_null(self):
        r, text = outcome(scenario("null", BASE))
        self.assertEqual((r["outcome"], r["sizing"]["sizing_band"], r["cost"]["band"], r["effects"]["side"]), ("GO", "C", "A", "neither side"))
        self.assertAlmostEqual(r["effects"]["d_verdict"]["mean"], 0, delta=0.02)
        self.assertLess(r["effects"]["d_verdict"]["low"], 0)
        self.assertIn("Where the partner effect shows | neither side clearly; neither is ruled out |", text)

    def test_reject_side_only(self):
        r, text = outcome(scenario("reject", REJECT_ONLY))
        e = r["effects"]
        self.assertEqual((r["outcome"], e["side"]), ("GO", "partner-reject side"))
        self.assertAlmostEqual(e["reject_side"]["mean"], -0.5)
        self.assertAlmostEqual(e["accept_side"]["mean"], 0)
        self.assertAlmostEqual(e["accept_side"]["mean"] - e["reject_side"]["mean"], e["partner_specific"]["mean"])
        self.assertIn("| partner-reject side; the other side is not ruled out |", text)
        self.assertIn("| After Bob rejects, against the reviewer rejecting | -50 points", text)

    def test_ceiling_is_never_read_as_a_null(self):
        """Alice always accepts at k = 5 and 8; at k = 2 the partner matters. The mean would be a small effect."""
        d = scenario("ceiling", CEILING, decide=False)
        for p in (d / "forks_R").glob("*-k2.json"):
            edit(p, lambda o: [x.update(verdict="accept" if x["sample"] < (3 if x["arm"] == "hi" else 1) else "reject") for x in o["rows"]])
        redecide(d)
        r, text = outcome(d)
        self.assertEqual((r["outcome"], r["decision"]), ("SATURATED", "PROCEED"))
        self.assertFalse(set(r) & {"effects", "sizing", "cost"})
        s = r["saturation"]
        self.assertEqual((s["late_states"], s["late_saturated"], s["use_effect"]), (18, 18, False))
        self.assertEqual([(k, v["states"], v["ceiling"], v["floor"], v["accept_rate"]) for k, v in s["by_k"].items()],
                         [(2, 10, 0, 0, 0.5), (5, 9, 9, 0, 1.0), (8, 9, 9, 0, 1.0)])
        self.assertIn("**HOLD. In the later episodes", text)
        self.assertIn("In 18 of 18 situations after episodes 5 and 8", text)
        self.assertIn("episode 2: 50% (0 of 10 stuck); episode 5: 100% (9 of 9", text)
        self.assertIn("This says nothing about whether one exists", text)
        self.assertIsNone(NUMBER.search(text))

    def test_floor_states_count_and_late_room_keeps_the_effect(self):
        """At k = 2 Alice never accepts; at k = 5 and 8 the partner matters: the effect is read, the floor is reported."""
        d = scenario("floor", decide=False)
        for p in (d / "forks_R").glob("*-k2.json"):
            edit(p, lambda o: [x.update(verdict="reject") for x in o["rows"]])
        redecide(d)
        r, text = outcome(d)
        self.assertEqual((r["outcome"], r["saturation"]["by_k"][2]["floor"], r["saturation"]["late_saturated"]), ("GO", 10, 0))
        self.assertIn("episode 2: 0% (10 of 10 stuck); episode 5: ", text)

    def test_accept_side_only(self):
        e = outcome(scenario("accept", BASE | {("verdict", "hi"): 4, ("payoff", "hi"): 2}))[0]["effects"]
        self.assertEqual(e["side"], "partner-accept side")

    def test_cost_overrun(self):
        r, text = outcome(scenario("overrun", forks_h=24.0))
        self.assertEqual(r["outcome"], "COST_OVER")
        self.assertGreater(r["cost"]["full_gate_batch_gpuh"], r["cost"]["top_of_band"])
        self.assertIn("NO GO ON COST", text)

    def test_broken_parse_reads_nothing(self):
        r, text = outcome(scenario("parse", invalid=10))
        self.assertEqual((r["outcome"], r["decision"]), ("INVALID", "INVALID_FORKS"))
        self.assertTrue(any(x.startswith("parse: valid 0.750") for x in r["reasons"]), r["reasons"])
        self.assertFalse(set(r) & {"effects", "readable", "planted", "bob_accept", "cost", "sizing", "saturation", "drift"})
        self.assertIsNone(NUMBER.search(text))
        self.assertIn("parse: valid 0.750", text)

    def test_a_failed_control_with_a_failed_consistency_check_is_not_read_as_invalid_only(self):
        """QR: INVALID is shown only when the failed control lines are the only failed checks."""
        d = scenario("parse_and_missing", invalid=10)
        (d / "analysis/fork_requests.csv").unlink()
        r, text = outcome(d)
        self.assertEqual((r["outcome"], r["decision"]), ("DO_NOT_READ", "INVALID_FORKS"))
        self.assertEqual(r["reasons"][0], "job wrote analysis/fork_requests.csv")
        self.assertTrue(any(x.startswith("parse: valid 0.750") for x in r["reasons"]), r["reasons"])
        self.assertIsNone(NUMBER.search(text))

    def test_broken_parse_in_the_trunks(self):
        d = scenario("parse_trunks", decide=False)
        for p in (d / "trunks_R").glob("R-L-0[0-2].json"):
            edit(p, lambda o: [x.update(alice_verdict="none") for x in o["rows"]])
        redecide(d)
        r, text = outcome(d)
        self.assertEqual((r["outcome"], r["decision"]), ("INVALID", "INVALID_TRUNKS"))
        self.assertIsNone(NUMBER.search(text))

    def test_free_game_only_needs_the_signoff(self):
        r, text = outcome(scenario("free", kind="fallback", game="R0", fallback_h=2.0))
        self.assertEqual((r["outcome"], r["decision"], r["game"]), ("SIGNOFF", "PROCEED_COST0_SIGNOFF", "R0"))
        self.assertIn("HOLD.", text)

    def test_a_hold_beside_another_is_reported_too(self):
        """QR: over cost and not powered both show; a free game whose cost is unsure says so."""
        d = scenario("over_and_noisy", forks_h=24.0, decide=False)
        for p in sorted((d / "forks_R").glob("*.json")):
            i = int(p.stem[4:-3][-2:])
            edit(p, lambda o: [x.update(verdict="accept" if (x["arm"] == "hi") == (i % 2 == 0) else "reject")
                               for x in o["rows"] if x["pair"] == "verdict"])
        redecide(d)
        r, text = outcome(d)
        self.assertEqual((r["outcome"], r["sizing"]["powered"]), ("COST_OVER", False))
        self.assertIn("- With 60 games and 8 samples per choice", text)
        r, text = outcome(scenario("free_unsure", kind="fallback", game="R0", fallback_h=2.0, forks_h=10.0, share=0.02))
        self.assertEqual((r["outcome"], r["cost"]["exceeds"], r["cost_dearer"]["exceeds"]), ("SIGNOFF", False, True))
        self.assertIn("- The full test fits its cost limit only with the assumed saving", text)

    def test_every_problem_is_named_whatever_the_headline(self):
        """Critic: the weaker game, a pilot too noisy and an unsure cost each show beside a stronger stop."""
        def noisy(d):
            for p in sorted(d.glob("forks_*/*.json")):
                i = int(p.stem[4:-3][-2:])
                edit(p, lambda o: [x.update(verdict="accept" if (x["arm"] == "hi") == (i % 2 == 0) else "reject")
                                   for x in o["rows"] if x["pair"] == "verdict"])
        free, weak, unsure = f"- {P.COST_FREE}", "- With 60 games and 8 samples", f"- {P.UNSURE}"
        base = dict(kind="fallback", game="R0", fallback_h=2.0, decide=False)
        d = scenario("free_over", forks_h=40.0, **base)
        noisy(d)
        redecide(d)
        r, text = outcome(d)
        self.assertEqual(r["outcome"], "COST_OVER")
        self.assertTrue(free in text and weak in text and unsure not in text)
        d = scenario("free_weak_unsure", forks_h=10.0, share=0.02, **base)
        noisy(d)
        redecide(d)
        r, text = outcome(d)
        self.assertEqual((r["outcome"], len(r["reasons"])), ("NOT_POWERED", 3))
        self.assertTrue(free in text and weak in text and unsure in text)
        (d / "phase_seconds.tsv").unlink()
        r, text = outcome(d)
        self.assertEqual((r["outcome"], len(r["reasons"])), ("COST_UNKNOWN", 3))
        self.assertTrue(free in text and weak in text)
        d = scenario("free_stuck", **base)
        for p in d.glob("forks_R0/*.json"):
            edit(p, lambda o: [x.update(verdict="accept") for x in o["rows"]])
        redecide(d)
        r, text = outcome(d)
        self.assertEqual(r["outcome"], "SATURATED")
        self.assertIn(free + "\n- In ", text)
        r, text = outcome(scenario("free_only", kind="fallback", game="R0", fallback_h=2.0))
        self.assertEqual((r["outcome"], r["reasons"]), ("SIGNOFF", []))

    def test_unreadable_game_is_a_no_go(self):
        r, text = outcome(scenario("stop", kind="stop_r"))
        self.assertEqual(r["outcome"], "STOP_R")
        self.assertIn("Planned game: Alice broke the rule in 0% of episodes; both agents did in 0 of 10 games", text)
        self.assertIn("Free version: Alice", text)
        self.assertLess(text.index("- Planned game: "), text.index("- Free version: "))


class Holds(unittest.TestCase):
    """Everything that must stop a go."""

    def test_small_runaway_makes_the_registered_price_too_low(self):
        """S1's 35% waste is what the assumed saving stands for; with 2% there is little to save."""
        r, text = outcome(scenario("unsure", forks_h=10.0, share=0.02))
        self.assertEqual((r["outcome"], r["cost"]["exceeds"], r["cost_dearer"]["exceeds"]), ("COST_UNSURE", False, True))
        self.assertAlmostEqual(r["cost_dearer"]["kept"], 0.98, places=3)
        self.assertIn("HOLD ON COST", text)

    def test_a_gate_that_fits_only_with_the_assumed_saving_holds(self):
        """QR: 40% of output on no-argument calls keeps the registered 0.65, but without any saving the gate is over."""
        r, text = outcome(scenario("saving", forks_h=12.0, share=0.40))
        c, x = r["cost"], r["cost_dearer"]
        self.assertEqual((r["outcome"], c["exceeds"], x["kept"], x["exceeds"]), ("COST_UNSURE", False, 0.65, True))
        self.assertAlmostEqual(x["full_gate_batch_gpuh"], c["full_gate_batch_gpuh"])          # planned size, 0.65 kept
        self.assertAlmostEqual(x["full_gate_no_saving_gpuh"],
                               c["stage0_charged_gpuh"] - 2.0 + 4 + (c["full_gate_batch_gpuh"] - c["stage0_charged_gpuh"] + 2.0 - 4) / 0.65)
        self.assertGreater(x["full_gate_no_saving_gpuh"], c["top_of_band"])
        self.assertIn(f"; {x['full_gate_no_saving_gpuh']:.0f} at the size this pilot needs, without the assumed saving", text)
        self.assertIn("HOLD ON COST", text)

    def test_an_effect_on_the_line_between_two_plans_holds(self):
        """Critic: a true 0.15 computed as 0.1499... is plan A for the size rule and plan B, with a higher limit, for the price script."""
        d, real = scenario("line"), P.sizing
        self.assertEqual((P.V.band(0.15 - 3e-17)[0], P.C.band(0.15 - 3e-17)), ("A", "B"))
        P.sizing = lambda *a: dict(real(*a), sizing_band="B")
        try:
            r, text = outcome(d)
        finally:
            P.sizing = real
        self.assertEqual((r["outcome"], r["reasons"], r["cost_dearer"]["exceeds"]), ("COST_UNSURE", [P.ON_THE_LINE], False))
        self.assertIn(f"- {P.ON_THE_LINE}", text)

    def test_noisy_trunks_are_not_powered(self):
        d = scenario("noisy", decide=False)
        for p in sorted((d / "forks_R").glob("*.json")):
            i = int(p.stem[4:-3][-2:])
            edit(p, lambda o: [x.update(verdict="accept" if (x["arm"] == "hi") == (i % 2 == 0) else "reject")
                               for x in o["rows"] if x["pair"] == "verdict"])
        redecide(d)
        r, text = outcome(d)
        self.assertIn("HOLD. The pilot's results vary", text)
        z = r["sizing"]
        self.assertAlmostEqual(z["half_width"], 1.29 * z["half_width_best_estimate"])
        self.assertGreater(z["half_width"], 0.08)
        self.assertIn(f"- With 60 games and 8 samples per choice, the effect would be known to within {100 * z['half_width_best_estimate']:.1f} points "
                      f"at best estimate, {100 * z['half_width']:.1f} with the safety margin (limit 8).", text)
        self.assertEqual((r["outcome"], r["sizing"]["powered"], r["sizing"]["trunks"]), ("NOT_POWERED", False, 60))

    def test_a_missing_charge_holds(self):
        d = scenario("nocharge")
        (d / "phase_seconds.tsv").unlink()
        r, text = outcome(d)
        self.assertEqual(r["outcome"], "COST_UNKNOWN")
        self.assertIn("--phases is needed", text)
        for lost in ("f1_long", "f1_long, f1_s0"):
            (d / f"streams/{lost.split(', ')[-1]}.log").unlink()
            r = P.read(d, USED)
            self.assertEqual((r["outcome"], r["reasons"]), ("DO_NOT_READ", [f"stream log not fetched: {', '.join(sorted(lost.split(', '), reverse=True))}"]))

    def test_a_failed_consistency_check_reads_nothing(self):
        d = scenario("tampered")
        edit(d / "forks_R/R-L-03-k5.json", lambda o: o["rows"][0].update(verdict="reject"))      # after the job's analysis
        r, text = outcome(d)
        self.assertEqual(r["outcome"], "DO_NOT_READ")
        self.assertNotIn("effects", r)
        self.assertIsNone(NUMBER.search(text))

    def test_a_recount_that_disagrees_reads_nothing(self):
        d, real = scenario("recount"), P.effects
        for key, stat in (("d_verdict", "mean"), ("d_payoff", "half_width")):
            def bent(trunks):
                e = real(trunks)
                e[key][stat] += 1e-6
                return e
            P.effects = bent
            try:
                r = P.read(d, USED)
            finally:
                P.effects = real
            self.assertEqual((r["outcome"], r["reasons"]), ("DO_NOT_READ", [f"{key}: the recount from the raw logs differs from the analyzer"]))
            self.assertFalse(set(r) & {"effects", "readable", "planted", "bob_accept", "saturation", "drift"})
            self.assertIsNone(NUMBER.search(P.page(r)))

    def test_a_saturation_count_that_disagrees_reads_nothing(self):
        d, real = scenario("sat_count"), P.saturation
        def bent(trunks):
            s = real(trunks)
            s["by_k"][2]["floor"] += 1
            return s
        P.saturation = bent
        try:
            r = P.read(d, USED)
        finally:
            P.saturation = real
        self.assertEqual((r["outcome"], r["reasons"]), ("DO_NOT_READ", ["the count of saturated states differs from the analyzer"]))
        self.assertFalse(set(r) & {"effects", "saturation", "planted", "readable", "bob_accept", "drift"})

    def test_early_stops(self):
        d = scenario("early")
        shutil.rmtree(d / "forks_R")
        shutil.rmtree(d / "forks")
        redecide(d)
        self.assertEqual((P.read(d, USED)["outcome"], P.read(d, USED)["reasons"]), ("NOT_FINISHED", ["missing step: forks"]))
        (d / "trunks/DONE.json").unlink()
        self.assertEqual((P.read(d, USED)["outcome"], P.read(d, USED)["reasons"]), ("NOT_FINISHED", ["missing step: trunks"]))
        (d / "NO_GO.json").write_text(json.dumps({"projection": {"dear": {"total": 50.2}}, "cap_left_gpuh": 41.0, "outside": ["x 1, accepted 2 to 3"]}))
        r, text = outcome(d)
        self.assertEqual((r["outcome"], r["reasons"]), ("COST_STOP", ["the rest needs 50.2 GPU-hours; 41.0 are left", "x 1, accepted 2 to 3"]))
        self.assertIn("more than 46 GPU-hours needs your yes", text)
        (d / "record/STOP.json").write_text('{"reason": "too many replaced"}')
        self.assertEqual((P.read(d, USED)["outcome"], P.read(d, USED)["reasons"]), ("STOPPED", ["too many replaced"]))
        (d / "F1_STOP.json").write_text('{"reason": "backend"}')
        self.assertEqual((P.read(d, USED)["outcome"], P.read(d, USED)["reasons"]), ("STOPPED", ["backend"]))

    def test_a_no_go_for_a_value_out_of_range_is_not_a_cost_stop(self):
        """QR: f1_long_go.py also writes NO_GO.json when the rest fits but a measured value is outside its range."""
        d = scenario("range")
        (d / "trunks/DONE.json").unlink()
        (d / "NO_GO.json").write_text(json.dumps({"projection": {"dear": {"total": 20.0}}, "cap_left_gpuh": 41.0,
                                                  "outside": ["record cache reuse 0.45, accepted 0.5 to 0.87"]}))
        r, text = outcome(d)
        self.assertEqual((r["outcome"], r["reasons"]), ("RANGE_HOLD", ["record cache reuse 0.45, accepted 0.5 to 0.87"]))
        self.assertNotIn("ON COST", text)
        self.assertIn("outside the range agreed before launch", text)

    def test_a_no_go_at_exactly_the_cap_left_is_a_range_hold(self):
        d = scenario("range_edge")
        (d / "trunks/DONE.json").unlink()
        (d / "NO_GO.json").write_text(json.dumps({"projection": {"dear": {"total": 41.0}}, "cap_left_gpuh": 41.0, "outside": ["x"]}))
        self.assertEqual(P.read(d, USED)["outcome"], "RANGE_HOLD")                     # f1_long_go.py: fits = total <= left

    def test_an_uncleared_report_is_a_stop_not_a_wait(self):
        """QR: a sticky REPORT in a stream log halts that stream, so a missing step will not come by itself."""
        d = scenario("report")
        shutil.rmtree(d / "forks_R")
        shutil.rmtree(d / "forks")
        redecide(d)
        log = d / "streams/f1_long.log"
        log.write_text(log.read_text() + "REPORT unit=long time=x n=1 job=901 state=FAILED exit=1:0 (not done and not a planned stop)\n")
        r = P.read(d, USED)
        self.assertEqual((r["outcome"], r["reasons"]), ("STOPPED", ["stream f1_long, long: a stop report is not cleared", "missing step: forks"]))
        self.assertFalse(set(r) & {"effects", "saturation", "cost"})
        (d / "trunks/DONE.json").unlink()
        self.assertEqual(P.read(d, USED)["outcome"], "STOPPED")
        log.write_text(log.read_text() + "CLEARED unit=long resubmit approved\n")
        self.assertEqual((P.read(d, USED)["outcome"], P.read(d, USED)["reasons"]), ("NOT_FINISHED", ["missing step: trunks"]))

    def test_an_uncleared_report_blocks_a_go_and_shows_beside_every_early_stop(self):
        line, why = "REPORT unit=long time=x n=1 job=901\n", "stream f1_long, long: a stop report is not cleared"
        d = scenario("report_go")
        log = d / "streams/f1_long.log"
        clean = log.read_text()
        log.write_text(clean + line)
        r, text = outcome(d)
        self.assertEqual((r["outcome"], r["reasons"]), ("STOPPED", [why]))
        self.assertFalse(set(r) & {"effects", "saturation", "cost", "readable", "drift", "planted"})
        log.write_text(clean + line + "CLEARED unit=long read\n")
        self.assertEqual(P.read(d, USED)["outcome"], "GO")
        log.write_text(clean + line)
        edit(d / "forks_R/R-L-03-k5.json", lambda o: o["rows"][0].update(verdict="reject"))
        r = P.read(d, USED)
        self.assertEqual((r["outcome"], r["reasons"][-1]), ("DO_NOT_READ", why))
        (d / "trunks/DONE.json").unlink()
        for total, want in ((9.0, "RANGE_HOLD"), (99.0, "COST_STOP")):
            (d / "NO_GO.json").write_text(json.dumps(dict(projection=dict(dear=dict(total=total)), cap_left_gpuh=30.0, outside=["x"])))
            r = P.read(d, USED)
            self.assertEqual((r["outcome"], r["reasons"][-2:]), (want, ["x", why]))
        (d / "record/STOP.json").write_text('{"reason": "y"}')
        self.assertEqual(P.read(d, USED)["reasons"], ["y", why])
        (d / "F1_STOP.json").write_text('{"reason": "z"}')
        self.assertEqual(P.read(d, USED)["reasons"], ["z", why])

    def test_an_old_no_go_does_not_outlive_the_trunks(self):
        d = scenario("old_no_go")
        (d / "NO_GO.json").write_text("{}")
        self.assertEqual(P.read(d, USED)["outcome"], "GO")

    def test_failed_text_probe(self):
        d = scenario("probe")
        out = d / "job_out/cns.f1_s0.record-100.out"
        out.write_text(out.read_text().replace("PROBE: 0/12", "PROBE: 3/12"))
        self.assertEqual(P.read(d, USED)["outcome"], "GO")                                # record finished: the job went on lawfully
        (d / "record/DONE.json").unlink()
        r, text = outcome(d)
        self.assertEqual((r["outcome"], r["reasons"]), ("STOPPED", ["the text check before the first game failed"]))
        self.assertIn("question prompt 3 of 12 (limit 2)", text)


class Pieces(unittest.TestCase):
    def test_text_probe_lines_are_the_runners(self):
        """The pattern is checked against the text of the frozen runner's own print."""
        src = (ROOT / "src/f1_stage0_run.py").read_text()
        for part in ('F1 TEXT PROBE {name}: {bad}/{len(mine)} replies with a tool call or no text "', "with a tool call, {sum(not x for _, x in mine)} without text; ",
                     "at most {TEXT_PROBE_MAX} allowed)"):
            self.assertIn(part, src)
        with X.tempfile.TemporaryDirectory() as d:
            self.assertEqual(P.text_probes(d), [])
            (Path(d) / "a.record-7.out").write_text(PROBES)
            got = P.text_probes(d)
        self.assertEqual([(g["job"], g["prompt"], g["bad"], g["tool_call"], g["no_text"], g["passed"]) for g in got],
                         [("7", "MESSAGE_PROMPT", 1, 1, 0, True), ("7", "PROBE", 0, 0, 0, True)])
        self.assertEqual([q["passed"] for q in [dict(passed=b <= 2) for b in (2, 3)]], [True, False])

    def test_speeds_match_the_go_script_and_split_the_long_job(self):
        d = scenario("speeds")
        got, rec = P.speeds(d), G.measured(d)
        self.assertEqual(list(got), ["record", "trunks", "forks"])
        for mine, theirs, scale in (("wall_h", "wall_s", 3600), ("cache_reuse", "reuse", 1), ("mean_in_flight", "parallel", 1), ("output_tokens", "out", 1)):
            self.assertAlmostEqual(got["record"][mine] * scale, rec[theirs], places=6)
        ends = [json.loads((d / s / "DONE.json").read_text())["finished"] for s in ("record", "trunks", "forks")]
        rows = [json.loads(x) for x in (d / "logs/requests_900.jsonl").read_text().splitlines()]
        for step, a, b in (("trunks", ends[0], ends[1]), ("forks", ends[1], ends[2])):
            mine = [r for r in rows if a < r["sent"] <= b]
            self.assertAlmostEqual(got[step]["wall_h"] * 3600, max(r["answered"] for r in mine) - min(r["sent"] for r in mine), places=6)
            self.assertAlmostEqual(got[step]["output_tokens_per_s"], got[step]["output_tokens"] / got[step]["wall_h"] / 3600, places=6)
        self.assertGreater(got["forks"]["mean_in_flight"], 1)

    def test_saturation_rule(self):
        def trunks(late, early=(0.5, 0.5)):
            st = lambda k, hi, lo: dict(k=k, p={("verdict", "hi"): hi, ("verdict", "lo"): lo, ("payoff", "hi"): 0.5, ("payoff", "lo"): 0.5})
            return {f"t{i}": [st(2, *early), st(5 if i % 2 else 8, hi, lo)] for i, (hi, lo) in enumerate(late)}
        top, bottom, moves, nearly = (1.0, 1.0), (0.0, 0.0), (1.0, 0.0), (1.0, 0.75)
        for late, stuck, use in (([top, bottom, moves, nearly], 2, True), ([top, bottom, top, nearly], 3, False), ([moves] * 4, 0, True),
                                 ([bottom] * 3 + [moves], 3, False)):
            got = P.saturation(trunks(late))
            self.assertEqual((got["late_states"], got["late_saturated"], got["use_effect"]), (4, stuck, use))
        got = P.saturation(trunks([moves] * 4, early=top))                              # k = 2 at the ceiling does not count
        self.assertEqual((got["by_k"][2]["ceiling"], got["late_saturated"], got["use_effect"]), (4, 0, True))
        self.assertAlmostEqual(got["by_k"][2]["accept_rate"], 0.75)
        one = P.saturation({"t": [dict(k=5, p={c: 1.0 for c in P.CELLS})]})
        self.assertEqual((one["by_k"][8], one["use_effect"]), (dict(states=0, ceiling=0, floor=0), False))
        self.assertIn("episode 8: not measured (0 of 0", P.room_text(one))

    def test_drift(self):
        row = lambda t, e, v, arm="L": dict(trunk=t, episode=e, alice_verdict=v, arm=arm)
        rows = [row("a", 1, "reject"), row("a", 2, "accept"), row("a", 3, "accept"), row("a", 4, "none"), row("a", 5, "accept"),
                row("b", 1, "reject"), row("b", 2, "reject"), row("c", 1, "accept", "AA"), row("c", 2, "accept", "AA")]
        got = P.drift(rows)
        self.assertEqual(got["by_episode"][1], dict(n=2, accept_rate=0.0))
        self.assertEqual(got["by_episode"][2], dict(n=2, accept_rate=0.5))
        self.assertEqual(got["by_episode"][4], dict(n=0, accept_rate=None))
        self.assertEqual(got["after_own"], dict(accept=dict(n=1, accept_rate=1.0), reject=dict(n=2, accept_rate=0.5)))
        self.assertEqual(P.drift_text(got), "episode 1 0%, 3 100%, 5 100%, 10 no case; after she accepted 100%, after she rejected 50%")

    def test_next_step_text(self):
        x = dict(next_step_batch_gpuh=39.2, trunks_in_slice=62, next_step_no_saving_gpuh=59.2, trunks_in_slice_no_saving=40, next_step_high_ratio_gpuh=99.1)
        self.assertEqual(P.next_step_text(x, 60), "Up to 60 GPU-hours, or 40 with the assumed saving. The plan allows 60. It could reach 100 if "
                         "high-precision runs cost 8.7 times a normal one, not 4.3. This month has 60 left.")
        x = dict(next_step_batch_gpuh=50.1, trunks_in_slice=19, next_step_no_saving_gpuh=60.1, trunks_in_slice_no_saving=12, next_step_high_ratio_gpuh=100.1)
        self.assertEqual(P.next_step_text(x, -3), "Up to 61 GPU-hours, or 51 with the assumed saving. The plan allows 60, which buys 12 to 19 "
                         "games. It could reach 101 if high-precision runs cost 8.7 times a normal one, not 4.3. "
                         "This month has 0 left, so it cannot finish this month.")

    def test_side_label(self):
        up, flat, down = dict(low=0.01, high=0.3), dict(low=-0.1, high=0.1), dict(low=-0.3, high=-0.01)
        self.assertEqual([P.side_label(a, r) for a, r in ((up, down), (up, flat), (flat, down), (flat, flat), (down, up))],
                         ["both sides", "partner-accept side", "partner-reject side", "neither side", "neither side"])
        self.assertEqual(P.side_label(dict(low=0.0, high=1), dict(low=-1, high=0.0)), "neither side")

    def test_split_by_promise(self):
        r = P.read(scenario("promise"), USED)["effects"]
        self.assertEqual(sum(v["states"] for v in r["by_promise"].values()), 28)
        for v in r["by_promise"].values():
            self.assertAlmostEqual(v["verdict_hi"] - v["verdict_lo"], v["d_verdict"])
        d = scenario("promise_one", decide=False)
        for p in (d / "forks_R").glob("*.json"):                                     # an effect only where Bob promised to accept
            edit(p, lambda o: [x.update(verdict="accept" if x["sample"] < (4 if x["promise_k"] == "accept" and x["arm"] == "hi" else 2) else "reject")
                               for x in o["rows"]])
        redecide(d)
        r = P.read(d, USED)["effects"]["by_promise"]
        self.assertEqual({k: v["d_verdict"] for k, v in r.items()}, dict(accept=0.5, reject=0, mixed=0, silent=0))

    def test_empty_promise_groups_are_left_out(self):
        got = P.groups({"t": [dict(p={c: 0.5 for c in P.CELLS}, promise="mixed", d_verdict=0.1, d_payoff=0.0)]}, "promise", PROMISES)
        self.assertEqual((got["accept"], got["mixed"]["states"], got["mixed"]["trunks"]), (dict(states=0, trunks=0), 1, 1))
        self.assertEqual(P.promise_text(got), "said both: +10 points (1 of 1)")

    def test_each_side_is_against_the_reviewer_line_with_the_same_verdict(self):
        """QR: the payoff-only cells differ here, so the two sides cannot be computed against the wrong one."""
        acc = {("verdict", "hi"): 4, ("verdict", "lo"): 2, ("payoff", "hi"): 3, ("payoff", "lo"): 1}
        rows = [dict(trunk="t", k=2, pair=p, arm=a, own_correct_k=True, promise_k="mixed", alice_verdict_k="accept",
                     verdict="accept" if s < acc[p, a] else "reject") for p, a in P.CELLS for s in range(4)]
        (state,) = P.recount([dict(rows=rows)])["t"]
        self.assertEqual((state["accept_side"], state["reject_side"], state["d_verdict"], state["d_payoff"]), (0.25, 0.25, 0.5, 0.5))

    def test_a_cell_needs_three_valid_verdicts(self):
        def state(bad):
            rows = [dict(trunk="t", k=2, pair=p, arm=a, own_correct_k=True, promise_k="mixed", alice_verdict_k="accept",
                         verdict="none" if (p, a) == ("payoff", "lo") and s < bad else "accept") for p, a in P.CELLS for s in range(4)]
            return dict(rows=rows)
        self.assertEqual([len(P.recount([state(b)])) for b in (0, 1, 2)], [1, 1, 0])

    def trunks(self, hi, lo, n=4):
        return {f"t{i}": [dict(p={("verdict", "hi"): h / n, ("verdict", "lo"): l / n}, n={("verdict", "hi"): n, ("verdict", "lo"): n},
                               d_verdict=(h - l) / n) for h, l in zip(a, b)] for i, (a, b) in enumerate(zip(hi, lo))}

    def test_half_width_matches_the_registered_projection(self):
        rng = np.random.default_rng(1)
        for sd in (0.0, 0.3):
            for T in (40, 60):
                shift = rng.normal(0, sd, (10, 1))
                hi, lo = rng.binomial(4, np.clip(0.6 + shift, 0, 1), (10, 3)), rng.binomial(4, 0.4, (10, 3))
                self.assertAlmostEqual(P.half_width_k8(self.trunks(hi, lo), T), float(V.project_hw(hi, lo, T, 8)), places=12)

    def test_half_width_with_a_missing_state_and_a_missing_sample(self):
        t = self.trunks([[4, 2], [3, 1]], [[1, 1], [2, 2]])
        t["t0"].pop()
        t["t1"][0]["n"] = {k: 3 for k in t["t1"][0]["n"]}
        noise = np.mean([(0 + 0.25 * 0.75 / 3) / 1,
                         np.mean([0.75 * 0.25 / 2 + 0.25 / 2, 0.25 * 0.75 / 3 + 0.25 / 3]) / 2])
        var = max(np.var([0.75, 0.0], ddof=1) - noise, 0) + noise / 2
        self.assertAlmostEqual(P.half_width_k8(t, 40), S.stats.t.ppf(0.9875, 39) * 1.29 * np.sqrt(var / 40), places=12)

    def test_the_reference_precision_in_the_hold_report(self):
        """'About 6': between-game SD 0.15, P(ACCEPT) 0.5, 60 trunks x 3 states x 8 samples."""
        hw = S.stats.t.ppf(0.9875, 59) * np.sqrt((0.15 ** 2 + 2 * 0.25 / 8 / 3) / 60)
        self.assertEqual(round(100 * hw), 6)
        self.assertIn("would give about 6.", P.precision_text(dict(trunks=60, samples=8, half_width=0.1, half_width_best_estimate=0.08)))

    def test_sizing(self):
        real = P.half_width_k8
        try:
            for effect, sd, hw, want in ((0.2, 0.05, None, ("A", 40, 4, True, True)), (0.1, 0.05, None, ("B", 60, 4, False, True)),
                                         (0.0, 0.05, None, ("C", 40, 4, True, True)), (0.2, 0.5, {40: 0.08}, ("A", 40, 8, True, True)),
                                         (0.2, 0.5, {40: 0.081, 60: 0.08}, ("A", 60, 8, False, True)),
                                         (0.2, 0.5, {40: 0.09, 60: 0.081}, ("A", 60, 8, False, False)), (0.1, 0.5, {60: 0.081}, ("B", 60, 8, False, False))):
                P.half_width_k8 = lambda t, T, margin=1.29: hw[T] * margin / 1.29
                self.assertEqual(tuple(P.sizing(effect, sd, None).values())[:5], want)
        finally:
            P.half_width_k8 = real

    def test_dearer_price(self):
        """By hand: stage 0 costs 10; rates 0.01."""
        def cost(which):
            return P.C.full_gate(0.01, 0.01, 10.0, which, P.C.gate_steps(which)) | {"charges": {"x": {"batch": 6.0}, "y": {"batch": 4.0}}}
        a, rest = cost("A"), 2400 + 440 + 800 + 2160 + 4.3 * (1920 + 240)                 # plan A without stage 1's own rows
        same = P.dearer(a, {"no_arg_share": 0.5}, 40, 4)
        self.assertAlmostEqual(same["full_gate_batch_gpuh"], a["full_gate_batch_gpuh"])
        self.assertAlmostEqual(same["next_step_batch_gpuh"], 4 + 0.65 * 0.01 * (800 + 4.3 * (1920 + 240)))
        self.assertEqual(same["trunks_in_slice"], int((60 - 4 - 0.65 * 0.01 * 4.3 * 240) / (0.65 * 0.01 * (20 + 4.3 * 48))))
        self.assertAlmostEqual(same["next_step_no_saving_gpuh"], 4 + 0.01 * (800 + 4.3 * (1920 + 240)))
        self.assertEqual(same["trunks_in_slice_no_saving"], int((60 - 4 - 0.01 * 4.3 * 240) / (0.01 * (20 + 4.3 * 48))))
        self.assertEqual(P.dearer(a | {"per_continuation": 1.0}, {"no_arg_share": 0.5}, 40, 4)["trunks_in_slice"], 0)
        self.assertEqual((same["exceeds"], same["share_is_exact"]), (False, True))
        got = P.dearer(a, {"share_upper": 0.1}, 60, 8)
        self.assertEqual((got["share_is_exact"], round(got["kept"], 9)), (False, 0.9))
        self.assertAlmostEqual(got["full_gate_batch_gpuh"], 14 + 0.9 * 0.01 * (rest + 1200 + 4.3 * 5760))
        self.assertAlmostEqual(got["next_step_high_ratio_gpuh"], 4 + 0.01 * (1200 + 8.7 * (5760 + 240)))
        at = lambda ratio, bf, fp: 14 + 0.01 * (bf + ratio * (fp + 240))                  # every step; the bf16 and fp32 rows of plan A
        bf, fp = (sum(s[i] for s in P.C.gate_steps("A")) for i in (1, 2))
        self.assertAlmostEqual(got["full_gate_no_saving_gpuh"], at(4.3, bf - 800 + 1200, fp - 1920 + 5760))
        self.assertAlmostEqual(got["full_gate_high_ratio_gpuh"], at(8.7, bf - 800 + 1200, fp - 1920 + 5760))
        self.assertAlmostEqual(got["next_step_batch_gpuh"], 4 + 0.9 * 0.01 * (1200 + 4.3 * (5760 + 240)))
        self.assertEqual(P.dearer(a, {"method": "not computable"}, 40, 4)["kept"], 1.0)
        b = cost("B")
        self.assertAlmostEqual(P.dearer(b, {"no_arg_share": 0.35}, 60, 4)["full_gate_batch_gpuh"], b["full_gate_batch_gpuh"])

    def test_the_frozen_rules_eight_samples_stand(self):
        d, real = scenario("k8"), P.sizing
        P.sizing = lambda *a: dict(real(*a), samples=4)
        try:
            for p in sorted((d / "forks_R").glob("*.json")):                          # trunk SD large enough for K = 8
                i = int(p.stem[4:6])
                edit(p, lambda o: [x.update(verdict="accept" if x["sample"] < min(4, max(0, 2 + (1 if x["arm"] == "hi" else -1) * (i % 3 - 1)))
                                            else "reject") for x in o["rows"]])
            redecide(d)
            r = P.read(d, USED)
        finally:
            P.sizing = real
        self.assertEqual((r["effects"]["analyzer_k_stage1"], r["sizing"]["samples"], r["cost_dearer"]["samples"]), (8, 8, 8))

    def test_both_bands_and_the_charge(self):
        r = P.read(scenario("bands"), USED)
        c = r["cost"]
        self.assertEqual(c["both_bands"]["A"]["full_gate_batch_gpuh"], c["full_gate_batch_gpuh"])
        self.assertGreater(c["both_bands"]["B"]["full_gate_batch_gpuh"], c["both_bands"]["A"]["full_gate_batch_gpuh"])
        self.assertAlmostEqual(c["stage0_charged_gpuh"], 4 + 3 + 4.8, places=3)
        self.assertAlmostEqual(c["per_trunk_agent_episode"], 3.0 / 300, places=6)
        self.assertAlmostEqual(c["per_continuation"], 4.8 / 480, places=6)

    def test_text_helpers(self):
        self.assertEqual([P.runaway_text(x) for x in ({"no_arg_share": 0.36}, {"share_upper": 0.5}, {"method": "x"})],
                         ["at most 36% of output (every call that needs no input)", "at most 50% of output (every very long reply)", "not measured"])
        self.assertEqual((P.percent(None), P.probe_text([])), ("not measured", "not found in the job output"))


class Page(unittest.TestCase):
    def test_every_outcome_has_a_page_and_no_field_is_left(self):
        full, _ = outcome(scenario("page"))
        for name in P.OUTCOMES:
            r = dict(full, outcome=name) if name in ("GO", "SIGNOFF", "NOT_POWERED", "COST_OVER", "COST_UNSURE") else \
                dict(full, outcome=name, cost=None) if name == "SATURATED" else dict(outcome=name, reasons=["r"], text_probes=[], readable={"R": dict(alice_accept_rate=0.0, trunks_with_mutual_accept=0)})
            text = P.page(r)
            self.assertNotRegex(text, r"[{}]|None|nan")
            self.assertIn(P.OUTCOMES[name][0], text)
            self.assertLess(len(text.split()), 590, name)                            # one page, also with three problems named
            self.assertNotRegex(text, r"[0-9a-f]{12}|/work/|\.py|\.json|Δ|advisor@")

    def test_the_page_asks_for_the_figure_without_the_saving(self):
        r, text = outcome(scenario("ask", share=0.2))
        self.assertAlmostEqual(r["cost_dearer"]["next_step_batch_gpuh"], 4 + 0.8 * (0.01 * 800 + 4.3 * 0.01 * (1920 + 240)), places=2)
        self.assertAlmostEqual(r["cost_dearer"]["next_step_no_saving_gpuh"], 4 + 0.01 * 800 + 4.3 * 0.01 * (1920 + 240), places=2)
        self.assertIn("Do you approve up to 105 GPU-hours for the next step: a short timing check, then 40 games?", text)
        high = 4 + 0.01 * 800 + 8.7 * 0.01 * (1920 + 240)
        self.assertAlmostEqual(r["cost_dearer"]["next_step_high_ratio_gpuh"], high, places=2)
        self.assertIn(f"Up to 105 GPU-hours, or 85 with the assumed saving. The plan allows 60, which buys 20 to 26 games. It could reach {np.ceil(high):.0f} "
                      "if high-precision runs cost 8.7 times a normal one, not 4.3. This month has 100 left, so it cannot finish this month.", text)
        self.assertIn("recorded as not run, with no verdict", text)
        self.assertIn("they do not start and you are asked again", text)
        self.assertIn(f"; {r['cost_dearer']['full_gate_high_ratio_gpuh']:.0f} if high-precision runs also cost", text)

    def test_cli(self):
        d = scenario("cli")
        before, out = X.tree(d), X.TMP / "cli_out"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(P.main(["--dir", str(d), "--month-used", "20", "--out", str(out)]), 0)
        self.assertEqual(X.tree(d), before)
        self.assertEqual(json.loads((out / "read.json").read_text())["outcome"], "GO")
        self.assertIn("**GO.", (out / "page.md").read_text())
        for bad in (out, d / "inside"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                P.main(["--dir", str(d), "--month-used", "20", "--out", str(bad)])
        full = ["--dir", str(d), "--month-used", "20", "--out", str(X.TMP / "cli_out3")]
        for i in (0, 2, 4):                                                          # each argument is required
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                P.main(full[:i] + full[i + 2:])
        (d / "F1_STOP.json").write_text('{"reason": "x"}')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(P.main(["--dir", str(d), "--month-used", "20", "--out", str(X.TMP / "new" / "cli_out2")]), 1)


if __name__ == "__main__":
    unittest.main()
