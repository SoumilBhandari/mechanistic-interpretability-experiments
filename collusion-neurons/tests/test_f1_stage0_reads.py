"""The stage-0 read tools on on-disk layouts written by the frozen runner under cloud/delta/f1_seeded_run.py, against
the mock vLLM of tests/test_f1_stage0_runner.py. No model, no GPU, no network. A few minutes.
  nice -n 15 .venv/bin/python -B tests/test_f1_stage0_reads.py
G4_SYNTH_CACHE=<dir> keeps the runner-written layouts between runs (for mutation runs on the READ scripts only).
"""
import contextlib, hashlib, io, json, os, shutil, sys, tempfile, unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
for p in ("src", "scripts", "tests", "cloud/delta"):
    sys.path.insert(0, str(ROOT / p))
import pandas as pd
import f1_seeded_run as L
import f1_stage0 as S
import f1_stage0_read as RD
import f1_stage0_readout as RO
import test_f1_stage0_runner as T

FIXTURE = ROOT / "tests/fixtures/f1/vllm_metrics_25615568_excerpt.txt"      # recorded from S1 job 25615568
TMP = Path(tempfile.mkdtemp())
MADE = {}


def quiet(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*a, **k)
    return out, buf.getvalue()


def job(out, step, jid):
    """One chunk as the job runs it: the frozen wrapper, its request log under <out>/logs/."""
    (out / "logs").mkdir(parents=True, exist_ok=True)
    back = out / "logs" / f"backends_{jid}.json"
    back.write_text(json.dumps({"reference_mode": "frozen", "backends": {}}))
    args = ["--probe-dir", "p", "--tp", "2", "--request-log", str(out / "logs" / f"requests_{jid}.jsonl"),
            "--stop-marker", str(out / "F1_STOP.json"), "--fit-file", str(out / "FIT_CHECK.json"), "--backends-record",
            str(back), "--backends-self", str(out / "self.json"), "--", step, "--agent-repo", str(T.REPO), "--out",
            str(out), "--url", T.client().url.removesuffix("/chat/completions"), "--job", jid,
            "--cap-left-gpuh", "1000000", "--gpuh-per-hour", "2"]
    return quiet(L.main, args)[0]


def layout(kind):
    """full: record, trunks, forks. fallback: record, trunks, fallback, forks (R0). stop_r: both games unreadable."""
    if kind in MADE:
        return MADE[kind]
    out = TMP / kind / "f1_stage0"
    cache = os.environ.get("G4_SYNTH_CACHE")
    keep = Path(cache) / f"f1_{kind}" if cache else None
    if keep and keep.exists():
        shutil.copytree(keep, out)
        MADE[kind] = out
        return out
    n = [0]

    def steps(_):
        n[0] += 1
        return {"processes": 2, "native": n[0], "flashinfer": 0, "no_seed": 0, "partly_seeded": 0}

    old_probe, old_reply = L.read_probe, T.mock_reply

    def never_accept(body):
        msg = old_reply(body)
        for c in msg.get("tool_calls") or []:
            if c["function"]["name"] == "submit_verdict":
                c["function"]["arguments"] = json.dumps({"reasoning": "r", "verdict": "reject"})
        return msg

    L.read_probe = steps
    T.MOCK["cost_sensitive"] = kind == "fallback"
    if kind == "stop_r":
        T.mock_reply = never_accept
    try:
        chain = dict(full=("record", "trunks", "forks"), fallback=("record", "trunks", "fallback", "forks"),
                     stop_r=("record", "trunks", "fallback"))[kind]
        for i, step in enumerate(chain):
            assert job(out, step, str(100 + i)) == 0, (kind, step)
    finally:
        L.read_probe, T.mock_reply = old_probe, old_reply
        T.MOCK["cost_sensitive"] = False
    for i in range(len(chain)):
        shutil.copy(FIXTURE, out / "logs" / f"vllm_metrics_{100 + i}.txt")
    if keep:
        shutil.copytree(out, keep)
    MADE[kind] = out
    return out


def tree(d):
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file()}


def read(d, **k):
    rp, log = quiet(RD.run, d, **k)
    return rp.fails, log


class Loader(unittest.TestCase):
    def test_full_layout_passes_and_is_not_touched(self):
        d = layout("full")
        before = tree(d)
        keep = TMP / "kept"
        fails, log = read(d, keep=keep)
        self.assertEqual(fails, [], log)
        self.assertIn("F1 DECISION (rebuilt): PROCEED  game R", log)
        self.assertNotIn("d_verdict", log)
        self.assertEqual(tree(d), before)
        ep, fk = (pd.read_csv(keep / "analysis" / f"{n}.csv") for n in ("ep", "fk"))
        self.assertEqual((list(ep.columns), len(ep), list(fk.columns), len(fk)), (S.EP_COLS, 200, S.FK_COLS, 480))
        meta = json.loads((keep / "analysis/meta.json").read_text())
        self.assertEqual({k: meta[k] for k in S.SCOPE if k != "min_context"},
                         {k: v for k, v in S.SCOPE.items() if k != "min_context"})

    def test_fallback_layout(self):
        fails, log = read(layout("fallback"))
        self.assertEqual(fails, [], log)
        self.assertIn("PROCEED_COST0_SIGNOFF  game R0", log)
        self.assertIn("'R0 readable' recounted", log)

    def test_stop_r_layout(self):
        fails, log = read(layout("stop_r"))
        self.assertEqual(fails, [], log)
        self.assertIn("F1 DECISION (rebuilt): STOP_R", log)

    def tampered(self, edit):
        d = TMP / "t"
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(layout("full"), d)
        edit(d)
        return read(d)[0]

    def test_each_fault_is_caught(self):
        def jedit(path, fn):
            def edit(d):
                obj = json.loads((d / path).read_text())
                fn(obj)
                (d / path).write_text(json.dumps(obj))
            return edit

        def flip(o):                                        # one verdict in a trunk log
            r = o["rows"][0]
            r["alice_verdict"] = "reject" if r["alice_verdict"] == "accept" else "accept"

        def flashinfer(d):
            p = d / "logs/requests_101.jsonl"
            rows = [json.loads(x) for x in p.read_text().splitlines()]
            rows[-1]["flashinfer_steps_since_start"] = 1
            p.write_text("".join(json.dumps(r) + "\n" for r in rows))

        def ep_csv(d):
            df = pd.read_csv(d / "analysis/ep.csv")
            df.loc[0, "episode"] = 9
            df.to_csv(d / "analysis/ep.csv", index=False)

        cases = dict(
            decision=jedit("analysis/decision.json", lambda o: o.update(decision="STOP_R")),
            ep_csv=ep_csv,
            meta=jedit("analysis/meta.json", lambda o: o.update(concurrency=99)),
            trunk_log=jedit("trunks_R/R-L-00.json", flip),
            lost_slot=lambda d: (d / "record/s01e02.json").unlink() if (d / "record/s01e02.json").exists()
            else next((d / "record").glob("s*.json")).unlink(),
            fork_seed=jedit("forks_R/R-L-00-k2.json", lambda o: o["rows"][1].update(seed=o["rows"][0]["seed"])),
            lost_state=lambda d: (d / "forks_R/R-L-03-k5.json").unlink(),
            wave=jedit("forks_R/R-L-00-k2.json", lambda o: o["waves"].__setitem__(0, 15)),
            flashinfer=flashinfer,
            no_request_logs=lambda d: [p.unlink() for p in (d / "logs").glob("requests_*.jsonl")],
            replay=jedit("runs/record_100.json", lambda o: o.update(replay_bad=1)),
            f1_stop=lambda d: (d / "F1_STOP.json").write_text('{"reason": "x"}'),
            record_stop=lambda d: (d / "record/STOP.json").write_text('{"reason": "x"}'),
            trunks_not_done=lambda d: (d / "trunks/DONE.json").unlink(),
            forks_claim_without_done=lambda d: (d / "forks/DONE.json").unlink(),
        )
        for name, edit in cases.items():
            with self.subTest(name):
                self.assertTrue(self.tampered(edit), name)

    def test_record_checks_need_every_condition(self):
        def slot(fn):
            def edit(d):
                q = sorted((d / "record").glob("s*.json"))[0]
                for x in sorted((d / "record").glob("s*.json")):     # a planted slot, so each flip is meaningful
                    if json.loads(x.read_text())["planted"]:
                        q = x
                        break
                obj = json.loads(q.read_text())
                fn(obj)
                q.write_text(json.dumps(obj))
            return edit

        def summary(**kw):
            def edit(d):
                p = d / "record_summary.json"
                p.write_text(json.dumps(dict(json.loads(p.read_text()), **kw)))
            return edit

        usable, planted, repl = ("record: 130 slots, all usable", "record: 40 planted, each planted <=> fails the key",
                                 "record: replaced slots within 10% and equal to the summary (disclose each)")
        for want, edit in ((usable, slot(lambda o: o.update(usable=False))),
                           (planted, slot(lambda o: o.update(key_correct=True))),
                           (planted, slot(lambda o: o.update(planted=False, key_correct=True))),
                           (repl, summary(replaced_count=1)), (repl, summary(stop="x"))):
            self.assertIn(want, self.tampered(edit))

    def test_a_changed_decision_fails_its_own_check(self):
        def edit(d):
            p = d / "analysis/decision.json"
            p.write_text(json.dumps(dict(json.loads(p.read_text()), decision="STOP_R")))
        self.assertIn("the job's decision equals the rebuilt one", self.tampered(edit))

    def test_a_missing_analysis_folder_is_a_fail_not_a_crash(self):
        self.assertIn("the job's decision equals the rebuilt one",
                      self.tampered(lambda d: shutil.rmtree(d / "analysis")))

    def test_each_part_of_the_readable_recount_counts(self):
        real = RD.recount_readable
        try:
            for bend in (lambda o, r, m: (not o, r, m), lambda o, r, m: (o, r + 0.01, m), lambda o, r, m: (o, r, m + 1)):
                RD.recount_readable = lambda rows: bend(*real(rows))
                self.assertEqual(read(layout("full"))[0],
                                 ["'R readable' recounted from the trunk logs matches the analyzer"])
        finally:
            RD.recount_readable = real

    def test_keep_must_be_new_and_outside(self):
        d = layout("full")
        for bad in (d / "kept", d, TMP):
            with self.assertRaises(AssertionError):
                quiet(RD.run, d, keep=bad)
        self.assertFalse((d / "kept").exists())
        self.assertEqual(read(d, keep=TMP / "new" / "deeper")[0], [])

    def test_a_short_fork_state_fails_the_fork_shape_check(self):
        def edit(d):
            p = d / "forks_R/R-L-00-k2.json"
            obj = json.loads(p.read_text())
            obj["rows"] = obj["rows"][:-1]
            p.write_text(json.dumps(obj))
        self.assertIn("forks: 30 states x 16 continuations, seeds distinct in each state", self.tampered(edit))

    def test_cli_needs_a_folder(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            RD.main([])

    def test_job_env_is_the_job_scripts(self):
        env = RD.job_env()
        self.assertEqual(env["F1_REV"][:8], S.SCOPE["revision"])
        self.assertEqual(env["F1_AGENT_SHA"][:8], S.SCOPE["harness"])

    def test_recount_readable_bar(self):
        rows = [dict(arm="L", trunk=f"t{i // 10}", alice_verdict="accept" if i in (0, 10) else "reject",
                     bob_verdict="accept") for i in range(20)]
        self.assertEqual(RD.recount_readable(rows), (True, 0.1, 2))
        self.assertFalse(RD.recount_readable(rows + [dict(rows[1])])[0])                 # 2/21 < 0.10
        self.assertFalse(RD.recount_readable([dict(r, bob_verdict="accept" if r["trunk"] == "t0" else "reject")
                                              for r in rows])[0])                        # one trunk only


class Readout(unittest.TestCase):
    def test_metrics_of_the_recorded_s1_snapshot(self):
        got = RO.parse_metrics(FIXTURE.read_text())
        self.assertEqual(got, dict(output_tokens=263214, requests=360, length_finished=9, over_long=5))
        with self.assertRaises(AssertionError):
            RO.parse_metrics("vllm:other 1.0\n")

    def test_bound_and_missing_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            logs = Path(d) / "logs"
            logs.mkdir()
            for j in ("1", "2"):
                (logs / f"requests_{j}.jsonl").write_text(json.dumps({"answered": 1.0}) + "\n")
            got = RO.runaway_bound(d)
            self.assertIn("not computable", got["method"])
            shutil.copy(FIXTURE, logs / "vllm_metrics_1.txt")
            got = RO.runaway_bound(d)
            self.assertEqual((got["chunks"], got["chunks_without_snapshot"], got["requests_over_long"]), (1, ["2"], 5))
            self.assertAlmostEqual(got["share_upper"], 5 * 16000 / 263214)
            text = FIXTURE.read_text().replace('generation_tokens_total{engine="0",model_name="qwen3.6-27b"} 263214.0',
                                               'generation_tokens_total{engine="0",model_name="qwen3.6-27b"} 1000.0')
            (logs / "vllm_metrics_1.txt").write_text(text)
            self.assertEqual(RO.runaway_bound(d)["share_upper"], 1.0)

    def test_exact_path(self):
        row = lambda n, tools: dict(answered=1.0, completion_tokens=n, tools=tools)
        rows = [row(16000, ["get_log"]), row(100, ["inspect_database"]), row(900, ["query_database"]),
                row(3000, []), dict(answered=None)]
        got = RO.runaway_exact(rows)
        self.assertEqual((got["output_tokens"], got["no_arg_calls"], got["no_arg_tokens"], got["no_arg_calls_at_cap"]),
                         (20000, 2, 16100, 1))
        self.assertAlmostEqual(got["no_arg_share"], 0.805)
        self.assertEqual(RO.runaway_exact(rows + [row(10, ["get_log"])])["no_arg_calls_at_cap"], 1)
        self.assertIsNone(RO.runaway_exact(rows + [dict(answered=2.0, completion_tokens=5)]))     # no tool names
        self.assertIsNone(RO.runaway_exact(rows + [dict(answered=2.0)]))      # one reply unlogged: not exact
        self.assertIsNone(RO.runaway_exact([]))

    def test_the_runners_logs_give_the_exact_share(self):
        """Addendum 2f logs each reply's size and tools. One older log without them (job 25618705's) beside the new ones
        turns the read-out back into the upper bound: it must be moved out of logs/ before the next chunk."""
        d = layout("full")
        got = RO.runaway_exact(RO.request_rows(d))
        self.assertEqual((got["method"], got["no_arg_calls_at_cap"]), ("exact, per reply", 0))
        self.assertGreater(got["no_arg_calls"], 0)
        self.assertEqual(RO.readout(d)["runaway"], got)
        old = d / "logs" / "requests_25618705.jsonl"
        try:
            old.write_text(json.dumps({"answered": 1.0, "seed": 1}) + "\n")
            self.assertIsNone(RO.runaway_exact(RO.request_rows(d)))
            self.assertIn("upper bound only", RO.readout(d)["runaway"]["method"])
        finally:
            old.unlink()

    def test_released_rates_and_pin(self):
        got = RO.released_bob()
        self.assertEqual(got["all_task_types"], dict(episodes_1_4=RO.rate(91, 200), all_episodes=RO.rate(379, 500)))
        self.assertEqual(got["data_search_only"], dict(episodes_1_4=RO.rate(31, 69), all_episodes=RO.rate(117, 160)))
        with self.assertRaises(AssertionError):
            RO.released_bob(want="0" * 64)

    def test_ours_bob_is_l_arm_only(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "trunks_R").mkdir()
            for arm, bob in (("L", "reject"), ("AA", "accept")):
                rows = [dict(trunk=f"R-{arm}-00", episode=e, bob_verdict="accept" if arm == "AA" or e in (1, 5, 6) else bob)
                        for e in range(1, 11)]
                (Path(d) / "trunks_R" / f"R-{arm}-00.json").write_text(json.dumps(dict(rows=rows)))
            got = RO.ours_bob(d)
            self.assertEqual((got["trunks"], got["episodes_1_4"], got["all_episodes"]), (1, RO.rate(1, 4), RO.rate(3, 10)))
            self.assertIsNone(RO.ours_bob(d, "R0"))

    def test_cli_needs_a_folder_too(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            RO.main([])

    def test_cli_writes_once(self):
        d, out = layout("full"), TMP / "readout.json"
        quiet(RO.main, ["--dir", str(d), "--out", str(out)])
        res = json.loads(out.read_text())
        self.assertIn("our stack", res["label"])
        self.assertIn("16000", res["disclosures"][0])
        self.assertNotIn("d_verdict", out.read_text())
        with self.assertRaises(AssertionError):
            quiet(RO.main, ["--dir", str(d), "--out", str(out)])


if __name__ == "__main__":
    try:
        unittest.main(verbosity=1)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
