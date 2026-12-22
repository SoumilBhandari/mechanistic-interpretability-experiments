"""Synthetic tests for src/analyze_p2c3.py and the p2c3 runners (CPU only; no model, no GPU).

Run: .venv/bin/python tests/test_analyze_p2c3.py     (also collectable by pytest)
Covers: a planted effect (SELECTIVE), a null (NOT SELECTIVE), the INCONCLUSIVE band, ties, N != 29, the margin and
its reproduction gate, the case-3 table (PREREG_P2_CHANGE3.md Amendment 1 item 4 + clarification 1), the perm output
names, and resumability of p2c3_split / p2c3_perm with subprocess stubbed out.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import analyze_p2c3 as A   # noqa: E402
import p2c3_perm           # noqa: E402
import p2c3_split          # noqa: E402

OBS = {"collude": 6.6219134, "pressure": 7.3858021}
BASE = 2.0


def write_causal(path, effect):
    rows = [dict(set="baseline", k=0, interv="none", region="suffix", draw=-1, cell=A.P6C, ld=BASE, p=0.5),
            dict(set="rank:decision_attr_msg", k=30, interv="meanabl", region="suffix", draw=-1, cell=A.P6C,
                 ld=BASE + effect, p=0.5)]
    pd.DataFrame(rows).to_csv(path, index=False)


class Env:
    """A temp results/ dir with the source CSVs, repro_4b.json and an A30 repeat file."""

    def __init__(self, tmp, repeat_effects=None, chunks=(48, 8, 4, 2, 1)):
        self.tmp = tmp
        for w, f in A.SOURCE.items():
            write_causal(f"{tmp}/{f}", OBS[w])
        json.dump(dict(plain_vs_cached_meanabs=0.296, plain_vs_cached_maxabs=2.25, rerun_maxabs=0.0),
                  open(f"{tmp}/repro_4b.json", "w"))
        eff = repeat_effects or [OBS["collude"], 6.60, 6.64, 6.61, 6.63]
        reps = [dict(chunk=c, baseline=BASE, ablated=BASE + e, effect=e) for c, e in zip(chunks, eff)]
        json.dump(dict(repeats=reps), open(f"{tmp}/p2c3_a30_repeat.json", "w"))

    def splits(self, which, values):
        for (a, r), v in zip(p2c3_split.splits(which), values):
            write_causal(f"{self.tmp}/causal_4b__decision__{p2c3_split.name(which, a, r)}.csv", v)


class Base(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.p = mock.patch.object(A, "RES", self.d.name)
        self.p.start()
        self.devnull = open(os.devnull, "w")
        self.out = mock.patch("sys.stdout", self.devnull)
        self.out.start()

    def tearDown(self):
        self.out.stop(); self.p.stop(); self.devnull.close(); self.d.cleanup()


class Rule(unittest.TestCase):
    def test_counts(self):
        for w in ["collude", "pressure"]:
            s = p2c3_split.splits(w)
            self.assertEqual(len(s), 29)
            self.assertNotIn(p2c3_split.OBSERVED_SPLIT[w], s)
            self.assertEqual(len(set(s) | {p2c3_split.OBSERVED_SPLIT[w]}), 30)   # 10 x 3 ordered splits

    def test_p_and_ties(self):
        s = A.stats(5.0, [5.0] + [0.0] * 28)          # a tie counts toward k
        self.assertEqual((s["k"], s["p"]), (1, 2 / 30))

    def test_bands(self):
        m = 1.0
        self.assertEqual(A.verdict(6.62, [0.5] * 29, m)["verdict"], "SELECTIVE")               # planted effect
        self.assertEqual(A.verdict(6.62, [6.0] + [0.5] * 28, m)["verdict"], "INCONCLUSIVE")   # k=0, inside margin
        self.assertEqual(A.verdict(6.62, [7.0] * 4 + [0.5] * 25, m)["verdict"], "INCONCLUSIVE")  # k=4, p=1/6
        self.assertEqual(A.verdict(6.62, [7.0] * 5 + [0.5] * 24, m)["verdict"], "NOT SELECTIVE")  # k=5, p=0.2
        rng = np.random.default_rng(0)
        self.assertEqual(A.verdict(6.62, list(rng.normal(6.6, 1.0, 29)), m)["verdict"], "NOT SELECTIVE")  # null
        self.assertTrue(A.verdict(6.62, [0.5] * 28, m)["verdict"].startswith("NOT READ"))      # N != 29

    def test_extension_label(self):
        self.assertEqual(A.extension_label(6.62, [0.5] * 100, 1.0), "SELECTIVE")
        self.assertEqual(A.extension_label(6.62, [7.0] + [0.5] * 99, 1.0), "INCONCLUSIVE")
        self.assertEqual(A.extension_label(6.62, [7.0] * 20 + [0.5] * 80, 1.0), "NOT SELECTIVE")

    def test_case3(self):
        S, N, I = "SELECTIVE", "NOT SELECTIVE", "INCONCLUSIVE"
        c = lambda a, b: A.case_reading(a, b, OBS["collude"], OBS["pressure"])["case3"]
        self.assertEqual(c(N, S), "ARTIFACT CONFIRMED")
        self.assertEqual(c(N, N), "ARTIFACT CONFIRMED")
        self.assertEqual(c(S, S), "ARTIFACT CONFIRMED")          # comparable: 0.115 <= 0.30
        self.assertEqual(c(S, N), "OVERTURN REFUTED")
        self.assertEqual(c(S, I), "INCONCLUSIVE")
        self.assertEqual(c(I, S), "INCONCLUSIVE")
        self.assertEqual(c(I, N), "INCONCLUSIVE")
        self.assertEqual(A.case_reading(S, S, 6.0, 9.0)["case3"], "INCONCLUSIVE")   # not comparable (0.5)
        self.assertAlmostEqual(A.case_reading(S, S, OBS["collude"], OBS["pressure"])["rel_diff"], 0.1154, places=3)


class Margin(Base):
    def test_floor_and_sd(self):
        Env(self.d.name)
        m = A.margin_from_repeats()
        self.assertEqual(m["margin"], 1.0)                       # 3 x SD ~0.06 < 1 LD
        Env(self.d.name, repeat_effects=[OBS["collude"], 5.0, 8.0, 6.0, 7.5])
        m = A.margin_from_repeats()
        self.assertGreater(m["margin"], 1.0)
        self.assertAlmostEqual(m["margin"], 3 * m["sd_repeat"])

    def test_repro_gate(self):
        Env(self.d.name, repeat_effects=[6.60, 6.6, 6.6, 6.6, 6.6])   # chunk 48 off by 0.022
        with self.assertRaises(AssertionError):
            A.margin_from_repeats()

    def test_incomplete_repeat_refused(self):
        Env(self.d.name, chunks=(48, 8))
        with self.assertRaises(AssertionError):
            A.margin_from_repeats()


class EndToEnd(Base):
    def test_planted(self):
        e = Env(self.d.name)
        e.splits("collude", list(np.linspace(-1, 4.0, 29)))
        r = A.mode_split("collude")
        self.assertEqual(r["result"]["verdict"], "SELECTIVE")
        self.assertEqual(r["result"]["observed"], OBS["collude"])
        self.assertIn("understate", r["disclosure"])

    def test_null_and_case(self):
        e = Env(self.d.name)
        e.splits("collude", [7.0] * 6 + [0.0] * 23)
        e.splits("pressure", [0.0] * 29)
        c = A.mode_case()
        self.assertEqual((c["verdict_662"], c["verdict_739"], c["case3"]), ("NOT SELECTIVE", "SELECTIVE", "ARTIFACT CONFIRMED"))

    def test_refuted(self):
        e = Env(self.d.name)
        e.splits("collude", [0.0] * 29)
        e.splits("pressure", [8.0] * 10 + [0.0] * 19)
        self.assertEqual(A.mode_case()["case3"], "OVERTURN REFUTED")

    def test_missing_split_refused(self):
        e = Env(self.d.name)
        e.splits("collude", [0.0] * 28)
        with self.assertRaises(SystemExit):
            A.mode_split("collude")

    def test_registered_value_guard(self):
        Env(self.d.name)
        write_causal(f"{self.d.name}/{A.SOURCE['collude']}", 6.70)
        with self.assertRaises(AssertionError):
            A.observed("collude")


class Runners(unittest.TestCase):
    """Resumability with subprocess stubbed: a stage whose output exists is not re-run."""

    def run_split(self, tmp, calls):
        def fake(cmd, **kw):
            calls.append(cmd)
            out = cmd[cmd.index("--out-tag") + 1] if "--out-tag" in cmd else cmd[cmd.index("--tag") + 1]
            if "src/discover_decision.py" in cmd:
                open(f"{tmp}/decision_4b_{out}.pt", "w").close()
            else:
                open(f"{tmp}/causal_4b__decision__{out}.csv", "w").close()
            return subprocess.CompletedProcess(cmd, 0)
        with mock.patch.object(p2c3_split, "RES", tmp), mock.patch("subprocess.run", fake), \
                mock.patch.object(sys, "argv", ["p2c3_split.py", "--cond", "collude"]), \
                mock.patch("sys.stdout", open(os.devnull, "w")):
            p2c3_split.main()

    def test_split_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            self.run_split(tmp, calls)
            self.assertEqual(len(calls), 58)
            self.assertFalse(any(p2c3_split.name("collude", *p2c3_split.OBSERVED_SPLIT["collude"]) in " ".join(c)
                                 for c in calls))
            os.remove(f"{tmp}/causal_4b__decision__{p2c3_split.name('collude', (0, 1), (2, 3))}.csv")
            calls2 = []
            self.run_split(tmp, calls2)
            self.assertEqual(len(calls2), 1)                     # only the missing causal stage
            self.assertIn("src/causal.py", calls2[0])

    def test_perm_seed0_matches_existing_arm(self):
        ref = os.path.join(ROOT, "results", "synthetic", "p2_placebo_perm_behavior.csv")
        if not os.path.exists(ref):
            self.skipTest("existing collusion_perm csv absent")
        a, b = p2c3_perm.perm_behavior(0), pd.read_csv(ref)
        self.assertTrue((a[b.columns].values == b.values).all())
        self.assertFalse(p2c3_perm.perm_behavior(1).equals(a))


if __name__ == "__main__":
    unittest.main(verbosity=1)
