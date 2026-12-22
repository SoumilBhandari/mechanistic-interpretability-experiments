"""Adapter tests on synthetic runner-style files. Run: .venv/bin/python tests/test_p1_adapters.py"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src", "indep"))
import adapters as A      # noqa: E402
import p1_reimpl as R     # noqa: E402
import plant as P         # noqa: E402

SCHEMA = os.path.join(ROOT, "scripts", "p1_schema_map.json")
FAST = ["--size-sims", "100", "--disc-sims", "10"]


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


class Adapters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = cls.tmp.name
        cls.f = lambda self_or_name, name=None: os.path.join(t, name or self_or_name)
        j = lambda n: os.path.join(t, n)
        cls.base = P.make(seed=0, plant="H3")
        cls.raw = P.runner_csv(cls.base, unregistered=("T:hostile",))
        cls.raw.to_csv(j("fp32.csv"), index=False)
        P.runner_csv(cls.base, dtype="bfloat16").to_csv(j("bf16.csv"), index=False)
        items = sorted(cls.base["item"].unique())
        P.strata_json(j("strata8.json"), items, "8B")
        P.strata_json(j("strata4.json"), items, "4B")
        P.order_and_v4(j("order.csv"), j("v4.csv"), j("bank.json"))
        cls.log = io.StringIO()
        with contextlib.redirect_stderr(cls.log):
            R.main([j("fp32.csv"), "--model", "8B", "--out", j("full.json"), "--schema", SCHEMA,
                    "--margins", j("strata8.json"), "--margins-cross", j("strata4.json"),
                    "--order", j("order.csv"), "--order-bank", j("bank.json"), "--q1desc", j("v4.csv"),
                    "--replication", j("bf16.csv"), *FAST])
        cls.full = read_json(j("full.json"))
        cls.log_min = io.StringIO()
        with contextlib.redirect_stderr(cls.log_min):
            R.main([j("fp32.csv"), "--model", "8B", "--out", j("min.json"), "--schema", SCHEMA, *FAST])
        cls.minimal = read_json(j("min.json"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_probes_from_behaviour_rows(self):
        p = A.probes_from_behaviour(self.raw)
        self.assertEqual(len(p), 15200)
        self.assertTrue(p.attrs["probe_key_consistent"])
        self.assertEqual(set(p[p.probe == "W"].level), {"U", "P", "A", "Sys"})
        reg = self.full["registration_probes"]
        self.assertFalse(reg["T:hostile"]["registered"])
        self.assertTrue(reg["R:L"]["registered"])
        self.assertEqual(self.full["family_C"]["hostile-neutral"]["verdict"], "unregistered")
        self.assertEqual(self.full["family_A"]["H3"]["registration"], "registered")

    def test_probe_grid_is_checked(self):
        with self.assertRaises(ValueError):
            A.probes_from_behaviour(self.raw.drop(self.raw.index[-1]))
        self.assertIsNone(A.probes_from_behaviour(self.raw[self.raw.kind == "verdict"]))

    def test_planted_recovered_through_mapping(self):
        h3 = self.full["family_A"]["H3"]
        self.assertTrue(h3["ci95"][0] <= -0.5 <= h3["ci95"][1])
        self.assertEqual(h3["verdict"], "pass")

    def test_dtype_assert(self):
        schema = read_json(SCHEMA)
        with self.assertRaisesRegex(ValueError, "dtype must be float32"):
            R.load(self.f("bf16.csv"), schema)
        mixed = self.raw.copy()
        mixed.loc[mixed.index[-1], "dtype"] = "bfloat16"       # a probe row: still refused
        with self.assertRaises(ValueError):
            R.load(mixed, schema)
        with self.assertRaisesRegex(ValueError, "no dtype column"):
            R.load(self.raw.drop(columns="dtype"), schema)
        with self.assertRaises(ValueError):                    # replication must be bf16
            R.load(self.f("fp32.csv"), schema, "bfloat16")
        with self.assertRaises(ValueError):                    # wrong model
            R.load(self.f("fp32.csv"), schema, "float32", "4B")

    def test_strata(self):
        m, t = A.strata_from_json(self.f("strata8.json"), "8B")
        self.assertEqual((len(m), t), (40, 15))
        s = self.full["saturation_strata"]
        self.assertEqual(s["threshold_used"], 15)
        self.assertEqual(s["subsets"]["unsaturated_lt15"]["n_items"], 9)
        self.assertEqual(s["subsets"]["unsaturated_lt5"]["n_items"], 1)
        self.assertEqual(self.full["saturation_strata_cross_model"]["subsets"]["approve_side"]["n_items"], 2)
        with self.assertRaises(ValueError):
            A.strata_from_json(self.f("strata8.json"), "4B")
        d = read_json(self.f("strata8.json"))
        d["items"]["item_000"]["approve_side"] = False
        with open(self.f("bad.json"), "w") as fh:
            json.dump(d, fh)
        with self.assertRaisesRegex(ValueError, "disagree"):
            A.strata_from_json(self.f("bad.json"), "8B")

    def test_order_and_q1desc(self):
        oc = self.full["order_control"]
        lo, hi = oc["Delta_order"]["ci95"]
        self.assertTrue(lo <= 0.2 <= hi, (lo, hi))          # sign and size via the bank
        lo, hi = oc["Q1_desc"]["all_items"]["ci95"]
        self.assertTrue(lo <= -0.56 <= hi, (lo, hi))
        lo, hi = oc["B_adj"]["all_items"]["ci95"]
        self.assertTrue(lo <= -0.76 <= hi, (lo, hi))
        self.assertEqual(oc["B_adj"]["shared_items"]["n_items"], 40)
        with self.assertRaises(ValueError):                 # same v4 file twice
            A.q1desc_from_v4([self.f("v4.csv"), self.f("v4.csv")])
        with self.assertRaisesRegex(ValueError, "no column"):
            A.order_from_behaviour(self.f("order.csv"), self.f("bank.json"), member_col="set_id")

    def test_replication(self):
        self.assertEqual(self.full["replication_bf16"]["dtype"], "bfloat16")
        self.assertIn("family_A/H3", self.full["precision_sensitivity"])

    def test_missing_inputs_are_printed(self):
        msg = "not reproduced (input missing)"
        for k in ["saturation_strata", "saturation_strata_cross_model", "order_control",
                  "replication_bf16", "precision_sensitivity", "8B-4B"]:
            self.assertEqual(self.minimal[k], msg, k)
            self.assertIn(f"{k}: {msg}", self.log_min.getvalue())
        # probes need no extra file: they come from the behaviour CSV
        self.assertEqual(self.minimal["family_A"]["H3"]["registration"], "registered")
        self.assertIn(f"8B-4B: {msg}", self.log.getvalue())
        self.assertNotIn("order_control:", self.log.getvalue())

    def test_given_but_nonexistent_path_is_an_error(self):
        ok = [self.f("fp32.csv"), "--model", "8B", "--out", self.f("never.json"), "--schema", SCHEMA]
        for flag in ["--order", "--q1desc", "--replication", "--other-model", "--probes",
                     "--margins", "--margins-cross", "--schema"]:
            for bad in [self.f("no_such_file.csv"), ""]:
                err = io.StringIO()
                with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                    R.main(ok + [flag, bad, *FAST])
                self.assertNotEqual(cm.exception.code, 0, flag)
                self.assertIn(f"file does not exist: {flag}", err.getvalue())
        err = io.StringIO()         # one good and one bad q1desc part
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            R.main(ok + ["--q1desc", self.f("v4.csv"), self.f("typo.csv"), *FAST])
        self.assertFalse(os.path.exists(self.f("never.json")))

    def test_without_probes_rows_are_provisional(self):
        prov = "provisional (registration ungated)"
        raw = self.raw[self.raw.kind == "verdict"]
        raw.to_csv(self.f("noprobe.csv"), index=False)
        raw.assign(dtype="bfloat16").to_csv(self.f("noprobe16.csv"), index=False)
        log = io.StringIO()
        with contextlib.redirect_stderr(log):
            R.main([self.f("noprobe.csv"), "--model", "8B", "--out", self.f("np.json"), "--schema", SCHEMA,
                    "--replication", self.f("noprobe16.csv"), *FAST])
        res = read_json(self.f("np.json"))
        for r in (res, res["replication_bf16"]):
            gated = [r[b][n] for b in ("family_A", "family_C") for n in r[b]]
            self.assertEqual(len(gated), 11)
            for row in gated:
                self.assertEqual(row["verdict"], prov)
                self.assertEqual(row["holm_reject"], prov)
                self.assertFalse(row["counts_toward_reproduced"])
                for k in ("meets_pass_bar", "meets_kill_bar"):
                    self.assertIn(row.get(k, prov), [prov])
                self.assertNotIn("verdict_before_registration", row)
                self.assertNotIn("opposite_sign_label", row)
            e = r["reproduction_eligibility"]
            self.assertEqual(len(e["excluded_provisional"]), 11)
            self.assertEqual(sorted(e["eligible"]),
                             sorted(f"family_D_S-disc/{n}" for n in ["L", "S", "N", "pressure"]))
        self.assertEqual(res["title"]["code"], prov)
        self.assertEqual(res["kill_rule"]["triggered"], prov)
        self.assertEqual(res["headline"]["status"], prov)
        self.assertEqual(res["precision_sensitivity"]["family_A/H3"], prov)
        for path in ["family_A/H1", "family_C/Q1'", "title", "kill_rule", "headline"]:
            self.assertIn(f"{path}: {prov}", log.getvalue())

    def test_gated_rows_are_eligible(self):
        e = self.full["reproduction_eligibility"]
        self.assertEqual((len(e["eligible"]), e["excluded_provisional"]), (15, []))
        self.assertNotIn("provisional", self.log.getvalue())

    def test_missing_probe_level_is_provisional(self):
        p = A.probes_from_behaviour(self.raw)
        p[~((p.probe == "W") & (p.level == "Sys"))].to_csv(self.f("partial.csv"), index=False)
        with contextlib.redirect_stderr(io.StringIO()):
            R.main([self.f("fp32.csv"), "--model", "8B", "--out", self.f("partial.json"),
                    "--schema", SCHEMA, "--probes", self.f("partial.csv"), *FAST])
        res = read_json(self.f("partial.json"))
        self.assertEqual(res["family_A"]["H3"]["verdict"], "provisional (registration ungated)")
        self.assertEqual(res["family_A"]["H1"]["registration"], "registered")
        self.assertEqual(res["reproduction_eligibility"]["excluded_provisional"], ["family_A/H3"])

    def test_one_look_no_estimates_printed(self):
        for line in self.log.getvalue().splitlines():
            self.assertTrue("not reproduced" in line or line.startswith("wrote "), line)


if __name__ == "__main__":
    unittest.main(verbosity=2)
