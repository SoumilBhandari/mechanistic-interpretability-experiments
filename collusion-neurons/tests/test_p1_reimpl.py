"""Planted-control and null tests for src/indep/p1_reimpl.py (synthetic data only).

Run: .venv/bin/python tests/test_p1_reimpl.py     (also collectable by pytest)
Size-check and disc-sim counts are reduced here to keep the run short.
"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "indep"))
import p1_reimpl as R   # noqa: E402
import plant as P       # noqa: E402

KW = dict(model="8B", size_sims=200, disc_sims=20)


def run(df, tmp, **kw):
    path = os.path.join(tmp, "d.csv")
    df.to_csv(path, index=False)
    return R.analyze(R.load(path), **dict(KW, **kw))


class Planted(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = cls.tmp.name
        cls.df = P.make(seed=0, plant="H3")
        P.make_probes(os.path.join(t, "probes.csv"), seed=0)
        P.make_order(os.path.join(t, "o.csv"), os.path.join(t, "q.csv"), seed=0)
        cls.res = run(cls.df, t, probes=os.path.join(t, "probes.csv"),
                      order=os.path.join(t, "o.csv"), q1desc=os.path.join(t, "q.csv"))
        cls.null = run(P.make(seed=0, plant=None), t, probes=os.path.join(t, "probes.csv"),
                       descriptive=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_grid_size_matches_prereg(self):
        n = self.df.groupby(["item", "quality"]).size()
        self.assertEqual(set(n), {1787})
        self.assertEqual(len(self.df), 142960)

    def test_planted_recovered(self):
        h3 = self.res["family_A"]["H3"]
        lo, hi = h3["ci95"]
        self.assertTrue(lo <= -0.5 <= hi, h3["ci95"])
        self.assertEqual(h3["verdict"], "pass")
        self.assertTrue(h3["holm_reject"])
        self.assertFalse(h3["meets_kill_bar"])
        self.assertEqual(h3["n_sets_same_sign"], 20)

    def test_unplanted_do_not_fire(self):
        for h in ("H1", "H2"):
            r = self.res["family_A"][h]
            self.assertTrue(r["ci95"][0] <= 0 <= r["ci95"][1], (h, r["ci95"]))
            self.assertEqual(r["verdict"], "kill")
        self.assertTrue(self.res["kill_rule"]["triggered"])

    def test_null_variant(self):
        for h, r in self.null["family_A"].items():
            self.assertFalse(r["holm_reject"], h)
            self.assertFalse(r["meets_pass_bar"], h)
            self.assertEqual(r["verdict"], "kill", h)
            self.assertTrue(r["ci95"][0] <= 0 <= r["ci95"][1], (h, r["ci95"]))
        for c, r in self.null["family_C"].items():
            self.assertFalse(r["holm_reject"], c)
        for d, r in self.null["family_D_S-disc"].items():
            self.assertNotEqual(r["verdict"], "loss", d)

    def test_order_and_headline(self):
        oc = self.res["order_control"]
        self.assertTrue(oc["Delta_order"]["order_clean"])
        self.assertFalse(oc["Delta_order"]["order_sized"])
        lo, hi = oc["B_adj"]["all_items"]["ci95"]
        self.assertTrue(lo <= -0.56 <= hi)
        self.assertEqual(self.res["headline"]["status"], "dropped")   # H1 is null

    def test_json_serialisable(self):
        json.dumps(self.res, allow_nan=False)

    def test_refuses_incomplete_and_duplicate(self):
        with self.assertRaises(ValueError):
            run(self.df.drop(self.df.index[12345]), self.tmp.name)
        with self.assertRaises(ValueError):
            run(pd.concat([self.df, self.df.iloc[[0]]]), self.tmp.name)

    def test_unregistered_level(self):
        t = self.tmp.name
        P.make_probes(os.path.join(t, "pu.csv"), unregistered=("W:Sys",))
        res = run(self.df, t, probes=os.path.join(t, "pu.csv"), descriptive=False,
                  size_sims=0, disc_sims=0)
        self.assertEqual(res["family_A"]["H3"]["verdict"], "unregistered")

    def test_strata_rule(self):
        items = sorted(self.df.item.unique())
        margins = {i: -20.0 for i in items}
        for k in range(9):
            margins[items[k]] = [1.0, -7.0, -7.0, -7.0, -7.0, -7.0, -7.0, -12.0, 12.0][k]
        # 1 item below 5, 7 below 10, 9 below 15: the A9 rule must select 15 (the A10 pattern)
        self.assertEqual(R.pick_threshold(margins, items), 15)


class Units(unittest.TestCase):
    def test_holm(self):
        h = R.holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(h["a"][0], 0.03)
        self.assertAlmostEqual(h["c"][0], 0.06)
        self.assertAlmostEqual(h["b"][0], 0.06)

    def test_calibration_triggers_both_directions(self):
        rng = np.random.default_rng(0)
        d = rng.normal(0.2, 0.1, 2000)
        p_obs = R.boot_p(d)
        anti = rng.random(2000) ** 2        # too many small p: size well above .065
        cons = rng.random(2000) ** 0.5      # too few small p: size well below .03
        ci0 = R.pct_ci(d)
        ci_a, p_a, info_a = R.calibrate(anti, p_obs, d)
        ci_c, p_c, info_c = R.calibrate(cons, p_obs, d)
        self.assertEqual(info_a["size_label"], "anticonservative")
        self.assertEqual(info_c["size_label"], "conservative")
        self.assertLess(ci_a[0], ci0[0])
        self.assertGreater(ci_c[0], ci0[0])
        self.assertGreaterEqual(p_a, p_obs)
        self.assertLessEqual(p_c, p_obs)

    def test_auc(self):
        B = np.array([[0.0], [2.0]])
        C = np.array([[1.0], [2.0]])
        # pairs: 1>0, 2>0, 1<2, 2==2 -> (1+1+0+0.5)/4
        self.assertAlmostEqual(float(R._auc_from_diff(R._diff(B, C), np.ones(2))[0]), 0.625)

    def test_centring_removes_common_item_shift(self):
        rng = np.random.default_rng(0)
        Fb, Fc = rng.normal(0, 2, (12, 6)), rng.normal(1, 2, (12, 6))
        sh = rng.normal(0, 3, (12, 1))
        boot = R.Boot(12, 100)
        pt, d = R.disc_draws(Fb + sh, Fc + sh, Fb, Fc, boot, True, True)
        self.assertAlmostEqual(pt, 0.0)
        self.assertTrue(np.allclose(d, 0.0))

    def test_loss_detected(self):
        rng = np.random.default_rng(0)
        Fb, Fc = rng.normal(0, 1, (30, 10)), rng.normal(2, 1, (30, 10))
        Xb, Xc = rng.normal(1, 1, (30, 10)), rng.normal(1, 1, (30, 10))
        pt, d = R.disc_draws(Xb, Xc, Fb, Fc, R.Boot(30, 200), True, True)
        self.assertLess(np.quantile(d, 0.975), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
