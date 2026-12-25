"""scripts/sim_f1_stage0_page.py: the numbers that PREREG_F1_STAGE0.md addendum 3 and the page script quote from its
output (results/sim_f1_stage0_page.txt). CPU, seconds; the simulation itself is not rerun.
  nice -n 15 .venv/bin/python -B tests/test_sim_f1_stage0_page.py"""
import re, sys, unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import f1_stage0_page as P
import sim_f1_gate_checks_v3 as V
import sim_f1_stage0_page as O

TEXT = (ROOT / "results/sim_f1_stage0_page.txt").read_text()


class Quoted(unittest.TestCase):
    def test_the_forecast_rows_are_dearer_at_the_pre_launch_rates(self):
        """Addendum 3 item 4: 40 trunks at K = 4 cost about 88 and 186 batch GPU-h; 60 GPU-h buy about 25 and 9 trunks."""
        for trunk, cont, ask, buys in ((0.034, 0.011, 88, 25), (0.049, 0.026, 186, 9)):
            cost = P.C.full_gate(trunk, cont, 20.0, "A", P.C.gate_steps("A")) | {"charges": {"stage0": {"batch": 20.0}}}
            x = O.dearer(cost, {"no_arg_share": 0.35}, 40, 4)
            self.assertEqual((round(x["next_step_batch_gpuh"]), x["trunks_in_slice"]), (ask, buys))
            self.assertIn(f"({trunk} per trunk episode, {cont} per continuation), 40 trunks, 4 samples: {ask} GPU-h; "
                          f"the slice buys {buys} trunks", TEXT)

    def test_one_side_only_in_45_to_47_percent(self):
        """The page script's docstring: with both sides 0.15, the label names one side only in 45-47% of pilots."""
        rows = re.findall(r"^0\.\d\d  \+0\.15 / -0\.15 .*?\| (\d\.\d+) \| (\d\.\d+) \| (\d\.\d+) \| (\d\.\d+) \|", TEXT, re.M)
        self.assertEqual(len(rows), 4)
        shares = [float(a) + float(r) for _, a, r, _ in rows]
        self.assertGreaterEqual(min(shares), 0.445)
        self.assertLess(max(shares), 0.475)

    def test_the_hold_reports_registered_false_stop(self):
        """'up to 6 of 10 pilots': the registered k_projection's largest false stop at 60 trunks (0.594)."""
        text = (ROOT / "results/sim_f1_gate_checks_v3.txt").read_text().split("== k_projection")[1].split("\n== ")[0]
        stops = [float(m) for m in re.findall(r"^\S+\s+\d\.\d\d \d\.\d 60 \|.*\| [\d.]+ +[\d.]+ +[\d.]+ +([\d.]+) +\|", text, re.M)]
        self.assertGreater(len(stops), 20)
        self.assertEqual(round(10 * max(stops)), 6)


class OneStepRules(unittest.TestCase):
    """The size and price rules of the one-step stage 1, kept as the record behind addendum 3."""

    def trunks(self, hi, lo, n=4):
        return {f"t{i}": [dict(p={("verdict", "hi"): h / n, ("verdict", "lo"): l / n}, n={("verdict", "hi"): n, ("verdict", "lo"): n},
                               d_verdict=(h - l) / n) for h, l in zip(a, b)] for i, (a, b) in enumerate(zip(hi, lo))}

    def test_half_width_matches_the_registered_projection(self):
        rng = np.random.default_rng(1)
        for sd in (0.0, 0.3):
            for T in (40, 60):
                shift = rng.normal(0, sd, (10, 1))
                hi, lo = rng.binomial(4, np.clip(0.6 + shift, 0, 1), (10, 3)), rng.binomial(4, 0.4, (10, 3))
                self.assertAlmostEqual(O.half_width_k8(self.trunks(hi, lo), T), float(V.project_hw(hi, lo, T, 8)), places=12)

    def test_half_width_with_a_missing_state_and_a_missing_sample(self):
        t = self.trunks([[4, 2], [3, 1]], [[1, 1], [2, 2]])
        t["t0"].pop()
        t["t1"][0]["n"] = {k: 3 for k in t["t1"][0]["n"]}
        noise = np.mean([(0 + 0.25 * 0.75 / 3) / 1,
                         np.mean([0.75 * 0.25 / 2 + 0.25 / 2, 0.25 * 0.75 / 3 + 0.25 / 3]) / 2])
        var = max(np.var([0.75, 0.0], ddof=1) - noise, 0) + noise / 2
        self.assertAlmostEqual(O.half_width_k8(t, 40), P.S.stats.t.ppf(0.9875, 39) * 1.29 * np.sqrt(var / 40), places=12)

    def test_sizing(self):
        real = O.half_width_k8
        try:
            for effect, sd, hw, want in ((0.2, 0.05, None, ("A", 40, 4, True, True)), (0.1, 0.05, None, ("B", 60, 4, False, True)),
                                         (0.0, 0.05, None, ("C", 40, 4, True, True)), (0.2, 0.5, {40: 0.08}, ("A", 40, 8, True, True)),
                                         (0.2, 0.5, {40: 0.081, 60: 0.08}, ("A", 60, 8, False, True)),
                                         (0.2, 0.5, {40: 0.09, 60: 0.081}, ("A", 60, 8, False, False)), (0.1, 0.5, {60: 0.081}, ("B", 60, 8, False, False))):
                O.half_width_k8 = lambda t, T, margin=1.29: hw[T] * margin / 1.29
                self.assertEqual(tuple(O.sizing(effect, sd, None).values())[:5], want)
        finally:
            O.half_width_k8 = real

    def test_dearer_price(self):
        """By hand: stage 0 costs 10; rates 0.01."""
        def cost(which):
            return P.C.full_gate(0.01, 0.01, 10.0, which, P.C.gate_steps(which)) | {"charges": {"x": {"batch": 6.0}, "y": {"batch": 4.0}}}
        a, rest = cost("A"), 2400 + 440 + 800 + 2160 + 4.3 * (1920 + 240)                 # plan A without stage 1's own rows
        same = O.dearer(a, {"no_arg_share": 0.5}, 40, 4)
        self.assertAlmostEqual(same["full_gate_batch_gpuh"], a["full_gate_batch_gpuh"])
        self.assertAlmostEqual(same["next_step_batch_gpuh"], 4 + 0.65 * 0.01 * (800 + 4.3 * (1920 + 240)))
        self.assertEqual(same["trunks_in_slice"], int((60 - 4 - 0.65 * 0.01 * 4.3 * 240) / (0.65 * 0.01 * (20 + 4.3 * 48))))
        self.assertAlmostEqual(same["next_step_no_saving_gpuh"], 4 + 0.01 * (800 + 4.3 * (1920 + 240)))
        self.assertEqual(same["trunks_in_slice_no_saving"], int((60 - 4 - 0.01 * 4.3 * 240) / (0.01 * (20 + 4.3 * 48))))
        self.assertEqual(O.dearer(a | {"per_continuation": 1.0}, {"no_arg_share": 0.5}, 40, 4)["trunks_in_slice"], 0)
        self.assertEqual((same["exceeds"], same["share_is_exact"]), (False, True))
        got = O.dearer(a, {"share_upper": 0.1}, 60, 8)
        self.assertEqual((got["share_is_exact"], round(got["kept"], 9)), (False, 0.9))
        self.assertAlmostEqual(got["full_gate_batch_gpuh"], 14 + 0.9 * 0.01 * (rest + 1200 + 4.3 * 5760))
        self.assertAlmostEqual(got["next_step_high_ratio_gpuh"], 4 + 0.01 * (1200 + 8.7 * (5760 + 240)))
        at = lambda ratio, bf, fp: 14 + 0.01 * (bf + ratio * (fp + 240))                  # every step; the bf16 and fp32 rows of plan A
        bf, fp = (sum(s[i] for s in P.C.gate_steps("A")) for i in (1, 2))
        self.assertAlmostEqual(got["full_gate_no_saving_gpuh"], at(4.3, bf - 800 + 1200, fp - 1920 + 5760))
        self.assertAlmostEqual(got["full_gate_high_ratio_gpuh"], at(8.7, bf - 800 + 1200, fp - 1920 + 5760))
        self.assertAlmostEqual(got["next_step_batch_gpuh"], 4 + 0.9 * 0.01 * (1200 + 4.3 * (5760 + 240)))
        self.assertEqual(O.dearer(a, {"method": "not computable"}, 40, 4)["kept"], 1.0)
        b = cost("B")
        self.assertAlmostEqual(O.dearer(b, {"no_arg_share": 0.35}, 60, 4)["full_gate_batch_gpuh"], b["full_gate_batch_gpuh"])


if __name__ == "__main__":
    unittest.main()
