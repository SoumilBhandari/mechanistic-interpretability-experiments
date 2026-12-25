"""scripts/sim_f1_stage0_page.py: the numbers that PREREG_F1_STAGE0.md addendum 3 and the page script quote from its
output (results/sim_f1_stage0_page.txt). CPU, seconds; the simulation itself is not rerun.
  nice -n 15 .venv/bin/python -B tests/test_sim_f1_stage0_page.py"""
import re, sys, unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import f1_stage0_page as P

TEXT = (ROOT / "results/sim_f1_stage0_page.txt").read_text()


class Quoted(unittest.TestCase):
    def test_the_forecast_rows_are_dearer_at_the_pre_launch_rates(self):
        """Addendum 3 item 4: 40 trunks at K = 4 cost about 88 and 186 batch GPU-h; 60 GPU-h buy about 25 and 9 trunks."""
        for trunk, cont, ask, buys in ((0.034, 0.011, 88, 25), (0.049, 0.026, 186, 9)):
            cost = P.C.full_gate(trunk, cont, 20.0, "A", P.C.gate_steps("A")) | {"charges": {"stage0": {"batch": 20.0}}}
            x = P.dearer(cost, {"no_arg_share": 0.35}, 40, 4)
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
        self.assertIn("up to 6 of 10 pilots", P.OUTCOMES["NOT_POWERED"][1])


if __name__ == "__main__":
    unittest.main()
