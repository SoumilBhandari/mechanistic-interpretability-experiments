"""scripts/sim_f1_stage1_slice.py against the registered simulation's own output. CPU, seconds.
  nice -n 15 .venv/bin/python -B tests/test_sim_f1_stage1_slice.py"""
import json, re, sys, unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import sim_f1_gate_checks_v3 as V
import sim_f1_stage1_slice as L

BASES = V.sizing_bases(V.g.load(V.CSV))


class Slice(unittest.TestCase):
    def test_reproduces_the_registered_rows_at_40_and_60(self):
        """Without a between-game SD the two simulations are the same model with other seeds."""
        rows = json.loads((ROOT / "results/sim_f1_gate_checks_v3.json").read_text())["sections"]["f1r_sizing"]["rows"]
        seen = 0
        for r in rows:
            if r["het"] == 0 and r["true_dPay"] == 0 and r["true_dR"] in L.EFFECTS:
                got = L.decide(BASES[r["baseline"]], r["true_dR"], 0.0, np.random.default_rng([7, seen]))
                for T in (40, 60):
                    for i, key in enumerate(("go", "no", "inc", "go_specific")):
                        self.assertAlmostEqual(got[T][i], r[f"T{T}_{key}"], delta=0.05, msg=(r["baseline"], r["true_dR"], T, key))
                    self.assertAlmostEqual(got[T][4], r[f"T{T}_hw"], delta=0.003)
                seen += 1
        self.assertEqual(seen, len(BASES) * len(L.EFFECTS))

    def test_the_stated_effect_is_the_population_mean(self):
        for base in BASES.values():
            for sd in L.SDS:
                self.assertAlmostEqual(V.mean_effect(base, L.shift(base, 0.2, sd), sd), 0.2, places=6)
        self.assertEqual(L.shift(base, 0.0, 0.15), 0.0)

    def test_probabilities_sum_to_one_and_more_trunks_help(self):
        got = L.decide(BASES["flat_0.70"], 0.2, 0.15, np.random.default_rng(3))
        for v in got.values():
            self.assertAlmostEqual(sum(v[:3]), 1.0)
        self.assertLess(got[9][0], got[15][0])
        self.assertLess(got[15][0], got[25][0])

    def test_rates_are_the_pre_launch_projections_batch_rows(self):
        text = (ROOT / "results/reads/f1_cache_sim/full_gate.txt").read_text()
        got = re.findall(r"^batch \(1x\), (cheap|expensive) end: per trunk agent-episode ([0-9.]+), per continuation ([0-9.]+) ", text, re.M)
        self.assertEqual([(float(a), float(b)) for _, a, b in got], [r[1:] for r in L.RATES])
        self.assertEqual([k for k, *_ in got], ["cheap", "expensive"])

    def test_trunks_for_by_hand(self):
        per = 0.65 * (20 * 0.034 + 4.3 * 0.011 * 48)
        self.assertEqual(L.trunks_for(60, 0.034, 0.011, 2, True), int((56 - 0.65 * 4.3 * 0.011 * 240) / per))
        self.assertEqual(L.trunks_for(60, 0.034, 0.011, 2, False), int(56 / per))
        self.assertEqual(L.trunks_for(60, 0.034, 0.011, 1, False), int(56 / (0.65 * (20 * 0.034 + 4.3 * 0.011 * 24))))
        self.assertEqual(L.trunks_for(60, 0.034, 0.011, 2, True, 1), int((56 - 4.3 * 0.011 * 240) / (per / 0.65)))
        self.assertEqual(L.trunks_for(3, 0.034, 0.011, 1, False), 0)


if __name__ == "__main__":
    unittest.main()
