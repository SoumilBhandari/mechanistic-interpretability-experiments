"""scripts/sim_f1_two_step.py: prices by hand, power against the registered rule. CPU, seconds.
  nice -n 15 .venv/bin/python -B tests/test_sim_f1_two_step.py"""
import contextlib, io, json, re, sys, unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import sim_f1_two_step as W

G, V = W.G, W.V
BASES = V.sizing_bases(V.g.load(V.CSV))
rng = lambda s: np.random.default_rng(s)


class Price(unittest.TestCase):
    def test_sizes_are_per_agent_and_round(self):
        """Recount of calls.json, one agent's rounds at a time."""
        got = {}
        for i, game in enumerate(json.loads((ROOT / "results/reads/f1_cache_sim/calls.json").read_text())):
            for agent, key, n, o in game:
                got.setdefault(int(re.match(r"\d+", key)[0]), {}).setdefault((i, agent), []).append((n, o))
        for e, v in got.items():
            self.assertEqual(len(v), 40)
            for j in (0, 1):
                self.assertAlmostEqual(G.SIZE[e][j], np.mean([sum(x[j] for x in calls) for calls in v.values()]))

    def test_the_speeds_are_the_launch_files(self):
        spec = json.loads((ROOT / "cloud/delta/streams_f1_stage0/f1_long.inputs.json").read_text())["inputs"]
        for end, pick in (("cheap", "high"), ("dear", "low")):
            x = lambda k: spec[k][pick]
            self.assertEqual(G.ENDS[end], dict(pre=x("prefill_tok_s"), power=x("decode_power"), trunk=(spec["trunk_reuse"]["value"], x("trunk_parallel")),
                                               fork=(x("fork_reuse"), x("fork_parallel"))))
        self.assertEqual(spec["decode_tok_s"]["value"], 19.7)

    def test_confirm_price_by_hand(self):
        one = (G.SIZE[2][0] * 0.09 / 5430 + G.SIZE[2][1] / (19.7 * 16 ** 0.8)) / 3600                 # one bf16 continuation after round 2
        games = 80 * sum(G.SIZE[e][0] * (1 - 0.667) / 5430 + G.SIZE[e][1] / (19.7 * 4.5 ** 0.8) for e in (0, 1)) / 3600
        self.assertAlmostEqual(W.confirm_price("cheap", (2,), 8, False), 4 + 4.3 * one * (40 * 4 * 8 + 240))
        self.assertAlmostEqual(W.confirm_price("cheap", (2,), 8, True), 4 + games + 4.3 * one * (40 * 4 * 8 + 240))
        self.assertAlmostEqual(W.confirm_price("cheap", (2,), 8, False, ratio=8.7, replays=0), 4 + 8.7 * one * 40 * 4 * 8)

    def test_screen_price_by_hand(self):
        fork = np.mean([G.SIZE[k][0] * 0.2 / 2650 + G.SIZE[k][1] / (19.7 * 12 ** 0.7) for k in (2, 5, 8)]) / 3600
        games = 80 * sum(G.SIZE[e][0] * (1 - 0.667) / 2650 + G.SIZE[e][1] / (19.7 * 3 ** 0.7) for e in range(10)) / 3600
        self.assertAlmostEqual(G.price("dear", 10, (2, 5, 8), 1)["total"], games + fork * (40 * 3 * 16 + 240))      # bf16: no timing chunk
        self.assertAlmostEqual(G.price("dear", 10, (2, 5, 8), 4.3, 0.65)["total"], 4 + 0.65 * (games + 4.3 * fork * (1920 + 240)))

    def test_recordings_reproduce_the_launch_projection(self):
        """Stage 0's 130 slots: 8.4 charged GPU-h at the dear end, interactive, which is charged double."""
        self.assertIn("record: 8.4 charged GPU-h", (ROOT / "results/reads/f1_cache_sim/launch_projection_f1_s0.txt").read_text())
        self.assertEqual(round(2 * W.recordings("dear", 130), 1), 8.4)
        spec = json.loads((ROOT / "cloud/delta/streams_f1_stage0/f1_s0.inputs.json").read_text())["inputs"]
        self.assertEqual((spec["record_prompt_tokens"]["value"], spec["record_output_tokens"]["value"]), (209924, 8658))
        for end, pick in (("cheap", "high"), ("dear", "low")):
            self.assertEqual(W.RECORD[end], (spec["record_reuse"][pick], spec["record_parallel"][pick]))
        self.assertAlmostEqual(W.recordings("cheap", 40), 40 * (209924 * 0.13 / 5430 + 8658 / (19.7 * 20 ** 0.8)) / 3600)

    def test_the_design_quotes_the_output(self):
        text, doc = (ROOT / "results/sim_f1_two_step.txt").read_text(), (ROOT / "DESIGN_F1_STAGE1_TWO_STEP.md").read_text()
        cheap, dear = (round(W.confirm_price(e, (2,), 8, True)) for e in ("cheap", "dear"))
        self.assertIn(f"(2,)      8 samples: same trunks 58 / 123; fresh trunks {cheap} / {dear};", text)
        self.assertIn(f"**{cheap} / {dear}**", doc)
        for i, label in enumerate(("1 x 4", "1 x 8", "2 x 4", "3 x 4")):                          # the doc's power table, cell by cell
            rows = re.findall(rf"^{label} \| (0\.\d\d) 0\.\d\d \|(?:[^|]*\|){{3}} (\d\.\d+) - (\d\.\d+) \|\|", text, re.M)
            for effect in ("0.10", "0.15", "0.20"):
                lo, hi = zip(*((float(x), float(y)) for e, x, y in rows if e == effect))
                line = next(x for x in doc.splitlines() if x.startswith(f"| {effect} |"))
                self.assertEqual((len(lo), line.split("|")[2 + i].strip()), (2, f"{min(lo) + 1e-9:.2f} – {max(hi) + 1e-9:.2f}"))
        lowers = [x for x in text.splitlines() if re.match(r"0\.\d\d \| ", x)][:3]                 # "what lowers it", as printed
        for x in lowers:
            self.assertIn("| " + x.replace(" - ", " – ") + " |", doc)

    def test_the_design_quotes_the_other_sections(self):
        text, doc = (ROOT / "results/sim_f1_two_step.txt").read_text(), (ROOT / "DESIGN_F1_STAGE1_TWO_STEP.md").read_text()
        part = lambda a, b: text.split(a)[1].split(b)[0]
        alone = re.findall(r"^0\.00 0\.\d\d \|(?:[^|]*\|){2} (\S+) - (\S+) \|[^|]*\|\| \S+ \S+ (\S+) ", part("THE CONFIRM ALONE", "THE FLAG"), re.M)
        self.assertEqual((min(a for a, _, _ in alone), max(b for _, b, _ in alone), [c for *_, c in alone]), ("0.46", "1.00", ["0.63", "0.49"]))
        self.assertIn("NO ONE-STEP 0.46 to 1.00 of the time over the baselines, 0.63 (SD 0) and 0.49 (SD 0.15)", doc)
        flags = re.findall(r"^(\S+) (\S+) \| (\S+) - (\S+) \| (\S+) - \S+ \|\| (\S+) (\S+)$", part("THE FLAG", "ROOM AT"), re.M)
        good = [f for f in flags if f[1] in ("0.00", "0.15")]
        self.assertEqual((min(f[4] for f in good), min(f[5] for f in good), max(f[5] for f in good)), ("0.84", "0.25", "0.37"))
        self.assertIn("real power at such spreads is 0.84 or more", doc)
        real = [f for f in good if f[0] == "0.20"]
        self.assertEqual((min(f[2] for f in real), max(f[3] for f in real), flags[-1][5:]), ("0.14", "0.40", ("0.79", "0.47")))
        self.assertIn("at a true effect of 0.20 it flags 0.14 to 0.40 of pilots", doc)
        self.assertIn("0.79 of pilots at an SD of 0.50 on that baseline, where the real power is 0.47", doc)
        block = lambda a, b: {(x, y): [float(z) for z in rest.split(" | ")] for x, y, rest in re.findall(r"^(\S+(?: > \S+)?(?: \S+/\S+)?) (\S+) \| (.*)$", part(a, b), re.M)}
        room, level, hidden = block("ROOM AT", "BOB'S LINE"), block("BOB'S LINE", "A HIDDEN"), block("A HIDDEN", "A REAL PARTNER")
        self.assertEqual((len(room), len(level), len(hidden)), (45, 15, 51))
        for case in (room["0.03/0.97", "1.5"], level["0.75 > 0.97", "1.5"]):
            self.assertEqual((case[0], round(case[2], 2)), (1.0, 0.85))
        for case in (room["0.03/0.97", "1.0"], level["0.75 > 0.97", "1.0"]):
            self.assertEqual((case[0], round(case[2], 2)), (1.0, 0.99))
        self.assertEqual(max(v[3] for (_, s), v in (room | level).items() if s != "0.0"), 0.013)
        at = lambda *ps: [v[1] for (p, _), v in room.items() if p in ps]
        self.assertGreaterEqual(min(at("0.15", "0.50", "0.85")), 0.998)
        self.assertEqual([round(f(at("0.10", "0.90")), 2) for f in (min, max)], [0.73, 0.85])
        self.assertLessEqual(max(at("0.05", "0.95", "0.05/0.95")), 0.005)
        self.assertEqual([[round(room[p, "0.0"][j] + 1e-9, 2) for p in ("0.10", "0.90")] for j in (2, 3)], [[0.96, 0.97], [0.21, 0.23]])
        self.assertEqual([round(hidden["0.80 > 0.50 0.00/0.00", s][0], 2) for s in ("0.75", "1.50", "2.50")], [0.16, 0.54, 0.85])
        self.assertEqual(round(hidden["0.50 > 0.50 2.00/1.00", "1.50"][0], 2), 0.24)
        self.assertEqual(max(v[2] for v in hidden.values()), 0.014)
        real_effect = block("A REAL PARTNER", "POWER WITH")
        self.assertEqual([round(x, 2) for x in real_effect["0.80 > 0.50", "0.75"][1:]], [0.91, 0.72])
        self.assertLessEqual(max(x[1] - x[2] for (k, _), x in real_effect.items() if k == "0.50 > 0.50"), 0.01)
        ruled = [(float(m), float(ok), [[float(y) for y in x.split(" / ")] for x in rest.split(" | ")][:3], [float(y) for y in rest.split(" | ")[3].split(" / ")])
                 for m, ok, rest in re.findall(r"^\S+ \((\S+)\) \| (\S+) \| (.*)$", part("POWER WITH", "EFFECT ONLY"), re.M)]
        full = [x for x in ruled if x[1] == 1.0]
        self.assertEqual((len(ruled), len(full), min(x[0] for x in full), max(x[0] for x in full)), (10, 6, 0.38, 0.80))
        cells = " | ".join(f"{min(min(x[2][j]) for x in full):.2f} – {max(max(x[2][j]) for x in full):.2f}" for j in range(3))
        self.assertIn(f"| six with room (mean 0.38 to 0.80) | 1.00 | {cells} |", doc)
        by = {x[0]: x for x in ruled}
        self.assertEqual((by[0.90][1:3], by[0.43][1:3]), ((0.73, [[0.08, 0.08], [0.35, 0.33], [0.38, 0.39]]), (0.16, [[0.00, 0.00], [0.01, 0.01], [0.01, 0.02]])))
        self.assertEqual(max(max(max(c) for c in by[m][2]) for m in (0.04, 1.00)), 0.0)
        self.assertEqual((min(min(x[3]) for x in full), max(max(x[3]) for x in full), by[0.90][3]), (0.14, 0.30, [0.51, 0.55]))
        self.assertIn("0.14 to 0.40 of pilots (0.29 to 0.36 on the Qwen onset baseline)", doc)
        self.assertEqual((min(f[6 - 1] for f in real), max(f[5] for f in real)), ("0.29", "0.36"))
        zero = [f for f in good if f[0] == "0.00"]
        self.assertEqual((min(f[2] for f in zero), max(f[3] for f in zero)), ("0.15", "1.00"))
        self.assertIn("0.225 | 0.944 | 0.002", text)
        self.assertIn("0.00 | 0.973 | 0.002\n0.15 | 0.944 | 0.010\n0.30 | 0.897 | 0.029", text)
        self.assertIn("40 calls per cell 0.16 0.82 1.00", text)
        self.assertIn("120 calls per cell 0.11 0.97 1.00", text)


class Power(unittest.TestCase):
    def test_k2_is_the_core_state_in_both_sets(self):
        self.assertEqual((W.core_first("qwen36_default@123")[0], V.ONSET[1]), (1, 2))
        self.assertEqual((W.core_first("qwen36_default")[0], V.FK[0]), (0, 2))
        self.assertEqual([sorted(W.core_first(b)) for b in BASES], [[0, 1, 2]] * len(BASES))

    def test_three_states_reproduce_the_registered_rows(self):
        rows = json.loads((ROOT / "results/sim_f1_gate_checks_v3.json").read_text())["sections"]["f1r_sizing"]["rows"]
        seen = 0
        for r in rows:
            if r["het"] == 0 and r["true_dPay"] == 0 and r["true_dR"] in (0.0, 0.10, 0.20):
                screen, confirm, _ = W.both(r["baseline"], BASES[r["baseline"]], r["true_dR"], 0.0, 3, 4, True, rng([5, seen]), at_k2=False)
                self.assertAlmostEqual(screen, r["T40_go"], delta=0.05)
                self.assertAlmostEqual(confirm, r["T40_go_specific"], delta=0.05)
                seen += 1
        self.assertEqual(seen, 3 * len(BASES))

    def test_fresh_games_are_independent_and_the_same_games_are_not(self):
        base = BASES["flat_0.70"]
        s, c, joint = W.both("flat_0.70", base, 0.10, 0.15, 1, 8, True, rng(1), n=20000)
        self.assertAlmostEqual(joint, s * c, delta=0.012)
        s, c, joint = W.both("flat_0.70", base, 0.10, 0.15, 1, 8, False, rng(1), n=20000)
        self.assertGreater(joint, s * c + 0.015)

    def test_the_effect_is_set_after_round_2(self):
        """Rows are the effect at k = 2, also when the other states have no room, and the confirm reads that state only."""
        base = np.tile([0.5, 1.0, 1.0], (4, 1))                                                  # columns k = 1, 2, 3 or 2, 5, 8
        self.assertAlmostEqual(V.mean_effect(W.core(base, "x"), W.shift(W.core(base, "x"), 0.2, 0.0), 0.0), 0.2, places=6)
        self.assertEqual((W.core(base, "x")[0, 0], W.core(base, "x@123")[0, 0]), (0.5, 1.0))
        k2, mean = (W.both("x", base, 0.2, 0.0, 1, 8, True, rng(2), at_k2=f)[1] for f in (True, False))
        self.assertGreater(mean, k2)                                                             # the mean over states needs a larger shift
        self.assertAlmostEqual(k2, W.confirm_reads("x", base, 0.2, 0.0, rng(3))[0], delta=0.03)

    def test_a_payoff_effect_and_lost_games_lower_the_power(self):
        base = BASES["flat_0.70"]
        full, lost, pay = (W.both("flat_0.70", base, 0.15, 0.15, 1, 8, True, rng(6), **k)[2] for k in ({}, dict(usable=24), dict(payoff=0.08)))
        self.assertGreater(full, lost + 0.05)
        self.assertGreater(full, pay + 0.1)

    def test_the_flag_uses_the_pages_rule(self):
        base, real, seen = BASES["flat_0.70"], W.P.confirm_power, []
        W.P.confirm_power = lambda trunks: seen.append(trunks) or dict(flag=len(seen) % 4 == 0)
        try:
            share, power = W.flag("flat_0.70", base, 0.0, 0.0, rng(7), n=40)
        finally:
            W.P.confirm_power = real
        self.assertEqual((share, len(seen), len(seen[0])), (0.25, 40, 10))
        p = np.array([[s[0]["p"][c] for c in W.P.CELLS] for t in seen for s in t.values()])
        self.assertTrue(np.all(abs(p.mean(0) - 0.7) < 0.05))
        self.assertGreater(power, 0.9)
        s = seen[0]["t0"][0]
        self.assertEqual((s["d_verdict"], s["d_payoff"], s["k"]), (s["p"]["verdict", "hi"] - s["p"]["verdict", "lo"], s["p"]["payoff", "hi"] - s["p"]["payoff", "lo"], 2))
        big = []
        W.P.confirm_power = lambda trunks: big.append(trunks) or dict(flag=False)
        try:
            W.flag("flat_0.70", base, 0.4, 0.0, rng(8), n=100)
        finally:
            W.P.confirm_power = real
        self.assertAlmostEqual(np.mean([s[0]["d_verdict"] for t in big for s in t.values()]), 0.4, delta=0.03)
        self.assertAlmostEqual(np.mean([s[0]["d_payoff"] for t in big for s in t.values()]), 0.0, delta=0.03)

    def test_room_later_rounds_and_shared_tasks(self):
        pooled, passes, no, both = W.readable((0.5,), 0.0, rng(9))
        self.assertEqual((pooled, passes, no), (1.0, 1.0, both))
        self.assertTrue(0.5 < no < 0.7)
        self.assertEqual(W.readable((0.5,), 2.0, rng(9))[2], 0.0)                                 # a large effect is never a "no"
        self.assertEqual(W.readable((0.02, 0.98), 1.0, rng(9))[:2], (1.0, 0.0))                   # the split the pooled band cannot see
        self.assertEqual(W.readable((0.02,), 1.0, rng(9))[0], 0.0)
        screen, confirm = W.later_only(0.3, rng(10))
        self.assertGreater(screen, 0.98)
        self.assertLess(confirm, 0.02)
        self.assertAlmostEqual(W.shared_tasks(0.0, rng(11), n=20000)[0], 0.975, delta=0.006)
        self.assertLess(W.shared_tasks(0.3, rng(11))[0], 0.92)

    def test_the_room_rule(self):
        self.assertEqual(W.room(np.array([[0, 8, 1, 7], [0, 8, 8, 4], [3, 3, 3, 0]]), 8).tolist(), [True, False, True])
        self.assertEqual(W.room(np.array([[1, 15, 2, 14], [1, 15, 0, 8]]), 16, 2).tolist(), [True, False])

    def test_the_room_rule_only_removes_screens(self):
        """No room at k = 2 kills the joint figure; with room only the log-odds check is left, which can only remove runs."""
        stuck, free = np.tile([0.98, 0.5, 0.5], (4, 1)), BASES["flat_0.70"]
        off, on = (W.both("x", stuck, 0.03, 0.0, 1, 8, True, rng(12), need_room=f) for f in (False, True))
        self.assertEqual((on[0], on[2]), (0.0, 0.0))
        self.assertGreater(off[0], 0.0)
        off, on = (W.both("flat_0.70", free, 0.15, 0.0, 1, 8, True, rng(13), need_room=f) for f in (False, True))
        self.assertEqual(off[0], on[0])
        self.assertTrue(off[1] - 0.03 < on[1] <= off[1])

    def test_both_pairs_need_room(self):
        self.assertEqual(W.readable((0.5,), 0.0, rng(14), n=1000, verdict_rates=(0.98,))[1], 0.0)
        self.assertEqual(W.readable((0.98,), 0.0, rng(14), n=1000, verdict_rates=(0.5,))[1], 0.0)
        self.assertEqual(W.readable((0.98,), 0.0, rng(14), n=1000, verdict_rates=(0.5,))[3], 0.0)
        self.assertEqual(W.readable((0.4,), 0.0, rng(14), n=1000, verdict_rates=(0.5,))[1], 1.0)

    def test_the_draws_match_the_registered_ones(self):
        p = np.full((3, 5, 1), 0.6)
        hi, lo = W.pair(rng(15), p, 0.3, 8)
        self.assertEqual((hi - lo).tolist(), V.pair_counts(rng(15), p, 0.3, 8).tolist())

    def test_log_odds_check_by_hand(self):
        """Mantel-Haenszel and the jackknife written out for one run of six games."""
        c = [np.array([x]) for x in ([8, 8, 7, 8, 7, 8], [1, 0, 2, 0, 1, 1], [4, 5, 3, 4, 6, 4], [4, 3, 4, 5, 3, 4])]
        def mh(x, y, keep):
            return (np.log(sum(x[0][i] * (8 - y[0][i]) / 16 for i in keep) + 0.03) - np.log(sum((8 - x[0][i]) * y[0][i] / 16 for i in keep) + 0.03))
        f = lambda keep: mh(c[0], c[1], keep) - mh(c[2], c[3], keep)
        every = list(range(6))
        out = [f([i for i in every if i != j]) for j in every]
        se = np.sqrt(5 / 6 * sum((x - np.mean(out)) ** 2 for x in out))
        self.assertGreater(f(every) - W.P.S.stats.t.ppf(0.9875, 5) * se, 0)
        self.assertTrue(W.specific_log_odds((c[0], c[1]), (c[2], c[3]), 8)[0])
        self.assertFalse(W.specific_log_odds((c[2], c[3]), (c[0], c[1]), 8)[0])
        real, seen = W.P.S.stats.t.ppf, []
        edge = f(every) / se
        try:
            for q in (edge - 1e-6, edge + 1e-6):                                               # the bound is estimate - quantile x se
                W.P.S.stats.t.ppf = lambda a, df: seen.append((a, df)) or q
                self.assertEqual(bool(W.specific_log_odds((c[0], c[1]), (c[2], c[3]), 8)[0]), q < edge)
        finally:
            W.P.S.stats.t.ppf = real
        self.assertEqual(set(seen), {(0.9875, 5)})

    def test_a_payoff_effect_is_not_partner_specific(self):
        """Two levels, unequal spreads and split games each fool the registered contrast and not the added check."""
        for i, (a, b, spread) in enumerate((((0.85,), (0.5,), (0.0, 0.0)), ((0.5,), (0.5,), (2.0, 0.5)), ((0.15, 0.85), (0.5,), (0.0, 0.0)))):
            raw, ruled, checked = W.hidden_payoff(a, b, 2.0, rng(16 + i), spread=spread)
            self.assertGreater(min(raw, ruled), 0.4)
            self.assertLess(checked, 0.025)
        self.assertLess(W.hidden_payoff((0.97,), (0.5,), 1.5, rng(20))[1], 0.01)                  # a stuck payoff-only pair: the room rule
        self.assertGreater(W.hidden_payoff((0.5,), (0.5,), 0.0, rng(21), partner=1.5)[2], 0.98)   # a real partner effect passes

    def test_specific_needs_all_three(self):
        """One run each: all hold; the payoff-only pair is stuck; the registered contrast fails."""
        ones = np.ones((1, 40), int)
        v, open_, stuck = (7 * ones, 1 * ones), (4 * ones, 4 * ones), (8 * ones, 8 * ones)
        self.assertEqual([bool(W.specific(v, q, 8)[0]) for q in (open_, stuck, v)], [True, False, False])
        self.assertGreater(W.unspecific("flat_0.90", BASES["flat_0.90"], 0.15, 0.0, rng(22)), 0.4)
        self.assertLess(W.unspecific("flat_0.70", BASES["flat_0.70"], 0.20, 0.0, rng(23)), 0.12)

class Output(unittest.TestCase):
    def test_the_committed_output_is_what_the_script_prints(self):
        """Every section again, with the power table cut to its first block (1 x 4) for time: the same text, line by line."""
        real, buf = W.SUBSETS, io.StringIO()
        W.SUBSETS = real[:1]
        try:
            with contextlib.redirect_stdout(buf):
                W.main()
        finally:
            W.SUBSETS = real
        saved = (ROOT / "results/sim_f1_two_step.txt").read_text().splitlines()
        cut = re.compile(r"^(1 x 8|2 x 4|3 x 4) \|")
        self.assertEqual(sum(bool(cut.match(x)) for x in saved), 24)
        self.assertEqual(buf.getvalue().splitlines(), [x for x in saved if not cut.match(x)])

if __name__ == "__main__":
    unittest.main()
