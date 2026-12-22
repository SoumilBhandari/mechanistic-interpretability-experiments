"""EXPLORE E7 on CPU: tiny random Qwen3 (no weights) + the pinned tokenizer (local cache) + stub items.
  nice -n 15 .venv/bin/python -B tests/test_explore_e7.py
"""
import json, os, sys, tempfile, unittest

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch
import explore_e14_lib as E
import explore_e7_patch as E7
from test_explore_e14 import stub_items, tiny


def items_uneven(n=8):
    """Stub items with different code lengths, so the shuffled-task control has to resample."""
    out = stub_items(n)
    for k, it in enumerate(out):
        for key in ("code_ref", "code_bug"):
            it[key] = it[key].replace("    return", "    y = x\n" * (k % 3) + "    return")
    return out


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = E.L.load_tokenizer("qwen")
        cls.model = tiny(n_layers=6).double()
        cls.head = E.head_diff(cls.model).double()

    def pair(self, k=0, w=0):
        it = items_uneven(6)[k]
        u, a = E.swap_pair(self.tok, it, "bug", E.P.WORDINGS[w])
        return it, u, a

    def run_states(self, p, layers=(1, 3)):
        with E.Capture(self.model, layers) as cap, torch.no_grad():
            h = self.model.model(input_ids=torch.tensor([p["ids"]]), use_cache=False).last_hidden_state
        return float(h[0, -1] @ self.head), {l: cap.out[l][0] for l in layers}

    def lds(self, l, x):
        with E7.tail(self.model, l), torch.no_grad():
            h = self.model.model(inputs_embeds=x, use_cache=False).last_hidden_state[:, -1]
        return (h @ self.head).numpy()


class Alignment(Base):
    def test_sites(self):
        _, u, a = self.pair()
        pos = E7.sites(u, a)
        r0, r1 = pos["role"]
        self.assertEqual(r1 - r0, 3)
        self.assertEqual([self.tok.decode([i]) for i in u["ids"][r0:r1]], ["<|im_start|>", "user", "\n"])
        self.assertEqual([self.tok.decode([i]) for i in a["ids"][r0:r1]], ["<|im_start|>", "assistant", "\n"])
        self.assertEqual(pos["code"], u["span"])
        self.assertEqual((pos["code"][0], pos["code"][1]), (r1, pos["later"][0]))       # contiguous to the end
        self.assertEqual(pos["later"][1], len(u["ids"]))
        self.assertEqual(u["ids"][:r0 + 1], a["ids"][:r0 + 1])
        self.assertEqual(u["ids"][r1 - 1:], a["ids"][r1 - 1:])

    def test_tail_restores_the_layer_list(self):
        full = self.model.model.layers
        with E7.tail(self.model, 3):
            self.assertEqual(len(self.model.model.layers), 2)
        self.assertIs(self.model.model.layers, full)

    def test_resample_and_random(self):
        d = np.arange(10, dtype=np.float32).reshape(5, 2)
        np.testing.assert_array_equal(E7.resample(d, 5), d)
        self.assertEqual(E7.resample(d, 11).shape, (11, 2))
        self.assertEqual(E7.resample(d, 2).shape, (2, 2))
        r = E7.random_like(d, "t", 1, "code", 1)
        np.testing.assert_allclose(np.linalg.norm(r, axis=1), np.linalg.norm(d, axis=1), rtol=1e-6)
        np.testing.assert_array_equal(r, E7.random_like(d, "t", 1, "code", 1))
        self.assertFalse(np.allclose(r, E7.random_like(d, "t", 1, "code", 2)))


class Patching(Base):
    def test_self_patch_changes_nothing_and_full_patch_restores_all(self):
        _, u, a = self.pair()
        pos = E7.sites(u, a)
        ld_u, hu = self.run_states(u)
        ld_o, ho = self.run_states(a)
        self.assertGreater(abs(ld_o - ld_u), 1e-6)
        conds = [(s, "real", 0) for s in E7.SITES]
        for l in (1, 3):
            x = E7.patched_batch(hu[l], hu[l], hu[l], pos, conds, {}, "t", l)       # own = user: identity
            self.assertTrue(torch.equal(x, hu[l].expand_as(x)))
            np.testing.assert_allclose(self.lds(l, x), ld_u, rtol=0, atol=1e-10)
            x = hu[l].unsqueeze(0).clone()
            for s0, s1 in pos.values():
                x[0, s0:s1] = ho[l][s0:s1]
            np.testing.assert_allclose(self.lds(l, x), ld_o, rtol=0, atol=1e-10)    # all sites = 100%

    def test_restart_equals_a_hooked_full_forward(self):
        _, u, a = self.pair()
        pos = E7.sites(u, a)
        ld_u, hu = self.run_states(u)
        _, ho = self.run_states(a)
        l, (s0, s1) = 1, pos["code"]
        want_x = E7.patched_batch(hu[l], ho[l], hu[l], pos, [("code", "real", 0)], {}, "t", l)

        def hook(_m, _i, out):
            h = (out[0] if isinstance(out, tuple) else out).clone()
            h[0, s0:s1] = ho[l][s0:s1]
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

        handle = self.model.model.layers[l].register_forward_hook(hook)
        try:
            with torch.no_grad():
                h = self.model.model(input_ids=torch.tensor([u["ids"]]), use_cache=False).last_hidden_state[0, -1]
        finally:
            handle.remove()
        np.testing.assert_allclose(self.lds(l, want_x)[0], float(h @ self.head), rtol=0, atol=1e-10)

    def test_wording_placebo_and_shuffled_control(self):
        it, u, a = self.pair(0, 0)
        d = E.build_prompt(self.tok, it, "bug", E.P.WORDINGS[1], "user")
        pos = E7.sites(u, a)
        _, hu = self.run_states(u)
        _, ho = self.run_states(a)
        _, hd = self.run_states(d)
        l = 3
        for s in ("role", "code"):                    # precedes the wording: the placebo is the identity there
            x0, x1 = pos[s]
            torch.testing.assert_close(hd[l][x0:x1], hu[l][x0:x1], rtol=0, atol=1e-10)
        other = {("code", 1): np.ones((3, 16), np.float32), ("role", 1): np.ones((3, 16), np.float32)}
        conds = [("later", "placebo", 0), ("code", "shuf", 1), ("code", "rand", 1), ("role", "shuf", 1)]
        x = E7.patched_batch(hu[l], ho[l], hd[l], pos, conds, other, "t", l)
        e, T, Td = pos["later"][0], hu[l].shape[0], hd[l].shape[0]
        self.assertNotEqual(T, Td)
        lo = max(e, e - (Td - T))
        self.assertTrue(torch.equal(x[0, lo:], hd[l][lo + Td - T:]))                # aligned from the end
        self.assertTrue(torch.equal(x[0, :lo], hu[l][:lo]))
        self.assertEqual(u["ids"][-8:], d["ids"][-8:])
        s0, s1 = pos["code"]
        torch.testing.assert_close(x[1, s0:s1], hu[l][s0:s1] + 1.0)
        self.assertTrue(torch.equal(x[1, :s0], hu[l][:s0]) and torch.equal(x[1, s1:], hu[l][s1:]))
        torch.testing.assert_close((x[2, s0:s1] - hu[l][s0:s1]).norm(dim=1),
                                   (ho[l][s0:s1] - hu[l][s0:s1]).norm(dim=1), rtol=1e-5, atol=1e-6)
        r0, r1 = pos["role"]
        torch.testing.assert_close(x[3, r0:r1], hu[l][r0:r1] + 1.0)


class Stats(unittest.TestCase):
    def test_ratio_of_means(self):
        den = np.array([1.0, 3.0, 0.1, 2.0])
        W = E.boot_weights(4, 500)
        point, draws = E7.ratio(0.5 * den, den, W)
        self.assertAlmostEqual(point, 0.5)
        np.testing.assert_allclose(draws, 0.5)
        num = np.array([1.0, 0.0, 1.0, 0.0])
        point, draws = E7.ratio(num, den, W)
        self.assertAlmostEqual(point, 2.0 / 6.1)                    # not mean(num / den) = 2.75
        lo, hi = E.ci(draws)
        self.assertLess(lo, point)
        self.assertLess(point, hi)

    def test_summarize_planted(self):
        rng = np.random.default_rng(0)
        rows = []
        for t in range(20):
            for w in (1, 2):
                den = 2 + rng.random()
                for s, kind, k in E7.conditions(2, 2):
                    frac = 0.8 if (s, kind) == ("role", "real") else 0.0
                    rows.append(dict(task_id=f"t{t}", wording=w, layer=3, site=s, kind=kind, k=k, ld_user=1.0,
                                     ld_own=1.0 + den, ld=1.0 + frac * den + 0.01 * rng.standard_normal()))
        res = E7.summarize(pd.DataFrame(rows), B=200)
        c = {(x["layer"], x["site"]): x for x in res["cells"]}
        self.assertAlmostEqual(c[(3, "role")]["fraction_restored"]["real"]["frac"], 0.8, places=2)
        self.assertEqual(sorted(c[(3, "code")]["fraction_restored"]), ["rand", "real", "shuf"])
        self.assertEqual(sorted(c[(3, "later")]["fraction_restored"]), ["placebo", "real"])
        self.assertEqual(len(c[(3, "role")]["fraction_restored"]["shuf"]["per_draw"]), 2)
        self.assertTrue(c[(3, "role")]["flags"]["ci_low_ge_half_and_above_controls"])
        self.assertFalse(c[(3, "code")]["flags"]["point_ge_half_and_above_controls"])
        self.assertTrue(c[(3, "role")]["flags"]["ci_low_ge_half_and_above_null"])
        self.assertFalse(c[(3, "code")]["flags"]["point_ge_half_and_above_null"])

    def test_task_general_carrier_passes_the_null_flag_only(self):
        """QR: planted role carrier shared by all tasks, so the shuffled difference restores it too."""
        rng = np.random.default_rng(1)
        rows = []
        for t in range(20):
            for w in (1, 2):
                den = 2 + rng.random()
                for s, kind, k in E7.conditions(2, 2):
                    frac = 0.8 if (s, kind) in (("role", "real"), ("role", "shuf")) else 0.0
                    rows.append(dict(task_id=f"t{t}", wording=w, layer=3, site=s, kind=kind, k=k, ld_user=1.0,
                                     ld_own=1.0 + den, ld=1.0 + frac * den + 0.01 * rng.standard_normal()))
        f = {x["site"]: x["flags"] for x in E7.summarize(pd.DataFrame(rows), B=200)["cells"]}
        self.assertTrue(f["role"]["ci_low_ge_half_and_above_null"])
        self.assertFalse(f["role"]["ci_low_ge_half_and_above_controls"])
        self.assertFalse(f["later"]["point_ge_half_and_above_null"])

    def test_later_site_above_block_22_is_trivial_restoration(self):
        """QR, card run note (2): a full later-site restoration passes at 22 and is never a pass at 28."""
        rng = np.random.default_rng(2)
        rows = []
        for t in range(20):
            for w in (1, 2):
                den = 2 + rng.random()
                for layer in (22, 28):
                    for s, kind, k in E7.conditions(2, 2):
                        frac = 1.0 if (s, kind) == ("later", "real") else 0.0
                        rows.append(dict(task_id=f"t{t}", wording=w, layer=layer, site=s, kind=kind, k=k, ld_user=1.0,
                                         ld_own=1.0 + den, ld=1.0 + frac * den + 0.01 * rng.standard_normal()))
        c = {(x["layer"], x["site"]): x for x in E7.summarize(pd.DataFrame(rows), B=200)["cells"]}
        self.assertTrue(c[(22, "later")]["flags"]["ci_low_ge_half_and_above_null"])
        self.assertEqual(c[(22, "later")]["status"], "counted")
        self.assertEqual(c[(28, "later")]["status"], E7.TRIVIAL)
        self.assertFalse(any(c[(28, "later")]["flags"].values()))
        self.assertAlmostEqual(c[(28, "later")]["fraction_restored"]["real"]["frac"], 1.0, places=2)   # still reported
        self.assertEqual(c[(28, "role")]["status"], "counted")

    def test_cap_predicts_the_next_task(self):
        self.assertFalse(E7.past_cap(100.0, 500, 0, 0.0, 200.0))           # no rate yet: plain elapsed check
        self.assertTrue(E7.past_cap(201.0, 500, 0, 0.0, 200.0))
        self.assertFalse(E7.past_cap(100.0, 500, 1000, 100.0, 200.0))      # 1.5 x 50 s = 75 s: ends at 175
        self.assertTrue(E7.past_cap(130.0, 500, 1000, 100.0, 200.0))       # would end at 205

    def test_probe_fit_and_user_own_change(self):
        """Planted: the bug signal is on axis 0 in user states and is lost in own states."""
        rng = np.random.default_rng(0)
        fit, test = [f"f{i}" for i in range(60)], [f"t{i}" for i in range(60)]
        means, ref = {}, {}
        for t in fit + test:
            for q in ("correct", "bug"):
                for turn in ("user", "own"):
                    x = rng.standard_normal(8)
                    x[0] += 3 * (q == "bug") * (turn == "user")
                    means[(t, q, turn)] = x
                for arm in ("neutral", "own"):
                    ref[(t, q, arm, 1)] = -float(2 * (q == "bug") + rng.standard_normal())
        r = E7.read_probe(means, fit, test, ref, B=200)
        self.assertGreater(r["auc"]["probe:user"]["auc"], 0.9)
        self.assertLess(abs(r["auc"]["probe:own"]["auc"] - 0.5), 0.15)
        self.assertLess(r["delta_own_minus_user"]["probe"]["ci95"][1], -0.2)
        self.assertIn("probe_minus_verdict", r["delta_own_minus_user"])


class Layout(Base):
    def test_every_forward_has_the_same_number_of_rows(self):
        _, u, a = self.pair()
        head = E.head_diff(self.model)                          # fp32, as the job reads it
        seen = []
        h = self.model.model.layers[5].register_forward_hook(lambda _m, _i, o: seen.append(
            (o[0] if isinstance(o, tuple) else o).shape[0]))
        try:
            (got_u, got_o), spread = E7.forward(self.model, [u, a], [1, 3], head, 5)
            lds = E7.restart_lds(self.model, 1, torch.stack([got_u[1][1], got_o[1][1], got_u[1][1]] * 4), head, 5)
        finally:
            h.remove()
        self.assertEqual(set(seen), {5})                        # 1 full forward, then 12 rows padded to 3 batches
        self.assertEqual(len(seen), 4)
        self.assertEqual(len(lds), 12)
        self.assertLess(spread, 1e-10)
        np.testing.assert_allclose(lds[:3], [got_u[0], got_o[0], got_u[0]], rtol=0, atol=1e-5)
        self.assertAlmostEqual(got_u[0], self.run_states(u)[0], places=4)


class EndToEnd(Base):
    KW = dict(layers=(1, 3), probe_layer=3, n_fit=4, n_wordings=2, n_shuf=2, n_rand=2, B=100, name="t", batch=5)

    def test_run_in_run_baselines_and_reported_agreement(self):
        items = items_uneven(8)
        model = tiny(n_layers=6)
        _, test = E.split_tasks(items, 4)
        bad = {(str(i["task_id"]), q, a, w): 1e9 for i in items for q in ("correct", "bug")
               for a in ("neutral", "own", "e1") for w in (1, 2)}       # a wrong CSV is reported, never fatal
        with tempfile.TemporaryDirectory() as tmp:
            s = os.path.join(tmp, "s")
            res = E7.run(items, model, self.tok, ref=bad, out_dir=tmp, scratch=s, **self.KW)
            df = pd.read_csv(os.path.join(tmp, "t.csv"))
            json.load(open(os.path.join(tmp, "t.json")))
            self.assertTrue(any("_layout_" in f for f in os.listdir(s)))
            with self.assertRaisesRegex(AssertionError, "never overwritten"):
                E7.run(items, model, self.tok, out_dir=tmp, scratch=s, **self.KW)
        m = res["meta"]
        self.assertEqual(len(df), 4 * 2 * 2 * len(E7.conditions(2, 2)))
        self.assertEqual(len(res["cells"]), 2 * 3)
        self.assertEqual(m["n_test_tasks_done"], 4)
        self.assertGreater(m["phase2_seconds_per_token"], 0)
        self.assertTrue(all(c["status"] == "counted" for c in res["cells"]))         # blocks 1, 3 <= 22
        self.assertLess(m["restart_max_abs_diff"]["user"], 1e-4)
        self.assertLess(m["restart_max_abs_diff"]["own"], 1e-4)
        self.assertLess(m["restart_max_abs_diff"]["all_sites"], 1e-4)
        self.assertLess(m["wording_identity_max_rel"]["code"], 1e-5)
        e4 = m["agreement_with_csv"]["E4"]
        self.assertEqual(e4["n"], 4 * 2 * 2 + 4 * 2 + 4 * 2)        # test pairs w1, bug pairs w2, fit rows
        self.assertEqual(e4["n_over_1e3"], e4["n"])
        self.assertEqual(m["agreement_with_csv"]["E1"]["n"], 4 * 2 + 4)     # + the fit tasks' bug rows (w1)
        self.assertEqual(sorted(m["layout_check"]["summary"]),
                         ["copies1", "copies2", "copies23", "copies5", "e4_layout_padded20"])
        # the baselines in the CSV are the restarted unpatched rows, which equal plain forwards on CPU
        row = df.iloc[0]
        it = next(i for i in test if str(i["task_id"]) == row.task_id)
        u = E.build_prompt(self.tok, it, "bug", E.P.WORDINGS[0])
        with torch.no_grad():
            h = model.model(input_ids=torch.tensor([u["ids"]]), use_cache=False).last_hidden_state[0, -1]
        self.assertAlmostEqual(float(row.ld_user), float(h @ E.head_diff(model)), places=4)

    def test_restart_gate_is_hard(self):
        real = E7.restart_lds
        E7.restart_lds = lambda *a: real(*a) + 0.01
        try:
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(AssertionError, "restarted unpatched user LD|all sites"):
                    E7.run(items_uneven(8), tiny(n_layers=6), self.tok, out_dir=tmp, scratch=os.path.join(tmp, "s"),
                           **self.KW)
                self.assertFalse(os.path.exists(os.path.join(tmp, "t.csv")))
        finally:
            E7.restart_lds = real


if __name__ == "__main__":
    unittest.main()
