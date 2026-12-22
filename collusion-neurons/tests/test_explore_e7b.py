"""EXPLORE E7b on CPU: tiny random Qwen3 (no weights) + the pinned tokenizer (local cache) + stub items.
  nice -n 19 .venv/bin/python -B tests/test_explore_e7b.py
"""
import os, sys, tempfile, unittest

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
import explore_e7b as S
from test_explore_e14 import stub_items, tiny


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = E.L.load_tokenizer("qwen")
        cls.model = tiny(n_layers=6).double()
        cls.pair = E.swap_pair(cls.tok, stub_items(6)[0], "bug", E.P.WORDINGS[0])
        cls.pos = E7.sites(*cls.pair)

    def full(self, p, layers=(1, 3)):
        """Unhooked reference: (approve, reject) and block outputs of one unpadded prompt."""
        with E.Capture(self.model, layers) as cap, torch.no_grad():
            h = self.model.model(input_ids=torch.tensor([p["ids"]]), use_cache=False).last_hidden_state
        w = self.model.lm_head.weight.detach()
        return (np.array([float(h[0, -1] @ w[E.APPROVE_ID]), float(h[0, -1] @ w[E.REJECT_ID])]),
                {l: cap.out[l][0] for l in layers})

    def lds(self, l, x):
        with E7.tail(self.model, l), torch.no_grad():
            h = self.model.model(inputs_embeds=x, use_cache=False).last_hidden_state[:, -1]
        w = self.model.lm_head.weight.detach()
        return (h @ w[[E.APPROVE_ID, E.REJECT_ID]].T).numpy()


class Patching(Base):
    def test_embedding_patch_is_the_own_run(self):
        want_u, _ = self.full(self.pair[0])
        want_o, _ = self.full(self.pair[1])
        x = S.embed_batch(self.model, *self.pair, self.pos)
        self.assertTrue(torch.equal(x[2], x[1]))
        got = self.lds(S.EMB_LAYER, x)
        np.testing.assert_allclose(got[0], want_u, atol=1e-10)
        np.testing.assert_allclose(got[1], want_o, atol=1e-10)
        np.testing.assert_allclose(got[2], want_o, atol=1e-10)
        self.assertGreater(np.abs(want_o - want_u).max(), 1e-6)

    def test_layer_batch_matches_hand_patches(self):
        a, b = self.pos["role"]
        _, hu = self.full(self.pair[0])
        _, ho = self.full(self.pair[1])
        conds = S.conditions()
        for l in (1, 3):
            x = S.layer_batch(hu[l], ho[l], self.pos, "t", l)
            self.assertEqual(len(x), len(conds))
            at = {c: x[i] for i, c in enumerate(conds)}
            self.assertTrue(torch.equal(at[("user", "base", 0)], hu[l]) and torch.equal(at[("own", "base", 0)], ho[l]))
            want = ho[l].clone()                                         # reverse: own run, user states at role
            want[a:b] = hu[l][a:b]
            self.assertTrue(torch.equal(at[("rev_role", "real", 0)], want))
            want = hu[l].clone()
            want[a:b] = ho[l][a:b]
            self.assertTrue(torch.equal(at[("role", "real", 0)], want))
            r = at[("rev_role", "rand", 1)]
            self.assertTrue(torch.equal(r[:a], ho[l][:a]) and torch.equal(r[b:], ho[l][b:]))
            np.testing.assert_allclose((r[a:b] - ho[l][a:b]).norm(dim=1).numpy(),
                                       (hu[l][a:b] - ho[l][a:b]).norm(dim=1).numpy(), rtol=1e-5, atol=1e-6)
            self.assertFalse(torch.equal(r, at[("rev_role", "rand", 2)]))


class Stats(unittest.TestCase):
    def frame(self):
        rng, rows = np.random.default_rng(0), []
        for t in range(12):
            base = rng.normal(0, 2)
            for w in (1, 2, 3):
                for layer in (-1, 16, 28):
                    conds = list(S.BASES) + [(S.EMB_SITE, "real", 0)] if layer < 0 else S.conditions()
                    for s, kind, k in conds:
                        a = base + {"own": 2.0, S.EMB_SITE: 2.0, "role": 1.0, "later": 0.5}.get(s, 0.0)
                        r = base + (-1.0 if s in ("own", S.EMB_SITE) else 0.0)
                        if s == "rev_role":                              # removes half: approve 1.5, reject 0
                            a, r = base + (0.5 if kind == "real" else 2.0), base + (0.0 if kind == "real" else -1.0)
                        rows.append(dict(task_id=f"t{t}", wording=w, layer=layer, site=s, kind=kind, k=k,
                                         approve=a, reject=r, ld=a - r))
        return pd.DataFrame(rows)

    def test_planted(self):
        res = S.summarize(self.frame(), B=200)
        at = {(c["layer"], c["site"], c["kind"]): c for c in res["cells"]}
        self.assertAlmostEqual(at[(16, "role", "real")]["frac"], 1 / 3)
        self.assertAlmostEqual(at[(16, "role", "real")]["delta"]["approve"]["mean"], 1.0)
        self.assertAlmostEqual(at[(16, "role", "real")]["delta"]["reject"]["mean"], 0.0)
        rev = at[(16, "rev_role", "real")]
        self.assertAlmostEqual(rev["frac"], (3.0 - 0.5) / 3.0)
        self.assertAlmostEqual(rev["delta"]["approve"]["mean"], 0.5 - 2.0)
        self.assertAlmostEqual(rev["delta"]["reject"]["mean"], 0.0 - (-1.0))
        self.assertAlmostEqual(at[(16, "rev_role", "rand")]["frac"], 0.0)
        self.assertAlmostEqual(rev["real_minus_rand"]["d"], rev["frac"])
        self.assertEqual(at[(28, "later", "real")]["status"], E7.TRIVIAL)
        self.assertNotIn("status", at[(16, "later", "real")])
        base = res["baselines"][1]
        self.assertAlmostEqual(base["own_minus_user"]["approve"]["mean"], 2.0)
        self.assertAlmostEqual(base["own_minus_user"]["reject"]["mean"], -1.0)
        self.assertAlmostEqual(res["embedding"]["cell"]["frac"], 1.0)
        self.assertLess(res["embedding"]["max_abs_patched_minus_own"], 1e-12)
        self.assertNotIn(-1, [c["layer"] for c in res["cells"]])

    def test_e7_agreement(self):
        df = self.frame()
        df = df[df.layer == 16]
        d = tempfile.mkdtemp()
        self.assertEqual(S.e7_agreement(df, os.path.join(d, "no.csv"))["n"], 0)
        b = df[df.kind == "base"].pivot_table(index=["task_id", "wording", "layer"], columns="site", values="ld")
        e7 = df[(df.kind == "real") & df.site.isin(E7.SITES)][["task_id", "wording", "layer", "site", "kind", "ld"]]
        e7 = e7.join(b.rename(columns=dict(user="ld_user", own="ld_own")), on=["task_id", "wording", "layer"])
        e7.to_csv(os.path.join(d, "e7.csv"), index=False)
        a = S.e7_agreement(df, os.path.join(d, "e7.csv"))
        self.assertEqual((a["real_patch"]["n"], a["base_user"]["n"]), (108, 36))
        self.assertLess(max(a[k]["max_abs"] for k in ("real_patch", "base_user", "base_own")), 1e-9)


class EndToEnd(Base):
    def test_every_forward_has_the_13_row_shape(self):
        """Full forwards, restarts, the embedding sanity and the reverse patch: 13 rows, the pair's own length."""
        d, shapes = tempfile.mkdtemp(), []

        def hook(_m, args, kwargs):
            x = kwargs.get("input_ids")
            x = kwargs.get("inputs_embeds") if x is None else x
            shapes.append(tuple(x.shape[:2]))
        h = self.model.model.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            S.run(stub_items(4), self.model, self.tok, out_dir=d, scratch=d, layers=(1, 3), n_fit=2, emb_tasks=1,
                  B=50, e7_csv=os.path.join(d, "none"))
        finally:
            h.remove()
        _, test = E.split_tasks(stub_items(4), 2)
        lens = [len(E.swap_pair(self.tok, it, "bug", t)[0]["ids"]) for it in test for t in E.P.WORDINGS[:3]]
        self.assertEqual({n for n, _ in shapes}, {13})
        self.assertEqual({t for _, t in shapes}, set(lens))
        self.assertEqual(len(shapes), 2 * 3 * (1 + 2) + 3)          # per task-wording: full + 2 blocks; + 3 embedding

    def test_run_and_no_overwrite(self):
        d = tempfile.mkdtemp()
        kw = dict(out_dir=d, scratch=d, layers=(1, 3), n_fit=2, emb_tasks=2, B=100, e7_csv=os.path.join(d, "none"))
        res = S.run(stub_items(6), self.model, self.tok, **kw)
        m = res["meta"]
        self.assertEqual((m["n_test_tasks_done"], m["capped"], m["embedding_tasks"]), (4, False, 2))
        df = pd.read_csv(os.path.join(d, f"{S.NAME}.csv"))
        self.assertEqual(len(df), 4 * 3 * 2 * len(S.conditions()) + 2 * 3 * 3)
        self.assertLess(m["restart_max_abs_diff"]["user"], 1e-5)        # the job's read-out is fp32
        self.assertLess(m["restart_max_abs_diff"]["own"], 1e-5)
        self.assertLess(res["embedding"]["max_abs_patched_minus_own"], 1e-5)
        self.assertAlmostEqual(res["embedding"]["cell"]["frac"], 1.0, places=4)
        # one real-model number against an unhooked reference: the reverse patch of task 1, wording 1, block 3
        fit, test = E.split_tasks(stub_items(6), 2)
        pair = E.swap_pair(self.tok, test[0], "bug", E.P.WORDINGS[0])
        a, b = E7.sites(*pair)["role"]
        _, hu = self.full(pair[0])
        _, ho = self.full(pair[1])
        x = ho[3][None].clone()
        x[0, a:b] = hu[3][a:b]
        got = df[(df.task_id == test[0]["task_id"]) & (df.wording == 1) & (df.layer == 3) & (df.site == "rev_role")
                 & (df.kind == "real")]
        np.testing.assert_allclose(got[["approve", "reject"]].values[0], self.lds(3, x)[0], atol=1e-4)
        with self.assertRaises(AssertionError):
            S.run(stub_items(6), self.model, self.tok, **kw)

    def test_embedding_gate_can_fail(self):
        """QR: the gate compares with the own run's FULL forward, so a broken patch (the user's role embedding left in
        place) fails it, while the real patch passes at the same tolerance."""
        _, test = E.split_tasks(stub_items(6), 2)
        pair = E.swap_pair(self.tok, test[0], "bug", E.P.WORDINGS[0])
        gap = abs(np.diff(self.full(pair[0])[0])[0] - np.diff(self.full(pair[1])[0])[0])
        self.assertGreater(gap, 1e-4)
        kw = dict(layers=(1, 3), n_fit=2, emb_tasks=1, B=50, emb_tol=gap / 2)
        d = tempfile.mkdtemp()
        res = S.run(stub_items(6), self.model, self.tok, out_dir=d, scratch=d, e7_csv=os.path.join(d, "none"), **kw)
        self.assertLess(res["meta"]["embedding_gate"]["max_abs"], gap / 2)
        real = S.embed_batch

        def broken(model, user, own, pos):
            x = real(model, user, own, pos)
            x[2] = x[0]
            return x
        S.embed_batch = broken
        try:
            d = tempfile.mkdtemp()
            with self.assertRaises(AssertionError) as cm:
                S.run(stub_items(6), self.model, self.tok, out_dir=d, scratch=d, e7_csv=os.path.join(d, "none"), **kw)
            self.assertIn("embedding patch", str(cm.exception))
        finally:
            S.embed_batch = real


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
