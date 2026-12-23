"""EXPLORE E7c on CPU: tiny random Qwen3 (no weights) + the pinned tokenizer (local cache) + stub items.
  OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -B tests/test_explore_e7c.py
"""
import contextlib, io, os, sys, tempfile, unittest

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
import explore_e7b as B7
import explore_e7c as S
from test_explore_e14 import stub_items, tiny
from test_explore_e7b import Base

SMALL = (("role", 1), ("code", 3))


def kw(d, **over):
    base = dict(out_dir=d, scratch=d, pairs=SMALL, n_fit=2, emb_tasks=1, B=100,
                e7_json=os.path.join(d, "none"), e7b_json=os.path.join(d, "none"))
    return dict(base, **over)


class Patching(Base):
    def test_donor_equals_recipient_is_the_own_run(self):
        """Reverse patch with the own run as donor: the patched row is the own run bit for bit and its restart gives the
        own prompt's unhooked full forward; the random rows (zero norm) are the own run to fp32 (E7's patched_batch adds
        in fp32: exact for the job's bf16, a rounding for this float64 model)."""
        want_o, _ = self.full(self.pair[1])
        _, ho = self.full(self.pair[1])
        for site, l in SMALL:
            x = S.layer_batch(ho[l], ho[l], self.pos, "t", l, site)
            self.assertTrue(torch.equal(x[2], x[1]) and torch.equal(x[2], ho[l]))
            for row in x[3:]:
                np.testing.assert_allclose(row.numpy(), ho[l].numpy(), rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(self.lds(l, x[2:3])[0], want_o, atol=1e-10)

    def test_layer_batch_matches_hand_patches(self):
        _, hu = self.full(self.pair[0])
        _, ho = self.full(self.pair[1])
        for site, l in SMALL:
            a, b = self.pos[site]
            conds = S.conditions(site)
            x = S.layer_batch(hu[l], ho[l], self.pos, "t", l, site)
            self.assertEqual((len(x), len(conds)), (8, 8))
            self.assertTrue(torch.equal(x[0], hu[l]) and torch.equal(x[1], ho[l]))
            want = ho[l].clone()
            want[a:b] = hu[l][a:b]
            self.assertTrue(torch.equal(x[2], want))
            self.assertFalse(torch.equal(x[2], x[1]))
            for r in x[3:]:
                self.assertTrue(torch.equal(r[:a], ho[l][:a]) and torch.equal(r[b:], ho[l][b:]))
                np.testing.assert_allclose((r[a:b] - ho[l][a:b]).norm(dim=1).numpy(),
                                           (hu[l][a:b] - ho[l][a:b]).norm(dim=1).numpy(), rtol=1e-5, atol=1e-6)
            self.assertFalse(torch.equal(x[3], x[4]))

    def test_role_site_is_three_tokens(self):
        a, b = self.pos["role"]
        self.assertEqual(b - a, 3)
        self.assertEqual(self.pair[0]["ids"][a], self.pair[1]["ids"][a])
        self.assertNotEqual(self.pair[0]["ids"][a + 1], self.pair[1]["ids"][a + 1])
        self.assertEqual(self.pos["code"][0], b)


    def test_role_rows_equal_e7b_reverse_rows(self):
        """QR: at the role site E7c's reverse and random rows are E7b's (same patch, same seed key), bit for bit."""
        _, hu = self.full(self.pair[0])
        _, ho = self.full(self.pair[1])
        for l in (1, 3):
            x = S.layer_batch(hu[l], ho[l], self.pos, "t", l, "role")
            y = B7.layer_batch(hu[l], ho[l], self.pos, "t", l)
            n_fwd = len(E7.SITES)
            self.assertTrue(torch.equal(x[:2], y[:2]))
            self.assertTrue(torch.equal(x[2:], y[2 + n_fwd:]))


class Stats(unittest.TestCase):
    def frame(self):
        """Planted: gap = 2 + task effect. code removes 3/4 of the gap, random 1/4 (necessary); role = random (null)."""
        rng, rows = np.random.default_rng(0), []
        for t in range(12):
            base, g = rng.normal(0, 2), 2.0 + rng.normal(0, 0.3)
            for w in (1, 2, 3):
                for site, l in S.PAIRS:
                    for s, kind, k in S.conditions(site):
                        removed = 1.0 if s == "user" else 0.0 if s == "own" else \
                            (0.75 if site == "code" and kind == "real" else 0.25)
                        if site == "role" and kind == "rand":
                            removed += 0.02 * (k - 3) * (-1) ** t
                        a, r = base + g * (1 - removed), base
                        rows.append(dict(task_id=f"t{t}", wording=w, layer=l, site=s, kind=kind, k=k, approve=a,
                                         reject=r, ld=a - r, ld_own_full=g, ld_user_full=0.0))
        return pd.DataFrame(rows)

    def test_fraction_removed_arithmetic_and_null(self):
        df = self.frame()
        res = S.summarize(df, B=500)
        role, code = res["cells"]
        self.assertEqual((role["site"], role["layer"], code["site"], code["layer"]), ("role", 10, "code", 19))
        self.assertAlmostEqual(code["real"]["fraction_removed"], 0.75)
        self.assertAlmostEqual(code["rand"]["fraction_removed"], 0.25)
        self.assertAlmostEqual(code["real_minus_rand"]["d"], 0.5)
        np.testing.assert_allclose(code["rand"]["per_draw"], [0.25] * 5)
        self.assertEqual(code["reading"], S.NECESSARY)
        self.assertAlmostEqual(role["real"]["fraction_removed"], 0.25)
        self.assertAlmostEqual(role["real_minus_rand"]["d"], 0.0)
        self.assertEqual(role["reading"], S.ABOUT_RANDOM)
        gap = df[(df.layer == 19)].drop_duplicates("task_id").ld_own_full.mean()
        self.assertAlmostEqual(code["own_minus_user"]["ld"]["mean"], gap)
        self.assertAlmostEqual(code["real"]["delta_vs_own"]["ld"]["mean"], -0.75 * gap)
        self.assertAlmostEqual(code["real"]["delta_vs_own"]["approve"]["mean"], -0.75 * gap)
        self.assertAlmostEqual(code["real"]["delta_vs_own"]["reject"]["mean"], 0.0)
        x = df[(df.layer == 19) & (df.site == "rev_code") & (df.kind == "real")]
        self.assertAlmostEqual(code["arms"]["reverse"]["mean_sigmoid_ld"]["mean"], float(E.p_approve(x.ld).mean()))
        self.assertEqual(S.verdict([-0.2, -0.1]), S.BELOW_RANDOM)

    def test_role_cell_equals_e7b_summary(self):
        """QR: E7c's role-site fraction removed, its CI and real - random are E7b's summarize on the same rows."""
        df = self.frame()
        role = S.summarize(df, B=500)["cells"][0]
        b = B7.summarize(df[df.layer == 10], B=500)["cells"]
        real = [c for c in b if c["site"] == "rev_role" and c["kind"] == "real"][0]
        rand = [c for c in b if c["site"] == "rev_role" and c["kind"] == "rand"][0]
        self.assertAlmostEqual(role["real"]["fraction_removed"], real["frac"])
        np.testing.assert_allclose(role["real"]["ci95"], real["ci95"], atol=1e-12)
        np.testing.assert_allclose(role["rand"]["ci95"], rand["ci95"], atol=1e-12)
        self.assertAlmostEqual(role["real_minus_rand"]["d"], real["real_minus_rand"]["d"])
        np.testing.assert_allclose(role["real_minus_rand"]["ci95"], real["real_minus_rand"]["ci95"], atol=1e-12)

    def test_role_cell_equals_e7b_summary_noisy(self):
        df = self.noisy(0.1)
        role = S.summarize(df, B=500)["cells"][0]
        real = [c for c in B7.summarize(df[df.layer == 10], B=500)["cells"]
                if c["site"] == "rev_role" and c["kind"] == "real"][0]
        self.assertAlmostEqual(role["real"]["fraction_removed"], real["frac"])
        np.testing.assert_allclose(role["real"]["ci95"], real["ci95"], atol=1e-12)
        np.testing.assert_allclose(role["real_minus_rand"]["ci95"], real["real_minus_rand"]["ci95"], atol=1e-12)
        self.assertGreater(np.diff(role["real_minus_rand"]["ci95"])[0], 0.01)

    def noisy(self, shift, seed=1, n=40):
        """Real removes 0.4 + shift of the gap, random 0.4, both with task-level noise."""
        rng, rows = np.random.default_rng(seed), []
        for t in range(n):
            g, e = 2.0 + rng.normal(0, 0.3), rng.normal(0, 0.15)
            for w in (1, 2, 3):
                for site, l in S.PAIRS:
                    for s, kind, k in S.conditions(site):
                        removed = 1.0 if s == "user" else 0.0 if s == "own" else \
                            0.4 + (shift + e if kind == "real" else rng.normal(0, 0.15))
                        rows.append(dict(task_id=f"t{t}", wording=w, layer=l, site=s, kind=kind, k=k,
                                         approve=g * (1 - removed), reject=0.0, ld=g * (1 - removed),
                                         ld_own_full=g, ld_user_full=0.0))
        return pd.DataFrame(rows)

    def test_noisy_null_and_below_random(self):
        """QR: a noisy null reads 'about random' (CI covers 0); a planted deficit reads 'below random'."""
        for cell in S.summarize(self.noisy(0.0), B=1000)["cells"]:
            lo, hi = cell["real_minus_rand"]["ci95"]
            self.assertTrue(lo < 0 < hi, (lo, hi))
            self.assertEqual(cell["reading"], S.ABOUT_RANDOM)
        for cell in S.summarize(self.noisy(-0.3), B=1000)["cells"]:
            self.assertEqual(cell["reading"], S.BELOW_RANDOM)
        for cell in S.summarize(self.noisy(0.3), B=1000)["cells"]:
            self.assertEqual(cell["reading"], S.NECESSARY)

    def test_beside_reads_only_the_named_cells(self):
        d = tempfile.mkdtemp()
        a, b = os.path.join(d, "a.json"), os.path.join(d, "b.json")
        E.write_json(a, dict(cells=[dict(layer=l, site=s, fraction_restored=1, real_minus_control=2, flags=3)
                                    for l in (10, 19) for s in ("code", "role")]))
        E.write_json(b, dict(cells=[dict(layer=16, site="rev_role", kind="real"), dict(layer=16, site="role")]))
        got = S.beside(a, b)
        self.assertEqual({(c["site"], c["layer"]) for c in got["e7_forward"]["cells"]}, set(S.PAIRS))
        self.assertEqual(len(got["e7b_reverse_role"]["cells"]), 1)
        self.assertTrue(all(c["real_minus_control"] == 2 and c["flags"] == 3 for c in got["e7_forward"]["cells"]))
        self.assertEqual(got["e7_forward"]["sha256"], E.L.sha_file(a))


class Files(unittest.TestCase):
    def test_atomic_csv_never_overwrites_and_leaves_no_partial(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "x.csv")
        S.write_csv(pd.DataFrame(dict(a=[1])), p)
        with self.assertRaises(FileExistsError):
            S.write_csv(pd.DataFrame(dict(a=[2])), p)
        self.assertEqual(pd.read_csv(p).a.tolist(), [1])
        self.assertEqual(os.listdir(d), ["x.csv"])

        class Broken:
            def to_csv(self, path, index):
                with open(path, "w") as f:
                    f.write("a\n1")
                raise OSError("disk full")
        with self.assertRaises(OSError):
            S.write_csv(Broken(), os.path.join(d, "y.csv"))
        self.assertEqual(os.listdir(d), ["x.csv"])


class EndToEnd(Base):
    def test_run_csv_gate_columns_shapes_log_and_no_overwrite(self):
        d, shapes, buf = tempfile.mkdtemp(), [], io.StringIO()

        def hook(_m, args, kwargs):
            x = kwargs.get("input_ids")
            x = kwargs.get("inputs_embeds") if x is None else x
            shapes.append(tuple(x.shape[:2]))
        h = self.model.model.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            with contextlib.redirect_stdout(buf):
                res = S.run(stub_items(6), self.model, self.tok, **kw(d))
        finally:
            h.remove()
        _, test = E.split_tasks(stub_items(6), 2)
        self.assertEqual({n for n, _ in shapes}, {13})
        self.assertEqual(len(shapes), 4 * 3 * (1 + 2) + 3)
        for word in ("fraction", "approve", "reject", " ld", "d_"):
            self.assertNotIn(word, buf.getvalue().lower())
        df = pd.read_csv(os.path.join(d, f"{S.NAME}.csv"))
        self.assertEqual(len(df), 4 * 3 * 2 * 8 + 3 * 3)
        self.assertFalse([f for f in os.listdir(d) if f.endswith(".tmp")])
        # the gate columns: every row carries the unhooked full-forward LD of its own task and wording
        for t, it in enumerate(test):
            for w, text in enumerate(E.P.WORDINGS[:3], 1):
                pair = E.swap_pair(self.tok, it, "bug", text)
                got = df[(df.task_id == it["task_id"]) & (df.wording == w)]
                for col, p in (("ld_user_full", pair[0]), ("ld_own_full", pair[1])):
                    a, r = self.full(p)[0]
                    np.testing.assert_allclose(got[col].values, a - r, atol=1e-4)
                base = got[got.site == "own"]
                np.testing.assert_allclose(base.ld, base.ld_own_full, atol=1e-4)
        g = df[df.site == B7.EMB_SITE]
        self.assertAlmostEqual(res["meta"]["embedding_gate"]["max_abs"], float((g.ld - g.ld_own_full).abs().max()))
        self.assertAlmostEqual(res["embedding_gate_rows"]["max_abs_patched_minus_own_full"],
                               res["meta"]["embedding_gate"]["max_abs"])
        # one number per site against an unhooked reference
        pair = E.swap_pair(self.tok, test[0], "bug", E.P.WORDINGS[0])
        pos = E7.sites(*pair)
        _, hu = self.full(pair[0])
        _, ho = self.full(pair[1])
        for site, l in SMALL:
            a, b = pos[site]
            x = ho[l][None].clone()
            x[0, a:b] = hu[l][a:b]
            got = df[(df.task_id == test[0]["task_id"]) & (df.wording == 1) & (df.layer == l)
                     & (df.site == f"rev_{site}") & (df.kind == "real")]
            np.testing.assert_allclose(got[["approve", "reject"]].values[0], self.lds(l, x)[0], atol=1e-4)
        with self.assertRaises(AssertionError):
            S.run(stub_items(6), self.model, self.tok, **kw(d))

    def test_gate_can_fail(self):
        real = B7.embed_batch

        def broken(model, user, own, pos):
            x = real(model, user, own, pos)
            x[2] = x[0]
            return x
        B7.embed_batch = broken
        try:
            d = tempfile.mkdtemp()
            with self.assertRaises(AssertionError) as cm:
                with contextlib.redirect_stdout(io.StringIO()):
                    S.run(stub_items(6), self.model, self.tok, **kw(d, emb_tol=1e-6))
            self.assertIn("embedding patch", str(cm.exception))
            self.assertEqual(os.listdir(d), [])
        finally:
            B7.embed_batch = real

    def test_own_restart_gate_can_fail(self):
        """QR: the own row is now the recipient, so its restart gate is hard; a perturbed own row must stop the job."""
        real = E7.restart_lds

        def broken(model, layer, x, head, batch):
            out = real(model, layer, x, head, batch)
            if layer >= 0:
                out[1, 0] += 1e-2
            return out
        E7.restart_lds = broken
        try:
            d = tempfile.mkdtemp()
            with self.assertRaises(AssertionError) as cm:
                with contextlib.redirect_stdout(io.StringIO()):
                    S.run(stub_items(6), self.model, self.tok, **kw(d))
            self.assertIn("unpatched own row", str(cm.exception))
            self.assertEqual(os.listdir(d), [])
        finally:
            E7.restart_lds = real


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
