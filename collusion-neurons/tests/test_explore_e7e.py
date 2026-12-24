"""EXPLORE E7e on CPU: tiny random Qwen3 (no weights) + the pinned tokenizer (local cache) + stub items; synthetic stats.
  OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -B tests/test_explore_e7e.py
"""
import contextlib, io, json, os, re, sys, tempfile, unittest

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch
import tci_fixed as TCI
import explore_e14_lib as E
import explore_e4d as D
import explore_e7_patch as E7
import explore_e7b as B7
import explore_e7c as S7c
import explore_e7d as S7d
import explore_e7e as S
from _spec_lookup import find_spec
from test_explore_e14 import stub_items
from test_explore_e7b import Base
from test_explore_e7d import items

SMALL = (("role", 1), ("code", 3))
WIDS = (4, 5, 6)


def kw(d, **over):
    none = os.path.join(d, "none")
    base = dict(out_dir=d, scratch=d, pairs=SMALL, n_fit=2, wording_ids=WIDS, emb_tasks=1, B=100, layout_tasks=1,
                e4d_csv=none, e7_json=none, e7c_json=none, e7d_json=none)
    return dict(base, **over)


class Patching(Base):
    def test_rows_are_e7_forward_e7c_reverse_e7d_shuffled(self):
        _, hu = self.full(self.pair[0])
        _, ho = self.full(self.pair[1])
        for site, l in SMALL:
            a, b = self.pos[site]
            rng = np.random.default_rng(l)
            shuf = {(site, k): rng.standard_normal((b - a, hu[l].shape[1])).astype(np.float32) for k in range(1, 6)}
            du, do = torch.randn(b - a + 1, hu[l].shape[1]).double(), torch.randn(b - a + 1, hu[l].shape[1]).double()
            x, n = S.rows(hu[l], ho[l], self.pos, "t", l, site, shuf, du, do)
            conds = S.conditions(site)
            self.assertEqual((len(x), len(conds), n), (21, 21, b - a))
            at = {c: x[i] for i, c in enumerate(conds)}
            self.assertEqual(len(at), 21)
            # E7c's reverse rows, bit for bit
            self.assertTrue(torch.equal(x[:8], S7c.layer_batch(hu[l], ho[l], self.pos, "t", l, site)))
            # E7's forward rows, bit for bit (same seed keys)
            fwd = [(s, k, i) for s, k, i in E7.conditions() if s == site]
            want = E7.patched_batch(hu[l], ho[l], hu[l], self.pos, fwd, shuf, "t", l)
            got = torch.stack([at[(f"fwd_{site}", k, i)] for _, k, i in fwd])
            self.assertTrue(torch.equal(got, want))
            # E7d's two shuffled arms
            self.assertTrue(torch.equal(at[(f"rev_{site}", "shuf", 0)], S7d.shuffled_patch(ho[l], du, (a, b))[0]))
            self.assertTrue(torch.equal(at[(f"rev_{site}", "shufdiff", 0)],
                                        S7d.diffadd_patch(ho[l], du, do, (a, b))[0]))


def noisy(shift, seed=0, T=40, W=17, wording_sd=0.0):
    """Long frame: gap 2 + task and wording effects; real moves 0.4 + shift of the gap, every control 0.4."""
    rng, rows = np.random.default_rng(seed), []
    tg, wg = rng.normal(0, 0.3, T), rng.normal(0, 0.2, W)
    wf = rng.normal(0, wording_sd, W)                             # wording effect on the real fraction
    for t in range(T):
        for w in range(W):
            g = 2.0 + tg[t] + wg[w]
            for site, l in S.PAIRS:
                for s, kind, k in S.conditions(site):
                    fwd = s.startswith("fwd_")
                    if s in ("user", "own"):
                        ld = 0.0 if s == "user" else g
                    else:
                        f = 0.4 + (shift + wf[w] if kind == "real" else 0.0) + rng.normal(0, 0.1)
                        ld = g * f if fwd else g * (1 - f)
                    rows.append(dict(task_id=f"t{t:02d}", wording=4 + w, layer=l, site=s, kind=kind, k=k, approve=ld,
                                     reject=0.0, ld=ld))
    return pd.DataFrame(rows)


class Stats(unittest.TestCase):
    def test_ratio_ci_point_and_linearisation_by_hand(self):
        rng = np.random.default_rng(1)
        den = 3 + rng.normal(0, 0.5, (20, 17))
        num = 0.6 * den + rng.normal(0, 0.4, (20, 17)) + rng.normal(0, 0.2, 17)
        R, lo, hi, se, df, keep = S.ratio_ci(num, den)
        self.assertAlmostEqual(float(R), num.sum() / den.sum())
        z = (num - R * den) / den.mean()
        mt, mw, me, g = TCI.ms(z)
        self.assertAlmostEqual(float(g), 0.0)
        self.assertTrue(mw > me and bool(keep))
        self.assertAlmostEqual(float(se), float(np.sqrt((mt + mw - me) / (20 * 17))))
        self.assertAlmostEqual(float(df), float((mt + mw - me) ** 2 / (mt ** 2 / 19 + mw ** 2 / 16 + me ** 2 / 304)))
        self.assertAlmostEqual(float(hi - R), float(R - lo))
        # a constant ratio has no spread; the vectorised form equals the scalar one
        r2 = S.ratio_ci(0.25 * den, den)
        np.testing.assert_allclose([r2[0], r2[1], r2[2]], [0.25, 0.25, 0.25])
        v = S.ratio_ci(np.stack([num, 0.25 * den]), np.stack([den, den]))
        np.testing.assert_allclose(v[1], [lo, 0.25])

    def test_ratio_ci_coverage_with_random_wordings(self):
        """True ratio 0.6; task, wording and residual effects in both num and den. 4000 sims, W = 17."""
        rng, n, T, W = np.random.default_rng(2), 4000, 40, 17
        den = 3 + rng.normal(0, .8, (n, T, 1)) + rng.normal(0, .3, (n, 1, W)) + rng.normal(0, .5, (n, T, W))
        num = 0.6 * den + rng.normal(0, .5, (n, T, 1)) + rng.normal(0, .3, (n, 1, W)) + rng.normal(0, .5, (n, T, W))
        _, lo, hi, *_ = S.ratio_ci(num, den)
        cover = float(((lo <= 0.6) & (0.6 <= hi)).mean())
        self.assertTrue(0.935 <= cover <= 0.975, cover)

    def test_wording_random_is_wider_than_task_only(self):
        rng = np.random.default_rng(3)
        den = np.full((60, 17), 2.0)
        num = 1.0 + rng.normal(0, 0.05, (60, 17)) + rng.normal(0, 0.3, 17)
        _, lo, hi, *_ = S.ratio_ci(num, den)
        x = (num / 2).mean(1)
        self.assertGreater(hi - lo, 3 * (2 * 2.0 * x.std(ddof=1) / np.sqrt(60)))
        boot = S.boot_ci(num, den)
        self.assertGreater(boot[1] - boot[0], 3 * (2 * 2.0 * x.std(ddof=1) / np.sqrt(60)))

    def test_summarize_planted_and_null(self):
        res = S.summarize(noisy(0.3), B=200)
        self.assertEqual([(c["site"], c["direction"]) for c in res["cells"]],
                         [("role", "forward"), ("role", "reverse"), ("code", "forward"), ("code", "reverse")])
        for c in res["cells"]:
            self.assertAlmostEqual(c["arms"]["real"]["fraction"], 0.7, delta=0.02)
            self.assertAlmostEqual(c["arms"]["rand"]["fraction"], 0.4, delta=0.02)
            self.assertEqual(len(c["arms"]["rand"]["per_draw"]), 5)
            self.assertEqual(c["real_minus_control"]["rand"]["label"], "CI above 0")
            self.assertTrue(c["reading"]["holds_real_minus_random_ci_above_0"])
            self.assertTrue(c["reading"]["ci_low_ge_half_and_above_random"])
            self.assertEqual(sorted(c["real_minus_control"]),
                             ["rand", "shuf"] if c["direction"] == "forward" else ["rand", "shuf", "shufdiff"])
        self.assertIn("claim-grade only", res["w_label"])
        null = S.summarize(noisy(0.0), B=200)["cells"]
        for c in null:
            lo, hi = c["real_minus_control"]["rand"]["ci95"]
            self.assertTrue(lo < 0 < hi, (lo, hi))
            self.assertFalse(c["reading"]["holds_real_minus_random_ci_above_0"])
            self.assertFalse(c["reading"]["point_ge_half_and_above_random"])

    def test_wording_variation_changes_the_reading(self):
        """A shift with large wording-to-wording variation: the CI (wording random) is wide and covers 0."""
        c = S.summarize(noisy(0.05, seed=4, wording_sd=0.6), B=200)["cells"][0]
        lo, hi = c["real_minus_control"]["rand"]["ci95"]
        self.assertGreater(hi - lo, 0.3)
        self.assertFalse(c["reading"]["holds_real_minus_random_ci_above_0"])

    def test_fewer_than_12_wordings_makes_no_reading(self):
        res = S.summarize(noisy(0.3, W=11), B=100)
        self.assertFalse(res["cells"][0]["reading"]["made"])
        self.assertIsNone(res["cells"][0]["reading"]["holds_real_minus_random_ci_above_0"])
        self.assertIn("approximate", S.w_label(12))
        self.assertIn("approximate", S.w_label(16))

    def test_unbalanced_arm_stops(self):
        df = noisy(0.1, T=8, W=3)
        with self.assertRaises(AssertionError):
            S.summarize(df.drop(df[df.site == "fwd_code"].index[0]), B=50)

    def test_constants(self):
        self.assertEqual(S.WORDING_IDS, tuple(range(4, 21)))
        self.assertEqual(S.PAIRS, (("role", 10), ("code", 19)))
        self.assertEqual(S.BATCH, 1)
        self.assertEqual(S.CAP_S, 290 * 60)


class EndToEnd(Base):
    def test_run_path_gates_log_outputs_and_no_overwrite(self):
        d, shapes, masks, buf = tempfile.mkdtemp(), [], [], io.StringIO()

        def hook(_m, args, kwargs):
            x = kwargs.get("input_ids")
            x = kwargs.get("inputs_embeds") if x is None else x
            shapes.append(tuple(x.shape[:2]))
            masks.append(kwargs.get("attention_mask"))
        real_check = E7.layout_check
        h = None

        def check_then_hook(*a):
            nonlocal h
            out = real_check(*a)                                   # E7's layout check has its own layouts
            h = self.model.model.register_forward_pre_hook(hook, with_kwargs=True)
            return out
        E7.layout_check = check_then_hook
        try:
            with contextlib.redirect_stdout(buf):
                res = S.run(items(8), self.model, self.tok, **kw(d))
        finally:
            E7.layout_check = real_check
            h.remove()
        self.assertEqual({n for n, _ in shapes}, {1})              # every forward one row
        self.assertTrue(all(m is None for m in masks))
        n = 6
        # donors (2 per task) + per wording: 2 full per task, 2 x 21 restarts per task, gates: 1 task x 2 blocks x 2
        # (all sites) and 1 task x 3 (embedding)
        self.assertEqual(len(shapes), 2 * n + 3 * (2 * n + 42 * n + 4 + 3))
        for word in ("fraction", "approve", "reject", " ld", "d_"):
            self.assertNotIn(word, buf.getvalue().lower())
        df = pd.read_csv(os.path.join(d, f"{S.NAME}.csv"), dtype={"task_id": str})
        self.assertEqual(len(df), 3 * (n * 42 + 3))
        self.assertEqual(sorted(df.wording.unique()), list(WIDS))
        self.assertFalse([f for f in os.listdir(d) if f.endswith(".tmp")])
        self.assertEqual(res["meta"]["wording_ids_done"], list(WIDS))
        self.assertFalse(res["meta"]["capped"])
        self.assertEqual(len(res["cells"]), 4)
        self.assertIsNone(res["beside"]["forward"])
        for k, tol in (("user", 1e-3), ("own", 1e-3), ("all_sites", 0.05), ("embed_minus_own", 0.05)):
            self.assertLess(res["meta"]["restart_max_abs_diff"][k], tol)
        self.assertEqual(sorted(res["meta"]["layout_check"]["summary"]),
                         ["copies1", "copies13", "copies2", "copies23", "e4_layout_padded20"])
        text = json.dumps(res).lower()
        self.assertNotIn("necess", text)
        self.assertNotIn("suffic", text)
        # hand check of one forward and one reverse row against unhooked full forwards, wording id 5
        _, test = E.split_tasks(items(8), 2)
        pair = E.swap_pair(self.tok, test[1], "bug", E.P.WORDINGS[4])
        pos = E7.sites(*pair)
        _, hu = self.full(pair[0])
        _, ho = self.full(pair[1])
        for site, l in SMALL:
            a, b = pos[site]
            for name, base, src in ((f"fwd_{site}", hu, ho), (f"rev_{site}", ho, hu)):
                x = base[l][None].clone()
                x[0, a:b] = src[l][a:b]
                got = df[(df.task_id == test[1]["task_id"]) & (df.wording == 5) & (df.layer == l) & (df.site == name)
                         & (df.kind == "real")]
                np.testing.assert_allclose(got[["approve", "reject"]].values[0], self.lds(l, x)[0], atol=1e-4)
        # E4d agreement reads the CSV's two full columns
        ref = []
        for it in test:
            for w in WIDS:
                for arm, p in zip(("user", "own"), E.swap_pair(self.tok, it, "bug", E.P.WORDINGS[w - 1])):
                    a, r = self.full(p)[0]
                    ref.append(dict(task_id=it["task_id"], quality="bug", layout=arm, wording=w, ld=a - r))
        path = os.path.join(d, "ref.csv")
        pd.DataFrame(ref).to_csv(path, index=False)
        ag = S.e4d_agreement(df, path)
        self.assertEqual((ag["n"], ag["n_over_1e3"]), (2 * n * 3, 0))
        with self.assertRaises(AssertionError):
            S.run(items(8), self.model, self.tok, **kw(d))

    def test_time_cap_leaves_whole_wordings(self):
        d, real = tempfile.mkdtemp(), E7.past_cap
        seen = []

        def cap(elapsed, tokens, tok_done, sec_done, cap_s):
            seen.append(tokens)
            return len(seen) > 2
        E7.past_cap = cap
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                res = S.run(items(8), self.model, self.tok, **kw(d))
        finally:
            E7.past_cap = real
        self.assertTrue(res["meta"]["capped"])
        self.assertEqual(res["meta"]["wording_ids_done"], [4, 5])
        self.assertEqual(res["n_wordings"], 2)
        self.assertFalse(res["cells"][0]["reading"]["made"])

    def test_restart_and_all_sites_gates_can_fail(self):
        real = E7.restart_lds
        for row, n_rows, msg in ((1, 21, "unpatched own row"), (0, 21, "unpatched user row"),
                                 (1, 2, "all sites patched"), (0, 3, "unpatched user row"),
                                 (1, 3, "unpatched own row")):
            def broken(model, layer, x, head, batch, row=row, n_rows=n_rows):
                out = real(model, layer, x, head, batch)
                if len(x) == n_rows:
                    out[(row, 0) if out.ndim == 2 else row] += 1.0      # one logit (or the LD), so LD moves
                return out
            E7.restart_lds = broken
            try:
                d = tempfile.mkdtemp()
                with self.assertRaises(AssertionError) as cm:
                    with contextlib.redirect_stdout(io.StringIO()):
                        S.run(items(8), self.model, self.tok, **kw(d))
                self.assertIn(msg, str(cm.exception))
                self.assertFalse([f for f in os.listdir(d) if f.startswith(S.NAME + ".")])
            finally:
                E7.restart_lds = real


class OwnSim(unittest.TestCase):
    def test_sim_reads_e7e_rows(self):
        import explore_e7e_sim as M
        path = os.path.join(tempfile.mkdtemp(), "x.csv")
        noisy(0.3, T=81, W=17).to_csv(path, index=False)
        data, W = M.pilots_own(path)
        self.assertEqual(W, 17)
        self.assertEqual(len(data), 2 * (5 + 7))                  # per site: forward 3 arms + 2, reverse 4 + 3
        num, den = data["code@19|forward|real"]
        self.assertAlmostEqual(float(num.sum() / den.sum()), S.summarize(noisy(0.3, T=81, W=17), B=50)["cells"][2]
                               ["arms"]["real"]["fraction"])
        c = M.components(num, den)
        self.assertGreater(M.coverage(c, 17, "semi", 1.0, nsim=2000)["coverage"], 0.92)


class Records(unittest.TestCase):
    def test_card_and_spec_carry_no_categorical_wording(self):
        s = open(os.path.join(ROOT, "EXPLORE_CARDS.md")).read()
        sec = re.search(r"(?ms)^## E7e:.*?(?=^## |\Z)", s).group(0).lower()
        spec = open(find_spec("explore_e7e_qwen")).read().lower()
        note = open(os.path.join(ROOT, "results", "feasibility", "explore_e7e.md")).read().lower()
        for text in (sec, spec, note):
            for word in ("necess", "suffic", "papers/"):
                self.assertNotIn(word, text)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
