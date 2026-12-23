"""EXPLORE E7d on CPU: tiny random Qwen3 (no weights) + the pinned tokenizer (local cache) + stub items.
  OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -B tests/test_explore_e7d.py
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
import explore_e4c as E4c
import explore_e7_patch as E7
import explore_e7b as B7
import explore_e7d as S
from test_explore_e14 import stub_items
from test_explore_e7b import Base

SMALL = (("role", 1), ("code", 3))


def items(n=7):
    """Stub items with different code lengths, so that the donor spans differ."""
    out = stub_items(n)
    for k, it in enumerate(out):
        it["code_bug"] += "".join(f"  # step {i}" for i in range(k))
    return out


def kw(d, **over):
    base = dict(out_dir=d, scratch=d, pairs=SMALL, n_fit=2, emb_tasks=2, B=100,
                e7_json=os.path.join(d, "none"), e7c_json=os.path.join(d, "none"), e7c_csv=os.path.join(d, "none"))
    return dict(base, **over)


class Prompts(Base):
    def test_system_is_a_one_token_swap_and_e4c_render(self):
        pin = E.L.PINS["qwen"]
        for it in items():
            for text in E.P.WORDINGS[:3]:
                (u, s, o), pos = S.triple(self.tok, it, text)
                for other, role in ((u, "user"), (o, "assistant")):
                    diff = [(i, a, b) for i, (a, b) in enumerate(zip(other["ids"], s["ids"])) if a != b]
                    self.assertEqual(len(other["ids"]), len(s["ids"]))
                    self.assertEqual([x[1:] for x in diff], [(pin[role], pin["system"])])
                    self.assertEqual(diff[0][0], pos["role"][0] + 1)
                T = E.TASK_T.format(prompt=it["prompt"].strip())
                C = E.CODE_C.format(code=it["code_bug"].strip("\n").rstrip())
                self.assertEqual(s["text"], E.L.render(self.tok, "qwen", E4c.system_messages(T, C, text)))

    def test_swap_assert_can_fail(self):
        real = E4c.system_messages
        E4c.system_messages = lambda T, C, W: E.P.messages("user", E.SYSTEM, T, C, W)     # no swap at all
        try:
            with self.assertRaises(AssertionError):
                S.triple(self.tok, items()[0], E.P.WORDINGS[0])
        finally:
            E4c.system_messages = real


class Donors(unittest.TestCase):
    def test_derangement_no_fixed_points_deterministic(self):
        rng = np.random.default_rng(0)
        for n in (2, 3, 4, 5, 81):
            code = {f"t{i}": int(rng.integers(20, 200)) for i in range(n)}
            groups = S.donor_groups(code)
            m = S.donor_map(groups)
            self.assertEqual(sorted(m), sorted(code))
            self.assertEqual(sorted(m.values()), sorted(code))
            self.assertTrue(all(a != b for a, b in m.items()))
            self.assertEqual(groups, S.donor_groups(dict(reversed(list(code.items())))))
            self.assertTrue(all(2 <= len(g) <= 3 for g in groups))
        same = {f"t{i}": 30 for i in range(20)}
        self.assertNotEqual(S.donor_map(S.donor_groups(same)), S.donor_map(S.donor_groups(same, "other seed")))

    def test_truncation(self):
        ho = torch.zeros(10, 2)
        x, n = S.shuffled_patch(ho, torch.ones(3, 2), (2, 7))
        self.assertEqual(n, 3)
        self.assertEqual(x[:, 0].tolist(), [0, 0, 1, 1, 1, 0, 0, 0, 0, 0])
        x, n = S.shuffled_patch(ho, torch.ones(9, 2), (2, 7))
        self.assertEqual(n, 5)
        self.assertEqual(x[:, 0].tolist(), [0, 0, 1, 1, 1, 1, 1, 0, 0, 0])
        self.assertEqual(float(ho.sum()), 0.0)


class Patching(Base):
    def states(self):
        (u, s, o), pos = S.triple(self.tok, stub_items(6)[0], E.P.WORDINGS[0])
        return [self.full(p) for p in (u, s, o)], pos

    def test_donor_equals_recipient_reproduces(self):
        ((want_u, hu), (want_s, hs), (want_o, ho)), pos = self.states()
        for site, l in SMALL:
            a, b = pos[site]
            x, n = S.shuffled_patch(ho[l], hu[l][a:b], pos[site])       # donor = the task itself: the real reverse
            want = ho[l].clone()
            want[a:b] = hu[l][a:b]
            self.assertTrue(torch.equal(x, want))
            self.assertEqual(n, b - a)
            self.assertTrue(torch.equal(S.shuffled_patch(ho[l], ho[l][a:b], pos[site])[0], ho[l]))
            xa, xb, _ = S.layer_batches(hu[l], hu[l], hu[l], hu[l][a:b], hu[l][a:b], pos, "t", l, site)  # all = recipient
            for row in torch.cat([xa, xb]):
                np.testing.assert_allclose(row.numpy(), hu[l].numpy(), rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(self.lds(l, xa[:1])[0], want_u, atol=1e-10)

    def test_diffadd_zero_difference_and_self_donor(self):
        ((_, hu), _, (_, ho)), pos = self.states()
        for site, l in SMALL:
            a, b = pos[site]
            for same in (ho[l][a:b], hu[l][a:b]):                       # donor user == donor own: zero difference
                got = S.diffadd_patch(ho[l], same, same, pos[site])[0]
                np.testing.assert_allclose(got.numpy(), ho[l].numpy(), rtol=1e-6, atol=1e-6)   # float64 test model
                h16 = ho[l].bfloat16()                                  # the job's dtype: bit-exact
                self.assertTrue(torch.equal(S.diffadd_patch(h16, same.bfloat16(), same.bfloat16(), pos[site])[0], h16))
            x, n = S.diffadd_patch(ho[l], hu[l][a:b], ho[l][a:b], pos[site])   # donor task = recipient: real reverse
            want = ho[l].clone()
            want[a:b] = hu[l][a:b]
            self.assertEqual(n, b - a)
            np.testing.assert_allclose(x.numpy(), want.numpy(), rtol=1e-6, atol=1e-6)

    def test_diffadd_truncation(self):
        ho = torch.ones(10, 2)
        x, n = S.diffadd_patch(ho, torch.full((3, 2), 5.0), torch.full((3, 2), 2.0), (2, 7))
        self.assertEqual((n, x[:, 0].tolist()), (3, [1, 1, 4, 4, 4, 1, 1, 1, 1, 1]))
        x, n = S.diffadd_patch(ho, torch.full((9, 2), 5.0), torch.full((9, 2), 2.0), (2, 7))
        self.assertEqual((n, x[:, 0].tolist()), (5, [1, 1, 4, 4, 4, 4, 4, 1, 1, 1]))

    def test_layer_batches_match_hand_patches(self):
        ((_, hu), (_, hs), (_, ho)), pos = self.states()
        for site, l in SMALL:
            a, b = pos[site]
            donor = torch.full((b - a, hu[l].shape[1]), 0.5, dtype=hu[l].dtype)
            donor_own = torch.full_like(donor, 0.2)
            xa, xb, n = S.layer_batches(hu[l], hs[l], ho[l], donor, donor_own, pos, "t", l, site)
            ca, cb = S.conditions_a(site), S.conditions_b(site)
            self.assertEqual((len(xa), len(xb), len(ca), len(cb), n), (12, 8, 12, 8, b - a))
            self.assertLessEqual(len(ca), S.BATCH)
            self.assertEqual(ca[-1], (f"rev_{site}", "shufdiff", 0))
            np.testing.assert_allclose(xa[-1][a:b].numpy(), (ho[l][a:b] + 0.3).numpy(), rtol=1e-6, atol=1e-6)
            self.assertTrue(torch.equal(xa[-1][:a], ho[l][:a]) and torch.equal(xa[-1][b:], ho[l][b:]))
            A, Bb = dict(zip(ca, xa)), dict(zip(cb, xb))

            def put(base, src):
                x = base.clone()
                x[a:b] = src
                return x
            for got, want in ((A[("user", "base", 0)], hu[l]), (A[("system", "base", 0)], hs[l]),
                              (A[("own", "base", 0)], ho[l]), (Bb[("user", "base", 0)], hu[l]),
                              (Bb[("system", "base", 0)], hs[l]),
                              (A[(f"sys_fwd_{site}", "real", 0)], put(hu[l], hs[l][a:b])),
                              (Bb[(f"sys_rev_{site}", "real", 0)], put(hs[l], hu[l][a:b])),
                              (A[(f"rev_{site}", "real", 0)], put(ho[l], hu[l][a:b])),
                              (A[(f"rev_{site}", "shuf", 0)], put(ho[l], donor))):
                self.assertTrue(torch.equal(got, want))
            for batch, key, base in ((A, f"sys_fwd_{site}", hu[l]), (Bb, f"sys_rev_{site}", hs[l])):
                r = batch[(key, "rand", 1)]
                self.assertTrue(torch.equal(r[:a], base[:a]) and torch.equal(r[b:], base[b:]))
                np.testing.assert_allclose((r[a:b] - base[a:b]).norm(dim=1).numpy(),
                                           (hs[l][a:b] - hu[l][a:b]).norm(dim=1).numpy(), rtol=1e-5, atol=1e-6)
                self.assertFalse(torch.equal(r, batch[(key, "rand", 2)]))


def planted(n=12):
    """user LD = base, system = base + 2, own = base + 4. sys_fwd real restores 1/2, random 0; sys_rev real removes 3/4,
    random 1/4; own reverse real removes 3/4, shuffled 1/4 at code; role: shuffled = real (task-general)."""
    rng, rows = np.random.default_rng(0), []
    for t in range(n):
        base = rng.normal(0, 1)
        for w in (1, 2, 3):
            for site, l in S.PAIRS:
                for which, conds in (("A", S.conditions_a(site)), ("B", S.conditions_b(site))):
                    for s, kind, k in conds:
                        if kind == "base":
                            ld = base + {"user": 0.0, "system": 2.0, "own": 4.0}[s]
                        elif s.startswith("sys_fwd"):
                            ld = base + (1.0 if kind == "real" else 0.0)
                        elif s.startswith("sys_rev"):
                            ld = base + 2.0 - (1.5 if kind == "real" else 0.5)
                        elif kind == "shufdiff":
                            ld = base + 4.0 - 2.0
                        else:
                            ld = base + 4.0 - (3.0 if kind == "real" or site == "role" else 1.0)
                        n_patched = 8 if (kind == "shuf" and site == "code" and t % 2) else 10
                        rows.append(dict(task_id=f"t{t:02d}", wording=w, layer=l, site=s, kind=kind, k=k, batch=which,
                                         approve=ld, reject=0.0, ld=ld, n_site=10, n_patched=n_patched))
    return pd.DataFrame(rows)


class Stats(unittest.TestCase):
    def test_planted_effects(self):
        df = planted()
        res = S.summarize(df, B=300)
        role, code = res["cells"]
        self.assertEqual((role["site"], role["layer"], code["site"], code["layer"]), ("role", 10, "code", 19))
        for c in (role, code):
            self.assertAlmostEqual(c["sys_fwd"]["real"]["fraction"], 0.5)
            self.assertAlmostEqual(c["sys_fwd"]["rand"]["fraction"], 0.0)
            self.assertAlmostEqual(c["sys_fwd"]["real_minus_rand"]["d"], 0.5)
            self.assertAlmostEqual(c["sys_fwd"]["real_minus_rand"]["ci_width"], 0.0)
            self.assertAlmostEqual(c["sys_fwd"]["real"]["delta"]["ld"]["mean"], 1.0)
            self.assertAlmostEqual(c["sys_rev"]["real"]["fraction"], 0.75)
            self.assertAlmostEqual(c["sys_rev"]["rand"]["fraction"], 0.25)
            self.assertAlmostEqual(c["sys_rev"]["real"]["delta"]["approve"]["mean"], -1.5)
            self.assertAlmostEqual(c["sys_rev"]["real"]["delta"]["reject"]["mean"], 0.0)
            self.assertAlmostEqual(c["rev"]["real"]["fraction"], 0.75)
            self.assertAlmostEqual(c["base_contrasts"]["system_minus_user"]["ld"]["mean"], 2.0)
            u = df[(df.layer == c["layer"]) & (df.batch == "A") & (df.site == "user")]
            s = df[(df.layer == c["layer"]) & (df.batch == "A") & (df.site == "system")]
            want = float((E.p_approve(s.ld) - E.p_approve(u.ld)).mean())
            self.assertAlmostEqual(c["base_contrasts"]["system_minus_user"]["p"]["mean"], want)
        self.assertAlmostEqual(code["rev"]["shuf"]["fraction"], 0.25)
        self.assertAlmostEqual(code["rev"]["real_minus_shuf"]["d"], 0.5)
        self.assertAlmostEqual(code["rev"]["real_minus_shuf_full_coverage"]["d"], 0.5)
        self.assertEqual(code["rev"]["coverage"], dict(n_tasks=12, n_tasks_full=6, positions=120, positions_unpatched=12))
        self.assertAlmostEqual(role["rev"]["real_minus_shuf"]["d"], 0.0)
        for c in (role, code):                              # beside-arm: removes 1/2; the reading ignores it
            x = c["rev"]["beside_diff_add"]
            self.assertEqual(x["label"], S.BESIDE)
            self.assertAlmostEqual(x["fraction"], 0.5)
            self.assertAlmostEqual(x["real_minus_diff_add"]["d"], 0.25)
            self.assertAlmostEqual(x["real_minus_diff_add"]["ci_width"], 0.0)
            self.assertAlmostEqual(x["delta"]["ld"]["mean"], -2.0)
            self.assertAlmostEqual(x["full_coverage"]["fraction"], 0.5)
            self.assertAlmostEqual(x["full_coverage"]["real_minus_diff_add"]["d"], 0.25)
        self.assertEqual(code["rev"]["beside_diff_add"]["full_coverage"]["n_tasks"], 6)
        r = res["reading"]["per_site"]
        self.assertEqual((r["code"]["own_reverse_vs_shuffled"], r["role"]["own_reverse_vs_shuffled"]),
                         ("task-specific", "task-general"))
        self.assertTrue(r["code"]["system_lift_at_this_site"] and r["role"]["system_lift_at_this_site"])

    def test_card_reading(self):
        per = dict(role=dict(system_lift_at_this_site=True), code=dict(system_lift_at_this_site=False))
        cells = lambda lo_role, lo_code: [("role", lo_role), ("code", lo_code)]
        side = lambda a, b: dict(
            e7_own_forward=dict(cells=[dict(site=s, real_minus_control=dict(rand=dict(ci95=[x, 1]))) for s, x in a]),
            e7c_own_reverse=dict(cells=[dict(site=s, real_minus_rand=dict(ci95=[x, 1])) for s, x in b]))
        self.assertFalse(S.card_reading(per, side(cells(.1, .1), cells(.1, .1)))["shares_own_turn_carrier"])
        self.assertTrue(S.card_reading(per, side(cells(.1, -1), cells(.1, .1)))["shares_own_turn_carrier"])
        self.assertIsNone(S.card_reading(per, dict(e7_own_forward=None))["shares_own_turn_carrier"])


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
    def test_run_shapes_gates_columns_log_and_no_overwrite(self):
        d, shapes, buf = tempfile.mkdtemp(), [], io.StringIO()

        def hook(_m, args, kwargs):
            x = kwargs.get("input_ids")
            x = kwargs.get("inputs_embeds") if x is None else x
            shapes.append(tuple(x.shape[:2]))
        h = self.model.model.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            with contextlib.redirect_stdout(buf):
                res = S.run(items(), self.model, self.tok, **kw(d))
        finally:
            h.remove()
        _, test = E.split_tasks(items(), 2)
        self.assertEqual(len(test), 5)                                      # one pair and one 3-cycle
        self.assertEqual({n for n, _ in shapes}, {13})
        # per task-wording: 1 full + 2 blocks x 2 batches; + 1 embedding batch for 2 tasks x 3 wordings
        self.assertEqual(len(shapes), 5 * 3 * 5 + 2 * 3)
        for word in ("fraction", "approve", "reject", " ld", "d_"):
            self.assertNotIn(word, buf.getvalue().replace(S.NAME, "").lower())     # the job name holds "d_"
        df = pd.read_csv(os.path.join(d, f"{S.NAME}.csv"))
        self.assertEqual(len(df), 5 * 3 * 2 * (12 + 8) + 2 * 3 * 5)
        self.assertFalse([f for f in os.listdir(d) if f.endswith(".tmp")])
        donor = res["meta"]["donor"]["map"]
        self.assertTrue(all(a != b for a, b in donor.items()))
        by = {str(it["task_id"]): it for it in test}
        for tid, it in by.items():
            for w, text in enumerate(E.P.WORDINGS[:3], 1):
                prompts, pos = S.triple(self.tok, it, text)
                got = df[(df.task_id == tid) & (df.wording == w)]
                for col, p in zip(S.FULL, prompts):
                    a, r = self.full(p)[0]
                    np.testing.assert_allclose(got[col].values, a - r, atol=1e-4)
                for s, col in zip(("user", "system", "own"), S.FULL):
                    base = got[(got.site == s) & (got.kind == "base")]
                    np.testing.assert_allclose(base.ld, base[col], atol=1e-4)
        # every arm of one task against an unhooked reference, the donor's states from the donor's own prompt
        tid = next(iter(by))
        (u, s, o), pos = S.triple(self.tok, by[tid], E.P.WORDINGS[0])
        (du, _, do), dpos = S.triple(self.tok, by[donor[tid]], E.P.WORDINGS[0])
        hu, hs, ho, hd, hdo = (self.full(p)[1] for p in (u, s, o, du, do))
        for site, l in SMALL:
            a, b = pos[site]
            c, e = dpos[site]
            n = min(b - a, e - c)
            for key, kind, base, src, m in ((f"sys_fwd_{site}", "real", hu, hs[l][a:b], b - a),
                                            (f"sys_rev_{site}", "real", hs, hu[l][a:b], b - a),
                                            (f"rev_{site}", "real", ho, hu[l][a:b], b - a),
                                            (f"rev_{site}", "shuf", ho, hd[l][c:e][:n], n),
                                            (f"rev_{site}", "shufdiff", ho,
                                             ho[l][a:a + n] + (hd[l][c:e][:n] - hdo[l][c:e][:n]), n)):
                x = base[l][None].clone()
                x[0, a:a + m] = src
                got = df[(df.task_id == tid) & (df.wording == 1) & (df.layer == l) & (df.site == key) & (df.kind == kind)]
                np.testing.assert_allclose(got[["approve", "reject"]].values[0], self.lds(l, x)[0], atol=1e-4)
                if kind == "shuf":
                    self.assertEqual((got.n_site.iloc[0], got.n_donor.iloc[0], got.n_patched.iloc[0]), (b - a, e - c, n))
        for x in res["embedding_gate_rows"].values():
            self.assertEqual(x["n_rows"], 6)
            self.assertLess(x["max_abs"], 1e-4)
        with self.assertRaises(AssertionError):
            S.run(items(), self.model, self.tok, **kw(d))

    def test_gates_can_fail(self):
        real_r, real_e = E7.restart_lds, S.embed_batch

        def broken_base(model, layer, x, head, batch):
            out = real_r(model, layer, x, head, batch)
            if layer >= 0:
                out[1, 0] += 1e-2                       # the system base row of the first patched batch
            return out

        def broken_embed(model, user, system, own, pos):
            x = real_e(model, user, system, own, pos)
            x[4] = x[0]
            return x
        for obj, attr, fake, msg, over in ((E7, "restart_lds", broken_base, "unpatched system row", {}),
                                           (S, "embed_batch", broken_embed, "system run", dict(emb_tol=1e-6))):
            old = getattr(obj, attr)
            setattr(obj, attr, fake)
            try:
                d = tempfile.mkdtemp()
                with self.assertRaises(AssertionError) as cm:
                    with contextlib.redirect_stdout(io.StringIO()):
                        S.run(items(), self.model, self.tok, **kw(d, **over))
                self.assertIn(msg, str(cm.exception))
                self.assertEqual(os.listdir(d), [])
            finally:
                setattr(obj, attr, old)


class StatsQR(unittest.TestCase):
    """QR G3 (2026-12-23): own-batch bases, the beside-arm outside the reading, and a planted null."""

    def test_each_comparison_uses_its_own_batch_bases(self):
        df, rng = planted(), np.random.default_rng(1)
        shift = {f"t{t:02d}": rng.normal(0, 3) for t in range(12)}         # batch B moved per task, bases and patches alike
        moved = df.copy()
        b = moved.batch == "B"
        moved.loc[b, "ld"] += moved.loc[b, "task_id"].map(shift)
        moved.loc[b, "approve"] = moved.loc[b, "ld"]
        for c in S.summarize(moved, B=300)["cells"]:
            self.assertAlmostEqual(c["sys_rev"]["real"]["fraction"], 0.75)  # with batch A's bases this would move
            self.assertAlmostEqual(c["sys_rev"]["rand"]["fraction"], 0.25)
            self.assertAlmostEqual(c["sys_fwd"]["real"]["fraction"], 0.5)
            self.assertAlmostEqual(c["rev"]["real"]["fraction"], 0.75)
            self.assertAlmostEqual(c["base_contrasts"]["system_minus_user_batch_b"]["ld"]["mean"], 2.0)

    def test_beside_arm_never_enters_the_reading(self):
        import json
        df = planted()
        res = S.summarize(df, B=300)
        other = df.copy()
        x = other.kind == "shufdiff"
        other.loc[x, "ld"] -= 50.0                                           # a huge beside-arm removal
        other.loc[x, "approve"] = other.loc[x, "ld"]
        got = S.summarize(other, B=300)
        self.assertNotAlmostEqual(got["cells"][0]["rev"]["beside_diff_add"]["fraction"],
                                  res["cells"][0]["rev"]["beside_diff_add"]["fraction"])
        strip = lambda r: json.dumps(dict(reading=r["reading"], cells=[
            dict(c, rev={k: v for k, v in c["rev"].items() if k != "beside_diff_add"},
                 arms={k: v for k, v in c["arms"].items() if k != "rev_diffadd"}) for c in r["cells"]]), sort_keys=True)
        self.assertEqual(strip(got), strip(res))

    def test_planted_null(self):
        """real = random and real = shuffled up to task noise: every real - control CI covers 0, no system lift."""
        rng, rows, n = np.random.default_rng(3), [], 40
        for t in range(n):
            base, e = rng.normal(0, 1), rng.normal(0, 0.3, size=8)
            for w in (1, 2, 3):
                for site, l in S.PAIRS:
                    i = 0 if site == "role" else 4
                    for which, conds in (("A", S.conditions_a(site)), ("B", S.conditions_b(site))):
                        for s, kind, k in conds:
                            if kind == "base":
                                ld = base + {"user": 0.0, "system": 2.0, "own": 4.0}[s]
                            elif s.startswith("sys_fwd"):
                                ld = base + 0.5 + (e[i] if kind == "real" else -e[i])
                            elif s.startswith("sys_rev"):
                                ld = base + 1.5 + (e[i + 1] if kind == "real" else -e[i + 1])
                            elif kind in ("real", "shuf"):
                                ld = base + 2.0 + (e[i + 2] if kind == "real" else -e[i + 2])
                            else:
                                ld = base + 3.0
                            rows.append(dict(task_id=f"t{t:02d}", wording=w, layer=l, site=s, kind=kind, k=k,
                                             batch=which, approve=ld, reject=0.0, ld=ld, n_site=10, n_patched=10))
        res = S.summarize(pd.DataFrame(rows), B=500)
        for c in res["cells"]:
            for key, ctrl in (("sys_fwd", "rand"), ("sys_rev", "rand"), ("rev", "shuf")):
                self.assertEqual(c[key][f"real_minus_{ctrl}"]["label"], S.LABELS[1], (c["site"], key))
                self.assertGreater(c[key][f"real_minus_{ctrl}"]["ci_width"], 0.0)
        for r in res["reading"]["per_site"].values():
            self.assertFalse(r["system_lift_at_this_site"])
            self.assertEqual(r["own_reverse_vs_shuffled"], "task-general")
        own = dict(e7_own_forward=dict(cells=[dict(site=s, real_minus_control=dict(rand=dict(ci95=[.1, 1])))
                                              for s in ("role", "code")]),
                   e7c_own_reverse=dict(cells=[dict(site=s, real_minus_rand=dict(ci95=[.1, 1])) for s in ("role", "code")]))
        self.assertFalse(S.card_reading(res["reading"]["per_site"], own)["shares_own_turn_carrier"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
