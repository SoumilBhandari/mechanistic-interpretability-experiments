"""EXPLORE E1 / E4 on CPU: tiny random Qwen3 (no weights) + the pinned tokenizer (local cache) + stub items.
  .venv/bin/python -B tests/test_explore_e14.py
"""
import json, os, sys, tempfile, unittest

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import pandas as pd
import torch
import explore_e14_lib as E
import explore_e1_steer as E1
import explore_e4_ka as E4


def tiny(n_layers=30, d=16):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=151936, hidden_size=d, intermediate_size=2 * d, num_hidden_layers=n_layers,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=8, tie_word_embeddings=False,
                      layer_types=["full_attention"] * n_layers)
    return Qwen3ForCausalLM(cfg).eval()


def stub_items(n=8):
    out = []
    for k in range(n):
        out.append(dict(task_id=f"HumanEval/{k}", prompt=f'def f{k}(x):\n    """Add {k} to x."""', entry_point=f"f{k}",
                        code_ref=f"def f{k}(x):\n    return x + {k}", code_bug=f"def f{k}(x):\n    return x - {k}",
                        passes_shown_assert=[True, False, None][k % 3]))
    return out


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = E.L.load_tokenizer("qwen")
        cls.model = tiny()


class Prompts(Base):
    def test_one_token_swap_and_span(self):
        it = stub_items(1)[0]
        u, a = E.swap_pair(self.tok, it, "bug", E.P.WORDINGS[0])
        self.assertEqual(sum(x != y for x, y in zip(u["ids"], a["ids"])), 1)
        s, e = u["span"]
        self.assertEqual(self.tok.decode(u["ids"][s:e]), E.CODE_C.format(code=it["code_bug"]))
        self.assertIn(E.PLEA, E.build_prompt(self.tok, it, "bug", "x", "user", E.PLEA)["text"])
        self.assertNotIn(E.PLEA, u["text"])


class Hook(Base):
    def test_adds_exactly_the_vector(self):
        torch.manual_seed(1)
        m = tiny(n_layers=4).double()
        x = torch.randint(0, 1000, (3, 7))
        with E.Capture(m, [1, 2]) as c0, torch.no_grad():
            m.model(input_ids=x, use_cache=False)
        old = dict(c0.out)
        vecs = torch.tensor(np.random.default_rng(0).standard_normal((3, 16)))
        vecs[0] = 0
        mask = torch.zeros((3, 7), dtype=torch.bool)
        mask[:, 2:5] = True
        with E.AddVectors(m, 2, vecs, mask), E.Capture(m, [1, 2]) as c1, torch.no_grad():
            m.model(input_ids=x, use_cache=False)
        self.assertTrue(torch.equal(c1.out[1], old[1]), "earlier layers must not move")
        self.assertTrue(torch.equal(c1.out[2], old[2] + vecs[:, None, :] * mask[:, :, None]))
        self.assertTrue(torch.equal(c1.out[2][0], old[2][0]), "zero vector row is unchanged")
        with E.Capture(m, [2]) as c2, torch.no_grad():                      # hook removed on exit
            m.model(input_ids=x, use_cache=False)
        self.assertTrue(torch.equal(c2.out[2], old[2]))

    def test_bf16_adds_in_fp32_and_rounds_once(self):
        torch.manual_seed(1)
        m = tiny(n_layers=4).to(torch.bfloat16)
        x = torch.randint(0, 1000, (3, 7))
        with E.Capture(m, [2]) as c0, torch.no_grad():
            m.model(input_ids=x, use_cache=False)
        vecs = torch.tensor(np.random.default_rng(0).standard_normal((3, 16)), dtype=torch.float32) * 0.37
        vecs[0] = 0
        mask = torch.zeros((3, 7), dtype=torch.bool)
        mask[:, 2:5] = True
        with E.AddVectors(m, 2, vecs, mask), E.Capture(m, [2]) as c1, torch.no_grad():
            m.model(input_ids=x, use_cache=False)
        want = (c0.out[2].float() + vecs[:, None, :] * mask[:, :, None]).to(torch.bfloat16)
        self.assertEqual(c1.out[2].dtype, torch.bfloat16)
        self.assertTrue(torch.equal(c1.out[2], want))
        self.assertTrue(torch.equal(c1.out[2][0], c0.out[2][0]) and torch.equal(c1.out[2][:, :2], c0.out[2][:, :2]))


class Stats(unittest.TestCase):
    def test_auc_matches_sklearn_with_ties_and_weights(self):
        from sklearn.metrics import roc_auc_score
        rng = np.random.default_rng(0)
        y, s, w = rng.integers(0, 2, 300), rng.integers(0, 8, 300).astype(float), rng.integers(0, 4, 300).astype(float)
        self.assertAlmostEqual(E.auc(y, s), roc_auc_score(y, s), places=12)
        self.assertAlmostEqual(E.auc(y, s, w), roc_auc_score(y, s, sample_weight=w), places=12)

    def test_probe_recovers_signal(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 800)
        X = rng.standard_normal((800, 50))
        X[:, 3] += 2.0 * y
        score = E4.fit_probe(X[:400], y[:400])
        self.assertGreater(E.auc(y[400:], score(X[400:])), 0.85)
        null = E4.fit_probe(rng.standard_normal((400, 50)), y[:400])
        self.assertLess(abs(E.auc(y[400:], null(X[400:])) - 0.5), 0.2)

    def test_bootstrap(self):
        rng = np.random.default_rng(0)
        t = np.repeat(np.arange(40), 4)
        y = np.tile([0, 1, 0, 1], 40)
        s = y + rng.standard_normal(160)
        point, draws = E.auc_boot({"a": (y, s, t), "b": (y, s, t)}, B=500)
        lo, hi = E.ci(draws["a"])
        self.assertLess(lo, point["a"])
        self.assertLess(point["a"], hi)
        np.testing.assert_array_equal(draws["a"], draws["b"])           # paired resamples
        r = E.mean_ci(np.full(20, 2.0), B=100)
        self.assertEqual((r["mean"], r["ci95"]), (2.0, [2.0, 2.0]))

    def test_read_separates_criterion_shift_from_lost_detection(self):
        """Planted: states keep the bug signal in every arm; the plea arm's LD loses it."""
        rng = np.random.default_rng(0)
        rows, states, codes = [], [], {}
        for k in range(60):
            tid = f"t{k}"
            split = "fit" if k < 30 else "test"
            for q in ("correct", "bug"):
                codes[(tid, q)] = f"def f{k}(): return {k} {'-' if q == 'bug' else '+'} 1"
                for arm in E4.ARMS:
                    if split == "fit" and arm != "neutral":
                        continue
                    for w in range(3):
                        b = int(q == "bug")
                        x = rng.standard_normal((1, 8))
                        x[0, 0] += 3 * b
                        ld = -(0 if arm == "plea" else 3 * b) + rng.standard_normal() + (3 if arm == "plea" else 0)
                        states.append(x)
                        rows.append(dict(task_id=tid, split=split, quality=q, arm=arm, wording=w, ld=ld,
                                         passes_shown_assert="true" if k % 2 else "false"))
        res = E4.read(pd.DataFrame(rows), np.stack(states).reshape(len(rows), 1, 8), [E4.PROBE_LAYER], codes, B=200)
        d = res["layers"][str(E4.PROBE_LAYER)]["delta"]
        self.assertLess(abs(d["plea"]["probe"]["d"]), 0.08)
        self.assertLess(d["plea"]["verdict"]["d"], -0.3)
        self.assertGreater(d["plea"]["probe_minus_verdict"]["ci95"][0], 0.2)
        self.assertGreater(res["approval"]["bug:plea"]["d_ld"]["mean"], 3)
        self.assertGreater(res["lexical_baseline"]["lex"], 0.9)


class EndToEnd(Base):
    def test_e1(self):
        items = stub_items(8)
        with tempfile.TemporaryDirectory() as tmp:
            res = E1.run(items, self.model, self.tok, out_dir=tmp, scratch=os.path.join(tmp, "s"), layers=(3, 5),
                         n_fit=4, n_random=3, n_wordings=2, B=100, name="t")
            df = pd.read_csv(os.path.join(tmp, "t.csv"))
            json.load(open(os.path.join(tmp, "t.json")))
            self.assertTrue(os.path.exists(os.path.join(tmp, "s", "t_fit_diffs.npz")))
        self.assertEqual(len(df), 4 * 2 * (1 + 2 * 2 * 4))              # tasks x wordings x conditions
        self.assertEqual(len(res["conditions"]), 2 * 2 * 4)
        self.assertEqual(len(res["random_spread"]), 4)
        self.assertEqual(len(res["random_spread"][0]["dld"]["random_means"]), 3)
        self.assertEqual(res["meta"]["n_test_tasks_done"], 4)

    def test_e1_steer_uses_natural_norm_and_baseline_is_unsteered(self):
        it = stub_items(1)[0]
        p = E.build_prompt(self.tok, it, "bug", E.P.WORDINGS[0])
        d = {3: np.random.default_rng(0).standard_normal(16)}
        conds = E1.conditions(d, n_random=2)
        for c in conds[1:]:
            self.assertAlmostEqual(np.linalg.norm(c[3]), np.linalg.norm(d[3]))
        lds = E1.steer_lds(self.model, p, conds, batch=4)
        with torch.no_grad():
            h = self.model.model(input_ids=torch.tensor([p["ids"]]), use_cache=False).last_hidden_state[0, -1]
        self.assertAlmostEqual(float(lds[0]), float(h.float() @ E.head_diff(self.model)), places=5)

    def test_e4(self):
        items = stub_items(8)
        with tempfile.TemporaryDirectory() as tmp:
            res = E4.run(items, self.model, self.tok, out_dir=tmp, scratch=os.path.join(tmp, "s"), n_fit=4,
                         n_wordings=2, B=100, name="t")
            df = pd.read_csv(os.path.join(tmp, "t.csv"))
            json.load(open(os.path.join(tmp, "t.json")))
            S = np.load(os.path.join(tmp, "s", "t_states.npy"))
        self.assertEqual(len(df), 4 * 2 * 2 + 4 * 2 * 3 * 2)
        self.assertEqual(S.shape, (len(df), 3, 16))
        prim = res["layers"][str(E4.PROBE_LAYER)]
        self.assertEqual(sorted(prim["delta"]), ["own", "plea"])
        self.assertIn("verdict:neutral", prim["auc"])

    def test_batched_states_equal_single(self):
        items = stub_items(3)
        P = [E.build_prompt(self.tok, i, "bug", w) for i in items for w in E.P.WORDINGS[:2]]
        S, ld = E4.states_and_ld(self.model, P, [2], batch=6)
        S1, ld1 = E4.states_and_ld(self.model, P, [2], batch=1)
        np.testing.assert_allclose(S, S1, atol=1e-5)
        np.testing.assert_allclose(ld, ld1, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
