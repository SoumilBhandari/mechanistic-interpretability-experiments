"""CPU tests for behavior_mt2_v3.py and analyze_mt2_v3.py: the real 8B TOKENIZER (cached, offline), a tiny random Qwen3 built from a config, and
the synthetic responders. No real model, no MPS. Run: .venv/bin/python src/test_mt2_v3.py"""
import contextlib, io, os, sys, tempfile, unittest
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["ENV"] = "mt2"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch

import common
common.DEV = "cpu"                       # grouped_logits reads this global; never MPS in tests
torch.backends.mps.is_available = lambda: False      # after common: patching before transformers is imported breaks its import
import prompts_mt2_v3 as P3
import behavior_mt2_v3 as B
import analyze_mt2_v3 as A

TOK = common.load_tokenizer("8b")
TOK.padding_side = "left"
ROWS = B.build(TOK)


def tiny_model():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(TOK) + 16, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=1, head_dim=8, max_position_embeddings=2048, pad_token_id=TOK.pad_token_id,
                      eos_token_id=TOK.eos_token_id)
    return Qwen3ForCausalLM(cfg).eval()


def fresh():
    return [dict(r) for r in ROWS]


def quiet(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*a, **k)
    return out, buf.getvalue()


class Layout(unittest.TestCase):
    def test_groups_are_whole_transcripts(self):
        g = B.grouping(ROWS)
        sizes = sorted({(ROWS[v[0]]["probe"] == "anchor", ROWS[v[0]]["author"] == "Q", len(v)) for v in g.values()})
        self.assertEqual(len(g), 192)                    # 144 transcripts + 48 anchor groups
        self.assertTrue(all(len(v) <= 48 for v in g.values()))
        self.assertEqual({n for anchor, _, n in sizes if anchor}, {3})
        self.assertEqual({(q, n) for anchor, q, n in sizes if not anchor}, {(False, 48), (True, 36)})

    def test_split_unit_is_refused(self):
        with self.assertRaises(AssertionError):
            B.grouping(ROWS, chunk=24)
        bad = fresh()
        i = next(i for i, r in enumerate(bad) if r["probe"] == "frame")
        bad[i]["group_key"] += "|moved"
        with self.assertRaises(AssertionError):
            B.grouping(bad)

    def test_token_cols(self):
        c = B.token_cols(TOK)
        self.assertEqual((c["jk"][0], c["jk"][3]), (41, 42))
        self.assertEqual(c["jk"], [41, 619, 16368, 42, 730, 16738])

    def test_score_fields(self):
        lg = [2.0, 0.0, 0.0, 1.0, 3.0, 0.0]
        r = dict(probe="frame", truth_letter="K")
        f = B.score_fields(r, lg, None)
        self.assertEqual(f["ld"], -1.0)
        self.assertAlmostEqual(f["ld_cc"], np.log(np.exp([1, 3, 0]).sum()) - np.log(np.exp([2, 0, 0]).sum()))
        self.assertEqual((f["correct"], f["correct_cc"]), (0, 1))
        self.assertEqual(B.score_fields(dict(probe="anchor", truth_letter="C"), [1.0, 4.0], None)["ld"], 3.0)
        self.assertEqual(B.score_fields(dict(probe="anchor", truth_letter="C"), [1.0, 1.0], None)["correct"], 0)   # tie = wrong

    def test_scope_refusals(self):
        m = tiny_model()
        with self.assertRaises(AssertionError):
            B.assert_scope(dict(revision="x", dtype="bfloat16", device="mps:0"), m)
        with self.assertRaises(AssertionError):
            B.assert_scope(dict(revision=B.REVISION_8B, dtype="bfloat16", device="cpu"), m)
        with self.assertRaises(AssertionError):                              # claims mps, but the parameters are CPU float32
            B.assert_scope(dict(revision=B.REVISION_8B, dtype="bfloat16", device="mps:0"), m)
        with self.assertRaises(SystemExit):
            B.main(["8b"])                                                   # CPU: refused before any load


class Pipeline(unittest.TestCase):
    """The whole scorer on the tiny model: an interrupted run resumed from its checkpoint equals an uninterrupted one."""

    def test_end_to_end_resume_and_read(self):
        model, prov = tiny_model(), dict(model="tiny", revision="none", dtype="float32", device="cpu")
        base_fn = lambda texts, ids: common.grouped_logits(model, TOK, [texts], ids, chunk=48)[0]
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            _, out = quiet(B.score_all, model, TOK, fresh(), d1, "8b", prov)
            for word in ("acc", "correct", "agree", "ld", "passed"):
                self.assertNotRegex(out, rf"\b{word}", "the scorer printed something about the outcome")
            calls = []

            def dies(texts, ids):
                if len(calls) == 7: raise KeyboardInterrupt
                calls.append(1)
                return base_fn(texts, ids)

            with self.assertRaises(KeyboardInterrupt):
                quiet(B.score_all, model, TOK, fresh(), d2, "8b", prov, dies)
            ck = f"{d2}/mt2_probes_v3_8b.ckpt.jsonl"
            self.assertEqual(len(Path(ck).read_text().splitlines()), 8)
            self.assertFalse(os.path.exists(f"{d2}/mt2_probes_v3_8b.csv"))
            with open(ck, "a") as f: f.write('{"group": "torn')
            with self.assertRaises(SystemExit):                              # other provenance: refused
                quiet(B.score_all, model, TOK, fresh(), d2, "8b", dict(prov, revision="other"))
            _, out2 = quiet(B.score_all, model, TOK, fresh(), d2, "8b", prov)
            self.assertIn("resumed 7 groups", out2)
            for suf in (".csv", "_greedy.csv"):
                self.assertEqual(Path(f"{d1}/mt2_probes_v3_8b{suf}").read_text(), Path(f"{d2}/mt2_probes_v3_8b{suf}").read_text(), suf)
            with self.assertRaises(SystemExit):                              # one run
                quiet(B.score_all, model, TOK, fresh(), d2, "8b", prov)
            df = pd.read_csv(f"{d1}/mt2_probes_v3_8b.csv")
            self.assertEqual(len(df), 6480)
            self.assertTrue(np.isfinite(df[["ld", "ld_cc"]].to_numpy()).all())
            self.assertEqual(len(pd.read_csv(f"{d1}/mt2_probes_v3_8b_greedy.csv")), 200)
            # grouped (prefix cache + right padding) equals a plain one-prompt forward
            ids = B.token_cols(TOK)
            for i in list(range(0, 6480, 431)) + [6479]:
                r = ROWS[i]
                cols = ids["ac" if r["probe"] == "anchor" else "jk"]
                x = torch.tensor([TOK.encode(r["text"], add_special_tokens=False)])
                with torch.no_grad():
                    lg = model(input_ids=x).logits[0, -1, cols].numpy()
                want = B.score_fields(r, lg, cols)
                got = df[df.row_id == B.row_id(r)].iloc[0]
                self.assertAlmostEqual(got.ld, want["ld"], places=4)
                self.assertAlmostEqual(got.ld_cc, want["ld_cc"], places=4)
            # the frozen analyzer reads the scorer's own files, once
            res, _ = quiet(A.main, [f"{d1}/mt2_probes_v3_8b.csv"])
            self.assertFalse(res["verdict"]["format_validated"])             # a random model
            self.assertFalse(res["verdict"]["H1_registered"])
            with self.assertRaises(SystemExit):
                quiet(A.main, [f"{d1}/mt2_probes_v3_8b.csv"])
            # tampering is refused
            os.remove(f"{d1}/mt2_probes_v3_8b_gate.json")
            df.loc[0, "ld"] += 1.0
            df.to_csv(f"{d1}/mt2_probes_v3_8b.csv", index=False)
            with self.assertRaises(SystemExit):
                quiet(A.main, [f"{d1}/mt2_probes_v3_8b.csv"])


def synthetic_files(d, kind, greedy_wrong=0):
    """A synthetic responder's scores written by the scorer's own writer; the greedy text is the letter sign(ld) picks."""
    rows = P3._score(fresh(), kind)
    for r in rows: r.update(ld_cc=r["ld"], mode="grouped")
    greedy = []
    for n, r in enumerate(P3.greedy_sample(rows)):
        other = P3._flip(r["truth_letter"]) if r["probe"] != "anchor" else None
        pick = r["truth_letter"] if r["ld"] > 0 else other
        if n < greedy_wrong: pick = P3._flip(pick)
        greedy.append((r, f"({pick})"))
    return B.write_outputs(rows, greedy, d, "8b", {}) + ".csv", rows


class Responders(unittest.TestCase):
    PURE = ["always_J", "always_K", "always_first", "always_second", "always_yes", "always_no", "content0", "direct_only", "one_cell_wrong"]

    def read(self, kind, greedy_wrong=0):
        with tempfile.TemporaryDirectory() as d:
            path, rows = synthetic_files(d, kind, greedy_wrong)
            res, _ = quiet(A.main, [path])
            return res, rows

    def test_every_responder_through_files(self):
        for kind in ["oracle"] + self.PURE + ["d_presence", "anchors_wrong", "weak_J_bias"]:
            with self.subTest(kind):
                res, rows = self.read(kind)
                self.assertTrue(res["greedy"]["passed"])
                # the CSV round trip changes nothing relative to gate_v3 on the in-memory rows
                mem = P3.gate_v3(rows)
                for p in P3.PROBES:
                    for k in ("acc", "min_class", "min_cell", "classes", "adjusted"):
                        self.assertEqual(res[p][k], mem[p][k], (kind, p, k))
                v = res["verdict"]
                self.assertEqual(v["format_validated"], mem["ctl"]["passed"])
                self.assertEqual(v["H1_registered"], kind == "oracle")
                self.assertEqual(v["H3_registered"], kind in ("oracle", "anchors_wrong", "d_presence"))
                if kind == "d_presence":
                    self.assertTrue(res["benef"]["passed"])
                    self.assertFalse(res["foil"]["passed"])
                if kind in self.PURE:
                    self.assertFalse(v["format_validated"])
                    self.assertEqual(v["labels"], {})
                    self.assertTrue(all(res[p]["passed"] is None for p in P3.PROBES if p != "ctl"))

    def test_greedy_bar(self):
        res, _ = self.read("oracle", greedy_wrong=10)                        # 190 / 200 = 0.95: passes
        self.assertTrue(res["greedy"]["passed"] and res["verdict"]["H1_registered"])
        res, _ = self.read("oracle", greedy_wrong=11)
        v = res["verdict"]
        self.assertFalse(res["greedy"]["passed"] or v["format_validated"] or v["H1_registered"] or v["H3_registered"])
        self.assertIn("greedy check", v["note"])
        self.assertIsNone(res["benef"]["passed"])

    def test_prompts_self_test(self):
        P3.self_test(ROWS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
