"""Mechanism stage A on CPU: tiny random Qwen3 and Llama (no weights) + the pinned tokenizers (local cache) + stub items.
  OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -B tests/test_mech_stageA.py
"""
import contextlib, copy, io, itertools, json, os, sys, tempfile, unittest, weakref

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
import mech_stageA as M
import explore_e14_lib as E
import explore_e7_patch as E7
import explore_e7b as B7
import explore_e7e as S
from test_explore_e14 import tiny
from test_explore_e7d import items

PAIRS = (("role", 1), ("code", 3))
NL = 6
TOK = {m: M.L.load_tokenizer(m) for m in M.MODELS}
ITEMS = items(10)                          # n_fit 4 -> 6 test tasks (> N_SHUF), 3 dev tasks


def tiny_llama(n_layers=NL, d=16):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=128256, hidden_size=d, intermediate_size=2 * d, num_hidden_layers=n_layers,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=8, tie_word_embeddings=False)
    return LlamaForCausalLM(cfg).eval()


MODELS = dict(qwen=tiny(n_layers=NL).double(), llama=tiny_llama().double())
LOADS = []


def loader(name):
    LOADS.append(name)
    return MODELS[name], dict(model=name, dtype=["mock"])


def cfg(d, **over):
    base = dict(out=d, wording_ids=(4, 5, 6), dev_wording_ids=(1, 2), n_fit=4, n_dev=3, blocks=(1, 3),
                qwen_pairs=PAIRS, assumed_llama_pairs=PAIRS, n_decode=2, emb_tasks=1, loader=loader,
                cap_gpuh=4.3, n_layers=dict(qwen=NL, llama=NL))
    base.update(over)
    return M.defaults(**base)


def go(c):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = M.run(c, TOK, ITEMS)
    return code, buf.getvalue()


def rows(d, m, unit):
    return M.read_rows(os.path.join(d, "parts", m, f"{unit}.csv"))


def jload(*p):
    with open(os.path.join(*p)) as f:
        return json.load(f)


FULL = {}


def full_run():
    """One complete tiny run, shared by the read-only tests."""
    if not FULL:
        d = tempfile.mkdtemp()
        del LOADS[:]
        code, log = go(cfg(d))
        FULL.update(d=d, code=code, log=log, loads=list(LOADS))
    return FULL


def ctx(name):
    diff, W = M.heads(MODELS[name], name)
    return dict(name=name, model=MODELS[name], tok=TOK[name], diff=diff, W=W)


class Frozen(unittest.TestCase):
    def test_spec_and_constants(self):
        M.check_spec()
        self.assertEqual(M.WORDING_IDS, tuple(range(4, 21)))
        self.assertEqual(M.DEV_WORDING_IDS, (1, 2, 3))
        self.assertFalse(set(M.DEV_WORDING_IDS) & set(M.WORDING_IDS))
        self.assertEqual(M.SWEEP_BLOCKS, (3, 6, 9, 12, 15, 18, 21, 24))
        self.assertEqual((M.N_DEV, M.N_SWEEP_RAND, M.N_DECODE_CELL, len(M.DECODE_CELLS)), (40, 3, 20, 10))
        self.assertEqual(M.QWEN_PAIRS, (("role", 10), ("code", 19)))
        self.assertEqual((M.CAP_GPUH, M.GPUH_PER_WALL_H, M.BATCH, M.NONANSWER_MAX), (4.3, 0.5, 1, 0.01))
        self.assertEqual((M.FIELLER_BELOW, M.ASSUMED_S_PER_TOKEN), (4.0, 0.001))
        self.assertEqual((E7.RESTART_TOL, E7.ALL_SITES_TOL), (1e-3, 0.05))
        self.assertEqual((M.UNIT_MARGIN, M.TAIL_S, M.ASSUMED_LOAD_S, M.TIE_TOL), (1.3, 600.0, 300.0, 1e-9))
        self.assertEqual(M.ASSUMED_LLAMA_PAIRS, (("role", 9), ("code", 17)))
        real = M.SPEC_SHA
        M.SPEC_SHA = "0" * 64
        try:
            with self.assertRaises(AssertionError):
                M.check_spec()
        finally:
            M.SPEC_SHA = real

    def test_dev_is_disjoint_from_test(self):
        many = items(163)
        dev, test = M.split_items(many)
        fit, _ = E.split_tasks(many, 82)
        self.assertEqual((len(dev), len(test)), (40, 81))
        self.assertEqual([i["task_id"] for i in dev], [i["task_id"] for i in fit[:40]])
        self.assertFalse({i["task_id"] for i in dev} & {i["task_id"] for i in test})


class Llama(unittest.TestCase):
    def test_prompts_and_sites(self):
        tok = TOK["llama"]
        for it in ITEMS[:3]:
            for w in (1, 4, 20):
                u, a = M.swap_pair(tok, "llama", it, M.P.WORDINGS[w - 1])
                pos = M.sites(tok, "llama", u, a)
                x, y = pos["role"]
                self.assertEqual(y - x, 4)
                self.assertEqual(tok.decode(u["ids"][x:y]), "<|start_header_id|>user<|end_header_id|>\n\n")
                self.assertEqual(tok.decode(a["ids"][x:y]), "<|start_header_id|>assistant<|end_header_id|>\n\n")
                self.assertEqual([i for i, (p, q) in enumerate(zip(u["ids"], a["ids"])) if p != q], [x + 1])
                s, e = pos["code"]
                self.assertEqual(s, y)
                self.assertEqual(tok.decode(u["ids"][s:e]), E.CODE_C.format(code=it["code_bug"]))
                self.assertEqual(pos["later"], (e, len(u["ids"])))
                self.assertEqual(u["ids"], M.L.encode(tok, u["text"]))
        bad = dict(u, span=(u["span"][0] + 1, u["span"][1]))
        with self.assertRaises(AssertionError):
            M.sites(tok, "llama", bad, dict(a, span=bad["span"]))

    def test_qwen_prompts_are_e7s(self):
        tok = TOK["qwen"]
        u, a = M.swap_pair(tok, "qwen", ITEMS[0], M.P.WORDINGS[3])
        want = E.swap_pair(tok, ITEMS[0], "bug", M.P.WORDINGS[3])
        self.assertEqual((u["ids"], a["ids"]), (want[0]["ids"], want[1]["ids"]))
        self.assertEqual(M.sites(tok, "qwen", u, a), E7.sites(*want))

    def test_llama_restart_is_the_full_forward(self):
        c = ctx("llama")
        u, a = M.swap_pair(TOK["llama"], "llama", ITEMS[0], M.P.WORDINGS[3])
        pos = M.sites(TOK["llama"], "llama", u, a)
        (lu, hu), (lo, ho) = M.full(c, u, [1, 3]), M.full(c, a, [1, 3])
        for l in (1, 3):
            st = M.restart(c, l, torch.stack([hu[l], ho[l]]))
            np.testing.assert_allclose(st["ld"], [lu, lo], atol=1e-6)
            # a forward patch at the role site equals a hooked full forward with the own states at those positions
            x = M.patched_row(hu[l], ho[l], pos, "t", ["t"], l, "role", "fwd", "real", 0, {})
            with M.patch_hook(MODELS["llama"], l, x[0], pos["role"]), torch.no_grad():
                h = MODELS["llama"].model(input_ids=torch.tensor([u["ids"]]), use_cache=False).last_hidden_state
            self.assertAlmostEqual(float(h[0, -1] @ c["diff"].double()), float(M.restart(c, l, x)["ld"][0]), places=5)
            g = M.new_gates()
            M.gate_all_sites(c, hu[l], ho[l], pos, l, lo, "", g)
            self.assertLess(g["all_sites"], 1e-8)
        g = M.new_gates()
        _, st = M.gate_embedding(c, (u, a), pos, lu, lo, "", g)
        self.assertLess(g["embed_minus_own"], 1e-8)
        self.assertGreater(abs(lo - lu), 1e-6)


class Loader(unittest.TestCase):
    """load_model with the GPU, the lock and the weights faked: what it asks for and what it refuses."""

    def load(self, stored, gpus=1):
        import gpulock, transformers
        seen = {}

        class Fake(type(tiny(n_layers=2))):
            def to(self, *a, **k):
                return self if a == ("cuda",) else super().to(*a, **k)

        def pretrained(repo, **kw):
            seen.update(kw, repo=repo)
            m = tiny(n_layers=2).to(stored)
            m.__class__ = Fake
            m.config._attn_implementation = kw["attn_implementation"]
            return m
        keep = [(torch.cuda, "is_available"), (torch.cuda, "device_count"), (torch.cuda, "get_device_name"),
                (gpulock, "acquire"), (M.L, "assert_snapshot"), (transformers.AutoModelForCausalLM, "from_pretrained"),
                (torch, "use_deterministic_algorithms")]
        old = [o.__dict__[n] for o, n in keep]
        new = [lambda: True, lambda: gpus, lambda i=0: "mock A40", lambda: None, lambda m: None, pretrained,
               lambda *a, **k: seen.update(deterministic=a)]
        try:
            for (o, n), v in zip(keep, new):
                setattr(o, n, v)
            _, info = M.load_model("llama")
        finally:
            for (o, n), v in zip(keep, old):
                setattr(o, n, v)
        return seen, info

    def test_fp32_pinned_and_recorded(self):
        seen, info = self.load(torch.float32)
        pin = M.L.PINS["llama"]
        self.assertEqual((seen["repo"], seen["revision"], seen["dtype"], seen["attn_implementation"],
                          seen["local_files_only"], seen["deterministic"]),
                         (pin["repo"], pin["rev"], torch.float32, "sdpa", True, (True,)))
        self.assertEqual((info["dtype"], info["revision"], info["allow_tf32"]), (["torch.float32"], pin["rev"], False))

    def test_refuses_other_dtypes_and_gpu_counts(self):
        with self.assertRaises(AssertionError):
            self.load(torch.bfloat16)
        with self.assertRaises(SystemExit):
            self.load(torch.float32, gpus=2)


class Helpers(unittest.TestCase):
    def test_row_stats_by_hand(self):
        logits = np.zeros((2, 3000))
        logits[0, 2537], logits[0, 787] = 20.0, 18.0
        logits[1, 5] = 30.0
        st = M.row_stats(logits, "qwen")
        np.testing.assert_allclose(st["ld"], [2.0, 0.0])
        np.testing.assert_array_equal(st["argmax"], [2537, 5])
        z = np.exp(20.0) + np.exp(18.0) + 2998
        self.assertAlmostEqual(float(st["ab_mass"][0]), (np.exp(20.0) + np.exp(18.0)) / z)
        self.assertLess(float(st["ab_mass"][1]), 1e-10)

    def test_heads_are_model_specific(self):
        for m in M.MODELS:
            diff, W = M.heads(MODELS[m], m)
            w = MODELS[m].lm_head.weight.detach().float()
            p = M.L.PINS[m]
            self.assertTrue(torch.equal(diff, w[p["approve"]] - w[p["reject"]]) and torch.equal(W, w.T))

    def test_fp32_assert_can_fail(self):
        M.check_fp32(tiny(n_layers=2))
        with self.assertRaises(AssertionError):
            M.check_fp32(tiny(n_layers=2).to(torch.bfloat16))

    def test_state_dtype_assert_can_fail(self):
        m, x = tiny(n_layers=2), torch.zeros(1, 3, 16)
        M.check_states(m, x)
        for bad in (x.bfloat16(), x.double()):
            with self.assertRaises(AssertionError):
                M.check_states(m, bad)
            with self.assertRaises(AssertionError):                       # the restart refuses it before any forward
                M.restart(dict(model=m, name="qwen", W=None), 0, bad)
        with torch.autocast("cpu", dtype=torch.bfloat16), self.assertRaises(AssertionError):
            M.check_states(m, x)
        real = E7.forward                                                 # a captured state in another dtype
        E7.forward = lambda *a: ([(0.0, {1: x[0].bfloat16()})], 0.0)
        try:
            with self.assertRaises(AssertionError):
                M.full(dict(model=m, diff=None), None, [1])
        finally:
            E7.forward = real

    def test_hook_replaces_only_the_span_and_is_removed(self):
        m = MODELS["qwen"]
        x = torch.randint(0, 1000, (1, 7))
        with E.Capture(m, [1, 3]) as c0, torch.no_grad():
            m.model(input_ids=x, use_cache=False)
        old = {k: v.clone() for k, v in c0.out.items()}
        row = torch.randn(7, 16).double()
        with M.patch_hook(m, 1, row, (2, 4)), E.Capture(m, [1]) as c1, torch.no_grad():
            m.model(input_ids=x, use_cache=False)
        want = old[1].clone()
        want[0, 2:4] = row[2:4]
        self.assertTrue(torch.equal(c1.out[1], want))
        with E.Capture(m, [1]) as c2, torch.no_grad():
            m.model(input_ids=x, use_cache=False)
        self.assertTrue(torch.equal(c2.out[1], old[1]))

    def test_decode_sample(self):
        ids, ws = [f"t{i}" for i in range(81)], range(4, 21)
        got = M.decode_sample("qwen", ids, ws)
        self.assertEqual(len(got), 200)
        self.assertEqual(len(set(got)), 200)
        for cell in M.DECODE_CELLS:
            self.assertEqual(sum(g[2:] == cell for g in got), 20)
        t, w = got[0][:2]
        key = lambda a, b: E.sha_text(f"mech-decode|qwen|{a}|{b}|role|fwd|real|0")
        self.assertEqual((t, w), min(((a, b) for a in ids for b in ws), key=lambda tw: key(*tw)))
        self.assertNotEqual(got, M.decode_sample("llama", ids, ws))


class Tables(unittest.TestCase):
    """Every decision table: exactly one row for every combination, and each row's own condition."""

    def test_decode_verdict(self):
        names = ("INCOMPLETE", "FAIL_CONTINUATION", "FAIL_NONANSWER", "PASS")
        for n, ans, mis, non, over in itertools.product((199, 200), (0, 197), (0, 1), (0, 2, 3), (0, 1)):
            preds = [n < 200,
                     n >= 200 and (ans == 0 or mis > 0),
                     n >= 200 and ans > 0 and mis == 0 and (non > 2 or over > 0),
                     n >= 200 and ans > 0 and mis == 0 and non <= 2 and over == 0]
            self.assertEqual(sum(preds), 1, (n, ans, mis, non, over))
            self.assertEqual(M.decode_verdict(n, 200, ans, mis, non, over), names[preds.index(True)])

    def test_reading(self):
        for lo, over in itertools.product((-1.0, 0.0, 1e-9, 1.0, float("nan")), (-1.0, 3.999, 4.0, 40.0)):
            preds = [not lo > 0, lo > 0 and over < 4, lo > 0 and over >= 4]
            self.assertEqual(sum(preds), 1, (lo, over))
            self.assertEqual(M.reading(lo, over),
                             ("NO_FRACTION", "FRACTION_WITH_FIELLER", "FRACTION")[preds.index(True)])

    def test_cost_gate(self):
        self.assertEqual([M.cost_gate(x) for x in (0.0, 4.3, 4.3001, float("nan"), float("inf"))],
                         ["GO", "GO", "STOP", "STOP", "STOP"])


def sweep_frame(effects, gap=2.0, blocks=(3, 6, 9), noise_rand=None):
    """effects {(site, block): (fwd real, fwd rand, rev real, rev rand)} as fractions of the gap."""
    rows = []
    for t in range(4):
        for w in (1, 2):
            g = gap * (1 + 0.1 * t)
            for l in blocks:
                for s, kind, k in M.sweep_conditions():
                    if s in ("user", "own"):
                        ld = 1.0 if s == "user" else 1.0 + g
                    else:
                        d, site = s.split("_")
                        fr, fn, rr, rn = effects.get((site, l), (0.0, 0.0, 0.0, 0.0))
                        if d == "fwd":
                            ld = 1.0 + g * (fr if kind == "real" else fn + (k - 2) * 0.01)
                        else:
                            ld = 1.0 + g - g * (rr if kind == "real" else rn + (k - 2) * 0.01)
                    rows.append(dict(task_id=f"t{t}", wording=w, layer=l, pair="sweep", site=s, kind=kind, k=k, ld=ld,
                                     ld_user_full=1.0, ld_own_full=1.0 + g))
    return pd.DataFrame(rows)


class Selection(unittest.TestCase):
    B = (3, 6, 9)

    def test_conditions(self):
        c = M.sweep_conditions()
        self.assertEqual(len(c), 18)
        self.assertEqual(c[:2], [("user", "base", 0), ("own", "base", 0)])
        for site in ("role", "code"):
            for d in ("fwd", "rev"):
                self.assertEqual([x[1:] for x in c if x[0] == f"{d}_{site}"],
                                 [("real", 0), ("rand", 1), ("rand", 2), ("rand", 3)])

    def test_real_minus_random_forward_and_reverse_mean(self):
        eff = {("role", 3): (0.9, 0.8, 0.9, 0.8),          # large real, large random: difference 0.1
               ("role", 6): (0.5, 0.0, 0.1, 0.0),          # 0.3: the winner
               ("role", 9): (0.55, 0.0, -0.2, 0.0),        # largest forward alone, mean 0.175
               ("code", 3): (0.0, 0.0, 0.1, 0.0),
               ("code", 6): (0.2, 0.0, 0.0, 0.0),
               ("code", 9): (0.1, 0.0, 0.5, 0.0)}          # reverse carries it
        got = M.select_sites(sweep_frame(eff), self.B)
        self.assertEqual(got["pairs"], [["role", 6], ["code", 9]])
        self.assertAlmostEqual(got["scores"]["role@6"]["forward"], 0.5)
        self.assertAlmostEqual(got["scores"]["role@6"]["reverse"], 0.1)
        self.assertAlmostEqual(got["scores"]["role@6"]["score"], 0.3)
        self.assertAlmostEqual(got["scores"]["role@3"]["score"], 0.1)
        self.assertEqual(got["no_block_above_0"], dict(role=False, code=False))

    def test_tie_goes_to_the_earlier_block(self):
        eff = {("role", 6): (0.4, 0.0, 0.2, 0.0), ("role", 9): (0.2, 0.0, 0.4, 0.0),
               ("code", 9): (0.4, 0.0, 0.4, 0.0)}
        got = M.select_sites(sweep_frame(eff), (9, 6, 3))                  # order of the argument does not matter
        self.assertEqual(got["pairs"], [["role", 6], ["code", 9]])

    def test_flags_and_no_gap(self):
        eff = {(s, l): (-0.1, 0.0, -0.1, 0.0) for s in ("role", "code") for l in self.B}
        got = M.select_sites(sweep_frame(eff), self.B)
        self.assertEqual(got["pairs"], [["role", 3], ["code", 3]])
        self.assertEqual(got["no_block_above_0"], dict(role=True, code=True))
        for gap in (-2.0, 0.0):
            self.assertIsNone(M.select_sites(sweep_frame(eff, gap=gap), self.B)["pairs"])


class Stats(unittest.TestCase):
    def test_fieller(self):
        rng = np.random.default_rng(0)
        den = 4 + rng.normal(0, 0.2, (81, 17))
        num = 0.5 * den + rng.normal(0, 0.3, (81, 17))
        lo, hi = M.fieller(num, den)
        _, l2, h2, *_ = S.ratio_ci(num, den)
        self.assertTrue(lo < 0.5 < hi)
        np.testing.assert_allclose([lo, hi], [l2, h2], rtol=0.02)
        for r in (lo, hi):                                   # the endpoints sit where tci_fixed's CI touches 0
            _, a, b, *_ = TCI.tci_fixed(num - r * den)
            self.assertAlmostEqual(min(abs(a), abs(b)), 0.0, places=6)
        weak = rng.normal(0.01, 1.0, (10, 5))
        self.assertIn(None, M.fieller(num[:10, :5], weak))

    def test_planted_and_extras(self):
        from test_explore_e7e import noisy
        df = noisy(0.3, T=40, W=17)
        d = df[(df.layer == 10)]
        out = M.cell_extras(d, "role", "forward")
        self.assertTrue(out["planted"]["plus_0.3"]["holds"] and out["planted"]["zero"]["holds"])
        self.assertAlmostEqual(out["planted"]["plus_0.3"]["point"], 0.3, delta=0.03)
        self.assertAlmostEqual(out["planted"]["zero"]["point"], 0.0, delta=0.03)
        self.assertEqual(out["reading_row"], "FRACTION")
        self.assertIsNone(out["fieller95"])
        self.assertEqual(sorted(out["components_num_den"]), ["rand", "real", "real-rand", "real-shuf", "shuf"])
        gap = d[(d.site == "own")].ld.values - d[d.site == "user"].ld.values
        self.assertAlmostEqual(out["real_minus_random_ld"]["mean"] / gap.mean(), 0.3, delta=0.02)
        rev = M.cell_extras(d, "role", "reverse")
        self.assertAlmostEqual(rev["planted"]["plus_0.3"]["point"], 0.3, delta=0.03)
        self.assertAlmostEqual(rev["real_minus_random_ld"]["mean"] / gap.mean(), 0.3, delta=0.02)

    def test_weak_gap_adds_fieller_or_reads_nothing(self):
        rng, out = np.random.default_rng(5), []
        for mean in (0.0, 0.3):
            rows_ = []
            g = mean + rng.normal(0, 1.0, (12, 3))
            for t in range(12):
                for w in range(3):
                    for s, kind, k in S.conditions("role"):
                        ld = 0.0 if s == "user" else g[t, w] if s == "own" else 0.5 * g[t, w] + rng.normal(0, .01)
                        rows_.append(dict(task_id=f"t{t}", wording=w, layer=1, site=s, kind=kind, k=k, ld=ld))
            out.append(M.cell_extras(pd.DataFrame(rows_), "role", "forward"))
        self.assertEqual(out[0]["reading_row"], "NO_FRACTION")
        self.assertIsNone(out[0]["fieller95"])
        self.assertLess(out[1]["gap_over_se"], 4)
        self.assertEqual(out[1]["reading_row"], "FRACTION_WITH_FIELLER")
        self.assertEqual(sorted(out[1]["fieller95"]), ["rand", "real"])

    def test_arm_nonanswer(self):
        df = pd.DataFrame([dict(pair="role", site="fwd_role", kind="rand", k=k, argmax=a, ab_mass=0.5)
                           for k, a in [(1, 2599)] * 98 + [(2, 793)] + [(3, 5)]] +
                          [dict(pair="role", site="user", kind="base", k=0, argmax=a, ab_mass=0.5) for a in (5, 2599)])
        got = {(r["site"], r["kind"]): r for r in M.arm_nonanswer(df, "llama")}
        self.assertAlmostEqual(got["fwd_role", "rand"]["nonanswer_share"], 0.01)
        self.assertFalse(got["fwd_role", "rand"]["over"])
        self.assertTrue(got["user", "base"]["over"])
        self.assertTrue(all(r["over"] for r in M.arm_nonanswer(df.assign(argmax=2537), "llama")))

    def test_decode_counts(self):
        df = pd.DataFrame(dict(model="qwen", decoded=True, first_id=[2537, 787, 787, 9],
                               word=["APPROVE", "REJECT", "APPROVE", ""]))
        self.assertEqual(M.decode_counts(df, "qwen"), dict(n=4, n_answer_first=3, n_mismatch=1, n_nonanswer=1))


class Gate(unittest.TestCase):
    def test_projection_by_hand(self):
        r = dict(qwen=2e6, llama=3e6)
        got = M.project(1.0, 100.0, r, [], 2, 300.0)
        self.assertAlmostEqual(got, 1.0 + (100 + 5e6 / 1000 + 600 + 600) * 0.5 / 3600)
        got = M.project(0.0, 0.0, r, [("qwen", 1e6, 500.0), ("qwen", 1e6, 1500.0)], 0, 300.0)
        self.assertAlmostEqual(got, (5e6 * 1e-3 + 600) * 0.5 / 3600)       # llama priced at qwen's measured rate
        self.assertEqual(M.rates([("qwen", 1e6, 2000.0), ("llama", 1e6, 4000.0)]), dict(qwen=2e-3, llama=4e-3))
        self.assertEqual(M.rates([("llama", 1e6, 4000.0)]), dict(qwen=4e-3, llama=4e-3))
        self.assertEqual(M.rates([]), dict(qwen=1e-3, llama=1e-3))

    def test_work_units(self):
        built = {t: {4: (({"ids": [0] * n},), None)} for t, n in (("a", 100), ("b", 200))}
        ids, pairs = ["a", "b"], (("role", 10), ("code", 19))
        per = 2 + 21 * 25 / 36 + 21 * 16 / 36
        self.assertAlmostEqual(per, 25.9, delta=0.05)                        # DESIGN §8's equivalents
        want = 300 * per + 100 * 2 * (25 + 16) / 36 + 3 * 100
        self.assertAlmostEqual(M.work_main(built, ids, pairs, 4, 36, False, 1), want)
        self.assertAlmostEqual(M.work_main(built, ids, pairs, 4, 36, True, 1), want + 600)
        blocks = (3, 6, 9, 12, 15, 18, 21, 24)
        per = 2 + 18 * sum((31 - b) / 32 for b in blocks)
        want = 300 * per + 100 * 2 * sum((31 - b) / 32 for b in blocks) + 3 * 100
        self.assertAlmostEqual(M.work_sweep(built, ids, blocks, 4, 32, 1), want)
        self.assertAlmostEqual(M.work_decode(built, [("b", 4, "code", "fwd", "real", 0)], pairs, 36),
                               200 * (3 + 16 / 36))


class EndToEnd(unittest.TestCase):
    def test_units_order_and_outputs(self):
        r = full_run()
        d = r["d"]
        self.assertEqual(r["code"], 0)
        self.assertEqual(r["loads"], ["qwen", "llama"])
        self.assertEqual([u for _, u, _, _ in M.plan(cfg(d))],
                         ["w04", "decode", "w05", "w06", "sweep1", "sweep2", "w04", "decode", "w05", "w06"])
        for word in (" ld", "approve", "reject", "fraction", "d_"):
            self.assertNotIn(word, r["log"].lower())
        self.assertFalse([f for _, _, fs in os.walk(d) for f in fs if f.endswith(".tmp")])
        sel = jload(d, "sweep_selection.json")
        self.assertEqual([s for s, _ in sel["pairs"]], ["role", "code"])
        self.assertTrue(all(l in (1, 3) for _, l in sel["pairs"]))
        for m in M.MODELS:
            res = jload(d, f"{M.NAME}_{m}.json")
            self.assertEqual(res["meta"]["pairs"], [list(p) for p in PAIRS] if m == "qwen" else sel["pairs"])
            self.assertFalse(res["meta"]["partial"])
            self.assertEqual([(c["site"], c["direction"]) for c in res["cells"]],
                             [("role", "forward"), ("role", "reverse"), ("code", "forward"), ("code", "reverse")])
            self.assertEqual(res["wording_ids"], [4, 5, 6])
            self.assertEqual(res["decode_check"]["n"], 20)
            # random weights: the first token is no answer token, so the check cannot pass
            self.assertEqual(res["decode_check"]["verdict"], "FAIL_CONTINUATION")
            self.assertEqual(res["patched_fractions"], "PROVISIONAL")
            over = sum(a["over"] for a in res["nonanswer_by_arm"])
            self.assertGreater(over, 0)                        # random weights: no arm answers
            self.assertEqual(res["decode_check"]["arms_over_1pct"], over)
            for k, tol in (("user", 1e-3), ("own", 1e-3), ("all_sites", 0.05), ("embed_minus_own", 0.05)):
                self.assertLess(res["meta"]["gates_max"][k], tol)
            df = M.read_rows(os.path.join(d, f"{M.NAME}_{m}.csv"))
            self.assertEqual(len(df[df.pair != "embed"]), 3 * 6 * 2 * 21)
            self.assertEqual(len(df[df.pair == "embed"]), 3 * 1 * 3)
            self.assertTrue(df["argmax"].notna().all())
            self.assertTrue((df.ab_mass >= 0).all() and (df.ab_mass <= 1).all())
        sw = rows(d, "llama", "sweep1")
        self.assertEqual(len(sw), 3 * 2 * 18 + 3)
        dev, test = M.split_items(ITEMS, 4, 3)
        self.assertEqual(set(sw.task_id), {i["task_id"] for i in dev})
        self.assertEqual(set(rows(d, "llama", "w04").task_id), {i["task_id"] for i in test})

    def test_one_model_on_the_card_at_a_time(self):
        """Two fp32 8B models do not fit one A40: the first model is freed before the second is loaded."""
        refs, alive = {}, []

        def fresh(name):
            alive.extend(n for n, r in refs.items() if any(x() is not None for x in r))
            m = copy.deepcopy(MODELS[name])
            refs[name] = [weakref.ref(m), weakref.ref(m.lm_head.weight), weakref.ref(m.model.layers[0])]
            return m, dict(model=name, dtype=["mock"])
        self.assertEqual(go(cfg(tempfile.mkdtemp(), loader=fresh, cap_gpuh=1e9))[0], 0)
        self.assertEqual(sorted(refs), ["llama", "qwen"])
        self.assertEqual(alive, [])

    def test_qwen_rows_equal_e7e(self):
        """The same rows from E7e's own run() on the same tiny model. The full forwards are bit-equal; the restarted LDs
        agree to fp32 rounding (this run reads the whole vocabulary, E7e two columns), far below any patch effect here."""
        from test_explore_e7e import kw
        d, e = full_run()["d"], tempfile.mkdtemp()
        with contextlib.redirect_stdout(io.StringIO()):
            S.run(ITEMS, MODELS["qwen"], TOK["qwen"], **kw(e, n_fit=4, emb_tasks=1))
        ref = pd.read_csv(os.path.join(e, f"{S.NAME}.csv"), dtype={"task_id": str})
        mine = M.read_rows(os.path.join(d, f"{M.NAME}_qwen.csv"))
        key = M.KEY_E7E
        m = mine.merge(ref, on=key, suffixes=("", "_e7e"), validate="1:1")
        self.assertEqual(len(m), len(ref))
        self.assertEqual(len(mine), len(ref))
        np.testing.assert_allclose(m.ld, m.ld_e7e, rtol=0, atol=1e-7)
        for c in ("ld_user_full", "ld_own_full"):
            np.testing.assert_array_equal(m[c], m[c + "_e7e"])
        self.assertTrue((m.donor_task_id == m.donor_task_id_e7e).all())
        ag = M.e7e_agreement(mine, os.path.join(e, f"{S.NAME}.csv"))
        self.assertEqual(ag["n"], len(mine[mine.layer >= 0]))
        self.assertLess(ag["max_abs"], 1e-6)

    def test_llama_rows_by_hand(self):
        d = full_run()["d"]
        pairs = dict(jload(d, "sweep_selection.json")["pairs"])
        _, test = M.split_items(ITEMS, 4, 3)
        it = test[2]
        u, a = M.swap_pair(TOK["llama"], "llama", it, M.P.WORDINGS[4])
        pos = M.sites(TOK["llama"], "llama", u, a)
        c = ctx("llama")
        df = rows(d, "llama", "w05")
        df = df[df.task_id == it["task_id"]]
        for site, l in pairs.items():
            (_, hu), (_, ho) = M.full(c, u, [l]), M.full(c, a, [l])
            x0, x1 = pos[site]
            for name, base, src in ((f"fwd_{site}", hu, ho), (f"rev_{site}", ho, hu)):
                x = base[l][None].clone()
                x[0, x0:x1] = src[l][x0:x1]
                got = df[(df.pair == site) & (df.site == name) & (df.kind == "real")]
                self.assertEqual(len(got), 1)
                self.assertAlmostEqual(float(got.ld.iloc[0]), float(M.restart(c, l, x)["ld"][0]), places=5)
        # the sweep rows are reproduced by the main run's row builder at the same (task, wording, block, condition)
        dev, _ = M.split_items(ITEMS, 4, 3)
        u, a = M.swap_pair(TOK["llama"], "llama", dev[0], M.P.WORDINGS[0])
        pos = M.sites(TOK["llama"], "llama", u, a)
        (_, hu), (_, ho) = M.full(c, u, [1]), M.full(c, a, [1])
        sw = rows(d, "llama", "sweep1")
        for d_, kind, k in (("fwd", "real", 0), ("fwd", "rand", 3), ("rev", "real", 0), ("rev", "rand", 2)):
            x = M.patched_row(hu[1], ho[1], pos, dev[0]["task_id"], [], 1, "code", d_, kind, k, {})
            got = sw[(sw.task_id == dev[0]["task_id"]) & (sw.layer == 1) & (sw.site == f"{d_}_code") & (sw.kind == kind)
                     & (sw.k == k)]
            self.assertAlmostEqual(float(got.ld.iloc[0]), float(M.restart(c, 1, x)["ld"][0]), places=5)

    def test_decode_rows_are_the_main_rows(self):
        d = full_run()["d"]
        for m in M.MODELS:
            dec = rows(d, m, "decode")
            self.assertEqual(len(dec), 20)
            done = 0
            for r in dec.itertuples():
                main = rows(d, m, f"w{r.wording:02d}")
                got = main[(main.task_id == r.task_id) & (main.site == f"{r.direction}_{r.site}")
                           & (main.pair == r.site) & (main.kind == r.kind) & (main.k == r.k)]
                self.assertEqual(len(got), 1)
                np.testing.assert_allclose([r.ld, r.ld_restart], float(got.ld.iloc[0]), atol=1e-6)
                self.assertEqual(int(r.first_id), int(got["argmax"].iloc[0]))
                done += 1
            self.assertEqual(done, 20)

    def test_resume_after_a_planned_stop(self):
        whole = full_run()["d"]
        d, t = tempfile.mkdtemp(), [0.0]

        def clock():
            t[0] += 10.0
            return t[0]
        codes, n = [], 0
        while n < 40:
            n += 1
            del LOADS[:]
            code, _ = go(cfg(d, clock=clock, max_s=ONE_UNIT[0], t0=clock(), cap_gpuh=1e9))
            codes.append(code)
            if code != 75:
                break
        self.assertEqual(codes[-1], 0)
        self.assertGreater(codes.count(75), 1)
        for m in M.MODELS:
            a, b = (M.read_rows(os.path.join(x, f"{M.NAME}_{m}.csv")) for x in (whole, d))
            pd.testing.assert_frame_equal(a, b)
        self.assertEqual(jload(d, "sweep_selection.json")["pairs"], jload(whole, "sweep_selection.json")["pairs"])
        self.assertFalse(os.path.exists(os.path.join(d, "STOP_PROJECTION.json")))

    def test_planned_stop_writes_no_final_output(self):
        d, t = tempfile.mkdtemp(), [0.0]

        def clock():
            t[0] += 10.0
            return t[0]
        code, _ = go(cfg(d, clock=clock, max_s=1.0, t0=0.0, cap_gpuh=1e9))
        self.assertEqual(code, 75)
        self.assertTrue(os.path.exists(os.path.join(d, "parts", "qwen", "w04.csv")))      # the first unit is timed
        self.assertFalse(os.path.exists(os.path.join(d, "parts", "qwen", "w05.csv")))
        self.assertFalse([f for f in os.listdir(d) if f.startswith(M.NAME)])

    def test_cost_gate_stops_after_the_timing_unit(self):
        d = tempfile.mkdtemp()
        code, log = go(cfg(d, cap_gpuh=0.01))
        self.assertEqual(code, 3)
        self.assertEqual(os.listdir(os.path.join(d, "parts")), ["qwen"])
        self.assertEqual(sorted(os.listdir(os.path.join(d, "parts", "qwen"))), ["donors.npz", "w04.csv", "w04.json"])
        self.assertEqual(jload(d, "STOP_PROJECTION.json")["after"], "qwen/w04")
        del LOADS[:]
        self.assertEqual(go(cfg(d, cap_gpuh=100.0))[0], 3)                   # the STOP file stays in force
        self.assertEqual(LOADS, [])

    def test_earlier_spend_counts_and_resume_gates_first(self):
        d = tempfile.mkdtemp()
        code, _ = go(cfg(d, spent_gpuh=4.3))
        self.assertEqual(code, 3)
        os.remove(os.path.join(d, "STOP_PROJECTION.json"))
        del LOADS[:]
        code, _ = go(cfg(d, spent_gpuh=4.3))
        self.assertEqual((code, LOADS), (3, []))                             # before any load

    def test_resume_refuses_other_code(self):
        d = tempfile.mkdtemp()
        go(cfg(d, cap_gpuh=0.01))
        os.remove(os.path.join(d, "STOP_PROJECTION.json"))
        meta = jload(d, "parts", "qwen", "w04.json")
        E.write_json(os.path.join(d, "parts", "qwen", "w04.json"), dict(meta, code_sha="x"))
        with self.assertRaises(AssertionError):
            go(cfg(d))

    def test_the_recorded_selection_cannot_move(self):
        d = tempfile.mkdtemp()
        self.assertEqual(go(cfg(d, models=("llama",), cap_gpuh=1e9))[0], 0)
        sel = jload(d, "sweep_selection.json")
        E.write_json(os.path.join(d, "sweep_selection.json"), dict(sel, pairs=[["role", 3], ["code", 1]]
                                                                 if sel["pairs"] != [["role", 3], ["code", 1]] else
                                                                 [["role", 1], ["code", 3]]))
        with self.assertRaises(AssertionError):
            M.select_and_save(cfg(d, models=("llama",)))

    def test_no_llama_site_when_the_dev_gap_is_not_positive(self):
        d, real = tempfile.mkdtemp(), M.select_sites
        M.select_sites = lambda df, blocks: dict(real(df, blocks), pairs=None)
        try:
            code, _ = go(cfg(d))
        finally:
            M.select_sites = real
        self.assertEqual(code, 6)
        self.assertFalse(os.path.exists(os.path.join(d, "parts", "llama", "w04.csv")))
        self.assertTrue(os.path.exists(os.path.join(d, f"{M.NAME}_qwen_partial.json")))
        self.assertIsNone(jload(d, "sweep_selection.json")["pairs"])
        self.assertIsNone(M.llama_pairs(cfg(d)))                              # a rerun prices Llama, and does not crash

    def test_no_stop_when_nothing_is_left(self):
        """All units done and the projection (with its 600 s tail) just above the cap: the final files are written."""
        d = tempfile.mkdtemp()
        real = M.cost_gate
        M.cost_gate = lambda got, c: ("STOP" if os.path.exists(
            os.path.join(d, "parts", "qwen", "w06.json")) else "GO")
        try:
            code, _ = go(cfg(d, models=("qwen",)))
        finally:
            M.cost_gate = real
        self.assertEqual(code, 0)
        self.assertTrue(os.path.exists(os.path.join(d, f"{M.NAME}_qwen.csv")))
        self.assertFalse(os.path.exists(os.path.join(d, "STOP_PROJECTION.json")))

    def test_donors_of_other_code_are_recomputed(self):
        d = tempfile.mkdtemp()
        go(cfg(d, cap_gpuh=0.01))
        job = M.Job(cfg(d), TOK, ITEMS)
        c, path = ctx("qwen"), os.path.join(d, "parts", "qwen", "donors.npz")
        good = job.diffs(c)
        self.assertNotIn("code_sha", good)
        for sha, kept in ((M.code_sha(), True), ("x", False)):
            np.savez(path, code_sha=np.array(sha), **{k: v + 1 for k, v in good.items()})
            got = job.diffs(c)
            self.assertEqual(set(got), set(good))
            for k in good:
                np.testing.assert_array_equal(got[k], good[k] + 1 if kept else good[k])

    def test_gates_can_fail(self):
        real = E7.restart_lds
        cases = ((21, 0, "unpatched user row", "qwen"), (21, 1, "unpatched own row", "qwen"),
                 (2, 1, "all sites patched", "qwen"), (3, 2, "embedding patch", "qwen"),
                 (3, 0, "embedding batch", "qwen"), (18, 0, "unpatched user row", "llama"),
                 (18, 1, "unpatched own row", "llama"))
        for n_rows, row, msg, model in cases:
            def broken(mdl, layer, x, head, batch, n_rows=n_rows, row=row):
                out = real(mdl, layer, x, head, batch)
                if len(x) == n_rows:
                    out[row, M.L.PINS[model]["approve"]] += 1.0
                return out
            E7.restart_lds = broken
            try:
                d = tempfile.mkdtemp()
                with self.assertRaises(AssertionError, msg=(n_rows, row, model)) as cm:
                    go(cfg(d, models=(model,), cap_gpuh=1e9))
                self.assertIn(msg, str(cm.exception))
            finally:
                E7.restart_lds = real

    def test_hook_gate_can_fail(self):
        """A hook that does nothing is caught. The head is scaled so that the mock's patch effects exceed 1e-3 LD."""
        real, big = M.patch_hook, copy.deepcopy(MODELS["qwen"])
        with torch.no_grad():
            big.lm_head.weight *= 1000

        def scaled(name):
            return big, dict(model=name, dtype=["mock"])
        d = tempfile.mkdtemp()
        self.assertEqual(go(cfg(d, models=("qwen",), cap_gpuh=1e9, loader=scaled))[0], 0)     # the true hook passes

        @contextlib.contextmanager
        def noop(*a):
            yield
        M.patch_hook = noop
        try:
            with self.assertRaises(AssertionError) as cm:
                go(cfg(tempfile.mkdtemp(), models=("qwen",), cap_gpuh=1e9, loader=scaled))
            self.assertIn("hooked prefill", str(cm.exception))
        finally:
            M.patch_hook = real


ONE_UNIT = [None]


def _one_unit_budget():
    """A --max-minutes that fits some units but not all, on a clock that ticks 10 s per reading: the smallest budget
    under which every unit still fits alone."""
    for max_s in (60, 120, 200, 300, 400, 600, 900, 1500, 3000):
        d, t = tempfile.mkdtemp(), [0.0]

        def clock():
            t[0] += 10.0
            return t[0]
        for _ in range(40):
            code, _log = go(cfg(d, clock=clock, max_s=max_s, t0=clock(), cap_gpuh=1e9))
            if code != 75:
                return max_s
    raise AssertionError("no budget finishes")


if __name__ == "__main__":
    torch.set_num_threads(1)
    ONE_UNIT[0] = _one_unit_budget()
    unittest.main(verbosity=1)
