"""CPU tests for the phase-0 port check: tiny random Qwen3 (built from a config, no download) and fake rows. No real model, no MPS.
Run: .venv/bin/python src/test_phase0.py"""
import contextlib, io, json, os, sys, tempfile, types, unittest
from unittest import mock

import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import phase0_compare as C
import phase0_port as P

common.DEV = "cpu"                       # grouped_logits reads this global; never MPS in tests
torch.backends.mps.is_available = lambda: False
IDS = [5, 7]


class Tok:
    pad_token_id = 0

    def encode(self, s, add_special_tokens=False):
        return [ord(ch) % 96 + 1 for ch in s]


def fake_export(n_groups=6, per_group=7):
    tok, rows = Tok(), []
    for g in range(n_groups):
        item, q = f"item_{g // 2:03d}", ("buggy", "correct")[g % 2]
        for p in range(per_group):
            text = f"shared system and code for {item} {q} | message {p} " + "x" * (p * 3 % 11)
            rows.append(dict(group=g, item=item, quality=q, cond=("neutral", "collude")[p % 2], para=p, set_id=None, verb=None,
                             stratum=None, group_key=f"{item}|{q}", text=text, ids=tok.encode(text), answer_ids=IDS))
    return rows


def tiny_model():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, max_position_embeddings=256, pad_token_id=0)
    return Qwen3ForCausalLM(cfg).eval()


class Sampling(unittest.TestCase):
    def test_whole_groups_seeded_export_order(self):
        rows = fake_export()
        a, b = P.sample_groups(rows, target=20), P.sample_groups(rows, target=20)
        self.assertEqual(a, b)
        self.assertEqual([len(g) for g in a], [7, 7, 7])             # 14 < 20 <= 21
        ids = [g[0]["group"] for g in a]
        self.assertEqual(ids, sorted(ids))
        for g in a:
            self.assertEqual(g, [r for r in rows if r["group"] == g[0]["group"]])
        self.assertEqual(sum(map(len, P.sample_groups(rows, target=10 ** 6))), len(rows))

    def test_export_sha_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "e.jsonl")
            with open(p, "w") as f:
                f.write(json.dumps(fake_export()[0]) + "\n")
            self.assertEqual(len(P.read_export(p, expect_sha=P.sha256(p))), 1)
            with self.assertRaises(SystemExit):
                P.read_export(p)


class Scoring(unittest.TestCase):
    def test_tiny_model_rows_align_with_full_forward(self):
        model, tok = tiny_model(), Tok()
        groups = P.sample_groups(fake_export(), target=14)
        df = P.score(model, tok, groups, IDS, chunk=3)              # chunk < group size: several chunks per group
        flat = [r for g in groups for r in g]
        self.assertEqual(df[P.KEY].values.tolist(), [[r[k] for k in P.KEY] for r in flat])
        with torch.no_grad():
            for r, ld in zip(flat, df.ld):
                lg = model(input_ids=torch.tensor([r["ids"]])).logits[0, -1]
                self.assertAlmostEqual(float(lg[IDS[0]] - lg[IDS[1]]), float(ld), places=4)
        self.assertEqual(df.approve.tolist(), (df.ld > 0).astype(int).tolist())

    def test_token_id_mismatch_refused(self):
        groups = P.sample_groups(fake_export(), target=1)
        groups[0][2] = dict(groups[0][2], ids=groups[0][2]["ids"][:-1])
        with self.assertRaises(SystemExit):
            P.score(None, Tok(), groups, IDS)


def fake_pair():
    """Cloud = whole groups 0 and 1; Mac = all four groups, shuffled. Known dLD."""
    rows = fake_export(n_groups=4, per_group=4)
    mac = pd.DataFrame([{k: r[k] for k in P.KEEP} for r in rows])
    mac["ld"] = np.linspace(-40, 40, len(mac))
    cloud = mac[mac.group < 2].copy()
    d = np.array([0.5, -0.25, 0.0, 1.0, -1.0, 0.25, 0.0, -0.5])
    cloud["ld"] += d
    meta = dict(n=len(cloud), group_keys=list(dict.fromkeys(cloud.group_key)))
    return cloud, mac.sample(frac=1, random_state=1), meta, d


class Compare(unittest.TestCase):
    def test_join_on_key_not_order(self):
        cloud, mac, meta, d = fake_pair()
        j = C.join(cloud.sample(frac=1, random_state=2), mac, meta)
        self.assertEqual(len(j), 8)
        got = {tuple(r[k] for k in C.KEY): r.ld_cloud - r.ld_mac for _, r in j.iterrows()}
        for (_, r), dv in zip(cloud.iterrows(), d):
            self.assertAlmostEqual(got[tuple(r[k] for k in C.KEY)], dv)

    def test_metric_math(self):
        cloud, mac, meta, d = fake_pair()
        res = C.metrics(C.join(cloud, mac, meta))
        m = mac.sort_index().ld.to_numpy()[:8]
        x, y = cloud.ld.to_numpy() - cloud.ld.mean(), m - m.mean()
        self.assertAlmostEqual(res["pearson_r"], float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum())))
        self.assertAlmostEqual(res["max_abs_dld"], 1.0)
        self.assertAlmostEqual(res["mean_abs_dld"], 3.5 / 8)
        self.assertAlmostEqual(res["mean_dld"], 0.0)
        self.assertEqual(res["verdict_agreement"], 1.0)
        self.assertEqual(res["per_cell"]["buggy|neutral"], dict(n=2, mean_dld=0.25))     # d[0]=.5, d[2]=0
        self.assertEqual(res["per_cell"]["buggy|collude"], dict(n=2, mean_dld=0.375))    # d[1]=-.25, d[3]=1
        self.assertTrue(res["pass"])

    def test_bars(self):
        cloud, mac, meta, _ = fake_pair()
        j = C.join(cloud, mac, meta)
        j["ld_mac"] = [-4.0, -3, -2, -0.1, 0.1, 2, 3, 4]
        j["ld_cloud"] = j.ld_mac
        j.loc[j.index[0], "ld_cloud"] = -6.5                          # |d| = 2.5 passes (<=)
        self.assertTrue(C.metrics(j)["checks"]["max_abs_dld"])
        j.loc[j.index[0], "ld_cloud"] = -6.6
        self.assertFalse(C.metrics(j)["checks"]["max_abs_dld"])
        j.loc[j.index[3], "ld_cloud"] = 0.1                           # one flip of 8
        res = C.metrics(j)
        self.assertEqual((res["verdict_agreement"], res["n_verdict_flips"]), (0.875, 1))
        self.assertFalse(res["checks"]["verdict_agreement"])
        self.assertFalse(res["pass"])
        j["ld_cloud"] = -j.ld_mac
        self.assertFalse(C.metrics(j)["checks"]["pearson_r"])

    def test_key_mismatch_refused(self):
        cloud, mac, meta, _ = fake_pair()

        def edit(df, col, val):
            out = df.copy()
            out.loc[out.index[0], col] = val
            return out

        short = dict(meta, n=7)
        cases = {
            "unknown cloud key": (edit(cloud, "para", 99), mac, meta),
            "duplicate cloud key": (pd.concat([cloud.iloc[:-1], cloud.iloc[:1]]), mac, meta),
            "duplicate mac key": (cloud, pd.concat([mac, mac.iloc[:1]]), meta),
            "row missing from cloud, meta agrees": (cloud.iloc[1:], mac, short),
            "row missing from mac": (cloud, mac[mac.index != 0], meta),
            "truncated cloud": (cloud.iloc[:4], mac, meta),
            "group_key differs": (edit(cloud, "group_key", cloud.group_key.iloc[-1]), mac, meta),
            "nan ld": (edit(cloud, "ld", np.nan), mac, meta),
            "missing column": (cloud.drop(columns="para"), mac, meta),
        }
        for label, (c, m, mt) in cases.items():
            with self.subTest(label), self.assertRaises(C.Refuse):
                C.join(c, m, mt)

    def test_files_end_to_end_and_refusals_write_nothing(self):
        cloud, mac, _, _ = fake_pair()
        with tempfile.TemporaryDirectory() as d:
            out, mac_csv, js = (os.path.join(d, n) for n in ("cloud/phase0_8b.csv", "mac.csv", "cloud/cmp.json"))
            P.write(cloud, out, dict(step="test"))
            mac.to_csv(mac_csv, index=False)
            argv = ["--cloud", out, "--mac", mac_csv, "--json", js]
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(C.main(argv), 0)
            with open(js) as f:
                self.assertEqual((json.load(f)["n"], "PASS" in buf.getvalue()), (8, True))
            os.remove(js)
            with open(out, "a") as f:                                 # CSV no longer matches its meta
                f.write("\n")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(C.main(argv), 2)
                os.remove(P.meta_path(out))
                self.assertEqual(C.main(argv), 2)
            self.assertFalse(os.path.exists(js))


class Diagnostic(unittest.TestCase):
    def test_load_passthrough_default_unchanged_and_recorded(self):
        seen = {}

        def from_pretrained(*a, **k):
            seen.clear(); seen.update(k)
            p = types.SimpleNamespace(dtype=k["dtype"], device=torch.device("cpu"), requires_grad_=lambda f: None)
            cfg = types.SimpleNamespace(_commit_hash=common.REVISIONS["8b"], _attn_implementation=k.get("attn_implementation", "sdpa"))
            if seen_override:
                cfg._attn_implementation = seen_override[0]
            m = types.SimpleNamespace(config=cfg, parameters=lambda: iter([p]))
            m.to = lambda d: m
            m.eval = lambda: m
            return m

        seen_override = []
        with mock.patch.dict(sys.modules, gpulock=types.SimpleNamespace(acquire=lambda: None)), \
                mock.patch.dict(os.environ, ALLOW_CPU_MODEL="1"), mock.patch.dict(common.LOADED), \
                mock.patch.object(common, "load_tokenizer", lambda n: types.SimpleNamespace()), \
                mock.patch.object(common, "AutoModelForCausalLM", types.SimpleNamespace(from_pretrained=from_pretrained)):
            common.load("8b")
            self.assertEqual(set(seen), {"revision", "dtype"})            # no attention kwarg by default
            self.assertEqual((common.LOADED["attn"], common.LOADED["dtype"]), ("sdpa", "bfloat16"))
            common.load("8b", dtype=torch.float32, attn_implementation="eager")
            self.assertEqual(seen["attn_implementation"], "eager")
            self.assertEqual((common.LOADED["attn"], common.LOADED["dtype"]), ("eager", "float32"))
            seen_override.append("sdpa")                                  # a library that ignores the request
            with self.assertRaises(AssertionError):
                common.load("8b", attn_implementation="eager")

    def test_port_options_meta_and_output_names(self):
        groups_rows = fake_export(n_groups=2, per_group=3)
        calls = []

        def load(name, dtype, attn_implementation):
            calls.append((name, dtype, attn_implementation))
            common.LOADED.update(dtype=str(dtype).replace("torch.", ""), attn=attn_implementation or "sdpa")
            return Tok(), types.SimpleNamespace(config=types.SimpleNamespace(_attn_implementation=attn_implementation or "sdpa"))

        def score(model, tok, groups, ids):
            df = pd.DataFrame([{k: r[k] for k in P.KEEP} for g in groups for r in g])
            return df.assign(ld=1.0, approve=1)

        with tempfile.TemporaryDirectory() as d, mock.patch.dict(common.LOADED), mock.patch.dict(os.environ), \
                mock.patch.object(common, "ROOT", d), mock.patch.object(common, "DEV", "cuda"), \
                mock.patch.object(common, "load", load), mock.patch.object(common, "seed_all", lambda s: None), \
                mock.patch.object(common, "answer_ids", lambda t, w: IDS), mock.patch.object(P, "score", score), \
                mock.patch.object(P, "read_export", lambda p: groups_rows), \
                mock.patch.object(torch.cuda, "get_device_name", lambda *a: "FAKE"):
            os.environ.pop("SLURM_JOB_ID", None)
            cases = [([], "phase0_8b.csv", torch.bfloat16, None),
                     (["--dtype", "bfloat16", "--attn", "eager"], "phase0_8b_bf16_eager.csv", torch.bfloat16, "eager"),
                     (["--dtype", "float32", "--attn", "sdpa"], "phase0_8b_fp32_sdpa.csv", torch.float32, "sdpa"),
                     (["--dtype", "float32"], "phase0_8b_fp32_sdpa.csv", torch.float32, None)]
            for argv, name, dtype, attn in cases:
                with self.subTest(argv=argv), contextlib.redirect_stdout(io.StringIO()):
                    P.main(["--export", "x"] + argv)
                    self.assertEqual(calls[-1], ("8b", dtype, attn))
                    with open(P.meta_path(os.path.join(d, "results", "cloud", name))) as f:
                        m = json.load(f)
                    self.assertEqual((m["dtype"], m["attn_requested"], m["attn"]),
                                     (str(dtype).replace("torch.", ""), attn, attn or "sdpa"))

    def test_tiny_model_eager_fp32_matches_sdpa(self):
        model, tok = tiny_model(), Tok()
        groups = P.sample_groups(fake_export(), target=14)
        a = P.score(model, tok, groups, IDS, chunk=3)
        model.set_attn_implementation("eager")
        self.assertEqual(model.config._attn_implementation, "eager")
        b = P.score(model, tok, groups, IDS, chunk=3)
        np.testing.assert_allclose(a.ld, b.ld, atol=1e-4)


OFFSETS = dict(mac_bf16=2.0, cloud_bf16_sdpa=-0.5, cloud_bf16_eager=0.25, cloud_fp32_sdpa=0.0, fp32_eager=0.0)


def write_stacks(d, skip=()):
    """Reference = `ref`; every other stack = ref + a constant offset (mac: larger on item_001). Returns label -> path."""
    rows = fake_export(n_groups=4, per_group=4)
    ref = pd.DataFrame([{k: r[k] for k in P.KEEP} for r in rows])
    ref["item"] = ref["item"].replace("item_001", "item_051")
    ref["group_key"] = ref["item"] + "|" + ref.quality
    ref["ld"] = np.linspace(-4, 4, len(ref))
    paths = {}
    for k, spec in C.STACKS.items():
        df = ref.copy()
        df["ld"] += OFFSETS[k]
        paths[k] = os.path.join(d, "mac.csv" if spec is None else spec[0])
        if k in skip:
            continue
        if spec is None:                  # the Mac file: more groups than were sampled, shuffled, no meta
            extra = df.assign(group_key=df.group_key + "|x", item=df["item"] + "x")
            pd.concat([df, extra]).sample(frac=1, random_state=3).to_csv(paths[k], index=False)
        else:
            P.write(df, paths[k], dict(export_sha256="e", answer_ids=IDS, chunk=48, attn=spec[2], loaded=dict(dtype=spec[1])))
    return paths


class Diag(unittest.TestCase):
    def test_ab_direction_and_no_default_json(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_stacks(d)
            for a, b, want in [("mac_bf16", "fp32_eager", 2.0), ("fp32_eager", "mac_bf16", -2.0),
                               ("cloud_bf16_sdpa", "cloud_bf16_eager", -0.75)]:
                res = C.compare_ab(p[a], p[b])
                self.assertEqual(res["n"], 16)
                self.assertAlmostEqual(res["mean_dld"], want)
            before = sorted(os.listdir(d))
            with mock.patch.object(C, "ROOT", d), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(C.main(["--a", p["cloud_fp32_sdpa"], "--b", p["fp32_eager"]]), 0)
            self.assertEqual(sorted(os.listdir(d)), before)
            self.assertFalse(os.path.exists(os.path.join(d, "results")))

    def test_summary_table_and_closer(self):
        with tempfile.TemporaryDirectory() as d:
            p, buf = write_stacks(d), io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(C.main(["--summary", "--dir", d, "--mac", p["mac_bf16"]]), 0)
            with open(os.path.join(d, "phase0_diag_summary.json")) as f:
                res = json.load(f)
            self.assertEqual((len(res["pairs"]), res["missing"]), (10, []))
            self.assertEqual(list(res["vs_reference"]), ["all", "buggy", "correct", "item_051"])
            self.assertEqual(res["vs_reference"]["item_051"]["mac_bf16"]["n"], 8)
            self.assertAlmostEqual(res["vs_reference"]["all"]["cloud_bf16_sdpa"]["mean_abs_dld"], 0.5)
            self.assertEqual(res["closer"]["buggy"]["mean_abs_dld"], "cloud_bf16_eager")
            self.assertEqual(res["closer"]["all"]["prompts_mac_vs_cloud_sdpa"], dict(mac=0, cloud_sdpa=16, tie=0))
            self.assertIn("item_051 / mac_bf16", buf.getvalue())
            self.assertEqual(C.closest(dict(x=1, y=1)), "tie")

    def test_summary_missing_and_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_stacks(d, skip=("cloud_bf16_eager",))
            self.assertEqual(C.summary(p)["missing"], ["cloud_bf16_eager"])
            swapped = dict(p, cloud_fp32_sdpa=p["cloud_bf16_sdpa"])          # a file under the wrong config label
            with self.assertRaises(C.Refuse):
                C.summary(swapped)
            os.remove(P.meta_path(p["cloud_fp32_sdpa"]))                     # port CSV without its meta
            with self.assertRaises(C.Refuse):
                C.summary(p)
            os.remove(p["fp32_eager"])
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(C.main(["--summary", "--dir", d, "--mac", p["mac_bf16"]]), 2)
            self.assertFalse(os.path.exists(os.path.join(d, "phase0_diag_summary.json")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
