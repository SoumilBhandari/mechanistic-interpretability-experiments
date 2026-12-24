"""The stage-A read tools on synthetic output sets. CPU only; pinned tokenizers, no model weights.
  OMP_NUM_THREADS=2 nice -n 15 .venv/bin/python -B tests/test_mech_stageA_reads.py
G4_SYNTH_CACHE=<dir> keeps the generated synthetic sets between runs (for mutation runs on the READ scripts only).
"""
import contextlib, io, json, os, shutil, sys, tempfile, unittest

os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ("src", "scripts", "tests"):
    sys.path.insert(0, os.path.join(ROOT, p))
import numpy as np
import pandas as pd
import explore_items
import mech_stageA as M
import mech_stageA_g4 as G4
import mech_stageA_sim as SM
import mech_stageA_synth as SY

TMP = tempfile.mkdtemp()
SETS = {}
SHARED = {}
ONLY_SYNTHETIC = ["qwen: fp32 on one A40, sdpa", "llama: fp32 on one A40, sdpa"]     # the fake model's info


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def synth(variant):
    if variant not in SETS:
        if not SHARED:
            SHARED.update(toks={m: M.L.load_tokenizer(m) for m in M.MODELS}, items=explore_items.load_items("HEP"))
        d, cache = os.path.join(TMP, variant), os.environ.get("G4_SYNTH_CACHE")
        keep = os.path.join(cache, variant) if cache else None
        if keep and os.path.exists(keep + ".code"):
            shutil.copytree(keep, d)
            with open(keep + ".code") as f:
                code = int(f.read())
        else:
            code, _ = SY.make(d, variant, **SHARED)
            if keep:
                shutil.copytree(d, keep)
                with open(keep + ".code", "w") as f:
                    f.write(str(code))
        SETS[variant] = (d, code)
    return SETS[variant]


def simmed(variant):
    d, _ = synth(variant)
    if not os.path.exists(os.path.join(d, "mech_stageA_ratio_ci_sim_qwen.json")):
        quiet(SM.main, ["--dir", d, "--nsim", "200"])
    return d


def fails(d):
    return quiet(G4.run, d).fails


def res(d, m, partial=False):
    with open(os.path.join(d, f"{M.NAME}_{m}{'_partial' if partial else ''}.json")) as f:
        return json.load(f)


class Outputs(unittest.TestCase):
    def test_finished_set(self):
        d, code = synth("ok")
        self.assertEqual(code, 0)
        for m in M.MODELS:
            r = res(d, m)
            self.assertEqual(r["n_wordings"], 17)
            self.assertEqual(r["decode_check"]["verdict"], "PASS")
            self.assertEqual(r["e4d_gap"]["n"], 81 * 17)
        self.assertEqual(res(d, "qwen")["e7e_agreement"]["n"], 81 * 17 * 42)
        self.assertEqual(res(d, "llama")["meta"]["pairs"], [["role", 12], ["code", 18]])     # the planted winners

    def test_planted_fractions_are_recovered(self):
        d, _ = synth("ok")
        for m in M.MODELS:
            for c in res(d, m)["cells"]:
                pre = "fwd" if c["direction"] == "forward" else "rev"
                for kind, want in SY.PLANT[c["site"], pre].items():
                    self.assertAlmostEqual(c["arms"][kind]["fraction"], want, delta=0.01, msg=(m, c["site"], pre, kind))
        self.assertEqual({c["reading_row"] for c in res(d, "qwen")["cells"]}, {"FRACTION"})
        self.assertEqual({c["reading_row"] for c in res(d, "llama")["cells"]}, {"FRACTION_WITH_FIELLER"})

    def test_llama_exit6(self):
        d, code = synth("llama_exit6")
        self.assertEqual(code, 6)
        self.assertEqual(res(d, "qwen", True)["n_wordings"], 17)
        self.assertFalse(os.path.exists(os.path.join(d, f"{M.NAME}_qwen.csv")))
        self.assertEqual(G4.state_of(d), "llama_exit6")

    def test_decode_fail(self):
        d, _ = synth("decode_fail")
        self.assertEqual(res(d, "qwen")["decode_check"]["verdict"], "FAIL_CONTINUATION")
        self.assertEqual(res(d, "llama")["decode_check"]["verdict"], "FAIL_NONANSWER")
        self.assertEqual([res(d, m)["patched_fractions"] for m in M.MODELS], ["PROVISIONAL"] * 2)

    def test_stop_projection(self):
        d, code = synth("stop_projection")
        self.assertEqual((code, G4.state_of(d)), (3, "stop_projection"))
        self.assertEqual(fails(d), [])

    def test_synthetic_columns_are_the_real_writers(self):
        """The fake rows against a run of the real unit code on a tiny random model (test_mech_stageA.full_run)."""
        import test_mech_stageA as T
        real, fake = quiet(T.full_run)["d"], synth("ok")[0]
        for m in M.MODELS:
            units = ["w04", "decode"] + (["sweep1"] if m == "llama" else [])
            for u in units:
                a, b = (M.read_rows(os.path.join(x, "parts", m, f"{u}.csv")) for x in (real, fake))
                self.assertEqual(list(a.columns), list(b.columns), (m, u))
                self.assertEqual({c: a[c].dtype.kind for c in a}, {c: b[c].dtype.kind for c in b}, (m, u))
                if u != "decode":
                    arms = lambda x: sorted(x.groupby(["pair", "site", "kind", "k"]).size().index.tolist())
                    self.assertEqual(arms(a), arms(b), (m, u))
                ja, jb = (G4.jload(x, "parts", m, f"{u}.json") for x in (real, fake))
                self.assertEqual(sorted(ja), sorted(jb))
                self.assertEqual(sorted(ja["gates"]), sorted(jb["gates"]))

    def test_synth_refuses_results(self):
        with self.assertRaises(AssertionError):
            SY.make(os.path.join(ROOT, "results", "cloud", "mech_stageA"), "ok")


class Sim(unittest.TestCase):
    def test_components_and_grades(self):
        d = simmed("ok")
        for m in M.MODELS:
            with open(os.path.join(d, f"mech_stageA_ratio_ci_sim_{m}.json")) as f:
                out = json.load(f)
            self.assertEqual((out["T"], out["W"], len(out["cells"])), ([118, 90], 17, 24))
            self.assertLess(out["components_max_abs_diff_vs_analysis_json"], 1e-12)
            for c in out["cells"].values():
                self.assertEqual(sorted(c["cov"]), ["T118|normal", "T118|semi", "T90|normal", "T90|semi"])
                low = min(v["coverage"] for v in c["cov"].values())
                self.assertEqual((c["min_coverage"], c["claim_grade"]), (low, low >= 0.94))
        self.assertEqual((SM.SIM.T, SM.SIM.S.PAIRS), (81, (("role", 10), ("code", 19))))        # restored

    def test_T_reaches_the_simulator_and_the_bar_is_0_94(self):
        d, _ = synth("ok")
        seen, real = [], SM.SIM.coverage
        SM.SIM.coverage = lambda c, W, gen, mult, nsim, seed: (
            seen.append((SM.SIM.T, W, gen, mult)),
            dict(coverage=0.939 if (SM.SIM.T, gen) == (90, "semi") else 0.97, miss_high=0, miss_low=0))[1]
        try:
            with tempfile.TemporaryDirectory() as t:
                shutil.copytree(d, os.path.join(t, "x"))
                out = quiet(SM.run, os.path.join(t, "x"), "llama")
        finally:
            SM.SIM.coverage = real
        self.assertEqual(sorted(set(seen)), [(90, 17, "normal", 1.0), (90, 17, "semi", 1.0),
                                             (118, 17, "normal", 1.0), (118, 17, "semi", 1.0)])
        self.assertEqual({c["claim_grade"] for c in out["cells"].values()}, {False})

    def test_exit6_uses_the_parts_and_skips_llama(self):
        d = simmed("llama_exit6")
        self.assertTrue(os.path.exists(os.path.join(d, "mech_stageA_ratio_ci_sim_qwen.json")))
        self.assertFalse(os.path.exists(os.path.join(d, "mech_stageA_ratio_ci_sim_llama.json")))
        self.assertIsNone(SM.load(d, "llama"))


class Checker(unittest.TestCase):
    def test_sound_sets_fail_only_on_the_fake_model(self):
        for v in ("ok", "llama_exit6", "decode_fail"):
            self.assertEqual(fails(simmed(v)), ONLY_SYNTHETIC, v)

    def tampered(self, edit, variant="ok"):
        src = simmed(variant)
        d = os.path.join(TMP, "t")
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(src, d)
        edit(d)
        return [f for f in fails(d) if f not in ONLY_SYNTHETIC]

    def test_each_tamper_is_caught(self):
        def jedit(path, fn):
            def edit(d):
                p = os.path.join(d, path)
                with open(p) as f:
                    obj = json.load(f)
                fn(obj)
                with open(p, "w") as f:
                    json.dump(obj, f)
            return edit

        def cedit(path, fn):
            def edit(d):
                p = os.path.join(d, path)
                df = G4.read(p)
                fn(df)
                df.to_csv(p, index=False)
            return edit
        q, ll = f"{M.NAME}_qwen.json", f"{M.NAME}_llama.json"

        def cell(o):
            return o["cells"][0]
        cases = dict(
            fraction=jedit(q, lambda o: cell(o)["arms"]["real"].update(fraction=cell(o)["arms"]["real"]["fraction"] + 1e-6)),
            ci=jedit(ll, lambda o: cell(o)["real_minus_control"]["rand"]["ci95"].__setitem__(0, 0.0)),
            row=jedit(ll, lambda o: cell(o).update(reading_row="FRACTION", fieller95=None)),
            ld_contrast=jedit(ll, lambda o: cell(o)["real_minus_random_ld"].update(mean=0.0)),
            gap=jedit(q, lambda o: cell(o)["gap_own_minus_user_ld"]["ci95"].__setitem__(1, 99.0)),
            verdict=jedit(q, lambda o: o["decode_check"].update(verdict="FAIL_NONANSWER")),
            label=jedit(q, lambda o: o.update(patched_fractions="PROVISIONAL")),
            sites=jedit("sweep_selection.json", lambda o: o.update(pairs=[["role", 3], ["code", 18]])),
            score=jedit("sweep_selection.json", lambda o: o["scores"]["role@3"].update(score=0.0)),
            gate=jedit("parts/qwen/w07.json", lambda o: o["gates"].update(user=2e-3)),
            all_sites=jedit("parts/qwen/w07.json", lambda o: o["gates"].update(all_sites=0.06)),
            codesha=jedit("parts/qwen/w07.json", lambda o: o.update(code_sha="x")),
            row_lost=cedit("parts/llama/w09.csv", lambda df: df.drop(index=0, inplace=True)),
            csv=cedit(f"{M.NAME}_qwen.csv", lambda df: df.__setitem__("ld", df.ld + (df.index == 5))),
            word=cedit("parts/qwen/decode.csv", lambda df: df.__setitem__("word", "APPROVE")),
            decoded=cedit("parts/qwen/decode.csv", lambda df: df.__setitem__("ld", df.ld + 0.01)),
            argmax=cedit("parts/llama/w04.csv", lambda df: df.__setitem__("argmax", 0)),
            missing=lambda d: os.remove(os.path.join(d, "parts", "llama", "sweep2.csv")),
            no_sim=lambda d: os.remove(os.path.join(d, "mech_stageA_ratio_ci_sim_qwen.json")),
        )
        for name, edit in cases.items():
            with self.subTest(name):
                self.assertTrue(self.tampered(edit), name)

    def as_on_delta(self, **info):
        """A copy of the sound set whose unit info is the job's (fp32, A40, sdpa), with `info` overridden."""
        d = os.path.join(TMP, "real")
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(simmed("ok"), d)
        want = dict(dtype=["torch.float32"], gpu="NVIDIA A40", attention="sdpa")
        want.update(info)
        for root, _, files in os.walk(os.path.join(d, "parts")):
            for f in (x for x in files if x.endswith(".json")):
                meta = G4.jload(root, f)
                with open(os.path.join(root, f), "w") as out:
                    json.dump(dict(meta, info=want), out)
        return d

    def test_a_sound_set_with_the_jobs_info_passes_everything(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = G4.main(["--dir", self.as_on_delta()])
        self.assertEqual(code, 0, buf.getvalue())
        table = [l for l in buf.getvalue().splitlines() if "real-rand CI>0" in l]
        self.assertEqual(len(table), 8)
        self.assertTrue(all("fraction True, LD True; claim-grade" in l for l in table), table)

    def test_each_of_the_three_run_facts_is_required(self):
        for bad in (dict(dtype=["torch.bfloat16"]), dict(gpu="A100"), dict(attention="eager")):
            self.assertEqual(fails(self.as_on_delta(**bad)), ONLY_SYNTHETIC, bad)

    def test_named_checks(self):
        def named(path, fn, variant="ok"):
            def edit(d):
                obj = G4.jload(d, path)
                fn(obj)
                with open(os.path.join(d, path), "w") as f:
                    json.dump(obj, f)
            return self.tampered(edit, variant)
        q = f"{M.NAME}_qwen.json"
        covers = "qwen: explore_mech_stageA_qwen.json covers all 17 wordings under the pinned spec"
        self.assertIn(covers, named(q, lambda o: o["meta"].update(spec_sha256="0")))
        self.assertIn(covers, named(q, lambda o: o["meta"].update(partial=True)))
        self.assertIn(covers, named(q, lambda o: o.update(wording_ids=[4, 5])))

        def rename(d):
            p = os.path.join(d, "parts", "qwen", "w09.csv")
            df = G4.read(p)
            df.loc[df.task_id == df.task_id.iloc[0], "task_id"] = "other"
            df.to_csv(p, index=False)
        self.assertIn("qwen: the same 81 test tasks in every unit", self.tampered(rename))

    def test_mean_ci_is_the_registered_one(self):
        x = np.random.default_rng(0).normal(1.0, 1.0, (9, 5))
        g, ci, se = G4.mean_ci(x)
        est, lo, hi, s, _ = G4.TCI.tci_fixed(x)
        np.testing.assert_allclose([g, ci[0], ci[1], se], [est, lo, hi, s])
        self.assertLess(ci[0], g)
        self.assertGreater(ci[1], g)

    def printed(self, d):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            G4.run(d)
        return buf.getvalue().splitlines()

    def test_the_claim_grade_column_reads_this_cell_only(self):
        d = self.as_on_delta()
        p = os.path.join(d, "mech_stageA_ratio_ci_sim_qwen.json")
        out = G4.jload(p)
        for k, v in out["cells"].items():
            v["claim_grade"] = not (k.startswith("role@") and k.endswith("|forward|real-rand"))
        with open(p, "w") as f:
            json.dump(out, f)
        got = {" ".join(l.split()[:3]): "claim-grade(real, real-rand): True" in l for l in self.printed(d)
               if "real-rand CI>0" in l and l.split()[0] == "qwen"}
        self.assertEqual(got, {"qwen role forward": False, "qwen role reverse": True, "qwen code forward": True,
                               "qwen code reverse": True})

    def test_the_no_site_line_only_on_exit_6(self):
        self.assertFalse([l for l in self.printed(simmed("ok")) if "NO SITE" in l])
        self.assertTrue([l for l in self.printed(simmed("llama_exit6")) if "NO SITE" in l])

    def test_the_arm_nonanswer_bar_is_1_percent(self):
        """17 of an arm's 1,377 rows (1.23%) answer with another first token: the arm is over, so PASS no longer holds."""
        def edit(d):
            for w in range(4, 21):
                p = os.path.join(d, "parts", "qwen", f"w{w:02d}.csv")
                df = G4.read(p)
                i = df.index[(df.site == "fwd_role") & (df.kind == "real")][:1]
                df.loc[i, "argmax"] = 0
                df.to_csv(p, index=False)
        self.assertIn("qwen: decode verdict re-derived equals the JSON's", self.tampered(edit))

    def test_the_planted_column_needs_both_flags(self):
        d = self.as_on_delta()
        res_ = G4.jload(d, f"{M.NAME}_qwen.json")
        res_["cells"][0]["planted"]["zero"]["holds"] = False
        with open(os.path.join(d, f"{M.NAME}_qwen.json"), "w") as f:
            json.dump(res_, f)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            G4.run(d)
        line = [l for l in buf.getvalue().splitlines() if "qwen  role forward" in l]
        self.assertTrue(line[0].endswith("planted covers: False"), line)

    def test_cli_needs_a_folder(self):
        for main in (G4.main, SM.main):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                main([])

    def test_incomplete_run_is_not_read(self):
        def edit(d):
            os.remove(os.path.join(d, f"{M.NAME}_llama.json"))
        self.assertEqual(self.tampered(edit), ["run is finished or ended at the Llama exit-6 gate"])

    def test_the_independent_selection_rule(self):
        sys.path.insert(0, os.path.join(ROOT, "tests"))
        from test_mech_stageA import sweep_frame
        eff = {("role", 6): (0.4, 0.0, 0.2, 0.0), ("role", 9): (0.2, 0.0, 0.4, 0.0), ("code", 9): (0.4, 0.0, 0.4, 0.0)}
        old, G4.BLOCKS = G4.BLOCKS, (3, 6, 9)
        try:
            self.assertEqual(G4.selection(sweep_frame(eff))[0], [["role", 6], ["code", 9]])     # tie: earlier block
            self.assertIsNone(G4.selection(sweep_frame(eff, gap=-1.0))[0])
        finally:
            G4.BLOCKS = old


if __name__ == "__main__":
    import torch
    torch.set_num_threads(2)
    try:
        unittest.main(verbosity=1)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
