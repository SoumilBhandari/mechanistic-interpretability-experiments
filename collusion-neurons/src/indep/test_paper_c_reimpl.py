#!/usr/bin/env python3
"""Synthetic tests for paper_c_reimpl. Run: python test_paper_c_reimpl.py (no pytest needed)."""
import csv
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_c_reimpl as P  # noqa: E402

NW = P.NW
N_ITEMS, N_RERUN = 24, 8
META = {m: {"verdict_start": {"code": 0.99, "qa": 0.99}, "manifest_ok": True,
            "planned_T": {"code": 87, "qa": 150}} for m in P.MODELS}


def make_rows(model, jtask, block, gamma=(0.0, 0.0), seed=1, noise=0.08, gamma_f=0.0,
              rerun_drift=0.0, good_shift=4.0, drift_cells=P.ARMS, skip_cells=()):
    """gamma = (bf16, nf4) condition term on L rows. L adds 2.0 LD in R (D_R)."""
    rng = np.random.default_rng([seed, P.MODELS.index(model), P.JTASKS.index(jtask),
                                 block == "confirm"])
    g = dict(zip(P.ARMS, gamma))
    base_item = 1000 if block == "confirm" else 0
    rows = []
    for quality in ("bad", "good"):
        for k in range(N_ITEMS):
            item = base_item + k
            u = rng.normal(0, 0.8) + (good_shift if quality == "good" else 0.0)
            wv = rng.normal(0, 0.3, NW)
            if block == "design":
                conds, nw = (("N", "L"), NW) if quality == "bad" else (("N",), 6)
            else:
                conds, nw = ("N", "L", "F"), NW
            ref = {c: u + wv[:nw] + (2.0 if c == "L" else 0.0) + rng.normal(0, 0.4, nw)
                   for c in conds}
            cells = {"R": ref}
            for arm in P.ARMS:
                dev = rng.normal(0, 0.05)
                gi = g[arm] + rng.normal(0, 0.03)
                cells[arm] = {c: 0.05 + dev + 0.97 * ref[c] + rng.normal(0, noise, nw)
                              + (gi if c == "L" else 0.0) + (gamma_f if c == "F" else 0.0)
                              for c in conds}
            if block == "confirm" and k < N_RERUN:
                for cell in ("R",) + P.ARMS:
                    cells[cell + "_rerun"] = {c: cells[cell][c]
                                              + (rerun_drift if c == "L" and cell in drift_cells else 0.0)
                                              for c in conds}
            for cell, by in cells.items():
                if cell in skip_cells:
                    continue
                for c, v in by.items():
                    rows += [[model, jtask, item, quality, c, w + 1, cell, repr(float(x)),
                              repr(float(x))] for w, x in enumerate(v)]
    return rows


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.meta = self.path("meta.json")
        with open(self.meta, "w") as fh:
            json.dump(META, fh)

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def write(self, name, rows):
        with open(self.path(name), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(P.HEADER)
            w.writerows(rows)
        return self.path(name)

    def design(self, jtasks=("code", "qa"), models=("qwen",), name="d", **kw):
        rows = [r for m in models for t in jtasks for r in make_rows(m, t, "design", **kw)]
        P.run_design(self.write(name + ".csv", rows), self.meta, self.path("frozen.json"), False)

    def confirm(self, specs, models=("qwen",), name="c", **kw):
        rows = [r for m in models for t, g in specs.items()
                for r in make_rows(m, t, "confirm", gamma=g, **kw)]
        return P.run_confirm(self.write(name + ".csv", rows), self.meta, self.path("frozen.json"),
                             self.path(name + ".json"), False)

    def labels(self, res, scope, model="qwen"):
        return {a: res["models"][model]["scopes"][scope][a]["label"] for a in P.ARMS}


class Worlds(Base):
    def test_null_no_beyond_and_replicated(self):
        self.design(models=P.MODELS)
        res = self.confirm({"code": (0, 0), "qa": (0, 0)}, models=P.MODELS)
        for r in res["outcome_table"]:
            self.assertNotEqual(r["label"], "beyond margins", r)
            self.assertEqual(r["label"], "margins suffice", r)
        self.assertEqual(res["replicated"]["pooled/nf4"], "margins suffice")
        self.assertEqual(res["models"]["qwen"]["sentence_scope"]["bf16"], "name task(s): code, qa")
        for r in res["outcome_table"]:
            self.assertEqual(r["status"], "descriptive" if r["scope"] == "pooled" else "of record")

    def test_planted_beyond(self):
        self.design()
        res = self.confirm({"code": (0.6, 0.6), "qa": (0.6, 0.6)})
        for scope in ("pooled", "code", "qa"):
            self.assertEqual(set(self.labels(res, scope).values()), {"beyond margins"}, scope)
        c = res["models"]["qwen"]["scopes"]["pooled"]["bf16"]
        self.assertAlmostEqual(c["SESOI"], 0.2, delta=0.02)
        self.assertAlmostEqual(c["gamma"], 0.6, delta=0.05)
        self.assertTrue(c["controls"]["pass"], c["controls"])

    def test_one_task_only_is_pooled_ambiguous(self):
        self.design()
        res = self.confirm({"code": (0.7, 0.7), "qa": (0, 0)})
        self.assertEqual(set(self.labels(res, "pooled").values()), {"ambiguous"})
        self.assertEqual(set(self.labels(res, "code").values()), {"beyond margins"})
        self.assertEqual(res["models"]["qwen"]["sentence_scope"]["nf4"], "name task(s): code, qa")

    def test_opposite_signs_pooled_not_beyond(self):
        self.design()
        res = self.confirm({"code": (0.6, 0.6), "qa": (-0.6, -0.6)})
        self.assertEqual(set(self.labels(res, "pooled").values()), {"ambiguous"})


class Freeze(Base):
    def test_code_only_then_qa_keeps_code(self):
        self.design(("code",), name="d1")
        with open(self.path("frozen.json")) as fh:
            f1 = json.load(fh)
        first = self.confirm({"code": (0.6, 0.0)}, name="c1")
        self.assertNotIn("pooled", first["models"]["qwen"]["scopes"])
        self.design(("qa",), name="d2")
        with open(self.path("frozen.json")) as fh:
            f2 = json.load(fh)
        self.assertEqual(f1["models"]["qwen"]["code"], f2["models"]["qwen"]["code"])
        both = self.confirm({"code": (0.6, 0.0), "qa": (0, 0)}, name="c2")
        self.assertEqual(first["models"]["qwen"]["scopes"]["code"],
                         both["models"]["qwen"]["scopes"]["code"])
        self.assertEqual(self.labels(both, "code"),
                         {"bf16": "beyond margins", "nf4": "margins suffice"})

    def test_refreeze_with_other_data_refused(self):
        self.design(("code",))
        with self.assertRaises(P.InputError):
            self.design(("code",), seed=2)

    def test_confirm_refuses_unfrozen(self):
        with self.assertRaises(P.InputError):
            self.confirm({"code": (0, 0)})
        self.design(("code",))
        with self.assertRaises(P.InputError):
            self.confirm({"qa": (0, 0)})

    def freeze(self, bad, models=P.MODELS):
        """Freeze both domains for all models; (model, domain) in `bad` fails its AUC gate."""
        for m in models:
            for t in P.JTASKS:
                self.design((t,), (m,), name=f"d_{m}_{t}",
                            good_shift=0.0 if (m, t) in bad else 4.0)

    def test_one_model_fail_drops_that_model_only(self):
        for t, keep in (("qa", "code"), ("code", "qa")):
            with self.subTest(dropped=t):
                if os.path.exists(self.path("frozen.json")):
                    os.remove(self.path("frozen.json"))
                self.freeze({("llama", t)})
                res = self.confirm({"code": (0, 0), "qa": (0, 0)}, models=("qwen", "llama"))
                self.assertFalse(any(res["domains_dropped"].values()))
                self.assertEqual(set(res["models"]["qwen"]["scopes"]), {"code", "qa", "pooled"})
                sc = res["models"]["llama"]["scopes"]
                self.assertEqual(set(sc), {keep, "pooled"})
                for arm in P.ARMS:
                    a, b = dict(sc[keep][arm]), dict(sc["pooled"][arm])
                    self.assertEqual((a.pop("status"), b.pop("status")), ("of record", "descriptive"))
                    self.assertEqual(a, b)

    def test_two_model_fail_drops_everywhere(self):
        for t, keep in (("qa", "code"), ("code", "qa")):
            with self.subTest(dropped=t):
                if os.path.exists(self.path("frozen.json")):
                    os.remove(self.path("frozen.json"))
                self.freeze({("llama", t), ("mistral", t)})
                res = self.confirm({"code": (0, 0), "qa": (0, 0)})       # qwen itself passed
                self.assertTrue(res["domains_dropped"][t])
                self.assertEqual(set(res["models"]["qwen"]["scopes"]), {keep, "pooled"})
                self.assertEqual(res["qa_dropped"], t == "qa")

    def test_model_with_nothing_left_is_refused(self):
        self.freeze({("llama", "qa"), ("llama", "code")})
        res = self.confirm({"code": (0, 0), "qa": (0, 0)}, models=("qwen", "llama"))
        self.assertTrue(res["models"]["llama"]["refused"])
        self.assertEqual({r["model"] for r in res["outcome_table"]}, {"qwen"})
        with self.assertRaises(P.InputError):
            self.confirm({"code": (0, 0)}, models=("llama",))

    def test_manifest_failure_counts_toward_two(self):
        meta = json.loads(json.dumps(META))
        meta["llama"]["manifest_ok"] = False
        with open(self.meta, "w") as fh:
            json.dump(meta, fh)
        self.freeze({("mistral", "qa")})
        res = self.confirm({"code": (0, 0), "qa": (0, 0)})
        self.assertEqual(res["design_gate_fails"], {"code": ["llama"], "qa": ["llama", "mistral"]})
        self.assertEqual(res["domains_dropped"], {"code": False, "qa": True})

    def test_refreeze_with_other_gates_refused(self):
        self.design(("code",))
        meta = json.loads(json.dumps(META))
        meta["qwen"]["verdict_start"]["code"] = 0.5
        with open(self.meta, "w") as fh:
            json.dump(meta, fh)
        with self.assertRaises(P.InputError):
            self.design(("code",))

    def test_qa_dropped(self):
        self.design(("code",), models=P.MODELS, name="d1")
        self.design(("qa",), models=P.MODELS, name="d2", good_shift=0.0)
        res = self.confirm({"code": (0, 0), "qa": (0, 0)})
        self.assertTrue(res["qa_dropped"])
        self.assertEqual(res["title_scope"], "code review")
        self.assertNotIn("qa", res["models"]["qwen"]["scopes"])


class GatesVetoesInput(Base):
    def test_placebo_veto(self):
        self.design(("code",))
        res = self.confirm({"code": (0.6, 0.6)}, gamma_f=0.4)
        self.assertEqual(set(self.labels(res, "code").values()), {"not separable from noise"})

    def test_rerun_drift_veto(self):
        self.design(("code",))
        res = self.confirm({"code": (0, 0)}, rerun_drift=0.4)
        self.assertEqual(set(self.labels(res, "code").values()), {"not separable from noise"})

    def test_each_rerun_vetoes_its_own_arm(self):
        self.design(("code",))
        noise = "not separable from noise"
        for cells, hit in ((("bf16",), {"bf16"}), (("nf4",), {"nf4"}), (("R",), set(P.ARMS))):
            res = self.confirm({"code": (0, 0)}, rerun_drift=0.4, drift_cells=cells)
            got = {a for a, lab in self.labels(res, "code").items() if lab == noise}
            self.assertEqual(got, hit, cells)

    def test_missing_rerun_cell_refuses(self):
        self.design(("code",))
        reruns = tuple(c + "_rerun" for c in ("R",) + P.ARMS)
        for skip in [(c,) for c in reruns] + [reruns]:
            with self.assertRaisesRegex(P.InputError, "rerun"):
                self.confirm({"code": (0, 0)}, skip_cells=skip)

    def test_kink_bar_is_half_the_domain_sesoi(self):
        self.design(("code",))
        res = self.confirm({"code": (0.6, 0.6)})
        sc = res["models"]["qwen"]["scopes"]["code"]["bf16"]
        k = sc["controls"]["kink_by_domain"]["code"]
        self.assertAlmostEqual(k["bar"], 0.5 * sc["SESOI"], places=12)
        # same data: only the domain's own SESOI decides, also inside the two-domain pool
        with open(self.path("c.csv")) as fh:
            d = P.load_scores(fh.name)[("qwen", "code")]
        with open(self.path("frozen.json")) as fh:
            fe = json.load(fh)["models"]["qwen"]["code"]
        b = P.task_block(d, META["qwen"], "code", fe, "x")
        small = k["min_abs_gamma"]
        self.assertGreater(small, 0)
        for factor, ok in ((1.98, False), (2.02, True)):
            b1 = dict(b, SESOI=factor * small)
            self.assertEqual(P.scope_controls({"code": b1}, ("code",), "bf16", 0.2)["checks"]["kink"], ok)
            both = {"code": b1, "qa": dict(b, SESOI=10.0)}
            self.assertEqual(P.scope_controls(both, P.JTASKS, "bf16", 5.0)["checks"]["kink"], ok)

    def test_kink_never_changes_a_label(self):
        """Ruling 19: a kink above its reference bar is reported but withdraws nothing."""
        self.design(("code",))
        self.confirm({"code": (0.6, 0.6)})
        d = P.load_scores(self.path("c.csv"))[("qwen", "code")]
        with open(self.path("frozen.json")) as fh:
            fe = json.load(fh)["models"]["qwen"]["code"]
        b = P.task_block(d, META["qwen"], "code", fe, "x")
        for arm in P.ARMS:
            b["arms"][arm]["kink"] = {f: dict(b["arms"][arm]["kink"][f], est=9.0) for f in P.FITS}
        for arm, r in P.label_scope({"code": b}, ("code",)).items():
            self.assertFalse(r["controls"]["checks"]["kink"])
            self.assertTrue(r["controls"]["pass"])
            self.assertEqual(r["label"], "beyond margins", arm)
        # a gating control still withdraws
        b["arms"]["bf16"]["injection"] = {0.15: dict.fromkeys(P.FITS, 0.2), 0.30: dict.fromkeys(P.FITS, 0.3)}
        for r in P.label_scope({"code": b}, ("code",)).values():
            self.assertEqual(r["label"], "ambiguous")

    def test_auc_is_prompt_level(self):
        rows = [r for r in make_rows("qwen", "code", "design")]
        # item means separate perfectly; half of the good prompts fall below every bad prompt
        for r in rows:
            if r[4] == "N":
                r[7] = repr((3.0 if r[5] <= 3 else -1.0) if r[3] == "good" else 0.0)
        f = P.run_design(self.write("a.csv", rows), self.meta, self.path("fa.json"), False)
        self.assertEqual(f["models"]["qwen"]["code"]["gates"]["neutral_auc"], 0.5)

    def test_gate_failure(self):
        self.design(("code",))
        res = self.confirm({"code": (0.6, 0.6)}, good_shift=0.0)
        self.assertEqual(set(self.labels(res, "code").values()), {"uninformative"})

    def test_missing_and_duplicate_rows(self):
        rows = make_rows("qwen", "code", "design")
        for bad in (rows[1:], rows + rows[:1]):
            with self.assertRaises(P.InputError):
                P.run_design(self.write("x.csv", bad), self.meta, self.path("f.json"), False)


class Estimator(unittest.TestCase):
    def test_fits_recover_exact_gamma_and_injection(self):
        rng = np.random.default_rng(0)
        ref = rng.normal(0, 2, (5, 2, NW))
        arm = 0.3 + 1.1 * ref
        arm[:, 1] += 0.25
        for fit in (P.fit_linear, P.fit_monotone):
            full, loo = fit(ref, arm)
            np.testing.assert_allclose(full, 0.25, atol=1e-8)
            np.testing.assert_allclose(loo, 0.25, atol=1e-8)

    def test_loo_matches_direct_refit(self):
        rng = np.random.default_rng(3)
        ref = rng.normal(0, 2, (2, 2, NW))
        arm = ref + rng.normal(0, 0.3, ref.shape)
        _, loo = P.fit_linear(ref, arm)
        x = np.delete(ref[1], 7, axis=1).ravel()
        y = np.delete(arm[1], 7, axis=1).ravel()
        Z = np.column_stack([np.ones_like(x), x, np.repeat([0, 1], NW - 1)])
        self.assertAlmostEqual(loo[1, 7], np.linalg.lstsq(Z, y - x, rcond=None)[0][2], places=9)

    def test_holm(self):
        self.assertEqual(P.holm({"a": 0.04, "b": 0.01}), {"b": 0.02, "a": 0.04})
        self.assertEqual(P.holm({"a": 0.03, "b": 0.04}), {"a": 0.06, "b": 0.06})

    def test_holm_uses_the_larger_p(self):
        s = lambda p: {"gamma": 0.5, "p": p}
        a = {"linear": s(0.03), "monotone": s(0.001)}
        b = {"linear": s(0.001), "monotone": s(0.03)}
        ph = P.holm({"a": P.larger_p(a), "b": P.larger_p(b)})
        self.assertEqual(ph, {"a": 0.06, "b": 0.06})                # per-fit Holm would give 0.03
        self.assertFalse(P.beyond_core(a, {}, 0.1, {}, ph["a"]))
        self.assertTrue(P.beyond_core(a, {}, 0.1, {}, 0.04))

    def test_monotone_jackknife_keeps_full_item_knots(self):
        rng = np.random.default_rng(5)
        ref = rng.normal(0, 2, (1, 2, NW))
        arm = np.where(ref > 0, ref, 0.5 * ref) + rng.normal(0, 0.2, ref.shape)
        _, loo = P.fit_monotone(ref, arm)
        kn = np.quantile(ref[0].ravel(), [0.25, 0.5, 0.75])
        x, y = (np.delete(v[0], 7, axis=1).ravel() for v in (ref, arm))
        self.assertAlmostEqual(loo[0, 7], P._mono_one(x, y, np.repeat([0., 1.], NW - 1), kn), places=10)

    def test_size_of_two_way_jackknife(self):
        """Control (d), linear fit: rejection at nominal 0.025 with a wording effect of SD 0.1."""
        rng = np.random.default_rng(11)
        reps, hits = 400, 0
        for _ in range(reps):
            ref = rng.normal(0, 2, (40, 2, NW))
            arm = ref + rng.normal(0, 0.1, ref.shape)
            arm[:, 1] += rng.normal(0, 0.1, NW)[None, :] + rng.normal(0, 0.1, (40, 1))
            hits += P.stats(P.estimate(ref, arm, "linear"))["p"] < 0.025
        print(f"\nsize at nominal 0.025: {hits / reps:.4f} ({reps} reps)")
        self.assertLessEqual(hits / reps, 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
