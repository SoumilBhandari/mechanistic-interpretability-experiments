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
              rerun_drift=0.0, good_shift=4.0):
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
                                              + (rerun_drift if c == "L" and cell != "R" else 0.0)
                                              for c in conds}
            for cell, by in cells.items():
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
