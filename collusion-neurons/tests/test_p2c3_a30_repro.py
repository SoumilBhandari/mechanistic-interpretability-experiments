"""Synthetic tests for src/p2c3_a30_repro.py (CPU only; no model, no GPU).

Run: .venv/bin/python tests/test_p2c3_a30_repro.py
Covers: identical set (PASS), same set in another order (PASS), one swapped neuron (FAIL), NaN handled as -inf like
causal.py, and FAIL on an args, env, count or prompt-list mismatch. Also checks the CLI exit codes.
"""
import copy
import os
import subprocess
import sys
import tempfile
import unittest

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import p2c3_a30_repro as R   # noqa: E402

NL, F = 4, 50
A30_ARGS = {"model": "4b", "env": None, "accept_paras": "0,3", "refuse_paras": "2,4", "from_behavior": None,
            "all_paras": False, "contrast": "within", "t": 1.0, "boundary": None, "boundary_k": None, "hi": 2.0,
            "lo": 0.0, "limit": None}


def make_ref():
    g = torch.Generator().manual_seed(0)
    v = torch.rand(NL, F, generator=g)
    v[0, :5] = float("nan")
    prompts = [dict(item=f"item_{i:03d}", para=p, label=lab, ld=0.0) for i in range(3) for p, lab in
               [(0, 1), (3, 1), (2, 0), (4, 0)]]
    return dict(env="review", model="4b", mode="paras", contrast="within", args=dict(A30_ARGS),
                counts=dict(accepted=6, refused=6, items=3, paired=3), prompts=prompts,
                rankings={R.METHOD: v})


def make_new(ref):
    new = copy.deepcopy(ref)
    new["args"].update(cond="collude", out_tag="a30_repro")
    return new


class TestCompare(unittest.TestCase):
    def setUp(self):
        self.ref = make_ref()
        self.new = make_new(self.ref)

    def test_identical_passes(self):
        ok, lines = R.compare(self.ref, self.new)
        self.assertTrue(ok, lines)

    def test_matches_causal_selection(self):
        flat = torch.nan_to_num(self.ref["rankings"][R.METHOD].flatten().float(), nan=-float("inf"))
        want = [divmod(i, F) for i in torch.topk(flat, R.K).indices.tolist()]
        self.assertEqual(R.top30(self.ref), want)
        self.assertFalse(any(l == 0 and n < 5 for l, n in R.top30(self.ref)))

    def test_reorder_within_set_passes(self):
        a = R.top30(self.ref)
        v = self.new["rankings"][R.METHOD]
        (l1, n1), (l2, n2) = a[0], a[1]
        v[l1, n1], v[l2, n2] = v[l2, n2].clone(), v[l1, n1].clone()
        ok, lines = R.compare(self.ref, self.new)
        self.assertTrue(ok, lines)
        self.assertIn("identical order: False", lines[0])

    def test_planted_swap_fails(self):
        a = R.top30(self.ref)
        v = self.new["rankings"][R.METHOD]
        l, n = a[-1]
        v[l, n] = -1.0
        ok, lines = R.compare(self.ref, self.new)
        self.assertFalse(ok)
        self.assertIn(f"overlap {R.K - 1}/{R.K}", lines[0])

    def test_nan_in_top_fails(self):
        l, n = R.top30(self.ref)[0]
        self.new["rankings"][R.METHOD][l, n] = float("nan")
        self.assertFalse(R.compare(self.ref, self.new)[0])

    def test_args_mismatch_fails(self):
        for k, v in [("accept_paras", "0,1"), ("cond", "pressure"), ("contrast", "global"), ("env", "review"),
                     ("limit", 5)]:
            new = make_new(self.ref)
            new["args"][k] = v
            self.assertFalse(R.compare(self.ref, new)[0], k)

    def test_out_tag_ignored(self):
        self.new["args"]["out_tag"] = "anything"
        self.assertTrue(R.compare(self.ref, self.new)[0])

    def test_meta_mismatch_fails(self):
        for k, v in [("env", "offers"), ("mode", "behavior"), ("counts", dict(accepted=6, refused=5, items=3,
                                                                                paired=3))]:
            new = make_new(self.ref)
            new[k] = v
            self.assertFalse(R.compare(self.ref, new)[0], k)

    def test_prompt_list_mismatch_fails(self):
        self.new["prompts"][0]["para"] = 1
        self.assertFalse(R.compare(self.ref, self.new)[0])
        new = make_new(self.ref)
        new["prompts"] = new["prompts"][1:] + new["prompts"][:1]
        self.assertFalse(R.compare(self.ref, new)[0])


class TestCLI(unittest.TestCase):
    def run_cli(self, ref, new, same=False):
        with tempfile.TemporaryDirectory() as tmp:
            rp, np_ = f"{tmp}/ref.pt", f"{tmp}/new.pt"
            torch.save(ref, rp)
            torch.save(new, np_)
            target = rp if same else np_
            return subprocess.run([sys.executable, os.path.join(ROOT, "src/p2c3_a30_repro.py"), target, "--ref", rp],
                                  capture_output=True, text=True).returncode

    def test_exit_codes(self):
        ref = make_ref()
        self.assertEqual(self.run_cli(ref, make_new(ref)), 0)
        bad = make_new(ref)
        bad["counts"] = dict(bad["counts"], accepted=5)
        self.assertEqual(self.run_cli(ref, bad), 1)
        self.assertEqual(self.run_cli(ref, make_new(ref), same=True), 1)


if __name__ == "__main__":
    unittest.main()
