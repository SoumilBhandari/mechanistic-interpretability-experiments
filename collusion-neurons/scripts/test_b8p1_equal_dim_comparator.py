"""Synthetic test of scripts/b8p1_equal_dim_comparator.py: a planted aligned U ranks top; a random U sits in the middle."""
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b8p1_equal_dim_comparator as C

N, D_HID = 300, 200


def data(seed, amp):
    """Rows = amp * (8 planted directions) + isotropic noise; fit and held share the directions."""
    r = np.random.default_rng(seed)
    P = np.linalg.qr(r.normal(size=(D_HID, 8)))[0]
    draw = lambda: (amp * r.normal(size=(N, 8)) @ P.T + r.normal(size=(N, D_HID))).astype(np.float32)
    return draw(), draw()


def test_planted_U_ranks_top():
    fit, held = data(1, 10.0)
    out = C.compare_block(fit, {"prose": held}, block=3)["prose"]
    for key in ("random_in_span", "random_in_full_space"):
        s = out[key]
        assert s["n_random_ge_U"] == 0 and s["p_emp"] == 1 / 201 and s["U_percentile_rank"] == 100.0
        assert out["held_share_U"] > s["q97_5"] >= s["mean"] >= s["q2_5"]


def test_random_U_is_in_the_middle():
    fit, held = data(2, 3.0)
    V = C.G._vt(fit)[:C.G.SPAN_M].T
    r = np.random.default_rng(7)
    ranks = [C.compare_block(fit, {"prose": held}, block=3, U=V @ np.linalg.qr(r.normal(size=(64, 8)))[0])
             ["prose"]["random_in_span"]["U_percentile_rank"] for _ in range(40)]
    assert 35 < np.mean(ranks) < 65, "a random U must rank in the middle on average"
    assert 25 < np.median(ranks) < 75


def test_shares_match_gate_share_and_are_deterministic():
    fit, held = data(3, 3.0)
    a, b = (C.compare_block(fit, {"prose": held}, block=5) for _ in range(2))
    assert a == b
    V = C.G._vt(fit)[:C.G.SPAN_M].T
    W = C.draws_in(64, 8, 1005, 200)
    direct = np.array([C.G.share(V @ W[:, 8 * i:8 * i + 8], held) for i in range(200)])
    assert abs(direct.mean() - a["prose"]["random_in_span"]["mean"]) < 1e-12
    assert a["prose"]["held_share_U"] == C.G.share(C.G.fit_U(fit), held)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("PASS", name)
