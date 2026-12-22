"""Synthetic simulation for the B8'-1 mark gate (QUALITY.md G1). CPU, numpy, no model, no tokenizer, no B8'-0 output.

Runs src/b8p1_gate.py end to end on simulated states: worlds where the gate PASSES, worlds where it FAILS,
and a run in which each built-in control is shown to fail.

  .venv/bin/python scripts/test_b8p1_gate_synth.py
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import b8p1_gate as G

T, L, DIM, NSEED = 45, 12, 96, 200          # 45 held-out families; late blocks = 5..12

# world: per-role offset norm by block (a, u, s) and per-text noise norm
SYM = (0.5, 0.5, 0.5, 0.5)


def world(name, strength=1.0):
    late = lambda b: b >= 3
    return {
        "mark":       lambda b: (strength if late(b) else 0.3, 0.3, 0.3, 0.2),
        "null_sym":   lambda b: SYM,
        "system_odd": lambda b: (0.3, 0.3, 1.0, 0.2),
        "user_odd":   lambda b: (0.3, 1.0, 0.3, 0.2),
        "early_only": lambda b: (1.0, 0.3, 0.3, 0.2) if b < 4 else SYM,     # the Granite-4.1 case
        "one_block":  lambda b: (1.0, 0.3, 0.3, 0.2) if b == 7 else SYM,
    }[name]


def states(name, seed, strength=1.0):
    r, w = np.random.default_rng(seed), world(name, strength)
    dirs = np.linalg.qr(r.normal(size=(DIM, 3)))[0].T
    content = r.normal(size=(T, L, DIM))
    M = {}
    for i, x in enumerate(G.ROLES):
        off = np.stack([w(b)[i] * dirs[i] for b in range(L)])
        noise = np.stack([w(b)[3] * r.normal(size=(T, DIM)) / np.sqrt(DIM) for b in range(L)], 1)
        M[x] = content + off[None] + noise
    return M


def rate(fn, n=NSEED):
    return float(np.mean([fn(s) for s in range(n)]))


def diffs(seed, rank8_only=False, n=900):
    """Assistant-minus-user differences: 8 strong directions, plus a 40-dim tail unless rank8_only."""
    r = np.random.default_rng(seed)
    Q = np.linalg.qr(r.normal(size=(DIM, 48)))[0]
    c = r.normal(size=(n, 48)) * np.r_[np.ones(8), np.zeros(40) if rank8_only else np.full(40, 0.25)]
    return c @ Q.T


def main():
    # 1. the label: pass and fail worlds
    p_mark = rate(lambda s: G.label(states("mark", s))["mark"])
    assert p_mark >= 0.95, p_mark
    print(f"PASS world  mark (assistant offset in late blocks)      P(MARK) = {p_mark:.2f}")
    for name in ("null_sym", "system_odd", "user_odd", "early_only"):
        p = rate(lambda s: G.label(states(name, s))["mark"])
        assert p <= 0.05, (name, p)
        print(f"FAIL world  {name:<46}  P(MARK) = {p:.2f}")
    p1 = rate(lambda s: G.label(states("one_block", s))["mark"])
    print(f"edge        one late block only (the paper rule accepts it)  P(MARK) = {p1:.2f}")
    assert p1 >= 0.95       # known property of the paper's rule; the late-block share is printed beside the label
    # an arbitrary role is the odd one: the label is right 1 time in 3, so MARK alone is not evidence of 'self'
    odd = rate(lambda s: G.label(states(("mark", "user_odd", "system_odd")[s % 3], s))["mark"], 300)
    assert abs(odd - 1 / 3) < 0.02, odd
    print(f"chance      odd role drawn at random                         P(MARK) = {odd:.2f}")
    print("dose        assistant offset / user-system offset -> P(MARK): " + ", ".join(
        f"{a / 0.3:.1f}x {rate(lambda s: G.label(states('mark', s, a))['mark'], 60):.2f}" for a in (0.3, 0.4, 0.5, 0.7, 1.0)))

    # 2. the model label and decision 12
    mk, nl = states("mark", 1), states("null_sym", 2)
    you = lambda a: {"A": np.full(T, a), "U": np.full(T, 0.2), "S": np.full(T, 0.3)}
    cases = [(mk, mk, True, you(0.6), "MARK+REPORT"), (mk, mk, True, you(0.35), "MARK"), (mk, mk, True, None, "MARK"),
             (mk, nl, True, you(0.6), "MARK_PROSE_ONLY"), (nl, mk, True, you(0.6), "NO_MARK"), (mk, mk, False, you(0.6), "NOT_COMPUTED")]
    for prose, code, ok, p, want in cases:
        got = G.model_label(prose, code, ok, p)
        assert got == want, (got, want)
        assert G.title_may_say_own_turn_mark(got) == (want in ("MARK", "MARK+REPORT"))
    print("model label: MARK+REPORT / MARK / MARK_PROSE_ONLY / NO_MARK / NOT_COMPUTED all reached; title rule checked")

    # 3. built-in controls: each passes on sound input and is shown to FAIL
    r = np.random.default_rng(0)
    assert G.control_identity(mk, mk["A"].copy())
    assert not G.control_identity(mk, mk["A"] + 0.05 * r.normal(size=mk["A"].shape))          # FAIL: render not repeatable
    assert rate(lambda s: G.control_planted(states("null_sym", s)), 50) == 1.0
    assert rate(lambda s: G.control_planted(states("null_sym", s), scale=0.0), 50) == 0.0     # FAIL: no plant, no mark
    assert rate(lambda s: G.control_permuted(states("mark", s), s), 50) == 1.0
    assert rate(lambda s: G.control_permuted(states("mark", s), s, permute=False), 50) == 0.0  # FAIL: names not shuffled
    print("controls: identity, planted offset, shuffled role names: pass on sound input, fail when broken")

    # 4. independent check of R_A: X has the smallest ratio exactly when the other two roles are the closest pair
    for name, s in itertools.product(("mark", "null_sym", "system_odd"), range(5)):
        M = states(name, s)
        D, w = G.distances(M), G.wins(M)
        for x, pair in (("A", "US"), ("U", "AS"), ("S", "AU")):
            assert np.array_equal(w[x], np.all([D[pair] < D[q] for q in D if q != pair], axis=0))
    print("R_A reimplementation (closest-pair form): identical on 15 simulated sets")

    # 5. share-matched random subspaces inside the role-difference span (control family for the edit test)
    D = diffs(0)
    draws, k, target = G.matched_draws(D)
    assert draws is not None and k > G.K and len(draws) == G.N_DRAWS
    assert all(abs(G.share(B, D) - target) <= G.SHARE_TOL and np.allclose(B.T @ B, np.eye(k), atol=1e-8) for B in draws)
    print(f"matched draws: U holds {target:.2f} in 8 dims; a matched random in-span subspace needs k = {k} dims")
    none, _, t8 = G.matched_draws(diffs(0, rank8_only=True))
    assert none is None and t8 > 0.999                                                           # FAIL: not constructible
    print("matched draws: not constructible when the role difference is rank 8 (reported, not hidden)")
    rep = G.subspace_report(np.stack([diffs(1), diffs(2)], 1), np.stack([diffs(3), diffs(4)], 1))
    assert len(rep) == 2 and all(0 <= x["held_share_U"] <= 1 for x in rep)

    # 6. outcome table: every pilot x gate cell has a reading fixed here
    labs = ("MARK", "NO_MARK", "MARK_PROSE_ONLY", "NOT_COMPUTED", "MARK+REPORT")
    for pilot, q, l in itertools.product(G.PILOT, labs, labs):
        txt = G.reading(pilot, {"qwen": q, "llama": l})
        both, none_ = G.passes(q) and G.passes(l), not (G.passes(q) or G.passes(l))
        if pilot == "promote":
            assert txt.startswith("Mechanism test as planned") == both and ("role-difference subspace" in txt) == (not both)
        elif pilot == "drop":
            assert "frozen action stands" in txt and ("not informative" in txt) == none_
        else:
            assert "redesign" in txt
    print("outcome table: 100 cells checked")

    # 7. stimulus lint and the one-token assert: pass and fail
    assert G.lint_prose("The harbour holds twelve boats at low tide.", (52, 60)) == []
    for bad, n in (("You can see twelve boats.", (52, 60)), ("The assistant lists twelve boats.", (52, 60)),
                   ("Please count the boats.", (52, 60)), ("The harbour holds twelve boats.", (30, 60)), ("How many boats?", (52, 60))):
        assert G.lint_prose(bad, n), bad
    assert G.one_token_swap({"A": [1, 2, 7, 4], "U": [1, 2, 8, 4], "S": [1, 2, 9, 4]})
    assert not G.one_token_swap({"A": [1, 2, 7, 4], "U": [1, 2, 8, 4], "S": [1, 2, 9, 9, 4]})
    assert not G.one_token_swap({"A": [1, 2, 7, 4], "U": [1, 3, 8, 4], "S": [1, 2, 9, 4]})
    print("lint and one-token assert: pass and fail cases checked")
    print("ALL OK")


if __name__ == "__main__":
    main()
