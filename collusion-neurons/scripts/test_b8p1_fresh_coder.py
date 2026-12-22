"""G3 fresh-coder comparison for the B8'-1 gate (prereg control: "fresh-coder reimplementation at G3: identical labels").

Runs the frozen path (src/b8p1_gate.py through src/b8p1_gate_extract.analyze, which holds the controls) and the blind
reimplementation src/indep/b8p1_ra_reimpl.py on the SAME synthetic worlds, through a format converter. CPU, numpy only.
This script edits neither analyzer. Written by the quality reviewer, 2026-12-22.

A5 (repeat-render control) is now per block in src/b8p1_gate.py too (advisor, pre-freeze: "the stricter reading is
registered"), so probe_A5_identity_per_block must AGREE: NOT_COMPUTED on both sides.
The one expected disagreement is A7, ctl_permuted_fail_frozen_rng: a world built against the frozen code's permutation
stream (fresh rng per set); the reimplementation draws one stream (prose, then code). The frozen reading is kept.

  nice .venv/bin/python scripts/test_b8p1_fresh_coder.py
"""
import math, os, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "src", "indep")]
import b8p1_gate as G
import b8p1_gate_extract as E
import b8p1_ra_reimpl as R

DIM, N = 96, {"held": 45, "code": 55}
SYM = (0.5, 0.5, 0.5, 0.5)
NAME = dict(zip(G.ROLES, R.ROLES))


def profile(name, L):
    """(a, u, s, noise) offset norms at 1-based block b."""
    cut = math.ceil(L / 3)
    return {
        "mark": lambda b: (1.0, 0.3, 0.3, 0.2) if b > cut else (0.3, 0.3, 0.3, 0.2),
        "null_sym": lambda b: SYM,
        "system_odd": lambda b: (0.3, 0.3, 1.0, 0.2),
        "user_odd": lambda b: (0.3, 1.0, 0.3, 0.2),
        "early_only": lambda b: (1.0, 0.3, 0.3, 0.2) if b <= cut else SYM,
    }[name]


def states(name, n, L, r, odd_role=None):
    """Shared content + per-role offset + noise. odd_role[t] (optional) moves the 'mark' offset to that role in text t."""
    w = profile(name, L)
    dirs = np.linalg.qr(r.normal(size=(DIM, 3)))[0].T
    content = r.normal(size=(n, L, DIM))
    off = np.stack([[w(b)[i] * dirs[i] for b in range(1, L + 1)] for i in range(3)])          # [3, L, d]
    if odd_role is not None:                                                                  # per-text role relabel
        off = np.stack([off[np.roll(np.arange(3), k)] for k in np.asarray(odd_role) % 3], 1)  # [3, n, L, d]
    else:
        off = np.broadcast_to(off[:, None], (3, n, L, DIM))
    noise = lambda b: w(b)[3] * r.normal(size=(n, DIM)) / np.sqrt(DIM)
    return {x: content + off[i] + np.stack([noise(b) for b in range(1, L + 1)], 1) for i, x in enumerate(G.ROLES)}


def perms(n, seed=0, skip=0):
    """The permutation stream both analyzers draw (default_rng(seed).permutation(3), one per text)."""
    r = np.random.default_rng(seed)
    p = [r.permutation(3) for _ in range(skip + n)]
    return np.stack(p[skip:])                                                                 # [n, 3]: new role i <- old p[t, i]


def adversarial(n, L, r, p):
    """Odd (assistant-mark) offset put on old role p[t, 0], so after that permutation the ASSISTANT is odd in every text."""
    return states("mark", n, L, r, odd_role=p[:, 0])


def world(kind, seed, L):
    r = np.random.default_rng(seed)
    M, again = {}, {}
    if kind in ("mark", "mark_no_report", "null_sym", "system_odd", "user_odd", "early_only"):
        M = {k: states(kind.replace("_no_report", ""), n, L, r) for k, n in N.items()}
    elif kind == "prose_only":
        M = dict(held=states("mark", N["held"], L, r), code=states("null_sym", N["code"], L, r))
    elif kind == "code_only":
        M = dict(held=states("null_sym", N["held"], L, r), code=states("mark", N["code"], L, r))
    elif kind == "ctl_identity_fail":
        M = {k: states("mark", n, L, r) for k, n in N.items()}
        again = {k: M[k]["A"] + 0.05 * r.normal(size=M[k]["A"].shape) for k in M}
    elif kind == "ctl_planted_fail":
        M = {k: states("null_sym", n, L, r) for k, n in N.items()}
        for k, n in N.items():                       # 30% of texts: user and system far apart, so A cannot be odd there
            e = r.normal(size=DIM); e *= 50 / np.linalg.norm(e)
            far = np.arange(n) < int(0.3 * n)
            M[k]["U"][far] += e; M[k]["S"][far] -= e
    elif kind == "ctl_permuted_fail_frozen_rng":      # adversarial to the frozen stream (fresh rng 0 per set)
        M = {k: adversarial(n, L, r, perms(n)) for k, n in N.items()}
    elif kind == "ctl_permuted_fail_reimpl_rng":      # adversarial to the reimpl stream (one rng 0: prose, then code)
        M = dict(held=adversarial(N["held"], L, r, perms(N["held"])),
                 code=adversarial(N["code"], L, r, perms(N["code"], skip=N["held"])))
    elif kind == "probe_A5_identity_per_block":       # roles nearly identical at blocks 1-3; a tiny repeat gap everywhere
        M = {k: states("mark", n, L, r) for k, n in N.items()}
        for k in M:
            for x in ("U", "S"):
                M[k][x][:, :3] = M[k]["A"][:, :3] + 1e-3 * r.normal(size=M[k]["A"][:, :3].shape)
            g = r.normal(size=M[k]["A"].shape); g *= 2e-4 / np.linalg.norm(g, axis=-1, keepdims=True)
            again[k] = M[k]["A"] + g
    else:
        raise KeyError(kind)
    again = {k: again.get(k, M[k]["A"].copy()) for k in M}
    pa = 0.35 if kind == "mark_no_report" else 0.6         # report margin 0.05 (below the bar) or 0.30
    you = {k: {"A": np.full(n, pa), "U": np.full(n, 0.2), "S": np.full(n, 0.3)} for k, n in N.items()}
    return M, again, you


def frozen(M, again, you):
    res = E.analyze(M["held"], M["code"], again, {k: M[k] for k in M}, you)
    return res["label"], res


def convert(M, again, you):
    """Frozen interface -> the reimplementation's documented in-memory format."""
    out = {"one_token_swap": True}
    for k, s in (("held", "prose_heldout"), ("code", "code")):
        out[s] = {"states": {NAME[x]: M[k][x] for x in G.ROLES}, "assistant_repeat": again[k],
                  "option_probs": {NAME[x]: np.stack([you[k][x], 1 - you[k][x]], 1) for x in G.ROLES}, "you_index": 0}
    return out


WORLDS = ("mark", "mark_no_report", "null_sym", "system_odd", "user_odd", "early_only", "prose_only", "code_only",
          "ctl_identity_fail", "ctl_planted_fail", "ctl_permuted_fail_frozen_rng", "ctl_permuted_fail_reimpl_rng",
          "probe_A5_identity_per_block")


def main(n_seed=10):
    rows = []
    for kind in WORLDS:
        agree, labs = 0, {}
        for s in range(n_seed):
            L = (36, 32)[s % 2]
            M, again, you = world(kind, 1000 + s, L)
            a, fa = frozen(M, again, you)
            rb = R.label_model(convert(M, again, you))
            b = rb["label"]
            agree += a == b
            labs.setdefault((a, b), 0)
            labs[(a, b)] += 1
            if a != b and s == 0:
                why = {k: v for k, v in rb["controls"].items() if k != "labels"}
                print(f"  {kind}: frozen {a} ctl={ {k: fa['controls'][k]['ok'] for k in fa['controls']} } | "
                      f"reimpl {b} ctl={why} raw={rb['raw_label']}")
        rows.append((kind, agree, n_seed, labs))
        print(f"{kind:32s} agree {agree}/{n_seed}  " + "; ".join(f"frozen {a} / reimpl {b}: {c}" for (a, b), c in labs.items()),
              flush=True)
    # every world but the adversarial A7 one must agree exactly
    known = {"ctl_permuted_fail_frozen_rng": "A7"}
    by = {k: labs for k, _, _, labs in rows}
    assert by["probe_A5_identity_per_block"] == {("NOT_COMPUTED", "NOT_COMPUTED"): n_seed}, by["probe_A5_identity_per_block"]
    assert all(a != b for a, b in by["ctl_permuted_fail_frozen_rng"]), "A7 world no longer disagrees: update this test"
    bad = [k for k, a, n, _ in rows if a != n and k not in known]
    assert not bad, bad
    print("ALL OK (identical labels on every non-probe world; divergences only at " + ", ".join(
        f"{k} [{v}]" for k, v in known.items()) + ")")
    return rows


if __name__ == "__main__":
    main()
