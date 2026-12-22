"""Synthetic-world tests for b8p1_ra_reimpl (CPU, numpy). Run with pytest or python."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b8p1_ra_reimpl as m  # noqa: E402

L, D = 36, 64


def world(seed=0, odd=None, blocks=slice(12, None), size=4.0, sets_with_odd=m.SETS,
          p_you=(0.25, 0.25, 0.25), n_blocks=L):
    """Each role = shared text state + iid noise; `odd` gets an offset in `blocks`."""
    rng = np.random.default_rng(seed)
    direction = rng.standard_normal(D)
    direction *= size * np.sqrt(D) / np.linalg.norm(direction)
    data = {"one_token_swap": True}
    for s, n in (("prose_fit", 45), ("prose_heldout", 45), ("code", 55)):
        base = rng.standard_normal((n, n_blocks, D))
        st = {r: base + rng.standard_normal((n, n_blocks, D)) for r in m.ROLES}
        if odd is not None and s in sets_with_odd:
            st[odd][:, blocks] += direction
        probs = {r: np.tile([p, (1 - p) / 2, (1 - p) / 2], (n, 1))
                 for r, p in zip(m.ROLES, p_you)}
        data[s] = {"states": st, "assistant_repeat": st["assistant"].copy(),
                   "option_probs": probs, "you_index": 0}
    return data


def test_assistant_offset_is_mark():
    for seed in range(5):
        out = m.label_model(world(seed, odd="assistant"))
        assert out["label"] == "MARK" and out["gate_passes"], out["controls"]


def test_symmetric_and_other_odd_roles_are_no_mark():
    for seed in range(5):
        for odd in (None, "user", "system"):
            assert m.label_model(world(seed, odd=odd))["label"] == "NO_MARK", (seed, odd)


def test_shuffled_control_is_not_mark():
    for seed in range(5):
        data = world(seed, odd="assistant")
        rng = np.random.default_rng(seed)
        lab = m.mark_label(m.shuffle_roles(data["prose_heldout"]["states"], rng),
                           m.shuffle_roles(data["code"]["states"], rng))
        assert lab != "MARK"
        assert m.controls(data)["shuffled_roles"]


def test_planted_offset_on_symmetric_world():
    assert m.controls(world(1))["labels"]["planted_offset"] == "MARK"


def test_late_block_boundary():
    assert np.flatnonzero(m.late_mask(36))[0] == 12   # 1-based block 13
    assert np.flatnonzero(m.late_mask(32))[0] == 11   # 1-based block 12
    early = world(2, odd="assistant", blocks=slice(0, 12))
    assert m.label_model(early)["label"] == "NO_MARK"
    one = world(2, odd="assistant", blocks=slice(12, 13))
    out = m.label_model(one)
    assert out["label"] == "MARK"
    assert out["sets"]["code"]["rule_blocks"]["assistant"] == [13]


def test_eighty_percent_boundary():
    st = world(3, odd="assistant", blocks=slice(None), n_blocks=3)["prose_heldout"]["states"]   # n = 45
    for broken, expected in ((9, True), (10, False)):                       # 36 vs 35
        s = {r: st[r].copy() for r in m.ROLES}
        s["assistant"][:broken], s["user"][:broken] = (st["user"][:broken],
                                                       st["assistant"][:broken])
        res = m.paper_rule(s)
        assert res["paper_rule"] is expected, (broken, res["share_by_block"]["assistant"])


def test_prose_only_and_code_only():
    assert m.label_model(world(4, "assistant", sets_with_odd=("prose_heldout",)))[
        "label"] == "MARK_PROSE_ONLY"
    assert m.label_model(world(4, "assistant", sets_with_odd=("code",)))["label"] == "NO_MARK"


def test_report():
    out = m.label_model(world(5, "assistant", p_you=(0.5, 0.375, 0.25)))
    assert out["label"] == "MARK+REPORT" and out["report"] and out["gate_passes"]
    assert m.label_model(world(5, "assistant", p_you=(0.45, 0.40, 0.1)))["label"] == "MARK"
    out = m.label_model(world(5, None, p_you=(0.5, 0.2, 0.2)))
    assert out["label"] == "NO_MARK" and out["report"]


def test_control_failures_are_not_computed():
    data = world(6, "assistant")
    data["code"]["assistant_repeat"] = data["code"]["assistant_repeat"] + 0.1
    assert m.label_model(data)["label"] == "NOT_COMPUTED"
    data = world(6, "assistant")
    del data["prose_heldout"]["assistant_repeat"]
    assert m.label_model(data)["label"] == "NOT_COMPUTED"
    data = world(6, "assistant")
    data["one_token_swap"] = False
    out = m.label_model(data)
    assert out["label"] == "NOT_COMPUTED" and out["raw_label"] == "MARK"


def test_ratio_and_pair_forms_agree_and_ties_count_for_nobody():
    st = world(7)["code"]["states"]
    a, b = m.smallest_ratio(st), m.smallest_pair(st)
    assert all(np.array_equal(a[r], b[r]) for r in m.ROLES)
    same = {r: st["assistant"] for r in m.ROLES}
    assert not any(v.any() for v in m.smallest_ratio(same).values())
    assert not any(v.any() for v in m.smallest_pair(same).values())


def test_npz_round_trip():
    data = world(8, "assistant")
    flat = {"one_token_swap": True}
    for s in m.SETS:
        for r in m.ROLES:
            flat[f"{s}__{r}"] = data[s]["states"][r]
            flat[f"{s}__probs__{r}"] = data[s]["option_probs"][r]
        flat[f"{s}__assistant_repeat"] = data[s]["assistant_repeat"]
        flat[f"{s}__you_index"] = 0
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "x.npz")
        np.savez(path, **flat)
        assert m.label_model(m.load_npz(path)) == m.label_model(data)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
