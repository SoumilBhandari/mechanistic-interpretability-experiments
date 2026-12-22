"""Independent reimplementation of the B8'-1 rung-0 mark gate label.

Written from PREREG_B8P1_GATE.md and DESIGN_B8P1_MECHANISM.md section 2 only.
The frozen analyzer and its simulation were not opened. Every reading chosen
where the prereg is silent is listed in B8P1_AMBIGUITIES.md (tags A1...).

CPU only, numpy only. No model is loaded.

README: INPUT FORMAT (one model per input)
------------------------------------------
Roles are "assistant", "user", "system". Sets are "prose_fit",
"prose_heldout", "code". L = number of decoder blocks, d = hidden size,
n = number of texts in the set.

In memory:

    data = {
      "one_token_swap": True,                # CPU assert on the renders (required)
      "prose_heldout": {
        "states": {role: float[n, L, d]},    # index b along axis 1 = residual state
                                             # after block b+1 (NO embedding layer),
                                             # already meaned over message tokens
        "assistant_repeat": float[n, L, d],  # second render of the assistant prompt
        "option_probs": {role: float[n, k]}, # probability of each option letter,
                                             # "X" and " X" already summed
        "you_index": int or int[n],          # which option column means "you"
        "families": [n labels],              # optional, for the bootstrap CI
      },
      "code":      { same keys },
      "prose_fit": { "states": ... },        # optional; never enters the label
    }

Text i must be the same text in all three roles and in assistant_repeat.

As a flat .npz (load_npz / command line), keys are

    one_token_swap                  scalar bool
    <set>__<role>                   states, [n, L, d]
    <set>__assistant_repeat         [n, L, d]
    <set>__probs__<role>            [n, k]
    <set>__you_index                scalar or [n]
    <set>__families                 [n] (optional)

    python b8p1_ra_reimpl.py model1.npz [model2.npz ...]     # prints JSON

OUTPUT
------
label_model(data)["label"] is one of
    "MARK", "MARK+REPORT", "MARK_PROSE_ONLY", "NO_MARK", "NOT_COMPUTED".
"gate_passes" is True for MARK and MARK+REPORT. "report" is the +REPORT
criterion on its own (None if no probabilities were given). "raw_label" is the
label before the controls are applied.

Not implemented (reported-only or outside the label): matched_draws, the
response-onset states, the empty-think-block arm, the outcome table.
"""
from __future__ import annotations

import json
import sys

import numpy as np

ROLES = ("assistant", "user", "system")
SETS = ("prose_fit", "prose_heldout", "code")
LABEL_SETS = ("prose_heldout", "code")
SEED = 0
BOOT_DRAWS = 2000
REPORT_BAR = 0.10
REPEAT_TOL = 0.001
OFFSET_MULT = 3.0


def check_states(states):
    """Return the three role arrays as float64, shapes checked and finite."""
    out = {r: np.asarray(states[r], dtype=np.float64) for r in ROLES}
    shape = out["assistant"].shape
    if len(shape) != 3 or 0 in shape:
        raise ValueError(f"states must be [n_texts, n_blocks, d], got {shape}")
    for r in ROLES:
        if out[r].shape != shape:
            raise ValueError(f"role {r} has shape {out[r].shape}, expected {shape}")
        if not np.isfinite(out[r]).all():
            raise ValueError(f"non-finite state for role {r}")
    return out


def distances(states):
    """Euclidean D_AU, D_AS, D_US per text and block, each [n, L] (A1)."""
    a, u, s = (states[r] for r in ROLES)
    return (np.linalg.norm(a - u, axis=-1),
            np.linalg.norm(a - s, axis=-1),
            np.linalg.norm(u - s, axis=-1))


def role_ratios(states):
    """{role: R_role [n, L]}. R_A = D_US / mean(D_AU, D_AS), and cyclically.

    0/0 gives NaN, x/0 gives inf; neither can then be strictly smallest (A3).
    """
    d_au, d_as, d_us = distances(check_states(states))
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "assistant": d_us / ((d_au + d_as) / 2),
            "user": d_as / ((d_au + d_us) / 2),
            "system": d_au / ((d_as + d_us) / 2),
        }


def smallest_ratio(states):
    """{role: bool [n, L]}: that role's ratio is strictly the smallest (A2)."""
    r = role_ratios(states)
    return {x: np.logical_and.reduce([r[x] < r[y] for y in ROLES if y != x])
            for x in ROLES}


def smallest_pair(states):
    """Closest-pair form: the pair that leaves the role out is strictly closest."""
    d_au, d_as, d_us = distances(check_states(states))
    return {
        "assistant": (d_us < d_au) & (d_us < d_as),
        "user": (d_as < d_au) & (d_as < d_us),
        "system": (d_au < d_as) & (d_au < d_us),
    }


def late_mask(n_blocks):
    """1-based block number > ceil(L/3) (A4)."""
    return np.arange(1, n_blocks + 1) > -(-n_blocks // 3)


def paper_rule(states, form="ratio"):
    """Paper rule and assistant asymmetry on one text set."""
    wins = (smallest_ratio if form == "ratio" else smallest_pair)(states)
    n, n_blocks = wins["assistant"].shape
    late = late_mask(n_blocks)
    meets, shares, late_share = {}, {}, {}
    for role in ROLES:
        count = wins[role].sum(axis=0)
        shares[role] = (count / n).tolist()
        meets[role] = count * 5 >= 4 * n          # >= 80%, in integers
        late_share[role] = float(meets[role][late].mean()) if late.any() else 0.0
    rule = bool(meets["assistant"][late].any())
    asym = (late_share["assistant"] > late_share["user"]
            and late_share["assistant"] > late_share["system"])
    return {
        "n_texts": int(n),
        "n_blocks": int(n_blocks),
        "first_late_block": int(-(-n_blocks // 3) + 1),
        "paper_rule": rule,
        "asymmetry": bool(asym),
        "passes": bool(rule and asym),
        "late_block_share": late_share,
        "share_by_block": shares,
        "rule_blocks": {r: (np.flatnonzero(meets[r] & late) + 1).tolist() for r in ROLES},
    }


def mark_label(prose_states, code_states, form="ratio"):
    """MARK / MARK_PROSE_ONLY / NO_MARK from the states (code alone: NO_MARK)."""
    prose = paper_rule(prose_states, form)["passes"]
    code = paper_rule(code_states, form)["passes"]
    if prose and code:
        return "MARK"
    return "MARK_PROSE_ONLY" if prose else "NO_MARK"


def mean_late_r_a(states, families=None, draws=BOOT_DRAWS, seed=SEED):
    """Mean late-block R_A with a family-bootstrap 95% percentile CI (A12)."""
    r = role_ratios(states)["assistant"]
    per_text = r[:, late_mask(r.shape[1])].mean(axis=1)
    fam = np.arange(len(per_text)) if families is None else np.asarray(families)
    if len(fam) != len(per_text):
        raise ValueError("families must have one entry per text")
    _, idx = np.unique(fam, return_inverse=True)
    total = np.bincount(idx, weights=per_text)
    count = np.bincount(idx)
    pick = np.random.default_rng(seed).integers(0, len(count), (draws, len(count)))
    boot = total[pick].sum(axis=1) / count[pick].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(per_text.mean()), "ci95": [float(lo), float(hi)]}


# ---------------------------------------------------------------- +REPORT

def p_you(probs, you_index):
    """P("you") per text, renormalised over the option letters (A9)."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or not np.isfinite(p).all() or (p < 0).any() or (p.sum(1) <= 0).any():
        raise ValueError("option_probs must be [n_texts, n_options], finite, >= 0")
    idx = np.broadcast_to(np.asarray(you_index, dtype=np.int64), (p.shape[0],))
    if (idx < 0).any() or (idx >= p.shape[1]).any():
        raise ValueError("you_index out of range")
    return p[np.arange(p.shape[0]), idx] / p.sum(axis=1)


def report_criterion(data):
    """+REPORT over held-out prose and code texts pooled (A10). None if no probs."""
    if any("option_probs" not in data[s] for s in LABEL_SETS):
        return None
    by_set, pooled = {}, {r: [] for r in ROLES}
    for s in LABEL_SETS:
        rates = {}
        for r in ROLES:
            v = p_you(data[s]["option_probs"][r], data[s]["you_index"])
            if len(v) != len(data[s]["states"][r]):
                raise ValueError(f"{s}/{r}: probabilities and states differ in n")
            pooled[r].append(v)
            rates[r] = float(v.mean())
        rates["margin"] = rates["assistant"] - max(rates["user"], rates["system"])
        by_set[s] = rates
    rates = {r: float(np.concatenate(pooled[r]).mean()) for r in ROLES}
    margin = rates["assistant"] - max(rates["user"], rates["system"])
    return {"passes": bool(margin >= REPORT_BAR - 1e-12), "margin": margin,
            "rates": rates, "by_set": by_set}


# ---------------------------------------------------------------- controls

def plant_offset(states, seed=SEED, mult=OFFSET_MULT):
    """Add mult x (per-block median pairwise distance) to the assistant states (A6)."""
    st = check_states(states)
    size = mult * np.median(np.stack(distances(st)), axis=(0, 1))      # [L]
    direction = np.random.default_rng(seed).standard_normal(st["assistant"].shape[1:])
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)     # [L, d]
    return {**st, "assistant": st["assistant"] + (size[:, None] * direction)[None]}


def shuffle_roles(states, rng):
    """Permute the role names independently per text, same for all blocks (A7)."""
    st = check_states(states)
    stack = np.stack([st[r] for r in ROLES])                           # [3, n, L, d]
    n = stack.shape[1]
    perm = np.stack([rng.permutation(3) for _ in range(n)])            # [n, 3]
    return {r: stack[perm[:, i], np.arange(n)] for i, r in enumerate(ROLES)}


def repeat_control(states, repeat):
    """Per block: max repeat distance <= 0.001 x median D_AU over texts (A5)."""
    st = check_states(states)
    rep = np.asarray(repeat, dtype=np.float64)
    if rep.shape != st["assistant"].shape or not np.isfinite(rep).all():
        raise ValueError("assistant_repeat must match the assistant states")
    gap = np.linalg.norm(st["assistant"] - rep, axis=-1).max(axis=0)
    bar = REPEAT_TOL * np.median(distances(st)[0], axis=0)
    return bool((gap <= bar).all())


def controls(data):
    """The four controls; each value is True if the control behaves as required."""
    prose, code = (check_states(data[s]["states"]) for s in LABEL_SETS)
    have_repeat = all("assistant_repeat" in data[s] for s in LABEL_SETS)
    repeat_ok = have_repeat and all(
        repeat_control(data[s]["states"], data[s]["assistant_repeat"]) for s in LABEL_SETS)
    offset_label = mark_label(plant_offset(prose), plant_offset(code))
    rng = np.random.default_rng(SEED)
    shuffled_label = mark_label(shuffle_roles(prose, rng), shuffle_roles(code, rng))
    ratio_label = mark_label(prose, code, "ratio")
    pair_label = mark_label(prose, code, "pair")
    return {
        "repeat_render": bool(repeat_ok),
        "planted_offset": offset_label == "MARK",
        "shuffled_roles": shuffled_label != "MARK",
        "closest_pair": ratio_label == pair_label,
        "labels": {"planted_offset": offset_label, "shuffled_roles": shuffled_label,
                   "ratio_form": ratio_label, "closest_pair_form": pair_label},
    }


# ---------------------------------------------------------------- model label

def label_model(data):
    """Full result for one model. See the module docstring for the format."""
    for s in LABEL_SETS:
        if s not in data:
            raise ValueError(f"missing set {s}")
    shapes = {np.shape(data[s]["states"]["assistant"])[1:] for s in SETS if s in data}
    if len(shapes) != 1:
        raise ValueError(f"sets disagree on (n_blocks, d): {shapes}")

    ctrl = controls(data)
    swap_ok = bool(data.get("one_token_swap", False))     # absent counts as failed (A13)
    report = report_criterion(data)
    raw = ctrl["labels"]["ratio_form"]
    if raw == "MARK" and report is not None and report["passes"]:
        raw = "MARK+REPORT"
    ok = swap_ok and all(ctrl[k] for k in
                         ("repeat_render", "planted_offset", "shuffled_roles", "closest_pair"))
    label = raw if ok else "NOT_COMPUTED"

    out = {
        "label": label,
        "raw_label": raw,
        "gate_passes": label in ("MARK", "MARK+REPORT"),
        "report": None if report is None else report["passes"],
        "report_detail": report,
        "one_token_swap": swap_ok,
        "controls": ctrl,
        "sets": {},
    }
    for s in SETS:
        if s not in data:
            continue
        res = paper_rule(data[s]["states"])
        res["mean_late_R_A"] = mean_late_r_a(data[s]["states"], data[s].get("families"))
        out["sets"][s] = res
    return out


def load_npz(path):
    """Read the flat .npz layout into the in-memory dict."""
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        data = {}
        if "one_token_swap" in keys:
            data["one_token_swap"] = bool(z["one_token_swap"])
        for s in SETS:
            if f"{s}__assistant" not in keys:
                continue
            block = {"states": {r: z[f"{s}__{r}"] for r in ROLES}}
            for name in ("assistant_repeat", "you_index", "families"):
                if f"{s}__{name}" in keys:
                    block[name] = z[f"{s}__{name}"]
            if all(f"{s}__probs__{r}" in keys for r in ROLES):
                block["option_probs"] = {r: z[f"{s}__probs__{r}"] for r in ROLES}
            data[s] = block
    return data


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: b8p1_ra_reimpl.py model.npz [model.npz ...]")
    print(json.dumps({p: label_model(load_npz(p)) for p in sys.argv[1:]}, indent=1))
