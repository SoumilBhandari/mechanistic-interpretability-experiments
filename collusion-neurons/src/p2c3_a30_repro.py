"""A30 discovery reproduction gate (CPU only, no model). Run before the P2 CHANGE 3 wording-split nulls.

A30 (results/decision_4b.pt) was made at commit dedb05b with uncommitted source changes. This compares its top-30
neuron set with that of a re-run of src/discover_decision.py on today's code with A30's arguments. The top-30 is
selected as src/causal.py selects it for --rank-file: topk of rankings["decision_attr_msg"], NaN -> -inf.

PASS requires the same SET of 30 neurons (order is reported, not required) and a re-run made with A30's arguments
on A30's (item, wording, label) prompt list. No score, LD or effect value is printed.

USAGE  .venv/bin/python src/p2c3_a30_repro.py results/decision_4b_a30_repro.pt [--ref results/decision_4b.pt]
EXIT   0 identical set | 1 anything else
"""
import argparse, os, sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METHOD, K = "decision_attr_msg", 30
ARGS_ADDED_LATER = {"cond": "collude"}      # --cond did not exist for A30; its default is A30's behaviour
ARGS_IGNORED = {"out_tag"}


def top30(D):
    """Ordered top-K as (layer, neuron), exactly the selection in causal.py / intervene.top_idx."""
    v = D["rankings"][METHOD]
    F = v.shape[1]
    flat = torch.nan_to_num(v.flatten().float(), nan=-float("inf"))
    idx = torch.topk(flat, K).indices.tolist()
    return [divmod(i, F) for i in idx]


def config_diffs(ref, new):
    out = []
    want = dict(ref["args"], **{k: ref["args"].get(k, v) for k, v in ARGS_ADDED_LATER.items()})
    got = new["args"]
    for k in sorted((set(want) | set(got)) - ARGS_IGNORED):
        if want.get(k) != got.get(k):
            out.append(f"arg {k}: A30 {want.get(k)!r}, re-run {got.get(k)!r}")
    for k in ["env", "model", "mode", "contrast", "counts"]:
        if ref[k] != new[k]:
            out.append(f"{k}: A30 {ref[k]!r}, re-run {new[k]!r}")
    key = lambda D: [(p["item"], p["para"], p["label"]) for p in D["prompts"]]
    if key(ref) != key(new):
        out.append("prompt list (item, para, label) differs")
    return out


def fmt(ns):
    return " ".join(f"L{l}:{n}" for l, n in ns) or "(none)"


def compare(ref, new):
    """Return (passed, report lines)."""
    a, b = top30(ref), top30(new)
    sa, sb = set(a), set(b)
    assert len(sa) == K and len(sb) == K
    same = sa == sb
    bad = config_diffs(ref, new)
    lines = [f"top-{K} {METHOD}: overlap {len(sa & sb)}/{K}; identical set: {same}; identical order: {a == b}"]
    if a != b:
        moved = [f"L{l}:{n} {i + 1}->{b.index((l, n)) + 1}" for i, (l, n) in enumerate(a)
                 if (l, n) in sb and b.index((l, n)) != i]
        lines.append(f"rank changes among shared neurons (A30 rank -> re-run rank): {', '.join(moved) or '(none)'}")
    if not same:
        lines.append(f"only in A30: {fmt([x for x in a if x not in sb])}")
        lines.append(f"only in re-run: {fmt([x for x in b if x not in sa])}")
    lines += [f"CONFIG MISMATCH {m}" for m in bad]
    lines.append(f"A30 order: {fmt(a)}")
    lines.append(f"re-run order: {fmt(b)}")
    passed = same and not bad
    lines.append(f"A30 REPRODUCTION: {'PASS' if passed else 'FAIL'}")
    return passed, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new", help="discovery output of the re-run")
    ap.add_argument("--ref", default=f"{ROOT}/results/decision_4b.pt")
    args = ap.parse_args()
    ref, new = [torch.load(p, map_location="cpu", weights_only=False) for p in (args.ref, args.new)]
    if os.path.samefile(args.ref, args.new):
        sys.exit("re-run file is the A30 file itself; nothing was compared")
    passed, lines = compare(ref, new)
    print("\n".join(lines))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
