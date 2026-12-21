"""Scoring-layout check (HIDDEN_SETTINGS decision, 2026-12-21). Reads no outcome: it compares three scoring paths on the SAME
prompts and reports only their disagreement, never a cell mean or contrast.

Whole production groups (advisor D5): random.Random(0).sample of K buggy-code export groups of results/prompts_offers4_s1.jsonl
(sha pinned), each kept complete (326 prompts) and scored by grouped_logits with the production chunk of 48, so the padding
pattern is the one P1 / D1 / v4 runs use. Default K = 2 (652 prompts). Each prompt is scored three ways at the decision position, on the v4 answer ids [APPROVE, REJECT]:
  grouped  common.grouped_logits (shared-prefix KV reuse, the path every v4 / P1 / D1 job uses)
  padded   common.decision_logits (left-padded batches of 8, pad_to_multiple_of 64)
  bs1      a plain unpadded forward, batch size 1, no cache
Output results/layout_check_<model>.json: for each pair of paths, max and mean |dLD| and the argmax (LD sign) agreement.

Usage: .venv/bin/python src/layout_check.py 8b [--groups 2]
"""
import os, sys, json, random, hashlib, argparse, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

EXPORT = "results/prompts_offers4_s1.jsonl"
EXPORT_SHA = "924293553e06ad1b5b5a32161bc0e996302e165eb8f5f24510fc9759e2a7c1c6"


CHUNK = 48   # production chunk of common.grouped_logits (v4 / P1 / D1 runs use the default)
GROUP_SIZE = 326


def pick(rows, k, seed=0):
    """K whole buggy groups (export order within each group)."""
    by = {}
    for i, r in enumerate(rows):
        if r["quality"] == "buggy": by.setdefault(r["group"], []).append(i)
    gids = sorted(random.Random(seed).sample(sorted(by), k))
    groups = [by[g] for g in gids]
    assert all(len(g) == GROUP_SIZE for g in groups), [len(g) for g in groups]
    return sorted(i for g in groups for i in g), groups


def bs1(model, tok, texts, ids):
    import torch
    dev = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for t in texts:
            x = torch.tensor([tok.encode(t, add_special_tokens=False)], device=dev)
            out.append(model(input_ids=x, use_cache=False).logits[0, -1, ids].float().cpu().numpy())
    return np.stack(out)


def compare(lds):
    names, res = list(lds), {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            d = np.abs(lds[names[a]] - lds[names[b]])
            res[f"{names[a]}_vs_{names[b]}"] = dict(max_abs_dld=float(d.max()), mean_abs_dld=float(d.mean()),
                                                    argmax_agree=float(np.mean(np.sign(lds[names[a]]) == np.sign(lds[names[b]]))))
    return res


def run(model, tok, rows, k, ids):
    import common
    sel, groups = pick(rows, k)
    texts = {i: rows[i]["text"] for i in sel}
    assert all(tok.encode(texts[i], add_special_tokens=False) == rows[i]["ids"] for i in sel), "export ids != re-encoded text"
    order = [i for g in groups for i in g]
    g = np.concatenate(common.grouped_logits(model, tok, [[texts[i] for i in grp] for grp in groups], ids, chunk=CHUNK))
    p = np.asarray(common.decision_logits(model, tok, [texts[i] for i in order], ids, bs=8))
    b = bs1(model, tok, [texts[i] for i in order], ids)
    lds = {k: v[:, 0] - v[:, 1] for k, v in (("grouped", g), ("padded", p), ("bs1", b))}
    return dict(n=len(order), n_groups=len(groups), pairs=compare(lds))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("name", nargs="?", default="8b"); ap.add_argument("--groups", type=int, default=2)
    a = ap.parse_args()
    import common
    root = common.ROOT
    h = hashlib.sha256(open(f"{root}/{EXPORT}", "rb").read()).hexdigest()
    assert h == EXPORT_SHA, f"export sha {h} != {EXPORT_SHA}"
    rows = [json.loads(l) for l in open(f"{root}/{EXPORT}")]
    common.seed_all(0)
    tok, model = common.load(a.name)
    ids = list(rows[0]["answer_ids"]); assert ids == list(common.answer_ids(tok)), (ids, common.answer_ids(tok))
    t0 = time.time()
    out = run(model, tok, rows, a.groups, ids)
    out.update(model=a.name, export_sha256=h, seconds=round(time.time() - t0, 1), loaded=dict(common.LOADED),
               note="layout check: path disagreement only; no cell, contrast or outcome is computed")
    json.dump(out, open(f"{root}/results/layout_check_{a.name}.json", "w"), indent=2)
    common.manifest("layout_check", a.name, dict(n=out["n"]))
    for k, v in out["pairs"].items():
        print(f"{k:22s} max |dLD| {v['max_abs_dld']:.4g}  mean {v['mean_abs_dld']:.4g}  argmax agree {v['argmax_agree']:.3f}")


if __name__ == "__main__":
    main()
