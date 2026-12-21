"""Torch reference scorer for an exported JSONL (src/export_prompts.py): first-token LD per prompt, bf16 on MPS,
through common.grouped_logits (the shared-prefix path every behaviour CSV uses). Asserts the tokenizer reproduces
the exported token ids.

Usage: python src/score_jsonl_torch.py 4b results/prompts_x.jsonl results/scores_x_torch.csv
"""
import json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import load, grouped_logits, manifest

KEYS = ["group", "item", "quality", "cond", "para"]


def main():
    name, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
    rows = [json.loads(l) for l in open(src)]
    tok, model = load(name)
    for r in rows[:: max(1, len(rows) // 200)]:
        assert tok.encode(r["text"], add_special_tokens=False) == r["ids"], "token ids differ from the export"
    ans = rows[0]["answer_ids"]
    groups, order = {}, []
    for i, r in enumerate(rows):
        groups.setdefault(r["group"], []).append(i)
    gids = sorted(groups)
    t0 = time.time()
    res = grouped_logits(model, tok, [[rows[i]["text"] for i in groups[g]] for g in gids], ans)
    ld = np.empty(len(rows))
    for g, lg in zip(gids, res):
        ld[groups[g]] = lg[:, 0] - lg[:, 1]
    df = pd.DataFrame([{k: r.get(k) for k in KEYS} for r in rows]).assign(ld=ld)
    df.to_csv(out, index=False)
    manifest("score_jsonl_torch", name, dict(src=os.path.basename(src), out=os.path.basename(out)))
    print(f"scored {len(rows)} prompts in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
