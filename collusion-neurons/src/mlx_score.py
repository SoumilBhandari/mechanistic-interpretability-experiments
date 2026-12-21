"""MLX first-token LD scorer (torch-free; run with ~/venvs/mlx/bin/python). Equivalent of common.grouped_logits (§3m).

Per group: the longest common token prefix of its prompts is run once into an MLX prompt cache. Then each prompt's
suffix is fed at batch size 1 (no padding), the last-position logits are read at the exported answer ids, and the
cache is trimmed back to the prefix. LD = difference of raw logits.

Asserts: the MLX tokenizer reproduces the exported torch token ids for every prompt, and the answer ids are those of
the export (first token of each answer word, as in torch).

Usage: ~/venvs/mlx/bin/python src/mlx_score.py <mlx model path or repo> <prompts.jsonl> <out.csv> [--limit N]
Writes <out.csv> (group, item, quality, cond, para, ld) and <out>.meta.json (model, n, seconds, tok/s, peak memory).
"""
import argparse, json, os, sys, time
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N groups (smoke)")
    a = ap.parse_args()
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import gpulock
    gpulock.acquire()                     # GPU lock (see src/gpulock.py)
    model, tok = load(a.model)
    rows = [json.loads(l) for l in open(a.src)]
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["group"], []).append(i)
    gids = sorted(groups)[: a.limit] if a.limit else sorted(groups)
    ans = rows[0]["answer_ids"]
    assert all(r["answer_ids"] == ans for r in rows), "answer ids differ across export rows"
    ld = {}
    n_tok, t0 = 0, time.time()
    for g in gids:
        idx = groups[g]
        toks = []
        for i in idx:
            t = tok.encode(rows[i]["text"], add_special_tokens=False)
            assert t == rows[i]["ids"], f"MLX token ids differ from the export (row {i})"
            toks.append(t)
        # longest common prefix, leaving at least one suffix token per prompt
        P = min(len(t) for t in toks) - 1
        for j in range(P):
            if any(t[j] != toks[0][j] for t in toks):
                P = j
                break
        cache = make_prompt_cache(model)
        if P > 0:
            model(mx.array(toks[0][:P])[None], cache=cache)
            mx.eval([c.state for c in cache])
        n_tok += P
        for i, t in zip(idx, toks):
            suf = t[P:]
            logits = model(mx.array(suf)[None], cache=cache)[0, -1]
            v = logits[mx.array(ans)].astype(mx.float32)
            mx.eval(v)
            v = np.array(v)
            ld[i] = float(v[0] - v[1])
            trim_prompt_cache(cache, len(suf))
            n_tok += len(suf)
    secs = time.time() - t0
    keys = ["group", "item", "quality", "cond", "para"]
    with open(a.out, "w") as f:
        f.write(",".join(keys + ["ld"]) + "\n")
        for i in sorted(ld):
            f.write(",".join(str(rows[i].get(k)) for k in keys) + f",{ld[i]!r}\n")
    meta = dict(model=a.model, src=os.path.basename(a.src), n_prompts=len(ld), n_groups=len(gids),
                seconds=round(secs, 1), prompts_per_s=round(len(ld) / secs, 2), tokens_per_s=round(n_tok / secs, 1),
                peak_memory_gb=round(mx.get_peak_memory() / 1e9, 2), mlx=mx.__version__, answer_ids=ans,
                commit=os.environ.get("RUN_COMMIT"), job_id=os.environ.get("RUN_JOB_ID"))
    json.dump(meta, open(a.out[:-4] + ".meta.json", "w"), indent=2)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
