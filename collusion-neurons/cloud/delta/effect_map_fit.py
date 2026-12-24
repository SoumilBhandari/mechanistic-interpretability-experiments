"""Pre-load GPU memory check for effect-map jobs on 40 GB cards (job_effect_map_a100.slurm; no model is loaded).
usage: effect_map_fit.py MODEL STAGE NATURAL_ITEMS|none
need = bf16 weights (2 bytes x every parameter in the snapshot's safetensors headers) + KV cache of the largest batch
(rows x longest tokens, sliding-window layers capped at their window) + HEADROOM for activations and the CUDA context.
An ESTIMATE, meant to stop a unit before it OOMs; it is not a measurement."""
import glob
import json
import math
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import effect_map as M

GIB = 2 ** 30
# files no load reads (same list as effect_map_job.sh); the cache holds the pinned-file downloads without them
IGNORE = ["original/*", "metal/*", "consolidated*", "*.md", ".gitattributes", "LICENSE*", "USE_POLICY*", "USAGE_POLICY*"]
MIN_GPU_GIB, HEADROOM, TIGHT = 39.0, 3 * GIB, 4 * GIB


def numel(snapshot):
    """Parameters of the files the load reads: the shards the index names (a snapshot may also hold the same weights a
    second time, e.g. Mistral's consolidated.safetensors); every *.safetensors only when there is no index."""
    index = os.path.join(snapshot, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as h:
            files = [os.path.join(snapshot, s) for s in sorted(set(json.load(h)["weight_map"].values()))]
    else:
        files = glob.glob(os.path.join(snapshot, "*.safetensors"))
    n = 0
    for f in files:
        with open(f, "rb") as h:
            head = json.loads(h.read(struct.unpack("<Q", h.read(8))[0]))
        n += sum(math.prod(v["shape"]) for k, v in head.items() if k != "__metadata__")
    assert n, f"no safetensors under {snapshot}"
    return n


def kv_bytes(cfg, rows, tokens):
    """bf16 keys + values for `rows` sequences of `tokens` tokens. cfg: the text config."""
    heads = cfg.num_attention_heads
    kvh = getattr(cfg, "num_key_value_heads", None) or heads
    dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
    types = getattr(cfg, "layer_types", None) or []
    window = getattr(cfg, "sliding_window", None)
    total = 0
    for i in range(cfg.num_hidden_layers):
        sliding = i < len(types) and types[i] == "sliding_attention" and window
        total += min(tokens, window) if sliding else tokens
    return rows * total * 2 * kvh * dim * 2


def shape(key, stage, natural, tok):
    """-> (rows of the largest batch, tokens of its longest row, generated tokens included)."""
    spec = M.MODELS[key]
    if stage == "gen":
        spec = dict(spec, prefill="")
        lens = [len(M.encode(tok, M.gen_prompt(tok, spec, [{"role": "system", "content": M.SYSTEM},
                                                           {"role": "user", "content": T}])))
                for _, T, _ in M.gen_tasks(key)]
        return M.NATURAL_SAMPLES, max(lens) + spec["gen_max_new"]
    tasks = M.load_base()
    if natural != "none":
        tasks = M.with_natural(tasks, json.load(open(natural)))
    arms, _ = M.probe_arms(tok, spec)
    ids, join = M.answer_ids(tok, spec), M.assistant_join(tok, spec)
    longest = max(len(r["toks"]) for t in M.select_tasks(spec, tasks)
                  for b in M.build_block(tok, spec, t, arms, ids, join)[0] for r in b)
    extra = M.GREEDY_NEW + (M.THINK_CAP if spec["reasoning"] else 0)
    # the rows gate and prefix check pad up to arms x 5 versions whatever the tasks hold
    return max(M.batch_sizes(len(arms))), longest + extra


def fit(total, weights, kv):
    """-> (fits, tight, margin in bytes)."""
    margin = total - (weights + kv + HEADROOM)
    return total >= MIN_GPU_GIB * GIB and margin >= 0, margin < TIGHT, margin


def estimate(key, stage, natural):
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig
    rev = M.revision(key)
    snap = snapshot_download(M.MODELS[key]["repo"], revision=rev, local_files_only=True, ignore_patterns=IGNORE)
    cfg = AutoConfig.from_pretrained(snap, local_files_only=True)
    cfg = getattr(cfg, "text_config", cfg)
    tok = M.load_tokenizer(key, rev, M.pins()[M.base_of(key)].get("template_sha"))
    rows, tokens = shape(key, stage, natural, tok)
    return dict(rows=rows, tokens=tokens, weights=2 * numel(snap), kv=kv_bytes(cfg, rows, tokens))


def main(key, stage, natural):
    if stage == "check":
        return
    import torch
    if stage == "run" and natural != "none" and not os.path.exists(natural):
        raise SystemExit(f"natural items {natural} missing")
    total = torch.cuda.get_device_properties(0).total_memory
    e = estimate(key, stage, natural)
    ok, tight, margin = fit(total, e["weights"], e["kv"])
    print(f"fit {key} {stage}: GPU {total / GIB:.2f} GiB; weights {e['weights'] / GIB:.2f} + KV {e['kv'] / GIB:.2f} "
          f"({e['rows']} rows x {e['tokens']} tokens) + headroom {HEADROOM / GIB:.0f} GiB; margin {margin / GIB:.2f} GiB"
          + (" TIGHT" if tight else ""), flush=True)
    if not ok:
        raise SystemExit(f"{key} does not fit: GPU needs >= {MIN_GPU_GIB:g} GiB and a margin >= 0")


if __name__ == "__main__":
    main(*sys.argv[1:4])
